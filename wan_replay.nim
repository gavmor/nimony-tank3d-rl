# WAN Rollback Hardening (GGPO Frame-Advantage Clock Sync, Periodic Desync
# Detection) & Deterministic Binary `.rep` Replay Format
# Strict non-nil pointers (zero `lenientnils`).

import std / syncio
import tank3d_core, client_sim, enet, match_coro

const
  ReplayMagic* = 0x52455031'u32  # "REP1"
  SyncIntervalFrames* = 60'i32
  AdvWindowSize = 8
  SyncSlots = 64

type
  SyncHashEntry* = object
    valid*: bool
    frame*: SimFrame
    hash*: uint64

  WanSyncState* = object
    inputDelay*: int32
    remoteLatestFrame*: int32
    hasRemoteFrame*: bool
    advRing*: array[AdvWindowSize, int32]
    advIdx*: int
    advCount*: int
    smoothedAdv*: float32
    lastSentSyncFrame*: int32
    confirmedFrame*: int32
    localHashes*: array[SyncSlots, SyncHashEntry]
    remoteHashes*: array[SyncSlots, SyncHashEntry]
    desyncDetected*: bool
    desyncFrame*: SimFrame
    desyncLocalHash*: uint64
    desyncRemoteHash*: uint64

  ReplayHeader* = object
    magic*: uint32
    protoVer*: uint32
    seed*: int32
    frameCount*: uint32
    soilParams*: SoilParams

  ReplayFrame* = object
    i0*: NetInput
    i1*: NetInput

proc initWanSync*(inputDelay: int32): WanSyncState =
  result = default(WanSyncState)
  result.inputDelay = if inputDelay < 0'i32: 0'i32 elif inputDelay > 4'i32: 4'i32 else: inputDelay
  result.lastSentSyncFrame = -1'i32
  result.confirmedFrame = -1'i32

proc recordRemoteFrame*(ws: var WanSyncState; localFrame, remoteFrame: int32) =
  if (not ws.hasRemoteFrame) or (remoteFrame > ws.remoteLatestFrame):
    ws.remoteLatestFrame = remoteFrame
    ws.hasRemoteFrame = true
  let adv = localFrame - remoteFrame
  ws.advRing[ws.advIdx] = adv
  ws.advIdx = (ws.advIdx + 1) mod AdvWindowSize
  if ws.advCount < AdvWindowSize:
    ws.advCount += 1
  var sum = 0'i32
  for i in 0 ..< ws.advCount:
    sum += ws.advRing[i]
  ws.smoothedAdv = float32(sum) / float32(max(1, ws.advCount))

func effectiveTickMs*(ws: WanSyncState): float64 =
  ## GGPO clock-drift pacing: gently stretch tick interval when >1.5 frames ahead.
  if not ws.hasRemoteFrame: return 33.3333
  if ws.smoothedAdv > 1.5'f32: return 35.5
  if ws.smoothedAdv < -1.5'f32: return 31.8
  33.3333

func currentAdvByte*(ws: WanSyncState; localFrame: int32): int8 =
  if not ws.hasRemoteFrame: return 0'i8
  let d = localFrame - ws.remoteLatestFrame
  if d > 120'i32: 120'i8 elif d < -120'i32: -120'i8 else: int8(d)

proc recordSyncHash*(ws: var WanSyncState; f: SimFrame; hash: uint64; isLocal: bool): bool =
  ## Records a local or remote checksum for `f` and returns true if a desync is detected.
  let slot = (toInt(f) div int(SyncIntervalFrames)) and (SyncSlots - 1)
  if isLocal:
    ws.localHashes[slot] = SyncHashEntry(valid: true, frame: f, hash: hash)
  else:
    ws.remoteHashes[slot] = SyncHashEntry(valid: true, frame: f, hash: hash)
  let le = ws.localHashes[slot]
  let re = ws.remoteHashes[slot]
  if le.valid and re.valid and le.frame == re.frame and le.hash != re.hash:
    ws.desyncDetected = true
    ws.desyncFrame = f
    ws.desyncLocalHash = le.hash
    ws.desyncRemoteHash = re.hash
    return true
  result = false

proc advanceConfirmedFrame*(ws: var WanSyncState; remoteKnown: ptr UncheckedArray[uint8];
                            curFrame: int32) =
  while ws.confirmedFrame + 1'i32 < curFrame and
        ws.confirmedFrame + 1'i32 < int32(MaxFramesBuf) and
        remoteKnown[int(ws.confirmedFrame + 1'i32)] != 0'u8:
    ws.confirmedFrame += 1'i32

proc maybeSendSyncCheck*(ws: var WanSyncState; session: NetSession; curFrame: int32;
                         ring: ptr UncheckedArray[ClientWorld]) =
  if session.phase != npActive: return
  let checkF = (ws.confirmedFrame div SyncIntervalFrames) * SyncIntervalFrames
  if checkF <= 0'i32 or checkF <= ws.lastSentSyncFrame: return
  if curFrame - checkF >= int32(RingSize): return
  let h = stateHash(ring[int(checkF) and RingMask])
  ws.lastSentSyncFrame = checkF
  if recordSyncHash(ws, SimFrame(uint32(checkF)), h, true):
    echo "DESYNC DETECTED at SimFrame=", checkF, " local=", ws.desyncLocalHash,
         " remote=", ws.desyncRemoteHash
  var sp = SyncCheckPacket(magic: SyncCheckMagic, frame: SimFrame(uint32(checkF)), hash: h)
  let pkt = enet_packet_create(addr sp, uint(sizeof(SyncCheckPacket)), ENET_PACKET_FLAG_RELIABLE)
  if pkt != nil:
    discard enet_peer_send(session.peer, 1'u8, pkt)
    enet_host_flush(session.host)

proc tryHandleSyncPacket*(ws: var WanSyncState; pkt: ptr ENetPacket): bool =
  let pData = pkt.data
  if pData == nil or int(pkt.dataLength) != sizeof(SyncCheckPacket): return false
  var sp = default(SyncCheckPacket)
  discard cMemcpy(addr sp, pData, csize_t(sizeof(SyncCheckPacket)))
  if sp.magic != SyncCheckMagic: return false
  if recordSyncHash(ws, sp.frame, sp.hash, false):
    echo "DESYNC DETECTED at SimFrame=", toU32(sp.frame), " local=", ws.desyncLocalHash,
         " remote=", ws.desyncRemoteHash
  result = true

proc saveReplayFile*(path: string; seed: int32; sp: SoilParams;
                     i0, i1: ptr UncheckedArray[NetInput]; count: int): bool =
  result = false
  if path.len == 0 or count <= 0: return
  var f: File = default(File)
  if not open(f, path, fmWrite):
    echo "ERROR: failed to open replay output: ", path
    return
  var hdr = ReplayHeader(
    magic: ReplayMagic, protoVer: NetProtoVersion,
    seed: seed, frameCount: uint32(count), soilParams: sp
  )
  discard f.writeBuffer(addr hdr, sizeof(ReplayHeader))
  var frames = newSeq[ReplayFrame](count)
  for k in 0 ..< count:
    frames[k] = ReplayFrame(i0: i0[k], i1: i1[k])
  discard f.writeBuffer(addr frames[0], count * sizeof(ReplayFrame))
  f.close()
  echo "Saved deterministic replay (", count, " frames, ",
       sizeof(ReplayHeader) + count * sizeof(ReplayFrame), " B) -> ", path
  result = true

proc loadReplayFile*(path: string; hdr: var ReplayHeader;
                     frames: var seq[ReplayFrame]): bool =
  result = false
  hdr = default(ReplayHeader)
  frames = @[]
  var f: File = default(File)
  if not open(f, path, fmRead):
    echo "ERROR: failed to open replay file: ", path
    return
  let gotHdr = f.readBuffer(addr hdr, sizeof(ReplayHeader))
  if gotHdr != sizeof(ReplayHeader) or hdr.magic != ReplayMagic:
    echo "ERROR: invalid .rep header in ", path
    f.close()
    return
  let n = int(hdr.frameCount)
  if n <= 0 or n > MaxFramesBuf:
    echo "ERROR: invalid .rep frameCount=", n
    f.close()
    return
  frames = newSeq[ReplayFrame](n)
  let gotFrames = f.readBuffer(addr frames[0], n * sizeof(ReplayFrame))
  f.close()
  if gotFrames != n * sizeof(ReplayFrame):
    echo "ERROR: truncated .rep file: ", path
    frames = @[]
    return
  result = true
