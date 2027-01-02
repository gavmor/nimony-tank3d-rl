# WAN Rollback Hardening (GGPO Frame-Advantage Clock Sync, Periodic Desync
# Detection) & Deterministic Binary `.rep` Replay Format
# Strict non-nil pointers (zero `lenientnils`).

import std / syncio
import game/sim/tank3d_core, game/sim/client_sim, engine/net/enet, engine/net/match_coro

const
  ReplayMagic* = 0x52455031'u32  # "REP1"
  # Replay compatibility contract (#22, #79):
  #   - `ReplayFormatVersion` is independent of `NetProtoVersion`. Wire-protocol
  #     changes do not require a replay bump, whereas any change to `ReplayHeader`,
  #     `ReplayFrame`, `NetInput`, `SoilParams`, or deterministic simulation
  #     semantics MUST bump `ReplayFormatVersion`.
  #   - `ReplayHeader.protoVer` preserves the fixed 44-byte v1 layout:
  #       bits  0..15 (`ReplayVersionMask`): format version (supported: 1)
  #       bits 16..31 (`ReplayFlagsMask`):   initial-world option flags
  #         bit 16 (`ReplayFlagCenterlineStart`): `initClientWorld(..., centerlineStart=true)`
  #     Legacy v1 files (`protoVer == 1'u32`, `centerlineStart=false`) load unchanged.
  #     Any unsupported version or unknown flag bit is rejected before playback.
  #   - Initial-state inputs captured in `.rep`: `seed` (`domainRand`),
  #     `centerlineStart`, `soilParams` (at save time), and per-frame `(i0, i1)`.
  #   - Known limits NOT detectable from this header: unversioned simulation edits
  #     within the same `ReplayFormatVersion`, endianness/ABI differences,
  #     cross-platform libm transcendental drift, or mid-match offline HUD edits to
  #     `soilParams`. Determinism is guaranteed for same-build playback of confirmed
  #     inputs only; hashes alone do not prove cross-peer convergence (#36).
  ReplayFormatVersion* = 1'u32
  ReplayVersionMask* = 0x0000FFFF'u32
  ReplayFlagsMask* = 0xFFFF0000'u32
  ReplayFlagCenterlineStart* = 0x00010000'u32
  ReplayKnownFlagsMask* = ReplayFlagCenterlineStart

  # Accepted replay `SoilParams` domain (#96), matching `client_hud.clampSoilParams`
  # and `DefaultSoilParams`. Non-finite or out-of-range fields are rejected at load.
  SoilMinSinkage* = 0.002'f32
  SoilMaxSinkage* = 0.12'f32
  SoilMinBerm* = 0.0'f32
  SoilMaxBerm* = 0.60'f32
  SoilMinThixo* = 0.0'f32
  SoilMaxThixo* = 0.80'f32
  SoilMinDrag* = 0.10'f32
  SoilMaxDrag* = 3.0'f32
  SoilMinCraterR* = 1.0'f32
  SoilMaxCraterR* = 6.0'f32
  SoilMinCraterD* = 0.10'f32
  SoilMaxCraterD* = 2.0'f32

  SyncIntervalFrames* = 60'i32
  MaxPacingFrameSkew* = 120'i32
  AdvWindowSize = 8
  SyncSlots = 64

type
  SyncMismatchSource* = enum
    smsNone
    smsLocalCheckAfterPeerReport
    smsPeerReportAfterLocalCheck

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
    desyncSource*: SyncMismatchSource
    sendFailures*: uint32
    rollbackExhausted*: bool
    exhaustedFrame*: int32

  ReplayHeader* = object
    magic*: uint32
    protoVer*: uint32
    seed*: int32
    frameCount*: uint32
    soilParams*: SoilParams

  ReplayFrame* = object
    i0*: NetInput
    i1*: NetInput

  ReplayConfirmInfo* = object
    totalFrames*: int
    confirmedPrefix*: int
    unconfirmedCount*: int
    firstUnconfirmed*: int

  ReplayRecordStatus* = enum
    rrsSkipped
    rrsConfirmedFull
    rrsConfirmedPrefix
    rrsNoConfirmed
    rrsWriteFailed

  ReplayWriteSink* = object
    ctx*: nil pointer
    writeFn*: proc(ctx: nil pointer; buf: pointer; size: int): int {.nimcall.}
    flushFn*: proc(ctx: nil pointer): bool {.nimcall.}
    closeFn*: proc(ctx: nil pointer): bool {.nimcall.}

proc initWanSync*(inputDelay: int32): WanSyncState =
  result = default(WanSyncState)
  result.inputDelay = if inputDelay < 0'i32: 0'i32 elif inputDelay > 4'i32: 4'i32 else: inputDelay
  result.lastSentSyncFrame = -1'i32
  result.confirmedFrame = -1'i32
  result.exhaustedFrame = -1'i32

func isValidRemoteFrame*(localFrame, remoteFrame: int32): bool {.inline.} =
  ## Bounds remote frame metadata before WAN pacing arithmetic (#54).
  if localFrame < 0'i32 or localFrame >= int32(MaxFramesBuf): return false
  if remoteFrame < 0'i32 or remoteFrame >= int32(MaxFramesBuf): return false
  let diff = int64(remoteFrame) - int64(localFrame)
  diff >= -int64(MaxPacingFrameSkew) and diff <= int64(MaxPacingFrameSkew)

proc recordRemoteFrame*(ws: var WanSyncState; localFrame, remoteFrame: int32;
                        remoteAdv: int8 = 0'i8) =
  ## Records a bounded remote frame sample and updates GGPO half-difference advantage (#54, #80).
  if not isValidRemoteFrame(localFrame, remoteFrame): return
  if ws.hasRemoteFrame and remoteFrame < ws.remoteLatestFrame: return
  ws.remoteLatestFrame = remoteFrame
  ws.hasRemoteFrame = true
  let localAdv = int64(localFrame) - int64(remoteFrame)
  let rAdv = if remoteAdv > 120'i8: 120'i64 elif remoteAdv < -120'i8: -120'i64 else: int64(remoteAdv)
  ws.advRing[ws.advIdx] = int32(localAdv - rAdv)
  ws.advIdx = (ws.advIdx + 1) mod AdvWindowSize
  if ws.advCount < AdvWindowSize:
    ws.advCount += 1
  var sum = 0'i64
  for i in 0 ..< ws.advCount:
    sum += int64(ws.advRing[i])
  ws.smoothedAdv = float32(sum) / float32(2 * max(1, ws.advCount))

func effectiveTickMs*(ws: WanSyncState): float64 =
  ## GGPO clock-drift pacing: gently stretch tick interval when >1.5 frames ahead.
  if not ws.hasRemoteFrame: return 33.3333
  if ws.smoothedAdv > 1.5'f32: return 35.5
  if ws.smoothedAdv < -1.5'f32: return 31.8
  33.3333

func currentAdvByte*(ws: WanSyncState; localFrame: int32): int8 =
  if not ws.hasRemoteFrame: return 0'i8
  let d = int64(localFrame) - int64(ws.remoteLatestFrame)
  if d > 120'i64: 120'i8 elif d < -120'i64: -120'i8 else: int8(d)

proc recordSyncHash*(ws: var WanSyncState; f: SimFrame; hash: uint64; isLocal: bool): bool =
  ## Records a local or peer-reported checksum for `f` and returns true on hash disagreement.
  ## Without a trusted reference, disagreement establishes a local-vs-peer mismatch only (#60).
  let slot = (toInt(f) div int(SyncIntervalFrames)) and (SyncSlots - 1)
  if isLocal:
    ws.localHashes[slot] = SyncHashEntry(valid: true, frame: f, hash: hash)
  else:
    ws.remoteHashes[slot] = SyncHashEntry(valid: true, frame: f, hash: hash)
  let le = ws.localHashes[slot]
  let re = ws.remoteHashes[slot]
  if le.valid and re.valid and le.frame == re.frame and le.hash != re.hash:
    if not ws.desyncDetected:
      ws.desyncDetected = true
      ws.desyncFrame = f
      ws.desyncLocalHash = le.hash
      ws.desyncRemoteHash = re.hash
      ws.desyncSource = if isLocal: smsLocalCheckAfterPeerReport else: smsPeerReportAfterLocalCheck
    return true
  result = false

func syncMismatchSourceTag*(src: SyncMismatchSource): string =
  case src
  of smsNone: "none"
  of smsLocalCheckAfterPeerReport: "local-check-vs-peer-report"
  of smsPeerReportAfterLocalCheck: "peer-report-vs-local-check"

func formatSyncMismatch*(ws: WanSyncState): string =
  if not ws.desyncDetected: return ""
  "PEER_HASH_MISMATCH@" & $ws.desyncFrame &
    " (" & syncMismatchSourceTag(ws.desyncSource) &
    "; local=" & $ws.desyncLocalHash & " peer=" & $ws.desyncRemoteHash & ")"

func formatSyncMismatchReason*(ws: WanSyncState): string =
  if not ws.desyncDetected: return ""
  "Peer-reported hash mismatch at SimFrame=" & $ws.desyncFrame &
    " (" & syncMismatchSourceTag(ws.desyncSource) &
    "; local=" & $ws.desyncLocalHash & ", peer=" & $ws.desyncRemoteHash & ")"

proc advanceConfirmedFrame*(ws: var WanSyncState; remoteKnown: ptr UncheckedArray[uint8];
                            curFrame: int32) =
  if ws.rollbackExhausted: return
  while ws.confirmedFrame + 1'i32 < curFrame and
        ws.confirmedFrame + 1'i32 < int32(MaxFramesBuf) and
        remoteKnown[int(ws.confirmedFrame + 1'i32)] != 0'u8:
    ws.confirmedFrame += 1'i32

proc sendOwnedPacket*(ws: var WanSyncState; peer: ptr ENetPeer; channelId: uint8;
                      pkt: nil ptr ENetPacket): bool =
  ## Sends `pkt` over ENet and destroys it if ENet refuses ownership (`rc < 0`, #84).
  if pkt == nil:
    ws.sendFailures += 1'u32
    return false
  let rc = enet_peer_send(peer, channelId, pkt)
  if rc < 0:
    enet_packet_destroy(pkt)
    ws.sendFailures += 1'u32
    return false
  result = true

proc maybeSendSyncCheck*(ws: var WanSyncState; session: NetSession; curFrame: int32;
                         ring: ptr UncheckedArray[ClientWorld]) =
  if session.phase != npActive: return
  let checkF = (ws.confirmedFrame div SyncIntervalFrames) * SyncIntervalFrames
  if checkF <= 0'i32 or checkF <= ws.lastSentSyncFrame: return
  if curFrame - checkF >= int32(RingSize): return
  let h = stateHash(ring[int(checkF) and RingMask])
  ws.lastSentSyncFrame = checkF
  if recordSyncHash(ws, SimFrame(uint32(checkF)), h, true):
    echo "SYNC MISMATCH: ", formatSyncMismatchReason(ws)
  var sp = SyncCheckPacket(magic: SyncCheckMagic, frame: SimFrame(uint32(checkF)), hash: h)
  let pkt = enet_packet_create(addr sp, uint(sizeof(SyncCheckPacket)), ENET_PACKET_FLAG_RELIABLE)
  if sendOwnedPacket(ws, session.peer, 1'u8, pkt):
    enet_host_flush(session.host)
  else:
    echo "WARN: enet_peer_send failed for sync check (failures=", ws.sendFailures, ")"

proc tryHandleSyncPacket*(ws: var WanSyncState; pkt: ptr ENetPacket): bool =
  let pData = pkt.data
  if pData == nil or int(pkt.dataLength) != sizeof(SyncCheckPacket): return false
  var sp = default(SyncCheckPacket)
  discard cMemcpy(addr sp, pData, csize_t(sizeof(SyncCheckPacket)))
  if sp.magic != SyncCheckMagic: return false
  if recordSyncHash(ws, sp.frame, sp.hash, false):
    echo "SYNC MISMATCH: ", formatSyncMismatchReason(ws)
  result = true

func encodeReplayProtoVer*(centerlineStart: bool = false): uint32 {.inline.} =
  result = ReplayFormatVersion
  if centerlineStart:
    result = result or ReplayFlagCenterlineStart

func replayFormatVersion*(hdr: ReplayHeader): uint32 {.inline.} =
  hdr.protoVer and ReplayVersionMask

func replayUnknownFlags*(hdr: ReplayHeader): uint32 {.inline.} =
  (hdr.protoVer and ReplayFlagsMask) and (not ReplayKnownFlagsMask)

func replayCenterlineStart*(hdr: ReplayHeader): bool {.inline.} =
  (hdr.protoVer and ReplayFlagCenterlineStart) != 0'u32

func isFiniteF32*(x: float32): bool {.inline.} =
  var v = x
  let bits = cast[ptr uint32](addr v)[]
  (bits and 0x7F800000'u32) != 0x7F800000'u32

func inSoilRange(x, lo, hi: float32): bool {.inline.} =
  isFiniteF32(x) and x >= lo and x <= hi

proc checkSoilField(name: string; val, lo, hi: float32; errMsg: var string): bool =
  if not inSoilRange(val, lo, hi):
    errMsg = "invalid soilParams." & name & "=" & $val &
             " (expected finite in [" & $lo & ", " & $hi & "])"
    return false
  result = true

proc validateSoilParams*(sp: SoilParams; errMsg: var string): bool =
  ## Fail-closed validation of replay `SoilParams` once at ingestion (#96).
  errMsg = ""
  result = checkSoilField("sinkageRate", sp.sinkageRate, SoilMinSinkage, SoilMaxSinkage, errMsg) and
           checkSoilField("bermRatio", sp.bermRatio, SoilMinBerm, SoilMaxBerm, errMsg) and
           checkSoilField("thixotropy", sp.thixotropy, SoilMinThixo, SoilMaxThixo, errMsg) and
           checkSoilField("mudDragScale", sp.mudDragScale, SoilMinDrag, SoilMaxDrag, errMsg) and
           checkSoilField("bellyDragScale", sp.bellyDragScale, SoilMinDrag, SoilMaxDrag, errMsg) and
           checkSoilField("craterRadius", sp.craterRadius, SoilMinCraterR, SoilMaxCraterR, errMsg) and
           checkSoilField("craterDepth", sp.craterDepth, SoilMinCraterD, SoilMaxCraterD, errMsg)

proc validateReplayHeader*(hdr: ReplayHeader; errMsg: var string): bool =
  ## Validates magic, format version/flags (#22, #79), frame bounds, and soil params (#96).
  errMsg = ""
  if hdr.magic != ReplayMagic:
    errMsg = "invalid .rep magic"
    return false
  let ver = replayFormatVersion(hdr)
  let badFlags = replayUnknownFlags(hdr)
  if ver != ReplayFormatVersion or badFlags != 0'u32:
    errMsg = "unsupported .rep version=" & $ver & " (unknownFlags=" & $badFlags &
             "; supported version=" & $ReplayFormatVersion & ")"
    return false
  let n = int(hdr.frameCount)
  if n <= 0 or n > MaxFramesBuf:
    errMsg = "invalid .rep frameCount=" & $n & " (expected 1.." & $MaxFramesBuf & ")"
    return false
  validateSoilParams(hdr.soilParams, errMsg)

func analyzeReplayConfirmation*(remoteKnown: ptr UncheckedArray[uint8];
                                totalFrames: int): ReplayConfirmInfo =
  ## Computes the contiguous confirmed prefix `[0 ..< confirmedPrefix]` and counts
  ## any unconfirmed predicted frames in `remoteKnown[0 ..< totalFrames]` (#36).
  result = ReplayConfirmInfo(
    totalFrames: totalFrames, confirmedPrefix: 0,
    unconfirmedCount: 0, firstUnconfirmed: -1
  )
  let lim = min(totalFrames, MaxFramesBuf)
  var prefixOpen = true
  for f in 0 ..< lim:
    if remoteKnown[f] != 0'u8:
      if prefixOpen:
        result.confirmedPrefix += 1
    else:
      prefixOpen = false
      if result.firstUnconfirmed < 0:
        result.firstUnconfirmed = f
      result.unconfirmedCount += 1

proc fileSinkWrite(ctx: nil pointer; buf: pointer; size: int): int {.nimcall.} =
  if ctx == nil: return -1
  let f = cast[ptr File](ctx)[]
  let n = f.writeBuffer(buf, size)
  if n != size or failed(f): return -1
  result = n

proc fileSinkFlush(ctx: nil pointer): bool {.nimcall.} =
  if ctx == nil: return false
  let f = cast[ptr File](ctx)[]
  flushFile(f)
  result = not failed(f)

proc fileSinkClose(ctx: nil pointer): bool {.nimcall.} =
  if ctx == nil: return false
  let f = cast[ptr File](ctx)[]
  flushFile(f)
  let ok = not failed(f)
  f.close()
  result = ok and not failed(f)

proc saveReplayToSink*(sink: ReplayWriteSink; path: string; seed: int32;
                       sp: SoilParams; i0, i1: ptr UncheckedArray[NetInput];
                       count: int; centerlineStart: bool = false): bool =
  ## Writes `.rep` header and frames via `sink`, reporting success only after
  ## header write, frame write, flush, and close all succeed (#49).
  ## Partial output policy: on failure the target path is NOT unlinked (never
  ## silently destroying a pre-existing file); callers receive `false` and a clear
  ## diagnostic, and `loadReplayFile` rejects any truncated file on read.
  var hdr = ReplayHeader(
    magic: ReplayMagic, protoVer: encodeReplayProtoVer(centerlineStart),
    seed: seed, frameCount: uint32(count), soilParams: sp
  )
  let hdrBytes = sizeof(ReplayHeader)
  let wroteHdr = sink.writeFn(sink.ctx, addr hdr, hdrBytes)
  var ok = (wroteHdr == hdrBytes)
  if not ok:
    echo "ERROR: replay header write failed (", wroteHdr, "/", hdrBytes, " B) -> ", path
  if ok:
    var frames = newSeq[ReplayFrame](count)
    for k in 0 ..< count:
      frames[k] = ReplayFrame(i0: i0[k], i1: i1[k])
    let bodyBytes = count * sizeof(ReplayFrame)
    let wroteBody = sink.writeFn(sink.ctx, addr frames[0], bodyBytes)
    if wroteBody != bodyBytes:
      echo "ERROR: replay frame write failed (", wroteBody, "/", bodyBytes, " B; file may be partial) -> ", path
      ok = false
  if ok and not sink.flushFn(sink.ctx):
    echo "ERROR: replay flush failed (file may be partial) -> ", path
    ok = false
  if not sink.closeFn(sink.ctx):
    echo "ERROR: replay close failed (file may be partial) -> ", path
    ok = false
  if ok:
    echo "Saved deterministic replay (", count, " frames, ",
         hdrBytes + count * sizeof(ReplayFrame), " B) -> ", path
  result = ok

proc saveReplayFile*(path: string; seed: int32; sp: SoilParams;
                     i0, i1: ptr UncheckedArray[NetInput]; count: int;
                     centerlineStart: bool = false): bool =
  ## Saves a `.rep` file via Nimony `std/syncio` (`writeBuffer`, `flushFile`,
  ## `failed`, `close`). `std/syncio.writeBuffer` reports OS write errors via
  ## `failed(f)` and `std/syncio.close` discards `sysClose`'s status, so we
  ## flush explicitly and inspect `failed(f)` before and after `close`.
  result = false
  if path.len == 0 or count <= 0 or count > MaxFramesBuf:
    echo "ERROR: invalid replay save arguments (path='", path, "', count=", count, ")"
    return
  var f: File = default(File)
  if not open(f, path, fmWrite):
    echo "ERROR: failed to open replay output: ", path
    return
  let sink = ReplayWriteSink(
    ctx: addr f, writeFn: fileSinkWrite,
    flushFn: fileSinkFlush, closeFn: fileSinkClose
  )
  result = saveReplayToSink(sink, path, seed, sp, i0, i1, count, centerlineStart)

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
  var errMsg = ""
  if gotHdr != sizeof(ReplayHeader):
    errMsg = "short/truncated .rep header (" & $gotHdr & "/" & $sizeof(ReplayHeader) & " B)"
  elif not validateReplayHeader(hdr, errMsg):
    discard
  if errMsg.len > 0:
    echo "ERROR: ", errMsg, " in ", path
    hdr = default(ReplayHeader)
    f.close()
    return
  let n = int(hdr.frameCount)
  frames = newSeq[ReplayFrame](n)
  let gotFrames = f.readBuffer(addr frames[0], n * sizeof(ReplayFrame))
  let readErr = failed(f)
  f.close()
  if readErr or gotFrames != n * sizeof(ReplayFrame):
    echo "ERROR: truncated .rep file (", gotFrames, "/", n * sizeof(ReplayFrame), " B): ", path
    hdr = default(ReplayHeader)
    frames = @[]
    return
  result = true
