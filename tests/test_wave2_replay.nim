# Wave 2 Batch 2 Track A Replay Regression Suite
# Exercises the live wan_replay / tank_client / client_sim paths for:
#   - #22: Replay compatibility policy, unsupported version/flag rejection, & malformed files
#   - #36: Replay recording semantics with delayed-confirmed vs genuinely unconfirmed remote inputs
#   - #49: Truthful replay write/flush/close failure reporting, partial-file policy, & CLI exit code
#   - #79: Centerline-start initial world selection preserved in deterministic replay round-trip
#   - #96: Fail-closed SoilParams header validation (NaN/Inf/out-of-range) before applying to playback

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, engine/net/enet, engine/net/match_coro, game/client/wan_replay, game/client/client_hud, engine/platform/sdl3_gpu
import game/client/tank_client

proc cSystem(cmd: cstring): cint {.importc: "system", header: "<stdlib.h>".}
proc cRemove(path: cstring): cint {.importc: "remove", header: "<stdio.h>".}

proc check(cond: bool; msg: string) =
  if not cond:
    echo "FAIL: ", msg
    quit(1)

proc f32FromBits(bits: uint32): float32 =
  var b = bits
  cast[ptr float32](addr b)[]

proc fileExists(path: string): bool =
  var f: File = default(File)
  if open(f, path, fmRead):
    f.close()
    return true
  result = false

proc removeIfExists(path: string) =
  var p = path
  discard cRemove(toCString(p))

proc runShellStatus(cmd: string): int =
  var c = cmd
  int(cSystem(toCString(c)))

proc containsSub(haystack, needle: string): bool =
  if needle.len == 0: return true
  if needle.len > haystack.len: return false
  for i in 0 .. (haystack.len - needle.len):
    var matched = true
    for j in 0 ..< needle.len:
      if haystack[i + j] != needle[j]:
        matched = false
        break
    if matched: return true
  result = false

proc readLogText(path: string): string =
  try: result = readFile(path)
  except: result = ""

proc makeInp(code: int): NetInput =
  let l = clampF(float32(code) * 0.04'f32 - 0.3'f32, -1.0'f32, 1.0'f32)
  let r = clampF(0.75'f32 - float32(code) * 0.02'f32, -1.0'f32, 1.0'f32)
  packInput(l, r, Radians(float32(code mod 24) * 0.06'f32), (code == 8), false, (code mod 5 == 0))

proc makeInputPacket(latestFrame: int32; count: int; adv: int8;
                     inps: openArray[NetInput]): InputPacket =
  result = default(InputPacket)
  result.latestFrame = latestFrame
  result.count = uint8(min(count, MaxHistory))
  result.advFrame = adv
  for k in 0 ..< int(result.count):
    let idx = int(latestFrame) - k
    if idx >= 0 and idx < inps.len:
      result.hist[k] = inps[idx]

proc defaultCfg(mode: ClientMode = cmSpectate; localSlot: int = 0;
                maxF: int = 0; recPath: string = ""; playPath: string = ""): ClientConfig =
  ClientConfig(
    mode: mode, explicitMode: true, hostIp: "127.0.0.1", port: 17650'u16,
    roomCode: DefaultRoomCode, weightsPath: "", shaderDir: "build/shaders",
    modelPath: "", shotPath: "", shotOnPhase: "", recordPath: "",
    recordRepPath: recPath, playRepPath: playPath, inputDelay: 0,
    cdTicksOverride: 2, shotSteps: 10, maxFrames: maxF, initCam: camChase,
    headless: true, localSlot: localSlot
  )

proc writeRawBytes(path: string; p: pointer; n: int) =
  var f: File = default(File)
  check(open(f, path, fmWrite), "writeRawBytes open failed: " & path)
  if n > 0:
    discard f.writeBuffer(p, n)
  flushFile(f)
  check(not failed(f), "writeRawBytes flush failed: " & path)
  f.close()

proc writeRawReplayFixture(path: string; hdr: ReplayHeader; frames: openArray[ReplayFrame];
                           truncateBodyBytes: int = -1) =
  var f: File = default(File)
  check(open(f, path, fmWrite), "writeRawReplayFixture open failed: " & path)
  var h = hdr
  discard f.writeBuffer(addr h, sizeof(ReplayHeader))
  if frames.len > 0:
    var buf = newSeq[ReplayFrame](frames.len)
    for i in 0 ..< frames.len: buf[i] = frames[i]
    let totalBody = frames.len * sizeof(ReplayFrame)
    let writeLen = if truncateBodyBytes >= 0: min(truncateBodyBytes, totalBody) else: totalBody
    if writeLen > 0:
      discard f.writeBuffer(addr buf[0], writeLen)
  flushFile(f)
  check(not failed(f), "writeRawReplayFixture flush failed: " & path)
  f.close()

proc playbackAndHash(path: string): tuple[ok: bool, frames: int, hash: uint64, clStart: bool, sp: SoilParams] =
  var cfg = defaultCfg(playPath = path)
  var app = initClientApp(cfg)
  let ok = initReplayPlayback(cfg, app)
  if not ok:
    result = (false, 0, 0'u64, false, app.world.soilParams)
    freeClientApp(app)
    return
  var sess = NetSession(phase: npOffline)
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()
  while app.running:
    stepGameplayTick(cfg, app, sess, pol, bot, nil)
  result = (true, int(app.world.frame), stateHash(app.world[]), app.worldCenterlineStart, app.world.soilParams)
  freeClientApp(app)

proc destroyEvPkt(ev: ENetEvent) {.inline.} =
  let p = ev.packet
  if p != nil: enet_packet_destroy(p)

type
  LoopbackPair = object
    hostA: ptr ENetHost
    hostB: ptr ENetHost
    peerAtoB: ptr ENetPeer
    peerBtoA: ptr ENetPeer

proc connectLoopback(port: uint16): LoopbackPair =
  check(enet_initialize() == 0, "enet_initialize failed")
  var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: port)
  let hA = enet_host_create(addr bindAddr, 2'u, 2'u, 0'u32, 0'u32)
  let hB = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if hA == nil or hB == nil:
    echo "FAIL: enet_host_create failed"
    quit(1)
  var dst = default(ENetAddress)
  check(enet_address_set_host(addr dst, "127.0.0.1") == 0, "enet_address_set_host failed")
  dst.port = port
  let pBtoA = enet_host_connect(hB, addr dst, 2'u, 0'u32)
  if pBtoA == nil:
    echo "FAIL: enet_host_connect failed"
    quit(1)
  var pAtoB: nil ptr ENetPeer = nil
  var connB = false
  var ev = default(ENetEvent)
  for _ in 0 ..< 200:
    while enet_host_service(hA, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT and ev.peer != nil: pAtoB = ev.peer
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)
    while enet_host_service(hB, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT: connB = true
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)
    if pAtoB != nil and connB: break
  let pA = pAtoB
  if pA == nil or not connB:
    echo "FAIL: loopback handshake timed out"
    quit(1)
  result = LoopbackPair(hostA: hA, hostB: hB, peerAtoB: pA, peerBtoA: pBtoA)

proc closeLoopback(lp: LoopbackPair) =
  enet_host_destroy(lp.hostB)
  enet_host_destroy(lp.hostA)
  enet_deinitialize()

proc sendRawPacket(host: ptr ENetHost; peer: ptr ENetPeer; ch: uint8;
                   data: pointer; sz: int; reliable: bool = true) =
  let flags = if reliable: ENET_PACKET_FLAG_RELIABLE else: 0'u32
  let pkt = enet_packet_create(data, uint(sz), flags)
  check(pkt != nil, "enet_packet_create failed")
  if pkt != nil:
    let rc = enet_peer_send(peer, ch, pkt)
    if rc < 0: enet_packet_destroy(pkt)
    check(rc == 0, "sendRawPacket failed")
    enet_host_flush(host)

proc drainHost(host: ptr ENetHost; iters: int = 8) =
  var ev = default(ENetEvent)
  for _ in 0 ..< iters:
    enet_host_flush(host)
    while enet_host_service(host, addr ev, 1'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)

# --- Test 1: Issue #22 (Replay compatibility & malformed files) -------------

proc testIssue22VersionAndFormat() =
  echo "[Test #22] Replay format version compatibility, unsupported versions, and malformed fixtures..."
  check(sizeof(ReplayHeader) == 44, "#22 ReplayHeader layout must stay 44 bytes, got " & $sizeof(ReplayHeader))
  check(ReplayFormatVersion == 1'u32, "#22 ReplayFormatVersion expected 1")

  # Valid 12-frame v1 legacy fixture (protoVer = 1, centerlineStart = false)
  var frames = newSeq[ReplayFrame](12)
  var refW = default(ClientWorld)
  var refPrev = default(ClientWorld)
  var refQ = default(AudioQueue)
  initClientWorld(refW, 0'i32, false)
  for f in 0 ..< 12:
    frames[f] = ReplayFrame(i0: makeInp(f + 1), i1: makeInp(f + 9))
    advanceBackend(refW, refPrev, frames[f].i0, frames[f].i1, refQ)
    refQ.len = 0
  let expectedHash = stateHash(refW)

  let validPath = "build/test_w2_22_valid.rep"
  let validHdr = ReplayHeader(
    magic: ReplayMagic, protoVer: 1'u32, seed: 0'i32,
    frameCount: 12'u32, soilParams: defaultSoilParams()
  )
  writeRawReplayFixture(validPath, validHdr, frames)

  var loadedHdr = default(ReplayHeader)
  var loadedFrames: seq[ReplayFrame] = @[]
  check(loadReplayFile(validPath, loadedHdr, loadedFrames), "#22 valid v1 fixture must load")
  check(loadedFrames.len == 12 and replayFormatVersion(loadedHdr) == 1'u32, "#22 loaded header mismatch")
  let pb = playbackAndHash(validPath)
  check(pb.ok and pb.frames == 12 and pb.hash == expectedHash, "#22 valid v1 playback hash mismatch")

  # Unsupported versions & unknown flags
  let badVers = [0'u32, 2'u32, 99'u32, 0x0002_0001'u32, 0xFFFF_FFFF'u32]
  let badVerPath = "build/test_w2_22_badver.rep"
  for bv in badVers:
    var h = validHdr
    h.protoVer = bv
    writeRawReplayFixture(badVerPath, h, frames)
    var lh = default(ReplayHeader)
    var lf: seq[ReplayFrame] = @[]
    check(not loadReplayFile(badVerPath, lh, lf), "#22 unsupported protoVer=" & $bv & " must fail load")
    check(lf.len == 0 and lh.magic == 0'u32, "#22 failed load must clear outputs")
    var cfg = defaultCfg(playPath = badVerPath)
    var app = initClientApp(cfg)
    let beforeHash = stateHash(app.world[])
    check(not initReplayPlayback(cfg, app), "#22 initReplayPlayback must reject protoVer=" & $bv)
    check(not app.repMode and app.repFrames.len == 0 and stateHash(app.world[]) == beforeHash,
          "#22 rejected replay must not enter repMode or mutate world")
    freeClientApp(app)

  # CLI exit status + diagnostic check on unsupported version fixture (if build/tank_client exists)
  if fileExists("build/tank_client"):
    var h2 = validHdr
    h2.protoVer = 2'u32
    writeRawReplayFixture(badVerPath, h2, frames)
    let log22 = "build/test_w2_22_cli.log"
    let rc = runShellStatus("./build/tank_client --play-rep:" & badVerPath & " --headless > " & log22 & " 2>&1")
    let out22 = readLogText(log22)
    removeIfExists(log22)
    check(rc != 0, "#22 CLI --play-rep with unsupported version must exit non-zero")
    check(containsSub(out22, "unsupported .rep version=2"), "#22 CLI must emit unsupported version diagnostic")
    check(not containsSub(out22, "DONE |"), "#22 CLI must not run playback after version rejection")

  # Short / truncated header, empty file, bad magic, zero & over-limit frame counts, truncated payload
  let badPath = "build/test_w2_22_corrupt.rep"
  var emptyByte = 0'u8
  writeRawBytes(badPath, addr emptyByte, 0)
  check(not loadReplayFile(badPath, loadedHdr, loadedFrames), "#22 empty file must be rejected")

  var shortHdr = default(array[20, uint8])
  writeRawBytes(badPath, addr shortHdr[0], 20)
  check(not loadReplayFile(badPath, loadedHdr, loadedFrames), "#22 short header (20B) must be rejected")

  var badMagicHdr = validHdr
  badMagicHdr.magic = 0xDEADBEEF'u32
  writeRawReplayFixture(badPath, badMagicHdr, frames)
  check(not loadReplayFile(badPath, loadedHdr, loadedFrames), "#22 bad magic must be rejected")

  var zeroCntHdr = validHdr
  zeroCntHdr.frameCount = 0'u32
  writeRawReplayFixture(badPath, zeroCntHdr, @[])
  check(not loadReplayFile(badPath, loadedHdr, loadedFrames), "#22 frameCount=0 must be rejected")

  var overCntHdr = validHdr
  overCntHdr.frameCount = uint32(MaxFramesBuf + 1)
  writeRawReplayFixture(badPath, overCntHdr, frames)
  check(not loadReplayFile(badPath, loadedHdr, loadedFrames), "#22 frameCount>MaxFramesBuf must be rejected")

  writeRawReplayFixture(badPath, validHdr, frames, truncateBodyBytes = 4 * sizeof(ReplayFrame) + 3)
  check(not loadReplayFile(badPath, loadedHdr, loadedFrames), "#22 truncated frame payload must be rejected")
  check(loadedFrames.len == 0, "#22 truncated payload must leave frames empty")

  check(not loadReplayFile("build/does_not_exist_w2_22.rep", loadedHdr, loadedFrames),
        "#22 missing file must be rejected")

  removeIfExists(validPath)
  removeIfExists(badVerPath)
  removeIfExists(badPath)
  echo "  PASS [#22]"

# --- Test 2: Issue #36 (Recording with delayed vs unconfirmed remote inputs) -

proc simulatePartialRemoteOnline(port: uint16; maxF: int; totalF, confirmedLive: int;
                                 sendDelayedAtEnd: bool; repPath: string;
                                 expectedRefHash: var uint64;
                                 expectedPrefixHash: var uint64;
                                 outStatus: var ReplayRecordStatus): bool =
  var locInps = newSeq[NetInput](totalF)
  var remInps = newSeq[NetInput](totalF)
  for f in 0 ..< totalF:
    locInps[f] = makeInp(f + 2)
    remInps[f] = makeInp(f + 17)

  var refW = default(ClientWorld)
  var refPrev = default(ClientWorld)
  var refQ = default(AudioQueue)
  initClientWorld(refW, 0'i32, false)
  for f in 0 ..< totalF:
    advanceBackend(refW, refPrev, locInps[f], remInps[f], refQ)
    refQ.len = 0
    if f + 1 == confirmedLive:
      expectedPrefixHash = stateHash(refW)
  expectedRefHash = stateHash(refW)

  let lp = connectLoopback(port)
  var cfg = defaultCfg(mode = cmHost, localSlot = 0, maxF = maxF, recPath = repPath)
  var app = initClientApp(cfg)
  var session = NetSession(phase: npActive, host: lp.hostA, peer: lp.peerAtoB, localPlayer: 0'u8)

  # Simulate frames 0..<totalF with only 0..<confirmedLive known live
  for f in 0 ..< totalF:
    app.localInps[f] = locInps[f]
    copyWorld(app.ring[f and RingMask], app.world[])
    if f < confirmedLive:
      app.remoteInps[f] = remInps[f]
      app.remoteKnown[f] = 1'u8
      app.lastRemote = remInps[f]
      app.lastRemoteFrame = int32(f)
    else:
      app.remoteInps[f] = app.lastRemote
    advanceBackend(app.world[], app.prevWorld[], locInps[f], app.remoteInps[f], app.audioQ)
    app.audioQ.len = 0
  advanceConfirmedFrame(app.wan, app.remoteKnown, app.world.frame)

  if sendDelayedAtEnd:
    let remain = totalF - confirmedLive
    var pkt = makeInputPacket(int32(totalF - 1), remain, 0'i8, remInps)
    sendRawPacket(lp.hostB, lp.peerBtoA, 0'u8, addr pkt, sizeof(InputPacket), true)
    drainHost(lp.hostB, 4)

  var gpuOff = GpuDisabled()
  settleFinalNetPackets(cfg, app, session, gpuOff, nil)
  result = saveRecordedReplay(cfg, app, outStatus)

  freeClientApp(app)
  closeLoopback(lp)

proc testIssue36UnconfirmedRemoteInputs() =
  echo "[Test #36] Replay recording settles delayed inputs and guards unconfirmed remote frames..."
  # 36a: Delayed-but-confirmed remote inputs with maxFrames > 0
  let p36a = "build/test_w2_36a.rep"
  removeIfExists(p36a)
  var refHashA, preHashA = 0'u64
  var stA = rrsSkipped
  let okA = simulatePartialRemoteOnline(17651'u16, 12, 12, 8, true, p36a, refHashA, preHashA, stA)
  check(okA and stA == rrsConfirmedFull, "#36a delayed maxFrames settle should yield rrsConfirmedFull")
  let pbA = playbackAndHash(p36a)
  check(pbA.ok and pbA.frames == 12 and pbA.hash == refHashA,
        "#36a settled replay must reproduce exact 12-frame reference hash")

  # 36b: Delayed-but-confirmed remote inputs with normal non-maxFrames path (maxFrames == 0)
  let p36b = "build/test_w2_36b.rep"
  removeIfExists(p36b)
  var refHashB, preHashB = 0'u64
  var stB = rrsSkipped
  let okB = simulatePartialRemoteOnline(17652'u16, 0, 12, 8, true, p36b, refHashB, preHashB, stB)
  check(okB and stB == rrsConfirmedFull, "#36b delayed non-maxFrames settle should yield rrsConfirmedFull")
  let pbB = playbackAndHash(p36b)
  check(pbB.ok and pbB.frames == 12 and pbB.hash == refHashB,
        "#36b non-maxFrames settled replay must reproduce exact 12-frame reference hash")

  # 36c: Genuinely unconfirmed trailing remote inputs (early disconnect / absent final packets)
  let p36c = "build/test_w2_36c.rep"
  removeIfExists(p36c)
  var refHashC, preHashC = 0'u64
  var stC = rrsSkipped
  let okC = simulatePartialRemoteOnline(17653'u16, 0, 15, 10, false, p36c, refHashC, preHashC, stC)
  check(okC and stC == rrsConfirmedPrefix,
        "#36c unconfirmed trailing frames must save confirmed prefix with rrsConfirmedPrefix")
  let pbC = playbackAndHash(p36c)
  check(pbC.ok and pbC.frames == 10 and pbC.hash == preHashC,
        "#36c confirmed-prefix replay must contain 10 frames and match frame-10 reference hash")
  check(pbC.hash != refHashC, "#36c frame-10 prefix hash should differ from frame-15 hash")

  # 36d: Confirmation gap in middle (frames 0..4 confirmed, 5 unconfirmed, 6..9 confirmed)
  let p36d = "build/test_w2_36d.rep"
  removeIfExists(p36d)
  var cfgD = defaultCfg(mode = cmHost, localSlot = 0, recPath = p36d)
  var appD = initClientApp(cfgD)
  var ref5 = default(ClientWorld)
  var refPrev = default(ClientWorld)
  var refQ = default(AudioQueue)
  initClientWorld(ref5, 0'i32, false)
  for f in 0 ..< 10:
    let li = makeInp(f + 1); let ri = makeInp(f + 11)
    appD.localInps[f] = li; appD.remoteInps[f] = ri
    appD.remoteKnown[f] = if f == 5: 0'u8 else: 1'u8
    advanceBackend(appD.world[], appD.prevWorld[], li, ri, appD.audioQ)
    appD.audioQ.len = 0
    if f < 5:
      advanceBackend(ref5, refPrev, li, ri, refQ)
      refQ.len = 0
  let infoD = analyzeReplayConfirmation(appD.remoteKnown, int(appD.world.frame))
  check(infoD.confirmedPrefix == 5 and infoD.unconfirmedCount == 1 and infoD.firstUnconfirmed == 5,
        "#36d gap analysis mismatch")
  var stD = rrsSkipped
  check(saveRecordedReplay(cfgD, appD, stD) and stD == rrsConfirmedPrefix,
        "#36d mid-stream unconfirmed gap must truncate to contiguous prefix 0..<5")
  let pbD = playbackAndHash(p36d)
  check(pbD.ok and pbD.frames == 5 and pbD.hash == stateHash(ref5),
        "#36d mid-stream prefix replay must match frame-5 reference hash")
  freeClientApp(appD)

  # 36e: Zero confirmed frames (frame 0 itself unconfirmed) -> skipped, no file created
  let p36e = "build/test_w2_36e.rep"
  removeIfExists(p36e)
  var cfgE = defaultCfg(mode = cmHost, localSlot = 0, recPath = p36e)
  var appE = initClientApp(cfgE)
  for f in 0 ..< 5:
    appE.localInps[f] = makeInp(f)
    appE.remoteInps[f] = default(NetInput)
    appE.remoteKnown[f] = 0'u8
    advanceBackend(appE.world[], appE.prevWorld[], appE.localInps[f], appE.remoteInps[f], appE.audioQ)
    appE.audioQ.len = 0
  var stE = rrsSkipped
  check(not saveRecordedReplay(cfgE, appE, stE) and stE == rrsNoConfirmed,
        "#36e zero confirmed frames must return false with rrsNoConfirmed")
  check(not fileExists(p36e), "#36e zero confirmed frames must not create a .rep file")
  freeClientApp(appE)

  # 36f: Join slot (localSlot == 1) preserves canonical (i0, i1) input slot ordering
  let p36f = "build/test_w2_36f.rep"
  removeIfExists(p36f)
  var cfgF = defaultCfg(mode = cmJoin, localSlot = 1, recPath = p36f)
  var appF = initClientApp(cfgF)
  for f in 0 ..< 10:
    let p0Inp = makeInp(f + 3); let p1Inp = makeInp(f + 20)
    appF.remoteInps[f] = p0Inp; appF.localInps[f] = p1Inp
    appF.remoteKnown[f] = 1'u8
    advanceBackend(appF.world[], appF.prevWorld[], p0Inp, p1Inp, appF.audioQ)
    appF.audioQ.len = 0
  let hashF = stateHash(appF.world[])
  var stF = rrsSkipped
  check(saveRecordedReplay(cfgF, appF, stF) and stF == rrsConfirmedFull, "#36f slot 1 save failed")
  let pbF = playbackAndHash(p36f)
  check(pbF.ok and pbF.frames == 10 and pbF.hash == hashF, "#36f slot 1 replay hash mismatch")
  freeClientApp(appF)

  removeIfExists(p36a); removeIfExists(p36b); removeIfExists(p36c)
  removeIfExists(p36d); removeIfExists(p36e); removeIfExists(p36f)
  echo "  PASS [#36]"

# --- Test 3: Issue #49 (Replay write failure reporting & partial-file policy) -

type
  MockSinkState = object
    failOnWriteCall: int
    shortBytes: int
    writeCalls: int
    failFlush: bool
    failClose: bool
    closed: bool
    backingOpen: bool
    backingFile: File

proc mockSinkWrite(ctx: nil pointer; buf: pointer; size: int): int {.nimcall.} =
  if ctx == nil: return -1
  let st = cast[ptr MockSinkState](ctx)
  st.writeCalls += 1
  if st.writeCalls == st.failOnWriteCall:
    if st.backingOpen and st.shortBytes > 0:
      let n = min(st.shortBytes, size)
      discard st.backingFile.writeBuffer(buf, n)
      flushFile(st.backingFile)
      return n
    return -1
  if st.backingOpen:
    discard st.backingFile.writeBuffer(buf, size)
  result = size

proc mockSinkFlush(ctx: nil pointer): bool {.nimcall.} =
  if ctx == nil: return false
  let st = cast[ptr MockSinkState](ctx)
  if st.backingOpen: flushFile(st.backingFile)
  result = not st.failFlush

proc mockSinkClose(ctx: nil pointer): bool {.nimcall.} =
  if ctx == nil: return false
  let st = cast[ptr MockSinkState](ctx)
  st.closed = true
  if st.backingOpen:
    st.backingFile.close()
    st.backingOpen = false
  result = not st.failClose

proc testIssue49WriteFailures() =
  echo "[Test #49] Replay recording reports open/header/frame/flush/close failures and CLI exit status..."
  var inps0 = default(array[600, NetInput])
  var inps1 = default(array[600, NetInput])
  for i in 0 ..< 600:
    inps0[i] = makeInp(i + 1)
    inps1[i] = makeInp(i + 5)
  let p0 = cast[ptr UncheckedArray[NetInput]](addr inps0[0])
  let p1 = cast[ptr UncheckedArray[NetInput]](addr inps1[0])
  let sp = defaultSoilParams()

  # 49a: Unwritable / nonexistent parent dir & directory target
  let badPath = "/nonexistent_dir_w2_49/out.rep"
  check(not saveReplayFile(badPath, 0'i32, sp, p0, p1, 10), "#49a unwritable path must return false")
  check(not saveReplayFile("build", 0'i32, sp, p0, p1, 10), "#49b directory target must return false")

  # 49b: maybeSaveReplay / saveRecordedReplay surfaces write failure as rrsWriteFailed
  var cfgBad = defaultCfg(mode = cmSpectate, recPath = "build")
  var appBad = initClientApp(cfgBad)
  appBad.localInps[0] = inps0[0]; appBad.remoteInps[0] = inps1[0]; appBad.remoteKnown[0] = 1'u8
  advanceBackend(appBad.world[], appBad.prevWorld[], inps0[0], inps1[0], appBad.audioQ)
  var stBad = rrsSkipped
  check(not saveRecordedReplay(cfgBad, appBad, stBad) and stBad == rrsWriteFailed,
        "#49b directory path must surface rrsWriteFailed")
  check(not maybeSaveReplay(cfgBad, appBad), "#49b maybeSaveReplay must return false on write error")
  freeClientApp(appBad)

  # 49c: Real Linux /dev/full ENOSPC (both buffered flush failure and >8KB immediate write failure)
  if fileExists("/dev/full"):
    check(not saveReplayFile("/dev/full", 0'i32, sp, p0, p1, 8),
          "#49c small write to /dev/full must fail on flush")
    check(not saveReplayFile("/dev/full", 0'i32, sp, p0, p1, 600),
          "#49c large (>8KB) write to /dev/full must fail on frame write")

  # 49d: Deterministic test seam covering header fail, frame fail + partial-file policy, flush fail, close fail
  var stHdr = MockSinkState(failOnWriteCall: 1, shortBytes: 12)
  let sinkHdr = ReplayWriteSink(ctx: addr stHdr, writeFn: mockSinkWrite,
                                flushFn: mockSinkFlush, closeFn: mockSinkClose)
  check(not saveReplayToSink(sinkHdr, "mock://hdr", 0'i32, sp, p0, p1, 10),
        "#49d header write failure must return false")
  check(stHdr.closed and stHdr.writeCalls == 1, "#49d header failure must still close sink and skip frame write")

  let partialPath = "build/test_w2_49_partial.rep"
  removeIfExists(partialPath)
  var stBody = MockSinkState(failOnWriteCall: 2, shortBytes: 24)
  check(open(stBody.backingFile, partialPath, fmWrite), "#49d partial backing open failed")
  stBody.backingOpen = true
  let sinkBody = ReplayWriteSink(ctx: addr stBody, writeFn: mockSinkWrite,
                                 flushFn: mockSinkFlush, closeFn: mockSinkClose)
  check(not saveReplayToSink(sinkBody, partialPath, 0'i32, sp, p0, p1, 10),
        "#49d frame write failure must return false")
  check(stBody.closed, "#49d frame failure must close sink")
  check(fileExists(partialPath), "#49d explicit partial-file policy: failed write must not unlink path")
  var lh = default(ReplayHeader)
  var lf: seq[ReplayFrame] = @[]
  check(not loadReplayFile(partialPath, lh, lf), "#49d partial file on disk must be rejected by loadReplayFile")

  var stFlush = MockSinkState(failFlush: true)
  let sinkFlush = ReplayWriteSink(ctx: addr stFlush, writeFn: mockSinkWrite,
                                  flushFn: mockSinkFlush, closeFn: mockSinkClose)
  check(not saveReplayToSink(sinkFlush, "mock://flush", 0'i32, sp, p0, p1, 10),
        "#49d flush failure must return false")
  check(stFlush.closed, "#49d flush failure must close sink")

  var stClose = MockSinkState(failClose: true)
  let sinkClose = ReplayWriteSink(ctx: addr stClose, writeFn: mockSinkWrite,
                                  flushFn: mockSinkFlush, closeFn: mockSinkClose)
  check(not saveReplayToSink(sinkClose, "mock://close", 0'i32, sp, p0, p1, 10),
        "#49d close failure must return false")
  check(stClose.closed, "#49d close failure must invoke close")

  # 49e: Pre-existing file is not destroyed when saveReplayFile rejects invalid arguments
  let sentinelPath = "build/test_w2_49_sentinel.rep"
  var sentinelByte = 0x5A'u8
  writeRawBytes(sentinelPath, addr sentinelByte, 1)
  check(not saveReplayFile(sentinelPath, 0'i32, sp, p0, p1, 0), "#49e count=0 must return false")
  check(fileExists(sentinelPath), "#49e pre-existing file must remain untouched on invalid count")

  # 49f: Real CLI exits non-zero when --record-rep targets a directory or unwritable path
  if fileExists("build/tank_client"):
    let logDir = "build/test_w2_49_dir.log"
    let rcDir = runShellStatus("./build/tank_client --spectate --headless --max-frames:5 --record-rep:build > " & logDir & " 2>&1")
    let outDir = readLogText(logDir)
    removeIfExists(logDir)
    check(rcDir != 0, "#49f CLI --record-rep:build (directory) must exit non-zero")
    check(containsSub(outDir, "ERROR: replay recording failed") and not containsSub(outDir, "Saved deterministic replay"),
          "#49f CLI directory target must report failure and never claim success")
    let logBad = "build/test_w2_49_bad.log"
    let rcBad = runShellStatus("./build/tank_client --spectate --headless --max-frames:5 --record-rep:/nonexistent_dir_w2_49/x.rep > " & logBad & " 2>&1")
    let outBad = readLogText(logBad)
    removeIfExists(logBad)
    check(rcBad != 0, "#49f CLI --record-rep:<unwritable> must exit non-zero")
    check(containsSub(outBad, "ERROR: replay recording failed") and not containsSub(outBad, "Saved deterministic replay"),
          "#49f CLI unwritable target must report failure and never claim success")

  removeIfExists(partialPath)
  removeIfExists(sentinelPath)
  echo "  PASS [#49]"

# --- Test 4: Issue #79 (Centerline-start preserved in deterministic replay) --

proc testIssue79CenterlineStartReplay() =
  echo "[Test #79] Centerline-start initial world selection round-trips bit-exact in .rep..."
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()

  # 79a: Toggle centerlineStart via real handleKeyDown(SDL_SCANCODE_G) in offline mode
  let repCl = "build/test_w2_79_cl.rep"
  removeIfExists(repCl)
  var cfgCl = defaultCfg(mode = cmSpectate, maxF = 60, recPath = repCl)
  var appCl = initClientApp(cfgCl)
  var sessCl = NetSession(phase: npOffline)
  var ke = default(SDL_KeyboardEvent)
  ke.scancode = cint(SDL_SCANCODE_G)
  ke.repeat = false
  handleKeyDown(addr ke, appCl, cfgCl, nil, nil)
  check(appCl.tuning.centerlineStart and appCl.worldCenterlineStart,
        "#79a G key must enable centerlineStart and record worldCenterlineStart")
  check(abs(appCl.world.tanks[0].pos.x - 31.5'f32) < 0.01'f32 and
        abs(appCl.world.tanks[0].pos.z - 11.0'f32) < 0.01'f32,
        "#79a centerline-start tank 0 spawn mismatch")
  for _ in 0 ..< 60:
    stepGameplayTick(cfgCl, appCl, sessCl, pol, bot, nil)
  let hashCl = stateHash(appCl.world[])
  var stCl = rrsSkipped
  check(saveRecordedReplay(cfgCl, appCl, stCl) and stCl == rrsConfirmedFull, "#79a centerline save failed")

  var hdrCl = default(ReplayHeader)
  var frCl: seq[ReplayFrame] = @[]
  check(loadReplayFile(repCl, hdrCl, frCl), "#79a centerline load failed")
  check(replayCenterlineStart(hdrCl) and replayFormatVersion(hdrCl) == 1'u32 and
        replayUnknownFlags(hdrCl) == 0'u32, "#79a header centerline flag/version mismatch")

  let pbCl = playbackAndHash(repCl)
  check(pbCl.ok and pbCl.clStart and pbCl.frames == 60 and pbCl.hash == hashCl,
        "#79a centerline replay must match recorded world bit-exact")

  # Verify that playing those exact same frames WITHOUT centerlineStart diverges!
  var wrongW = default(ClientWorld)
  var wrongPrev = default(ClientWorld)
  var wrongQ = default(AudioQueue)
  initClientWorld(wrongW, 0'i32, false)
  for f in 0 ..< frCl.len:
    advanceBackend(wrongW, wrongPrev, frCl[f].i0, frCl[f].i1, wrongQ)
    wrongQ.len = 0
  check(stateHash(wrongW) != hashCl, "#79a default spawn must differ from centerline-start spawn")
  freeClientApp(appCl)

  # 79b: Default centerlineStart=false writes exact legacy protoVer == 1'u32 and matches bit-exact
  let repDef = "build/test_w2_79_def.rep"
  removeIfExists(repDef)
  var cfgDef = defaultCfg(mode = cmSpectate, maxF = 60, recPath = repDef)
  var appDef = initClientApp(cfgDef)
  var sessDef = NetSession(phase: npOffline)
  for _ in 0 ..< 60:
    stepGameplayTick(cfgDef, appDef, sessDef, pol, bot, nil)
  let hashDef = stateHash(appDef.world[])
  check(maybeSaveReplay(cfgDef, appDef), "#79b default save failed")
  var hdrDef = default(ReplayHeader)
  var frDef: seq[ReplayFrame] = @[]
  check(loadReplayFile(repDef, hdrDef, frDef), "#79b default load failed")
  check(hdrDef.protoVer == 1'u32 and not replayCenterlineStart(hdrDef),
        "#79b default recording must emit legacy protoVer == 1")
  let pbDef = playbackAndHash(repDef)
  check(pbDef.ok and (not pbDef.clStart) and pbDef.hash == hashDef, "#79b default replay hash mismatch")
  freeClientApp(appDef)

  # 79c: Flipping app.tuning.centerlineStart mid-match without resetting does NOT corrupt recorded flag
  let repMid = "build/test_w2_79_mid.rep"
  removeIfExists(repMid)
  var cfgMid = defaultCfg(mode = cmSpectate, maxF = 40, recPath = repMid)
  var appMid = initClientApp(cfgMid)
  var sessMid = NetSession(phase: npOffline)
  for _ in 0 ..< 20:
    stepGameplayTick(cfgMid, appMid, sessMid, pol, bot, nil)
  appMid.tuning.centerlineStart = true  # UI toggled without resetMatchWorld
  for _ in 0 ..< 20:
    stepGameplayTick(cfgMid, appMid, sessMid, pol, bot, nil)
  let hashMid = stateHash(appMid.world[])
  check(maybeSaveReplay(cfgMid, appMid), "#79c mid-toggle save failed")
  let pbMid = playbackAndHash(repMid)
  check(pbMid.ok and (not pbMid.clStart) and pbMid.hash == hashMid,
        "#79c mid-match tuning toggle without reset must preserve actual world init flag")
  freeClientApp(appMid)

  # 79d: Non-zero seed + centerlineStart=true + custom SoilParams round-trip
  let repSeed = "build/test_w2_79_seed.rep"
  removeIfExists(repSeed)
  var cfgSeed = defaultCfg(mode = cmSpectate, maxF = 30, recPath = repSeed)
  var appSeed = initClientApp(cfgSeed)
  let customSp = SoilParams(
    sinkageRate: 0.045'f32, bermRatio: 0.30'f32, thixotropy: 0.40'f32,
    mudDragScale: 1.75'f32, bellyDragScale: 1.40'f32,
    craterRadius: 4.5'f32, craterDepth: 1.10'f32
  )
  initClientWorld(appSeed.world[], 77'i32, true)
  appSeed.world.soilParams = customSp
  appSeed.worldSeed = 77'i32
  appSeed.worldCenterlineStart = true
  copyWorld(appSeed.prevWorld[], appSeed.world[])
  var sessSeed = NetSession(phase: npOffline)
  for _ in 0 ..< 30:
    stepGameplayTick(cfgSeed, appSeed, sessSeed, pol, bot, nil)
  let hashSeed = stateHash(appSeed.world[])
  check(maybeSaveReplay(cfgSeed, appSeed), "#79d seeded centerline save failed")
  let pbSeed = playbackAndHash(repSeed)
  check(pbSeed.ok and pbSeed.clStart and pbSeed.hash == hashSeed,
        "#79d seeded + centerline + custom soil replay hash mismatch")
  freeClientApp(appSeed)

  removeIfExists(repCl); removeIfExists(repDef); removeIfExists(repMid); removeIfExists(repSeed)
  echo "  PASS [#79]"

# --- Test 5: Issue #96 (Replay header SoilParams validation) ----------------

proc makeBadSoilCase(idx: int): tuple[label: string, sp: SoilParams] =
  var sp = defaultSoilParams()
  let qnan = f32FromBits(0x7FC00000'u32)
  let pinf = f32FromBits(0x7F800000'u32)
  let ninf = f32FromBits(0xFF800000'u32)
  case idx
  of 0: sp.sinkageRate = qnan; return ("sinkageRate=NaN", sp)
  of 1: sp.craterRadius = qnan; return ("craterRadius=NaN", sp)
  of 2: sp.mudDragScale = pinf; return ("mudDragScale=+Inf", sp)
  of 3: sp.bellyDragScale = ninf; return ("bellyDragScale=-Inf", sp)
  of 4: sp.sinkageRate = -0.01'f32; return ("sinkageRate=-0.01", sp)
  of 5: sp.sinkageRate = 0.001'f32; return ("sinkageRate<min", sp)
  of 6: sp.sinkageRate = 0.50'f32; return ("sinkageRate>max", sp)
  of 7: sp.bermRatio = -0.05'f32; return ("bermRatio<0", sp)
  of 8: sp.bermRatio = 0.90'f32; return ("bermRatio>max", sp)
  of 9: sp.thixotropy = -0.10'f32; return ("thixotropy<0", sp)
  of 10: sp.thixotropy = 1.20'f32; return ("thixotropy>max", sp)
  of 11: sp.mudDragScale = 0.05'f32; return ("mudDragScale<min", sp)
  of 12: sp.mudDragScale = 5.0'f32; return ("mudDragScale>max", sp)
  of 13: sp.bellyDragScale = -0.5'f32; return ("bellyDragScale<min", sp)
  of 14: sp.bellyDragScale = 9.0'f32; return ("bellyDragScale>max", sp)
  of 15: sp.craterRadius = 0.5'f32; return ("craterRadius<min", sp)
  of 16: sp.craterRadius = 12.0'f32; return ("craterRadius>max", sp)
  of 17: sp.craterDepth = 0.05'f32; return ("craterDepth<min", sp)
  else: sp.craterDepth = 5.0'f32; return ("craterDepth>max", sp)

proc soilParamsEqual(a, b: SoilParams): bool =
  a.sinkageRate == b.sinkageRate and a.bermRatio == b.bermRatio and
  a.thixotropy == b.thixotropy and a.mudDragScale == b.mudDragScale and
  a.bellyDragScale == b.bellyDragScale and a.craterRadius == b.craterRadius and
  a.craterDepth == b.craterDepth

proc testIssue96SoilParamsValidation() =
  echo "[Test #96] Replay header SoilParams rejects NaN/Inf/out-of-range before applying and accepts valid bounds..."
  var frames = newSeq[ReplayFrame](10)
  for f in 0 ..< 10:
    frames[f] = ReplayFrame(i0: makeInp(f + 2), i1: makeInp(f + 8))

  let badPath = "build/test_w2_96_bad.rep"
  for idx in 0 ..< 19:
    let tc = makeBadSoilCase(idx)
    let hdr = ReplayHeader(
      magic: ReplayMagic, protoVer: encodeReplayProtoVer(false),
      seed: 0'i32, frameCount: 10'u32, soilParams: tc.sp
    )
    writeRawReplayFixture(badPath, hdr, frames)
    var lh = default(ReplayHeader)
    var lf: seq[ReplayFrame] = @[]
    check(not loadReplayFile(badPath, lh, lf), "#96 loadReplayFile must reject " & tc.label)

    var cfg = defaultCfg(playPath = badPath)
    var app = initClientApp(cfg)
    let origSp = app.world.soilParams
    check(not initReplayPlayback(cfg, app), "#96 initReplayPlayback must reject " & tc.label)
    check(not app.repMode, "#96 rejected fixture must not enable repMode: " & tc.label)
    check(soilParamsEqual(app.world.soilParams, origSp),
          "#96 rejected fixture must not apply bad SoilParams to world: " & tc.label)
    freeClientApp(app)

  # CLI exit status + diagnostic check on NaN SoilParams fixture
  if fileExists("build/tank_client"):
    let nanTc = makeBadSoilCase(0)
    let nanHdr = ReplayHeader(
      magic: ReplayMagic, protoVer: encodeReplayProtoVer(false),
      seed: 0'i32, frameCount: 10'u32, soilParams: nanTc.sp
    )
    writeRawReplayFixture(badPath, nanHdr, frames)
    let log96 = "build/test_w2_96_cli.log"
    let rc = runShellStatus("./build/tank_client --play-rep:" & badPath & " --headless > " & log96 & " 2>&1")
    let out96 = readLogText(log96)
    removeIfExists(log96)
    check(rc != 0, "#96 CLI --play-rep with NaN SoilParams must exit non-zero")
    check(containsSub(out96, "invalid soilParams.sinkageRate"), "#96 CLI must report invalid soilParams diagnostic")
    check(not containsSub(out96, "DONE |"), "#96 CLI must not run playback after SoilParams rejection")

  # Valid min-bound and max-bound SoilParams are accepted and applied verbatim
  let validBounds = [
    SoilParams(sinkageRate: SoilMinSinkage, bermRatio: SoilMinBerm, thixotropy: SoilMinThixo,
               mudDragScale: SoilMinDrag, bellyDragScale: SoilMinDrag,
               craterRadius: SoilMinCraterR, craterDepth: SoilMinCraterD),
    SoilParams(sinkageRate: SoilMaxSinkage, bermRatio: SoilMaxBerm, thixotropy: SoilMaxThixo,
               mudDragScale: SoilMaxDrag, bellyDragScale: SoilMaxDrag,
               craterRadius: SoilMaxCraterR, craterDepth: SoilMaxCraterD)
  ]
  let okPath = "build/test_w2_96_ok.rep"
  for bi in 0 ..< validBounds.len:
    let sp = validBounds[bi]
    var refW = default(ClientWorld)
    var refPrev = default(ClientWorld)
    var refQ = default(AudioQueue)
    initClientWorld(refW, 0'i32, false)
    refW.soilParams = sp
    for f in 0 ..< 10:
      advanceBackend(refW, refPrev, frames[f].i0, frames[f].i1, refQ)
      refQ.len = 0
    let hdr = ReplayHeader(
      magic: ReplayMagic, protoVer: encodeReplayProtoVer(false),
      seed: 0'i32, frameCount: 10'u32, soilParams: sp
    )
    writeRawReplayFixture(okPath, hdr, frames)
    let pb = playbackAndHash(okPath)
    check(pb.ok and soilParamsEqual(pb.sp, sp) and pb.hash == stateHash(refW),
          "#96 valid boundary SoilParams case " & $bi & " must load verbatim and match hash")

  removeIfExists(badPath)
  removeIfExists(okPath)
  echo "  PASS [#96]"

proc main() =
  testIssue22VersionAndFormat()
  testIssue36UnconfirmedRemoteInputs()
  testIssue49WriteFailures()
  testIssue79CenterlineStartReplay()
  testIssue96SoilParamsValidation()
  echo "ALL WAVE 2 BATCH 2 TRACK A REPLAY REGRESSIONS PASSED (#22, #36, #49, #79, #96)!"

main()
