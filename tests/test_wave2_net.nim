# Wave 2 Batch 1 Track A Networking Regression Suite
# Focused deterministic regressions driving the live tank_client / match_coro /
# wan_replay / client_sim paths for:
#   - #87: Keep lastRemote at newest confirmed remote input after multi-frame packets
#   - #84: Handle enet_peer_send failures and destroy unqueued rollback packets
#   - #40: Keep unrelated ENet peer events out of the selected match session
#   - #25: Handle rollback-window and input-history exhaustion explicitly
#   - #54: Bound remote frame values before WAN pacing arithmetic
#   - #80: Measure simulated frame skew for WAN pacing instead of input-delay-adjusted latestFrame
#   - #59: Make detected state desync observable and actionable during an active match
#   - #60: Attribute desync alarms to the reporting peer, not an established mismatch

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, engine/net/enet, engine/net/match_coro, game/client/wan_replay, game/client/client_hud, engine/platform/sdl3_gpu
import game/client/tank_client

proc check(cond: bool; msg: string) =
  if not cond:
    echo "FAIL: ", msg
    quit(1)

proc destroyEvPkt(ev: ENetEvent) {.inline.} =
  let p = ev.packet
  if p != nil: enet_packet_destroy(p)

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

proc defaultNetCfg(delay: int = 0; maxF: int = 0): ClientConfig =
  ClientConfig(
    mode: cmHost, explicitMode: true, hostIp: "127.0.0.1", port: 17610'u16,
    roomCode: DefaultRoomCode, weightsPath: "", shaderDir: "build/shaders",
    modelPath: "", shotPath: "", shotOnPhase: "", recordPath: "",
    recordRepPath: "", playRepPath: "", inputDelay: delay,
    cdTicksOverride: 2, shotSteps: 10, maxFrames: maxF, initCam: camChase,
    headless: true, localSlot: 0
  )

proc makeInp(code: int): NetInput =
  let l = clampF(float32(code) * 0.05'f32 - 0.5'f32, -1.0'f32, 1.0'f32)
  let r = clampF(0.8'f32 - float32(code) * 0.03'f32, -1.0'f32, 1.0'f32)
  packInput(l, r, Radians(float32(code mod 20) * 0.08'f32), (code == 7), false, (code mod 4 == 0))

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

type
  LoopbackPair = object
    hostA: ptr ENetHost
    hostB: ptr ENetHost
    peerAtoB: ptr ENetPeer
    peerBtoA: ptr ENetPeer

proc connectLoopback(port: uint16; hostSlots: uint = 2'u;
                     token: uint32 = 0'u32): LoopbackPair =
  check(enet_initialize() == 0, "enet_initialize failed")
  var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: port)
  let hA = enet_host_create(addr bindAddr, hostSlots, 2'u, 0'u32, 0'u32)
  let hB = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if hA == nil or hB == nil:
    echo "FAIL: enet_host_create failed"
    quit(1)
  var dst = default(ENetAddress)
  check(enet_address_set_host(addr dst, "127.0.0.1") == 0, "enet_address_set_host failed")
  dst.port = port
  let pBtoA = enet_host_connect(hB, addr dst, 2'u, token)
  if pBtoA == nil:
    echo "FAIL: enet_host_connect failed"
    quit(1)
  var pAtoB: nil ptr ENetPeer = nil
  var connB = false
  var ev = default(ENetEvent)
  for _ in 0 ..< 200:
    while enet_host_service(hA, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT and ev.peer != nil:
        pAtoB = ev.peer
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        destroyEvPkt(ev)
    while enet_host_service(hB, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        connB = true
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        destroyEvPkt(ev)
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
                   data: pointer; sz: int; reliable: bool = false) =
  let flags = if reliable: ENET_PACKET_FLAG_RELIABLE else: 0'u32
  let pkt = enet_packet_create(data, uint(sz), flags)
  check(pkt != nil, "enet_packet_create failed")
  if pkt != nil:
    let rc = enet_peer_send(peer, ch, pkt)
    if rc < 0: enet_packet_destroy(pkt)
    check(rc == 0, "sendRawPacket enet_peer_send failed")
    enet_host_flush(host)

proc drainUntilDelivered(host: ptr ENetHost; iters: int = 12) =
  var ev = default(ENetEvent)
  for _ in 0 ..< iters:
    enet_host_flush(host)
    while enet_host_service(host, addr ev, 1'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        destroyEvPkt(ev)

# --- Test 1: Issue #87 (lastRemote stays at newest confirmed remote input) --

proc testIssue87LastRemoteNewestConfirmed() =
  echo "[Test #87] lastRemote tracks newest confirmed remote input across multi-frame/reordered packets..."
  let lp = connectLoopback(17610'u16)
  var cfg = defaultNetCfg(delay = 0)
  var app = initClientApp(cfg)
  var session = NetSession(phase: npActive, host: lp.hostA, peer: lp.peerAtoB, localPlayer: 0'u8)
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()

  var locScript = default(array[20, NetInput])
  var remScript = default(array[20, NetInput])
  for f in 0 ..< 20:
    locScript[f] = makeInp(f + 1)
    remScript[f] = makeInp(f + 10)

  # Build reference world for frames 0..9 with real remote inputs
  var refW = default(ClientWorld)
  var refPrev = default(ClientWorld)
  var refQ = default(AudioQueue)
  initClientWorld(refW, 0'i32)
  for f in 0 ..< 10:
    advanceBackend(refW, refPrev, locScript[f], remScript[f], refQ)
    refQ.len = 0

  # Advance live app to frame 10 with predicted neutral remote inputs
  for f in 0 ..< 10:
    app.localInps[f] = locScript[f]
    copyWorld(app.ring[f and RingMask], app.world[])
    app.remoteInps[f] = app.lastRemote
    advanceBackend(app.world[], app.prevWorld[], locScript[f], app.remoteInps[f], app.audioQ)
    app.audioQ.len = 0

  # Multi-frame packet covering below (8, 9), at (10), and above (11, 12) world.frame=10
  var pkt1 = makeInputPacket(12'i32, 5, 0'i8, remScript)
  let ep1 = enet_packet_create(addr pkt1, uint(sizeof(InputPacket)), 0'u32)
  check(ep1 != nil, "#87 ep1 create failed")
  var earliest = int32(1_000_000)
  if ep1 != nil:
    unpackInputPacket(ep1, app, earliest, false)
    enet_packet_destroy(ep1)
  check(app.lastRemoteFrame == 12'i32, "#87 expected lastRemoteFrame=12, got " & $app.lastRemoteFrame)
  check(inputsEqual(app.lastRemote, remScript[12]), "#87 lastRemote must equal frame 12 (newest), not oldest")
  check(earliest == 8'i32, "#87 earliest mismatch should be 8, got " & $earliest)

  # Predicting still-unknown future frame 13 via real sendAndPredictRemote uses remScript[12]
  let pred13 = sendAndPredictRemote(session, app, 13, 13, pol, bot)
  check(inputsEqual(pred13, remScript[12]), "#87 future frame 13 prediction must equal frame 12 input")

  # Late/reordered older packet covering frames 7..0 must NOT regress lastRemote
  var pktOld = makeInputPacket(7'i32, 8, 0'i8, remScript)
  let epOld = enet_packet_create(addr pktOld, uint(sizeof(InputPacket)), 0'u32)
  check(epOld != nil, "#87 epOld create failed")
  if epOld != nil:
    unpackInputPacket(epOld, app, earliest, false)
    enet_packet_destroy(epOld)
  check(app.lastRemoteFrame == 12'i32, "#87 older packet regressed lastRemoteFrame")
  check(inputsEqual(app.lastRemote, remScript[12]), "#87 older packet regressed lastRemote")
  check(earliest == 0'i32, "#87 earliest mismatch after frames 0..7 should be 0, got " & $earliest)

  # Duplicate packet must be idempotent
  let epDup = enet_packet_create(addr pkt1, uint(sizeof(InputPacket)), 0'u32)
  var earliestDup = int32(1_000_000)
  if epDup != nil:
    unpackInputPacket(epDup, app, earliestDup, false)
    enet_packet_destroy(epDup)
  check(earliestDup == int32(1_000_000), "#87 duplicate packet must not report mismatch")
  check(app.lastRemoteFrame == 12'i32 and inputsEqual(app.lastRemote, remScript[12]), "#87 duplicate not idempotent")

  # Rollback correction converges bit-exact to reference world
  let okRb = rollbackAndResim(app.world[], app.ring, app.localInps, app.remoteInps,
                              0, earliest, app.audioQ, app.rollbackCount, app.maxRollbackDepth)
  check(okRb, "#87 rollbackAndResim failed")
  check(stateHash(app.world[]) == stateHash(refW), "#87 rollback did not converge to reference hash")

  freeClientApp(app)
  closeLoopback(lp)
  echo "  PASS [#87]"

# --- Test 2: Issue #84 (enet_peer_send failure destroys unqueued packets) ---

proc onPacketFreed(pkt: ptr ENetPacket) {.cdecl.} =
  let ud = pkt.userData
  let p = cast[ptr int](ud)
  p[] += 1

proc testIssue84EnetPeerSendFailures() =
  echo "[Test #84] enet_peer_send failure destroys unqueued packets exactly once and increments sendFailures..."
  # 84a: Unconnected/reset peer fails send -> packet destroyed exactly once via freeCallback
  let lpFail = connectLoopback(17611'u16)
  enet_peer_reset(lpFail.peerAtoB)  # Forces ENET_PEER_STATE_DISCONNECTED -> enet_peer_send returns -1

  var ws = initWanSync(0'i32)
  var payload = default(InputPacket)
  var freedCount = 0
  let pkt = enet_packet_create(addr payload, uint(sizeof(InputPacket)), 0'u32)
  check(pkt != nil, "#84 enet_packet_create failed")
  if pkt != nil:
    pkt.userData = cast[pointer](addr freedCount)
    pkt.freeCallback = cast[pointer](onPacketFreed)
    let sent = sendOwnedPacket(ws, lpFail.peerAtoB, 0'u8, pkt)
    check(not sent, "#84 sendOwnedPacket should return false for reset peer")
    check(freedCount == 1, "#84 unqueued packet must be destroyed exactly once, got " & $freedCount)
    check(ws.sendFailures == 1'u32, "#84 sendFailures should increment to 1")

  # 84b: Real live sendAndPredictRemote and maybeSendSyncCheck record send failure on reset peer
  var cfg = defaultNetCfg(delay = 0)
  var app = initClientApp(cfg)
  let sessFail = NetSession(phase: npActive, host: lpFail.hostA, peer: lpFail.peerAtoB, localPlayer: 0'u8)
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()
  discard sendAndPredictRemote(sessFail, app, 0, 0, pol, bot)
  check(app.wan.sendFailures == 1'u32, "#84 sendAndPredictRemote must record send failure")

  app.world.frame = 61'i32
  app.wan.confirmedFrame = 60'i32
  app.ring[60 and RingMask].frame = 60'i32
  maybeSendSyncCheck(app.wan, sessFail, 61'i32, app.ring)
  check(app.wan.sendFailures == 2'u32, "#84 maybeSendSyncCheck must record send failure")

  freeClientApp(app)
  closeLoopback(lpFail)

  # 84c: Connected 2-peer loopback succeeds without premature caller-side destruction
  let lpOk = connectLoopback(17612'u16)
  var wsOk = initWanSync(0'i32)
  var okPayload = default(InputPacket)
  okPayload.latestFrame = 42'i32
  okPayload.count = 1'u8
  var okFreed = 0
  let okPkt = enet_packet_create(addr okPayload, uint(sizeof(InputPacket)), ENET_PACKET_FLAG_RELIABLE)
  check(okPkt != nil, "#84 okPkt create failed")
  if okPkt != nil:
    okPkt.userData = cast[pointer](addr okFreed)
    okPkt.freeCallback = cast[pointer](onPacketFreed)
    let sentOk = sendOwnedPacket(wsOk, lpOk.peerAtoB, 1'u8, okPkt)
    check(sentOk, "#84 connected sendOwnedPacket must succeed")
    check(wsOk.sendFailures == 0'u32, "#84 connected send must have 0 failures")
    check(okFreed == 0, "#84 ENet must retain ownership until packet is acknowledged/transmitted")
  enet_host_flush(lpOk.hostA)
  var recvFrame = -1'i32
  var ev = default(ENetEvent)
  for _ in 0 ..< 100:
    while enet_host_service(lpOk.hostB, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        let rp = ev.packet
        if rp != nil:
          let pData = rp.data
          if pData != nil and int(rp.dataLength) == sizeof(InputPacket):
            var got = default(InputPacket)
            discard cMemcpy(addr got, pData, csize_t(sizeof(InputPacket)))
            recvFrame = got.latestFrame
          enet_packet_destroy(rp)
    while enet_host_service(lpOk.hostA, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        destroyEvPkt(ev)
    if recvFrame == 42'i32 and okFreed == 1: break
  check(recvFrame == 42'i32, "#84 loopback receiver did not receive packet")
  check(okFreed == 1, "#84 ENet should free transmitted packet exactly once, got " & $okFreed)
  closeLoopback(lpOk)
  echo "  PASS [#84]"

# --- Test 3: Issue #40 (Unrelated ENet peer events cannot affect selected match) --

proc testIssue40UnrelatedPeerIsolation() =
  echo "[Test #40] Unrelated ENet peers cannot disrupt countdown, active, settle, or finished phases..."
  # 40a: Rejected bad-token peer disconnecting during runCountdown must NOT abort valid peer's countdown
  check(enet_initialize() == 0, "#40 enet_initialize failed")
  var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: 17613'u16)
  let hHost = enet_host_create(addr bindAddr, 2'u, 2'u, 0'u32, 0'u32)
  let hBad = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  let hGood = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if hHost == nil or hBad == nil or hGood == nil:
    echo "FAIL: #40 host create failed"
    quit(1)
  var dst = default(ENetAddress)
  check(enet_address_set_host(addr dst, "127.0.0.1") == 0, "#40 set_host failed")
  dst.port = 17613'u16
  let goodTok = computeRoomToken("room40")
  let badTok = computeRoomToken("wrong40")

  var sched = default(TickScheduler)
  var session = NetSession(phase: npOffline)
  sched.pending = delay(runHostLobby(addr sched, addr session, hHost, 5_000'i32, 2'i32, 4'i32, goodTok))
  stepScheduler(sched)

  let pBad = enet_host_connect(hBad, addr dst, 2'u, badTok)
  check(pBad != nil, "#40 bad connect failed")
  var pGood: nil ptr ENetPeer = nil
  var ev = default(ENetEvent)
  for _ in 0 ..< 15:
    discard enet_host_service(hBad, addr ev, 2'u32)
    stepScheduler(sched)
    if session.phase == npWaitingForPeer and pGood == nil:
      pGood = enet_host_connect(hGood, addr dst, 2'u, goodTok)
  check(pGood != nil, "#40 good connect failed")

  for _ in 0 ..< 80:
    while enet_host_service(hBad, addr ev, 1'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)
    while enet_host_service(hGood, addr ev, 1'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)
    stepScheduler(sched)
    if session.phase == npActive or session.phase == npTimedOut: break
  check(session.phase == npActive, "#40a rejected bad-token peer must not abort selected peer's countdown")
  enet_host_destroy(hBad)

  # 40b: During npActive, unrelated 2nd peer connects, sends bogus InputPacket + SyncCheckPacket + disconnects
  var cfg = defaultNetCfg(delay = 0, maxF = 10)
  var app = initClientApp(cfg)
  app.world.frame = 5'i32
  discard recordSyncHash(app.wan, SimFrame(60'u32), 111'u64, true)
  let hStray = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if hStray == nil:
    echo "FAIL: #40b stray host create failed"
    quit(1)
  let pStray = enet_host_connect(hStray, addr dst, 2'u, goodTok)
  check(pStray != nil, "#40b stray connect failed")
  var strayConnected = false
  for _ in 0 ..< 30:
    while enet_host_service(hStray, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT: strayConnected = true
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)
    if strayConnected and pStray != nil:
      var bogusInps = [makeInp(9), makeInp(9), makeInp(9), makeInp(9), makeInp(9), makeInp(9)]
      var bogusPkt = makeInputPacket(5'i32, 3, 0'i8, bogusInps)
      sendRawPacket(hStray, pStray, 0'u8, addr bogusPkt, sizeof(InputPacket))
      var bogusSync = SyncCheckPacket(magic: SyncCheckMagic, frame: SimFrame(60'u32), hash: 999'u64)
      sendRawPacket(hStray, pStray, 1'u8, addr bogusSync, sizeof(SyncCheckPacket), true)
      enet_peer_disconnect(pStray, 0'u32)
      enet_host_flush(hStray)
      strayConnected = false
    pumpActiveNet(session, app)
  check(session.phase == npActive and app.running, "#40b stray peer must not stop active match")
  check(app.remoteKnown[5] == 0'u8 and app.remoteKnown[4] == 0'u8, "#40b stray InputPacket must be ignored")
  check(not app.wan.desyncDetected, "#40b stray SyncCheckPacket must be ignored")
  enet_host_destroy(hStray)

  # 40b2: During settleFinalNetPackets, stray peer sending bogus InputPacket must be ignored
  let hStraySettle = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if hStraySettle == nil:
    echo "FAIL: #40b2 straySettle create failed"
    quit(1)
  let pStraySettle = enet_host_connect(hStraySettle, addr dst, 2'u, goodTok)
  var settleCfg = defaultNetCfg(delay = 0, maxF = 5)
  var gpuOff = GpuDisabled()
  if pStraySettle != nil:
    for _ in 0 ..< 10:
      while enet_host_service(hStraySettle, addr ev, 2'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_CONNECT:
          var bogusInps = [makeInp(9), makeInp(9), makeInp(9), makeInp(9), makeInp(9), makeInp(9)]
          var bogusPkt = makeInputPacket(4'i32, 3, 0'i8, bogusInps)
          sendRawPacket(hStraySettle, pStraySettle, 0'u8, addr bogusPkt, sizeof(InputPacket))
          enet_host_flush(hStraySettle)
        elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
          destroyEvPkt(ev)
  settleFinalNetPackets(settleCfg, app, session, gpuOff, nil)
  check(session.phase == npActive, "#40b2 stray peer must not abort settleFinalNetPackets")
  check(app.remoteKnown[4] == 0'u8 and app.remoteKnown[3] == 0'u8, "#40b2 stray InputPacket during settle must be ignored")
  enet_host_destroy(hStraySettle)

  # 40c: During npFinished, stray peer sending RematchMagic + disconnecting must NOT affect rematch or end session
  let hFin = session.host
  let pFin = session.peer
  session = NetSession(
    phase: npFinished, finWinner: 0'u8, finFrames: [100'i32, 120'i32],
    finOnline: true, finLocalPlayer: 0'u8, finHost: hFin, finPeer: pFin,
    finRematchReady: [false, false]
  )
  let hStray2 = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if hStray2 == nil:
    echo "FAIL: #40c stray2 create failed"
    quit(1)
  let pStray2 = enet_host_connect(hStray2, addr dst, 2'u, goodTok)
  for _ in 0 ..< 30:
    while enet_host_service(hStray2, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT and pStray2 != nil:
        var rm = RematchMagic
        sendRawPacket(hStray2, pStray2, 1'u8, addr rm, sizeof(uint32), true)
        enet_peer_disconnect(pStray2, 0'u32)
        enet_host_flush(hStray2)
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        destroyEvPkt(ev)
    discard pollFinishedRematch(session, addr sched, addr session, 2'i32)
  check(session.phase == npFinished, "#40c stray disconnect must not leave npFinished")
  check(not session.finRematchReady[1], "#40c stray RematchMagic must not mark rival ready")
  enet_host_destroy(hStray2)

  # 40d: Legitimate selected-peer disconnect in npFinished DOES transition to npTimedOut
  if pGood != nil:
    enet_peer_disconnect(pGood, 0'u32)
    enet_host_flush(hGood)
  for _ in 0 ..< 40:
    while enet_host_service(hGood, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_RECEIVE: destroyEvPkt(ev)
    discard pollFinishedRematch(session, addr sched, addr session, 2'i32)
    if session.phase == npTimedOut: break
  check(session.phase == npTimedOut, "#40d selected peer disconnect must end npFinished")
  enet_host_destroy(hGood)
  freeClientApp(app)

  # 40e: Legitimate selected-peer disconnect in npActive sets app.running = false
  let lpDisc = connectLoopback(17614'u16)
  var appD = initClientApp(cfg)
  var sessD = NetSession(phase: npActive, host: lpDisc.hostA, peer: lpDisc.peerAtoB, localPlayer: 0'u8)
  enet_peer_disconnect(lpDisc.peerBtoA, 0'u32)
  enet_host_flush(lpDisc.hostB)
  for _ in 0 ..< 40:
    drainUntilDelivered(lpDisc.hostB, 1)
    pumpActiveNet(sessD, appD)
    if not appD.running: break
  check(not appD.running, "#40e selected peer disconnect must stop active match")
  freeClientApp(appD)
  closeLoopback(lpDisc)
  echo "  PASS [#40]"

# --- Test 4: Issue #25 (Rollback-window & input-history exhaustion) ---------

proc runDepthBoundaryCase(port: uint16; advanceToFrame: int): tuple[aborted: bool, abortFrame: int32, hashEq: bool, conf: int32] =
  let lp = connectLoopback(port)
  var cfg = defaultNetCfg(delay = 0)
  var app = initClientApp(cfg)
  var session = NetSession(phase: npActive, host: lp.hostA, peer: lp.peerAtoB, localPlayer: 0'u8)

  var locInps = default(array[32, NetInput])
  var remInps = default(array[32, NetInput])
  for f in 0 ..< 32:
    locInps[f] = makeInp(f + 1)
    remInps[f] = if f < 5: makeInp(1) else: makeInp(f + 12)

  var refW = default(ClientWorld)
  var refPrev = default(ClientWorld)
  var refQ = default(AudioQueue)
  initClientWorld(refW, 0'i32)
  for f in 0 ..< advanceToFrame:
    advanceBackend(refW, refPrev, locInps[f], remInps[f], refQ)
    refQ.len = 0

  # Confirm frames 0..4; predict frames 5 ..< advanceToFrame with wrong input (remInps[0])
  app.lastRemote = remInps[0]
  app.lastRemoteFrame = 4'i32
  for f in 0 ..< advanceToFrame:
    app.localInps[f] = locInps[f]
    copyWorld(app.ring[f and RingMask], app.world[])
    if f < 5:
      app.remoteInps[f] = remInps[f]
      app.remoteKnown[f] = 1'u8
    else:
      app.remoteInps[f] = app.lastRemote
    advanceBackend(app.world[], app.prevWorld[], locInps[f], app.remoteInps[f], app.audioQ)
    app.audioQ.len = 0
  advanceConfirmedFrame(app.wan, app.remoteKnown, app.world.frame)

  # Peer B sends 2 packets supplying frames 5..14 and 15..(advanceToFrame-1)
  var p1 = makeInputPacket(14'i32, 10, 0'i8, remInps)
  var p2 = makeInputPacket(int32(advanceToFrame - 1), advanceToFrame - 15, 0'i8, remInps)
  sendRawPacket(lp.hostB, lp.peerBtoA, 0'u8, addr p1, sizeof(InputPacket), true)
  sendRawPacket(lp.hostB, lp.peerBtoA, 0'u8, addr p2, sizeof(InputPacket), true)
  for _ in 0 ..< 30:
    drainUntilDelivered(lp.hostB, 1)
    pumpActiveNet(session, app)
    if session.phase == npAborted or app.remoteKnown[5] != 0'u8: break
  advanceConfirmedFrame(app.wan, app.remoteKnown, app.world.frame)

  result = (
    aborted: session.phase == npAborted,
    abortFrame: if session.phase == npAborted: session.abortFrame else: -1'i32,
    hashEq: stateHash(app.world[]) == stateHash(refW),
    conf: app.wan.confirmedFrame
  )
  if session.phase == npAborted:
    enet_host_destroy(lp.hostB)
  else:
    closeLoopback(lp)
  freeClientApp(app)

proc testIssue25RollbackAndHistoryExhaustion() =
  echo "[Test #25] Rollback-window (depth 15 vs 16) and input-history (9 vs 10 drops + reordered in-flight)..."
  # 25a: depth = RingSize - 1 = 15 (frame 20, mismatch at 5) -> converges bit-exact
  let ok15 = runDepthBoundaryCase(17615'u16, 20)
  check(not ok15.aborted, "#25a depth=15 must NOT abort")
  check(ok15.hashEq, "#25a depth=15 must converge bit-exact to reference world")
  check(ok15.conf == 19'i32, "#25a depth=15 confirmedFrame should reach 19, got " & $ok15.conf)

  # 25b: depth = RingSize = 16 (frame 21, mismatch at 5) -> explicit npAborted, confirmedFrame stays <= 4
  let fail16 = runDepthBoundaryCase(17616'u16, 21)
  check(fail16.aborted, "#25b depth=16 must explicitly abort session")
  check(fail16.abortFrame == 5'i32, "#25b abortFrame should be 5, got " & $fail16.abortFrame)
  check(fail16.conf == 4'i32, "#25b confirmedFrame must NOT advance past uncorrected frame 5, got " & $fail16.conf)

  # 25c: 9 consecutive dropped packets (10..18 dropped, pkt 19 arrives carrying 19..10) -> converges
  let lp9 = connectLoopback(17617'u16)
  var cfg = defaultNetCfg(delay = 0)
  var app9 = initClientApp(cfg)
  var sess9 = NetSession(phase: npActive, host: lp9.hostA, peer: lp9.peerAtoB, localPlayer: 0'u8)
  var loc30 = default(array[30, NetInput])
  var rem30 = default(array[30, NetInput])
  for f in 0 ..< 30:
    loc30[f] = makeInp(f + 2)
    rem30[f] = makeInp(f + 7)
  var ref20 = default(ClientWorld)
  var refPrev = default(ClientWorld)
  var refQ = default(AudioQueue)
  initClientWorld(ref20, 0'i32)
  for f in 0 ..< 20:
    advanceBackend(ref20, refPrev, loc30[f], rem30[f], refQ)
    refQ.len = 0
  for f in 0 ..< 20:
    app9.localInps[f] = loc30[f]
    copyWorld(app9.ring[f and RingMask], app9.world[])
    if f < 10:
      app9.remoteInps[f] = rem30[f]; app9.remoteKnown[f] = 1'u8
      app9.lastRemote = rem30[f]; app9.lastRemoteFrame = int32(f)
    else:
      app9.remoteInps[f] = app9.lastRemote
    advanceBackend(app9.world[], app9.prevWorld[], loc30[f], app9.remoteInps[f], app9.audioQ)
    app9.audioQ.len = 0
  advanceConfirmedFrame(app9.wan, app9.remoteKnown, app9.world.frame)
  var pkt19 = makeInputPacket(19'i32, MaxHistory, 0'i8, rem30)  # carries 19..10 (all 10!)
  sendRawPacket(lp9.hostB, lp9.peerBtoA, 0'u8, addr pkt19, sizeof(InputPacket), true)
  for _ in 0 ..< 30:
    drainUntilDelivered(lp9.hostB, 1)
    pumpActiveNet(sess9, app9)
    if app9.remoteKnown[10] != 0'u8: break
  advanceConfirmedFrame(app9.wan, app9.remoteKnown, app9.world.frame)
  check(sess9.phase == npActive and app9.running, "#25c 9 consecutive drops must recover cleanly")
  check(app9.wan.confirmedFrame == 19'i32, "#25c confirmedFrame must reach 19")
  check(stateHash(app9.world[]) == stateHash(ref20), "#25c 9 consecutive drops must converge bit-exact")
  freeClientApp(app9)
  closeLoopback(lp9)

  # 25d: 10 consecutive dropped packets (10..19 dropped, pkt 20 arrives carrying 20..11, missing 10)
  let lp10 = connectLoopback(17618'u16)
  var app10 = initClientApp(cfg)
  var sess10 = NetSession(phase: npActive, host: lp10.hostA, peer: lp10.peerAtoB, localPlayer: 0'u8)
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()
  for f in 0 ..< 20:
    app10.localInps[f] = loc30[f]
    copyWorld(app10.ring[f and RingMask], app10.world[])
    if f < 10:
      app10.remoteInps[f] = rem30[f]; app10.remoteKnown[f] = 1'u8
      app10.lastRemote = rem30[f]; app10.lastRemoteFrame = int32(f)
    else:
      app10.remoteInps[f] = app10.lastRemote
    advanceBackend(app10.world[], app10.prevWorld[], loc30[f], app10.remoteInps[f], app10.audioQ)
    app10.audioQ.len = 0
  advanceConfirmedFrame(app10.wan, app10.remoteKnown, app10.world.frame)
  var pkt20 = makeInputPacket(20'i32, MaxHistory, 0'i8, rem30)  # carries 20..11, missing 10!
  sendRawPacket(lp10.hostB, lp10.peerBtoA, 0'u8, addr pkt20, sizeof(InputPacket), true)
  for _ in 0 ..< 30:
    drainUntilDelivered(lp10.hostB, 1)
    pumpActiveNet(sess10, app10)
    if app10.remoteKnown[20] != 0'u8: break
  check(sess10.phase == npActive, "#25d must NOT abort immediately upon receiving newer pkt 20")
  check(app10.remoteKnown[10] == 0'u8, "#25d frame 10 must remain unknown after 10 drops")
  for _ in 0 ..< 6:
    stepGameplayTick(cfg, app10, sess10, pol, bot, nil)
    check(sess10.phase == npActive, "#25d must remain npActive while frame 10 is still within RingSize")
  stepGameplayTick(cfg, app10, sess10, pol, bot, nil)
  check(sess10.phase == npAborted and not app10.running, "#25d must abort once unconfirmed gap hits RingSize")
  check(sess10.abortFrame == 10'i32 and app10.wan.rollbackExhausted, "#25d abortFrame must be missing frame 10")
  check(app10.wan.confirmedFrame == 9'i32, "#25d confirmedFrame must stay 9")
  enet_host_destroy(lp10.hostB)
  freeClientApp(app10)

  # 25e: Delayed/reordered older packet (pkt 15) arrives AFTER newer pkt 20 while within RingSize -> recovers!
  let lpReord = connectLoopback(17619'u16)
  var appR = initClientApp(cfg)
  var sessR = NetSession(phase: npActive, host: lpReord.hostA, peer: lpReord.peerAtoB, localPlayer: 0'u8)
  var ref24 = default(ClientWorld)
  initClientWorld(ref24, 0'i32)
  for f in 0 ..< 24:
    advanceBackend(ref24, refPrev, loc30[f], rem30[f], refQ)
    refQ.len = 0
  for f in 0 ..< 24:
    appR.localInps[f] = loc30[f]
    copyWorld(appR.ring[f and RingMask], appR.world[])
    if f < 10:
      appR.remoteInps[f] = rem30[f]; appR.remoteKnown[f] = 1'u8
      appR.lastRemote = rem30[f]; appR.lastRemoteFrame = int32(f)
    else:
      appR.remoteInps[f] = appR.lastRemote
    advanceBackend(appR.world[], appR.prevWorld[], loc30[f], appR.remoteInps[f], appR.audioQ)
    appR.audioQ.len = 0
  advanceConfirmedFrame(appR.wan, appR.remoteKnown, appR.world.frame)
  var pkt23 = makeInputPacket(23'i32, MaxHistory, 0'i8, rem30)
  sendRawPacket(lpReord.hostB, lpReord.peerBtoA, 0'u8, addr pkt23, sizeof(InputPacket), true)
  sendRawPacket(lpReord.hostB, lpReord.peerBtoA, 0'u8, addr pkt20, sizeof(InputPacket), true)
  for _ in 0 ..< 30:
    drainUntilDelivered(lpReord.hostB, 1)
    pumpActiveNet(sessR, appR)
    if appR.remoteKnown[11] != 0'u8: break
  check(sessR.phase == npActive and appR.remoteKnown[10] == 0'u8, "#25e should stay active waiting for delayed pkt")
  var pkt15 = makeInputPacket(15'i32, MaxHistory, 0'i8, rem30)
  sendRawPacket(lpReord.hostB, lpReord.peerBtoA, 0'u8, addr pkt15, sizeof(InputPacket), true)
  for _ in 0 ..< 30:
    drainUntilDelivered(lpReord.hostB, 1)
    pumpActiveNet(sessR, appR)
    if appR.remoteKnown[10] != 0'u8: break
  advanceConfirmedFrame(appR.wan, appR.remoteKnown, appR.world.frame)
  check(sessR.phase == npActive and appR.running, "#25e delayed reordered pkt must recover cleanly")
  check(appR.wan.confirmedFrame == 23'i32, "#25e confirmedFrame should jump to 23, got " & $appR.wan.confirmedFrame)
  check(stateHash(appR.world[]) == stateHash(ref24), "#25e delayed reordered recovery must converge bit-exact")
  freeClientApp(appR)
  closeLoopback(lpReord)
  echo "  PASS [#25]"

# --- Test 5: Issue #54 (Bound remote frame values before WAN pacing) --------

proc testIssue54RemoteFrameBounds() =
  echo "[Test #54] Malformed negative/extreme/far-future remote frames cannot corrupt pacing or overflow..."
  var cfg = defaultNetCfg(delay = 0)
  var app = initClientApp(cfg)
  app.world.frame = 10'i32

  recordRemoteFrame(app.wan, 10'i32, 10'i32, 0'i8)
  check(app.wan.hasRemoteFrame and app.wan.remoteLatestFrame == 10'i32, "#54 baseline record failed")
  let baseCount = app.wan.advCount
  let baseAdv = app.wan.smoothedAdv

  let badFrames = [
    -1'i32, -500'i32, low(int32), high(int32),
    int32(MaxFramesBuf), int32(MaxFramesBuf) + 100'i32, 5000'i32
  ]
  for bf in badFrames:
    recordRemoteFrame(app.wan, 10'i32, bf, 0'i8)
    var badPkt = default(InputPacket)
    badPkt.latestFrame = bf
    badPkt.count = 4'u8
    badPkt.hist[0] = makeInp(9)
    let ep = enet_packet_create(addr badPkt, uint(sizeof(InputPacket)), 0'u32)
    var earliest = int32(1_000_000)
    if ep != nil:
      unpackInputPacket(ep, app, earliest, false)
      enet_packet_destroy(ep)
    check(app.wan.remoteLatestFrame == 10'i32, "#54 invalid frame " & $bf & " corrupted remoteLatestFrame")
    check(app.wan.advCount == baseCount, "#54 invalid frame " & $bf & " corrupted advCount")
    check(app.wan.smoothedAdv == baseAdv, "#54 invalid frame " & $bf & " corrupted smoothedAdv")
    check(effectiveTickMs(app.wan) == 33.3333, "#54 invalid frame " & $bf & " corrupted effectiveTickMs")
    check(app.lastRemoteFrame == -1'i32, "#54 invalid frame " & $bf & " corrupted lastRemoteFrame")

  check(currentAdvByte(app.wan, high(int32)) == 120'i8, "#54 currentAdvByte high(int32) clamp failed")
  check(currentAdvByte(app.wan, low(int32)) == -120'i8, "#54 currentAdvByte low(int32) clamp failed")

  var wsNear = initWanSync(2'i32)
  recordRemoteFrame(wsNear, int32(MaxFramesBuf - 2), int32(MaxFramesBuf - 1), -1'i8)
  check(wsNear.hasRemoteFrame and wsNear.remoteLatestFrame == int32(MaxFramesBuf - 1),
        "#54 near-boundary frame must be accepted")
  check(abs(wsNear.smoothedAdv) < 0.01'f32, "#54 near-boundary smoothedAdv should be 0")

  app.world.frame = 20'i32
  var dummyInps = default(array[25, NetInput])
  for f in 0 ..< 25: dummyInps[f] = makeInp(f + 3)
  var pkt20 = makeInputPacket(20'i32, 2, 0'i8, dummyInps)
  let ep20 = enet_packet_create(addr pkt20, uint(sizeof(InputPacket)), 0'u32)
  var earliest = int32(1_000_000)
  if ep20 != nil:
    unpackInputPacket(ep20, app, earliest, false)
    enet_packet_destroy(ep20)
  check(app.wan.remoteLatestFrame == 20'i32, "#54 pkt 20 should advance remoteLatestFrame to 20")
  let advAfter20 = app.wan.advCount
  var pkt18 = makeInputPacket(18'i32, 2, 0'i8, dummyInps)
  let ep18 = enet_packet_create(addr pkt18, uint(sizeof(InputPacket)), 0'u32)
  earliest = int32(1_000_000)
  if ep18 != nil:
    unpackInputPacket(ep18, app, earliest, false)
    enet_packet_destroy(ep18)
  check(app.wan.remoteLatestFrame == 20'i32 and app.wan.advCount == advAfter20,
        "#54 reordered older pkt 18 must not regress pacing")
  check(app.remoteKnown[18] == 1'u8 and earliest == 17'i32,
        "#54 reordered older pkt 18 must still unpack inputs & report earliest mismatch")

  freeClientApp(app)
  echo "  PASS [#54]"

# --- Test 6: Issue #80 (WAN pacing measures simulated frame skew, not D) ----

type
  MiniPkt = object
    active: bool
    deliverMs: float64
    latestFrame: int32
    advFrame: int8

  PacingRes = object
    advA: float32
    advB: float32
    tickA: float64
    tickB: float64
    stretchedA: int
    shortenedA: int
    stretchedB: int
    shortenedB: int
    maxAbsSkew: int

proc runPacingSim(delay: int32; oneWayMs, rateA, rateB: float64; ticks: int): PacingRes =
  result = default(PacingRes)
  var wsA = initWanSync(delay)
  var wsB = initWanSync(delay)
  var qAB = default(array[64, MiniPkt])
  var qBA = default(array[64, MiniPkt])
  var fA, fB = 0'i32
  var accA, accB = 0.0
  var nowMs = 0.0
  while fA < int32(ticks) and fB < int32(ticks) and nowMs < 60_000.0:
    nowMs += 4.0
    for i in 0 ..< 64:
      if qBA[i].active and qBA[i].deliverMs <= nowMs:
        qBA[i].active = false
        recordRemoteFrame(wsA, fA, qBA[i].latestFrame, qBA[i].advFrame)
      if qAB[i].active and qAB[i].deliverMs <= nowMs:
        qAB[i].active = false
        recordRemoteFrame(wsB, fB, qAB[i].latestFrame, qAB[i].advFrame)
    accA += 4.0 * rateA; accB += 4.0 * rateB
    let tA = effectiveTickMs(wsA)
    let tB = effectiveTickMs(wsB)
    if fA > 30:
      if tA > 34.0: result.stretchedA += 1
      elif tA < 32.5: result.shortenedA += 1
      if tB > 34.0: result.stretchedB += 1
      elif tB < 32.5: result.shortenedB += 1
      let sk = abs(int(fA - fB))
      if sk > result.maxAbsSkew: result.maxAbsSkew = sk
    while accA >= tA and fA < int32(ticks):
      accA -= tA
      let tf = min(fA + delay, int32(MaxFramesBuf - 1))
      for i in 0 ..< 64:
        if not qAB[i].active:
          qAB[i] = MiniPkt(active: true, deliverMs: nowMs + oneWayMs,
                           latestFrame: tf, advFrame: currentAdvByte(wsA, fA))
          break
      fA += 1'i32
    while accB >= tB and fB < int32(ticks):
      accB -= tB
      let tf = min(fB + delay, int32(MaxFramesBuf - 1))
      for i in 0 ..< 64:
        if not qBA[i].active:
          qBA[i] = MiniPkt(active: true, deliverMs: nowMs + oneWayMs,
                           latestFrame: tf, advFrame: currentAdvByte(wsB, fB))
          break
      fB += 1'i32
  result.advA = wsA.smoothedAdv
  result.advB = wsB.smoothedAdv
  result.tickA = effectiveTickMs(wsA)
  result.tickB = effectiveTickMs(wsB)

proc testIssue80WanPacingSkew() =
  echo "[Test #80] GGPO pacing is neutral at inputDelay 0,1,2,4 and symmetrically corrects skew..."
  let delays = [0'i32, 1'i32, 2'i32, 4'i32]
  let lats = [0.0, 70.0]
  for lat in lats:
    for d in delays:
      let r = runPacingSim(d, lat, 1.00, 1.00, 180)
      check(abs(r.advA) < 0.25'f32 and abs(r.advB) < 0.25'f32,
            "#80a aligned delay=" & $d & " lat=" & $int(lat) & " smoothedAdv biased: " & $r.advA & "/" & $r.advB)
      check(r.tickA == 33.3333 and r.tickB == 33.3333,
            "#80a aligned delay=" & $d & " lat=" & $int(lat) & " tickMs biased: " & $r.tickA & "/" & $r.tickB)

  let skewB = runPacingSim(2'i32, 70.0, 1.00, 1.02, 600)
  check(skewB.stretchedB > 0 and skewB.shortenedA > 0,
        "#80b faster Peer B must stretch B and shorten A")
  check(skewB.maxAbsSkew <= 5, "#80b skewB grew unbounded: " & $skewB.maxAbsSkew)

  let skewA = runPacingSim(2'i32, 70.0, 1.02, 1.00, 600)
  check(skewA.stretchedA > 0 and skewA.shortenedB > 0,
        "#80c faster Peer A must stretch A and shorten B")
  check(skewA.maxAbsSkew <= 5, "#80c skewA grew unbounded: " & $skewA.maxAbsSkew)

  let lp = connectLoopback(17620'u16)
  var cfgA = defaultNetCfg(delay = 2)
  var cfgB = defaultNetCfg(delay = 2); cfgB.localSlot = 1
  var appA = initClientApp(cfgA)
  var appB = initClientApp(cfgB)
  var sessA = NetSession(phase: npActive, host: lp.hostA, peer: lp.peerAtoB, localPlayer: 0'u8)
  var sessB = NetSession(phase: npActive, host: lp.hostB, peer: lp.peerBtoA, localPlayer: 1'u8)
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()
  for _ in 0 ..< 40:
    stepGameplayTick(cfgA, appA, sessA, pol, bot, nil)
    stepGameplayTick(cfgB, appB, sessB, pol, bot, nil)
    SDL_Delay(1'u32)
  check(abs(appA.wan.smoothedAdv) <= 0.75'f32 and abs(appB.wan.smoothedAdv) <= 0.75'f32,
        "#80d live loopback delay=2 smoothedAdv biased: " & $appA.wan.smoothedAdv & "/" & $appB.wan.smoothedAdv)
  check(effectiveTickMs(appA.wan) == 33.3333 and effectiveTickMs(appB.wan) == 33.3333,
        "#80d live loopback delay=2 tickMs should be 33.3333")
  freeClientApp(appB); freeClientApp(appA)
  closeLoopback(lp)
  echo "  PASS [#80]"

# --- Test 7: Issues #59 & #60 (Observable active-match desync & attribution) -

proc testIssue59And60DesyncObservableAndAttributed() =
  echo "[Test #59/#60] Sync mismatch aborts cleanly with default-client visibility & peer-report attribution..."
  var wsUnit = initWanSync(0'i32)
  discard recordSyncHash(wsUnit, SimFrame(60'u32), 0x123456789ABCDEF0'u64, true)
  var badMagic = SyncCheckPacket(magic: 0xDEADBEEF'u32, frame: SimFrame(60'u32), hash: 0x999'u64)
  let epBadMagic = enet_packet_create(addr badMagic, uint(sizeof(SyncCheckPacket)), 0'u32)
  if epBadMagic != nil:
    check(not tryHandleSyncPacket(wsUnit, epBadMagic), "#60 wrong-magic sync packet must be ignored")
    enet_packet_destroy(epBadMagic)
  var shortBuf = 0x53594E43'u32
  let epShort = enet_packet_create(addr shortBuf, uint(sizeof(uint32)), 0'u32)
  if epShort != nil:
    check(not tryHandleSyncPacket(wsUnit, epShort), "#60 truncated sync packet must be ignored")
    enet_packet_destroy(epShort)
  check(not wsUnit.desyncDetected and wsUnit.desyncSource == smsNone, "#60 malformed packets must not trigger alarm")

  var samePkt = SyncCheckPacket(magic: SyncCheckMagic, frame: SimFrame(60'u32), hash: 0x123456789ABCDEF0'u64)
  let epSame = enet_packet_create(addr samePkt, uint(sizeof(SyncCheckPacket)), 0'u32)
  if epSame != nil:
    check(tryHandleSyncPacket(wsUnit, epSame), "#60 valid same-hash sync packet should be handled")
    enet_packet_destroy(epSame)
  check(not wsUnit.desyncDetected and wsUnit.desyncSource == smsNone, "#60 matching peer hash must stay silent")

  let lp = connectLoopback(17621'u16)
  var cfgA = defaultNetCfg(delay = 0)
  var cfgB = defaultNetCfg(delay = 0); cfgB.localSlot = 1
  var appA = initClientApp(cfgA)
  var appB = initClientApp(cfgB)
  var sessA = NetSession(phase: npActive, host: lp.hostA, peer: lp.peerAtoB, localPlayer: 0'u8)
  var sessB = NetSession(phase: npActive, host: lp.hostB, peer: lp.peerBtoA, localPlayer: 1'u8)
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()

  for _ in 0 ..< 62:
    stepGameplayTick(cfgA, appA, sessA, pol, bot, nil)
    stepGameplayTick(cfgB, appB, sessB, pol, bot, nil)
    SDL_Delay(1'u32)
  check(sessA.phase == npActive and not appA.wan.desyncDetected, "#59/#60 matching 60f sync should stay active")

  let h120 = stateHash(appA.world[])
  discard recordSyncHash(appA.wan, SimFrame(120'u32), h120, true)
  var bogusSync = SyncCheckPacket(magic: SyncCheckMagic, frame: SimFrame(120'u32), hash: h120 xor 0xFF'u64)
  sendRawPacket(lp.hostB, lp.peerBtoA, 1'u8, addr bogusSync, sizeof(SyncCheckPacket), true)
  for _ in 0 ..< 30:
    drainUntilDelivered(lp.hostB, 1)
    stepGameplayTick(cfgA, appA, sessA, pol, bot, nil)
    if sessA.phase == npAborted: break

  check(sessA.phase == npAborted and not appA.running, "#59 peer hash mismatch must leave npActive -> npAborted")
  check(sessA.abortFrame == 120'i32, "#59 abortFrame must be 120, got " & $sessA.abortFrame)
  check(appA.wan.desyncDetected and appA.wan.desyncSource == smsPeerReportAfterLocalCheck,
        "#60 must attribute mismatch to peer report after local check")
  check(appA.telem.desyncDetected and appA.telem.desyncFrame == 120'i32,
        "#59 telemetry must record desyncDetected & desyncFrame=120")

  let title = formatWindowTitle(appA, sessA, 0)
  check(containsSub(title, "ABORTED@f=120") and containsSub(title, "Peer-reported hash mismatch"),
        "#59/#60 default client window title must expose attributed mismatch & frame: " & title)
  let summary = formatDoneSummary(appA, sessA, "")
  check(containsSub(summary, "PEER_HASH_MISMATCH@120") and
        containsSub(summary, "peer-report-vs-local-check") and
        containsSub(summary, "ABORTED@f=120"),
        "#59/#60 DONE summary must expose attributed mismatch & abort: " & summary)

  enet_host_destroy(lp.hostB)
  freeClientApp(appB); freeClientApp(appA)

  let lp2 = connectLoopback(17622'u16)
  var appL = initClientApp(cfgA)
  var sessL = NetSession(phase: npActive, host: lp2.hostA, peer: lp2.peerAtoB, localPlayer: 0'u8)
  let cleanHash = stateHash(appL.world[])
  discard recordSyncHash(appL.wan, SimFrame(60'u32), cleanHash, false)
  copyWorld(appL.ring[60 and RingMask], appL.world[])
  let bits = cast[ptr uint32](addr appL.ring[60 and RingMask].tanks[0].pos.x)
  bits[] = bits[] xor 1'u32
  appL.world.frame = 61'i32
  for f in 0 ..< 61: appL.remoteKnown[f] = 1'u8
  appL.wan.confirmedFrame = 60'i32
  stepGameplayTick(cfgA, appL, sessL, pol, bot, nil)
  check(sessL.phase == npAborted and sessL.abortFrame == 60'i32, "#60c local check mismatch must abort at 60")
  check(appL.wan.desyncSource == smsLocalCheckAfterPeerReport, "#60c must attribute local-check-vs-peer-report")
  let sumL = formatDoneSummary(appL, sessL, "")
  check(containsSub(sumL, "local-check-vs-peer-report"), "#60c summary missing provenance: " & sumL)
  enet_host_destroy(lp2.hostB)
  freeClientApp(appL)
  echo "  PASS [#59/#60]"

proc main() =
  testIssue87LastRemoteNewestConfirmed()
  testIssue84EnetPeerSendFailures()
  testIssue40UnrelatedPeerIsolation()
  testIssue25RollbackAndHistoryExhaustion()
  testIssue54RemoteFrameBounds()
  testIssue80WanPacingSkew()
  testIssue59And60DesyncObservableAndAttributed()
  echo "ALL WAVE 2 TRACK A NETWORKING REGRESSION TESTS PASSED!"

main()
