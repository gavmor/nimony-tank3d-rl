# WAN Rollback Hardening & Matrix Verification Harness (Issues #8, #80, #82, #85, #87)
# Proves:
#   1. Deterministic WAN scenario matrix across all supported input delays (0..4) and
#      network conditions (no-loss, 5% loss/jitter baseline, higher-loss/higher-skew,
#      heavy jitter/reordering, and zero-rollback high-delay low-RTT) completes all
#      target frames, exercises injected conditions, stays within bounded rollback depth,
#      and converges bit-exact (hashA == hashB).
#   2. Deliberate 1-bit state perturbation triggers periodic 60-frame SimFrame
#      mismatch detection within 60 frames with explicit peer-report attribution.

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, game/client/wan_replay

const
  WanFrames = 1200
  MaxInFlight = 128

type
  QueuedPkt = object
    active: bool
    deliverMs: float64
    pkt: InputPacket

  WanLinkStats = object
    sent: int
    dropped: int
    jittered: int
    reordered: int

  WanScenario = object
    name: string
    frames: int
    inputDelay: int32
    oneWayMs: float64
    jitterMs: int
    lossPct: uint32
    clockRateB: float64
    seed: uint64
    maxAllowedDepth: int
    expectRollbacks: bool
    expectDrops: bool
    expectJitter: bool
    expectReorders: bool

  ScenarioResult = object
    framesA: int32
    framesB: int32
    rollbacksA: int
    rollbacksB: int
    maxDepthA: int
    maxDepthB: int
    rollbackFailed: bool
    elapsedMs: float64
    hashA: uint64
    hashB: uint64
    stats: WanLinkStats

  SimPeer = object
    slot: int
    world: ClientWorld
    prevWorld: ClientWorld
    ring: array[RingSize, ClientWorld]
    localInps: array[MaxFramesBuf, NetInput]
    remoteInps: array[MaxFramesBuf, NetInput]
    remoteKnown: array[MaxFramesBuf, uint8]
    lastRemote: NetInput
    lastRemoteFrame: int32
    audioQ: AudioQueue
    wan: WanSyncState
    clockRate: float64
    accumMs: float64
    rollbacks: int
    maxDepth: int
    rollbackFailed: bool

proc nextRng(s: var uint64): uint32 =
  s = s * 6364136223846793005'u64 + 1442695040888963407'u64
  uint32(s shr 32)

proc initSimPeer(p: var SimPeer; slot: int; inputDelay: int32; clockRate: float64) =
  p = default(SimPeer)
  p.slot = slot
  p.clockRate = clockRate
  p.lastRemoteFrame = -1'i32
  p.wan = initWanSync(inputDelay)
  initClientWorld(p.world, 0'i32)
  copyWorld(p.prevWorld, p.world)
  copyWorld(p.ring[0], p.world)
  for k in 0 ..< int(p.wan.inputDelay):
    p.remoteKnown[k] = 1'u8

proc synthInput(slot, f: int): NetInput =
  let t = float32(f) * 0.08'f32 + float32(slot) * 1.1'f32
  let lc = clampF(0.75'f32 + 0.25'f32 * float32(sin(float64(t))), -1.0'f32, 1.0'f32)
  let rc = clampF(0.75'f32 + 0.25'f32 * float32(cos(float64(t * 0.7'f32))), -1.0'f32, 1.0'f32)
  let yaw = Radians(float32(f mod 60) * 0.05'f32)
  let fire = (f == 90 + slot * 40) or (f == 450 + slot * 30)
  packInput(lc, rc, yaw, fire, false, (f mod 120) < 20)

proc enqueueWanPkt(q: var array[MaxInFlight, QueuedPkt]; pkt: InputPacket;
                   nowMs: float64; sc: WanScenario;
                   rng: var uint64; stats: var WanLinkStats) =
  stats.sent += 1
  if sc.lossPct > 0'u32 and (nextRng(rng) mod 100'u32) < sc.lossPct:
    stats.dropped += 1
    return
  var jitter = 0
  if sc.jitterMs > 0:
    let span = uint32(sc.jitterMs * 2 + 1)
    jitter = int(nextRng(rng) mod span) - sc.jitterMs
    if jitter != 0: stats.jittered += 1
  let oneWay = max(5.0, sc.oneWayMs + float64(jitter))
  for i in 0 ..< MaxInFlight:
    if not q[i].active:
      q[i] = QueuedPkt(active: true, deliverMs: nowMs + oneWay, pkt: pkt)
      return

proc unpackPeerPacket(p: var SimPeer; ipkt: InputPacket;
                      earliest: var int32; stats: var WanLinkStats) =
  if ipkt.latestFrame < 0'i32 or ipkt.latestFrame >= int32(MaxFramesBuf) or ipkt.count == 0'u8:
    return
  if p.wan.hasRemoteFrame and ipkt.latestFrame < p.wan.remoteLatestFrame:
    stats.reordered += 1
  recordRemoteFrame(p.wan, p.world.frame, ipkt.latestFrame, ipkt.advFrame)
  let cnt = min(int(ipkt.count), MaxHistory)
  for k in 0 ..< cnt:
    let f = int(ipkt.latestFrame) - k
    if f >= 0 and f < MaxFramesBuf and p.remoteKnown[f] == 0'u8:
      let rInp = ipkt.hist[k]
      if f < int(p.world.frame) and not inputsEqual(p.remoteInps[f], rInp):
        if int32(f) < earliest: earliest = int32(f)
      p.remoteInps[f] = rInp
      p.remoteKnown[f] = 1'u8
      if int32(f) > p.lastRemoteFrame:
        p.lastRemoteFrame = int32(f)
        p.lastRemote = rInp

proc deliverToPeer(p: var SimPeer; q: var array[MaxInFlight, QueuedPkt];
                   nowMs: float64; stats: var WanLinkStats) =
  var earliest = int32(1_000_000)
  for i in 0 ..< MaxInFlight:
    if q[i].active and q[i].deliverMs <= nowMs:
      q[i].active = false
      unpackPeerPacket(p, q[i].pkt, earliest, stats)
  if earliest < p.world.frame:
    if not rollbackAndResim(p.world, cast[ptr UncheckedArray[ClientWorld]](addr p.ring[0]),
                            cast[ptr UncheckedArray[NetInput]](addr p.localInps[0]),
                            cast[ptr UncheckedArray[NetInput]](addr p.remoteInps[0]),
                            p.slot, earliest, p.audioQ, p.rollbacks, p.maxDepth):
      p.rollbackFailed = true

proc stepWanPeer(p: var SimPeer; outQ: var array[MaxInFlight, QueuedPkt];
                 nowMs: float64; sc: WanScenario;
                 rng: var uint64; stats: var WanLinkStats) =
  let f = int(p.world.frame)
  if f >= sc.frames: return
  let targetF = min(f + int(p.wan.inputDelay), MaxFramesBuf - 1)
  p.localInps[targetF] = synthInput(p.slot, f)
  copyWorld(p.ring[f and RingMask], p.world)

  var pkt = default(InputPacket)
  pkt.latestFrame = int32(targetF)
  pkt.advFrame = currentAdvByte(p.wan, int32(f))
  var cnt = 0
  for k in 0 ..< MaxHistory:
    if targetF - k < 0: break
    pkt.hist[k] = p.localInps[targetF - k]
    cnt += 1
  pkt.count = uint8(cnt)
  enqueueWanPkt(outQ, pkt, nowMs, sc, rng, stats)

  let rInp = if p.remoteKnown[f] != 0'u8: p.remoteInps[f] else: p.lastRemote
  if p.remoteKnown[f] == 0'u8: p.remoteInps[f] = rInp
  let i0 = if p.slot == 0: p.localInps[f] else: rInp
  let i1 = if p.slot == 1: p.localInps[f] else: rInp
  advanceBackend(p.world, p.prevWorld, i0, i1, p.audioQ)
  p.audioQ.len = 0

proc checkCoreOutcome(sc: WanScenario; res: ScenarioResult; failReason: var string): bool =
  let completed = res.framesA == int32(sc.frames) and res.framesB == int32(sc.frames)
  let maxD = max(res.maxDepthA, res.maxDepthB)
  if not completed:
    failReason = "incomplete frames (" & $res.framesA & "/" & $res.framesB & " < " & $sc.frames & ")"
    result = false
  elif res.rollbackFailed:
    failReason = "rollback window exhausted"
    result = false
  elif res.hashA != res.hashB:
    failReason = "state hash divergence"
    result = false
  elif maxD > sc.maxAllowedDepth:
    failReason = "maxDepth " & $maxD & " > limit " & $sc.maxAllowedDepth
    result = false
  else:
    result = true

proc checkConditionOutcome(sc: WanScenario; res: ScenarioResult; failReason: var string): bool =
  let totalRb = res.rollbacksA + res.rollbacksB
  if sc.expectRollbacks and totalRb == 0:
    failReason = "expected rollbacks > 0, got 0"
    result = false
  elif (not sc.expectRollbacks) and totalRb != 0:
    failReason = "expected zero rollbacks, got " & $totalRb
    result = false
  elif sc.expectDrops and res.stats.dropped == 0:
    failReason = "expected packet drops > 0, got 0"
    result = false
  elif sc.expectJitter and res.stats.jittered == 0:
    failReason = "expected jittered packets > 0, got 0"
    result = false
  elif sc.expectReorders and res.stats.reordered == 0:
    failReason = "expected reordered packets > 0, got 0"
    result = false
  else:
    result = true

proc evaluateScenarioOutcome(sc: WanScenario; res: ScenarioResult; failReason: var string): bool =
  result = checkCoreOutcome(sc, res, failReason) and checkConditionOutcome(sc, res, failReason)

proc simulateWanScenario(sc: WanScenario): ScenarioResult =
  var pA = cast[ptr SimPeer](alloc0(sizeof(SimPeer)))
  var pB = cast[ptr SimPeer](alloc0(sizeof(SimPeer)))
  initSimPeer(pA[], 0, sc.inputDelay, 1.00)
  initSimPeer(pB[], 1, sc.inputDelay, sc.clockRateB)
  var qAtoB = default(array[MaxInFlight, QueuedPkt])
  var qBtoA = default(array[MaxInFlight, QueuedPkt])
  var rng = sc.seed
  var stats = default(WanLinkStats)
  var nowMs = 0.0
  let stepMs = 4.0
  let deadlineMs = float64(sc.frames) * 75.0

  while (int(pA.world.frame) < sc.frames or int(pB.world.frame) < sc.frames) and nowMs < deadlineMs:
    nowMs += stepMs
    deliverToPeer(pA[], qBtoA, nowMs, stats)
    deliverToPeer(pB[], qAtoB, nowMs, stats)
    pA.accumMs += stepMs * pA.clockRate
    pB.accumMs += stepMs * pB.clockRate
    let tA = effectiveTickMs(pA.wan)
    while pA.accumMs >= tA and int(pA.world.frame) < sc.frames:
      pA.accumMs -= tA
      stepWanPeer(pA[], qAtoB, nowMs, sc, rng, stats)
    let tB = effectiveTickMs(pB.wan)
    while pB.accumMs >= tB and int(pB.world.frame) < sc.frames:
      pB.accumMs -= tB
      stepWanPeer(pB[], qBtoA, nowMs, sc, rng, stats)

  for _ in 0 ..< 80:
    nowMs += 5.0
    deliverToPeer(pA[], qBtoA, nowMs, stats)
    deliverToPeer(pB[], qAtoB, nowMs, stats)

  result = ScenarioResult(
    framesA: pA.world.frame, framesB: pB.world.frame,
    rollbacksA: pA.rollbacks, rollbacksB: pB.rollbacks,
    maxDepthA: pA.maxDepth, maxDepthB: pB.maxDepth,
    rollbackFailed: pA.rollbackFailed or pB.rollbackFailed,
    elapsedMs: nowMs,
    hashA: stateHash(pA.world), hashB: stateHash(pB.world),
    stats: stats
  )
  dealloc(pB); dealloc(pA)

proc runWanScenario(sc: WanScenario): bool =
  let res = simulateWanScenario(sc)
  var reason = ""
  result = evaluateScenarioOutcome(sc, res, reason)
  let tag = if result: "PASS" else: "FAIL"
  echo "WAN [", tag, "] ", sc.name, " (", sc.frames, "f, delay=", sc.inputDelay,
       ", rtt=", int(sc.oneWayMs * 2.0), "ms+/-", sc.jitterMs, "ms, loss=", sc.lossPct,
       "%, skewB=", sc.clockRateB, "): f=", res.framesA, "/", res.framesB,
       " t=", int(res.elapsedMs), "ms RB_A=", res.rollbacksA, "(max=", res.maxDepthA,
       ") RB_B=", res.rollbacksB, "(max=", res.maxDepthB, ") drops=", res.stats.dropped,
       " jit=", res.stats.jittered, " reord=", res.stats.reordered,
       " | hashA=", res.hashA, " hashB=", res.hashB
  if not result:
    echo "  FAILURE REASON: ", reason

proc runValidatorSelfCheck(): bool =
  ## Verifies #82: incomplete frame count or missing rollbacks must fail validation.
  let sc = WanScenario(
    name: "self-check", frames: WanFrames, inputDelay: 2'i32,
    oneWayMs: 70.0, jitterMs: 25, lossPct: 5'u32, clockRateB: 1.02,
    seed: 1'u64, maxAllowedDepth: 8,
    expectRollbacks: true, expectDrops: true, expectJitter: true, expectReorders: false
  )
  var reason = ""
  let shortRes = ScenarioResult(
    framesA: 100'i32, framesB: 100'i32, rollbacksA: 5, rollbacksB: 5,
    maxDepthA: 3, maxDepthB: 3, elapsedMs: 90_000.0, hashA: 42'u64, hashB: 42'u64,
    stats: WanLinkStats(sent: 200, dropped: 10, jittered: 180)
  )
  if evaluateScenarioOutcome(sc, shortRes, reason):
    echo "FAIL [self-check]: incomplete run was falsely accepted"
    return false
  let zeroRbRes = ScenarioResult(
    framesA: int32(WanFrames), framesB: int32(WanFrames), rollbacksA: 0, rollbacksB: 0,
    maxDepthA: 0, maxDepthB: 0, elapsedMs: 40_000.0, hashA: 42'u64, hashB: 42'u64,
    stats: WanLinkStats(sent: 2400, dropped: 120, jittered: 2000)
  )
  if evaluateScenarioOutcome(sc, zeroRbRes, reason):
    echo "FAIL [self-check]: zero-rollback stress run was falsely accepted"
    return false
  result = true

proc runWanMatrix(): bool =
  # Bounds established from deterministic matrix runs across inputDelay 0..4 (RingSize=16):
  #   - Baseline (delay=2, 140ms RTT +/-25ms, 5% loss, 2% skew): observed max=4 -> bound <= 8
  #   - Delay 0 no-loss (100ms RTT +/-10ms, aligned): observed max=2 -> bound <= 6
  #   - Delay 1 5%-loss/1%-skew (120ms RTT +/-20ms): observed max=5 -> bound <= 8
  #   - Delay 3 higher-loss 8% / higher-skew 3% (150ms RTT +/-25ms): observed max=4 -> bound <= 8
  #   - Delay 4 heavy-jitter/reordering (160ms RTT +/-45ms, 5% loss, 2% skew): observed max=2 -> bound <= 8
  #   - Delay 4 low-RTT no-loss (60ms RTT +/-5ms, aligned): observed max=0 -> explicit zero-rollback bound == 0
  let scenarios = [
    WanScenario(name: "baseline-d2-5pct-2skew", frames: WanFrames, inputDelay: 2'i32,
                oneWayMs: 70.0, jitterMs: 25, lossPct: 5'u32, clockRateB: 1.02,
                seed: 0xC0FFEE123456789'u64, maxAllowedDepth: 8,
                expectRollbacks: true, expectDrops: true, expectJitter: true, expectReorders: false),
    WanScenario(name: "d0-noloss-100rtt", frames: 600, inputDelay: 0'i32,
                oneWayMs: 50.0, jitterMs: 10, lossPct: 0'u32, clockRateB: 1.00,
                seed: 0x1111222233334444'u64, maxAllowedDepth: 6,
                expectRollbacks: true, expectDrops: false, expectJitter: true, expectReorders: false),
    WanScenario(name: "d1-5pct-1skew", frames: 600, inputDelay: 1'i32,
                oneWayMs: 60.0, jitterMs: 20, lossPct: 5'u32, clockRateB: 1.01,
                seed: 0x2222333344445555'u64, maxAllowedDepth: 8,
                expectRollbacks: true, expectDrops: true, expectJitter: true, expectReorders: false),
    WanScenario(name: "d3-8pct-3skew", frames: 600, inputDelay: 3'i32,
                oneWayMs: 75.0, jitterMs: 25, lossPct: 8'u32, clockRateB: 1.03,
                seed: 0x3333444455556666'u64, maxAllowedDepth: 8,
                expectRollbacks: true, expectDrops: true, expectJitter: true, expectReorders: false),
    WanScenario(name: "d4-heavy-jitter-reorder", frames: 600, inputDelay: 4'i32,
                oneWayMs: 80.0, jitterMs: 45, lossPct: 5'u32, clockRateB: 1.02,
                seed: 0x4444555566667777'u64, maxAllowedDepth: 8,
                expectRollbacks: true, expectDrops: true, expectJitter: true, expectReorders: true),
    WanScenario(name: "d4-noloss-zero-rb", frames: 600, inputDelay: 4'i32,
                oneWayMs: 30.0, jitterMs: 5, lossPct: 0'u32, clockRateB: 1.00,
                seed: 0x5555666677778888'u64, maxAllowedDepth: 0,
                expectRollbacks: false, expectDrops: false, expectJitter: true, expectReorders: false)
  ]
  result = true
  for i in 0 ..< scenarios.len:
    if not runWanScenario(scenarios[i]):
      result = false

proc runDesyncDetectorTest(): bool =
  var wA = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var wB = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var prevA = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var prevB = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  initClientWorld(wA[], 0'i32); initClientWorld(wB[], 0'i32)
  var q = default(AudioQueue)
  var ws = initWanSync(0'i32)
  var detectedAt = -1'i32

  for f in 0 ..< 240:
    let i0 = synthInput(0, f)
    let i1 = synthInput(1, f)
    advanceBackend(wA[], prevA[], i0, i1, q)
    advanceBackend(wB[], prevB[], i0, i1, q)
    q.len = 0
    if f == 120:
      # Inject a 1-bit IEEE-754 LSB perturbation into peer B tank position
      let bits = cast[ptr uint32](addr wB.tanks[0].pos.x)
      bits[] = bits[] xor 1'u32
    if wA.frame mod SyncIntervalFrames == 0'i32:
      let sf = SimFrame(uint32(wA.frame))
      discard recordSyncHash(ws, sf, stateHash(wA[]), true)
      if recordSyncHash(ws, sf, stateHash(wB[]), false) and detectedAt < 0'i32:
        detectedAt = wA.frame

  echo "DESYNC DETECTOR (1-bit flip @f=120): detectedAt=", detectedAt,
       " ", formatSyncMismatch(ws)
  result = ws.desyncDetected and ws.desyncSource == smsPeerReportAfterLocalCheck and
           detectedAt > 120'i32 and detectedAt <= 180'i32
  dealloc(prevB); dealloc(prevA); dealloc(wB); dealloc(wA)

proc main() =
  let okSelf = runValidatorSelfCheck()
  let okWan = runWanMatrix()
  let okDesync = runDesyncDetectorTest()
  if not okSelf or not okWan or not okDesync:
    echo "WAN TEST FAILED: okSelf=", okSelf, " okWan=", okWan, " okDesync=", okDesync
    quit(1)
  echo "ALL WAN ROLLBACK MATRIX & DESYNC CHECKS PASSED!"

main()
