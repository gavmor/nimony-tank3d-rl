# WAN Rollback Hardening Verification Harness (Issue #8)
# Proves:
#   1. 1,200-frame WAN simulation (140 ms RTT +/- 25 ms jitter, 5% packet loss,
#      2% clock skew, inputDelay=2, GGPO frame-advantage pacing) stays within
#      maxRollbackDepth <= 8 and converges bit-exact (hashA == hashB).
#   2. Deliberate 1-bit state perturbation triggers periodic 60-frame SimFrame
#      desync detection within 60 frames.

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import tank3d_core, client_sim, wan_replay

const
  WanFrames = 1200
  WanInputDelay = 2'i32
  MaxInFlight = 128

type
  QueuedPkt = object
    active: bool
    deliverMs: float64
    pkt: InputPacket

  SimPeer = object
    slot: int
    world: ClientWorld
    prevWorld: ClientWorld
    ring: array[RingSize, ClientWorld]
    localInps: array[MaxFramesBuf, NetInput]
    remoteInps: array[MaxFramesBuf, NetInput]
    remoteKnown: array[MaxFramesBuf, uint8]
    lastRemote: NetInput
    audioQ: AudioQueue
    wan: WanSyncState
    clockRate: float64
    accumMs: float64
    rollbacks: int
    maxDepth: int

proc nextRng(s: var uint64): uint32 =
  s = s * 6364136223846793005'u64 + 1442695040888963407'u64
  uint32(s shr 32)

proc initSimPeer(p: var SimPeer; slot: int; clockRate: float64) =
  p = default(SimPeer)
  p.slot = slot
  p.clockRate = clockRate
  p.wan = initWanSync(WanInputDelay)
  initClientWorld(p.world, 0'i32)
  copyWorld(p.prevWorld, p.world)
  copyWorld(p.ring[0], p.world)
  for k in 0 ..< int(WanInputDelay):
    p.remoteKnown[k] = 1'u8

proc synthInput(slot, f: int): NetInput =
  let t = float32(f) * 0.08'f32 + float32(slot) * 1.1'f32
  let lc = clampF(0.75'f32 + 0.25'f32 * float32(sin(float64(t))), -1.0'f32, 1.0'f32)
  let rc = clampF(0.75'f32 + 0.25'f32 * float32(cos(float64(t * 0.7'f32))), -1.0'f32, 1.0'f32)
  let yaw = Radians(float32(f mod 60) * 0.05'f32)
  let fire = (f == 90 + slot * 40) or (f == 450 + slot * 30)
  packInput(lc, rc, yaw, fire, false, (f mod 120) < 20)

proc enqueueWanPkt(q: var array[MaxInFlight, QueuedPkt]; pkt: InputPacket;
                   nowMs: float64; rng: var uint64) =
  if (nextRng(rng) mod 100'u32) < 5'u32: return  # 5% packet loss
  let jitter = float64(int(nextRng(rng) mod 51'u32) - 25)  # +/- 25 ms
  let oneWay = max(15.0, 70.0 + jitter)                    # 140 ms RTT mean
  for i in 0 ..< MaxInFlight:
    if not q[i].active:
      q[i] = QueuedPkt(active: true, deliverMs: nowMs + oneWay, pkt: pkt)
      return

proc deliverToPeer(p: var SimPeer; q: var array[MaxInFlight, QueuedPkt]; nowMs: float64) =
  var earliest = int32(1_000_000)
  for i in 0 ..< MaxInFlight:
    if q[i].active and q[i].deliverMs <= nowMs:
      q[i].active = false
      let ipkt = q[i].pkt
      recordRemoteFrame(p.wan, p.world.frame, ipkt.latestFrame)
      let cnt = min(int(ipkt.count), MaxHistory)
      for k in 0 ..< cnt:
        let f = int(ipkt.latestFrame) - k
        if f >= 0 and f < MaxFramesBuf and p.remoteKnown[f] == 0'u8:
          let rInp = ipkt.hist[k]
          if f < int(p.world.frame) and not inputsEqual(p.remoteInps[f], rInp):
            if int32(f) < earliest: earliest = int32(f)
          p.remoteInps[f] = rInp
          p.remoteKnown[f] = 1'u8
          if f >= int(p.world.frame) - 1: p.lastRemote = rInp
  if earliest < p.world.frame:
    discard rollbackAndResim(p.world, cast[ptr UncheckedArray[ClientWorld]](addr p.ring[0]),
                             cast[ptr UncheckedArray[NetInput]](addr p.localInps[0]),
                             cast[ptr UncheckedArray[NetInput]](addr p.remoteInps[0]),
                             p.slot, earliest, p.audioQ, p.rollbacks, p.maxDepth)

proc stepWanPeer(p: var SimPeer; outQ: var array[MaxInFlight, QueuedPkt];
                 nowMs: float64; rng: var uint64) =
  let f = int(p.world.frame)
  if f >= WanFrames: return
  let targetF = min(f + int(WanInputDelay), MaxFramesBuf - 1)
  p.localInps[targetF] = synthInput(p.slot, f)
  copyWorld(p.ring[f and RingMask], p.world)

  var pkt = default(InputPacket)
  pkt.latestFrame = int32(targetF)
  var cnt = 0
  for k in 0 ..< MaxHistory:
    if targetF - k < 0: break
    pkt.hist[k] = p.localInps[targetF - k]
    cnt += 1
  pkt.count = uint8(cnt)
  enqueueWanPkt(outQ, pkt, nowMs, rng)

  let rInp = if p.remoteKnown[f] != 0'u8: p.remoteInps[f] else: p.lastRemote
  if p.remoteKnown[f] == 0'u8: p.remoteInps[f] = rInp
  let i0 = if p.slot == 0: p.localInps[f] else: rInp
  let i1 = if p.slot == 1: p.localInps[f] else: rInp
  advanceBackend(p.world, p.prevWorld, i0, i1, p.audioQ)
  p.audioQ.len = 0

proc runWanStressTest(): bool =
  var pA = cast[ptr SimPeer](alloc0(sizeof(SimPeer)))
  var pB = cast[ptr SimPeer](alloc0(sizeof(SimPeer)))
  initSimPeer(pA[], 0, 1.00)
  initSimPeer(pB[], 1, 1.02)  # 2% clock skew!
  var qAtoB = default(array[MaxInFlight, QueuedPkt])
  var qBtoA = default(array[MaxInFlight, QueuedPkt])
  var rng = 0xC0FFEE123456789'u64
  var nowMs = 0.0
  let stepMs = 4.0

  while (pA.world.frame < WanFrames or pB.world.frame < WanFrames) and nowMs < 90_000.0:
    nowMs += stepMs
    deliverToPeer(pA[], qBtoA, nowMs)
    deliverToPeer(pB[], qAtoB, nowMs)
    pA.accumMs += stepMs * pA.clockRate
    pB.accumMs += stepMs * pB.clockRate
    let tA = effectiveTickMs(pA.wan)
    while pA.accumMs >= tA and pA.world.frame < WanFrames:
      pA.accumMs -= tA
      stepWanPeer(pA[], qAtoB, nowMs, rng)
    let tB = effectiveTickMs(pB.wan)
    while pB.accumMs >= tB and pB.world.frame < WanFrames:
      pB.accumMs -= tB
      stepWanPeer(pB[], qBtoA, nowMs, rng)

  for _ in 0 ..< 80:
    nowMs += 5.0
    deliverToPeer(pA[], qBtoA, nowMs)
    deliverToPeer(pB[], qAtoB, nowMs)

  let hA = stateHash(pA.world)
  let hB = stateHash(pB.world)
  let maxD = max(pA.maxDepth, pB.maxDepth)
  echo "WAN 1200f (140ms RTT +/-25ms, 5% loss, 2% skew, delay=", WanInputDelay, "): ",
       "RB_A=", pA.rollbacks, "(max=", pA.maxDepth, ") RB_B=", pB.rollbacks, "(max=", pB.maxDepth, ")",
       " | hashA=", hA, " hashB=", hB
  result = (hA == hB) and (maxD <= 8)
  dealloc(pB); dealloc(pA)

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
       " local=", ws.desyncLocalHash, " remote=", ws.desyncRemoteHash
  result = ws.desyncDetected and detectedAt > 120'i32 and detectedAt <= 180'i32
  dealloc(prevB); dealloc(prevA); dealloc(wB); dealloc(wA)

proc main() =
  let okWan = runWanStressTest()
  let okDesync = runDesyncDetectorTest()
  if not okWan or not okDesync:
    echo "WAN TEST FAILED: okWan=", okWan, " okDesync=", okDesync
    quit(1)
  echo "ALL WAN ROLLBACK & DESYNC CHECKS PASSED!"

main()
