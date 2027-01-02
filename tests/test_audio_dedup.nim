# Wave 2 Batch 1 Track B Regression & Reachability Suite — Issue #55
# Verifies:
#   1. Reachability of same-owner, same-frame dual HE impacts under `client_sim`
#      (grounded fixed-pitch vs valid-NetInput elevated trajectory with fireCd=42, life=84).
#   2. Seeded `ClientWorld` producer + headless `AudioEngine` drain for two same-owner
#      `evHeImpact` at distinct positions on the same `SimFrame` (plus 2-owner control & hash parity).
#   3. Two distinct `evCannonFire` on the same `SimFrame` (both 2-owner & same-owner distinct pos).
#   4. Rollback re-delivery suppression via actual `rollbackAndResim`, perturbed post-drain
#      re-delivery, in-batch multi-frame rollback, and back-to-back in-batch resim.
#   5. Match restart (`resetAudioWatermarks`) re-enabling frame 0 and lower frames.
#   6. Bounded fixed-capacity `AudioQueue` & `VoicePool` wraparound (> 6 voices).

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, game/client/audio_engine

proc testFail(msg: string) =
  echo "FAIL: ", msg
  quit(1)

proc check(cond: bool; msg: string) =
  if not cond:
    testFail(msg)

proc drainHeadless(a: var AudioEngine; q: var AudioQueue) =
  drainAudioQueue(a, q, 0, v3(32.0'f32, 6.0'f32, 24.0'f32),
                  v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))

proc countQueueKind(q: AudioQueue; kind: AudioKind; sidFilter: int = -1): int =
  result = 0
  for i in 0 ..< int(q.len):
    if q.events[i].kind == kind:
      if sidFilter < 0 or int(q.events[i].sourceId) == sidFilter:
        result += 1

proc placeShellAboveSoil(w: var ClientWorld; sIdx: int; owner: uint8; wx, wz: float32) =
  var gh, gs, gr = 0.0'f32
  sampleSoilObs(w.grid, wx, wz, gh, gs, gr)
  w.shells[sIdx].pos = v3(wx, gh + 0.25'f32, wz)
  w.shells[sIdx].vel = v3(0.0'f32, -12.0'f32, 0.0'f32)
  w.shells[sIdx].life = 20'i32
  w.shells[sIdx].active = 1'u8
  w.shells[sIdx].owner = owner

proc vecDist(a, b: Vec3): float32 =
  let dx = a.x - b.x
  let dy = a.y - b.y
  let dz = a.z - b.z
  result = float32(sqrt(float64(dx*dx + dy*dy + dz*dz)))

# --- Test 1: Reachability investigation under client_sim rules ---------------

proc testReachability() =
  echo "[Test 1] Reachability: grounded fixed-pitch vs valid-NetInput airborne dual impact..."

  # 1a: Grounded firing from high west rim (5, 24, h~4.4m) across full arena toward east mud (h~1.1m)
  var wG = default(ClientWorld)
  initClientWorld(wG, 0'i32)
  var hRim, sRim, rRim = 0.0'f32
  sampleSoilObs(wG.grid, 5.0'f32, 24.0'f32, hRim, sRim, rRim)
  wG.tanks[0].pos = v3(5.0'f32, hRim + 1.05'f32, 24.0'f32)
  wG.tanks[0].vel = v3(0.0'f32, 0.0'f32, 0.0'f32)
  wG.tanks[0].q = Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32)
  wG.turretYaw[0] = 0.0'f32
  var qG = default(AudioQueue)
  let idleInp = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fireEast = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
  var groundedFlightTicks = -1
  for step in 0 ..< 60:
    qG.len = 0
    stepClientWorld(wG, if step == 0: fireEast else: idleInp, idleInp, qG, isResim = false)
    if countQueueKind(qG, evHeImpact, 0) > 0:
      groundedFlightTicks = step + 1
      break
  check(groundedFlightTicks > 0 and groundedFlightTicks < 42,
        "grounded fixed-pitch shot from west rim should land before fireCd=42")
  echo "  [1a] Grounded west-rim -> arena flight = ", groundedFlightTicks, " ticks (< fireCd=42)"

  # 1b: Strictly valid NetInput sequence (zero direct shell/cooldown/pos mutation):
  # From fresh `initClientWorld(w, 0)`:
  #   - ticks 0..109: reverse west while aiming NE (+0.40 rad)
  #   - ticks 110..164 (55 ticks): elevate via valid `unflip` (`flags=2`)
  #   - tick 165: fire shell 1 NE (+0.40 rad) across the arena (life=84 = 2*fireCd)
  #   - ticks 166..207: fall back down while rotating turret south (-1.57 rad)
  #   - tick 208 (43 ticks after shot 1, > fireCd=42): fire shell 2 south into rim
  # On exact SimFrame(208), both owner=0 shells impact ~56m apart ((53,9) and (3,35)).
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  let backNe = packInput(-1.0'f32, -1.0'f32, Radians(0.40'f32), false, false, false)
  let liftNe = packInput(0.0'f32, 0.0'f32, Radians(0.40'f32), false, true, false)
  let fireNe = packInput(0.0'f32, 0.0'f32, Radians(0.40'f32), true, false, false)
  let aimS = packInput(0.0'f32, 0.0'f32, Radians(-1.57'f32), false, false, false)
  let fireS = packInput(0.0'f32, 0.0'f32, Radians(-1.57'f32), true, false, false)
  var q = default(AudioQueue)
  var audio = initAudioEngine(headless = true)

  for step in 0 ..< 110:
    q.len = 0
    stepClientWorld(w, backNe, idleInp, q, isResim = false)
  for step in 0 ..< 55:
    q.len = 0
    stepClientWorld(w, liftNe, idleInp, q, isResim = false)
  for t in 0 .. 43:
    q.len = 0
    let inp0 = if t == 0: fireNe elif t == 43: fireS else: aimS
    stepClientWorld(w, inp0, idleInp, q, isResim = false)

  var hitCount = 0
  var p0, p1 = v3(0.0'f32, 0.0'f32, 0.0'f32)
  let expectedFrame = SimFrame(208'u32)
  for ei in 0 ..< int(q.len):
    let ev = q.events[ei]
    if ev.kind == evHeImpact and ev.sourceId == 0'u8:
      check(ev.frame == expectedFrame, "both reachable impacts must occur on SimFrame(208)")
      if hitCount == 0: p0 = ev.hitPos
      elif hitCount == 1: p1 = ev.hitPos
      hitCount += 1
  check(hitCount == 2, "pure NetInput sequence must emit 2 same-owner evHeImpact on frame 208")
  let sep = vecDist(p0, p1)
  check(sep > 40.0'f32, "reachable dual same-owner impacts should be well separated")

  var c0, i0 = 0'u32; var dev = false
  getAudioStats(audio, c0, i0, dev)
  drainHeadless(audio, q)
  var c1, i1 = 0'u32
  getAudioStats(audio, c1, i1, dev)
  check(i1 - i0 == 2'u32, "reachable dual same-owner impacts on frame 208 must both dispatch")
  echo "  [1b] REACHABLE via pure NetInput at frame=208: 2 owner=0 impacts ",
       int(sep), "m apart ((", int(p0.x), ",", int(p0.z), ") & (",
       int(p1.x), ",", int(p1.z), ")) -> impacts+=", (i1 - i0)
  echo "  PASS [Test 1]"

# --- Test 2: Seeded ClientWorld same-owner vs two-owner control + hash parity

proc testSeededSameFrameImpacts() =
  echo "[Test 2] Seeded ClientWorld: 2 same-owner impacts vs 2-owner control + hash parity..."
  var audio = initAudioEngine(headless = true)
  let idleInp = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)

  # 2a: Two same-owner (owner=0) shells impacting different terrain cells in one step
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  w.frame = 20'i32
  placeShellAboveSoil(w, 0, 0'u8, 16.0'f32, 14.0'f32)
  placeShellAboveSoil(w, 1, 0'u8, 46.0'f32, 32.0'f32)

  var wRef = default(ClientWorld)
  copyWorld(wRef, w)

  var q = default(AudioQueue)
  var qRef = default(AudioQueue)
  stepClientWorld(w, idleInp, idleInp, q, isResim = false)
  stepClientWorld(wRef, idleInp, idleInp, qRef, isResim = false)

  check(countQueueKind(q, evHeImpact, 0) == 2,
        "producer must emit 2 evHeImpact events for two same-owner shells in one step")
  let hashBeforeDrain = hashWorldFnv1a(w)
  check(hashBeforeDrain == hashWorldFnv1a(wRef), "simulation world hash parity failed")

  var ac0, ai0 = 0'u32; var hasDev = false
  getAudioStats(audio, ac0, ai0, hasDev)
  drainHeadless(audio, q)
  var ac1, ai1 = 0'u32
  getAudioStats(audio, ac1, ai1, hasDev)
  check(q.len == 0, "drainAudioQueue must clear queue")
  check(ai1 - ai0 == 2'u32, "two distinct same-owner impacts on same frame must both play once")
  check(hashWorldFnv1a(w) == hashBeforeDrain, "audio drain must not mutate simulation state")

  # 2b: Two-owner control (owner=0 and owner=1) on the next frame
  placeShellAboveSoil(w, 0, 0'u8, 20.0'f32, 18.0'f32)
  placeShellAboveSoil(w, 1, 1'u8, 42.0'f32, 28.0'f32)
  stepClientWorld(w, idleInp, idleInp, q, isResim = false)
  check(countQueueKind(q, evHeImpact, 0) == 1 and countQueueKind(q, evHeImpact, 1) == 1,
        "two-owner control must emit 1 evHeImpact per owner")
  drainHeadless(audio, q)
  var ac2, ai2 = 0'u32
  getAudioStats(audio, ac2, ai2, hasDev)
  check(ai2 - ai1 == 2'u32, "two-owner same-frame impacts must both play once")
  echo "  PASS [Test 2]"

# --- Test 3: Two distinct evCannonFire on the same SimFrame ------------------

proc testSameFrameCannonShots() =
  echo "[Test 3] Two distinct evCannonFire on the same SimFrame + re-delivery dedup..."
  var audio = initAudioEngine(headless = true)
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  w.frame = 30'i32
  let fireInp = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)

  # 3a: Producer test — tank 0 and tank 1 both fire on frame 30
  var q = default(AudioQueue)
  stepClientWorld(w, fireInp, fireInp, q, isResim = false)
  check(countQueueKind(q, evCannonFire) == 2,
        "both tanks firing on frame 30 must emit 2 evCannonFire events")
  drainHeadless(audio, q)
  var ac, ai = 0'u32; var hasDev = false
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 2'u32, "two tanks firing on same frame must increment cannons by 2")

  # 3b: Same-owner distinct muzzle positions on frame 31
  q.len = 0
  pushAudio(q, AudioEvent(frame: SimFrame(31'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(31'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(14.0'f32, 2.0'f32, 12.0'f32)))
  drainHeadless(audio, q)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 4'u32, "two distinct same-owner evCannonFire on same frame must both play once")

  # 3c: Re-delivery of frame 31 must suppress both
  q.len = 0
  pushAudio(q, AudioEvent(frame: SimFrame(31'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(31'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(14.0'f32, 2.0'f32, 12.0'f32)))
  drainHeadless(audio, q)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 4'u32, "re-delivery of same-frame cannon events must be suppressed")
  echo "  PASS [Test 3]"

# --- Test 4: Rollback re-delivery suppression (actual rollbackAndResim + in-batch)

proc testRollbackRedeliverySuppression() =
  echo "[Test 4] Rollback re-delivery suppression (actual rollbackAndResim & in-batch)..."
  var audio = initAudioEngine(headless = true)
  var ring = default(array[RingSize, ClientWorld])
  var localInps = default(array[64, NetInput])
  var remoteInps = default(array[64, NetInput])

  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  # Advance to frame 10 with idle inputs
  let idleInp = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fireInp = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
  var q = default(AudioQueue)
  for f in 0 ..< 10:
    copyWorld(ring[f and RingMask], w)
    localInps[f] = idleInp
    remoteInps[f] = idleInp
    stepClientWorld(w, idleInp, idleInp, q, isResim = false)
  drainHeadless(audio, q)

  # Frame 10: place two same-owner shells about to impact, plus both tanks fire
  placeShellAboveSoil(w, 0, 0'u8, 16.0'f32, 14.0'f32)
  placeShellAboveSoil(w, 1, 0'u8, 46.0'f32, 32.0'f32)
  copyWorld(ring[10 and RingMask], w)
  localInps[10] = fireInp
  remoteInps[10] = fireInp
  stepClientWorld(w, fireInp, fireInp, q, isResim = false)
  check(countQueueKind(q, evHeImpact, 0) == 2 and countQueueKind(q, evCannonFire) == 2,
        "frame 10 should emit 2 same-owner impacts and 2 cannon shots")
  drainHeadless(audio, q)

  var ac0, ai0 = 0'u32; var hasDev = false
  getAudioStats(audio, ac0, ai0, hasDev)
  check(ac0 == 2'u32 and ai0 == 2'u32, "frame 10 initial drain must play (2 cannons, 2 impacts)")

  # Step frames 11 and 12
  for f in 11 .. 12:
    copyWorld(ring[f and RingMask], w)
    localInps[f] = idleInp
    remoteInps[f] = idleInp
    stepClientWorld(w, idleInp, idleInp, q, isResim = false)
  drainHeadless(audio, q)

  # 4a: Trigger ACTUAL rollbackAndResim back to frame 10!
  var rbCount, rbDepth = 0
  let ringPtr = cast[ptr UncheckedArray[ClientWorld]](addr ring[0])
  let locPtr = cast[ptr UncheckedArray[NetInput]](addr localInps[0])
  let remPtr = cast[ptr UncheckedArray[NetInput]](addr remoteInps[0])
  let didRb = rollbackAndResim(w, ringPtr, locPtr, remPtr, 0, 10'i32, q, rbCount, rbDepth)
  check(didRb and rbCount == 1 and rbDepth == 3, "rollbackAndResim should resim frames 10..12")
  check(countQueueKind(q, evHeImpact, 0) == 2 and countQueueKind(q, evCannonFire) == 2,
        "rollback resim must re-emit frame 10 events into audioQ")
  drainHeadless(audio, q)
  var ac1, ai1 = 0'u32
  getAudioStats(audio, ac1, ai1, hasDev)
  check(ac1 == ac0 and ai1 == ai0,
        "rollback re-delivery of frame 10 must suppress all duplicate cannons and impacts")

  # 4b: Perturbed positions on already-drained frame 10 (e.g. rollback trajectory correction)
  q.len = 0
  pushAudio(q, AudioEvent(frame: SimFrame(10'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(16.05'f32, 1.5'f32, 14.02'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(10'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(31.1'f32, 2.0'f32, 9.1'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(9'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(20.0'f32, 1.5'f32, 20.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  getAudioStats(audio, ac1, ai1, hasDev)
  check(ac1 == ac0 and ai1 == ai0,
        "perturbed/older-frame post-drain rollback re-delivery must stay suppressed")

  # 4c: In-batch multi-frame rollback BEFORE drain (frame 20 -> frame 21 -> resim frame 20)
  q.len = 0
  pushAudio(q, AudioEvent(frame: SimFrame(20'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(10.0'f32, 1.0'f32, 10.0'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(20'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(40.0'f32, 1.0'f32, 30.0'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(21'u32), sourceId: 0'u8, kind: evTrackSlip,
                          slip: 0.2'f32, speed: 5.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(20'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(10.05'f32, 1.0'f32, 10.05'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(20'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(40.05'f32, 1.0'f32, 30.05'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  var ac2, ai2 = 0'u32
  getAudioStats(audio, ac2, ai2, hasDev)
  check(ai2 - ai1 == 2'u32, "in-batch rollback after intervening frame 21 must suppress frame 20 duplicates")

  # 4d: Back-to-back resim of frame 25 in ONE queue with NO intervening frame events
  q.len = 0
  let pA = v3(12.0'f32, 1.0'f32, 12.0'f32)
  let pB = v3(48.0'f32, 1.0'f32, 34.0'f32)
  pushAudio(q, AudioEvent(frame: SimFrame(25'u32), sourceId: 0'u8, kind: evHeImpact, hitPos: pA, energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(25'u32), sourceId: 0'u8, kind: evHeImpact, hitPos: pB, energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(25'u32), sourceId: 0'u8, kind: evHeImpact, hitPos: pA, energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(25'u32), sourceId: 0'u8, kind: evHeImpact, hitPos: pB, energy: 1.0'f32))
  drainHeadless(audio, q)
  var ac3, ai3 = 0'u32
  getAudioStats(audio, ac3, ai3, hasDev)
  check(ai3 - ai2 == 2'u32, "back-to-back identical resim in single batch must deduplicate")

  # 4e: Interleaved owners on frame 26 ([sid=0, sid=1, sid=0]) all play once
  q.len = 0
  pushAudio(q, AudioEvent(frame: SimFrame(26'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(11.0'f32, 1.0'f32, 11.0'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(26'u32), sourceId: 1'u8, kind: evHeImpact,
                          hitPos: v3(25.0'f32, 1.0'f32, 25.0'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(26'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(49.0'f32, 1.0'f32, 35.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  var ac4, ai4 = 0'u32
  getAudioStats(audio, ac4, ai4, hasDev)
  check(ai4 - ai3 == 3'u32, "interleaved owners on same frame must all dispatch")
  echo "  PASS [Test 4]"

# --- Test 5: Match restart (resetAudioWatermarks) re-enables frame 0 & lower

proc testResetWatermarksFrame0() =
  echo "[Test 5] resetAudioWatermarks re-enables frame 0 & lower frames (including dual events)..."
  var audio = initAudioEngine(headless = true)
  var q = default(AudioQueue)

  # Match 1: high watermark at frame 50
  pushAudio(q, AudioEvent(frame: SimFrame(50'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(50'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(15.0'f32, 1.0'f32, 10.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  var ac, ai = 0'u32; var hasDev = false
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 1'u32 and ai == 1'u32, "match 1 frame 50 should play (1, 1)")

  # Frame 0 suppressed before reset
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(15.0'f32, 1.0'f32, 10.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 1'u32 and ai == 1'u32, "frame 0 must remain suppressed before resetAudioWatermarks")

  # Reset watermarks for Match 2
  resetAudioWatermarks(audio)

  # Match 2 frame 0: two distinct cannons and two distinct impacts on frame 0 must all play
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(20.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(15.0'f32, 1.0'f32, 10.0'f32), energy: 1.0'f32))
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(35.0'f32, 1.0'f32, 25.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 3'u32 and ai == 3'u32, "match 2 frame 0 dual events must all play after reset")

  # Frame 0 re-delivery in Match 2 must be suppressed
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(15.0'f32, 1.0'f32, 10.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 3'u32 and ai == 3'u32, "match 2 frame 0 rollback re-delivery must be suppressed")

  # Lower frame (5 < 50 from Match 1) plays cleanly
  pushAudio(q, AudioEvent(frame: SimFrame(5'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(11.0'f32, 2.0'f32, 10.0'f32)))
  pushAudio(q, AudioEvent(frame: SimFrame(5'u32), sourceId: 0'u8, kind: evHeImpact,
                          hitPos: v3(16.0'f32, 1.0'f32, 10.0'f32), energy: 1.0'f32))
  drainHeadless(audio, q)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 4'u32 and ai == 4'u32, "match 2 frame 5 (< match 1 watermark 50) must play")
  echo "  PASS [Test 5]"

# --- Test 6: Bounded voice pool wraparound (> ImpactVoices / CannonVoices) ---

proc testBoundedVoicePoolWrap() =
  echo "[Test 6] Bounded VoicePool wraparound (> 6 voices, zero heap churn)..."
  var audio = initAudioEngine(headless = true)
  var q = default(AudioQueue)
  for k in 0 ..< 8:
    pushAudio(q, AudioEvent(frame: SimFrame(1'u32), sourceId: 0'u8, kind: evHeImpact,
                            hitPos: v3(float32(8 + k * 5), 1.0'f32, 20.0'f32), energy: 0.8'f32))
    pushAudio(q, AudioEvent(frame: SimFrame(1'u32), sourceId: 0'u8, kind: evCannonFire,
                            muzzlePos: v3(float32(8 + k * 5), 2.0'f32, 10.0'f32)))
  drainHeadless(audio, q)
  var ac, ai = 0'u32; var hasDev = false
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 8'u32 and ai == 8'u32, "8 distinct same-frame events must wrap 6-voice pools cleanly")
  echo "  PASS [Test 6]"

proc main() =
  testReachability()
  testSeededSameFrameImpacts()
  testSameFrameCannonShots()
  testRollbackRedeliverySuppression()
  testResetWatermarksFrame0()
  testBoundedVoicePoolWrap()
  echo "ALL AUDIO DEDUP (#55) TESTS PASSED!"

main()
