# Wave 4 Track D Regression Suite: ARS Scoring Contract (#63), Determinism (#53), Held-Out Eval (#43)
# Strict non-nil pointers (zero `lenientnils`).

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, training/tank3d_multilap

const
  FnvOffset = 14695981039346656037'u64
  FnvPrime = 1099511628211'u64

proc floatBits(v: float32): uint32 {.inline.} =
  var x = v
  cast[ptr uint32](addr x)[]

func fnvByte(h: var uint64; b: uint8) {.inline.} =
  h = (h xor uint64(b)) * FnvPrime

func fnvU32(h: var uint64; v: uint32) {.inline.} =
  fnvByte(h, uint8(v and 0xFF'u32))
  fnvByte(h, uint8((v shr 8) and 0xFF'u32))
  fnvByte(h, uint8((v shr 16) and 0xFF'u32))
  fnvByte(h, uint8((v shr 24) and 0xFF'u32))

func fnvI32(h: var uint64; v: int32) {.inline.} =
  fnvU32(h, cast[uint32](v))

func fnvU64(h: var uint64; v: uint64) {.inline.} =
  fnvU32(h, uint32(v and 0xFFFFFFFF'u64))
  fnvU32(h, uint32(v shr 32))

proc fnvF32(h: var uint64; v: float32) {.inline.} =
  fnvU32(h, floatBits(v))

proc fnvVec3(h: var uint64; v: Vec3) {.inline.} =
  fnvF32(h, v.x); fnvF32(h, v.y); fnvF32(h, v.z)

proc fnvQuat(h: var uint64; q: Quat) {.inline.} =
  fnvF32(h, q.x); fnvF32(h, q.y); fnvF32(h, q.z); fnvF32(h, q.w)

proc hashSoilGrid(g: SoilGrid): uint64 =
  var h = FnvOffset
  for i in 0 ..< GridCells:
    fnvF32(h, g.height[i])
    fnvF32(h, g.baseHeight[i])
    fnvF32(h, g.softness[i])
    fnvF32(h, g.rutDepth[i])
  result = h

proc hashTank3D(t: Tank3D): uint64 =
  var h = FnvOffset
  fnvVec3(h, t.pos); fnvVec3(h, t.vel)
  fnvQuat(h, t.q); fnvVec3(h, t.angVel)
  fnvF32(h, t.leftSpin); fnvF32(h, t.rightSpin)
  fnvF32(h, t.bellyDrag); fnvF32(h, t.avgRutUnder)
  fnvByte(h, if t.flipped: 1'u8 else: 0'u8)
  result = h

proc hashEnvSlot(e: EnvSlot): uint64 =
  var h = FnvOffset
  fnvU64(h, hashSoilGrid(e.grid))
  fnvU64(h, hashTank3D(e.tank))
  fnvU64(h, e.rng)
  fnvI32(h, e.gateIdx); fnvI32(h, e.stepCount)
  fnvF32(h, e.prevDist); fnvF32(h, e.epReturn)
  fnvF32(h, e.carvedTotal); fnvF32(h, e.maxRut)
  fnvI32(h, e.domainRand)
  result = h

proc hashEvalResult(r: EvalResult): uint64 =
  var h = FnvOffset
  fnvF32(h, r.reward)
  fnvI32(h, int32(r.gatesCleared))
  fnvF32(h, r.totalCarved)
  fnvF32(h, r.maxRut)
  for li in 0 ..< NumLaps:
    fnvI32(h, int32(r.lapSteps[li]))
  fnvByte(h, if r.finished: 1'u8 else: 0'u8)
  fnvByte(h, if r.flipped: 1'u8 else: 0'u8)
  fnvI32(h, int32(r.finishStep))
  result = h

proc hashEvalSeq(rs: seq[EvalResult]): uint64 =
  var h = FnvOffset
  for i in 0 ..< rs.len:
    fnvU64(h, hashEvalResult(rs[i]))
  result = h

proc hashPolicy(p: ArsPolicy): uint64 =
  var h = FnvOffset
  for k in 0 ..< NumWeights:
    fnvF32(h, p.w[k])
  result = h

proc fail(msg: string) =
  echo "FAIL: ", msg
  quit(1)

proc assertEvalExact(ctx: string; idx: int; a, b: EvalResult) =
  if floatBits(a.reward) != floatBits(b.reward):
    fail(ctx & " candidate=" & $idx & " field=reward a=" & $a.reward & " b=" & $b.reward)
  if a.gatesCleared != b.gatesCleared:
    fail(ctx & " candidate=" & $idx & " field=gatesCleared a=" & $a.gatesCleared & " b=" & $b.gatesCleared)
  if floatBits(a.totalCarved) != floatBits(b.totalCarved):
    fail(ctx & " candidate=" & $idx & " field=totalCarved a=" & $a.totalCarved & " b=" & $b.totalCarved)
  if floatBits(a.maxRut) != floatBits(b.maxRut):
    fail(ctx & " candidate=" & $idx & " field=maxRut a=" & $a.maxRut & " b=" & $b.maxRut)
  for li in 0 ..< NumLaps:
    if a.lapSteps[li] != b.lapSteps[li]:
      fail(ctx & " candidate=" & $idx & " field=lapSteps[" & $li & "] a=" & $a.lapSteps[li] & " b=" & $b.lapSteps[li])
  if a.finished != b.finished:
    fail(ctx & " candidate=" & $idx & " field=finished a=" & $a.finished & " b=" & $b.finished)
  if a.flipped != b.flipped:
    fail(ctx & " candidate=" & $idx & " field=flipped a=" & $a.flipped & " b=" & $b.flipped)
  if a.finishStep != b.finishStep:
    fail(ctx & " candidate=" & $idx & " field=finishStep a=" & $a.finishStep & " b=" & $b.finishStep)

proc assertVec3Exact(ctx, field: string; a, b: Vec3) =
  if floatBits(a.x) != floatBits(b.x) or floatBits(a.y) != floatBits(b.y) or floatBits(a.z) != floatBits(b.z):
    fail(ctx & " field=" & field & " mismatch")

proc assertQuatExact(ctx, field: string; a, b: Quat) =
  if floatBits(a.x) != floatBits(b.x) or floatBits(a.y) != floatBits(b.y) or
     floatBits(a.z) != floatBits(b.z) or floatBits(a.w) != floatBits(b.w):
    fail(ctx & " field=" & field & " mismatch")

proc assertEnvSlotExact(ctx: string; a, b: EnvSlot) =
  assertVec3Exact(ctx, "tank.pos", a.tank.pos, b.tank.pos)
  assertVec3Exact(ctx, "tank.vel", a.tank.vel, b.tank.vel)
  assertQuatExact(ctx, "tank.q", a.tank.q, b.tank.q)
  assertVec3Exact(ctx, "tank.angVel", a.tank.angVel, b.tank.angVel)
  if floatBits(a.tank.leftSpin) != floatBits(b.tank.leftSpin):
    fail(ctx & " field=tank.leftSpin")
  if floatBits(a.tank.rightSpin) != floatBits(b.tank.rightSpin):
    fail(ctx & " field=tank.rightSpin")
  if floatBits(a.tank.bellyDrag) != floatBits(b.tank.bellyDrag):
    fail(ctx & " field=tank.bellyDrag")
  if floatBits(a.tank.avgRutUnder) != floatBits(b.tank.avgRutUnder):
    fail(ctx & " field=tank.avgRutUnder")
  if a.tank.flipped != b.tank.flipped:
    fail(ctx & " field=tank.flipped")
  for ci in 0 ..< GridCells:
    if floatBits(a.grid.height[ci]) != floatBits(b.grid.height[ci]):
      fail(ctx & " field=grid.height cell=" & $ci)
    if floatBits(a.grid.baseHeight[ci]) != floatBits(b.grid.baseHeight[ci]):
      fail(ctx & " field=grid.baseHeight cell=" & $ci)
    if floatBits(a.grid.softness[ci]) != floatBits(b.grid.softness[ci]):
      fail(ctx & " field=grid.softness cell=" & $ci)
    if floatBits(a.grid.rutDepth[ci]) != floatBits(b.grid.rutDepth[ci]):
      fail(ctx & " field=grid.rutDepth cell=" & $ci)
  if hashEnvSlot(a) != hashEnvSlot(b):
    fail(ctx & " field=envSlotHash")

proc assertPolicyExact(ctx: string; a, b: ArsPolicy) =
  for k in 0 ..< NumWeights:
    if floatBits(a.w[k]) != floatBits(b.w[k]):
      fail(ctx & " weight=" & $k & " a=" & $a.w[k] & " b=" & $b.w[k])

proc assertOutcomeExact(ctx: string; step: int; a, b: StepOutcome) =
  if floatBits(a.reward) != floatBits(b.reward):
    fail(ctx & " step=" & $step & " field=reward a=" & $a.reward & " b=" & $b.reward)
  if a.done != b.done:
    fail(ctx & " step=" & $step & " field=done a=" & $a.done & " b=" & $b.done)
  if a.finished != b.finished:
    fail(ctx & " step=" & $step & " field=finished a=" & $a.finished & " b=" & $b.finished)
  if floatBits(a.epReturn) != floatBits(b.epReturn):
    fail(ctx & " step=" & $step & " field=epReturn a=" & $a.epReturn & " b=" & $b.epReturn)
  if a.gatesCleared != b.gatesCleared:
    fail(ctx & " step=" & $step & " field=gatesCleared a=" & $a.gatesCleared & " b=" & $b.gatesCleared)
  if floatBits(a.maxRut) != floatBits(b.maxRut):
    fail(ctx & " step=" & $step & " field=maxRut a=" & $a.maxRut & " b=" & $b.maxRut)
  if a.epSteps != b.epSteps:
    fail(ctx & " step=" & $step & " field=epSteps a=" & $a.epSteps & " b=" & $b.epSteps)

# --- #63: Shared Environment Scoring Contract Parity ---

proc buildOrganicFlipScript(): seq[array[2, float32]] =
  # Pure-physics low-steer checkpoint follower from unmodified initDeterministicSlot()
  # that naturally climbs the embankment and flips at step 455.
  var e = initDeterministicSlot()
  result = @[]
  var lastLapEnd = 0
  var lapSteps = default(array[NumLaps, int])
  for s in 0 ..< EpisodeSteps:
    let cp = int(e.gateIdx) mod NumCps
    let right = rotVec(e.tank.q, v3(0.0'f32, 0.0'f32, 1.0'f32))
    let dx = Checkpoints[cp][0] - e.tank.pos.x
    let dz = Checkpoints[cp][1] - e.tank.pos.z
    let dist = float32(sqrt(float64(dx * dx + dz * dz)))
    let invD = if dist > 1e-4'f32: 1.0'f32 / dist else: 0.0'f32
    let dir = v3(dx * invD, 0.0'f32, dz * invD)
    let st = clampF(dot(dir, right) * 2.0'f32, -1.0'f32, 1.0'f32)
    let lc = clampF(0.95'f32 + st * 0.25'f32, 0.30'f32, 1.0'f32)
    let rc = clampF(0.95'f32 - st * 0.25'f32, 0.30'f32, 1.0'f32)
    result.add([lc, rc])
    let outc = stepArsSlot(e, lc, rc, lastLapEnd, lapSteps)
    if outc.done:
      break

proc buildMultiGateScript(): seq[array[2, float32]] =
  # Scripted 8-waypoint rim follower that clears >= 7 gates (completes Lap 1) from step 0.
  const Path: array[8, array[2, float32]] = [
    [47.5'f32, 10.5'f32], [55.5'f32, 24.5'f32], [49.5'f32, 37.5'f32], [33.0'f32, 41.2'f32],
    [17.5'f32, 39.0'f32], [6.5'f32, 24.0'f32], [15.5'f32, 10.8'f32], [31.0'f32, 9.2'f32]
  ]
  var e = initDeterministicSlot()
  result = @[]
  var lastLapEnd = 0
  var lapSteps = default(array[NumLaps, int])
  var wp = 0
  for s in 0 ..< EpisodeSteps:
    let dxw = Path[wp][0] - e.tank.pos.x
    let dzw = Path[wp][1] - e.tank.pos.z
    if dxw * dxw + dzw * dzw < 20.0'f32: wp = (wp + 1) mod Path.len
    let right = rotVec(e.tank.q, v3(0.0'f32, 0.0'f32, 1.0'f32))
    let dx = Path[wp][0] - e.tank.pos.x
    let dz = Path[wp][1] - e.tank.pos.z
    let dist = float32(sqrt(float64(dx * dx + dz * dz)))
    let invD = if dist > 1e-4'f32: 1.0'f32 / dist else: 0.0'f32
    let dir = v3(dx * invD, 0.0'f32, dz * invD)
    let st = clampF(dot(dir, right) * 2.4'f32, -1.0'f32, 1.0'f32)
    let lc = clampF(0.95'f32 + st * 0.65'f32, 0.55'f32, 1.0'f32)
    let rc = clampF(0.95'f32 - st * 0.65'f32, 0.55'f32, 1.0'f32)
    result.add([lc, rc])
    let outc = stepArsSlot(e, lc, rc, lastLapEnd, lapSteps)
    if outc.done:
      break

proc verifyScriptedParity(label: string; eCoreInit, eArsInit: EnvSlot;
                          cmds: seq[array[2, float32]]): StepOutcome =
  result = default(StepOutcome)
  var eCore = eCoreInit
  var eArs = eArsInit
  var lastLapEnd = 0
  var lapSteps = default(array[NumLaps, int])
  for s in 0 ..< cmds.len:
    let cOut = stepSlot(eCore, cmds[s][0], cmds[s][1])
    let aOut = stepArsSlot(eArs, cmds[s][0], cmds[s][1], lastLapEnd, lapSteps)
    assertOutcomeExact(label, s, cOut, aOut)
    result = aOut
    if aOut.done:
      # stepArsSlot must preserve terminal state (not auto-reset), while stepSlot auto-resets.
      if eCore.stepCount != 0'i32:
        fail(label & " expected stepSlot auto-reset on done")
      if eArs.stepCount != aOut.epSteps:
        fail(label & " expected stepArsSlot to retain terminal stepCount")
      break

proc testScoringContract63() =
  # 1. Multi-gate + lap-1 completion scripted parity (stepSlot vs stepArsSlot)
  let lapCmds = buildMultiGateScript()
  let eLapInit = initDeterministicSlot()
  let lapOut = verifyScriptedParity("63_multigate_lap1", eLapInit, eLapInit, lapCmds)
  if lapOut.gatesCleared < int32(NumCps):
    fail("63_multigate_lap1 expected >= 6 gates, got " & $lapOut.gatesCleared)

  # 2. 3-lap final gate finish transition (verifies 1-based stepCount finish bonus parity, no 1.1 drift)
  var eFinInit = initDeterministicSlot()
  eFinInit.gateIdx = int32(TotalGates - 1)
  let cpLast = (TotalGates - 1) mod NumCps
  eFinInit.tank.pos.x = Checkpoints[cpLast][0] - 8.5'f32
  eFinInit.tank.pos.z = Checkpoints[cpLast][1]
  eFinInit.prevDist = distToGate(eFinInit.tank, int(eFinInit.gateIdx))
  var finCmds: seq[array[2, float32]] = @[]
  for _ in 0 ..< 120:
    finCmds.add([0.75'f32, 0.75'f32])
  let finOut = verifyScriptedParity("63_3lap_finish", eFinInit, eFinInit, finCmds)
  if not finOut.finished or finOut.gatesCleared != int32(TotalGates) or finOut.epSteps <= 1'i32:
    fail("63_3lap_finish did not reach gate 18 finish cleanly; gates=" & $finOut.gatesCleared)
  let expectedFinishBonus = 300.0'f32 + float32(EpisodeSteps - int(finOut.epSteps)) * 1.1'f32
  if finOut.reward < expectedFinishBonus + 50.0'f32:
    fail("63_3lap_finish final-step reward missing finish bonus")

  # 3. Organic multi-step physics flip from unmodified initDeterministicSlot()
  let flipCmds = buildOrganicFlipScript()
  let eFlipInit = initDeterministicSlot()
  let flipOut = verifyScriptedParity("63_organic_flip", eFlipInit, eFlipInit, flipCmds)
  if not flipOut.done or flipOut.finished or flipOut.epSteps >= int32(EpisodeSteps):
    fail("63_organic_flip did not terminate via physics flip; steps=" & $flipOut.epSteps)
  if flipOut.reward > -140.0'f32:
    fail("63_organic_flip missing -150 flip penalty on terminal step; stepRew=" & $flipOut.reward)

  # 4. Simultaneous final-gate finish + flip edge case parity
  var eBothInit = initDeterministicSlot()
  eBothInit.gateIdx = int32(TotalGates - 1)
  eBothInit.tank.pos.x = Checkpoints[cpLast][0]
  eBothInit.tank.pos.z = Checkpoints[cpLast][1]
  eBothInit.tank.q = normQuat(Quat(x: 0.85'f32, y: 0.0'f32, z: 0.0'f32, w: 0.52'f32))
  eBothInit.prevDist = distToGate(eBothInit.tank, int(eBothInit.gateIdx))
  let bothCmds: seq[array[2, float32]] = @[[0.5'f32, 0.5'f32]]
  let bothOut = verifyScriptedParity("63_finish_and_flip", eBothInit, eBothInit, bothCmds)
  if not (bothOut.done and bothOut.finished):
    fail("63_finish_and_flip did not trigger simultaneous finish+flip")

  # 5. Timeout (naiveSteer 1260-step) parity + recordRun reward check
  var eNaiveCore = initDeterministicSlot()
  var lastCoreOut = default(StepOutcome)
  for s in 0 ..< EpisodeSteps:
    var lc, rc = 0.0'f32
    naiveSteer(eNaiveCore.tank, int(eNaiveCore.gateIdx), lc, rc)
    lastCoreOut = stepSlot(eNaiveCore, lc, rc)
    if lastCoreOut.done: break
  let zeroPol = default(ArsPolicy)
  let recNaive = recordRun("naive_parity", false, zeroPol)
  if floatBits(recNaive.res.reward) != floatBits(lastCoreOut.epReturn):
    fail("63_recordRun_naive reward mismatch: rec=" & $recNaive.res.reward &
         " core=" & $lastCoreOut.epReturn)
  if recNaive.res.reward == 0.0'f32:
    fail("63_recordRun_naive reward was unexpectedly 0.0")

  # 6. Policy rollout parity: evalMultiLap == stepSlot == recordRun(usePolicy=true)
  var rng = ArsTrainRngSeed
  let pol = initMeanPolicy(rng)
  let evalPol = evalMultiLap(pol, false)
  let recPol = recordRun("pol_parity", true, pol)
  assertEvalExact("63_recordRun_vs_evalMultiLap", 0, evalPol, recPol.res)
  var ePolCore = initDeterministicSlot()
  var lastPolOut = default(StepOutcome)
  for s in 0 ..< EpisodeSteps:
    var lc, rc = 0.0'f32
    forwardPolicy(pol, buildObsArray(ePolCore), lc, rc)
    lastPolOut = stepSlot(ePolCore, lc, rc)
    if lastPolOut.done: break
  if floatBits(evalPol.reward) != floatBits(lastPolOut.epReturn) or
     evalPol.gatesCleared != int(lastPolOut.gatesCleared) or
     evalPol.finished != lastPolOut.finished:
    fail("63_evalMultiLap_vs_stepSlot mismatch evalR=" & $evalPol.reward &
         " coreR=" & $lastPolOut.epReturn)

  echo "PASS [#63]: scoring contract parity verified (lap1 gates=", lapOut.gatesCleared,
       " R=", lapOut.epReturn, ", 3-lap finish step=", finOut.epSteps, " R=", finOut.epReturn,
       ", organic flip step=", flipOut.epSteps, " stepR=", flipOut.reward,
       ", naive recordRun R=", recNaive.res.reward, ")"

# --- #53: Determinism Regression for ARS Parallel and Paired Rollouts ---

proc testDeterminism53() =
  var rng = ArsTrainRngSeed
  let meanPol = initMeanPolicy(rng)

  # 1. Fixed policy + fixed seed -> bitwise-identical EvalResult + full Tank3D & SoilGrid state
  var e1 = initDeterministicSlot()
  var e2 = initDeterministicSlot()
  let r1 = evalMultiLapInto(e1, meanPol, false)
  let r2 = evalMultiLapInto(e2, meanPol, false)
  assertEvalExact("53_fixed_repeat", 0, r1, r2)
  assertEnvSlotExact("53_fixed_repeat_state", e1, e2)
  let stateH1 = hashEnvSlot(e1)
  let stateH2 = hashEnvSlot(e2)
  if stateH1 != stateH2:
    fail("53_fixed_repeat FNV1a64 mismatch")

  # 2. Serial vs Parallel ||< candidate evaluation across full PopSize=48 paired candidates
  var noises = newSeq[ArsPolicy](NumPairs)
  var candidates = newSeq[ArsPolicy](PopSize)
  sampleCandidates(rng, meanPol, 0.24'f32, noises, candidates)

  var resSerial = newSeq[EvalResult](PopSize)
  var resPar1 = newSeq[EvalResult](PopSize)
  var resPar2 = newSeq[EvalResult](PopSize)
  evalCandidatesSerial(candidates, resSerial)
  evalCandidatesParallel(candidates, resPar1)
  evalCandidatesParallel(candidates, resPar2)
  for i in 0 ..< PopSize:
    assertEvalExact("53_serial_vs_par1", i, resSerial[i], resPar1[i])
    assertEvalExact("53_par1_vs_par2", i, resPar1[i], resPar2[i])
  let hSer = hashEvalSeq(resSerial)
  let hPar1 = hashEvalSeq(resPar1)
  let hPar2 = hashEvalSeq(resPar2)
  if hSer != hPar1 or hPar1 != hPar2:
    fail("53_candidates_hash mismatch ser=" & $hSer & " par1=" & $hPar1 & " par2=" & $hPar2)

  # 3. Paired perturbation initial-state identity & explicit seed policy (domainRand=0 and domainRand=1)
  let sDetA = initEvalSlot(DefaultEvalSeed, 0'i32)
  let sDetB = initEvalSlot(DefaultEvalSeed, 0'i32)
  assertEnvSlotExact("53_pair_init_fixed", sDetA, sDetB)

  var zeroNoise = newSeq[ArsPolicy](NumPairs)
  var zeroPairCands = newSeq[ArsPolicy](PopSize)
  var rngZero = 0x123456789ABCDEF0'u64
  sampleCandidates(rngZero, meanPol, 0.0'f32, zeroNoise, zeroPairCands)
  var zeroPairRes = newSeq[EvalResult](PopSize)
  evalCandidatesParallel(zeroPairCands, zeroPairRes, DefaultEvalSeed, 0'i32, false)
  for p in 0 ..< NumPairs:
    assertEvalExact("53_pair_zero_delta_fixed", p, zeroPairRes[p * 2], zeroPairRes[p * 2 + 1])

  # Explicit paired common-random-numbers policy under domainRand=1:
  # Same seed -> identical initial state & identical zero-delta pair outcome;
  # Different seeds -> distinct initial states.
  let sRand0A = initEvalSlot(heldOutSeed(0), 1'i32)
  let sRand0B = initEvalSlot(heldOutSeed(0), 1'i32)
  let sRand1 = initEvalSlot(heldOutSeed(1), 1'i32)
  assertEnvSlotExact("53_pair_init_rand_same_seed", sRand0A, sRand0B)
  if hashEnvSlot(sRand0A) == hashEnvSlot(sRand1):
    fail("53_pair_init_rand distinct seeds collided")
  var randPairRes = newSeq[EvalResult](PopSize)
  evalCandidatesParallel(zeroPairCands, randPairRes, heldOutSeed(0), 1'i32, false)
  for p in 0 ..< NumPairs:
    assertEvalExact("53_pair_zero_delta_rand", p, randPairRes[p * 2], randPairRes[p * 2 + 1])

  # 4. Multi-generation ARS training (3 gens = 144 rollouts): serial vs parallel1 vs parallel2
  var bestResSer, bestResP1, bestResP2 = default(EvalResult)
  var meanPolSer, meanPolP1, meanPolP2 = default(ArsPolicy)
  let bestPolSer = trainArs(3, ArsTrainRngSeed, bestResSer, meanPolSer, useParallel = false, verbose = false)
  let bestPolP1 = trainArs(3, ArsTrainRngSeed, bestResP1, meanPolP1, useParallel = true, verbose = false)
  let bestPolP2 = trainArs(3, ArsTrainRngSeed, bestResP2, meanPolP2, useParallel = true, verbose = false)
  assertEvalExact("53_train3_bestRes_ser_p1", 0, bestResSer, bestResP1)
  assertEvalExact("53_train3_bestRes_p1_p2", 0, bestResP1, bestResP2)
  assertPolicyExact("53_train3_meanPol_ser_p1", meanPolSer, meanPolP1)
  assertPolicyExact("53_train3_meanPol_p1_p2", meanPolP1, meanPolP2)
  assertPolicyExact("53_train3_bestPol_ser_p1", bestPolSer, bestPolP1)
  assertPolicyExact("53_train3_bestPol_p1_p2", bestPolP1, bestPolP2)
  let wHash = hashPolicy(meanPolP1)
  if wHash != hashPolicy(meanPolSer) or wHash != hashPolicy(meanPolP2):
    fail("53_train3_policy_hash mismatch")

  echo "PASS [#53]: ARS determinism verified (stateHash=", stateH1,
       " cand48Hash=", hPar1, " train3WeightsHash=", wHash, ")"

# --- #43: Held-Out Randomized Evaluation & Inference-Time Rut-Lookahead Ablation ---

proc assertSummaryExact(ctx: string; a, b: HeldOutSummary) =
  if a.numSeeds != b.numSeeds or a.finishedCount != b.finishedCount or
     a.flippedCount != b.flippedCount or a.lap1Count != b.lap1Count or
     a.lap2Count != b.lap2Count or a.totalGates != b.totalGates or
     a.fastestFinishStep != b.fastestFinishStep or
     floatBits(a.meanReward) != floatBits(b.meanReward) or
     floatBits(a.meanGates) != floatBits(b.meanGates) or
     floatBits(a.meanCarved) != floatBits(b.meanCarved) or
     floatBits(a.meanMaxRut) != floatBits(b.meanMaxRut):
    fail(ctx & " HeldOutSummary mismatch")

proc testHeldOutEval43() =
  if HeldOutEvalCount < 16:
    fail("43_seed_count expected >= 16, got " & $HeldOutEvalCount)

  # 1. Verify held-out seeds are non-zero, pairwise distinct, and disjoint from training seeds
  let fixedHash = hashEnvSlot(initDeterministicSlot())
  var initHashes = newSeq[uint64](HeldOutEvalCount)
  for i in 0 ..< HeldOutEvalCount:
    let sd = heldOutSeed(i)
    if sd == 0'u64 or sd == DefaultEvalSeed or sd == ArsTrainRngSeed:
      fail("43_seed_disjointness seed[" & $i & "] collided with zero/train seed")
    for j in 0 ..< i:
      if sd == heldOutSeed(j):
        fail("43_seed_unique duplicate seed at " & $i & " and " & $j)
    let eInit = initEvalSlot(sd, 1'i32)
    initHashes[i] = hashEnvSlot(eInit)
    if initHashes[i] == fixedHash:
      fail("43_rand_distinct seed[" & $i & "] matched fixed track initial state")
    for j in 0 ..< i:
      if initHashes[i] == initHashes[j]:
        fail("43_rand_distinct initial env hash collision at " & $i & " and " & $j)

  # 2. Verify held-out evaluation is bitwise-reproducible (parallel1 == parallel2 == serial)
  var bestRes = default(EvalResult)
  var meanPol = default(ArsPolicy)
  let frozenPol = trainArs(3, ArsTrainRngSeed, bestRes, meanPol, useParallel = true, verbose = false)

  var normP1, normP2, normSer: seq[EvalResult] = @[]
  let sumNormP1 = evalHeldOutRandomized(frozenPol, false, normP1, HeldOutEvalCount, useParallel = true)
  let sumNormP2 = evalHeldOutRandomized(frozenPol, false, normP2, HeldOutEvalCount, useParallel = true)
  let sumNormSer = evalHeldOutRandomized(frozenPol, false, normSer, HeldOutEvalCount, useParallel = false)
  for i in 0 ..< HeldOutEvalCount:
    assertEvalExact("43_heldout_norm_p1_p2", i, normP1[i], normP2[i])
    assertEvalExact("43_heldout_norm_p1_ser", i, normP1[i], normSer[i])
  assertSummaryExact("43_heldout_norm_sum_p1_p2", sumNormP1, sumNormP2)
  assertSummaryExact("43_heldout_norm_sum_p1_ser", sumNormP1, sumNormSer)

  # 3. Inference-time rut-lookahead-masked ablation (obs[14..16] = 0; softness/height/belly active)
  var blindP1, blindP2: seq[EvalResult] = @[]
  let sumBlindP1 = evalHeldOutRandomized(frozenPol, true, blindP1, HeldOutEvalCount, useParallel = true)
  let sumBlindP2 = evalHeldOutRandomized(frozenPol, true, blindP2, HeldOutEvalCount, useParallel = true)
  for i in 0 ..< HeldOutEvalCount:
    assertEvalExact("43_heldout_blind_p1_p2", i, blindP1[i], blindP2[i])
  assertSummaryExact("43_heldout_blind_sum_p1_p2", sumBlindP1, sumBlindP2)

  # Confirm non-masked terrain observations (softness obs[11..13], height obs[17..19]) remain active
  let probeSlot = initEvalSlot(heldOutSeed(0), 1'i32)
  let probeObs = buildObsArray(probeSlot)
  let softSum = abs(probeObs[11]) + abs(probeObs[12]) + abs(probeObs[13])
  let heightSum = abs(probeObs[17]) + abs(probeObs[18]) + abs(probeObs[19])
  if softSum <= 0.0'f32 or heightSum <= 0.0'f32:
    fail("43_terrain_obs_active expected non-zero softness/height lookahead obs")

  echo "PASS [#43]: held-out randomized eval verified (", HeldOutEvalCount,
       " distinct seeds, normHash=", hashEvalSeq(normP1),
       " blindHash=", hashEvalSeq(blindP1),
       " normMeanGates=", sumNormP1.meanGates, " blindMeanGates=", sumBlindP1.meanGates, ")"

proc main() =
  testScoringContract63()
  testDeterminism53()
  testHeldOutEval43()
  echo "ALL WAVE 4 TRACK D ARS REGRESSION TESTS (#63, #53, #43) PASSED!"

main()
