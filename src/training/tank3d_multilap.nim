# Standalone 3-Lap Multi-Pass Rutting ARS (Augmented Random Search) Trainer
# Imports the canonical 6-DOF Bekker-Wong physics core from tank3d_core.nim.

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes, parfor]
import game/sim/tank3d_core

const
  HidDim* = 18
  NumWeights* = ObsDim * HidDim + HidDim + HidDim * ActDim + ActDim
  NumPairs* = 24
  PopSize* = NumPairs * 2
  TopK* = 12
  Generations* = 85
  DefaultEvalSeed* = 0x9E3779B97F4A7C15'u64
  ArsTrainRngSeed* = 0x517CC1B727220A95'u64
  HeldOutEvalCount* = 16
  HeldOutSeedBase* = 0xD1B54A32D192ED03'u64
  HeldOutSeedStride* = 0x9E3779B97F4A7C15'u64

type
  ArsPolicy* = object
    w*: array[NumWeights, float32]

  EvalResult* = object
    reward*: float32
    gatesCleared*: int
    totalCarved*: float32
    maxRut*: float32
    lapSteps*: array[NumLaps, int]
    finished*: bool
    flipped*: bool
    finishStep*: int

  RecordedRun* = object
    json*: string
    res*: EvalResult

  HeldOutSummary* = object
    numSeeds*: int
    finishedCount*: int
    flippedCount*: int
    lap1Count*: int
    lap2Count*: int
    totalGates*: int
    meanReward*: float32
    meanGates*: float32
    meanCarved*: float32
    meanMaxRut*: float32
    fastestFinishStep*: int

func heldOutSeed*(idx: int): uint64 {.inline.} =
  HeldOutSeedBase xor (uint64(idx + 1) * HeldOutSeedStride)

proc initEvalSlot*(seed: uint64; domainRand: int32): EnvSlot =
  result = default(EnvSlot)
  result.rng = seed
  result.domainRand = domainRand
  resetSlot(result)

proc initDeterministicSlot*(): EnvSlot =
  initEvalSlot(DefaultEvalSeed, 0'i32)

proc forwardPolicy*(p: ArsPolicy; obs: array[ObsDim, float32];
                    leftOut, rightOut: var float32) =
  var hid = default(array[HidDim, float32])
  var idx = 0
  for h in 0 ..< HidDim:
    var acc = 0.0'f32
    for j in 0 ..< ObsDim:
      acc += obs[j] * p.w[idx]
      idx += 1
    hid[h] = acc
  for h in 0 ..< HidDim:
    hid[h] = float32(tanh(float64(hid[h] + p.w[idx])))
    idx += 1
  var o0, o1 = 0.0'f32
  for h in 0 ..< HidDim:
    o0 += hid[h] * p.w[idx]
    idx += 1
  for h in 0 ..< HidDim:
    o1 += hid[h] * p.w[idx]
    idx += 1
  leftOut = float32(tanh(float64(o0 + p.w[idx])))
  rightOut = float32(tanh(float64(o1 + p.w[idx + 1])))

proc naiveSteer*(t: Tank3D; gateIdx: int; leftOut, rightOut: var float32) =
  let cp = gateIdx mod NumCps
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))
  let dx = Checkpoints[cp][0] - t.pos.x
  let dz = Checkpoints[cp][1] - t.pos.z
  let dist = float32(sqrt(float64(dx * dx + dz * dz)))
  let invD = if dist > 1e-4'f32: 1.0'f32 / dist else: 0.0'f32
  let dir = v3(dx * invD, 0.0'f32, dz * invD)
  let align = clampF(dot(dir, fwd), 0.15'f32, 0.95'f32)
  let steer = clampF(dot(dir, right) * 2.0'f32, -1.0'f32, 1.0'f32)
  leftOut = clampF(align + steer * 0.85'f32, -1.0'f32, 1.0'f32)
  rightOut = clampF(align - steer * 0.85'f32, -1.0'f32, 1.0'f32)

proc distToGate*(t: Tank3D; gateIdx: int): float32 =
  let cp = gateIdx mod NumCps
  let dx = Checkpoints[cp][0] - t.pos.x
  let dz = Checkpoints[cp][1] - t.pos.z
  float32(sqrt(float64(dx * dx + dz * dz)))

# Scoring contract (#63):
# ARS episode scoring has exact parity with tank3d_core.nim:stepSlot so ARS and
# PPO optimize the same objective and print comparable returns:
#   - progress: (prevDist - dist) * 3.2
#   - belly drag: if bellyDrag > 0.04, -bellyDrag * 0.7
#   - gate bonus: +55.0; on gate TotalGates, +300.0 + (EpisodeSteps - stepCount) * 1.1
#     using 1-based e.stepCount (incremented right after stepTank3D, matching stepSlot)
#   - flip penalty: -150.0 (checked even if flipped on the finishing step)
#   - timeout: done when e.stepCount >= EpisodeSteps
#   - accumulation: per-step `rew` added once to `e.epReturn`
# Unlike stepSlot, stepArsSlot omits the trailing resetSlot(e) on `done` so ARS
# rollouts, replay export (recordRun), and determinism probes (#53) retain the
# terminal tank, soil grid, carvedTotal, and flipped state.

proc recordGateAndLap(e: var EnvSlot; rew: var float32; lastLapEnd: var int;
                      lapSteps: var array[NumLaps, int]; finished: var bool) =
  e.gateIdx += 1'i32
  rew += 55.0'f32
  let g = int(e.gateIdx)
  if g mod NumCps == 0:
    let lapNum = (g div NumCps) - 1
    if lapNum >= 0 and lapNum < NumLaps:
      lapSteps[lapNum] = int(e.stepCount) - lastLapEnd
      lastLapEnd = int(e.stepCount)
  if g >= TotalGates:
    rew += 300.0'f32 + float32(EpisodeSteps - int(e.stepCount)) * 1.1'f32
    finished = true
  else:
    e.prevDist = distToGate(e.tank, g)

proc stepArsSlot*(e: var EnvSlot; lCmd, rCmd: float32;
                  lastLapEnd: var int;
                  lapSteps: var array[NumLaps, int]): StepOutcome =
  stepTank3D(e.grid, e.tank, lCmd, rCmd, e.carvedTotal, e.maxRut)
  e.stepCount += 1'i32

  let dist = distToGate(e.tank, int(e.gateIdx))
  var rew = (e.prevDist - dist) * 3.2'f32
  e.prevDist = dist
  if e.tank.bellyDrag > 0.04'f32:
    rew -= e.tank.bellyDrag * 0.7'f32

  var done = false
  var finished = false
  if dist < GateRadius:
    recordGateAndLap(e, rew, lastLapEnd, lapSteps, finished)
    if finished:
      done = true
  if e.tank.flipped:
    rew -= 150.0'f32
    done = true
  if int(e.stepCount) >= EpisodeSteps:
    done = true

  e.epReturn += rew
  StepOutcome(
    reward: rew, done: done, finished: finished,
    epReturn: e.epReturn, gatesCleared: e.gateIdx,
    maxRut: e.maxRut, epSteps: e.stepCount
  )

proc evalMultiLapInto*(e: var EnvSlot; p: ArsPolicy; blindToRuts: bool): EvalResult =
  var lapSteps = default(array[NumLaps, int])
  var lastLapEnd = 0
  var finished = false
  var finishStep = EpisodeSteps

  for step in 0 ..< EpisodeSteps:
    var obs = buildObsArray(e)
    if blindToRuts:
      obs[14] = 0.0'f32
      obs[15] = 0.0'f32
      obs[16] = 0.0'f32
    var lCmd, rCmd = 0.0'f32
    forwardPolicy(p, obs, lCmd, rCmd)
    let outc = stepArsSlot(e, lCmd, rCmd, lastLapEnd, lapSteps)
    if outc.done:
      if outc.finished:
        finished = true
        finishStep = int(outc.epSteps)
      break

  EvalResult(
    reward: e.epReturn, gatesCleared: int(e.gateIdx),
    totalCarved: e.carvedTotal, maxRut: e.maxRut,
    lapSteps: lapSteps, finished: finished,
    flipped: e.tank.flipped, finishStep: finishStep
  )

proc evalMultiLapSeeded*(p: ArsPolicy; seed: uint64; domainRand: int32;
                         blindToRuts: bool): EvalResult =
  var e = initEvalSlot(seed, domainRand)
  evalMultiLapInto(e, p, blindToRuts)

proc evalMultiLap*(p: ArsPolicy; blindToRuts: bool): EvalResult =
  evalMultiLapSeeded(p, DefaultEvalSeed, 0'i32, blindToRuts)

proc appendFrameJson(s: var string; firstF: var bool; step: int; e: EnvSlot;
                     lCmd, rCmd: float32; prevH: var array[GridCells, float32]) =
  if not firstF: s.add ","
  firstF = false
  let curLap = min(NumLaps, (int(e.gateIdx) div NumCps) + 1)
  let t = e.tank
  s.add "{\"s\":" & $step & ",\"l\":" & $curLap & ",\"g\":" & $int(e.gateIdx) &
        ",\"p\":[" & $int(t.pos.x * 100.0'f32) & "," & $int(t.pos.y * 100.0'f32) & "," & $int(t.pos.z * 100.0'f32) & "]" &
        ",\"q\":[" & $int(t.q.x * 1000.0'f32) & "," & $int(t.q.y * 1000.0'f32) & "," & $int(t.q.z * 1000.0'f32) & "," & $int(t.q.w * 1000.0'f32) & "]" &
        ",\"c\":[" & $int(lCmd * 100.0'f32) & "," & $int(rCmd * 100.0'f32) & "]" &
        ",\"r\":" & $int(t.avgRutUnder * 100.0'f32) & ",\"d\":["
  var firstD = true
  for ci in 0 ..< GridCells:
    if abs(e.grid.height[ci] - prevH[ci]) > 0.025'f32:
      if not firstD: s.add ","
      firstD = false
      s.add $ci & "," & $int(e.grid.height[ci] * 100.0'f32) & "," & $int(e.grid.rutDepth[ci] * 100.0'f32)
      prevH[ci] = e.grid.height[ci]
  s.add "]}"

proc finishRunJson(s: var string; e: EnvSlot; lapSteps: array[NumLaps, int];
                   finished: bool) =
  s.add "],\"finished\":" & (if finished: "true" else: "false") &
        ",\"gates\":" & $int(e.gateIdx) & ",\"carved\":" & $int(e.carvedTotal * 100.0'f32) &
        ",\"maxRut\":" & $int(e.maxRut * 100.0'f32) &
        ",\"laps\":[" & $lapSteps[0] & "," & $lapSteps[1] & "," & $lapSteps[2] & "]}"

proc recordRun*(label: string; usePolicy: bool; p: ArsPolicy): RecordedRun =
  var e = initDeterministicSlot()
  var prevH = e.grid.height
  var lastLapEnd = 0
  var lapSteps = default(array[NumLaps, int])
  var finished = false
  var finishStep = EpisodeSteps
  var s = "{\"label\":\"" & label & "\",\"frames\":["
  var firstF = true

  for step in 0 ..< EpisodeSteps:
    var lCmd, rCmd = 0.0'f32
    if usePolicy: forwardPolicy(p, buildObsArray(e), lCmd, rCmd)
    else: naiveSteer(e.tank, int(e.gateIdx), lCmd, rCmd)
    let outc = stepArsSlot(e, lCmd, rCmd, lastLapEnd, lapSteps)
    if step mod 8 == 0 or outc.done:
      appendFrameJson(s, firstF, step, e, lCmd, rCmd, prevH)
    if outc.done:
      finished = outc.finished
      if outc.finished: finishStep = int(outc.epSteps)
      break

  finishRunJson(s, e, lapSteps, finished)
  RecordedRun(
    json: s,
    res: EvalResult(
      reward: e.epReturn, gatesCleared: int(e.gateIdx), totalCarved: e.carvedTotal,
      maxRut: e.maxRut, lapSteps: lapSteps, finished: finished,
      flipped: e.tank.flipped, finishStep: finishStep
    )
  )

proc initMeanPolicy*(rng: var uint64): ArsPolicy =
  result = default(ArsPolicy)
  for k in 0 ..< NumWeights:
    result.w[k] = randNormal(rng) * 0.14'f32
  result.w[NumWeights - 2] = 0.70'f32
  result.w[NumWeights - 1] = 0.70'f32

proc sampleCandidates*(rng: var uint64; meanPol: ArsPolicy; sigma: float32;
                       noises, candidates: var seq[ArsPolicy]) =
  for p in 0 ..< NumPairs:
    for k in 0 ..< NumWeights:
      let eps = randNormal(rng)
      noises[p].w[k] = eps
      candidates[p * 2].w[k] = meanPol.w[k] + sigma * eps
      candidates[p * 2 + 1].w[k] = meanPol.w[k] - sigma * eps

proc evalCandidatesParallel*(candidates: seq[ArsPolicy]; results: var seq[EvalResult];
                             seed: uint64 = DefaultEvalSeed;
                             domainRand: int32 = 0'i32; blindToRuts: bool = false) =
  let n = candidates.len
  for i in `||<`(0, n, workload = CpuBound):
    results[i] = evalMultiLapSeeded(candidates[i], seed, domainRand, blindToRuts)

proc evalCandidatesSerial*(candidates: seq[ArsPolicy]; results: var seq[EvalResult];
                           seed: uint64 = DefaultEvalSeed;
                           domainRand: int32 = 0'i32; blindToRuts: bool = false) =
  for i in 0 ..< candidates.len:
    results[i] = evalMultiLapSeeded(candidates[i], seed, domainRand, blindToRuts)

proc selectTopKPairs*(results: seq[EvalResult]; pairOrder: var seq[int]) =
  var pairScore = newSeq[float32](NumPairs)
  for p in 0 ..< NumPairs:
    pairOrder[p] = p
    let rP = results[p * 2].reward
    let rM = results[p * 2 + 1].reward
    pairScore[p] = if rP > rM: rP else: rM
  for a in 0 ..< TopK:
    var bestA = a
    for b in a + 1 ..< NumPairs:
      if pairScore[pairOrder[b]] > pairScore[pairOrder[bestA]]:
        bestA = b
    let tmp = pairOrder[a]
    pairOrder[a] = pairOrder[bestA]
    pairOrder[bestA] = tmp

proc applyArsUpdate*(meanPol: var ArsPolicy; noises: seq[ArsPolicy];
                     results: seq[EvalResult]; pairOrder: seq[int]; alpha: float32) =
  var topSum, topSum2 = 0.0'f32
  for a in 0 ..< TopK:
    let p = pairOrder[a]
    let rP = results[p * 2].reward
    let rM = results[p * 2 + 1].reward
    topSum += rP + rM
    topSum2 += rP * rP + rM * rM
  let topMean = topSum / float32(TopK * 2)
  let stdR = float32(sqrt(max(1e-6, float64(topSum2 / float32(TopK * 2) - topMean * topMean))))
  let scale = alpha / (float32(TopK) * stdR)
  for k in 0 ..< NumWeights:
    var grad = 0.0'f32
    for a in 0 ..< TopK:
      let p = pairOrder[a]
      grad += (results[p * 2].reward - results[p * 2 + 1].reward) * noises[p].w[k]
    meanPol.w[k] += scale * grad

proc summarizeGeneration(candidates: seq[ArsPolicy]; results: seq[EvalResult];
                         bestPol: var ArsPolicy; bestRes: var EvalResult;
                         sumR: var float32; genBestIdx, finCnt: var int) =
  sumR = 0.0'f32
  genBestIdx = 0
  finCnt = 0
  for i in 0 ..< PopSize:
    let r = results[i].reward
    sumR += r
    if r > results[genBestIdx].reward: genBestIdx = i
    if results[i].finished: finCnt += 1
    if r > bestRes.reward:
      bestRes = results[i]
      bestPol = candidates[i]

proc runGeneration*(gen: int; rng: var uint64; meanPol: var ArsPolicy;
                    noises, candidates: var seq[ArsPolicy];
                    results: var seq[EvalResult]; pairOrder: var seq[int];
                    bestPol: var ArsPolicy; bestRes: var EvalResult;
                    useParallel: bool = true; verbose: bool = true) =
  let prog = float32(gen - 1) / float32(Generations)
  let sigma = 0.24'f32 * (1.0'f32 - 0.55'f32 * prog)
  let alpha = 0.16'f32 * (1.0'f32 - 0.45'f32 * prog)
  sampleCandidates(rng, meanPol, sigma, noises, candidates)
  if useParallel:
    evalCandidatesParallel(candidates, results)
  else:
    evalCandidatesSerial(candidates, results)
  var sumR = 0.0'f32
  var genBestIdx, finCnt = 0
  summarizeGeneration(candidates, results, bestPol, bestRes, sumR, genBestIdx, finCnt)
  selectTopKPairs(results, pairOrder)
  applyArsUpdate(meanPol, noises, results, pairOrder, alpha)
  if verbose and (gen == 1 or gen mod 10 == 0 or gen == Generations):
    echo "Gen ", gen, " | meanR=", int(sumR / float32(PopSize)),
         " | bestGates=", results[genBestIdx].gatesCleared, "/", TotalGates,
         " | fin=", finCnt, "/", PopSize, " | bestAllTime=", int(bestRes.reward),
         " (step=", bestRes.finishStep, ", maxRut=", bestRes.maxRut, ")"

proc accumulateHeldOut(perSeed: seq[EvalResult]): HeldOutSummary =
  var sumR, sumCarved, sumMaxRut = 0.0'f64
  var totGates, finCnt, flipCnt, lap1Cnt, lap2Cnt = 0
  var fastStep = EpisodeSteps + 1
  for i in 0 ..< perSeed.len:
    let r = perSeed[i]
    sumR += float64(r.reward)
    sumCarved += float64(r.totalCarved)
    sumMaxRut += float64(r.maxRut)
    totGates += r.gatesCleared
    if r.lapSteps[0] > 0: lap1Cnt += 1
    if r.lapSteps[1] > 0: lap2Cnt += 1
    if r.finished:
      finCnt += 1
      if r.finishStep < fastStep: fastStep = r.finishStep
    if r.flipped: flipCnt += 1
  let denom = if perSeed.len > 0: float64(perSeed.len) else: 1.0
  HeldOutSummary(
    numSeeds: perSeed.len, finishedCount: finCnt, flippedCount: flipCnt,
    lap1Count: lap1Cnt, lap2Count: lap2Cnt, totalGates: totGates,
    meanReward: float32(sumR / denom), meanGates: float32(float64(totGates) / denom),
    meanCarved: float32(sumCarved / denom), meanMaxRut: float32(sumMaxRut / denom),
    fastestFinishStep: if finCnt > 0: fastStep else: EpisodeSteps
  )

proc evalHeldOutRandomized*(p: ArsPolicy; blindToRuts: bool;
                            perSeed: var seq[EvalResult];
                            numSeeds: int = HeldOutEvalCount;
                            useParallel: bool = true): HeldOutSummary =
  perSeed = newSeq[EvalResult](numSeeds)
  if useParallel:
    for i in `||<`(0, numSeeds, workload = CpuBound):
      perSeed[i] = evalMultiLapSeeded(p, heldOutSeed(i), 1'i32, blindToRuts)
  else:
    for i in 0 ..< numSeeds:
      perSeed[i] = evalMultiLapSeeded(p, heldOutSeed(i), 1'i32, blindToRuts)
  accumulateHeldOut(perSeed)

proc trainArs*(numGens: int; rngSeed: uint64; bestResOut: var EvalResult;
               meanPolOut: var ArsPolicy;
               useParallel: bool = true; verbose: bool = false): ArsPolicy =
  var rng = rngSeed
  meanPolOut = initMeanPolicy(rng)
  var noises = newSeq[ArsPolicy](NumPairs)
  var candidates = newSeq[ArsPolicy](PopSize)
  var results = newSeq[EvalResult](PopSize)
  var pairOrder = newSeq[int](NumPairs)
  result = meanPolOut
  bestResOut = evalMultiLap(meanPolOut, false)
  for gen in 1 .. numGens:
    runGeneration(gen, rng, meanPolOut, noises, candidates, results, pairOrder,
                  result, bestResOut, useParallel = useParallel, verbose = verbose)

proc exportReplayJson(path, baseJson: string; bestPol: ArsPolicy) =
  let e0 = initDeterministicSlot()
  var json = "{\"w\":" & $GridW & ",\"d\":" & $GridD & ",\"cps\":["
  for i in 0 ..< NumCps:
    if i > 0: json.add ","
    json.add "[" & $int(Checkpoints[i][0] * 10.0'f32) & "," & $int(Checkpoints[i][1] * 10.0'f32) & "]"
  json.add "],\"h\":["
  for ci in 0 ..< GridCells:
    if ci > 0: json.add ","
    json.add $int(e0.grid.baseHeight[ci] * 100.0'f32)
  json.add "],\"s\":["
  for ci in 0 ..< GridCells:
    if ci > 0: json.add ","
    json.add $int(e0.grid.softness[ci] * 100.0'f32)
  json.add "],\"runs\":[" & baseJson & "," &
           recordRun("Trained 3-Lap Rut-Aware ES", true, bestPol).json & "]}"
  var f = open(path, fmWrite)
  f.write(json)
  f.close()
  echo "  Exported multi-lap replay to ", path

proc fmtLaps*(laps: array[NumLaps, int]): string =
  "[" & $laps[0] & "," & $laps[1] & "," & $laps[2] & "]"

proc printHeldOutReport(label: string; s: HeldOutSummary; perSeed: seq[EvalResult]) =
  echo "  Held-Out [", label, "]: fin=", s.finishedCount, "/", s.numSeeds,
       " lap1=", s.lap1Count, "/", s.numSeeds, " lap2=", s.lap2Count, "/", s.numSeeds,
       " flip=", s.flippedCount, "/", s.numSeeds,
       " meanGates=", s.meanGates, "/", TotalGates,
       " meanR=", int(s.meanReward),
       " meanCarved=", s.meanCarved, " meanMaxRut=", s.meanMaxRut,
       " fastestStep=", s.fastestFinishStep
  for i in 0 ..< perSeed.len:
    let r = perSeed[i]
    echo "    seed[", i, "]=", heldOutSeed(i), " | gates=", r.gatesCleared, "/", TotalGates,
         " fin=", r.finished, " flip=", r.flipped, " step=", r.finishStep,
         " R=", int(r.reward), " carved=", r.totalCarved, " maxRut=", r.maxRut,
         " laps=", fmtLaps(r.lapSteps)

proc main() =
  var zeroPol = default(ArsPolicy)
  let baseRun = recordRun("Naive Apex Follower (Stuck in Own Ruts)", false, zeroPol)
  echo "=== Naive Checkpoint Follower (Ignores Ruts) ==="
  echo "  gates=", baseRun.res.gatesCleared, "/", TotalGates, " finished=", baseRun.res.finished,
       " carved=", baseRun.res.totalCarved, " maxRut=", baseRun.res.maxRut,
       " laps=", fmtLaps(baseRun.res.lapSteps)

  let tStart = getMonoTime().ticks
  var bestRes = default(EvalResult)
  var meanPol = default(ArsPolicy)
  let bestPol = trainArs(Generations, ArsTrainRngSeed, bestRes, meanPol,
                         useParallel = true, verbose = true)
  let elapsedSec = float64(getMonoTime().ticks - tStart) / 1_000_000_000.0
  let totalSteps = Generations * PopSize * EpisodeSteps
  let blindRes = evalMultiLap(bestPol, true)
  var hoNorm, hoBlind: seq[EvalResult] = @[]
  let hoNormSum = evalHeldOutRandomized(bestPol, false, hoNorm)
  let hoBlindSum = evalHeldOutRandomized(bestPol, true, hoBlind)

  echo ""
  echo "=== 3-Lap Multi-Pass Rutting Summary ==="
  echo "  Rollouts:     ", Generations * PopSize, " (", totalSteps, " max 3D env-steps)"
  echo "  Wall time:    ", elapsedSec, " s"
  echo "  Throughput:   ", int(float64(totalSteps) / elapsedSec), " 3D env-steps/sec"
  echo "  Naive Apex:   gates=", baseRun.res.gatesCleared, "/", TotalGates, " laps=", fmtLaps(baseRun.res.lapSteps)
  echo "  Trained ES:   gates=", bestRes.gatesCleared, "/", TotalGates, " laps=", fmtLaps(bestRes.lapSteps), " total=", bestRes.finishStep
  echo "  Rut-Blinded:  gates=", blindRes.gatesCleared, "/", TotalGates, " laps=", fmtLaps(blindRes.lapSteps), " total=", blindRes.finishStep
  echo "=== Held-Out Randomized Eval (domainRand=1, 16 unseen seeds; rut-blinded is inference-time obs[14..16]=0 ablation; softness/height/belly obs remain active) ==="
  printHeldOutReport("Normal Obs", hoNormSum, hoNorm)
  printHeldOutReport("Rut-Lookahead-Masked Ablation", hoBlindSum, hoBlind)
  exportReplayJson("build/tank3d_multilap.json", baseRun.json, bestPol)

when isMainModule:
  main()
