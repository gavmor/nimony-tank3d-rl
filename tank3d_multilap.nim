# Standalone 3-Lap Multi-Pass Rutting ARS (Augmented Random Search) Trainer
# Imports the canonical 6-DOF Bekker-Wong physics core from tank3d_core.nim.

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes, parfor]
import tank3d_core

const
  HidDim = 18
  NumWeights = ObsDim * HidDim + HidDim + HidDim * ActDim + ActDim
  NumPairs = 24
  PopSize = NumPairs * 2
  TopK = 12
  Generations = 85

type
  ArsPolicy = object
    w: array[NumWeights, float32]

  EvalResult = object
    reward: float32
    gatesCleared: int
    totalCarved: float32
    maxRut: float32
    lapSteps: array[NumLaps, int]
    finished: bool
    flipped: bool
    finishStep: int

  RecordedRun = object
    json: string
    res: EvalResult

proc initDeterministicSlot(): EnvSlot =
  result = default(EnvSlot)
  result.rng = 0x9E3779B97F4A7C15'u64
  result.domainRand = 0'i32
  resetSlot(result)

proc forwardPolicy(p: ArsPolicy; obs: array[ObsDim, float32];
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

proc naiveSteer(t: Tank3D; gateIdx: int; leftOut, rightOut: var float32) =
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

proc distToGate(t: Tank3D; gateIdx: int): float32 =
  let cp = gateIdx mod NumCps
  let dx = Checkpoints[cp][0] - t.pos.x
  let dz = Checkpoints[cp][1] - t.pos.z
  float32(sqrt(float64(dx * dx + dz * dz)))

proc advanceGate(e: var EnvSlot; step: int; lastLapEnd: var int;
                 lapSteps: var array[NumLaps, int]; finished: var bool): float32 =
  e.gateIdx += 1'i32
  result = 55.0'f32
  let g = int(e.gateIdx)
  if g mod NumCps == 0:
    let lapNum = (g div NumCps) - 1
    if lapNum >= 0 and lapNum < NumLaps:
      lapSteps[lapNum] = (step + 1) - lastLapEnd
      lastLapEnd = step + 1
  if g >= TotalGates:
    result += 300.0'f32 + float32(EpisodeSteps - step) * 1.1'f32
    finished = true
  else:
    e.prevDist = distToGate(e.tank, g)

proc evalMultiLap(p: ArsPolicy; blindToRuts: bool): EvalResult =
  var e = initDeterministicSlot()
  var reward = 0.0'f32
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
    stepTank3D(e.grid, e.tank, lCmd, rCmd, e.carvedTotal, e.maxRut)

    let dist = distToGate(e.tank, int(e.gateIdx))
    reward += (e.prevDist - dist) * 3.2'f32
    e.prevDist = dist
    if e.tank.bellyDrag > 0.04'f32:
      reward -= e.tank.bellyDrag * 0.7'f32
    if dist < GateRadius:
      reward += advanceGate(e, step, lastLapEnd, lapSteps, finished)
    if finished:
      finishStep = step + 1
      break
    if e.tank.flipped:
      reward -= 150.0'f32
      break

  EvalResult(
    reward: reward, gatesCleared: int(e.gateIdx),
    totalCarved: e.carvedTotal, maxRut: e.maxRut,
    lapSteps: lapSteps, finished: finished,
    flipped: e.tank.flipped, finishStep: finishStep
  )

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

proc recordRun(label: string; usePolicy: bool; p: ArsPolicy): RecordedRun =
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
    if usePolicy:
      forwardPolicy(p, buildObsArray(e), lCmd, rCmd)
    else:
      naiveSteer(e.tank, int(e.gateIdx), lCmd, rCmd)
    stepTank3D(e.grid, e.tank, lCmd, rCmd, e.carvedTotal, e.maxRut)
    if distToGate(e.tank, int(e.gateIdx)) < GateRadius:
      discard advanceGate(e, step, lastLapEnd, lapSteps, finished)
    if step mod 8 == 0 or finished or e.tank.flipped or step == EpisodeSteps - 1:
      appendFrameJson(s, firstF, step, e, lCmd, rCmd, prevH)
    if finished or e.tank.flipped:
      finishStep = step + 1
      break

  s.add "],\"finished\":" & (if finished: "true" else: "false") &
        ",\"gates\":" & $int(e.gateIdx) & ",\"carved\":" & $int(e.carvedTotal * 100.0'f32) &
        ",\"maxRut\":" & $int(e.maxRut * 100.0'f32) &
        ",\"laps\":[" & $lapSteps[0] & "," & $lapSteps[1] & "," & $lapSteps[2] & "]}"
  RecordedRun(
    json: s,
    res: EvalResult(
      gatesCleared: int(e.gateIdx), totalCarved: e.carvedTotal, maxRut: e.maxRut,
      lapSteps: lapSteps, finished: finished, flipped: e.tank.flipped, finishStep: finishStep
    )
  )

proc selectTopKPairs(results: seq[EvalResult]; pairOrder: var seq[int]) =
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

proc applyArsUpdate(meanPol: var ArsPolicy; noises: seq[ArsPolicy];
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

proc runGeneration(gen: int; rng: var uint64; meanPol: var ArsPolicy;
                   noises, candidates: var seq[ArsPolicy];
                   results: var seq[EvalResult]; pairOrder: var seq[int];
                   bestPol: var ArsPolicy; bestRes: var EvalResult) =
  let prog = float32(gen - 1) / float32(Generations)
  let sigma = 0.24'f32 * (1.0'f32 - 0.55'f32 * prog)
  let alpha = 0.16'f32 * (1.0'f32 - 0.45'f32 * prog)
  for p in 0 ..< NumPairs:
    for k in 0 ..< NumWeights:
      let eps = randNormal(rng)
      noises[p].w[k] = eps
      candidates[p * 2].w[k] = meanPol.w[k] + sigma * eps
      candidates[p * 2 + 1].w[k] = meanPol.w[k] - sigma * eps

  for i in `||<`(0, PopSize, workload = CpuBound):
    results[i] = evalMultiLap(candidates[i], false)

  var sumR = 0.0'f32
  var genBestIdx = 0
  var finCnt = 0
  for i in 0 ..< PopSize:
    let r = results[i].reward
    sumR += r
    if r > results[genBestIdx].reward: genBestIdx = i
    if results[i].finished: finCnt += 1
    if r > bestRes.reward:
      bestRes = results[i]
      bestPol = candidates[i]

  selectTopKPairs(results, pairOrder)
  applyArsUpdate(meanPol, noises, results, pairOrder, alpha)
  if gen == 1 or gen mod 10 == 0 or gen == Generations:
    echo "Gen ", gen, " | meanR=", int(sumR / float32(PopSize)),
         " | bestGates=", results[genBestIdx].gatesCleared, "/", TotalGates,
         " | fin=", finCnt, "/", PopSize, " | bestAllTime=", int(bestRes.reward),
         " (step=", bestRes.finishStep, ", maxRut=", bestRes.maxRut, ")"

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

proc fmtLaps(laps: array[NumLaps, int]): string =
  "[" & $laps[0] & "," & $laps[1] & "," & $laps[2] & "]"

proc main() =
  var rng: uint64 = 0x517CC1B727220A95'u64
  var zeroPol = default(ArsPolicy)
  let baseRun = recordRun("Naive Apex Follower (Stuck in Own Ruts)", false, zeroPol)
  echo "=== Naive Checkpoint Follower (Ignores Ruts) ==="
  echo "  gates=", baseRun.res.gatesCleared, "/", TotalGates, " finished=", baseRun.res.finished,
       " carved=", baseRun.res.totalCarved, " maxRut=", baseRun.res.maxRut,
       " laps=", fmtLaps(baseRun.res.lapSteps)

  var meanPol = default(ArsPolicy)
  for k in 0 ..< NumWeights:
    meanPol.w[k] = randNormal(rng) * 0.14'f32
  meanPol.w[NumWeights - 2] = 0.70'f32
  meanPol.w[NumWeights - 1] = 0.70'f32

  var noises = newSeq[ArsPolicy](NumPairs)
  var candidates = newSeq[ArsPolicy](PopSize)
  var results = newSeq[EvalResult](PopSize)
  var pairOrder = newSeq[int](NumPairs)
  var bestPol = meanPol
  var bestRes = evalMultiLap(meanPol, false)

  let tStart = getMonoTime().ticks
  for gen in 1 .. Generations:
    runGeneration(gen, rng, meanPol, noises, candidates, results, pairOrder, bestPol, bestRes)
  let elapsedSec = float64(getMonoTime().ticks - tStart) / 1_000_000_000.0
  let totalSteps = Generations * PopSize * EpisodeSteps
  let blindRes = evalMultiLap(bestPol, true)

  echo ""
  echo "=== 3-Lap Multi-Pass Rutting Summary ==="
  echo "  Rollouts:     ", Generations * PopSize, " (", totalSteps, " max 3D env-steps)"
  echo "  Wall time:    ", elapsedSec, " s"
  echo "  Throughput:   ", int(float64(totalSteps) / elapsedSec), " 3D env-steps/sec"
  echo "  Naive Apex:   gates=", baseRun.res.gatesCleared, "/", TotalGates, " laps=", fmtLaps(baseRun.res.lapSteps)
  echo "  Trained ES:   gates=", bestRes.gatesCleared, "/", TotalGates, " laps=", fmtLaps(bestRes.lapSteps), " total=", bestRes.finishStep
  echo "  Rut-Blinded:  gates=", blindRes.gatesCleared, "/", TotalGates, " laps=", fmtLaps(blindRes.lapSteps), " total=", blindRes.finishStep
  exportReplayJson("build/tank3d_multilap.json", baseRun.json, bestPol)

main()
