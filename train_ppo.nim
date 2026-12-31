# Zero-Dependency Pure-Nimony PPO Trainer for 3D 6-DOF Deformable-Soil Tank
# No Python, no PyTorch, no external libraries.
# Implements:
#   - Vectorized 6-DOF multi-lap deformable-soil rollouts (||< parallel)
#   - 2-hidden-layer Tanh Actor-Critic MLP (21 -> 64 -> 64 -> 2 / 1)
#   - Generalized Advantage Estimation (GAE)
#   - Exact analytical backprop (verified at startup via finite-difference check)
#   - Parallel minibatch gradient accumulation (||<) + global norm clip + Adam
#
# Build & run:
#   nimony c --opt:speed -r train_ppo.nim
#   nimony n --opt:speed -r train_ppo.nim   (no C compiler required!)

import std / [syncio, math, monotimes, parfor, assertions]
import tank3d_core

const
  Hid = 48

  # Flat parameter layout inside Params.p (6,917 float32 weights total)
  OffAW1 = 0
  OffAB1 = OffAW1 + Hid * ObsDim
  OffAW2 = OffAB1 + Hid
  OffAB2 = OffAW2 + Hid * Hid
  OffAW3 = OffAB2 + Hid
  OffAB3 = OffAW3 + ActDim * Hid
  OffALogStd = OffAB3 + ActDim

  OffCW1 = OffALogStd + ActDim
  OffCB1 = OffCW1 + Hid * ObsDim
  OffCW2 = OffCB1 + Hid
  OffCB2 = OffCW2 + Hid * Hid
  OffCW3 = OffCB2 + Hid
  OffCB3 = OffCW3 + Hid
  TotalParams = OffCB3 + 1

  # PPO hyperparameters
  NumEnvs = 64
  RolloutSteps = 128
  BatchSize = NumEnvs * RolloutSteps  # 8,192 transitions per update
  NumUpdates = 180                    # ~1.47M total 3D env-steps (5,760 Adam steps)
  UpdateEpochs = 4
  NumMinibatches = 8
  MinibatchSize = BatchSize div NumMinibatches
  GradWorkers = 4

  Gamma = 0.992'f32
  GaeLambda = 0.95'f32
  ClipCoef = 0.20'f32
  VfCoef = 0.50'f32
  EntCoef = 0.002'f32
  RewardScale = 0.02'f32
  BaseLr = 2.5e-3'f32
  MaxGradNorm = 0.5'f32
  AdamBeta1 = 0.9'f32
  AdamBeta2 = 0.999'f32
  AdamEps = 1e-5'f32
  HalfLog2Pi = 0.9189385332'f32

type
  Params = object
    p: array[TotalParams, float32]

  GradStats = object
    g: array[TotalParams, float32]
    pgLoss: float64
    vLoss: float64
    entSum: float64
    clipFrac: float64

  ForwardCache = object
    ah1, ah2: array[Hid, float32]
    mean: array[ActDim, float32]
    ch1, ch2: array[Hid, float32]
    value: float32

  RolloutBuffers = object
    obs: array[BatchSize * ObsDim, float32]
    act: array[BatchSize * ActDim, float32]
    logp: array[BatchSize, float32]
    val: array[BatchSize, float32]
    rew: array[BatchSize, float32]
    done: array[BatchSize, uint8]
    adv: array[BatchSize, float32]
    ret: array[BatchSize, float32]

  StepMetrics = object
    epReturn: float32
    gates: int32
    maxRut: float32
    finished: uint8
    done: uint8

# --- MLP Forward, LogProb & Analytical Backprop ----------------------------

proc initParams(par: var Params; rng: var uint64) =
  par = default(Params)
  let s1 = float32(sqrt(2.0 / float64(ObsDim + Hid)))
  let s2 = float32(sqrt(2.0 / float64(Hid + Hid)))
  let sA = 0.05'f32
  let sC = float32(sqrt(1.0 / float64(Hid)))

  for i in 0 ..< Hid * ObsDim:
    par.p[OffAW1 + i] = randNormal(rng) * s1
    par.p[OffCW1 + i] = randNormal(rng) * s1
  for i in 0 ..< Hid * Hid:
    par.p[OffAW2 + i] = randNormal(rng) * s2
    par.p[OffCW2 + i] = randNormal(rng) * s2
  for i in 0 ..< ActDim * Hid:
    par.p[OffAW3 + i] = randNormal(rng) * sA
  for i in 0 ..< Hid:
    par.p[OffCW3 + i] = randNormal(rng) * sC

  # Gentle forward initial bias so the tank rolls out immediately
  par.p[OffAB3 + 0] = 0.55'f32
  par.p[OffAB3 + 1] = 0.55'f32
  par.p[OffALogStd + 0] = -0.50'f32
  par.p[OffALogStd + 1] = -0.50'f32

proc forwardActorCritic(par: Params; obs: ptr UncheckedArray[float32];
                        obsOff: int; cache: var ForwardCache) {.inline.} =
  # Actor layer 1: ObsDim -> Hid (tanh)
  for h in 0 ..< Hid:
    var acc = par.p[OffAB1 + h]
    let row = OffAW1 + h * ObsDim
    for j in 0 ..< ObsDim:
      acc += par.p[row + j] * obs[obsOff + j]
    cache.ah1[h] = float32(tanh(float64(acc)))

  # Actor layer 2: Hid -> Hid (tanh)
  for h in 0 ..< Hid:
    var acc = par.p[OffAB2 + h]
    let row = OffAW2 + h * Hid
    for j in 0 ..< Hid:
      acc += par.p[row + j] * cache.ah1[j]
    cache.ah2[h] = float32(tanh(float64(acc)))

  # Actor head: Hid -> ActDim (linear mean)
  for a in 0 ..< ActDim:
    var acc = par.p[OffAB3 + a]
    let row = OffAW3 + a * Hid
    for j in 0 ..< Hid:
      acc += par.p[row + j] * cache.ah2[j]
    cache.mean[a] = acc

  # Critic layer 1: ObsDim -> Hid (tanh)
  for h in 0 ..< Hid:
    var acc = par.p[OffCB1 + h]
    let row = OffCW1 + h * ObsDim
    for j in 0 ..< ObsDim:
      acc += par.p[row + j] * obs[obsOff + j]
    cache.ch1[h] = float32(tanh(float64(acc)))

  # Critic layer 2: Hid -> Hid (tanh)
  for h in 0 ..< Hid:
    var acc = par.p[OffCB2 + h]
    let row = OffCW2 + h * Hid
    for j in 0 ..< Hid:
      acc += par.p[row + j] * cache.ch1[j]
    cache.ch2[h] = float32(tanh(float64(acc)))

  # Critic head: Hid -> 1
  var v = par.p[OffCB3]
  for j in 0 ..< Hid:
    v += par.p[OffCW3 + j] * cache.ch2[j]
  cache.value = v

func gaussianLogProb(par: Params; mean: array[ActDim, float32];
                     a0, a1: float32): float32 {.inline.} =
  let ls0 = par.p[OffALogStd + 0]
  let ls1 = par.p[OffALogStd + 1]
  let invS0 = float32(exp(float64(-ls0)))
  let invS1 = float32(exp(float64(-ls1)))
  let z0 = (a0 - mean[0]) * invS0
  let z1 = (a1 - mean[1]) * invS1
  result = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi

proc ppoSampleLossAndGrad(par: Params;
                          obs: ptr UncheckedArray[float32]; obsOff: int;
                          a0, a1, oldLogp, adv, retVal: float32;
                          invN: float32;
                          acc: var GradStats): float64 =
  var c = default(ForwardCache)
  forwardActorCritic(par, obs, obsOff, c)

  let ls0 = par.p[OffALogStd + 0]
  let ls1 = par.p[OffALogStd + 1]
  let invS0 = float32(exp(float64(-ls0)))
  let invS1 = float32(exp(float64(-ls1)))
  let z0 = (a0 - c.mean[0]) * invS0
  let z1 = (a1 - c.mean[1]) * invS1
  let newLogp = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi

  let ratio = float32(exp(float64(clampF(newLogp - oldLogp, -10.0'f32, 10.0'f32))))
  let clippedRatio = clampF(ratio, 1.0'f32 - ClipCoef, 1.0'f32 + ClipCoef)
  let surr1 = -adv * ratio
  let surr2 = -adv * clippedRatio

  # PPO clipped surrogate: max(-adv*ratio, -adv*clippedRatio)
  var pgLoss: float32
  var dLogp: float32
  if surr1 >= surr2:
    pgLoss = surr1
    dLogp = -adv * ratio * invN
  else:
    pgLoss = surr2
    dLogp = 0.0'f32
    acc.clipFrac += 1.0

  let ent = (ls0 + ls1) + 2.0'f32 * (0.5'f32 + HalfLog2Pi)
  let vDiff = c.value - retVal
  let vLoss = 0.5'f32 * vDiff * vDiff

  acc.pgLoss += float64(pgLoss)
  acc.vLoss += float64(vLoss)
  acc.entSum += float64(ent)

  # --- Actor backward ---
  var dMean: array[ActDim, float32] = [
    dLogp * z0 * invS0,
    dLogp * z1 * invS1
  ]
  acc.g[OffALogStd + 0] += dLogp * (z0 * z0 - 1.0'f32) - EntCoef * invN
  acc.g[OffALogStd + 1] += dLogp * (z1 * z1 - 1.0'f32) - EntCoef * invN

  var dAH2 = default(array[Hid, float32])
  for a in 0 ..< ActDim:
    let dm = dMean[a]
    acc.g[OffAB3 + a] += dm
    let row = OffAW3 + a * Hid
    for j in 0 ..< Hid:
      acc.g[row + j] += dm * c.ah2[j]
      dAH2[j] += dm * par.p[row + j]

  var dAH1 = default(array[Hid, float32])
  for h in 0 ..< Hid:
    let dPre = dAH2[h] * (1.0'f32 - c.ah2[h] * c.ah2[h])
    acc.g[OffAB2 + h] += dPre
    let row = OffAW2 + h * Hid
    for j in 0 ..< Hid:
      acc.g[row + j] += dPre * c.ah1[j]
      dAH1[j] += dPre * par.p[row + j]

  for h in 0 ..< Hid:
    let dPre = dAH1[h] * (1.0'f32 - c.ah1[h] * c.ah1[h])
    acc.g[OffAB1 + h] += dPre
    let row = OffAW1 + h * ObsDim
    for j in 0 ..< ObsDim:
      acc.g[row + j] += dPre * obs[obsOff + j]

  # --- Critic backward ---
  let dVal = VfCoef * vDiff * invN
  acc.g[OffCB3] += dVal

  var dCH2 = default(array[Hid, float32])
  for j in 0 ..< Hid:
    acc.g[OffCW3 + j] += dVal * c.ch2[j]
    dCH2[j] = dVal * par.p[OffCW3 + j]

  var dCH1 = default(array[Hid, float32])
  for h in 0 ..< Hid:
    let dPre = dCH2[h] * (1.0'f32 - c.ch2[h] * c.ch2[h])
    acc.g[OffCB2 + h] += dPre
    let row = OffCW2 + h * Hid
    for j in 0 ..< Hid:
      acc.g[row + j] += dPre * c.ch1[j]
      dCH1[j] += dPre * par.p[row + j]

  for h in 0 ..< Hid:
    let dPre = dCH1[h] * (1.0'f32 - c.ch1[h] * c.ch1[h])
    acc.g[OffCB1 + h] += dPre
    let row = OffCW1 + h * ObsDim
    for j in 0 ..< ObsDim:
      acc.g[row + j] += dPre * obs[obsOff + j]

  result = float64(pgLoss) + float64(VfCoef * vLoss) - float64(EntCoef * ent)

# --- Startup Finite-Difference Gradient Check ------------------------------

proc verifyGradients(par: Params) =
  var testObs = default(array[ObsDim, float32])
  for i in 0 ..< ObsDim:
    testObs[i] = float32(sin(float64(i + 1) * 0.73))
  let obsPtr = cast[ptr UncheckedArray[float32]](addr testObs[0])
  var c0 = default(ForwardCache)
  forwardActorCritic(par, obsPtr, 0, c0)
  let a0 = 0.42'f32
  let a1 = -0.31'f32
  let oldLogp = gaussianLogProb(par, c0.mean, a0, a1) - 0.05'f32
  let adv = 0.85'f32
  let retVal = 1.40'f32

  var ana = default(GradStats)
  discard ppoSampleLossAndGrad(par, obsPtr, 0, a0, a1, oldLogp, adv, retVal, 1.0'f32, ana)

  # Spot-check parameters across every layer (actor W1/B1/W2/W3/B3/LogStd + critic W1/W2/W3/B3)
  let probes: array[12, int] = [
    OffAW1 + 5, OffAB1 + 3, OffAW2 + 77, OffAB2 + 9, OffAW3 + 11, OffAB3 + 0,
    OffALogStd + 0, OffALogStd + 1,
    OffCW1 + 8, OffCW2 + 91, OffCW3 + 17, OffCB3
  ]
  const Eps = 5e-3'f32
  var maxRelErr = 0.0
  var pMut = par
  for pi in 0 ..< probes.len:
    let k = probes[pi]
    let orig = pMut.p[k]
    var dummy = default(GradStats)
    pMut.p[k] = orig + Eps
    let lp = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, adv, retVal, 1.0'f32, dummy)
    pMut.p[k] = orig - Eps
    let lm = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, adv, retVal, 1.0'f32, dummy)
    pMut.p[k] = orig
    let numG = (lp - lm) / (2.0 * float64(Eps))
    let anaG = float64(ana.g[k])
    let err = abs(numG - anaG)
    let tol = 5e-5 + 2e-2 * max(abs(numG), abs(anaG))
    if err > tol:
      echo "  [gradcheck mismatch] probe=", pi, " k=", k, " num=", numG, " ana=", anaG, " err=", err
      doAssert false, "Backprop finite-difference gradient check failed!"
    if err > maxRelErr: maxRelErr = err

  echo "[gradcheck] PASSED across all 12 actor/critic layer probes (maxAbsErr=", maxRelErr, ")"

# --- Greedy Evaluation (Fixed 3-Lap Circuit + Domain-Randomized Batch) -----

proc evalGreedy(par: Params; domainRand: int32; numTrials: int; seed: uint64) =
  var totGates = 0
  var totFin = 0
  var totSteps = 0
  var totRet = 0.0
  var maxRutSum = 0.0
  var bestLaps = default(array[NumLaps, int])
  var bestSteps = EpisodeSteps

  for tr in 0 ..< numTrials:
    var e = default(EnvSlot)
    e.rng = seed xor (uint64(tr + 1) * 0x9E3779B97F4A7C15'u64)
    e.domainRand = domainRand
    resetSlot(e)

    var laps = default(array[NumLaps, int])
    var lastLapStep = 0
    var prevGate = 0'i32
    var finalRes = default(StepOutcome)

    for step in 0 ..< EpisodeSteps:
      var obsArr = buildObsArray(e)
      var c = default(ForwardCache)
      forwardActorCritic(par, cast[ptr UncheckedArray[float32]](addr obsArr[0]), 0, c)
      let lCmd = float32(tanh(float64(c.mean[0])))
      let rCmd = float32(tanh(float64(c.mean[1])))
      let res = stepSlot(e, lCmd, rCmd)
      if res.gatesCleared > prevGate and res.gatesCleared mod int32(NumCps) == 0:
        let li = int(res.gatesCleared div int32(NumCps)) - 1
        if li >= 0 and li < NumLaps:
          laps[li] = (step + 1) - lastLapStep
          lastLapStep = step + 1
      prevGate = res.gatesCleared
      finalRes = res
      if res.done:
        break

    totGates += int(finalRes.gatesCleared)
    if finalRes.finished:
      totFin += 1
      if int(finalRes.epSteps) < bestSteps:
        bestSteps = int(finalRes.epSteps)
        bestLaps = laps
    totSteps += int(finalRes.epSteps)
    totRet += float64(finalRes.epReturn)
    maxRutSum += float64(finalRes.maxRut)

  let label = if domainRand == 0: "Fixed 3-Lap Circuit" else: "Domain-Randomized (" & $numTrials & " tracks)"
  echo "  Eval [", label, "]: ",
       "meanRet=", int(totRet / float64(numTrials)),
       " | meanGates=", float64(totGates) / float64(numTrials), "/18",
       " | fin=", totFin, "/", numTrials,
       " | meanMaxRut=", maxRutSum / float64(numTrials), "m"
  if totFin > 0:
    echo "    -> fastest 3-lap run: ", bestSteps, " steps (laps=[",
         bestLaps[0], ", ", bestLaps[1], ", ", bestLaps[2], "])"

proc saveWeights(path: string; par: Params) =
  var f = open(path, fmWrite)
  discard f.writeBuffer(addr par.p[0], sizeof(par.p))
  f.close()

# --- Main Pure-Nimony PPO Training Loop ------------------------------------

proc main() =
  var rng: uint64 = 0xA24BAED4963EE407'u64

  var par = default(Params)
  initParams(par, rng)
  verifyGradients(par)

  # Adam optimizer state
  var adamM = default(Params)
  var adamV = default(Params)
  var adamStep = 0

  # Vectorized environments + rollout storage (heap-allocated so stack stays small)
  let envs = cast[ptr UncheckedArray[EnvSlot]](alloc0(sizeof(EnvSlot) * NumEnvs))
  let buf = cast[ptr RolloutBuffers](alloc0(sizeof(RolloutBuffers)))
  let curObs = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * NumEnvs * ObsDim))
  let curDone = cast[ptr UncheckedArray[uint8]](alloc0(sizeof(uint8) * NumEnvs))
  let stepMetrics = cast[ptr UncheckedArray[StepMetrics]](alloc0(sizeof(StepMetrics) * NumEnvs))
  let workerGrads = cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
  var perm = newSeq[int32](BatchSize)
  for i in 0 ..< BatchSize:
    perm[i] = int32(i)

  # Reset all 64 domain-randomized environments in parallel
  for e in 0 ..< NumEnvs:
    envs[e].rng = 0xC6A4A7935BD1E995'u64 xor (uint64(e + 1) * 0xBF58476D1CE4E5B9'u64)
    envs[e].domainRand = 1'i32
  for e in `||<`(0, NumEnvs, workload = CpuBound):
    resetSlot(envs[e])
    let o = buildObsArray(envs[e])
    for k in 0 ..< ObsDim:
      curObs[e * ObsDim + k] = o[k]
    curDone[e] = 0'u8

  echo "=== Pure-Nimony PPO: ", NumEnvs, " envs x ", RolloutSteps, " steps x ",
       NumUpdates, " updates (", BatchSize * NumUpdates, " 3D env-steps) ==="
  echo "  Network: Actor(21->", Hid, "->", Hid, "->2) + Critic(21->", Hid, "->", Hid, "->1) = ", TotalParams, " params"
  evalGreedy(par, 0'i32, 1, 777'u64)

  let tStart = getMonoTime().ticks
  var totalEnvSteps = 0

  var epCount = 0
  var epRetSum = 0.0
  var epGatesSum = 0.0
  var epRutSum = 0.0
  var epFinSum = 0

  let obsPtr = cast[ptr UncheckedArray[float32]](addr buf.obs[0])
  let actPtr = cast[ptr UncheckedArray[float32]](addr buf.act[0])

  for upd in 1 .. NumUpdates:
    let frac = 1.0'f32 - float32(upd - 1) / float32(NumUpdates)
    let lr = max(2e-5'f32, BaseLr * frac)

    # 1. Parallel rollout collection across all 64 3D environments (||<)
    let std0 = float32(exp(float64(par.p[OffALogStd + 0])))
    let std1 = float32(exp(float64(par.p[OffALogStd + 1])))
    let parSnap = par

    for step in 0 ..< RolloutSteps:
      let baseRow = step * NumEnvs
      for e in `||<`(0, NumEnvs, workload = CpuBound):
        let row = baseRow + e
        let oOff = row * ObsDim
        let curOff = e * ObsDim
        for k in 0 ..< ObsDim:
          buf.obs[oOff + k] = curObs[curOff + k]
        buf.done[row] = curDone[e]

        var c = default(ForwardCache)
        forwardActorCritic(parSnap, curObs, curOff, c)
        let a0 = c.mean[0] + std0 * randNormal(envs[e].rng)
        let a1 = c.mean[1] + std1 * randNormal(envs[e].rng)
        buf.act[row * ActDim + 0] = a0
        buf.act[row * ActDim + 1] = a1
        buf.logp[row] = gaussianLogProb(parSnap, c.mean, a0, a1)
        buf.val[row] = c.value

        let res = stepSlot(envs[e], float32(tanh(float64(a0))), float32(tanh(float64(a1))))
        buf.rew[row] = res.reward * RewardScale
        curDone[e] = if res.done: 1'u8 else: 0'u8

        let nextO = buildObsArray(envs[e])
        for k in 0 ..< ObsDim:
          curObs[curOff + k] = nextO[k]

        stepMetrics[e] = StepMetrics(
          epReturn: res.epReturn,
          gates: res.gatesCleared,
          maxRut: res.maxRut,
          finished: if res.finished: 1'u8 else: 0'u8,
          done: if res.done: 1'u8 else: 0'u8
        )

      for e in 0 ..< NumEnvs:
        if stepMetrics[e].done != 0'u8:
          epCount += 1
          epRetSum += float64(stepMetrics[e].epReturn)
          epGatesSum += float64(stepMetrics[e].gates)
          epRutSum += float64(stepMetrics[e].maxRut)
          epFinSum += int(stepMetrics[e].finished)

    totalEnvSteps += BatchSize

    # 2. GAE (Generalized Advantage Estimation) in parallel across envs
    for e in `||<`(0, NumEnvs, workload = CpuBound):
      var c = default(ForwardCache)
      forwardActorCritic(parSnap, curObs, e * ObsDim, c)
      var nextVal = c.value
      var nextNonTerm = if curDone[e] != 0'u8: 0.0'f32 else: 1.0'f32
      var lastGae = 0.0'f32
      var t = RolloutSteps - 1
      while t >= 0:
        let idx = t * NumEnvs + e
        let delta = buf.rew[idx] + Gamma * nextVal * nextNonTerm - buf.val[idx]
        lastGae = delta + Gamma * GaeLambda * nextNonTerm * lastGae
        buf.adv[idx] = lastGae
        buf.ret[idx] = lastGae + buf.val[idx]
        nextVal = buf.val[idx]
        nextNonTerm = if buf.done[idx] != 0'u8: 0.0'f32 else: 1.0'f32
        t -= 1

    # 3. PPO Clipped Surrogate Updates (parallel minibatch backprop + Adam)
    var lastPg = 0.0
    var lastVl = 0.0
    var lastClip = 0.0

    for ep in 0 ..< UpdateEpochs:
      # Fisher-Yates shuffle of batch indices
      var i = BatchSize - 1
      while i > 0:
        let j = int(nextU64(rng) mod uint64(i + 1))
        let tmp = perm[i]
        perm[i] = perm[j]
        perm[j] = tmp
        i -= 1

      for mb in 0 ..< NumMinibatches:
        let mbStart = mb * MinibatchSize

        # Per-minibatch advantage normalization
        var sumA = 0.0
        var sumA2 = 0.0
        for m in 0 ..< MinibatchSize:
          let a = float64(buf.adv[int(perm[mbStart + m])])
          sumA += a
          sumA2 += a * a
        let meanA = float32(sumA / float64(MinibatchSize))
        let invStdA = float32(1.0 / (sqrt(max(1e-8, sumA2 / float64(MinibatchSize) - (sumA / float64(MinibatchSize)) * (sumA / float64(MinibatchSize)))) + 1e-8))

        let parCur = par
        let chunk = MinibatchSize div GradWorkers
        let invMb = 1.0'f32 / float32(MinibatchSize)
        let permPtr = cast[ptr UncheckedArray[int32]](addr perm[0])

        # Parallel gradient accumulation across 4 workers (zero atomics!)
        for w in `||<`(0, GradWorkers, workload = CpuBound):
          workerGrads[w] = default(GradStats)
          let lo = mbStart + w * chunk
          let hi = lo + chunk
          for m in lo ..< hi:
            let idx = int(permPtr[m])
            let normAdv = (buf.adv[idx] - meanA) * invStdA
            discard ppoSampleLossAndGrad(
              parCur, obsPtr, idx * ObsDim,
              actPtr[idx * ActDim + 0], actPtr[idx * ActDim + 1],
              buf.logp[idx], normAdv, buf.ret[idx],
              invMb, workerGrads[w]
            )

        # Reduce worker gradients + global L2 norm clipping
        var grad = default(Params)
        var pgSum = 0.0
        var vlSum = 0.0
        var clipSum = 0.0
        for w in 0 ..< GradWorkers:
          pgSum += workerGrads[w].pgLoss
          vlSum += workerGrads[w].vLoss
          clipSum += workerGrads[w].clipFrac
          for k in 0 ..< TotalParams:
            grad.p[k] += workerGrads[w].g[k]

        var gNorm2 = 0.0
        for k in 0 ..< TotalParams:
          let gk = float64(grad.p[k])
          gNorm2 += gk * gk
        let gNorm = float32(sqrt(gNorm2))
        let clipScale = if gNorm > MaxGradNorm: MaxGradNorm / gNorm else: 1.0'f32

        # Adam parameter update
        adamStep += 1
        let bc1 = 1.0'f32 - float32(pow(float64(AdamBeta1), float64(adamStep)))
        let bc2 = 1.0'f32 - float32(pow(float64(AdamBeta2), float64(adamStep)))
        for k in 0 ..< TotalParams:
          let g = grad.p[k] * clipScale
          adamM.p[k] = AdamBeta1 * adamM.p[k] + (1.0'f32 - AdamBeta1) * g
          adamV.p[k] = AdamBeta2 * adamV.p[k] + (1.0'f32 - AdamBeta2) * g * g
          let mHat = adamM.p[k] / bc1
          let vHat = adamV.p[k] / bc2
          par.p[k] -= lr * mHat / (float32(sqrt(float64(vHat))) + AdamEps)

        par.p[OffALogStd + 0] = clampF(par.p[OffALogStd + 0], -2.2'f32, 0.2'f32)
        par.p[OffALogStd + 1] = clampF(par.p[OffALogStd + 1], -2.2'f32, 0.2'f32)

        lastPg = pgSum / float64(MinibatchSize)
        lastVl = vlSum / float64(MinibatchSize)
        lastClip = clipSum / float64(MinibatchSize)

    if upd == 1 or upd mod 10 == 0 or upd == NumUpdates:
      let elapsed = max(1e-6, float64(getMonoTime().ticks - tStart) / 1_000_000_000.0)
      let sps = int(float64(totalEnvSteps) / elapsed)
      if epCount > 0:
        echo "upd ", upd, "/", NumUpdates,
             " | steps=", totalEnvSteps,
             " | sps=", sps,
             " | epRet=", int(epRetSum / float64(epCount)),
             " | gates=", int(epGatesSum * 10.0 / float64(epCount)), "/180(x10)",
             " | fin=", epFinSum, "/", epCount,
             " | maxRut=", epRutSum / float64(epCount), "m",
             " | vL=", lastVl, " clip=", lastClip
        epCount = 0
        epRetSum = 0.0
        epGatesSum = 0.0
        epRutSum = 0.0
        epFinSum = 0
      else:
        echo "upd ", upd, "/", NumUpdates, " | steps=", totalEnvSteps, " | sps=", sps,
             " | pgL=", lastPg, " vL=", lastVl

  let totalSec = float64(getMonoTime().ticks - tStart) / 1_000_000_000.0
  echo ""
  echo "=== Pure-Nimony PPO Training Complete ==="
  echo "  Total 3D env-steps: ", totalEnvSteps, " in ", totalSec, " s (",
       int(float64(totalEnvSteps) / totalSec), " end-to-end steps/sec incl. backprop + Adam!)"
  evalGreedy(par, 0'i32, 1, 777'u64)
  evalGreedy(par, 1'i32, 16, 999'u64)

  saveWeights("build/ppo_weights.bin", par)
  echo "  Saved native weights (", sizeof(par.p), " bytes) to build/ppo_weights.bin"

  dealloc(workerGrads)
  dealloc(stepMetrics)
  dealloc(curDone)
  dealloc(curObs)
  dealloc(buf)
  dealloc(envs)

main()
