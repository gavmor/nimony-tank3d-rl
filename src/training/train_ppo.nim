# Pure-Nimony PPO Trainer for 3D 6-DOF Deformable-Soil Tank
# Zero external dependencies by default; optional batched OpenBLAS (cblas_sgemm) via -d:useBlas.
# Compile flags:
#   -d:useBlas        -> Batched cblas_sgemm forward + backward (links -lopenblas, 1T default)
#   -d:blasParChunks  -> Shard minibatch across ||< workers (4x B=256 single-threaded SGEMM)
#   -d:hid256         -> Scale Actor-Critic MLP to Hid=256 (143,621 params) instead of Hid=48 (6,965)
#   -d:bench          -> Short 16-update throughput benchmark (skips greedy eval & weight save)
# Supports:
#   -d:hid256         -> Hid = 256 (143,621 params) instead of Hid = 48 (6,965 params)
#   -d:useBlas        -> Batched cblas_sgemm forward + backward (B=1024 minibatch, B=64 rollout)
#   -d:blasParElem    -> Also parallelize elementwise bias+tanh across ||< workers (use with OPENBLAS_NUM_THREADS=1)
#   -d:blasThreads1   -> Call openblas_set_num_threads(1) at startup
#   -d:blasThreads4   -> Call openblas_set_num_threads(4) at startup

import std / [syncio, math, monotimes, parfor, assertions]
import game/sim/tank3d_core
when defined(useBlas):
  import std / envvars
  import training/openblas

const
  Hid* = when defined(hid256): 256 else: 48

  # Flat parameter layout inside Params.p
  OffAW1* = 0
  OffAB1* = OffAW1 + Hid * ObsDim
  OffAW2* = OffAB1 + Hid
  OffAB2* = OffAW2 + Hid * Hid
  OffAW3* = OffAB2 + Hid
  OffAB3* = OffAW3 + ActDim * Hid
  OffALogStd* = OffAB3 + ActDim

  OffCW1* = OffALogStd + ActDim
  OffCB1* = OffCW1 + Hid * ObsDim
  OffCW2* = OffCB1 + Hid
  OffCB2* = OffCW2 + Hid * Hid
  OffCW3* = OffCB2 + Hid
  OffCB3* = OffCW3 + Hid
  TotalParams* = OffCB3 + 1

  # PPO hyperparameters (16 updates = 131,072 3D env-steps, 512 Adam steps)
  NumEnvs* = 64
  RolloutSteps* = 128
  BatchSize* = NumEnvs * RolloutSteps  # 8,192 transitions per update
  NumUpdates = when defined(bench): 16 else: 180
  UpdateEpochs = 4
  NumMinibatches = 8
  MinibatchSize* = BatchSize div NumMinibatches  # 1,024
  GradWorkers* = 4

  Gamma* = 0.992'f32
  GaeLambda* = 0.95'f32
  ClipCoef* = 0.20'f32
  VfCoef* = 0.50'f32
  EntCoef* = 0.002'f32
  RewardScale* = 0.02'f32
  LogRatioMin* = -10.0'f32
  LogRatioMax* = 10.0'f32
  BaseLr = 2.5e-3'f32
  MaxGradNorm = 0.5'f32
  AdamBeta1 = 0.9'f32
  AdamBeta2 = 0.999'f32
  AdamEps = 1e-5'f32
  HalfLog2Pi = 0.9189385332'f32

  # Documented float32 verification tolerances (#44, #65):
  # - SGEMM vs scalar & 4x256 sharded vs 1x1024 differ only by float32 accumulation order (~1e-6..1e-5).
  # - Central finite-difference (Eps=5e-3 on float32 loss) carries O(Eps^2) truncation + float32 cancellation.
  BlasScalarGradTol* = 1e-3
  BlasScalarLossAbsTol* = 1e-4
  BlasScalarLossRelTol* = 1e-4
  BlasShardedGradTol* = 1e-3
  BlasShardedLossAbsTol* = 1e-4
  BlasShardedLossRelTol* = 1e-4
  ScalarFdAbsTol* = 5e-5
  ScalarFdRelTol* = 2e-2
  BlasFdAbsTol* = 1e-4
  BlasFdRelTol* = 2e-2

type
  Params* = object
    p*: array[TotalParams, float32]

  GradStats* = object
    g*: array[TotalParams, float32]
    totalLoss*: float64
    pgLoss*: float64
    vLoss*: float64
    entSum*: float64
    clipFrac*: float64

  ForwardCache* = object
    ah1*, ah2*: array[Hid, float32]
    mean*: array[ActDim, float32]
    ch1*, ch2*: array[Hid, float32]
    value*: float32

  RolloutBuffers* = object
    obs*: array[BatchSize * ObsDim, float32]
    act*: array[BatchSize * ActDim, float32]
    logp*: array[BatchSize, float32]
    val*: array[BatchSize, float32]
    rew*: array[BatchSize, float32]
    done*: array[BatchSize, uint8]
    trunc*: array[BatchSize, uint8]
    truncVal*: array[BatchSize, float32]
    adv*: array[BatchSize, float32]
    ret*: array[BatchSize, float32]

  StepMetrics* = object
    epReturn*: float32
    gates*: int32
    maxRut*: float32
    finished*: uint8
    done*: uint8

when defined(useBlas):
  type
    BatchWork* = object
      x*: array[MinibatchSize * ObsDim, float32]
      ah1*: array[MinibatchSize * Hid, float32]
      ah2*: array[MinibatchSize * Hid, float32]
      mean*: array[MinibatchSize * ActDim, float32]
      ch1*: array[MinibatchSize * Hid, float32]
      ch2*: array[MinibatchSize * Hid, float32]
      val*: array[MinibatchSize, float32]
      dMean*: array[MinibatchSize * ActDim, float32]
      dVal*: array[MinibatchSize, float32]
      dH2*: array[MinibatchSize * Hid, float32]
      dH1*: array[MinibatchSize * Hid, float32]

# --- Parameter Init ---------------------------------------------------------

proc initParams*(par: ptr Params; rng: var uint64) =
  par[] = default(Params)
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
  par.p[OffAB3 + 0] = 0.55'f32
  par.p[OffAB3 + 1] = 0.55'f32
  par.p[OffALogStd + 0] = -0.50'f32
  par.p[OffALogStd + 1] = -0.50'f32

# --- Scalar MLP Forward, LogProb & Analytical Backprop ---------------------

proc forwardActorScalar(par: ptr Params; obs: ptr UncheckedArray[float32];
                        obsOff: int; cache: var ForwardCache) {.inline.} =
  for h in 0 ..< Hid:
    var acc = par.p[OffAB1 + h]
    let row = OffAW1 + h * ObsDim
    for j in 0 ..< ObsDim:
      acc += par.p[row + j] * obs[obsOff + j]
    cache.ah1[h] = float32(tanh(float64(acc)))
  for h in 0 ..< Hid:
    var acc = par.p[OffAB2 + h]
    let row = OffAW2 + h * Hid
    for j in 0 ..< Hid:
      acc += par.p[row + j] * cache.ah1[j]
    cache.ah2[h] = float32(tanh(float64(acc)))
  for a in 0 ..< ActDim:
    var acc = par.p[OffAB3 + a]
    let row = OffAW3 + a * Hid
    for j in 0 ..< Hid:
      acc += par.p[row + j] * cache.ah2[j]
    cache.mean[a] = acc

proc forwardCriticScalar(par: ptr Params; obs: ptr UncheckedArray[float32];
                         obsOff: int; cache: var ForwardCache) {.inline.} =
  for h in 0 ..< Hid:
    var acc = par.p[OffCB1 + h]
    let row = OffCW1 + h * ObsDim
    for j in 0 ..< ObsDim:
      acc += par.p[row + j] * obs[obsOff + j]
    cache.ch1[h] = float32(tanh(float64(acc)))
  for h in 0 ..< Hid:
    var acc = par.p[OffCB2 + h]
    let row = OffCW2 + h * Hid
    for j in 0 ..< Hid:
      acc += par.p[row + j] * cache.ch1[j]
    cache.ch2[h] = float32(tanh(float64(acc)))
  var v = par.p[OffCB3]
  for j in 0 ..< Hid:
    v += par.p[OffCW3 + j] * cache.ch2[j]
  cache.value = v

proc forwardActorCritic*(par: ptr Params; obs: ptr UncheckedArray[float32];
                         obsOff: int; cache: var ForwardCache) {.inline.} =
  forwardActorScalar(par, obs, obsOff, cache)
  forwardCriticScalar(par, obs, obsOff, cache)

func gaussianLogProb*(par: ptr Params; m0, m1, a0, a1: float32): float32 {.inline.} =
  let ls0 = par.p[OffALogStd + 0]
  let ls1 = par.p[OffALogStd + 1]
  let invS0 = float32(exp(float64(-ls0)))
  let invS1 = float32(exp(float64(-ls1)))
  let z0 = (a0 - m0) * invS0
  let z1 = (a1 - m1) * invS1
  result = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi

func ppoSurrogateStep*(logRatio, adv, invN: float32;
                       pgLoss, dLogp: var float32; clipped: var bool) {.inline.} =
  # #33: clamped forward ratio is locally constant outside (LogRatioMin, LogRatioMax),
  # so d(pgLoss)/d(newLogp) must be 0 whenever the log-ratio clamp saturates.
  let clampedLr = clampF(logRatio, LogRatioMin, LogRatioMax)
  let ratio = float32(exp(float64(clampedLr)))
  let clippedRatio = clampF(ratio, 1.0'f32 - ClipCoef, 1.0'f32 + ClipCoef)
  let surr1 = -adv * ratio
  let surr2 = -adv * clippedRatio
  if surr1 >= surr2:
    pgLoss = surr1
    let insideClamp = logRatio > LogRatioMin and logRatio < LogRatioMax
    dLogp = if insideClamp: -adv * ratio * invN else: 0.0'f32
    clipped = false
  else:
    pgLoss = surr2
    dLogp = 0.0'f32
    clipped = true

proc actorBackwardScalar(par: ptr Params; obs: ptr UncheckedArray[float32]; obsOff: int;
                         c: ForwardCache; dMean: array[ActDim, float32]; acc: ptr GradStats) =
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

proc criticBackwardScalar(par: ptr Params; obs: ptr UncheckedArray[float32]; obsOff: int;
                          c: ForwardCache; dVal: float32; acc: ptr GradStats) =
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

proc ppoSampleLossAndGrad*(par: ptr Params;
                           obs: ptr UncheckedArray[float32]; obsOff: int;
                           a0, a1, oldLogp, adv, retVal: float32;
                           invN: float32;
                           acc: ptr GradStats): float64 =
  var c = default(ForwardCache)
  forwardActorCritic(par, obs, obsOff, c)
  let ls0 = par.p[OffALogStd + 0]
  let ls1 = par.p[OffALogStd + 1]
  let invS0 = float32(exp(float64(-ls0)))
  let invS1 = float32(exp(float64(-ls1)))
  let z0 = (a0 - c.mean[0]) * invS0
  let z1 = (a1 - c.mean[1]) * invS1
  let newLogp = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi
  var pgLoss, dLogp = 0.0'f32
  var clipped = false
  ppoSurrogateStep(newLogp - oldLogp, adv, invN, pgLoss, dLogp, clipped)
  if clipped:
    acc.clipFrac += 1.0
  let ent = (ls0 + ls1) + 2.0'f32 * (0.5'f32 + HalfLog2Pi)
  let vDiff = c.value - retVal
  let vLoss = 0.5'f32 * vDiff * vDiff
  acc.pgLoss += float64(pgLoss)
  acc.vLoss += float64(vLoss)
  acc.entSum += float64(ent)
  let dMean: array[ActDim, float32] = [dLogp * z0 * invS0, dLogp * z1 * invS1]
  acc.g[OffALogStd + 0] += dLogp * (z0 * z0 - 1.0'f32) - EntCoef * invN
  acc.g[OffALogStd + 1] += dLogp * (z1 * z1 - 1.0'f32) - EntCoef * invN
  actorBackwardScalar(par, obs, obsOff, c, dMean, acc)
  criticBackwardScalar(par, obs, obsOff, c, VfCoef * vDiff * invN, acc)
  result = float64(pgLoss) + float64(VfCoef * vLoss) - float64(EntCoef * ent)
  acc.totalLoss += result

# --- Batched OpenBLAS Forward & Backward Pass ------------------------------

when defined(useBlas):
  proc addBiasTanh(mat: ptr UncheckedArray[float32]; bias: ptr UncheckedArray[float32];
                   bs: int) {.inline.} =
    when defined(blasParElem):
      if bs >= 256:
        for b in `||<`(0, bs, workload = CpuBound):
          let row = b * Hid
          for h in 0 ..< Hid:
            mat[row + h] = float32(tanh(float64(mat[row + h] + bias[h])))
        return
    for b in 0 ..< bs:
      let row = b * Hid
      for h in 0 ..< Hid:
        mat[row + h] = float32(tanh(float64(mat[row + h] + bias[h])))

  proc tanhGradAndBias(dMat, yMat: ptr UncheckedArray[float32];
                       gBias: ptr UncheckedArray[float32]; bs: int) {.inline.} =
    for h in 0 ..< Hid:
      gBias[h] = 0.0'f32
    for b in 0 ..< bs:
      let row = b * Hid
      for h in 0 ..< Hid:
        let y = yMat[row + h]
        let dp = dMat[row + h] * (1.0'f32 - y * y)
        dMat[row + h] = dp
        gBias[h] += dp

  proc forwardBatchBlas(par: ptr Params; x: ptr float32; bs: int; bw: ptr BatchWork) =
    let bs32 = int32(bs)
    let hid32 = int32(Hid)
    let obs32 = int32(ObsDim)
    let act32 = int32(ActDim)

    # Actor Layer 1: (bs, ObsDim) * (Hid, ObsDim)^T -> (bs, Hid)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                bs32, hid32, obs32, 1.0'f32,
                x, obs32, addr par.p[OffAW1], obs32,
                0.0'f32, addr bw.ah1[0], hid32)
    addBiasTanh(cast[ptr UncheckedArray[float32]](addr bw.ah1[0]),
                cast[ptr UncheckedArray[float32]](addr par.p[OffAB1]), bs)

    # Actor Layer 2: (bs, Hid) * (Hid, Hid)^T -> (bs, Hid)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                bs32, hid32, hid32, 1.0'f32,
                addr bw.ah1[0], hid32, addr par.p[OffAW2], hid32,
                0.0'f32, addr bw.ah2[0], hid32)
    addBiasTanh(cast[ptr UncheckedArray[float32]](addr bw.ah2[0]),
                cast[ptr UncheckedArray[float32]](addr par.p[OffAB2]), bs)

    # Actor Head: (bs, Hid) * (ActDim, Hid)^T -> (bs, ActDim)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                bs32, act32, hid32, 1.0'f32,
                addr bw.ah2[0], hid32, addr par.p[OffAW3], hid32,
                0.0'f32, addr bw.mean[0], act32)
    let ab3_0 = par.p[OffAB3 + 0]
    let ab3_1 = par.p[OffAB3 + 1]
    for b in 0 ..< bs:
      bw.mean[b * ActDim + 0] += ab3_0
      bw.mean[b * ActDim + 1] += ab3_1

    # Critic Layer 1: (bs, ObsDim) * (Hid, ObsDim)^T -> (bs, Hid)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                bs32, hid32, obs32, 1.0'f32,
                x, obs32, addr par.p[OffCW1], obs32,
                0.0'f32, addr bw.ch1[0], hid32)
    addBiasTanh(cast[ptr UncheckedArray[float32]](addr bw.ch1[0]),
                cast[ptr UncheckedArray[float32]](addr par.p[OffCB1]), bs)

    # Critic Layer 2: (bs, Hid) * (Hid, Hid)^T -> (bs, Hid)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                bs32, hid32, hid32, 1.0'f32,
                addr bw.ch1[0], hid32, addr par.p[OffCW2], hid32,
                0.0'f32, addr bw.ch2[0], hid32)
    addBiasTanh(cast[ptr UncheckedArray[float32]](addr bw.ch2[0]),
                cast[ptr UncheckedArray[float32]](addr par.p[OffCB2]), bs)

    # Critic Head: (bs, Hid) * (1, Hid)^T -> (bs, 1)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                bs32, 1'i32, hid32, 1.0'f32,
                addr bw.ch2[0], hid32, addr par.p[OffCW3], hid32,
                0.0'f32, addr bw.val[0], 1'i32)
    let cb3 = par.p[OffCB3]
    for b in 0 ..< bs:
      bw.val[b] += cb3

  proc gatherMinibatchObs(obs: ptr UncheckedArray[float32]; perm: ptr UncheckedArray[int32];
                          mbStart, bs: int; bw: ptr BatchWork) {.inline.} =
    for b in 0 ..< bs:
      let src = int(perm[mbStart + b]) * ObsDim
      let dst = b * ObsDim
      for j in 0 ..< ObsDim:
        bw.x[dst + j] = obs[src + j]

  proc accumBlasHeadSample(b, idx: int; ls0, ls1, invS0, invS1, ent, meanA, invStdA, invN: float32;
                           act, oldLogp, adv, retVal: ptr UncheckedArray[float32];
                           bw: ptr BatchWork; acc: ptr GradStats;
                           gAB3_0, gAB3_1, gLogStd0, gLogStd1, gCB3: var float32): float64 {.inline.} =
    let z0 = (act[idx * ActDim + 0] - bw.mean[b * ActDim + 0]) * invS0
    let z1 = (act[idx * ActDim + 1] - bw.mean[b * ActDim + 1]) * invS1
    let newLogp = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi
    var pgLoss, dLogp = 0.0'f32; var clipped = false
    ppoSurrogateStep(newLogp - oldLogp[idx], (adv[idx] - meanA) * invStdA, invN, pgLoss, dLogp, clipped)
    if clipped: acc.clipFrac += 1.0
    let dm0 = dLogp * z0 * invS0; let dm1 = dLogp * z1 * invS1
    bw.dMean[b * ActDim + 0] = dm0; bw.dMean[b * ActDim + 1] = dm1
    gAB3_0 += dm0; gAB3_1 += dm1
    gLogStd0 += dLogp * (z0 * z0 - 1.0'f32) - EntCoef * invN
    gLogStd1 += dLogp * (z1 * z1 - 1.0'f32) - EntCoef * invN
    let vDiff = bw.val[b] - retVal[idx]
    let vLoss = 0.5'f32 * vDiff * vDiff
    let dV = VfCoef * vDiff * invN
    bw.dVal[b] = dV; gCB3 += dV
    acc.pgLoss += float64(pgLoss); acc.vLoss += float64(vLoss); acc.entSum += float64(ent)
    result = float64(pgLoss) + float64(VfCoef * vLoss) - float64(EntCoef * ent)

  proc computePpoHeadGradsBlas*(par: ptr Params;
                                obs, act: ptr UncheckedArray[float32];
                                oldLogp, adv, retVal: ptr UncheckedArray[float32];
                                perm: ptr UncheckedArray[int32];
                                mbStart, bs: int;
                                meanA, invStdA, invN: float32;
                                bw: ptr BatchWork; acc: ptr GradStats): float64 =
    gatherMinibatchObs(obs, perm, mbStart, bs, bw)
    forwardBatchBlas(par, addr bw.x[0], bs, bw)
    acc.totalLoss = 0.0; acc.pgLoss = 0.0; acc.vLoss = 0.0; acc.entSum = 0.0; acc.clipFrac = 0.0
    let ls0 = par.p[OffALogStd + 0]; let ls1 = par.p[OffALogStd + 1]
    let invS0 = float32(exp(float64(-ls0))); let invS1 = float32(exp(float64(-ls1)))
    let ent = (ls0 + ls1) + 2.0'f32 * (0.5'f32 + HalfLog2Pi)
    var gAB3_0, gAB3_1, gLogStd0, gLogStd1, gCB3 = 0.0'f32
    var totalLoss = 0.0
    for b in 0 ..< bs:
      totalLoss += accumBlasHeadSample(b, int(perm[mbStart + b]), ls0, ls1, invS0, invS1, ent,
                                       meanA, invStdA, invN, act, oldLogp, adv, retVal, bw, acc,
                                       gAB3_0, gAB3_1, gLogStd0, gLogStd1, gCB3)
    acc.g[OffAB3 + 0] = gAB3_0; acc.g[OffAB3 + 1] = gAB3_1
    acc.g[OffALogStd + 0] = gLogStd0; acc.g[OffALogStd + 1] = gLogStd1
    acc.g[OffCB3] = gCB3; acc.totalLoss = totalLoss
    result = totalLoss

  proc actorBackwardBlas(par: ptr Params; bw: ptr BatchWork; acc: ptr GradStats; bs: int) =
    let bs32 = int32(bs); let hid32 = int32(Hid); let obs32 = int32(ObsDim); let act32 = int32(ActDim)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, act32, hid32, bs32, 1.0'f32,
                addr bw.dMean[0], act32, addr bw.ah2[0], hid32, 0.0'f32, addr acc.g[OffAW3], hid32)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, bs32, hid32, act32, 1.0'f32,
                addr bw.dMean[0], act32, addr par.p[OffAW3], hid32, 0.0'f32, addr bw.dH2[0], hid32)
    tanhGradAndBias(cast[ptr UncheckedArray[float32]](addr bw.dH2[0]),
                    cast[ptr UncheckedArray[float32]](addr bw.ah2[0]),
                    cast[ptr UncheckedArray[float32]](addr acc.g[OffAB2]), bs)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, hid32, hid32, bs32, 1.0'f32,
                addr bw.dH2[0], hid32, addr bw.ah1[0], hid32, 0.0'f32, addr acc.g[OffAW2], hid32)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, bs32, hid32, hid32, 1.0'f32,
                addr bw.dH2[0], hid32, addr par.p[OffAW2], hid32, 0.0'f32, addr bw.dH1[0], hid32)
    tanhGradAndBias(cast[ptr UncheckedArray[float32]](addr bw.dH1[0]),
                    cast[ptr UncheckedArray[float32]](addr bw.ah1[0]),
                    cast[ptr UncheckedArray[float32]](addr acc.g[OffAB1]), bs)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, hid32, obs32, bs32, 1.0'f32,
                addr bw.dH1[0], hid32, addr bw.x[0], obs32, 0.0'f32, addr acc.g[OffAW1], obs32)

  proc criticBackwardBlas(par: ptr Params; bw: ptr BatchWork; acc: ptr GradStats; bs: int) =
    let bs32 = int32(bs); let hid32 = int32(Hid); let obs32 = int32(ObsDim)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 1'i32, hid32, bs32, 1.0'f32,
                addr bw.dVal[0], 1'i32, addr bw.ch2[0], hid32, 0.0'f32, addr acc.g[OffCW3], hid32)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, bs32, hid32, 1'i32, 1.0'f32,
                addr bw.dVal[0], 1'i32, addr par.p[OffCW3], hid32, 0.0'f32, addr bw.dH2[0], hid32)
    tanhGradAndBias(cast[ptr UncheckedArray[float32]](addr bw.dH2[0]),
                    cast[ptr UncheckedArray[float32]](addr bw.ch2[0]),
                    cast[ptr UncheckedArray[float32]](addr acc.g[OffCB2]), bs)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, hid32, hid32, bs32, 1.0'f32,
                addr bw.dH2[0], hid32, addr bw.ch1[0], hid32, 0.0'f32, addr acc.g[OffCW2], hid32)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, bs32, hid32, hid32, 1.0'f32,
                addr bw.dH2[0], hid32, addr par.p[OffCW2], hid32, 0.0'f32, addr bw.dH1[0], hid32)
    tanhGradAndBias(cast[ptr UncheckedArray[float32]](addr bw.dH1[0]),
                    cast[ptr UncheckedArray[float32]](addr bw.ch1[0]),
                    cast[ptr UncheckedArray[float32]](addr acc.g[OffCB1]), bs)
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, hid32, obs32, bs32, 1.0'f32,
                addr bw.dH1[0], hid32, addr bw.x[0], obs32, 0.0'f32, addr acc.g[OffCW1], obs32)

  proc ppoBatchLossAndGradBlas*(par: ptr Params;
                                obs, act: ptr UncheckedArray[float32];
                                oldLogp, adv, retVal: ptr UncheckedArray[float32];
                                perm: ptr UncheckedArray[int32];
                                mbStart, bs: int;
                                meanA, invStdA, invN: float32;
                                bw: ptr BatchWork;
                                acc: ptr GradStats): float64 =
    result = computePpoHeadGradsBlas(par, obs, act, oldLogp, adv, retVal, perm,
                                     mbStart, bs, meanA, invStdA, invN, bw, acc)
    actorBackwardBlas(par, bw, acc, bs)
    criticBackwardBlas(par, bw, acc, bs)

  proc reduceWorkerGrads*(workerGrads: ptr UncheckedArray[GradStats];
                          outGrad: ptr GradStats): float64 =
    outGrad[] = default(GradStats)
    result = 0.0
    for w in 0 ..< GradWorkers:
      result += workerGrads[w].totalLoss
      outGrad.pgLoss += workerGrads[w].pgLoss
      outGrad.vLoss += workerGrads[w].vLoss
      outGrad.entSum += workerGrads[w].entSum
      outGrad.clipFrac += workerGrads[w].clipFrac
      for k in 0 ..< TotalParams:
        outGrad.g[k] += workerGrads[w].g[k]
    outGrad.totalLoss = result

  proc accumulateShardedBlas*(par: ptr Params;
                              obs, act, oldLogp, adv, retVal: ptr UncheckedArray[float32];
                              perm: ptr UncheckedArray[int32];
                              mbStart: int; meanA, invStdA, invMb: float32;
                              workerBw: ptr UncheckedArray[BatchWork];
                              workerGrads: ptr UncheckedArray[GradStats];
                              outGrad: ptr GradStats): float64 =
    let chunk = MinibatchSize div GradWorkers
    for w in `||<`(0, GradWorkers, workload = CpuBound):
      discard ppoBatchLossAndGradBlas(
        par, obs, act, oldLogp, adv, retVal, perm,
        mbStart + w * chunk, chunk, meanA, invStdA, invMb,
        addr workerBw[w], addr workerGrads[w])
    result = reduceWorkerGrads(workerGrads, outGrad)

# --- Startup Gradient Verification (#44, #65) ------------------------------

const
  # Covers all 13 parameter groups (actor W1/B1/W2/B2/W3/B3/LogStd + critic W1/B1/W2/B2/W3/B3),
  # spanning low and high indices across every multi-element tensor for both Hid=48 and Hid=256.
  GradProbes*: array[25, int] = [
    OffAW1 + 5, OffAW1 + (Hid - 1) * ObsDim + (ObsDim - 2),
    OffAB1 + 3, OffAB1 + (Hid - 1),
    OffAW2 + 77, OffAW2 + (Hid - 2) * Hid + (Hid - 3),
    OffAB2 + 9, OffAB2 + (Hid - 2),
    OffAW3 + 11, OffAW3 + Hid + (Hid - 5),
    OffAB3 + 0, OffAB3 + 1,
    OffALogStd + 0, OffALogStd + 1,
    OffCW1 + 8, OffCW1 + (Hid - 1) * ObsDim + (ObsDim - 3),
    OffCB1 + 4, OffCB1 + (Hid - 1),
    OffCW2 + 91, OffCW2 + (Hid - 1) * Hid + (Hid - 4),
    OffCB2 + 13, OffCB2 + (Hid - 2),
    OffCW3 + 17, OffCW3 + (Hid - 1),
    OffCB3
  ]

func isFiniteF64*(x: float64): bool {.inline.} =
  let c = classify(x)
  c != fcNan and c != fcInf and c != fcNegInf

proc checkFdGrad*(anaG, numG, absTol, relTol: float64; errOut: var float64): bool =
  if not isFiniteF64(anaG) or not isFiniteF64(numG):
    errOut = abs(numG - anaG)
    return false
  let err = abs(numG - anaG)
  errOut = err
  if not isFiniteF64(err):
    return false
  let tol = absTol + relTol * max(abs(numG), abs(anaG))
  result = err <= tol

proc checkLossParity*(lossA, lossB, scale, absTol, relTol: float64;
                      diffOut: var float64): bool =
  if not isFiniteF64(lossA) or not isFiniteF64(lossB) or
     not isFiniteF64(scale) or scale <= 0.0:
    diffOut = abs(lossA - lossB)
    return false
  let a = lossA / scale
  let b = lossB / scale
  let diff = abs(a - b)
  diffOut = diff
  if not isFiniteF64(diff):
    return false
  result = diff <= absTol + relTol * max(abs(a), abs(b))

proc checkGradArraysParity*(gA, gB: ptr UncheckedArray[float32]; n: int; tol: float64;
                            maxDiffOut: var float64; maxIdxOut: var int): bool =
  var maxDiff = 0.0
  var maxIdx = 0
  for k in 0 ..< n:
    let a = float64(gA[k])
    let b = float64(gB[k])
    if not isFiniteF64(a) or not isFiniteF64(b):
      maxDiffOut = abs(a - b); maxIdxOut = k
      return false
    let d = abs(a - b)
    if not isFiniteF64(d):
      maxDiffOut = d; maxIdxOut = k
      return false
    if d > maxDiff:
      maxDiff = d; maxIdx = k
  maxDiffOut = maxDiff; maxIdxOut = maxIdx
  result = maxDiff < tol

when defined(useBlas):
  proc fillBlasGradFixture*(par: ptr Params;
                            obsBuf, actBuf, logpBuf, advBuf, retBuf: ptr UncheckedArray[float32];
                            idPerm: ptr UncheckedArray[int32]) =
    var rng: uint64 = 0x123456789ABCDEF1'u64
    for b in 0 ..< MinibatchSize:
      idPerm[b] = int32(b)
      for j in 0 ..< ObsDim: obsBuf[b * ObsDim + j] = randNormal(rng) * 0.5'f32
      var c0 = default(ForwardCache)
      forwardActorCritic(par, obsBuf, b * ObsDim, c0)
      let a0 = c0.mean[0] + randNormal(rng) * 0.3'f32
      let a1 = c0.mean[1] + randNormal(rng) * 0.3'f32
      actBuf[b * ActDim + 0] = a0; actBuf[b * ActDim + 1] = a1
      logpBuf[b] = gaussianLogProb(par, c0.mean[0], c0.mean[1], a0, a1) + randNormal(rng) * 0.08'f32
      advBuf[b] = randNormal(rng); retBuf[b] = randNormal(rng)

  proc verifyBlasVsScalar*(par: ptr Params; bw: ptr BatchWork;
                           obsBuf, actBuf, logpBuf, advBuf, retBuf: ptr UncheckedArray[float32];
                           idPerm: ptr UncheckedArray[int32]; gBlas: ptr GradStats) =
    let gScal = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let invN = 1.0'f32 / float32(MinibatchSize)
    let lossBlas = ppoBatchLossAndGradBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                           idPerm, 0, MinibatchSize, 0.0'f32, 1.0'f32, invN, bw, gBlas)
    var lossScal = 0.0
    for b in 0 ..< MinibatchSize:
      lossScal += ppoSampleLossAndGrad(par, obsBuf, b * ObsDim,
                                       actBuf[b * ActDim + 0], actBuf[b * ActDim + 1],
                                       logpBuf[b], advBuf[b], retBuf[b], invN, gScal)
    var maxDiff = 0.0; var maxDiffIdx = 0; var lossDiff = 0.0
    let gradOk = checkGradArraysParity(cast[ptr UncheckedArray[float32]](addr gBlas.g[0]),
                                       cast[ptr UncheckedArray[float32]](addr gScal.g[0]),
                                       TotalParams, BlasScalarGradTol, maxDiff, maxDiffIdx)
    let lossOk = checkLossParity(lossBlas, lossScal, float64(MinibatchSize),
                                 BlasScalarLossAbsTol, BlasScalarLossRelTol, lossDiff)
    dealloc(gScal)
    doAssert gradOk, "Batched OpenBLAS vs Scalar gradient mismatch or non-finite value!"
    doAssert lossOk, "Batched OpenBLAS vs Scalar loss mismatch or non-finite value!"
    echo "[gradcheck-blas-vs-scalar] PASSED across all ", TotalParams,
         " params on B=", MinibatchSize, " (maxAbsErr=", maxDiff,
         " at k=", maxDiffIdx, ", lossDiff=", lossDiff, ")"

  proc verifyBlasSharded*(par: ptr Params;
                          obsBuf, actBuf, logpBuf, advBuf, retBuf: ptr UncheckedArray[float32];
                          idPerm: ptr UncheckedArray[int32]; gUnsharded: ptr GradStats) =
    let prevThreads = openblas_get_num_threads()
    openblas_set_num_threads(1'i32)
    let workerBw = cast[ptr UncheckedArray[BatchWork]](alloc0(sizeof(BatchWork) * GradWorkers))
    let workerGrads = cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
    let gSharded = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let invN = 1.0'f32 / float32(MinibatchSize)
    let lossSharded = accumulateShardedBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                            idPerm, 0, 0.0'f32, 1.0'f32, invN,
                                            workerBw, workerGrads, gSharded)
    openblas_set_num_threads(prevThreads)
    var maxDiff = 0.0; var maxDiffIdx = 0; var lossDiff = 0.0
    let gradOk = checkGradArraysParity(cast[ptr UncheckedArray[float32]](addr gSharded.g[0]),
                                       cast[ptr UncheckedArray[float32]](addr gUnsharded.g[0]),
                                       TotalParams, BlasShardedGradTol, maxDiff, maxDiffIdx)
    let lossOk = checkLossParity(lossSharded, gUnsharded.totalLoss, float64(MinibatchSize),
                                 BlasShardedLossAbsTol, BlasShardedLossRelTol, lossDiff)
    dealloc(gSharded); dealloc(workerGrads); dealloc(workerBw)
    doAssert gradOk, "Sharded 4x256 BLAS vs unsharded gradient mismatch or non-finite value!"
    doAssert lossOk, "Sharded 4x256 BLAS vs unsharded loss mismatch or non-finite value!"
    echo "[gradcheck-blas-sharded] PASSED (", GradWorkers, "x", MinibatchSize div GradWorkers,
         " vs B=", MinibatchSize, ", maxAbsErr=", maxDiff, " at k=", maxDiffIdx,
         ", lossDiff=", lossDiff, ")"

  proc verifyBlasFiniteDiff*(par: ptr Params; bw: ptr BatchWork;
                             obsBuf, actBuf, logpBuf, advBuf, retBuf: ptr UncheckedArray[float32];
                             idPerm: ptr UncheckedArray[int32]; gBlas: ptr GradStats) =
    const FdBatch = 16; const InvFd = 1.0'f32 / float32(FdBatch); const Eps = 5e-3'f32
    let pMut = cast[ptr Params](alloc0(sizeof(Params)))
    let gDummy = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    pMut[] = par[]
    let baseLoss = ppoBatchLossAndGradBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                           idPerm, 0, FdBatch, 0.0'f32, 1.0'f32, InvFd, bw, gBlas)
    doAssert isFiniteF64(baseLoss), "Batched OpenBLAS finite-diff base loss is non-finite!"
    var maxFdErr = 0.0
    for pi in 0 ..< GradProbes.len:
      let k = GradProbes[pi]; let orig = pMut.p[k]
      pMut.p[k] = orig + Eps
      let lp = ppoBatchLossAndGradBlas(pMut, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                       idPerm, 0, FdBatch, 0.0'f32, 1.0'f32, InvFd, bw, gDummy) / float64(FdBatch)
      pMut.p[k] = orig - Eps
      let lm = ppoBatchLossAndGradBlas(pMut, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                       idPerm, 0, FdBatch, 0.0'f32, 1.0'f32, InvFd, bw, gDummy) / float64(FdBatch)
      pMut.p[k] = orig
      let numG = (lp - lm) / (2.0 * float64(Eps)); let anaG = float64(gBlas.g[k])
      var err = 0.0
      if not isFiniteF64(lp) or not isFiniteF64(lm) or
         not checkFdGrad(anaG, numG, BlasFdAbsTol, BlasFdRelTol, err):
        echo "  [fd-gradcheck mismatch] probe=", pi, " k=", k, " num=", numG, " ana=", anaG, " err=", err
        dealloc(gDummy); dealloc(pMut)
        doAssert false, "Batched OpenBLAS finite-difference gradient check failed!"
      if err > maxFdErr: maxFdErr = err
    echo "[gradcheck-blas-fd] PASSED across ", GradProbes.len, " layer probes on B=", FdBatch,
         " (maxAbsErr=", maxFdErr, ")"
    dealloc(gDummy); dealloc(pMut)

  proc verifyBlasGradients*(par: ptr Params) =
    let bw = cast[ptr BatchWork](alloc0(sizeof(BatchWork)))
    let obsBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize * ObsDim))
    let actBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize * ActDim))
    let logpBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let advBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let retBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let gBlas = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let idPerm = cast[ptr UncheckedArray[int32]](alloc0(sizeof(int32) * MinibatchSize))
    fillBlasGradFixture(par, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm)
    verifyBlasVsScalar(par, bw, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm, gBlas)
    verifyBlasSharded(par, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm, gBlas)
    verifyBlasFiniteDiff(par, bw, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm, gBlas)
    dealloc(idPerm); dealloc(gBlas); dealloc(retBuf); dealloc(advBuf)
    dealloc(logpBuf); dealloc(actBuf); dealloc(obsBuf); dealloc(bw)

proc verifyScalarFiniteDiff*(par: ptr Params) =
  var testObs = default(array[ObsDim, float32])
  for i in 0 ..< ObsDim: testObs[i] = float32(sin(float64(i + 1) * 0.73))
  let obsPtr = cast[ptr UncheckedArray[float32]](addr testObs[0])
  var c0 = default(ForwardCache)
  forwardActorCritic(par, obsPtr, 0, c0)
  let a0 = 0.42'f32; let a1 = -0.31'f32
  let oldLogp = gaussianLogProb(par, c0.mean[0], c0.mean[1], a0, a1) - 0.05'f32
  let ana = cast[ptr GradStats](alloc0(sizeof(GradStats)))
  let dummy = cast[ptr GradStats](alloc0(sizeof(GradStats)))
  let pMut = cast[ptr Params](alloc0(sizeof(Params)))
  pMut[] = par[]
  let baseLoss = ppoSampleLossAndGrad(par, obsPtr, 0, a0, a1, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, ana)
  doAssert isFiniteF64(baseLoss), "Scalar finite-diff base loss is non-finite!"
  const Eps = 5e-3'f32
  var maxErr = 0.0
  for pi in 0 ..< GradProbes.len:
    let k = GradProbes[pi]; let orig = pMut.p[k]
    dummy[] = default(GradStats); pMut.p[k] = orig + Eps
    let lp = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, dummy)
    dummy[] = default(GradStats); pMut.p[k] = orig - Eps
    let lm = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, dummy)
    pMut.p[k] = orig
    let numG = (lp - lm) / (2.0 * float64(Eps)); let anaG = float64(ana.g[k])
    var err = 0.0
    if not isFiniteF64(lp) or not isFiniteF64(lm) or not checkFdGrad(anaG, numG, ScalarFdAbsTol, ScalarFdRelTol, err):
      echo "  [gradcheck mismatch] probe=", pi, " k=", k, " num=", numG, " ana=", anaG, " err=", err
      dealloc(pMut); dealloc(dummy); dealloc(ana); doAssert false, "Scalar FD gradcheck failed!"
    if err > maxErr: maxErr = err
  echo "[gradcheck-scalar-fd] PASSED across ", GradProbes.len, " layer probes (maxAbsErr=", maxErr, ")"
  dealloc(pMut); dealloc(dummy); dealloc(ana)

proc verifyGradients*(par: ptr Params) =
  when defined(useBlas):
    verifyBlasGradients(par)
  else:
    verifyScalarFiniteDiff(par)

# --- Greedy Policy Evaluation & Binary Weight Export (#67) -----------------

proc writeWeightsChecked*(f: File; par: ptr Params; nBytes: int): bool =
  let expected = sizeof(par.p)
  if nBytes != expected:
    return false
  let wrote = f.writeBuffer(addr par.p[0], nBytes)
  flushFile(f)
  result = wrote == expected and not failed(f)

proc saveWeights*(path: string; par: ptr Params): bool =
  var f: File = default(File)
  if not open(f, path, fmWrite):
    return false
  result = writeWeightsChecked(f, par, sizeof(par.p))
  if result:
    try:
      result = getFilePos(f) == int64(sizeof(par.p))
    except:
      result = false
  f.close()

when not defined(bench):
  proc evalGreedy(par: ptr Params; domainRand: int32; numTrials: int; seedBase: uint64) =
    var totRet = 0.0; var totGates = 0; var totFin = 0; var maxRutSum = 0.0
    var bestSteps = EpisodeSteps + 1
    var bestLaps = default(array[NumLaps, int])
    for tr in 0 ..< numTrials:
      var e = default(EnvSlot)
      e.rng = seedBase xor (uint64(tr + 1) * 0x9E3779B97F4A7C15'u64)
      e.domainRand = domainRand
      resetSlot(e)
      var laps = default(array[NumLaps, int])
      var lastLapStep = 0; var prevGate = 0'i32
      var finalRes = default(StepOutcome)
      for step in 0 ..< EpisodeSteps:
        var obsArr = buildObsArray(e)
        var c = default(ForwardCache)
        forwardActorCritic(par, cast[ptr UncheckedArray[float32]](addr obsArr[0]), 0, c)
        let res = stepSlot(e, float32(tanh(float64(c.mean[0]))), float32(tanh(float64(c.mean[1]))))
        if res.gatesCleared > prevGate and res.gatesCleared mod int32(NumCps) == 0:
          let li = int(res.gatesCleared div int32(NumCps)) - 1
          if li >= 0 and li < NumLaps:
            laps[li] = (step + 1) - lastLapStep; lastLapStep = step + 1
        prevGate = res.gatesCleared; finalRes = res
        if res.done: break
      totGates += int(finalRes.gatesCleared)
      if finalRes.finished:
        totFin += 1
        if int(finalRes.epSteps) < bestSteps:
          bestSteps = int(finalRes.epSteps); bestLaps = laps
      totRet += float64(finalRes.epReturn); maxRutSum += float64(finalRes.maxRut)
    let label = if domainRand == 0: "Fixed 3-Lap Circuit" else: "Domain-Randomized (" & $numTrials & " tracks)"
    echo "  Eval [", label, "]: meanRet=", int(totRet / float64(numTrials)),
         " | meanGates=", float64(totGates) / float64(numTrials), "/18 | fin=", totFin, "/", numTrials,
         " | meanMaxRut=", maxRutSum / float64(numTrials), "m"
    if totFin > 0:
      echo "    -> fastest 3-lap run: ", bestSteps, " steps (laps=[",
           bestLaps[0], ", ", bestLaps[1], ", ", bestLaps[2], "])"

# --- Modular PPO Trainer State & Phases ------------------------------------

type
  EpAccum = object
    count: int
    retSum: float64
    gatesSum: float64
    rutSum: float64
    finSum: int

  TrainerState = object
    par, parSnap, adamM, adamV, grad: ptr Params
    adamStep: int
    envs: ptr UncheckedArray[EnvSlot]
    buf: ptr RolloutBuffers
    curObs: ptr UncheckedArray[float32]
    curDone: ptr UncheckedArray[uint8]
    stepMetrics: ptr UncheckedArray[StepMetrics]
    perm: seq[int32]
    when defined(useBlas):
      bw: ptr BatchWork
      mbGrad: ptr GradStats
      when defined(blasParChunks):
        workerBw: ptr UncheckedArray[BatchWork]
        workerGrads: ptr UncheckedArray[GradStats]
    else:
      workerGrads: ptr UncheckedArray[GradStats]

proc configureBlasThreads*(): string =
  when defined(useBlas):
    when defined(blasThreads1): openblas_set_num_threads(1'i32)
    elif defined(blasThreads4): openblas_set_num_threads(4'i32)
    elif defined(blasParChunks): openblas_set_num_threads(1'i32)
    else:
      if getEnv("OPENBLAS_NUM_THREADS").len == 0: openblas_set_num_threads(1'i32)
    when defined(blasParChunks):
      result = "OpenBLAS-ParChunks (" & $GradWorkers & "x B=" & $(MinibatchSize div GradWorkers) & ", blasThreads=" & $openblas_get_num_threads() & ")"
    else:
      result = "OpenBLAS-Batched (B=" & $MinibatchSize & ", blasThreads=" & $openblas_get_num_threads() & ")"
  else:
    result = "Pure-Nimony-Scalar (workers=" & $GradWorkers & ")"

proc initTrainerEnvs(envs: ptr UncheckedArray[EnvSlot];
                     curObs: ptr UncheckedArray[float32];
                     curDone: ptr UncheckedArray[uint8]) =
  for e in 0 ..< NumEnvs:
    envs[e].rng = 0xC6A4A7935BD1E995'u64 xor (uint64(e + 1) * 0xBF58476D1CE4E5B9'u64)
    envs[e].domainRand = 1'i32
  for e in `||<`(0, NumEnvs, workload = CpuBound):
    resetSlot(envs[e])
    let o = buildObsArray(envs[e])
    for k in 0 ..< ObsDim: curObs[e * ObsDim + k] = o[k]
    curDone[e] = 0'u8

proc makeTrainerState(par, parSnap, adamM, adamV, grad: ptr Params;
                      envs: ptr UncheckedArray[EnvSlot]; buf: ptr RolloutBuffers;
                      curObs: ptr UncheckedArray[float32]; curDone: ptr UncheckedArray[uint8];
                      stepMetrics: ptr UncheckedArray[StepMetrics]; perm: seq[int32]): TrainerState =
  when defined(useBlas):
    let bw = cast[ptr BatchWork](alloc0(sizeof(BatchWork)))
    let mbGrad = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    when defined(blasParChunks):
      TrainerState(
        par: par, parSnap: parSnap, adamM: adamM, adamV: adamV, grad: grad, adamStep: 0,
        envs: envs, buf: buf, curObs: curObs, curDone: curDone, stepMetrics: stepMetrics, perm: perm,
        bw: bw, mbGrad: mbGrad,
        workerBw: cast[ptr UncheckedArray[BatchWork]](alloc0(sizeof(BatchWork) * GradWorkers)),
        workerGrads: cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
      )
    else:
      TrainerState(
        par: par, parSnap: parSnap, adamM: adamM, adamV: adamV, grad: grad, adamStep: 0,
        envs: envs, buf: buf, curObs: curObs, curDone: curDone, stepMetrics: stepMetrics, perm: perm,
        bw: bw, mbGrad: mbGrad
      )
  else:
    TrainerState(
      par: par, parSnap: parSnap, adamM: adamM, adamV: adamV, grad: grad, adamStep: 0,
      envs: envs, buf: buf, curObs: curObs, curDone: curDone, stepMetrics: stepMetrics, perm: perm,
      workerGrads: cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
    )

proc initTrainerState(rng: var uint64): TrainerState =
  let par = cast[ptr Params](alloc0(sizeof(Params)))
  let parSnap = cast[ptr Params](alloc0(sizeof(Params)))
  let adamM = cast[ptr Params](alloc0(sizeof(Params)))
  let adamV = cast[ptr Params](alloc0(sizeof(Params)))
  let grad = cast[ptr Params](alloc0(sizeof(Params)))
  let envs = cast[ptr UncheckedArray[EnvSlot]](alloc0(sizeof(EnvSlot) * NumEnvs))
  let buf = cast[ptr RolloutBuffers](alloc0(sizeof(RolloutBuffers)))
  let curObs = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * NumEnvs * ObsDim))
  let curDone = cast[ptr UncheckedArray[uint8]](alloc0(sizeof(uint8) * NumEnvs))
  let stepMetrics = cast[ptr UncheckedArray[StepMetrics]](alloc0(sizeof(StepMetrics) * NumEnvs))
  var perm = newSeq[int32](BatchSize)
  for i in 0 ..< BatchSize: perm[i] = int32(i)
  initParams(par, rng)
  verifyGradients(par)
  initTrainerEnvs(envs, curObs, curDone)
  makeTrainerState(par, parSnap, adamM, adamV, grad, envs, buf, curObs, curDone, stepMetrics, perm)

proc freeTrainerState(st: TrainerState) =
  when defined(useBlas):
    when defined(blasParChunks):
      dealloc(st.workerGrads); dealloc(st.workerBw)
    dealloc(st.mbGrad)
    dealloc(st.bw)
  else:
    dealloc(st.workerGrads)
  dealloc(st.stepMetrics); dealloc(st.curDone); dealloc(st.curObs)
  dealloc(st.buf); dealloc(st.envs); dealloc(st.grad)
  dealloc(st.adamV); dealloc(st.adamM); dealloc(st.parSnap); dealloc(st.par)

proc evalValueObs*(par: ptr Params; obs: array[ObsDim, float32]): float32 {.inline.} =
  var o = obs
  var c = default(ForwardCache)
  forwardActorCritic(par, cast[ptr UncheckedArray[float32]](addr o[0]), 0, c)
  c.value

proc stepRolloutEnv*(e, baseRow: int; std0, std1, m0, m1, val: float32;
                     parSnap: ptr Params; envs: ptr UncheckedArray[EnvSlot];
                     buf: ptr RolloutBuffers; curObs: ptr UncheckedArray[float32];
                     curDone: ptr UncheckedArray[uint8];
                     stepMetrics: ptr UncheckedArray[StepMetrics]) {.inline.} =
  let row = baseRow + e
  let oOff = row * ObsDim; let curOff = e * ObsDim
  for k in 0 ..< ObsDim: buf.obs[oOff + k] = curObs[curOff + k]
  buf.done[row] = curDone[e]
  let a0 = m0 + std0 * randNormal(envs[e].rng)
  let a1 = m1 + std1 * randNormal(envs[e].rng)
  buf.act[row * ActDim + 0] = a0; buf.act[row * ActDim + 1] = a1
  buf.logp[row] = gaussianLogProb(parSnap, m0, m1, a0, a1)
  buf.val[row] = val
  var finalObs = default(array[ObsDim, float32])
  let res = stepSlotCapture(envs[e], float32(tanh(float64(a0))), float32(tanh(float64(a1))), finalObs)
  buf.rew[row] = res.reward * RewardScale
  buf.trunc[row] = if res.truncated: 1'u8 else: 0'u8
  buf.truncVal[row] = if res.truncated: evalValueObs(parSnap, finalObs) else: 0.0'f32
  curDone[e] = if res.done: 1'u8 else: 0'u8
  let nextO = buildObsArray(envs[e])
  for k in 0 ..< ObsDim: curObs[curOff + k] = nextO[k]
  stepMetrics[e] = StepMetrics(
    epReturn: res.epReturn, gates: res.gatesCleared, maxRut: res.maxRut,
    finished: if res.finished: 1'u8 else: 0'u8, done: if res.done: 1'u8 else: 0'u8
  )

proc collectRollout(st: var TrainerState; ep: var EpAccum) =
  let std0 = float32(exp(float64(st.par.p[OffALogStd + 0])))
  let std1 = float32(exp(float64(st.par.p[OffALogStd + 1])))
  st.parSnap[] = st.par[]
  let parSnap = st.parSnap; let envs = st.envs; let buf = st.buf
  let curObs = st.curObs; let curDone = st.curDone; let stepMetrics = st.stepMetrics
  for step in 0 ..< RolloutSteps:
    let baseRow = step * NumEnvs
    when defined(useBlas):
      let bw = st.bw
      forwardBatchBlas(parSnap, addr curObs[0], NumEnvs, bw)
      for e in `||<`(0, NumEnvs, workload = CpuBound):
        stepRolloutEnv(e, baseRow, std0, std1, bw.mean[e * ActDim + 0], bw.mean[e * ActDim + 1],
                       bw.val[e], parSnap, envs, buf, curObs, curDone, stepMetrics)
    else:
      for e in `||<`(0, NumEnvs, workload = CpuBound):
        var c = default(ForwardCache)
        forwardActorCritic(parSnap, curObs, e * ObsDim, c)
        stepRolloutEnv(e, baseRow, std0, std1, c.mean[0], c.mean[1], c.value,
                       parSnap, envs, buf, curObs, curDone, stepMetrics)
    when not defined(bench):
      for e in 0 ..< NumEnvs:
        if stepMetrics[e].done != 0'u8:
          ep.count += 1; ep.retSum += float64(stepMetrics[e].epReturn)
          ep.gatesSum += float64(stepMetrics[e].gates)
          ep.rutSum += float64(stepMetrics[e].maxRut)
          ep.finSum += int(stepMetrics[e].finished)
    else:
      discard ep

proc computeGaeForEnv*(e, steps, stride: int; buf: ptr RolloutBuffers;
                       lastVal: float32; lastDone: uint8) {.inline.} =
  # #28: on external time-limit truncation (buf.trunc[idx] != 0), bootstrap from
  # V(finalObs) stored in buf.truncVal[idx] while still cutting the GAE trace
  # across the auto-reset (nextNonDone == 0). True terminations keep zero bootstrap.
  var nextVal = lastVal
  var nextNonDone = if lastDone != 0'u8: 0.0'f32 else: 1.0'f32
  var lastGae = 0.0'f32
  var t = steps - 1
  while t >= 0:
    let idx = t * stride + e
    let bootVal = if buf.trunc[idx] != 0'u8: buf.truncVal[idx]
                  else: nextVal * nextNonDone
    let delta = buf.rew[idx] + Gamma * bootVal - buf.val[idx]
    lastGae = delta + Gamma * GaeLambda * nextNonDone * lastGae
    buf.adv[idx] = lastGae
    buf.ret[idx] = lastGae + buf.val[idx]
    nextVal = buf.val[idx]
    nextNonDone = if buf.done[idx] != 0'u8: 0.0'f32 else: 1.0'f32
    t -= 1

proc computeGae(st: var TrainerState) =
  let parSnap = st.parSnap; let buf = st.buf; let curObs = st.curObs; let curDone = st.curDone
  when defined(useBlas):
    let bw = st.bw
    forwardBatchBlas(parSnap, addr curObs[0], NumEnvs, bw)
  for e in `||<`(0, NumEnvs, workload = CpuBound):
    var nextVal: float32
    when defined(useBlas):
      nextVal = bw.val[e]
    else:
      var c = default(ForwardCache)
      forwardActorCritic(parSnap, curObs, e * ObsDim, c)
      nextVal = c.value
    computeGaeForEnv(e, RolloutSteps, NumEnvs, buf, nextVal, curDone[e])

when not defined(useBlas):
  proc accumulateShardedScalar(st: var TrainerState;
                               obsPtr, actPtr: ptr UncheckedArray[float32];
                               permPtr: ptr UncheckedArray[int32];
                               mbStart: int; meanA, invStdA, invMb: float32;
                               pgSum, vlSum, clipSum: var float64) =
    st.parSnap[] = st.par[]
    let parSnap = st.parSnap; let workerGrads = st.workerGrads; let buf = st.buf
    let chunk = MinibatchSize div GradWorkers
    for w in `||<`(0, GradWorkers, workload = CpuBound):
      workerGrads[w] = default(GradStats)
      let lo = mbStart + w * chunk
      for m in lo ..< lo + chunk:
        let idx = int(permPtr[m])
        let normAdv = (buf.adv[idx] - meanA) * invStdA
        discard ppoSampleLossAndGrad(parSnap, obsPtr, idx * ObsDim, actPtr[idx * ActDim + 0],
                                     actPtr[idx * ActDim + 1], buf.logp[idx], normAdv, buf.ret[idx],
                                     invMb, addr workerGrads[w])
    st.grad[] = default(Params)
    for w in 0 ..< GradWorkers:
      pgSum += workerGrads[w].pgLoss; vlSum += workerGrads[w].vLoss; clipSum += workerGrads[w].clipFrac
      for k in 0 ..< TotalParams: st.grad.p[k] += workerGrads[w].g[k]

proc computeMinibatchGrad(st: var TrainerState; mbStart: int; meanA, invStdA: float32;
                          pgSum, vlSum, clipSum: var float64) =
  let obsPtr = cast[ptr UncheckedArray[float32]](addr st.buf.obs[0])
  let actPtr = cast[ptr UncheckedArray[float32]](addr st.buf.act[0])
  let permPtr = cast[ptr UncheckedArray[int32]](addr st.perm[0])
  let invMb = 1.0'f32 / float32(MinibatchSize)
  pgSum = 0.0; vlSum = 0.0; clipSum = 0.0
  when defined(useBlas):
    let logpPtr = cast[ptr UncheckedArray[float32]](addr st.buf.logp[0])
    let advPtr = cast[ptr UncheckedArray[float32]](addr st.buf.adv[0])
    let retPtr = cast[ptr UncheckedArray[float32]](addr st.buf.ret[0])
    when defined(blasParChunks):
      st.parSnap[] = st.par[]
      discard accumulateShardedBlas(st.parSnap, obsPtr, actPtr, logpPtr, advPtr, retPtr, permPtr,
                                    mbStart, meanA, invStdA, invMb, st.workerBw, st.workerGrads, st.mbGrad)
    else:
      discard ppoBatchLossAndGradBlas(st.par, obsPtr, actPtr, logpPtr, advPtr, retPtr, permPtr,
                                      mbStart, MinibatchSize, meanA, invStdA, invMb, st.bw, st.mbGrad)
    pgSum = st.mbGrad.pgLoss; vlSum = st.mbGrad.vLoss; clipSum = st.mbGrad.clipFrac
    for k in 0 ..< TotalParams: st.grad.p[k] = st.mbGrad.g[k]
  else:
    accumulateShardedScalar(st, obsPtr, actPtr, permPtr, mbStart, meanA, invStdA, invMb,
                            pgSum, vlSum, clipSum)

proc applyAdamClippedStep(st: var TrainerState; lr: float32) =
  var gNorm2 = 0.0
  for k in 0 ..< TotalParams:
    let gk = float64(st.grad.p[k])
    gNorm2 += gk * gk
  let gNorm = float32(sqrt(gNorm2))
  let clipScale = if gNorm > MaxGradNorm: MaxGradNorm / gNorm else: 1.0'f32
  st.adamStep += 1
  let bc1 = 1.0'f32 - float32(pow(float64(AdamBeta1), float64(st.adamStep)))
  let bc2 = 1.0'f32 - float32(pow(float64(AdamBeta2), float64(st.adamStep)))
  for k in 0 ..< TotalParams:
    let g = st.grad.p[k] * clipScale
    st.adamM.p[k] = AdamBeta1 * st.adamM.p[k] + (1.0'f32 - AdamBeta1) * g
    st.adamV.p[k] = AdamBeta2 * st.adamV.p[k] + (1.0'f32 - AdamBeta2) * g * g
    let mHat = st.adamM.p[k] / bc1
    let vHat = st.adamV.p[k] / bc2
    st.par.p[k] -= lr * mHat / (float32(sqrt(float64(vHat))) + AdamEps)
  st.par.p[OffALogStd + 0] = clampF(st.par.p[OffALogStd + 0], -2.2'f32, 0.2'f32)
  st.par.p[OffALogStd + 1] = clampF(st.par.p[OffALogStd + 1], -2.2'f32, 0.2'f32)

proc runPpoEpochs(st: var TrainerState; rng: var uint64; lr: float32;
                  backpropNs: var int64; lastPg, lastVl, lastClip: var float64) =
  for ep in 0 ..< UpdateEpochs:
    var i = BatchSize - 1
    while i > 0:
      let j = int(nextU64(rng) mod uint64(i + 1))
      let tmp = st.perm[i]; st.perm[i] = st.perm[j]; st.perm[j] = tmp
      i -= 1
    for mb in 0 ..< NumMinibatches:
      let mbStart = mb * MinibatchSize
      var sumA, sumA2 = 0.0
      for m in 0 ..< MinibatchSize:
        let a = float64(st.buf.adv[int(st.perm[mbStart + m])])
        sumA += a; sumA2 += a * a
      let mA = sumA / float64(MinibatchSize)
      let meanA = float32(mA)
      let invStdA = float32(1.0 / (sqrt(max(1e-8, sumA2 / float64(MinibatchSize) - mA * mA)) + 1e-8))
      let tB0 = getMonoTime().ticks
      var pgSum, vlSum, clipSum = 0.0
      computeMinibatchGrad(st, mbStart, meanA, invStdA, pgSum, vlSum, clipSum)
      backpropNs += (getMonoTime().ticks - tB0)
      applyAdamClippedStep(st, lr)
      lastPg = pgSum / float64(MinibatchSize)
      lastVl = vlSum / float64(MinibatchSize)
      lastClip = clipSum / float64(MinibatchSize)

proc logUpdateProgress(upd, totalEnvSteps: int; tStart, tNow: int64;
                       ep: var EpAccum; lastPg, lastVl, lastClip: float64) =
  when not defined(bench):
    if upd == 1 or upd mod 10 == 0 or upd == NumUpdates:
      let elapsed = max(1e-6, float64(tNow - tStart) / 1_000_000_000.0)
      let curSps = int(float64(totalEnvSteps) / elapsed)
      if ep.count > 0:
        echo "upd ", upd, "/", NumUpdates, " | steps=", totalEnvSteps, " | sps=", curSps,
             " | epRet=", int(ep.retSum / float64(ep.count)),
             " | gates=", int(ep.gatesSum * 10.0 / float64(ep.count)), "/180(x10)",
             " | fin=", ep.finSum, "/", ep.count, " | maxRut=", ep.rutSum / float64(ep.count), "m",
             " | vL=", lastVl, " clip=", lastClip
        ep = default(EpAccum)
      else:
        echo "upd ", upd, "/", NumUpdates, " | steps=", totalEnvSteps, " | sps=", curSps,
             " | pgL=", lastPg, " vL=", lastVl
  else:
    discard upd; discard totalEnvSteps; discard tStart; discard tNow
    discard ep; discard lastPg; discard lastVl; discard lastClip

proc finishAndReport(st: var TrainerState; modeLabel: string; totalEnvSteps: int;
                     tStart, rolloutNs, gaeNs, updateNs, backpropNs: int64;
                     lastPg, lastVl, lastClip: float64) =
  let totalSec = float64(getMonoTime().ticks - tStart) / 1_000_000_000.0
  echo "RESULT | mode=", modeLabel, " | Hid=", Hid, " | params=", TotalParams
  echo "  Total time:   ", totalSec, " s | End-to-end steps/sec: ", int(float64(totalEnvSteps) / totalSec)
  echo "  Per update:   rollout=", float64(rolloutNs) / (1_000_000.0 * float64(NumUpdates)),
       " ms | gae=", float64(gaeNs) / (1_000_000.0 * float64(NumUpdates)),
       " ms | update(total)=", float64(updateNs) / (1_000_000.0 * float64(NumUpdates)),
       " ms | backprop(pure)=", float64(backpropNs) / (1_000_000.0 * float64(NumUpdates)), " ms"
  echo "  Final losses: pgL=", lastPg, " vL=", lastVl, " clip=", lastClip
  when not defined(bench):
    evalGreedy(st.par, 0'i32, 1, 777'u64)
    evalGreedy(st.par, 1'i32, 16, 999'u64)
    let outPath = when defined(hid256): "build/ppo_weights_h256.bin" else: "build/ppo_weights.bin"
    if not saveWeights(outPath, st.par):
      echo "ERROR: failed to save native weights (", sizeof(st.par.p), " bytes) to ", outPath
      freeTrainerState(st)
      quit(1)
    echo "  Saved native weights (", sizeof(st.par.p), " bytes) to ", outPath

proc main() =
  let modeLabel = configureBlasThreads()
  var rng: uint64 = 0xA24BAED4963EE407'u64
  var st = initTrainerState(rng)
  echo "=== PPO Bench [", modeLabel, "] Hid=", Hid, " (", TotalParams, " params) x ",
       NumUpdates, " updates (", BatchSize * NumUpdates, " env-steps) ==="
  let tStart = getMonoTime().ticks
  var totalEnvSteps = 0
  var rolloutNs, gaeNs, updateNs, backpropNs: int64 = 0
  var lastPg, lastVl, lastClip = 0.0
  var ep = default(EpAccum)
  for upd in 1 .. NumUpdates:
    let lr = max(2e-5'f32, BaseLr * (1.0'f32 - float32(upd - 1) / float32(NumUpdates)))
    let tR0 = getMonoTime().ticks
    collectRollout(st, ep)
    totalEnvSteps += BatchSize
    let tR1 = getMonoTime().ticks
    rolloutNs += (tR1 - tR0)
    computeGae(st)
    let tG1 = getMonoTime().ticks
    gaeNs += (tG1 - tR1)
    runPpoEpochs(st, rng, lr, backpropNs, lastPg, lastVl, lastClip)
    let tU1 = getMonoTime().ticks
    updateNs += (tU1 - tG1)
    logUpdateProgress(upd, totalEnvSteps, tStart, tU1, ep, lastPg, lastVl, lastClip)
  finishAndReport(st, modeLabel, totalEnvSteps, tStart, rolloutNs, gaeNs, updateNs, backpropNs,
                  lastPg, lastVl, lastClip)
  freeTrainerState(st)

when isMainModule:
  main()
