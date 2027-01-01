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

import std / [syncio, math, monotimes, parfor, assertions, cmdline, json, strutils]
import tank3d_core, terrain_config, ppo_policy
when defined(useBlas):
  import std / envvars
  import openblas

const
  Hid = when defined(hid256): 256 else: 48

  # Flat parameter layout inside Params.p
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

  # PPO hyperparameters (16 updates = 131,072 3D env-steps, 512 Adam steps)
  NumEnvs = 64
  RolloutSteps = 128
  BatchSize = NumEnvs * RolloutSteps  # 8,192 transitions per update
  NumUpdates = when defined(bench): 16 else: 180
  UpdateEpochs = 4
  NumMinibatches = 8
  MinibatchSize = BatchSize div NumMinibatches  # 1,024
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

when defined(useBlas):
  type
    BatchWork = object
      x: array[MinibatchSize * ObsDim, float32]
      ah1: array[MinibatchSize * Hid, float32]
      ah2: array[MinibatchSize * Hid, float32]
      mean: array[MinibatchSize * ActDim, float32]
      ch1: array[MinibatchSize * Hid, float32]
      ch2: array[MinibatchSize * Hid, float32]
      val: array[MinibatchSize, float32]
      dMean: array[MinibatchSize * ActDim, float32]
      dVal: array[MinibatchSize, float32]
      dH2: array[MinibatchSize * Hid, float32]
      dH1: array[MinibatchSize * Hid, float32]

# --- Parameter Init ---------------------------------------------------------

proc initParams(par: ptr Params; rng: var uint64) =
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

proc forwardActorCritic(par: ptr Params; obs: ptr UncheckedArray[float32];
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

func gaussianLogProb(par: ptr Params; m0, m1, a0, a1: float32): float32 {.inline.} =
  let ls0 = par.p[OffALogStd + 0]
  let ls1 = par.p[OffALogStd + 1]
  let invS0 = float32(exp(float64(-ls0)))
  let invS1 = float32(exp(float64(-ls1)))
  let z0 = (a0 - m0) * invS0
  let z1 = (a1 - m1) * invS1
  result = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi

proc ppoSampleLossAndGrad(par: ptr Params;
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

  let ratio = float32(exp(float64(clampF(newLogp - oldLogp, -10.0'f32, 10.0'f32))))
  let clippedRatio = clampF(ratio, 1.0'f32 - ClipCoef, 1.0'f32 + ClipCoef)
  let surr1 = -adv * ratio
  let surr2 = -adv * clippedRatio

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

  proc computePpoHeadGradsBlas(par: ptr Params;
                               obs, act: ptr UncheckedArray[float32];
                               oldLogp, adv, retVal: ptr UncheckedArray[float32];
                               perm: ptr UncheckedArray[int32];
                               mbStart, bs: int;
                               meanA, invStdA, invN: float32;
                               bw: ptr BatchWork; acc: ptr GradStats): float64 =
    for b in 0 ..< bs:
      let src = int(perm[mbStart + b]) * ObsDim
      let dst = b * ObsDim
      for j in 0 ..< ObsDim:
        bw.x[dst + j] = obs[src + j]
    forwardBatchBlas(par, addr bw.x[0], bs, bw)
    acc.pgLoss = 0.0; acc.vLoss = 0.0; acc.entSum = 0.0; acc.clipFrac = 0.0
    let ls0 = par.p[OffALogStd + 0]; let ls1 = par.p[OffALogStd + 1]
    let invS0 = float32(exp(float64(-ls0))); let invS1 = float32(exp(float64(-ls1)))
    let ent = (ls0 + ls1) + 2.0'f32 * (0.5'f32 + HalfLog2Pi)
    var gAB3_0, gAB3_1, gLogStd0, gLogStd1, gCB3 = 0.0'f32
    var totalLoss = 0.0
    for b in 0 ..< bs:
      let idx = int(perm[mbStart + b])
      let z0 = (act[idx * ActDim + 0] - bw.mean[b * ActDim + 0]) * invS0
      let z1 = (act[idx * ActDim + 1] - bw.mean[b * ActDim + 1]) * invS1
      let newLogp = -0.5'f32 * (z0 * z0 + z1 * z1) - (ls0 + ls1) - 2.0'f32 * HalfLog2Pi
      let ratio = float32(exp(float64(clampF(newLogp - oldLogp[idx], -10.0'f32, 10.0'f32))))
      let clippedRatio = clampF(ratio, 1.0'f32 - ClipCoef, 1.0'f32 + ClipCoef)
      let normAdv = (adv[idx] - meanA) * invStdA
      let surr1 = -normAdv * ratio
      let surr2 = -normAdv * clippedRatio
      var pgLoss, dLogp: float32
      if surr1 >= surr2:
        pgLoss = surr1; dLogp = -normAdv * ratio * invN
      else:
        pgLoss = surr2; dLogp = 0.0'f32; acc.clipFrac += 1.0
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
      totalLoss += float64(pgLoss) + float64(VfCoef * vLoss) - float64(EntCoef * ent)
    acc.g[OffAB3 + 0] = gAB3_0; acc.g[OffAB3 + 1] = gAB3_1
    acc.g[OffALogStd + 0] = gLogStd0; acc.g[OffALogStd + 1] = gLogStd1
    acc.g[OffCB3] = gCB3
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

  proc ppoBatchLossAndGradBlas(par: ptr Params;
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

# --- Startup Gradient Verification -----------------------------------------

const
  GradProbes: array[12, int] = [
    OffAW1 + 5, OffAB1 + 3, OffAW2 + 77, OffAB2 + 9, OffAW3 + 11, OffAB3 + 0,
    OffALogStd + 0, OffALogStd + 1,
    OffCW1 + 8, OffCW2 + 91, OffCW3 + 17, OffCB3
  ]

when defined(useBlas):
  proc verifyBlasVsScalar(par: ptr Params; bw: ptr BatchWork;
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
    var maxDiff = 0.0
    var maxDiffIdx = 0
    for k in 0 ..< TotalParams:
      let d = abs(float64(gBlas.g[k]) - float64(gScal.g[k]))
      if d > maxDiff:
        maxDiff = d; maxDiffIdx = k
    let lossDiff = abs(lossBlas - lossScal) / float64(MinibatchSize)
    doAssert maxDiff < 1e-3, "Batched OpenBLAS vs Scalar gradient mismatch!"
    echo "[gradcheck-blas-vs-scalar] PASSED across all ", TotalParams,
         " params on B=", MinibatchSize, " (maxAbsErr=", maxDiff,
         " at k=", maxDiffIdx, ", lossDiff=", lossDiff, ")"
    dealloc(gScal)

  proc verifyBlasFiniteDiff(par: ptr Params; bw: ptr BatchWork;
                            obsBuf, actBuf, logpBuf, advBuf, retBuf: ptr UncheckedArray[float32];
                            idPerm: ptr UncheckedArray[int32]; gBlas: ptr GradStats) =
    const FdBatch = 16
    const InvFd = 1.0'f32 / float32(FdBatch)
    const Eps = 5e-3'f32
    let pMut = cast[ptr Params](alloc0(sizeof(Params)))
    let gDummy = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    pMut[] = par[]
    discard ppoBatchLossAndGradBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                    idPerm, 0, FdBatch, 0.0'f32, 1.0'f32, InvFd, bw, gBlas)
    var maxFdErr = 0.0
    for pi in 0 ..< GradProbes.len:
      let k = GradProbes[pi]
      let orig = pMut.p[k]
      pMut.p[k] = orig + Eps
      let lp = ppoBatchLossAndGradBlas(pMut, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                       idPerm, 0, FdBatch, 0.0'f32, 1.0'f32, InvFd, bw, gDummy) / float64(FdBatch)
      pMut.p[k] = orig - Eps
      let lm = ppoBatchLossAndGradBlas(pMut, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                       idPerm, 0, FdBatch, 0.0'f32, 1.0'f32, InvFd, bw, gDummy) / float64(FdBatch)
      pMut.p[k] = orig
      let numG = (lp - lm) / (2.0 * float64(Eps))
      let anaG = float64(gBlas.g[k])
      let err = abs(numG - anaG)
      if err > 1e-4 + 2e-2 * max(abs(numG), abs(anaG)):
        echo "  [fd-gradcheck mismatch] probe=", pi, " k=", k, " num=", numG, " ana=", anaG, " err=", err
        doAssert false, "Batched OpenBLAS finite-difference gradient check failed!"
      if err > maxFdErr: maxFdErr = err
    echo "[gradcheck-blas-fd] PASSED across 12 layer probes on B=", FdBatch, " (maxAbsErr=", maxFdErr, ")"
    dealloc(gDummy); dealloc(pMut)

when defined(useBlas):
  proc verifyBlasGradients(par: ptr Params) =
    let bw = cast[ptr BatchWork](alloc0(sizeof(BatchWork)))
    let obsBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize * ObsDim))
    let actBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize * ActDim))
    let logpBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let advBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let retBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let gBlas = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let idPerm = cast[ptr UncheckedArray[int32]](alloc0(sizeof(int32) * MinibatchSize))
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
    verifyBlasVsScalar(par, bw, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm, gBlas)
    verifyBlasFiniteDiff(par, bw, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm, gBlas)
    dealloc(idPerm); dealloc(gBlas); dealloc(retBuf); dealloc(advBuf)
    dealloc(logpBuf); dealloc(actBuf); dealloc(obsBuf); dealloc(bw)
else:
  proc verifyScalarFiniteDiff(par: ptr Params) =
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
    discard ppoSampleLossAndGrad(par, obsPtr, 0, a0, a1, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, ana)
    const Eps = 5e-3'f32
    var maxErr = 0.0
    for pi in 0 ..< GradProbes.len:
      let k = GradProbes[pi]
      let orig = pMut.p[k]
      dummy[] = default(GradStats); pMut.p[k] = orig + Eps
      let lp = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, dummy)
      dummy[] = default(GradStats); pMut.p[k] = orig - Eps
      let lm = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, dummy)
      pMut.p[k] = orig
      let numG = (lp - lm) / (2.0 * float64(Eps)); let anaG = float64(ana.g[k])
      let err = abs(numG - anaG)
      if err > 5e-5 + 2e-2 * max(abs(numG), abs(anaG)):
        echo "  [gradcheck mismatch] probe=", pi, " k=", k, " num=", numG, " ana=", anaG, " err=", err
        doAssert false, "Scalar backprop finite-difference gradient check failed!"
      if err > maxErr: maxErr = err
    echo "[gradcheck-scalar-fd] PASSED across 12 layer probes (maxAbsErr=", maxErr, ")"
    dealloc(pMut); dealloc(dummy); dealloc(ana)

proc verifyGradients(par: ptr Params) =
  when defined(useBlas):
    verifyBlasGradients(par)
  else:
    verifyScalarFiniteDiff(par)

# --- Greedy Policy Evaluation & Binary Weight Export ------------------------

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

  proc saveWeights(path: string; par: ptr Params) =
    var f = open(path, fmWrite)
    discard f.writeBuffer(addr par.p[0], sizeof(par.p))
    f.close()

# --- Phase 2 DR-PPO Soft-Strip Loop Helpers --------------------------------

const
  DrCenterZ = float32(GridD) * 0.5'f32
  DrLoopX: array[4, float32] = [10.0'f32, 54.0'f32, 50.0'f32, 14.0'f32]
  DrLoopZ: array[4, float32] = [DrCenterZ, DrCenterZ, DrCenterZ + 14.0'f32, DrCenterZ + 14.0'f32]
  DrWpRadius = 3.5'f32
  DrTargetWps = 20          # 5 laps x 4 waypoints
  DrMaxSteps = 2100         # 70s cap at 30 Hz

type
  DrLoopCfg = object
    active: bool
    configs: seq[TerrainConfig]
    outPath: string
    numUpdates: int

proc loadDrConfigs(path: string): seq[TerrainConfig] =
  try:
    var tree = parseJson(readFile(path))
    result = fromJson(tree, seq[TerrainConfig])
  except:
    quit("ERROR: failed to load feasible configs from " & path)

proc parseDrArgs(): DrLoopCfg =
  result = DrLoopCfg(
    active: false, configs: @[],
    outPath: when defined(hid256): "build/ppo_weights_h256.bin" else: "build/ppo_weights.bin",
    numUpdates: NumUpdates
  )
  for i in 1 .. paramCount():
    let arg = paramStr(i)
    if arg.startsWith("--feasible:"):
      result.configs = loadDrConfigs(arg.substr(11))
      result.active = result.configs.len > 0
    elif arg.startsWith("--out:"):
      result.outPath = arg.substr(6)
    elif arg.startsWith("--updates:"):
      try: result.numUpdates = parseInt(arg.substr(10))
      except: discard

func drDistToWp(pos: Vec3; wpIdx: int): float32 {.inline.} =
  let dx = DrLoopX[wpIdx] - pos.x
  let dz = DrLoopZ[wpIdx] - pos.z
  float32(sqrt(float64(dx * dx + dz * dz)))

proc buildEnvObs(e: EnvSlot; drActive: bool): array[ObsDim, float32] =
  if not drActive:
    return buildObsArray(e)
  let wp = int(e.gateIdx) mod 4
  let nextWp = (wp + 1) mod 4
  var full = default(array[DuelObsDim, float32])
  buildRaceObs(e.grid, e.tank, DrLoopX[wp], DrLoopZ[wp], DrLoopX[nextWp], DrLoopZ[nextWp], full)
  result = default(array[ObsDim, float32])
  for k in 0 ..< ObsDim: result[k] = full[k]

proc resetEnvSlot(e: var EnvSlot; drCfgs: nil ptr UncheckedArray[TerrainConfig]; nDr: int) =
  if nDr <= 0 or drCfgs == nil:
    resetSlot(e); return
  let cfgIdx = int(nextU64(e.rng) mod uint64(nDr))
  initFlatSoil(e.grid, 2.0'f32)
  initSoftStrip(e.grid, drCfgs[cfgIdx], DrCenterZ)
  let jz = (rand01(e.rng) - 0.5'f32) * 1.6'f32
  let jYaw = (rand01(e.rng) - 0.5'f32) * 0.25'f32
  let sx = DrLoopX[0]
  let sz = DrLoopZ[0] + jz
  var h, s, r = 0.0'f32
  sampleSoilObs(e.grid, sx, sz, h, s, r)
  let halfY = -0.5 * float64(jYaw)
  e.tank = Tank3D(
    pos: v3(sx, h + 1.05'f32, sz),
    vel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    q: Quat(x: 0.0'f32, y: float32(sin(halfY)), z: 0.0'f32, w: float32(cos(halfY))),
    angVel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    leftSpin: 0.0'f32, rightSpin: 0.0'f32,
    bellyDrag: 0.0'f32, avgRutUnder: 0.0'f32, flipped: false
  )
  e.gateIdx = 1'i32
  e.stepCount = 0'i32
  e.prevDist = drDistToWp(e.tank.pos, 1)
  e.epReturn = 0.0'f32
  e.carvedTotal = 0.0'f32
  e.maxRut = 0.0'f32

proc stepEnvSlot(e: var EnvSlot; lCmd, rCmd: float32;
                 drCfgs: nil ptr UncheckedArray[TerrainConfig]; nDr: int): StepOutcome =
  if nDr <= 0 or drCfgs == nil:
    return stepSlot(e, lCmd, rCmd)
  stepTank3D(e.grid, e.tank, lCmd, rCmd, e.carvedTotal, e.maxRut, SoftStripSoilParams)
  e.stepCount += 1'i32
  let wp = int(e.gateIdx) mod 4
  let dist = drDistToWp(e.tank.pos, wp)
  var rew = (e.prevDist - dist) * 3.2'f32 - 0.035'f32
  e.prevDist = dist
  if e.tank.bellyDrag > 0.0'f32:
    rew -= e.tank.bellyDrag * 2.5'f32
  var done, finished = false
  if dist <= DrWpRadius:
    e.gateIdx += 1'i32
    rew += 45.0'f32
    if int(e.gateIdx) - 1 >= DrTargetWps:
      rew += 200.0'f32 + float32(DrMaxSteps - int(e.stepCount)) * 0.45'f32
      done = true; finished = true
    else:
      e.prevDist = drDistToWp(e.tank.pos, int(e.gateIdx) mod 4)
  if e.tank.flipped:
    rew -= 120.0'f32; done = true
  if int(e.stepCount) >= DrMaxSteps:
    done = true
  e.epReturn += rew
  result = StepOutcome(
    reward: rew, done: done, finished: finished,
    epReturn: e.epReturn, gatesCleared: e.gateIdx - 1'i32,
    maxRut: e.maxRut, epSteps: e.stepCount
  )
  if done:
    resetEnvSlot(e, drCfgs, nDr)

when not defined(bench):
  proc evalDrGreedy(par: ptr Params; drCfgs: nil ptr UncheckedArray[TerrainConfig]; nDr: int) =
    if nDr <= 0 or drCfgs == nil: return
    let trials = min(16, nDr)
    var totFin, totWps = 0
    var totSteps, totRut = 0.0
    for ti in 0 ..< trials:
      var e = default(EnvSlot)
      e.rng = uint64(1000 + ti * 97)
      resetEnvSlot(e, drCfgs, nDr)
      var finalRes = default(StepOutcome)
      for step in 0 ..< DrMaxSteps:
        var obsArr = buildEnvObs(e, true)
        var c = default(ForwardCache)
        forwardActorCritic(par, cast[ptr UncheckedArray[float32]](addr obsArr[0]), 0, c)
        finalRes = stepEnvSlot(e, float32(tanh(float64(c.mean[0]))),
                               float32(tanh(float64(c.mean[1]))), drCfgs, nDr)
        if finalRes.done: break
      totWps += int(finalRes.gatesCleared)
      totRut += float64(finalRes.maxRut)
      if finalRes.finished:
        totFin += 1
        totSteps += float64(finalRes.epSteps)
    let avgLap = if totFin > 0: (totSteps / float64(totFin)) * float64(Dt) / 5.0 else: 0.0
    echo "  Eval [Phase 2 DR 5-Lap Soft-Strip]: fin=", totFin, "/", trials,
         " | meanWps=", float64(totWps) / float64(trials), "/20 | avgLap=", avgLap,
         "s | meanMaxRut=", totRut / float64(trials), "m"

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
    drCfgs: nil ptr UncheckedArray[TerrainConfig]
    nDr: int
    when defined(useBlas):
      bw: ptr BatchWork
      when defined(blasParChunks):
        workerBw: ptr UncheckedArray[BatchWork]
        workerGrads: ptr UncheckedArray[GradStats]
      else:
        mbGrad: ptr GradStats
    else:
      workerGrads: ptr UncheckedArray[GradStats]

proc configureBlasThreads(): string =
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

proc initTrainerState(rng: var uint64;
                      drCfgs: nil ptr UncheckedArray[TerrainConfig] = nil;
                      nDr: int = 0): TrainerState =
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
  for e in 0 ..< NumEnvs:
    envs[e].rng = 0xC6A4A7935BD1E995'u64 xor (uint64(e + 1) * 0xBF58476D1CE4E5B9'u64)
    envs[e].domainRand = 1'i32
  for e in `||<`(0, NumEnvs, workload = CpuBound):
    resetEnvSlot(envs[e], drCfgs, nDr)
    let o = buildEnvObs(envs[e], nDr > 0)
    for k in 0 ..< ObsDim: curObs[e * ObsDim + k] = o[k]
    curDone[e] = 0'u8
  when defined(useBlas):
    let bw = cast[ptr BatchWork](alloc0(sizeof(BatchWork)))
    when defined(blasParChunks):
      result = TrainerState(
        par: par, parSnap: parSnap, adamM: adamM, adamV: adamV, grad: grad, adamStep: 0,
        envs: envs, buf: buf, curObs: curObs, curDone: curDone, stepMetrics: stepMetrics, perm: perm,
        drCfgs: drCfgs, nDr: nDr, bw: bw,
        workerBw: cast[ptr UncheckedArray[BatchWork]](alloc0(sizeof(BatchWork) * GradWorkers)),
        workerGrads: cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
      )
    else:
      result = TrainerState(
        par: par, parSnap: parSnap, adamM: adamM, adamV: adamV, grad: grad, adamStep: 0,
        envs: envs, buf: buf, curObs: curObs, curDone: curDone, stepMetrics: stepMetrics, perm: perm,
        drCfgs: drCfgs, nDr: nDr, bw: bw, mbGrad: cast[ptr GradStats](alloc0(sizeof(GradStats)))
      )
  else:
    result = TrainerState(
      par: par, parSnap: parSnap, adamM: adamM, adamV: adamV, grad: grad, adamStep: 0,
      envs: envs, buf: buf, curObs: curObs, curDone: curDone, stepMetrics: stepMetrics, perm: perm,
      drCfgs: drCfgs, nDr: nDr,
      workerGrads: cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
    )

proc freeTrainerState(st: TrainerState) =
  when defined(useBlas):
    when defined(blasParChunks):
      dealloc(st.workerGrads); dealloc(st.workerBw)
    else:
      dealloc(st.mbGrad)
    dealloc(st.bw)
  else:
    dealloc(st.workerGrads)
  dealloc(st.stepMetrics); dealloc(st.curDone); dealloc(st.curObs)
  dealloc(st.buf); dealloc(st.envs); dealloc(st.grad)
  dealloc(st.adamV); dealloc(st.adamM); dealloc(st.parSnap); dealloc(st.par)

proc stepRolloutEnv(e, baseRow: int; std0, std1, m0, m1, val: float32;
                    parSnap: ptr Params; envs: ptr UncheckedArray[EnvSlot];
                    buf: ptr RolloutBuffers; curObs: ptr UncheckedArray[float32];
                    curDone: ptr UncheckedArray[uint8];
                    stepMetrics: ptr UncheckedArray[StepMetrics];
                    drCfgs: nil ptr UncheckedArray[TerrainConfig]; nDr: int) {.inline.} =
  let row = baseRow + e
  let oOff = row * ObsDim; let curOff = e * ObsDim
  for k in 0 ..< ObsDim: buf.obs[oOff + k] = curObs[curOff + k]
  buf.done[row] = curDone[e]
  let a0 = m0 + std0 * randNormal(envs[e].rng)
  let a1 = m1 + std1 * randNormal(envs[e].rng)
  buf.act[row * ActDim + 0] = a0; buf.act[row * ActDim + 1] = a1
  buf.logp[row] = gaussianLogProb(parSnap, m0, m1, a0, a1)
  buf.val[row] = val
  let res = stepEnvSlot(envs[e], float32(tanh(float64(a0))), float32(tanh(float64(a1))), drCfgs, nDr)
  buf.rew[row] = res.reward * RewardScale
  curDone[e] = if res.done: 1'u8 else: 0'u8
  let nextO = buildEnvObs(envs[e], nDr > 0)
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
  let drCfgs = st.drCfgs; let nDr = st.nDr
  for step in 0 ..< RolloutSteps:
    let baseRow = step * NumEnvs
    when defined(useBlas):
      let bw = st.bw
      forwardBatchBlas(parSnap, addr curObs[0], NumEnvs, bw)
      for e in `||<`(0, NumEnvs, workload = CpuBound):
        stepRolloutEnv(e, baseRow, std0, std1, bw.mean[e * ActDim + 0], bw.mean[e * ActDim + 1],
                       bw.val[e], parSnap, envs, buf, curObs, curDone, stepMetrics, drCfgs, nDr)
    else:
      for e in `||<`(0, NumEnvs, workload = CpuBound):
        var c = default(ForwardCache)
        forwardActorCritic(parSnap, curObs, e * ObsDim, c)
        stepRolloutEnv(e, baseRow, std0, std1, c.mean[0], c.mean[1], c.value,
                       parSnap, envs, buf, curObs, curDone, stepMetrics, drCfgs, nDr)
    when not defined(bench):
      for e in 0 ..< NumEnvs:
        if stepMetrics[e].done != 0'u8:
          ep.count += 1; ep.retSum += float64(stepMetrics[e].epReturn)
          ep.gatesSum += float64(stepMetrics[e].gates)
          ep.rutSum += float64(stepMetrics[e].maxRut)
          ep.finSum += int(stepMetrics[e].finished)
    else:
      discard ep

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
      let parSnap = st.parSnap; let workerBw = st.workerBw; let workerGrads = st.workerGrads
      let chunk = MinibatchSize div GradWorkers
      for w in `||<`(0, GradWorkers, workload = CpuBound):
        discard ppoBatchLossAndGradBlas(parSnap, obsPtr, actPtr, logpPtr, advPtr, retPtr, permPtr,
                                        mbStart + w * chunk, chunk, meanA, invStdA, invMb,
                                        addr workerBw[w], addr workerGrads[w])
      st.grad[] = default(Params)
      for w in 0 ..< GradWorkers:
        pgSum += workerGrads[w].pgLoss; vlSum += workerGrads[w].vLoss; clipSum += workerGrads[w].clipFrac
        for k in 0 ..< TotalParams: st.grad.p[k] += workerGrads[w].g[k]
    else:
      discard ppoBatchLossAndGradBlas(st.par, obsPtr, actPtr, logpPtr, advPtr, retPtr, permPtr,
                                      mbStart, MinibatchSize, meanA, invStdA, invMb, st.bw, st.mbGrad)
      pgSum = st.mbGrad.pgLoss; vlSum = st.mbGrad.vLoss; clipSum = st.mbGrad.clipFrac
      for k in 0 ..< TotalParams: st.grad.p[k] = st.mbGrad.g[k]
  else:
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

proc logUpdateProgress(upd, totalUpds, totalEnvSteps: int; tStart, tNow: int64;
                       ep: var EpAccum; lastPg, lastVl, lastClip: float64) =
  when not defined(bench):
    if upd == 1 or upd mod 10 == 0 or upd == totalUpds:
      let elapsed = max(1e-6, float64(tNow - tStart) / 1_000_000_000.0)
      let curSps = int(float64(totalEnvSteps) / elapsed)
      if ep.count > 0:
        echo "upd ", upd, "/", totalUpds, " | steps=", totalEnvSteps, " | sps=", curSps,
             " | epRet=", int(ep.retSum / float64(ep.count)),
             " | gates=", int(ep.gatesSum * 10.0 / float64(ep.count)), "(x10)",
             " | fin=", ep.finSum, "/", ep.count, " | maxRut=", ep.rutSum / float64(ep.count), "m",
             " | vL=", lastVl, " clip=", lastClip
        ep = default(EpAccum)
      else:
        echo "upd ", upd, "/", totalUpds, " | steps=", totalEnvSteps, " | sps=", curSps,
             " | pgL=", lastPg, " vL=", lastVl
  else:
    discard upd; discard totalUpds; discard totalEnvSteps; discard tStart; discard tNow
    discard ep; discard lastPg; discard lastVl; discard lastClip

proc main() =
  let dr = parseDrArgs()
  let totalUpds = dr.numUpdates
  let drPtr: nil ptr UncheckedArray[TerrainConfig] =
    if dr.active: cast[ptr UncheckedArray[TerrainConfig]](addr dr.configs[0]) else: nil
  let modeLabel = configureBlasThreads()
  var rng: uint64 = 0xA24BAED4963EE407'u64
  var st = initTrainerState(rng, drPtr, dr.configs.len)
  echo "=== PPO [", modeLabel, "] Hid=", Hid, " (", TotalParams, " params) x ",
       totalUpds, " updates (", BatchSize * totalUpds, " env-steps)",
       (if dr.active: " | Phase 2 DR (" & $dr.configs.len & " configs)" else: ""), " ==="

  let tStart = getMonoTime().ticks
  var totalEnvSteps = 0
  var rolloutNs, gaeNs, updateNs, backpropNs: int64 = 0
  var lastPg, lastVl, lastClip = 0.0
  var ep = default(EpAccum)

  for upd in 1 .. totalUpds:
    let lr = max(2e-5'f32, BaseLr * (1.0'f32 - float32(upd - 1) / float32(totalUpds)))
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
    logUpdateProgress(upd, totalUpds, totalEnvSteps, tStart, tU1, ep, lastPg, lastVl, lastClip)

  let totalSec = float64(getMonoTime().ticks - tStart) / 1_000_000_000.0
  echo "RESULT | mode=", modeLabel, " | Hid=", Hid, " | params=", TotalParams
  echo "  Total time:   ", totalSec, " s | End-to-end steps/sec: ", int(float64(totalEnvSteps) / totalSec)
  echo "  Per update:   rollout=", float64(rolloutNs) / (1_000_000.0 * float64(totalUpds)),
       " ms | gae=", float64(gaeNs) / (1_000_000.0 * float64(totalUpds)),
       " ms | update(total)=", float64(updateNs) / (1_000_000.0 * float64(totalUpds)),
       " ms | backprop(pure)=", float64(backpropNs) / (1_000_000.0 * float64(totalUpds)), " ms"
  echo "  Final losses: pgL=", lastPg, " vL=", lastVl, " clip=", lastClip
  when not defined(bench):
    if dr.active:
      evalDrGreedy(st.par, drPtr, dr.configs.len)
    else:
      evalGreedy(st.par, 0'i32, 1, 777'u64)
      evalGreedy(st.par, 1'i32, 16, 999'u64)
    saveWeights(dr.outPath, st.par)
    echo "  Saved native weights (", sizeof(st.par.p), " bytes) to ", dr.outPath
  freeTrainerState(st)

main()
