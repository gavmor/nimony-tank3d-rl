# Wave 4 Track A Regression Suite (Strict Exactitude)
# Covers:
#   - #33: Log-ratio clamp derivative (below -10 / above +10 / inside / PPO-clipped / BLAS parity)
#   - #44: Non-finite (NaN / +Inf / -Inf) rejection & finite loss parity tolerance
#   - #65: Expanded GradProbes (OffCB1/OffCB2 + all 13 groups) & sharded 4x256 BLAS check + negative checks
#   - #67: Checked saveWeights success/failure & loadPpoPolicy round-trip parity (incl. assets/ppo_weights_h48.bin)
#   - #28: External time-limit truncation vs true terminal flip/completion + GAE bootstrap & reset-cut semantics

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes]
import game/sim/tank3d_core, training/ppo_policy, training/train_ppo

proc check(cond: bool; msg: string) =
  if not cond:
    echo "FAIL: ", msg
    quit(1)

proc fillTestObs(obs: var array[ObsDim, float32]; seedOff: float64) =
  for i in 0 ..< ObsDim:
    obs[i] = float32(sin(float64(i + 1) * 0.73 + seedOff) * 0.65)

# --- #33: Log-Ratio Clamp Derivative & Scalar/BLAS Parity ------------------

proc fdScalarParam(par: ptr Params; obsPtr: ptr UncheckedArray[float32];
                   a0, a1, oldLogp, adv, retVal: float32; k: int): float64 =
  const Eps = 5e-3'f32
  let pMut = cast[ptr Params](alloc0(sizeof(Params)))
  let dummy = cast[ptr GradStats](alloc0(sizeof(GradStats)))
  pMut[] = par[]
  let orig = pMut.p[k]
  pMut.p[k] = orig + Eps
  let lp = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, adv, retVal, 1.0'f32, dummy)
  dummy[] = default(GradStats)
  pMut.p[k] = orig - Eps
  let lm = ppoSampleLossAndGrad(pMut, obsPtr, 0, a0, a1, oldLogp, adv, retVal, 1.0'f32, dummy)
  dealloc(dummy); dealloc(pMut)
  result = (lp - lm) / (2.0 * float64(Eps))

proc verifyRegimeScalar(par: ptr Params; obsPtr: ptr UncheckedArray[float32];
                        a0, a1, logRatioTarget, adv, retVal: float32;
                        expectPolicyZero, expectClipped: bool; label: string) =
  var c0 = default(ForwardCache)
  forwardActorCritic(par, obsPtr, 0, c0)
  let newLogp = gaussianLogProb(par, c0.mean[0], c0.mean[1], a0, a1)
  let oldLogp = newLogp - logRatioTarget
  let ana = cast[ptr GradStats](alloc0(sizeof(GradStats)))
  let loss = ppoSampleLossAndGrad(par, obsPtr, 0, a0, a1, oldLogp, adv, retVal, 1.0'f32, ana)
  check(isFiniteF64(loss), "#33 " & label & ": loss must be finite")
  check((ana.clipFrac > 0.5) == expectClipped, "#33 " & label & ": unexpected clipFrac")
  if expectPolicyZero:
    for k in OffAW1 ..< OffALogStd:
      check(ana.g[k] == 0.0'f32, "#33 " & label & ": actor grad must be 0 when policy derivative is 0")
    check(abs(float64(ana.g[OffALogStd + 0]) - float64(-EntCoef)) < 1e-7,
          "#33 " & label & ": logStd[0] grad must equal pure entropy derivative")
    check(abs(float64(ana.g[OffALogStd + 1]) - float64(-EntCoef)) < 1e-7,
          "#33 " & label & ": logStd[1] grad must equal pure entropy derivative")
  else:
    var maxActor = 0.0'f32
    for k in OffAW1 ..< OffALogStd:
      if abs(ana.g[k]) > maxActor: maxActor = abs(ana.g[k])
    check(maxActor > 1e-4'f32, "#33 " & label & ": expected nonzero actor gradient")
  for pi in 0 ..< GradProbes.len:
    let k = GradProbes[pi]
    let numG = fdScalarParam(par, obsPtr, a0, a1, oldLogp, adv, retVal, k)
    let anaG = float64(ana.g[k])
    var err = 0.0
    check(checkFdGrad(anaG, numG, ScalarFdAbsTol, ScalarFdRelTol, err),
          "#33 " & label & ": FD mismatch at k=" & $k & " ana=" & $anaG & " num=" & $numG)
  dealloc(ana)

when defined(useBlas):
  proc testIssue33BlasParity(par: ptr Params) =
    const B = 6
    let bw = cast[ptr BatchWork](alloc0(sizeof(BatchWork)))
    let obsBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * B * ObsDim))
    let actBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * B * ActDim))
    let logpBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * B))
    let advBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * B))
    let retBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * B))
    let idPerm = cast[ptr UncheckedArray[int32]](alloc0(sizeof(int32) * B))
    let gBlas = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let gScal = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let targets: array[B, float32] = [-12.0'f32, 12.0'f32, -0.05'f32, 0.04'f32, 0.50'f32, -0.50'f32]
    let advs: array[B, float32] = [1.5'f32, -1.5'f32, 0.85'f32, -0.90'f32, 1.20'f32, -1.20'f32]
    for b in 0 ..< B:
      idPerm[b] = int32(b)
      var o = default(array[ObsDim, float32])
      fillTestObs(o, float64(b) * 0.41)
      for j in 0 ..< ObsDim: obsBuf[b * ObsDim + j] = o[j]
      var c0 = default(ForwardCache)
      forwardActorCritic(par, obsBuf, b * ObsDim, c0)
      let a0 = 0.42'f32 + float32(b) * 0.05'f32
      let a1 = -0.31'f32 - float32(b) * 0.04'f32
      actBuf[b * ActDim + 0] = a0; actBuf[b * ActDim + 1] = a1
      logpBuf[b] = gaussianLogProb(par, c0.mean[0], c0.mean[1], a0, a1) - targets[b]
      advBuf[b] = advs[b]; retBuf[b] = 0.7'f32 - float32(b) * 0.2'f32
    let invN = 1.0'f32 / float32(B)
    let lossBlas = ppoBatchLossAndGradBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                           idPerm, 0, B, 0.0'f32, 1.0'f32, invN, bw, gBlas)
    var lossScal = 0.0
    for b in 0 ..< B:
      lossScal += ppoSampleLossAndGrad(par, obsBuf, b * ObsDim,
                                       actBuf[b * ActDim + 0], actBuf[b * ActDim + 1],
                                       logpBuf[b], advBuf[b], retBuf[b], invN, gScal)
    var maxDiff = 0.0; var maxIdx = 0; var lossDiff = 0.0
    check(checkGradArraysParity(cast[ptr UncheckedArray[float32]](addr gBlas.g[0]),
                                cast[ptr UncheckedArray[float32]](addr gScal.g[0]),
                                TotalParams, 1e-4, maxDiff, maxIdx),
          "#33 BLAS vs Scalar parity across all 6 clamp/clip regimes failed")
    check(checkLossParity(lossBlas, lossScal, float64(B), 1e-4, 1e-4, lossDiff),
          "#33 BLAS vs Scalar loss parity across all 6 regimes failed")
    check(abs(gBlas.clipFrac - gScal.clipFrac) < 1e-9, "#33 BLAS vs Scalar clipFrac mismatch")
    echo "PASS [#33-blas-parity]: all 6 regimes match scalar (maxGradErr=", maxDiff,
         ", lossDiff=", lossDiff, ", clipFrac=", gBlas.clipFrac, ")"
    dealloc(gScal); dealloc(gBlas); dealloc(idPerm); dealloc(retBuf)
    dealloc(advBuf); dealloc(logpBuf); dealloc(actBuf); dealloc(obsBuf); dealloc(bw)

proc testIssue33(par: ptr Params) =
  var obs = default(array[ObsDim, float32])
  fillTestObs(obs, 0.0)
  let obsPtr = cast[ptr UncheckedArray[float32]](addr obs[0])
  verifyRegimeScalar(par, obsPtr, 0.42'f32, -0.31'f32, -12.0'f32, 1.5'f32, 1.1'f32,
                     expectPolicyZero = true, expectClipped = false, "below-clamp-pos-adv")
  verifyRegimeScalar(par, obsPtr, 0.42'f32, -0.31'f32, 12.0'f32, -1.5'f32, 1.1'f32,
                     expectPolicyZero = true, expectClipped = false, "above-clamp-neg-adv")
  verifyRegimeScalar(par, obsPtr, 0.42'f32, -0.31'f32, -0.05'f32, 0.85'f32, 1.4'f32,
                     expectPolicyZero = false, expectClipped = false, "inside-clamp-pos-adv")
  verifyRegimeScalar(par, obsPtr, 0.42'f32, -0.31'f32, 0.04'f32, -0.90'f32, 1.4'f32,
                     expectPolicyZero = false, expectClipped = false, "inside-clamp-neg-adv")
  verifyRegimeScalar(par, obsPtr, 0.42'f32, -0.31'f32, 0.50'f32, 1.20'f32, 1.4'f32,
                     expectPolicyZero = true, expectClipped = true, "ppo-clipped-pos-adv")
  verifyRegimeScalar(par, obsPtr, 0.42'f32, -0.31'f32, -0.50'f32, -1.20'f32, 1.4'f32,
                     expectPolicyZero = true, expectClipped = true, "ppo-clipped-neg-adv")
  echo "PASS [#33-scalar]: below-clamp(-12,+adv), above-clamp(+12,-adv), inside-clamp, and PPO-clipped FD verified"
  when defined(useBlas):
    testIssue33BlasParity(par)

# --- #44: Non-Finite Rejection & Loss Parity Tolerance ---------------------

proc testIssue44() =
  let qnan64 = 0.0 / 0.0
  let pinf64 = 1.0 / 0.0
  let ninf64 = -1.0 / 0.0
  let qnan32 = float32(qnan64)
  let pinf32 = float32(pinf64)
  let ninf32 = float32(ninf64)
  check(not isFiniteF64(qnan64), "#44 NaN must not be finite")
  check(not isFiniteF64(pinf64), "#44 +Inf must not be finite")
  check(not isFiniteF64(ninf64), "#44 -Inf must not be finite")
  check(isFiniteF64(0.0) and isFiniteF64(-3.5), "#44 finite floats must classify finite")

  var err = 0.0
  check(checkFdGrad(1.0, 1.0 + 1e-5, ScalarFdAbsTol, ScalarFdRelTol, err),
        "#44 near-equal finite FD check must pass")
  for bad in [qnan64, pinf64, ninf64]:
    check(not checkFdGrad(bad, 0.1, ScalarFdAbsTol, ScalarFdRelTol, err),
          "#44 non-finite analytical grad must fail checkFdGrad")
    check(not checkFdGrad(0.1, bad, ScalarFdAbsTol, ScalarFdRelTol, err),
          "#44 non-finite numerical grad must fail checkFdGrad")
    check(not checkFdGrad(bad, bad, ScalarFdAbsTol, ScalarFdRelTol, err),
          "#44 matching non-finite grads must fail checkFdGrad")

  var lossDiff = 0.0
  check(checkLossParity(1024.0, 1024.0 + 1e-3, 1024.0, BlasScalarLossAbsTol, BlasScalarLossRelTol, lossDiff),
        "#44 near-equal finite loss parity must pass")
  check(not checkLossParity(1024.0, 1024.0 + 5.0, 1024.0, BlasScalarLossAbsTol, BlasScalarLossRelTol, lossDiff),
        "#44 finite out-of-tolerance loss difference must fail checkLossParity")
  for bad in [qnan64, pinf64, ninf64]:
    check(not checkLossParity(bad, 1.0, 1024.0, BlasScalarLossAbsTol, BlasScalarLossRelTol, lossDiff),
          "#44 non-finite lossA must fail checkLossParity")
    check(not checkLossParity(1.0, bad, 1024.0, BlasScalarLossAbsTol, BlasScalarLossRelTol, lossDiff),
          "#44 non-finite lossB must fail checkLossParity")

  var gA = default(array[16, float32])
  var gB = default(array[16, float32])
  for i in 0 ..< 16:
    gA[i] = float32(i) * 0.1'f32
    gB[i] = gA[i] + 1e-6'f32
  var maxDiff = 0.0; var maxIdx = 0
  let pA = cast[ptr UncheckedArray[float32]](addr gA[0])
  let pB = cast[ptr UncheckedArray[float32]](addr gB[0])
  check(checkGradArraysParity(pA, pB, 16, BlasScalarGradTol, maxDiff, maxIdx),
        "#44 near-equal finite grad arrays must pass")
  for bad32 in [qnan32, pinf32, ninf32]:
    gA[7] = bad32
    check(not checkGradArraysParity(pA, pB, 16, BlasScalarGradTol, maxDiff, maxIdx) and maxIdx == 7,
          "#44 non-finite entry in gA must fail checkGradArraysParity at index 7")
    gA[7] = 0.7'f32; gB[9] = bad32
    check(not checkGradArraysParity(pA, pB, 16, BlasScalarGradTol, maxDiff, maxIdx) and maxIdx == 9,
          "#44 non-finite entry in gB must fail checkGradArraysParity at index 9")
    gB[9] = 0.9'f32
  echo "PASS [#44]: NaN/+Inf/-Inf gradients & losses rejected; finite out-of-tolerance loss diff rejected"

# --- #65: Expanded Probes (OffCB1/OffCB2) & Sharded BLAS Path --------------

proc countProbesInRange(lo, hi: int): int =
  result = 0
  for i in 0 ..< GradProbes.len:
    if GradProbes[i] >= lo and GradProbes[i] < hi:
      result += 1

proc testIssue65(par: ptr Params) =
  check(countProbesInRange(OffAW1, OffAB1) >= 2, "#65 missing AW1 probes")
  check(countProbesInRange(OffAB1, OffAW2) >= 2, "#65 missing AB1 probes")
  check(countProbesInRange(OffAW2, OffAB2) >= 2, "#65 missing AW2 probes")
  check(countProbesInRange(OffAB2, OffAW3) >= 2, "#65 missing AB2 probes")
  check(countProbesInRange(OffAW3, OffAB3) >= 2, "#65 missing AW3 probes")
  check(countProbesInRange(OffAB3, OffALogStd) == ActDim, "#65 missing AB3 probes")
  check(countProbesInRange(OffALogStd, OffCW1) == ActDim, "#65 missing ALogStd probes")
  check(countProbesInRange(OffCW1, OffCB1) >= 2, "#65 missing CW1 probes")
  check(countProbesInRange(OffCB1, OffCW2) >= 2, "#65 missing CB1 probes")
  check(countProbesInRange(OffCW2, OffCB2) >= 2, "#65 missing CW2 probes")
  check(countProbesInRange(OffCB2, OffCW3) >= 2, "#65 missing CB2 probes")
  check(countProbesInRange(OffCW3, OffCB3) >= 2, "#65 missing CW3 probes")
  check(countProbesInRange(OffCB3, TotalParams) == 1, "#65 missing CB3 probe")

  let t0 = getMonoTime().ticks
  verifyScalarFiniteDiff(par)
  let scalMs = float64(getMonoTime().ticks - t0) / 1_000_000.0

  # Negative check: deliberately corrupting a critic bias derivative must fail checkFdGrad
  var obs = default(array[ObsDim, float32])
  fillTestObs(obs, 0.0)
  let obsPtr = cast[ptr UncheckedArray[float32]](addr obs[0])
  var c0 = default(ForwardCache)
  forwardActorCritic(par, obsPtr, 0, c0)
  let oldLogp = gaussianLogProb(par, c0.mean[0], c0.mean[1], 0.42'f32, -0.31'f32) - 0.05'f32
  let ana = cast[ptr GradStats](alloc0(sizeof(GradStats)))
  discard ppoSampleLossAndGrad(par, obsPtr, 0, 0.42'f32, -0.31'f32, oldLogp, 0.85'f32, 1.40'f32, 1.0'f32, ana)
  for k in [OffCB1 + 4, OffCB2 + 13]:
    let numG = fdScalarParam(par, obsPtr, 0.42'f32, -0.31'f32, oldLogp, 0.85'f32, 1.40'f32, k)
    var err = 0.0
    check(checkFdGrad(float64(ana.g[k]), numG, ScalarFdAbsTol, ScalarFdRelTol, err),
          "#65 true critic bias grad must pass")
    check(not checkFdGrad(float64(ana.g[k] + 0.05'f32), numG, ScalarFdAbsTol, ScalarFdRelTol, err),
          "#65 corrupted critic bias grad must fail")
  dealloc(ana)

  when defined(useBlas):
    let t1 = getMonoTime().ticks
    verifyBlasGradients(par)
    let blasMs = float64(getMonoTime().ticks - t1) / 1_000_000.0

    # Negative check: deliberately corrupt one worker's accumulation in 4x256 sharded path
    let bw = cast[ptr BatchWork](alloc0(sizeof(BatchWork)))
    let obsBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize * ObsDim))
    let actBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize * ActDim))
    let logpBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let advBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let retBuf = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * MinibatchSize))
    let idPerm = cast[ptr UncheckedArray[int32]](alloc0(sizeof(int32) * MinibatchSize))
    let gUnsharded = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let gSharded = cast[ptr GradStats](alloc0(sizeof(GradStats)))
    let workerBw = cast[ptr UncheckedArray[BatchWork]](alloc0(sizeof(BatchWork) * GradWorkers))
    let workerGrads = cast[ptr UncheckedArray[GradStats]](alloc0(sizeof(GradStats) * GradWorkers))
    fillBlasGradFixture(par, obsBuf, actBuf, logpBuf, advBuf, retBuf, idPerm)
    let invN = 1.0'f32 / float32(MinibatchSize)
    discard ppoBatchLossAndGradBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                    idPerm, 0, MinibatchSize, 0.0'f32, 1.0'f32, invN, bw, gUnsharded)
    discard accumulateShardedBlas(par, obsBuf, actBuf, logpBuf, advBuf, retBuf,
                                  idPerm, 0, 0.0'f32, 1.0'f32, invN, workerBw, workerGrads, gSharded)
    workerGrads[2].g[OffCB2 + 13] += 0.05'f32
    discard reduceWorkerGrads(workerGrads, gSharded)
    var maxDiff = 0.0; var maxIdx = 0
    check(not checkGradArraysParity(cast[ptr UncheckedArray[float32]](addr gSharded.g[0]),
                                    cast[ptr UncheckedArray[float32]](addr gUnsharded.g[0]),
                                    TotalParams, BlasShardedGradTol, maxDiff, maxIdx) and
          maxIdx == OffCB2 + 13,
          "#65 corrupted worker accumulation must fail sharded parity at OffCB2+13")
    dealloc(workerGrads); dealloc(workerBw); dealloc(gSharded); dealloc(gUnsharded)
    dealloc(idPerm); dealloc(retBuf); dealloc(advBuf); dealloc(logpBuf)
    dealloc(actBuf); dealloc(obsBuf); dealloc(bw)
    echo "PASS [#65]: 25 probes (incl. OffCB1/OffCB2) + 4x256 sharded parity & negative checks (Hid=",
         Hid, ", scalarFdMs=", scalMs, ", blasFullMs=", blasMs, ")"
  else:
    echo "PASS [#65]: 25 probes (incl. OffCB1/OffCB2) & critic-bias negative checks (Hid=",
         Hid, ", scalarFdMs=", scalMs, ")"

# --- #67: Checkpoint Write Success & loadPpoPolicy Round-Trip --------------

proc verifyLoadedActorParity(par: ptr Params; pol: PpoPolicy; label: string) =
  check(pol.loaded, "#67 " & label & ": policy must load")
  check(pol.hid == Hid, "#67 " & label & ": hid mismatch")
  check(pol.obsDim == ObsDim, "#67 " & label & ": obsDim mismatch")
  check(pol.actDim == ActDim, "#67 " & label & ": actDim mismatch")
  check(not pol.isDuel, "#67 " & label & ": solo checkpoint must not set isDuel")
  var maxErr = 0.0'f32
  for i in 0 ..< 16:
    var obs = default(array[ObsDim, float32])
    fillTestObs(obs, float64(i) * 0.37)
    let actPol = actGreedy(pol, obs)
    var c = default(ForwardCache)
    forwardActorCritic(par, cast[ptr UncheckedArray[float32]](addr obs[0]), 0, c)
    for a in 0 ..< ActDim:
      let refAct = float32(tanh(float64(c.mean[a])))
      let diff = abs(actPol[a] - refAct)
      if diff > maxErr: maxErr = diff
  check(maxErr <= 1e-6'f32, "#67 " & label & ": actor output mismatch maxErr=" & $maxErr)
  echo "PASS [#67-", label, "]: Hid=", pol.hid, " loaded & matched tanh(forwardActorCritic.mean) (maxErr=", maxErr, ")"

proc testIssue67(par: ptr Params) =
  let ckptPath = when defined(hid256): "build/test_w4_ckpt_h256.bin" else: "build/test_w4_ckpt_h48.bin"
  check(saveWeights(ckptPath, par), "#67 valid saveWeights must return true")

  # Verify exact file byte size == TotalParams * sizeof(float32)
  var fCheck: File = default(File)
  check(open(fCheck, ckptPath, fmRead), "#67 saved checkpoint must reopen for reading")
  var savedBytes = -1
  try:
    setFilePos(fCheck, 0'i64, fspEnd)
    savedBytes = int(getFilePos(fCheck))
  except:
    savedBytes = -1
  fCheck.close()
  check(savedBytes == TotalParams * sizeof(float32),
        "#67 saved byte count mismatch: got " & $savedBytes)

  let pol = loadPpoPolicy(ckptPath)
  verifyLoadedActorParity(par, pol, "roundtrip")

  # Verify failure modes: unwritable directory, existing directory, /dev/full, forced short write
  check(not saveWeights("build/nonexistent_dir_w4/weights.bin", par),
        "#67 nonexistent parent dir must fail saveWeights")
  check(not saveWeights("build", par),
        "#67 directory path must fail saveWeights")
  var devFull: File = default(File)
  if open(devFull, "/dev/full", fmWrite):
    devFull.close()
    check(not saveWeights("/dev/full", par), "#67 /dev/full write failure must return false")

  var fShort: File = default(File)
  let shortPath = "build/test_w4_short.bin"
  check(open(fShort, shortPath, fmWrite), "#67 open short test file")
  check(not writeWeightsChecked(fShort, par, sizeof(par.p) - 4),
        "#67 forced short byte count must fail writeWeightsChecked")
  discard fShort.writeBuffer(addr par.p[0], sizeof(par.p) - 4)
  flushFile(fShort); fShort.close()
  check(not loadPpoPolicy(shortPath).loaded, "#67 truncated checkpoint must return loaded=false")

  var fTiny: File = default(File)
  let tinyPath = "build/test_w4_tiny.bin"
  check(open(fTiny, tinyPath, fmWrite), "#67 open tiny test file")
  var tinyBuf: array[3, float32] = [1.0'f32, 2.0'f32, 3.0'f32]
  discard fTiny.writeBuffer(addr tinyBuf[0], sizeof(tinyBuf))
  flushFile(fTiny); fTiny.close()
  check(not loadPpoPolicy(tinyPath).loaded, "#67 tiny checkpoint must return loaded=false")

  var fOver: File = default(File)
  let overPath = "build/test_w4_over.bin"
  check(open(fOver, overPath, fmWrite), "#67 open oversized test file")
  discard fOver.writeBuffer(addr par.p[0], sizeof(par.p))
  var extra = 0.0'f32
  discard fOver.writeBuffer(addr extra, sizeof(extra))
  flushFile(fOver); fOver.close()
  check(not loadPpoPolicy(overPath).loaded, "#67 oversized checkpoint must return loaded=false")

  # Verify bundled assets/ppo_weights_h48.bin when Hid == 48
  when not defined(hid256):
    let assetPath = "assets/ppo_weights_h48.bin"
    var fAsset: File = default(File)
    if open(fAsset, assetPath, fmRead):
      fAsset.close()
      let assetPol = loadPpoPolicy(assetPath)
      check(assetPol.loaded and assetPol.weights.len == TotalParams,
            "#67 bundled assets/ppo_weights_h48.bin must load with TotalParams weights")
      let parAsset = cast[ptr Params](alloc0(sizeof(Params)))
      for k in 0 ..< TotalParams: parAsset.p[k] = assetPol.weights[k]
      verifyLoadedActorParity(parAsset, assetPol, "bundled-asset-h48")
      dealloc(parAsset)
    else:
      echo "SKIP [#67-bundled-asset]: ", assetPath, " not present"

# --- #28: Time-Limit Truncation vs True Termination & GAE Bootstrap --------

proc makeBaseSlot(seed: uint64): EnvSlot =
  result = default(EnvSlot)
  result.rng = seed
  result.domainRand = 0'i32
  resetSlot(result)

proc testIssue28CoreSemantics() =
  # 1. Pure time-limit truncation at EpisodeSteps (1260)
  var e = makeBaseSlot(0x1111'u64)
  var finalObs = default(array[ObsDim, float32])
  var preResetClone = default(EnvSlot)
  var truncRes = default(StepOutcome)
  for step in 1 .. EpisodeSteps:
    if step == EpisodeSteps:
      preResetClone = e
    let r = stepSlotCapture(e, 0.0'f32, 0.0'f32, finalObs)
    if step < EpisodeSteps:
      check(not r.done and not r.truncated and not r.finished and not r.flipped,
            "#28 neutral slot must not end before EpisodeSteps")
    else:
      truncRes = r
  check(truncRes.done and truncRes.truncated and not truncRes.finished and not truncRes.flipped,
        "#28 step 1260 without finish/flip must set done=true, truncated=true")
  check(truncRes.epSteps == int32(EpisodeSteps), "#28 epSteps must equal EpisodeSteps")
  check(e.stepCount == 0'i32 and e.gateIdx == 0'i32, "#28 slot must auto-reset after truncation")
  # Verify captured finalObs matches pre-reset state (stepTank3D without reset)
  stepTank3D(preResetClone.grid, preResetClone.tank, 0.0'f32, 0.0'f32,
             preResetClone.carvedTotal, preResetClone.maxRut)
  let expectedFinal = buildObsArray(preResetClone)
  for k in 0 ..< ObsDim:
    check(finalObs[k] == expectedFinal[k], "#28 captured finalObs must match exact pre-reset obs")

  # 2. True terminal flip (mid-episode)
  var eFlip = makeBaseSlot(0x2222'u64)
  eFlip.tank.q = Quat(x: 1.0'f32, y: 0.0'f32, z: 0.0'f32, w: 0.0'f32) # upside down: up.y = -1 < 0.25
  var flipObs = default(array[ObsDim, float32])
  let rFlip = stepSlotCapture(eFlip, 0.0'f32, 0.0'f32, flipObs)
  check(rFlip.done and rFlip.flipped and not rFlip.truncated and not rFlip.finished,
        "#28 flip must set done=true, flipped=true, truncated=false")

  # 3. True terminal completion (mid-episode)
  var eFin = makeBaseSlot(0x3333'u64)
  eFin.gateIdx = int32(TotalGates - 1)
  let lastCp = int(eFin.gateIdx) mod NumCps
  eFin.tank.pos.x = Checkpoints[lastCp][0]
  eFin.tank.pos.z = Checkpoints[lastCp][1]
  eFin.stepCount = 400'i32
  var finObs = default(array[ObsDim, float32])
  let rFin = stepSlotCapture(eFin, 0.0'f32, 0.0'f32, finObs)
  check(rFin.done and rFin.finished and not rFin.truncated and not rFin.flipped,
        "#28 completion must set done=true, finished=true, truncated=false")

  # 4. Precedence when coinciding on step EpisodeSteps: completion > time-limit, flip > time-limit
  var eFinLim = makeBaseSlot(0x4444'u64)
  eFinLim.gateIdx = int32(TotalGates - 1)
  eFinLim.tank.pos.x = Checkpoints[lastCp][0]
  eFinLim.tank.pos.z = Checkpoints[lastCp][1]
  eFinLim.stepCount = int32(EpisodeSteps - 1)
  let rFinLim = stepSlotCapture(eFinLim, 0.0'f32, 0.0'f32, finObs)
  check(rFinLim.done and rFinLim.finished and not rFinLim.truncated,
        "#28 completion coinciding with EpisodeSteps must be true termination (truncated=false)")

  var eFlipLim = makeBaseSlot(0x5555'u64)
  eFlipLim.tank.q = Quat(x: 1.0'f32, y: 0.0'f32, z: 0.0'f32, w: 0.0'f32)
  eFlipLim.stepCount = int32(EpisodeSteps - 1)
  let rFlipLim = stepSlotCapture(eFlipLim, 0.0'f32, 0.0'f32, flipObs)
  check(rFlipLim.done and rFlipLim.flipped and not rFlipLim.truncated,
        "#28 flip coinciding with EpisodeSteps must be true termination (truncated=false)")
  echo "PASS [#28-core]: truncation, flip, completion, pre-reset finalObs, and step-1260 precedence verified"

proc testIssue28GaeSemantics(par: ptr Params) =
  # Use 4 real envs in RolloutBuffers with stride=4, steps=6:
  #   env 0: time-limit truncation mid-rollout (t=2) + huge +50 rewards in next episode (t=3..5)
  #   env 1: time-limit truncation at rollout boundary (t=5)
  #   env 2: true terminal flip mid-rollout (t=2) + huge +50 rewards in next episode (t=3..5)
  #   env 3: true terminal completion at rollout boundary (t=5)
  const N = 4
  const Steps = 6
  let envs = cast[ptr UncheckedArray[EnvSlot]](alloc0(sizeof(EnvSlot) * N))
  let buf = cast[ptr RolloutBuffers](alloc0(sizeof(RolloutBuffers)))
  let curObs = cast[ptr UncheckedArray[float32]](alloc0(sizeof(float32) * N * ObsDim))
  let curDone = cast[ptr UncheckedArray[uint8]](alloc0(sizeof(uint8) * N))
  let metrics = cast[ptr UncheckedArray[StepMetrics]](alloc0(sizeof(StepMetrics) * N))

  for e in 0 ..< N:
    envs[e] = makeBaseSlot(0x9000'u64 + uint64(e))
  # Advance env 0 so step t=2 hits EpisodeSteps (1260), env 1 so t=5 hits 1260
  envs[0].stepCount = int32(EpisodeSteps - 3)
  envs[1].stepCount = int32(EpisodeSteps - 6)
  for e in 0 ..< N:
    let o = buildObsArray(envs[e])
    for k in 0 ..< ObsDim: curObs[e * ObsDim + k] = o[k]
    curDone[e] = 0'u8

  # Make critic output strongly distinct values for different states (ensure non-trivial V(finalObs))
  let parTest = cast[ptr Params](alloc0(sizeof(Params)))
  parTest[] = par[]
  parTest.p[OffCB3] = 2.5'f32

  for t in 0 ..< Steps:
    # Trigger env 2 flip on t=2 and env 3 completion on t=5
    if t == 2:
      envs[2].tank.q = Quat(x: 1.0'f32, y: 0.0'f32, z: 0.0'f32, w: 0.0'f32)
    if t == 5:
      envs[3].gateIdx = int32(TotalGates - 1)
      let cp = int(envs[3].gateIdx) mod NumCps
      envs[3].tank.pos.x = Checkpoints[cp][0]
      envs[3].tank.pos.z = Checkpoints[cp][1]
    for e in 0 ..< N:
      var c = default(ForwardCache)
      forwardActorCritic(parTest, curObs, e * ObsDim, c)
      # Use zero std so actions are deterministic and stay near neutral
      stepRolloutEnv(e, t * N, 0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32, c.value,
                     parTest, envs, buf, curObs, curDone, metrics)

  # Inject massive rewards (+50.0) in the post-reset episode of env 0 and env 2 (t=3..5)
  # to prove GAE trace is CUT across auto-reset and does NOT leak backwards into t=2!
  for t in 3 ..< Steps:
    buf.rew[t * N + 0] = 50.0'f32
    buf.rew[t * N + 2] = 50.0'f32

  for e in 0 ..< N:
    var c = default(ForwardCache)
    forwardActorCritic(parTest, curObs, e * ObsDim, c)
    computeGaeForEnv(e, Steps, N, buf, c.value, curDone[e])

  # Check env 0 (mid-rollout time-limit truncation at t=2):
  let idx0 = 2 * N + 0
  check(buf.trunc[idx0] == 1'u8 and buf.done[3 * N + 0] == 1'u8, "#28 env0 t=2 must record truncation")
  check(abs(buf.truncVal[idx0]) > 0.5'f32, "#28 env0 truncVal must be nontrivial critic value")
  let expAdv0 = buf.rew[idx0] + Gamma * buf.truncVal[idx0] - buf.val[idx0]
  check(abs(buf.adv[idx0] - expAdv0) < 1e-5'f32,
        "#28 env0 mid-rollout truncation GAE must bootstrap V(finalObs) and cut next-episode trace")
  check(abs(buf.ret[idx0] - (buf.rew[idx0] + Gamma * buf.truncVal[idx0])) < 1e-5'f32,
        "#28 env0 mid-rollout truncation return target mismatch")
  # Verify t=1 propagates adv[2] (which includes V(finalObs))
  let idx0Prev = 1 * N + 0
  let expDelta0Prev = buf.rew[idx0Prev] + Gamma * buf.val[idx0] - buf.val[idx0Prev]
  let expAdv0Prev = expDelta0Prev + Gamma * GaeLambda * expAdv0
  check(abs(buf.adv[idx0Prev] - expAdv0Prev) < 1e-5'f32,
        "#28 env0 t=1 must backprop truncated step's bootstrapped advantage")

  # Check env 1 (rollout-boundary time-limit truncation at t=5):
  let idx1 = 5 * N + 1
  check(buf.trunc[idx1] == 1'u8 and curDone[1] == 1'u8, "#28 env1 t=5 must record boundary truncation")
  let expAdv1 = buf.rew[idx1] + Gamma * buf.truncVal[idx1] - buf.val[idx1]
  check(abs(buf.adv[idx1] - expAdv1) < 1e-5'f32,
        "#28 env1 boundary truncation must bootstrap V(finalObs), not V(resetObs) or 0")

  # Check env 2 (mid-rollout true terminal flip at t=2):
  let idx2 = 2 * N + 2
  check(buf.trunc[idx2] == 0'u8 and buf.done[3 * N + 2] == 1'u8, "#28 env2 flip must not set trunc")
  let expAdv2 = buf.rew[idx2] - buf.val[idx2]
  check(abs(buf.adv[idx2] - expAdv2) < 1e-5'f32,
        "#28 env2 true terminal flip must use ZERO bootstrap and cut next-episode trace")
  check(abs(buf.ret[idx2] - buf.rew[idx2]) < 1e-5'f32,
        "#28 env2 flip return target must equal immediate reward")

  # Check env 3 (rollout-boundary true terminal completion at t=5):
  let idx3 = 5 * N + 3
  check(buf.trunc[idx3] == 0'u8 and curDone[3] == 1'u8, "#28 env3 completion must not set trunc")
  let expAdv3 = buf.rew[idx3] - buf.val[idx3]
  check(abs(buf.adv[idx3] - expAdv3) < 1e-5'f32,
        "#28 env3 boundary completion must use ZERO bootstrap")

  dealloc(parTest); dealloc(metrics); dealloc(curDone); dealloc(curObs)
  dealloc(buf); dealloc(envs)
  echo "PASS [#28-gae]: truncation mid-rollout & boundary bootstrap V(finalObs) + cut reset trace; flip/completion zero bootstrap"

proc main() =
  discard configureBlasThreads()
  let par = cast[ptr Params](alloc0(sizeof(Params)))
  var rng: uint64 = 0xA24BAED4963EE407'u64
  initParams(par, rng)
  echo "=== Wave 4 Track A PPO Exactitude Suite (Hid=", Hid, ", useBlas=",
       when defined(useBlas): "true" else: "false", ") ==="
  testIssue33(par)
  testIssue44()
  testIssue65(par)
  testIssue67(par)
  testIssue28CoreSemantics()
  testIssue28GaeSemantics(par)
  dealloc(par)
  echo "ALL WAVE 4 TRACK A TESTS PASSED (#28, #33, #44, #65, #67)"

main()
