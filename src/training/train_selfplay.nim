# 2-Tank Competitive Self-Play PPO Trainer (Hid=256, 4x B=256 ||< Sharded 1T OpenBLAS)
# Function-preserving prefix-copy expansion (zero-isolated extra channels/units) from
# solo Hid=48 (O=21, A=2) into Hid=256 (O=28, A=4), followed by CleanRL self-play PPO:
#   - 28-dim duel obs (21 base soil/tank + rival rel pos/vel + incoming shell + fireCd)
#   - 4-dim action [leftTrack, rightTrack, aimLeadDelta, fireTrigger]
#   - Anti-hacking tactical HE reward (gated on active forward racing progress)
#   - Early stall termination + P0 outer-lane curriculum + paired-seed P0/P1 evaluation
# Exports versioned `PPO2` binary weights -> assets/ppo_weights_h256_duel.bin.

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes, parfor, cmdline, strutils]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, training/openblas

const
  Hid* = 256
  CoreHid* = 48
  O* = DuelObsDim   # 28
  A* = DuelActDim   # 4

  OffAW1* = 0
  OffAB1* = OffAW1 + Hid * O
  OffAW2* = OffAB1 + Hid
  OffAB2* = OffAW2 + Hid * Hid
  OffAW3* = OffAB2 + Hid
  OffAB3* = OffAW3 + A * Hid
  ActorParams* = OffAB3 + A

  OffALogStd* = ActorParams
  OffCW1* = OffALogStd + A
  OffCB1* = OffCW1 + Hid * O
  OffCW2* = OffCB1 + Hid
  OffCB2* = OffCW2 + Hid * Hid
  OffCW3* = OffCB2 + Hid
  OffCB3* = OffCW3 + Hid
  TotalParams* = OffCB3 + 1

  NumEnvs* = 64
  RolloutSteps* = 128
  BatchSize* = NumEnvs * RolloutSteps     # 8,192
  NumMinibatches* = 8
  MbSize* = BatchSize div NumMinibatches  # 1,024
  GradWorkers* = 4
  ChunkSize* = MbSize div GradWorkers     # 256
  PpoUpdates* = 140
  CriticWarmup* = 4
  PpoEpochs* = 4
  Gamma* = 0.992'f32
  GaeLam* = 0.95'f32
  ClipEps* = 0.15'f32
  VfCoef* = 0.50'f32
  EntCoef* = 0.001'f32
  RewardScale* = 0.02'f32
  BaseLr* = 1.0e-4'f32
  HalfLog2Pi* = 0.9189385332'f32
  LogRatioClamp* = 4.0

  LeagueSlots* = 4

type
  OppKind* = enum
    okSoloNoFire
    okSoloFire
    okLeague

  DuelParams* = object
    p*: array[TotalParams, float32]

  OppLeague* = object
    slots*: array[LeagueSlots, DuelParams]
    count*: int
    nextIdx*: int

  TrainCfg* = object
    maxUpdates*: int
    warmupUpdates*: int
    lrScale*: float32
    initFireBias*: float32
    hitBonusScale*: float32
    selfDmgPen*: float32
    useDrSoil*: bool
    useLeague*: bool
    strictGate*: bool
    initFromPath*: string
    outPath*: string

  DuelBatch* = object
    obs*: array[BatchSize * O, float32]
    act*: array[BatchSize * A, float32]
    logp*: array[BatchSize, float32]
    val*: array[BatchSize, float32]
    rew*: array[BatchSize, float32]
    done*: array[BatchSize, uint8]
    adv*: array[BatchSize, float32]
    ret*: array[BatchSize, float32]

  BlasWork* = object
    x*: array[ChunkSize * O, float32]
    ah1*, ah2*, ch1*, ch2*: array[ChunkSize * Hid, float32]
    mean*, dMean*: array[ChunkSize * A, float32]
    val*, dVal*: array[ChunkSize, float32]
    dH2*, dH1*: array[ChunkSize * Hid, float32]

  HeBonusInfo* = object
    hitBonus*: float32
    selfDmg*: float32
    hitCount*: int32
    selfDmgCount*: int32
    ownImpacts*: int32

  RewardTelemetry* = object
    steps*, episodes*: int
    sumProg*, sumGate*, sumRvGate*: float64
    sumHeHit*, sumSelfDmg*, sumBelly*: float64
    sumFlip*, sumStall*, sumWin*, sumLoss*: float64
    sumScaledRew*: float64
    nGates*, nRvGates*, nHeHits*, nSelfDmg*, nOwnImpacts*, nBellySteps*: int
    termWin*, termLoss*, termFlip*, termStall*, termTimeLimit*: int
    envVsSolo*, envVsSelf*, vsSoloSteps*, vsSelfSteps*: int

  DuelEnv* = object
    w*: ClientWorld
    prev*: ClientWorld
    q*: AudioQueue
    egoSlot*: int
    prevDist*: float32
    prevGates*: int32
    prevRvGates*: int32
    steps*: int32
    staleSteps*: int32
    seed*: int32
    vsSelf*: bool
    oppKind*: OppKind
    leagueSlot*: int
    rng*: uint64
    drRng*: uint64
    telem*: RewardTelemetry

  EvalStats* = object
    matches*, wins*, losses*, draws*: int
    p0Wins*, p1Wins*, egoClears*, rvClears*: int
    egoGatesSum*, rvGatesSum*: int
    egoShots*, rvShots*, egoNearImpacts*, rvNearImpacts*: int
    egoSelfHits*, rvSelfHits*: int
    finishWins*, timeoutWins*, sameFrameFinishes*: int
    pairOneOne*, pairTwoZero*, pairZeroZero*: int
    termWinnerEgo*, termWinnerRv*, termTimeout*: int

  ShellObsStats* = object
    totalFrames*, frames0Shell*, frames1Shell*, frames2PlusShell*: int
    appearCount*, disappearCount*, switchCount*: int
    activeStepPairs*, shellsWithinBlast*, directImpactsNearEgo*: int
    maxDeltaCont*, maxDeltaAppear*, maxDeltaDisappear*, maxDeltaSwitch*: float32
    sumDeltaActive*, maxShellSpeed*, sumShellSpeed*: float64
    speedSamples*: int

  GradCheckResult* = object
    ok*: bool
    finiteOk*: bool
    scalarFdOk*, blasParityOk*, blasFdOk*, clampOk*: bool
    maxScalarFdErr*, maxBlasParityErr*, maxBlasFdErr*, maxClampErr*: float64
    worstIdx*: int

proc isFiniteF32*(x: float32): bool {.inline.} =
  (x == x) and (x - x == 0.0'f32)

proc isFiniteF64*(x: float64): bool {.inline.} =
  (x == x) and (x - x == 0.0)

proc nextU32*(s: var uint64): uint32 {.inline.} =
  s = s * 6364136223846793005'u64 + 1442695040888963407'u64
  uint32(s shr 32)

proc randNorm*(s: var uint64): float32 =
  let u1 = max(1e-6'f32, float32(nextU32(s) and 0x00FFFFFF'u32) / 16777216.0'f32)
  let u2 = float32(nextU32(s) and 0x00FFFFFF'u32) / 16777216.0'f32
  float32(sqrt(-2.0 * ln(float64(u1))) * cos(6.283185307179586 * float64(u2)))

proc copySoloBlock*(par: ptr DuelParams; solo: PpoPolicy) =
  let sh = solo.hid
  let so = ObsDim
  let sAB1 = sh * so; let sAW2 = sAB1 + sh; let sAB2 = sAW2 + sh * sh
  let sAW3 = sAB2 + sh; let sAB3 = sAW3 + 2 * sh
  let sCW1 = sAB3 + 4; let sCB1 = sCW1 + sh * so; let sCW2 = sCB1 + sh
  let sCB2 = sCW2 + sh * sh; let sCW3 = sCB2 + sh; let sCB3 = sCW3 + sh
  for h in 0 ..< sh:
    par.p[OffAB1 + h] = solo.weights[sAB1 + h]
    par.p[OffAB2 + h] = solo.weights[sAB2 + h]
    par.p[OffCB1 + h] = solo.weights[sCB1 + h]
    par.p[OffCB2 + h] = solo.weights[sCB2 + h]
    par.p[OffCW3 + h] = solo.weights[sCW3 + h]
    for j in 0 ..< so:
      par.p[OffAW1 + h * O + j] = solo.weights[h * so + j]
      par.p[OffCW1 + h * O + j] = solo.weights[sCW1 + h * so + j]
    for j in 0 ..< sh:
      par.p[OffAW2 + h * Hid + j] = solo.weights[sAW2 + h * sh + j]
      par.p[OffCW2 + h * Hid + j] = solo.weights[sCW2 + h * sh + j]
    for k in 0 ..< 2:
      par.p[OffAW3 + k * Hid + h] = solo.weights[sAW3 + k * sh + h]
  for k in 0 ..< 2: par.p[OffAB3 + k] = solo.weights[sAB3 + k]
  par.p[OffCB3] = solo.weights[sCB3]

proc initDuelParams*(par: ptr DuelParams; solo: PpoPolicy; rng: var uint64) =
  par[] = default(DuelParams)
  let s1 = float32(sqrt(2.0 / float64(O + Hid)))
  let s2 = float32(sqrt(2.0 / float64(Hid + Hid)))
  let sh = if solo.loaded and solo.hid == CoreHid and solo.weights.len >= expectedParamCount(CoreHid): CoreHid else: 0
  for h in sh ..< Hid:
    for j in 0 ..< O:
      par.p[OffAW1 + h * O + j] = randNorm(rng) * s1
      par.p[OffCW1 + h * O + j] = randNorm(rng) * s1
    for j in 0 ..< Hid:
      par.p[OffAW2 + h * Hid + j] = randNorm(rng) * s2
      par.p[OffCW2 + h * Hid + j] = randNorm(rng) * s2
  if sh == CoreHid:
    copySoloBlock(par, solo)
  else:
    par.p[OffAB3 + 0] = 0.55'f32; par.p[OffAB3 + 1] = 0.55'f32
  for k in 2 ..< A:
    for h in 0 ..< Hid: par.p[OffAW3 + k * Hid + h] = randNorm(rng) * 0.015'f32
  par.p[OffAB3 + 2] = 0.0'f32; par.p[OffAB3 + 3] = -0.05'f32
  par.p[OffALogStd + 0] = -0.90'f32; par.p[OffALogStd + 1] = -0.90'f32
  par.p[OffALogStd + 2] = -0.50'f32; par.p[OffALogStd + 3] = -0.50'f32

proc distToNextGate(w: ClientWorld; slot: int): float32 =
  let cp = int(w.gateIdx[slot]) mod NumCps
  let dx = Checkpoints[cp][0] - w.tanks[slot].pos.x
  let dz = Checkpoints[cp][1] - w.tanks[slot].pos.z
  float32(sqrt(float64(dx * dx + dz * dz)))

proc defaultTrainCfg*(): TrainCfg =
  TrainCfg(
    maxUpdates: PpoUpdates,
    warmupUpdates: 10,
    lrScale: 0.55'f32,
    initFireBias: 0.05'f32,
    hitBonusScale: 12.0'f32,
    selfDmgPen: 3.0'f32,
    useDrSoil: true,
    useLeague: true,
    strictGate: true,
    initFromPath: "",
    outPath: "assets/ppo_weights_h256_duel.bin"
  )

proc pushLeagueSnapshot*(lg: ptr OppLeague; par: ptr DuelParams) =
  lg.slots[lg.nextIdx] = par[]
  lg.nextIdx = (lg.nextIdx + 1) mod LeagueSlots
  if lg.count < LeagueSlots:
    lg.count += 1

proc jitterF(rng: var uint64; base, frac, lo, hi: float32): float32 {.inline.} =
  let u = (float32(nextU32(rng) and 0x00FFFFFF'u32) / 16777216.0'f32) * 2.0'f32 - 1.0'f32
  clampF(base * (1.0'f32 + u * frac), lo, hi)

proc sampleDrSoilParams*(rng: var uint64): SoilParams =
  ## Gradient-balanced DR soil sampler: 70% DefaultSoilParams neighborhood
  ## + 30% BalancedSoilParams neighborhood so high-completion balanced episodes
  ## do not overwhelm default-soil mud-finesse gradients.
  let pick = nextU32(rng) mod 10'u32
  if pick < 7'u32:
    let d = DefaultSoilParams
    result = SoilParams(
      sinkageRate: jitterF(rng, d.sinkageRate, 0.08'f32, 0.020'f32, 0.026'f32),
      bermRatio: jitterF(rng, d.bermRatio, 0.08'f32, 0.15'f32, 0.21'f32),
      thixotropy: jitterF(rng, d.thixotropy, 0.08'f32, 0.18'f32, 0.25'f32),
      mudDragScale: jitterF(rng, d.mudDragScale, 0.08'f32, 0.88'f32, 1.06'f32),
      bellyDragScale: jitterF(rng, d.bellyDragScale, 0.08'f32, 0.88'f32, 1.06'f32),
      craterRadius: jitterF(rng, d.craterRadius, 0.05'f32, 2.9'f32, 3.4'f32),
      craterDepth: jitterF(rng, d.craterDepth, 0.08'f32, 0.65'f32, 0.82'f32)
    )
  else:
    let b = BalancedSoilParams
    result = SoilParams(
      sinkageRate: jitterF(rng, b.sinkageRate, 0.12'f32, 0.012'f32, 0.020'f32),
      bermRatio: jitterF(rng, b.bermRatio, 0.10'f32, 0.13'f32, 0.19'f32),
      thixotropy: jitterF(rng, b.thixotropy, 0.12'f32, 0.11'f32, 0.20'f32),
      mudDragScale: jitterF(rng, b.mudDragScale, 0.10'f32, 0.58'f32, 0.80'f32),
      bellyDragScale: jitterF(rng, b.bellyDragScale, 0.12'f32, 0.46'f32, 0.68'f32),
      craterRadius: jitterF(rng, b.craterRadius, 0.05'f32, 2.8'f32, 3.2'f32),
      craterDepth: jitterF(rng, b.craterDepth, 0.08'f32, 0.52'f32, 0.68'f32)
    )

proc assignLeagueOpp*(e: int; lgCount: int; rng: var uint64): tuple[kind: OppKind, slot: int] =
  let bucket = e and 7
  if bucket < 3:
    return (okSoloNoFire, 0)
  if bucket < 5 or lgCount <= 0:
    return (okSoloFire, 0)
  (okLeague, int(nextU32(rng) mod uint32(lgCount)))

proc resetDuelEnv*(e: var DuelEnv; seed: int32; egoSlot: int; vsSelf: bool) =
  initClientWorld(e.w, seed)
  copyWorld(e.prev, e.w)
  e.q.len = 0
  e.egoSlot = egoSlot
  e.prevDist = distToNextGate(e.w, egoSlot)
  e.prevGates = 0'i32
  e.prevRvGates = 0'i32
  e.steps = 0'i32
  e.staleSteps = 0'i32
  e.seed = seed
  e.vsSelf = vsSelf
  e.oppKind = if vsSelf: okLeague else: okSoloNoFire
  e.leagueSlot = 0

proc resetDuelEnvLeague*(e: var DuelEnv; seed: int32; egoSlot: int;
                         oppKind: OppKind; leagueSlot: int; useDrSoil: bool) =
  initClientWorld(e.w, seed)
  if useDrSoil:
    e.w.soilParams = sampleDrSoilParams(e.drRng)
  copyWorld(e.prev, e.w)
  e.q.len = 0
  e.egoSlot = egoSlot
  e.prevDist = distToNextGate(e.w, egoSlot)
  e.prevGates = 0'i32
  e.prevRvGates = 0'i32
  e.steps = 0'i32
  e.staleSteps = 0'i32
  e.seed = seed
  e.vsSelf = oppKind == okLeague
  e.oppKind = oppKind
  e.leagueSlot = leagueSlot

proc addBiasTanh256(mat, bias: ptr UncheckedArray[float32]; bs: int) {.inline.} =
  for b in 0 ..< bs:
    let row = b * Hid
    for i in 0 ..< Hid:
      mat[row + i] = float32(tanh(float64(mat[row + i] + bias[i])))

proc blasForwardChunk*(par: ptr DuelParams; w: ptr BlasWork; bs: int) =
  let M = cint(bs); let H = cint(Hid); let K = cint(O); let AD = cint(A)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, H, K, 1.0'f32,
              addr w.x[0], K, addr par.p[OffAW1], K, 0.0'f32, addr w.ah1[0], H)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, H, K, 1.0'f32,
              addr w.x[0], K, addr par.p[OffCW1], K, 0.0'f32, addr w.ch1[0], H)
  addBiasTanh256(cast[ptr UncheckedArray[float32]](addr w.ah1[0]), cast[ptr UncheckedArray[float32]](addr par.p[OffAB1]), bs)
  addBiasTanh256(cast[ptr UncheckedArray[float32]](addr w.ch1[0]), cast[ptr UncheckedArray[float32]](addr par.p[OffCB1]), bs)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, H, H, 1.0'f32,
              addr w.ah1[0], H, addr par.p[OffAW2], H, 0.0'f32, addr w.ah2[0], H)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, H, H, 1.0'f32,
              addr w.ch1[0], H, addr par.p[OffCW2], H, 0.0'f32, addr w.ch2[0], H)
  addBiasTanh256(cast[ptr UncheckedArray[float32]](addr w.ah2[0]), cast[ptr UncheckedArray[float32]](addr par.p[OffAB2]), bs)
  addBiasTanh256(cast[ptr UncheckedArray[float32]](addr w.ch2[0]), cast[ptr UncheckedArray[float32]](addr par.p[OffCB2]), bs)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, AD, H, 1.0'f32,
              addr w.ah2[0], H, addr par.p[OffAW3], H, 0.0'f32, addr w.mean[0], AD)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, 1'i32, H, 1.0'f32,
              addr w.ch2[0], H, addr par.p[OffCW3], H, 0.0'f32, addr w.val[0], 1'i32)
  for b in 0 ..< bs:
    for k in 0 ..< A: w.mean[b * A + k] += par.p[OffAB3 + k]
    w.val[b] += par.p[OffCB3]

proc tanhGradAcc(dMat, yMat, gBias: ptr UncheckedArray[float32]; bs: int) {.inline.} =
  for b in 0 ..< bs:
    let row = b * Hid
    for i in 0 ..< Hid:
      let h = yMat[row + i]
      let g = dMat[row + i] * (1.0'f32 - h * h)
      dMat[row + i] = g
      gBias[i] += g

proc blasBackwardActor*(par: ptr DuelParams; w: ptr BlasWork; grad: ptr DuelParams; bs: int) =
  let M = cint(bs); let H = cint(Hid); let K = cint(O); let AD = cint(A)
  for b in 0 ..< bs:
    for k in 0 ..< A: grad.p[OffAB3 + k] += w.dMean[b * A + k]
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, AD, H, M, 1.0'f32,
              addr w.dMean[0], AD, addr w.ah2[0], H, 1.0'f32, addr grad.p[OffAW3], H)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, H, AD, 1.0'f32,
              addr w.dMean[0], AD, addr par.p[OffAW3], H, 0.0'f32, addr w.dH2[0], H)
  tanhGradAcc(cast[ptr UncheckedArray[float32]](addr w.dH2[0]), cast[ptr UncheckedArray[float32]](addr w.ah2[0]),
              cast[ptr UncheckedArray[float32]](addr grad.p[OffAB2]), bs)
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, H, M, 1.0'f32,
              addr w.dH2[0], H, addr w.ah1[0], H, 1.0'f32, addr grad.p[OffAW2], H)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, H, H, 1.0'f32,
              addr w.dH2[0], H, addr par.p[OffAW2], H, 0.0'f32, addr w.dH1[0], H)
  tanhGradAcc(cast[ptr UncheckedArray[float32]](addr w.dH1[0]), cast[ptr UncheckedArray[float32]](addr w.ah1[0]),
              cast[ptr UncheckedArray[float32]](addr grad.p[OffAB1]), bs)
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, K, M, 1.0'f32,
              addr w.dH1[0], H, addr w.x[0], K, 1.0'f32, addr grad.p[OffAW1], K)

proc blasBackwardCritic*(par: ptr DuelParams; w: ptr BlasWork; grad: ptr DuelParams; bs: int) =
  let M = cint(bs); let H = cint(Hid); let K = cint(O)
  for b in 0 ..< bs: grad.p[OffCB3] += w.dVal[b]
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 1'i32, H, M, 1.0'f32,
              addr w.dVal[0], 1'i32, addr w.ch2[0], H, 1.0'f32, addr grad.p[OffCW3], H)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, H, 1'i32, 1.0'f32,
              addr w.dVal[0], 1'i32, addr par.p[OffCW3], H, 0.0'f32, addr w.dH2[0], H)
  tanhGradAcc(cast[ptr UncheckedArray[float32]](addr w.dH2[0]), cast[ptr UncheckedArray[float32]](addr w.ch2[0]),
              cast[ptr UncheckedArray[float32]](addr grad.p[OffCB2]), bs)
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, H, M, 1.0'f32,
              addr w.dH2[0], H, addr w.ch1[0], H, 1.0'f32, addr grad.p[OffCW2], H)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, H, H, 1.0'f32,
              addr w.dH2[0], H, addr par.p[OffCW2], H, 0.0'f32, addr w.dH1[0], H)
  tanhGradAcc(cast[ptr UncheckedArray[float32]](addr w.dH1[0]), cast[ptr UncheckedArray[float32]](addr w.ch1[0]),
              cast[ptr UncheckedArray[float32]](addr grad.p[OffCB1]), bs)
  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, H, K, M, 1.0'f32,
              addr w.dH1[0], H, addr w.x[0], K, 1.0'f32, addr grad.p[OffCW1], K)

proc scalarForwardActor*(par: ptr DuelParams; x: ptr UncheckedArray[float32];
                         h1, h2: var array[Hid, float32]; mean: var array[A, float32]) =
  for i in 0 ..< Hid:
    var s = par.p[OffAB1 + i]
    for j in 0 ..< O: s += par.p[OffAW1 + i * O + j] * x[j]
    h1[i] = float32(tanh(float64(s)))
  for i in 0 ..< Hid:
    var s = par.p[OffAB2 + i]
    for j in 0 ..< Hid: s += par.p[OffAW2 + i * Hid + j] * h1[j]
    h2[i] = float32(tanh(float64(s)))
  for k in 0 ..< A:
    var s = par.p[OffAB3 + k]
    for i in 0 ..< Hid: s += par.p[OffAW3 + k * Hid + i] * h2[i]
    mean[k] = s

proc scalarForwardCritic*(par: ptr DuelParams; x: ptr UncheckedArray[float32];
                          h1, h2: var array[Hid, float32]): float32 =
  for i in 0 ..< Hid:
    var s = par.p[OffCB1 + i]
    for j in 0 ..< O: s += par.p[OffCW1 + i * O + j] * x[j]
    h1[i] = float32(tanh(float64(s)))
  for i in 0 ..< Hid:
    var s = par.p[OffCB2 + i]
    for j in 0 ..< Hid: s += par.p[OffCW2 + i * Hid + j] * h1[j]
    h2[i] = float32(tanh(float64(s)))
  var v = par.p[OffCB3]
  for i in 0 ..< Hid: v += par.p[OffCW3 + i] * h2[i]
  v

proc scalarBackHidden(par, grad: ptr DuelParams; x: ptr UncheckedArray[float32];
                      h1, h2: array[Hid, float32]; dH2In: array[Hid, float32];
                      offW1, offB1, offW2, offB2: int) =
  var dH1 = default(array[Hid, float32])
  for i in 0 ..< Hid:
    let g2 = dH2In[i] * (1.0'f32 - h2[i] * h2[i])
    grad.p[offB2 + i] += g2
    for j in 0 ..< Hid:
      grad.p[offW2 + i * Hid + j] += g2 * h1[j]
      dH1[j] += g2 * par.p[offW2 + i * Hid + j]
  for i in 0 ..< Hid:
    let g1 = dH1[i] * (1.0'f32 - h1[i] * h1[i])
    grad.p[offB1 + i] += g1
    for j in 0 ..< O:
      grad.p[offW1 + i * O + j] += g1 * x[j]

proc scalarBackwardSample*(par, grad: ptr DuelParams; x: ptr UncheckedArray[float32];
                           ah1, ah2, ch1, ch2: array[Hid, float32];
                           dMean: array[A, float32]; dVal: float32) =
  var daH2, dcH2 = default(array[Hid, float32])
  for k in 0 ..< A:
    grad.p[OffAB3 + k] += dMean[k]
    for i in 0 ..< Hid:
      grad.p[OffAW3 + k * Hid + i] += dMean[k] * ah2[i]
      daH2[i] += dMean[k] * par.p[OffAW3 + k * Hid + i]
  grad.p[OffCB3] += dVal
  for i in 0 ..< Hid:
    grad.p[OffCW3 + i] += dVal * ch2[i]
    dcH2[i] = dVal * par.p[OffCW3 + i]
  scalarBackHidden(par, grad, x, ah1, ah2, daH2, OffAW1, OffAB1, OffAW2, OffAB2)
  scalarBackHidden(par, grad, x, ch1, ch2, dcH2, OffCW1, OffCB1, OffCW2, OffCB2)

proc squashedInput(w: ClientWorld; slot: int; rawA: array[A, float32]): NetInput =
  let a0 = float32(tanh(float64(rawA[0])))
  let a1 = float32(tanh(float64(rawA[1])))
  let a2 = float32(tanh(float64(rawA[2])))
  let a3 = float32(tanh(float64(rawA[3])))
  let me = w.tanks[slot]; let rv = w.tanks[1 - slot]
  let baseYaw = float32(arctan2(float64(-(rv.pos.z - me.pos.z)), float64(rv.pos.x - me.pos.x)))
  let aimYaw = Radians(baseYaw + a2 * 0.75'f32)
  let fire = a3 > 0.10'f32 and w.fireCd[slot] <= 0'i32
  packInput(a0, a1, aimYaw, fire, false, false)

proc heImpactDetails*(q: AudioQueue; ego: int; rvPos, egoPos: Vec3;
                      steps: int32; racingFwd: bool;
                      hitBonusScale: float32 = 4.5'f32;
                      selfDmgPen: float32 = 10.0'f32): HeBonusInfo =
  result = default(HeBonusInfo)
  for i in 0 ..< q.len:
    let ev = q.events[i]
    if ev.kind == evHeImpact and int(ev.sourceId) == ego:
      result.ownImpacts += 1'i32
      let dRv = float32(sqrt(float64(lenSq(ev.hitPos - rvPos))))
      let dMe = float32(sqrt(float64(lenSq(ev.hitPos - egoPos))))
      if racingFwd and steps > 40'i32 and dRv < 6.5'f32 and dMe > 6.0'f32:
        result.hitBonus += hitBonusScale * (1.0'f32 - dRv / 6.5'f32)
        result.hitCount += 1'i32
      elif dMe < 4.5'f32:
        result.selfDmg -= selfDmgPen
        result.selfDmgCount += 1'i32

proc heImpactBonus*(q: AudioQueue; ego: int; rvPos, egoPos: Vec3;
                    steps: int32; racingFwd: bool): float32 =
  let d = heImpactDetails(q, ego, rvPos, egoPos, steps, racingFwd)
  d.hitBonus + d.selfDmg

proc makeOppInput(e: DuelEnv; oppRaw: array[A, float32]; soloPol: PpoPolicy): NetInput =
  let rv = 1 - e.egoSlot
  if e.vsSelf or e.oppKind == okLeague:
    return squashedInput(e.w, rv, oppRaw)
  let a2 = actGreedy(soloPol, buildObsForTank(e.w, rv))
  if e.oppKind == okSoloFire:
    let me = e.w.tanks[rv]; let tgt = e.w.tanks[e.egoSlot]
    let dx = tgt.pos.x - me.pos.x; let dz = tgt.pos.z - me.pos.z
    let aimYaw = Radians(float32(arctan2(float64(-dz), float64(dx))))
    let d2 = dx * dx + dz * dz
    let fire = e.w.fireCd[rv] <= 0'i32 and d2 < 35.0'f32 * 35.0'f32 and d2 > 6.0'f32 * 6.0'f32
    return packInput(a2[0], a2[1], aimYaw, fire, false, false)
  let cp = int(e.w.gateIdx[rv]) mod NumCps
  let yaw = Radians(float32(arctan2(float64(-(Checkpoints[cp][1] - e.w.tanks[rv].pos.z)),
                                    float64(Checkpoints[cp][0] - e.w.tanks[rv].pos.x))))
  packInput(a2[0], a2[1], yaw, false, false, false)

proc recordTermTelem(t: var RewardTelemetry; isWin, isLoss, isFlip, isStall: bool) {.inline.} =
  t.episodes += 1
  if isWin: t.termWin += 1
  elif isLoss: t.termLoss += 1
  elif isFlip: t.termFlip += 1
  elif isStall: t.termStall += 1
  else: t.termTimeLimit += 1

proc recordStepTelem(t: var RewardTelemetry; dGate, dRvGate: int32;
                     rProg, rGate, rRvGate: float32; he: HeBonusInfo;
                     rBelly, rFlip, rStall, rWin, rLoss, scaledRew: float32;
                     done, isWin, isLoss, isFlip, isStall, vsSelf: bool) =
  t.steps += 1
  if vsSelf: t.vsSelfSteps += 1 else: t.vsSoloSteps += 1
  t.sumProg += float64(rProg); t.sumGate += float64(rGate); t.sumRvGate += float64(rRvGate)
  t.sumHeHit += float64(he.hitBonus); t.sumSelfDmg += float64(he.selfDmg)
  t.sumBelly += float64(rBelly); t.sumFlip += float64(rFlip); t.sumStall += float64(rStall)
  t.sumWin += float64(rWin); t.sumLoss += float64(rLoss); t.sumScaledRew += float64(scaledRew)
  t.nGates += int(dGate); t.nRvGates += int(dRvGate)
  t.nHeHits += int(he.hitCount); t.nSelfDmg += int(he.selfDmgCount)
  t.nOwnImpacts += int(he.ownImpacts)
  if rBelly < 0.0'f32: t.nBellySteps += 1
  if done: recordTermTelem(t, isWin, isLoss, isFlip, isStall)

proc computeStepReward(e: var DuelEnv; ego, rv: int; dGateI, dRvGateI: int32;
                       dProg: float32; he: HeBonusInfo): tuple[rew: float32, done: bool] =
  let rProg = dProg * 3.5'f32
  let rGate = float32(dGateI) * 65.0'f32
  let rRvGate = -float32(dRvGateI) * 5.0'f32
  let rBelly = if e.w.tanks[ego].bellyDrag > 0.04'f32: -e.w.tanks[ego].bellyDrag * 0.7'f32 else: 0.0'f32
  let isFlip = e.w.tanks[ego].flipped
  let isStall = e.staleSteps >= 150'i32
  let isWin = e.w.winner == int8(ego)
  let isLoss = e.w.winner == int8(rv)
  let rFlip = if isFlip: -150.0'f32 else: 0.0'f32
  let rStall = if isStall: -50.0'f32 else: 0.0'f32
  let rWin = if isWin: 420.0'f32 + float32(1600'i32 - e.steps) * 0.9'f32 else: 0.0'f32
  let rLoss = if isLoss: -90.0'f32 else: 0.0'f32
  let rew = rProg + rGate + rRvGate + (he.hitBonus + he.selfDmg) + rBelly + rFlip + rStall + rWin + rLoss
  let done = (e.w.winner >= 0'i8) or isFlip or isStall or (e.steps >= 1600'i32)
  let scaled = rew * RewardScale
  recordStepTelem(e.telem, dGateI, dRvGateI, rProg, rGate, rRvGate, he,
                  rBelly, rFlip, rStall, rWin, rLoss, scaled, done, isWin, isLoss, isFlip, isStall, e.vsSelf)
  (scaled, done)

proc stepOneEnv*(e: var DuelEnv; egoRaw, oppRaw: array[A, float32];
                 soloPol: PpoPolicy; hitBonusScale: float32 = 4.5'f32;
                 selfDmgPen: float32 = 10.0'f32): tuple[rew: float32, done: bool] =
  let ego = e.egoSlot; let rv = 1 - ego
  let egoInp = squashedInput(e.w, ego, egoRaw)
  let oppInp = makeOppInput(e, oppRaw, soloPol)
  advanceBackend(e.w, e.prev, (if ego == 0: egoInp else: oppInp), (if ego == 1: egoInp else: oppInp), e.q)
  let dGateI = e.w.gateIdx[ego] - e.prevGates
  let dRvGateI = e.w.gateIdx[rv] - e.prevRvGates
  e.prevGates = e.w.gateIdx[ego]; e.prevRvGates = e.w.gateIdx[rv]
  let newDist = distToNextGate(e.w, ego)
  let dProg = if dGateI > 0'i32: 0.0'f32 else: clampF(e.prevDist - newDist, -3.5'f32, 3.5'f32)
  e.prevDist = newDist
  if dGateI > 0'i32 or dProg > 0.08'f32: e.staleSteps = 0'i32 else: e.staleSteps += 1'i32
  let he = heImpactDetails(e.q, ego, e.w.tanks[rv].pos, e.w.tanks[ego].pos, e.steps,
                           dGateI > 0'i32 or dProg > 0.05'f32, hitBonusScale, selfDmgPen)
  e.q.len = 0; e.steps += 1'i32
  computeStepReward(e, ego, rv, dGateI, dRvGateI, dProg, he)

proc addTelem(dst: var RewardTelemetry; src: RewardTelemetry) =
  dst.steps += src.steps; dst.episodes += src.episodes
  dst.sumProg += src.sumProg; dst.sumGate += src.sumGate; dst.sumRvGate += src.sumRvGate
  dst.sumHeHit += src.sumHeHit; dst.sumSelfDmg += src.sumSelfDmg; dst.sumBelly += src.sumBelly
  dst.sumFlip += src.sumFlip; dst.sumStall += src.sumStall
  dst.sumWin += src.sumWin; dst.sumLoss += src.sumLoss; dst.sumScaledRew += src.sumScaledRew
  dst.nGates += src.nGates; dst.nRvGates += src.nRvGates
  dst.nHeHits += src.nHeHits; dst.nSelfDmg += src.nSelfDmg
  dst.nOwnImpacts += src.nOwnImpacts; dst.nBellySteps += src.nBellySteps
  dst.termWin += src.termWin; dst.termLoss += src.termLoss; dst.termFlip += src.termFlip
  dst.termStall += src.termStall; dst.termTimeLimit += src.termTimeLimit
  dst.vsSoloSteps += src.vsSoloSteps; dst.vsSelfSteps += src.vsSelfSteps

proc reduceRolloutTelemetry*(envs: ptr UncheckedArray[DuelEnv]; n: int): RewardTelemetry =
  result = default(RewardTelemetry)
  for e in 0 ..< n:
    addTelem(result, envs[e].telem)
    if envs[e].vsSelf: result.envVsSelf += 1 else: result.envVsSolo += 1

proc fillStepObs(buf: ptr DuelBatch; egoW, oppW: ptr BlasWork;
                 envs: ptr UncheckedArray[DuelEnv]; base: int) =
  for e in 0 ..< NumEnvs:
    let eo = buildDuelObs(envs[e].w, envs[e].egoSlot)
    let ro = buildDuelObs(envs[e].w, 1 - envs[e].egoSlot)
    for j in 0 ..< O:
      egoW.x[e * O + j] = eo[j]
      oppW.x[e * O + j] = ro[j]
      buf.obs[(base + e) * O + j] = eo[j]

proc forwardLeagueSlot(lg: ptr OppLeague; slot: int; oppObs, oppW: ptr BlasWork;
                       envs: ptr UncheckedArray[DuelEnv]; oppMeans: ptr UncheckedArray[float32]) =
  var mapIdx = default(array[NumEnvs, int])
  var cnt = 0
  for e in 0 ..< NumEnvs:
    if envs[e].oppKind == okLeague and envs[e].leagueSlot == slot:
      for j in 0 ..< O: oppW.x[cnt * O + j] = oppObs.x[e * O + j]
      mapIdx[cnt] = e
      cnt += 1
  if cnt == 0: return
  blasForwardChunk(addr lg.slots[slot], oppW, cnt)
  for i in 0 ..< cnt:
    let e = mapIdx[i]
    for k in 0 ..< A: oppMeans[e * A + k] = oppW.mean[i * A + k]

proc stepRolloutEnv(e: int; base: int; par: ptr DuelParams; buf: ptr DuelBatch;
                    egoW, oppW: ptr BlasWork; envs: ptr UncheckedArray[DuelEnv];
                    stds: array[A, float32]; soloPol: PpoPolicy; hasSelfOpp: bool) =
  let idx = base + e
  var act, oppAct = default(array[A, float32])
  var lp = 0.0'f32
  for k in 0 ..< A:
    let z = randNorm(envs[e].rng)
    act[k] = egoW.mean[e * A + k] + stds[k] * z
    oppAct[k] = oppW.mean[e * A + k]
    lp += -0.5'f32 * z * z - par.p[OffALogStd + k] - HalfLog2Pi
    buf.act[idx * A + k] = act[k]
  buf.logp[idx] = lp; buf.val[idx] = egoW.val[e]
  let sr = stepOneEnv(envs[e], act, oppAct, soloPol)
  buf.rew[idx] = sr.rew
  buf.done[idx] = if sr.done: 1'u8 else: 0'u8
  if sr.done:
    let nextSlot = if (e mod 5) < 3: 0 else: 1
    resetDuelEnv(envs[e], envs[e].seed + 131'i32, nextSlot, hasSelfOpp and (e and 1) == 0)

proc stepLeagueRolloutEnv(e: int; base: int; par: ptr DuelParams; buf: ptr DuelBatch;
                          egoW: ptr BlasWork; oppMeans: ptr UncheckedArray[float32];
                          envs: ptr UncheckedArray[DuelEnv]; stds: array[A, float32];
                          soloPol: PpoPolicy; lgCount: int; cfg: TrainCfg) =
  let idx = base + e
  var act, oppAct = default(array[A, float32])
  var lp = 0.0'f32
  for k in 0 ..< A:
    let z = randNorm(envs[e].rng)
    act[k] = egoW.mean[e * A + k] + stds[k] * z
    oppAct[k] = oppMeans[e * A + k]
    lp += -0.5'f32 * z * z - par.p[OffALogStd + k] - HalfLog2Pi
    buf.act[idx * A + k] = act[k]
  buf.logp[idx] = lp; buf.val[idx] = egoW.val[e]
  let sr = stepOneEnv(envs[e], act, oppAct, soloPol, cfg.hitBonusScale, cfg.selfDmgPen)
  buf.rew[idx] = sr.rew
  buf.done[idx] = if sr.done: 1'u8 else: 0'u8
  if sr.done:
    let nextSlot = if (e mod 5) < 3: 0 else: 1
    let asg = assignLeagueOpp(e, lgCount, envs[e].drRng)
    resetDuelEnvLeague(envs[e], envs[e].seed + 131'i32, nextSlot, asg.kind, asg.slot, cfg.useDrSoil)

proc collectRollout*(par, oppPar: ptr DuelParams; buf: ptr DuelBatch;
                     egoW, oppW: ptr BlasWork; envs: ptr UncheckedArray[DuelEnv];
                     soloPol: PpoPolicy; hasSelfOpp: bool) =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  for e in 0 ..< NumEnvs: envs[e].telem = default(RewardTelemetry)
  for step in 0 ..< RolloutSteps:
    let base = step * NumEnvs
    fillStepObs(buf, egoW, oppW, envs, base)
    blasForwardChunk(par, egoW, NumEnvs)
    if hasSelfOpp: blasForwardChunk(oppPar, oppW, NumEnvs)
    for e in `||<`(0, NumEnvs, workload = CpuBound):
      stepRolloutEnv(e, base, par, buf, egoW, oppW, envs, stds, soloPol, hasSelfOpp)

proc collectLeagueRollout*(par: ptr DuelParams; lg: ptr OppLeague; buf: ptr DuelBatch;
                           egoW, oppObsW, oppTmpW: ptr BlasWork;
                           envs: ptr UncheckedArray[DuelEnv];
                           soloPol: PpoPolicy; cfg: TrainCfg) =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  var oppMeans = default(array[NumEnvs * A, float32])
  let oppMeansPtr = cast[ptr UncheckedArray[float32]](addr oppMeans[0])
  for e in 0 ..< NumEnvs: envs[e].telem = default(RewardTelemetry)
  for step in 0 ..< RolloutSteps:
    let base = step * NumEnvs
    fillStepObs(buf, egoW, oppObsW, envs, base)
    blasForwardChunk(par, egoW, NumEnvs)
    for slot in 0 ..< lg.count:
      forwardLeagueSlot(lg, slot, oppObsW, oppTmpW, envs, oppMeansPtr)
    for e in `||<`(0, NumEnvs, workload = CpuBound):
      stepLeagueRolloutEnv(e, base, par, buf, egoW, oppMeansPtr, envs, stds, soloPol, lg.count, cfg)

proc computeGae*(par: ptr DuelParams; buf: ptr DuelBatch;
                 egoW: ptr BlasWork; envs: ptr UncheckedArray[DuelEnv]) =
  for e in 0 ..< NumEnvs:
    let eo = buildDuelObs(envs[e].w, envs[e].egoSlot)
    for j in 0 ..< O: egoW.x[e * O + j] = eo[j]
  blasForwardChunk(par, egoW, NumEnvs)
  for e in 0 ..< NumEnvs:
    var nextV = egoW.val[e]
    var gae = 0.0'f32
    for step in countdown(RolloutSteps - 1, 0):
      let idx = step * NumEnvs + e
      let nt = if buf.done[idx] != 0'u8: 0.0'f32 else: 1.0'f32
      let delta = buf.rew[idx] + Gamma * nextV * nt - buf.val[idx]
      gae = delta + Gamma * GaeLam * nt * gae
      buf.adv[idx] = gae; buf.ret[idx] = gae + buf.val[idx]
      nextV = buf.val[idx]
  var meanA = 0.0; var varA = 0.0
  for i in 0 ..< BatchSize: meanA += float64(buf.adv[i])
  meanA /= float64(BatchSize)
  for i in 0 ..< BatchSize:
    let d = float64(buf.adv[i]) - meanA
    varA += d * d
  let invS = float32(1.0 / (sqrt(varA / float64(BatchSize)) + 1e-8))
  for i in 0 ..< BatchSize: buf.adv[i] = (buf.adv[i] - float32(meanA)) * invS

proc adamRange*(par, grad, m1, m2: ptr DuelParams; lo, hi: int; lr: float32; step: int) =
  var nSq = 0.0
  for i in lo ..< hi: nSq += float64(grad.p[i]) * float64(grad.p[i])
  let gNorm = sqrt(nSq)
  let scale = if gNorm > 0.5: float32(0.5 / gNorm) else: 1.0'f32
  let bc1 = 1.0 - pow(0.9, float64(step))
  let bc2 = 1.0 - pow(0.999, float64(step))
  for i in lo ..< hi:
    let g = grad.p[i] * scale
    m1.p[i] = 0.9'f32 * m1.p[i] + 0.1'f32 * g
    m2.p[i] = 0.999'f32 * m2.p[i] + 0.001'f32 * g * g
    par.p[i] -= float32(float64(lr) * (float64(m1.p[i]) / bc1) / (sqrt(float64(m2.p[i]) / bc2) + 1e-5))

proc ppoSampleHead*(par: ptr DuelParams; act, mean: ptr UncheckedArray[float32];
                    oldLp, adv, retVal, val, invN: float32;
                    stds: array[A, float32];
                    dMean, gLogStd: ptr UncheckedArray[float32];
                    dVal: var float32): float64 =
  var newLp = 0.0'f32
  var ent = 0.0
  for k in 0 ..< A:
    let d = (act[k] - mean[k]) / stds[k]
    newLp += -0.5'f32 * d * d - par.p[OffALogStd + k] - HalfLog2Pi
    ent += float64(par.p[OffALogStd + k]) + 0.5 + float64(HalfLog2Pi)
  let logRatio = float64(newLp - oldLp)
  let ratio = float32(exp(clamp(logRatio, -LogRatioClamp, LogRatioClamp)))
  let cRatio = clamp(float64(ratio), 1.0 - float64(ClipEps), 1.0 + float64(ClipEps))
  let surr1 = float64(ratio) * float64(adv)
  let surr2 = cRatio * float64(adv)
  let unclipped = (adv >= 0.0'f32 and ratio <= 1.0'f32 + ClipEps) or
                  (adv < 0.0'f32 and ratio >= 1.0'f32 - ClipEps)
  let unclamped = logRatio > -LogRatioClamp and logRatio < LogRatioClamp
  let coeff = if unclipped and unclamped: -adv * ratio * invN else: 0.0'f32
  for k in 0 ..< A:
    let invVar = 1.0'f32 / (stds[k] * stds[k])
    let diff = act[k] - mean[k]
    dMean[k] = coeff * diff * invVar
    gLogStd[k] += coeff * (diff * diff * invVar - 1.0'f32) - EntCoef * invN
  dVal = VfCoef * (val - retVal) * invN
  let vDiff = float64(val) - float64(retVal)
  (-min(surr1, surr2) + 0.5 * float64(VfCoef) * vDiff * vDiff - float64(EntCoef) * ent) * float64(invN)

proc ppoChunkGradSized*(par: ptr DuelParams; buf: ptr DuelBatch; work: ptr BlasWork;
                        grad: ptr DuelParams; perm: ptr UncheckedArray[int];
                        startIdx, bs: int; invN: float32; stds: array[A, float32]): float64 =
  for b in 0 ..< bs:
    let idx = perm[startIdx + b]
    for j in 0 ..< O: work.x[b * O + j] = buf.obs[idx * O + j]
  blasForwardChunk(par, work, bs)
  grad[] = default(DuelParams)
  let gLs = cast[ptr UncheckedArray[float32]](addr grad.p[OffALogStd])
  var lossSum = 0.0
  for b in 0 ..< bs:
    let idx = perm[startIdx + b]
    let actP = cast[ptr UncheckedArray[float32]](addr buf.act[idx * A])
    let meanP = cast[ptr UncheckedArray[float32]](addr work.mean[b * A])
    let dMeanP = cast[ptr UncheckedArray[float32]](addr work.dMean[b * A])
    lossSum += ppoSampleHead(par, actP, meanP, buf.logp[idx], buf.adv[idx],
                             buf.ret[idx], work.val[b], invN, stds, dMeanP, gLs, work.dVal[b])
  blasBackwardActor(par, work, grad, bs)
  blasBackwardCritic(par, work, grad, bs)
  lossSum

proc ppoChunkGrad*(par: ptr DuelParams; buf: ptr DuelBatch; work: ptr BlasWork;
                   grad: ptr DuelParams; perm: ptr UncheckedArray[int];
                   startIdx: int; stds: array[A, float32]) =
  discard ppoChunkGradSized(par, buf, work, grad, perm, startIdx, ChunkSize,
                            1.0'f32 / float32(MbSize), stds)

proc sumWorkerGrads*(grad: ptr DuelParams; wGrads: ptr UncheckedArray[DuelParams];
                     activeWorkers: int = GradWorkers) =
  for i in 0 ..< TotalParams:
    var acc = 0.0'f32
    for wi in 0 ..< activeWorkers: acc += wGrads[wi].p[i]
    grad.p[i] = acc

proc ppoMinibatchGrads*(par, grad: ptr DuelParams; buf: ptr DuelBatch;
                        wWorks: ptr UncheckedArray[BlasWork];
                        wGrads: ptr UncheckedArray[DuelParams];
                        permPtr: ptr UncheckedArray[int]; base: int;
                        activeWorkers: int = GradWorkers) =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  for wi in `||<`(0, GradWorkers, workload = CpuBound):
    ppoChunkGrad(par, buf, addr wWorks[wi], addr wGrads[wi], permPtr, base + wi * ChunkSize, stds)
  sumWorkerGrads(grad, wGrads, activeWorkers)

proc ppoMinibatchStep*(par, grad, m1, m2: ptr DuelParams; buf: ptr DuelBatch;
                       wWorks: ptr UncheckedArray[BlasWork]; wGrads: ptr UncheckedArray[DuelParams];
                       perm: var seq[int]; base: int; lr: float32;
                       actorT, criticT: var int; criticOnly: bool) =
  let permPtr = cast[ptr UncheckedArray[int]](addr perm[0])
  ppoMinibatchGrads(par, grad, buf, wWorks, wGrads, permPtr, base, GradWorkers)
  criticT += 1
  adamRange(par, grad, m1, m2, OffCW1, TotalParams, lr * 2.0'f32, criticT)
  if not criticOnly:
    actorT += 1
    adamRange(par, grad, m1, m2, 0, OffCW1, lr, actorT)
    for k in 0 ..< A:
      par.p[OffALogStd + k] = clampF(par.p[OffALogStd + k], -1.8'f32, 0.0'f32)

proc savePpo2Weights*(path: string; par: ptr DuelParams): bool =
  var f: File = default(File)
  if not open(f, path, fmWrite):
    echo "ERROR: failed to open PPO2 checkpoint for write: ", path
    return false
  var hdr = Ppo2Header(magic: Ppo2Magic, obsDim: uint32(O), actDim: uint32(A), hid: uint32(Hid))
  let hdrBytes = sizeof(Ppo2Header)
  let bodyBytes = ActorParams * sizeof(float32)
  let nw1 = f.writeBuffer(addr hdr, hdrBytes)
  let nw2 = f.writeBuffer(addr par.p[0], bodyBytes)
  flushFile(f)
  let writeBad = failed(f) or nw1 != hdrBytes or nw2 != bodyBytes
  f.close()
  if writeBad or failed(f):
    echo "ERROR: failed writing PPO2 checkpoint (", hdrBytes + bodyBytes, " B expected) -> ", path
    return false
  echo "Saved PPO2 competitive duel weights (", hdrBytes + bodyBytes,
       " B, Hid=", Hid, ", O=", O, ", A=", A, ") -> ", path
  result = true

proc paramsToPolicy*(par: ptr DuelParams): PpoPolicy =
  var w = newSeq[float32](ActorParams)
  for i in 0 ..< ActorParams: w[i] = par.p[i]
  PpoPolicy(hid: Hid, obsDim: O, actDim: A, isDuel: true, weights: w, loaded: true)

proc verifyScalarBlasParity*(par: ptr DuelParams; work: ptr BlasWork) =
  let pol = paramsToPolicy(par)
  var obs = default(array[O, float32])
  for j in 0 ..< O:
    obs[j] = float32(sin(float64(j + 1) * 0.7))
    work.x[j] = obs[j]
  blasForwardChunk(par, work, 1)
  let sAct = actDuelGreedy(pol, obs)
  var maxDiff = 0.0'f32
  for k in 0 ..< A:
    let bAct = float32(tanh(float64(work.mean[k])))
    maxDiff = max(maxDiff, abs(sAct[k] - bAct))
  var baseObs = default(array[ObsDim, float32])
  for j in 0 ..< ObsDim: baseObs[j] = obs[j]
  discard actPolicy(pol, baseObs)  # Compile-time Policy concept verification
  echo "Scalar vs OpenBLAS parity check: maxDiff=", maxDiff
  if maxDiff > 1e-4'f32:
    echo "ERROR: scalar/BLAS parity exceeded 1e-4"
    quit(1)

# --- Finite-Difference Gradient & Solo-Preservation Verification (#81, #32) ---

const
  DuelGradProbes*: array[16, int] = [
    OffAW1 + 7, OffAW1 + 50 * O + 22,
    OffAB1 + 5, OffAW2 + 11 * Hid + 3, OffAB2 + 9,
    OffAW3 + 17, OffAW3 + 3 * Hid + 61, OffAB3 + 0, OffAB3 + 3,
    OffALogStd + 0, OffALogStd + 2, OffALogStd + 3,
    OffCW1 + 9, OffCB1 + 4, OffCW2 + 13 * Hid + 7, OffCB3
  ]

proc checkFiniteGrads*(grad: ptr DuelParams): bool =
  for i in 0 ..< TotalParams:
    if not isFiniteF32(grad.p[i]): return false
  true

proc scalarBatchLossAndGrad*(par: ptr DuelParams; buf: ptr DuelBatch;
                             perm: ptr UncheckedArray[int]; startIdx, bs: int;
                             invN: float32; grad: ptr DuelParams; computeGrad: bool): float64 =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  if computeGrad: grad[] = default(DuelParams)
  let gLs = cast[ptr UncheckedArray[float32]](addr grad.p[OffALogStd])
  var ah1, ah2, ch1, ch2 = default(array[Hid, float32])
  var mean, dMean, dummyLs = default(array[A, float32])
  let lsPtr = if computeGrad: gLs else: cast[ptr UncheckedArray[float32]](addr dummyLs[0])
  var lossSum = 0.0
  for b in 0 ..< bs:
    let idx = perm[startIdx + b]
    let xP = cast[ptr UncheckedArray[float32]](addr buf.obs[idx * O])
    let aP = cast[ptr UncheckedArray[float32]](addr buf.act[idx * A])
    scalarForwardActor(par, xP, ah1, ah2, mean)
    let v = scalarForwardCritic(par, xP, ch1, ch2)
    var dv = 0.0'f32
    lossSum += ppoSampleHead(par, aP, cast[ptr UncheckedArray[float32]](addr mean[0]),
                             buf.logp[idx], buf.adv[idx], buf.ret[idx], v, invN, stds,
                             cast[ptr UncheckedArray[float32]](addr dMean[0]), lsPtr, dv)
    if computeGrad: scalarBackwardSample(par, grad, xP, ah1, ah2, ch1, ch2, dMean, dv)
  lossSum

proc evalBlasLossTotal*(par: ptr DuelParams; buf: ptr DuelBatch; work: ptr BlasWork;
                        perm: ptr UncheckedArray[int]; totalBs: int; invN: float32): float64 =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  var dummyLs = default(array[A, float32])
  var lossSum = 0.0
  var off = 0
  while off < totalBs:
    let bs = min(ChunkSize, totalBs - off)
    for b in 0 ..< bs:
      let idx = perm[off + b]
      for j in 0 ..< O: work.x[b * O + j] = buf.obs[idx * O + j]
    blasForwardChunk(par, work, bs)
    for b in 0 ..< bs:
      let idx = perm[off + b]
      let aP = cast[ptr UncheckedArray[float32]](addr buf.act[idx * A])
      let mP = cast[ptr UncheckedArray[float32]](addr work.mean[b * A])
      let dP = cast[ptr UncheckedArray[float32]](addr work.dMean[b * A])
      var dv = 0.0'f32
      lossSum += ppoSampleHead(par, aP, mP, buf.logp[idx], buf.adv[idx], buf.ret[idx],
                               work.val[b], invN, stds, dP,
                               cast[ptr UncheckedArray[float32]](addr dummyLs[0]), dv)
    off += bs
  lossSum

proc fillSyntheticGradBatch*(par: ptr DuelParams; buf: ptr DuelBatch;
                             work: ptr BlasWork; n: int; seed: uint64) =
  var rng = seed
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  var off = 0
  while off < n:
    let bs = min(ChunkSize, n - off)
    for b in 0 ..< bs:
      for j in 0 ..< O:
        let v = randNorm(rng) * 0.5'f32
        buf.obs[(off + b) * O + j] = v
        work.x[b * O + j] = v
    blasForwardChunk(par, work, bs)
    for b in 0 ..< bs:
      let idx = off + b
      var lp = 0.0'f32
      for k in 0 ..< A:
        let z = randNorm(rng) * 0.6'f32
        buf.act[idx * A + k] = work.mean[b * A + k] + stds[k] * z
        lp += -0.5'f32 * z * z - par.p[OffALogStd + k] - HalfLog2Pi
      let shift = if (idx and 3) == 0: (if (idx and 4) == 0: -0.35'f32 else: 0.35'f32)
                  else: clampF(randNorm(rng) * 0.04'f32, -0.08'f32, 0.08'f32)
      buf.logp[idx] = lp + shift
      buf.adv[idx] = randNorm(rng)
      buf.ret[idx] = work.val[b] + randNorm(rng) * 0.8'f32
    off += bs

proc evalLossAt(par, dummyG: ptr DuelParams; buf: ptr DuelBatch; work: ptr BlasWork;
                perm: ptr UncheckedArray[int]; bs: int; invN: float32; useScalar: bool): float64 =
  if useScalar: scalarBatchLossAndGrad(par, buf, perm, 0, bs, invN, dummyG, false)
  else: evalBlasLossTotal(par, buf, work, perm, bs, invN)

proc runFdProbes*(par, anaGrad: ptr DuelParams; buf: ptr DuelBatch; work: ptr BlasWork;
                  perm: ptr UncheckedArray[int]; bs: int; invN: float32;
                  useScalar: bool): tuple[ok: bool, maxErr: float64, worstIdx: int] =
  const Eps = 3e-3'f32
  let pMut = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let gDum = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  pMut[] = par[]
  var ok = checkFiniteGrads(anaGrad)
  var maxErr = 0.0; var worstIdx = -1
  for pi in 0 ..< DuelGradProbes.len:
    let k = DuelGradProbes[pi]
    let orig = pMut.p[k]
    pMut.p[k] = orig + Eps
    let lp = evalLossAt(pMut, gDum, buf, work, perm, bs, invN, useScalar)
    pMut.p[k] = orig - Eps
    let lm = evalLossAt(pMut, gDum, buf, work, perm, bs, invN, useScalar)
    pMut.p[k] = orig
    let numG = (lp - lm) / (2.0 * float64(Eps))
    let anaG = float64(anaGrad.p[k])
    let err = abs(numG - anaG)
    if err > maxErr: maxErr = err; worstIdx = k
    if not isFiniteF64(numG) or err > 2e-4 + 2e-2 * max(abs(numG), abs(anaG)): ok = false
  dealloc(gDum); dealloc(pMut)
  (ok, maxErr, worstIdx)

proc setClampSample(buf: ptr DuelBatch; work: ptr BlasWork; par: ptr DuelParams;
                    idx: int; logShift, adv: float32) =
  for j in 0 ..< O:
    buf.obs[idx * O + j] = float32(sin(float64(j + 1 + idx * 3) * 0.41)) * 0.4'f32
    work.x[j] = buf.obs[idx * O + j]
  blasForwardChunk(par, work, 1)
  var lp = 0.0'f32
  for k in 0 ..< A:
    let s = float32(exp(float64(par.p[OffALogStd + k])))
    let z = 0.35'f32 * float32(if (k and 1) == 0: 1 else: -1)
    buf.act[idx * A + k] = work.mean[k] + s * z
    lp += -0.5'f32 * z * z - par.p[OffALogStd + k] - HalfLog2Pi
  buf.logp[idx] = lp - logShift
  buf.adv[idx] = adv
  buf.ret[idx] = work.val[0] + 0.5'f32

proc verifyClampGradBehavior*(par: ptr DuelParams; work: ptr BlasWork): tuple[ok: bool, maxErr: float64] =
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let gBlas = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let gScal = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  var perm = [0, 1, 2, 3]
  let permPtr = cast[ptr UncheckedArray[int]](addr perm[0])
  setClampSample(buf, work, par, 0, 5.5'f32, -1.2'f32)   # logRatio > +4 with adv < 0
  setClampSample(buf, work, par, 1, -5.5'f32, 1.2'f32)   # logRatio < -4 with adv > 0
  setClampSample(buf, work, par, 2, 0.40'f32, 1.1'f32)   # PPO clipped upper
  setClampSample(buf, work, par, 3, -0.40'f32, -1.1'f32) # PPO clipped lower
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  discard ppoChunkGradSized(par, buf, work, gBlas, permPtr, 0, 4, 0.25'f32, stds)
  discard scalarBatchLossAndGrad(par, buf, permPtr, 0, 4, 0.25'f32, gScal, true)
  var maxErr = 0.0
  for i in 0 ..< OffALogStd:
    maxErr = max(maxErr, max(abs(float64(gBlas.p[i])), abs(float64(gScal.p[i]))))
  for k in 0 ..< A:
    let expLs = -float64(EntCoef)
    maxErr = max(maxErr, max(abs(float64(gBlas.p[OffALogStd + k]) - expLs),
                             abs(float64(gScal.p[OffALogStd + k]) - expLs)))
  let fd = runFdProbes(par, gBlas, buf, work, permPtr, 4, 0.25'f32, false)
  let ok = checkFiniteGrads(gBlas) and checkFiniteGrads(gScal) and maxErr < 1e-6 and fd.ok
  dealloc(gScal); dealloc(gBlas); dealloc(buf)
  (ok, max(maxErr, fd.maxErr))

proc compareGradArrays(a, b: ptr DuelParams): tuple[maxErr: float64, worstIdx: int] =
  var maxErr = 0.0; var worstIdx = 0
  for i in 0 ..< TotalParams:
    let d = abs(float64(a.p[i]) - float64(b.p[i]))
    if d > maxErr: maxErr = d; worstIdx = i
  (maxErr, worstIdx)

proc verifyDuelGradients*(par: ptr DuelParams; corruptIdx: int = -1;
                          activeWorkers: int = GradWorkers): GradCheckResult =
  const FdSmall = 16
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let wWorks = cast[ptr UncheckedArray[BlasWork]](alloc0(sizeof(BlasWork) * GradWorkers))
  let wGrads = cast[ptr UncheckedArray[DuelParams]](alloc0(sizeof(DuelParams) * GradWorkers))
  let gBlas = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let gScal = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  var perm = newSeq[int](MbSize)
  for i in 0 ..< MbSize: perm[i] = i
  let permPtr = cast[ptr UncheckedArray[int]](addr perm[0])
  fillSyntheticGradBatch(par, buf, addr wWorks[0], MbSize, 0xCAFEBABE12345678'u64)
  discard scalarBatchLossAndGrad(par, buf, permPtr, 0, FdSmall, 1.0'f32 / float32(FdSmall), gScal, true)
  if corruptIdx >= 0 and corruptIdx < TotalParams: gScal.p[corruptIdx] += 0.25'f32
  let sFd = runFdProbes(par, gScal, buf, addr wWorks[0], permPtr, FdSmall, 1.0'f32 / float32(FdSmall), true)
  ppoMinibatchGrads(par, gBlas, buf, wWorks, wGrads, permPtr, 0, activeWorkers)
  if corruptIdx >= 0 and corruptIdx < TotalParams: gBlas.p[corruptIdx] += 0.25'f32
  discard scalarBatchLossAndGrad(par, buf, permPtr, 0, MbSize, 1.0'f32 / float32(MbSize), gScal, true)
  let parCmp = compareGradArrays(gBlas, gScal)
  let bFd = runFdProbes(par, gBlas, buf, addr wWorks[0], permPtr, MbSize, 1.0'f32 / float32(MbSize), false)
  let cl = verifyClampGradBehavior(par, addr wWorks[0])
  let finOk = checkFiniteGrads(gBlas) and checkFiniteGrads(gScal)
  let parityOk = parCmp.maxErr < 1e-3
  result = GradCheckResult(
    ok: finOk and sFd.ok and parityOk and bFd.ok and cl.ok,
    finiteOk: finOk, scalarFdOk: sFd.ok, blasParityOk: parityOk, blasFdOk: bFd.ok, clampOk: cl.ok,
    maxScalarFdErr: sFd.maxErr, maxBlasParityErr: parCmp.maxErr, maxBlasFdErr: bFd.maxErr,
    maxClampErr: cl.maxErr, worstIdx: parCmp.worstIdx
  )
  dealloc(gScal); dealloc(gBlas); dealloc(wGrads); dealloc(wWorks); dealloc(buf)

proc soloCriticScalar*(solo: PpoPolicy; obs: array[ObsDim, float32]): float32 =
  let sh = solo.hid; let so = ObsDim
  let sCW1 = sh * so + sh + sh * sh + sh + 2 * sh + 4
  let sCB1 = sCW1 + sh * so; let sCW2 = sCB1 + sh
  let sCB2 = sCW2 + sh * sh; let sCW3 = sCB2 + sh; let sCB3 = sCW3 + sh
  var h1, h2 = default(array[CoreHid, float32])
  for i in 0 ..< sh:
    var acc = solo.weights[sCB1 + i]
    for j in 0 ..< so: acc += solo.weights[sCW1 + i * so + j] * obs[j]
    h1[i] = float32(tanh(float64(acc)))
  for i in 0 ..< sh:
    var acc = solo.weights[sCB2 + i]
    for j in 0 ..< sh: acc += solo.weights[sCW2 + i * sh + j] * h1[j]
    h2[i] = float32(tanh(float64(acc)))
  var v = solo.weights[sCB3]
  for i in 0 ..< sh: v += solo.weights[sCW3 + i] * h2[i]
  v

proc verifySoloPreservation*(solo: PpoPolicy; par: ptr DuelParams;
                             work: ptr BlasWork; extraNonzero: bool): tuple[ok: bool, maxActErr: float32, maxCritErr: float32] =
  let pol = paramsToPolicy(par)
  var maxAct = 0.0'f32; var maxCrit = 0.0'f32; var ok = true
  for sample in 0 ..< 8:
    var baseObs = default(array[ObsDim, float32])
    var duelObs = default(array[O, float32])
    for j in 0 ..< ObsDim:
      baseObs[j] = float32(sin(float64((sample + 1) * (j + 2)) * 0.37)) * 0.85'f32
      duelObs[j] = baseObs[j]
    for j in ObsDim ..< O:
      duelObs[j] = if extraNonzero: float32(cos(float64((sample + 3) * (j + 1)) * 0.61)) * 0.95'f32 else: 0.0'f32
    for j in 0 ..< O: work.x[j] = duelObs[j]
    blasForwardChunk(par, work, 1)
    let soloA = actGreedy(solo, baseObs)
    let duelA = actDuelGreedy(pol, duelObs)
    let soloV = soloCriticScalar(solo, baseObs)
    for k in 0 ..< 2:
      if not isFiniteF32(duelA[k]): ok = false
      maxAct = max(maxAct, abs(duelA[k] - soloA[k]))
    for k in 2 ..< A:
      if not isFiniteF32(duelA[k]): ok = false
    if not isFiniteF32(work.val[0]): ok = false
    maxCrit = max(maxCrit, abs(work.val[0] - soloV))
  if maxAct > 1e-5'f32 or maxCrit > 1e-4'f32: ok = false
  (ok, maxAct, maxCrit)

# --- Paired-Seed, Firing-Opponent & Shell-Obs Diagnostics (#72, #76, #86) ---

proc pairedEvalSeed*(matchIdx: int): tuple[ego: int, terrainSeed: int32] {.inline.} =
  (matchIdx and 1, int32((matchIdx shr 1) * 17 + 3))

proc decideScriptedFireSolo*(soloPol: PpoPolicy; bot: ScriptedBotPolicy;
                             w: ClientWorld; slot: int; useBot: bool = false): NetInput =
  let me = w.tanks[slot]; let rv = w.tanks[1 - slot]
  let obs = buildObsForTank(w, slot)
  let a2 = if (not useBot) and soloPol.loaded: actPolicy(soloPol, obs) else: actPolicy(bot, obs)
  let dx = rv.pos.x - me.pos.x; let dz = rv.pos.z - me.pos.z
  let aimYaw = Radians(float32(arctan2(float64(-dz), float64(dx))))
  let distSq = dx * dx + dz * dz
  let fire = w.fireCd[slot] <= 0'i32 and distSq < 35.0'f32 * 35.0'f32 and distSq > 6.0'f32 * 6.0'f32
  packInput(a2[0], a2[1], aimYaw, fire, false, false)

proc tallyMatchImpacts(q: AudioQueue; w: ClientWorld; ego: int; st: var EvalStats) =
  let rv = 1 - ego
  for i in 0 ..< q.len:
    let ev = q.events[i]
    if ev.kind == evHeImpact:
      let dToRv = float32(sqrt(float64(lenSq(ev.hitPos - w.tanks[rv].pos))))
      let dToEgo = float32(sqrt(float64(lenSq(ev.hitPos - w.tanks[ego].pos))))
      if int(ev.sourceId) == ego:
        if dToRv < 6.5'f32: st.egoNearImpacts += 1
        if dToEgo < 4.5'f32: st.egoSelfHits += 1
      else:
        if dToEgo < 6.5'f32: st.rvNearImpacts += 1
        if dToRv < 4.5'f32: st.rvSelfHits += 1

proc pickRvEvalInput(rvPol: PpoPolicy; bot: ScriptedBotPolicy; w: ClientWorld;
                     rv, rvFireMode: int): NetInput {.inline.} =
  if rvFireMode == 1: decideScriptedFireSolo(rvPol, bot, w, rv, false)
  elif rvFireMode == 2: decideScriptedFireSolo(rvPol, bot, w, rv, true)
  else: decideDuelInput(rvPol, bot, w, rv)

proc evalSingleMatch(egoPol, rvPol: PpoPolicy; bot: ScriptedBotPolicy;
                     w, prev: var ClientWorld; q: var AudioQueue;
                     ego: int; terrainSeed: int32; rvFireMode: int;
                     sp: SoilParams; st: var EvalStats): int =
  let rv = 1 - ego
  initClientWorld(w, terrainSeed); w.soilParams = sp; copyWorld(prev, w); q.len = 0
  for _ in 0 ..< 2400:
    let inpEgo = decideDuelInput(egoPol, bot, w, ego)
    let inpRv = pickRvEvalInput(rvPol, bot, w, rv, rvFireMode)
    if (inpEgo.flags and 1'u8) != 0'u8 and w.fireCd[ego] <= 0'i32: st.egoShots += 1
    if (inpRv.flags and 1'u8) != 0'u8 and w.fireCd[rv] <= 0'i32: st.rvShots += 1
    advanceBackend(w, prev, (if ego == 0: inpEgo else: inpRv), (if ego == 1: inpEgo else: inpRv), q)
    tallyMatchImpacts(q, w, ego, st); q.len = 0
    if w.winner >= 0'i8: break
  st.egoGatesSum += int(w.gateIdx[ego]); st.rvGatesSum += int(w.gateIdx[rv])
  if w.gateIdx[ego] >= int32(TotalGates): st.egoClears += 1
  if w.gateIdx[rv] >= int32(TotalGates): st.rvClears += 1
  if w.finishFrame[0] > 0'i32 and w.finishFrame[0] == w.finishFrame[1]: st.sameFrameFinishes += 1
  if w.winner == int8(ego):
    st.termWinnerEgo += 1; st.finishWins += 1; return 1
  elif w.winner == int8(rv):
    st.termWinnerRv += 1; st.losses += 1; return 0
  st.termTimeout += 1
  if w.gateIdx[ego] > w.gateIdx[rv]: st.timeoutWins += 1; return 1
  elif w.gateIdx[ego] < w.gateIdx[rv]: st.losses += 1; return 0
  st.draws += 1; 0

proc evalDuelDetailed*(egoPol, rvPol: PpoPolicy; bot: ScriptedBotPolicy;
                       seeds: int; rvFireMode: int = 0;
                       sp: SoilParams = DefaultSoilParams;
                       seedOffset: int = 0): EvalStats =
  result = default(EvalStats)
  result.matches = seeds
  let w = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  let prev = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var q = default(AudioQueue)
  var pairWins = 0
  for s in 0 ..< seeds:
    let ps = pairedEvalSeed(s + seedOffset)
    let won = evalSingleMatch(egoPol, rvPol, bot, w[], prev[], q, ps.ego, ps.terrainSeed, rvFireMode, sp, result)
    if won != 0:
      result.wins += 1
      if ps.ego == 0: result.p0Wins += 1 else: result.p1Wins += 1
    pairWins += won
    if (s and 1) == 1:
      if pairWins == 1: result.pairOneOne += 1
      elif pairWins == 2: result.pairTwoZero += 1
      else: result.pairZeroZero += 1
      pairWins = 0
  dealloc(prev); dealloc(w)

proc evalHeadToHead*(duelPol, soloPol: PpoPolicy; bot: ScriptedBotPolicy;
                     seeds: int; strict: bool): tuple[winPct, clearPct: int] =
  ## Paired-seed evaluation: each terrain seed is played from both P0 and P1
  ## so spawn-lane asymmetry cancels exactly on decided pairs (draws reduce both).
  let st = evalDuelDetailed(duelPol, soloPol, bot, seeds, 0)
  let pct = (st.wins * 100) div seeds
  let cpct = (st.egoClears * 100) div seeds
  echo "HEAD-TO-HEAD (", seeds, " paired matches, P0+P1): Hid=256 Duel vs Solo Hid=48 => ",
       "wins=", st.wins, "/", seeds, " (", pct, "%, P0=", st.p0Wins, " P1=", st.p1Wins, ") | 18/18 clears=",
       st.egoClears, "/", seeds, " | avgGates=", float32(st.egoGatesSum) / float32(seeds),
       " vs ", float32(st.rvGatesSum) / float32(seeds), " | HE shots=", st.egoShots
  if strict and (pct < 65 or cpct < 30):
    echo "ERROR: self-play policy below acceptance threshold (>=65% win rate, >=30% 18/18 clears)"
    quit(1)
  (pct, cpct)

proc inspectHostileShells(w: ClientWorld; ego: int;
                          st: var ShellObsStats): tuple[count, bestIdx: int] =
  let me = w.tanks[ego]
  let invQ = Quat(x: -me.q.x, y: -me.q.y, z: -me.q.z, w: me.q.w)
  var cnt = 0; var bestIdx = -1; var bestD2 = 1e9'f32
  for s in 0 ..< MaxShells:
    if w.shells[s].active != 0'u8 and int(w.shells[s].owner) != ego:
      cnt += 1
      let sp = rotVec(invQ, w.shells[s].pos - me.pos)
      let d2 = sp.x * sp.x + sp.z * sp.z
      if d2 < 6.5'f32 * 6.5'f32: st.shellsWithinBlast += 1
      let spd = sqrt(float64(lenSq(w.shells[s].vel)))
      st.sumShellSpeed += spd; st.speedSamples += 1
      if spd > st.maxShellSpeed: st.maxShellSpeed = spd
      if d2 < bestD2: bestD2 = d2; bestIdx = s
  (cnt, bestIdx)

proc updateShellDelta(st: var ShellObsStats; prevIdx, curIdx: int;
                      prevX, prevZ, curX, curZ: float32) =
  let d = max(abs(curX - prevX), abs(curZ - prevZ))
  if prevIdx < 0 and curIdx >= 0:
    st.appearCount += 1; st.maxDeltaAppear = max(st.maxDeltaAppear, d)
  elif prevIdx >= 0 and curIdx < 0:
    st.disappearCount += 1; st.maxDeltaDisappear = max(st.maxDeltaDisappear, d)
  elif prevIdx >= 0 and curIdx >= 0:
    st.activeStepPairs += 1; st.sumDeltaActive += float64(d)
    if prevIdx != curIdx:
      st.switchCount += 1; st.maxDeltaSwitch = max(st.maxDeltaSwitch, d)
    else:
      st.maxDeltaCont = max(st.maxDeltaCont, d)

proc probeShellObsMatches*(egoPol, rvPol: PpoPolicy; bot: ScriptedBotPolicy;
                           seeds: int; rvFireMode: int = 0): ShellObsStats =
  result = default(ShellObsStats)
  let w = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  let prev = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var q = default(AudioQueue)
  for s in 0 ..< seeds:
    let ps = pairedEvalSeed(s); let ego = ps.ego; let rv = 1 - ego
    initClientWorld(w[], ps.terrainSeed); copyWorld(prev[], w[]); q.len = 0
    var prevIdx = -1; var prevX = 0.0'f32; var prevZ = 0.0'f32
    for step in 0 ..< 2400:
      let obs = buildDuelObs(w[], ego)
      let info = inspectHostileShells(w[], ego, result)
      result.totalFrames += 1
      if info.count == 0: result.frames0Shell += 1
      elif info.count == 1: result.frames1Shell += 1
      else: result.frames2PlusShell += 1
      if step > 0:
        updateShellDelta(result, prevIdx, info.bestIdx, prevX, prevZ, obs[ObsDim + 4], obs[ObsDim + 5])
      prevIdx = info.bestIdx; prevX = obs[ObsDim + 4]; prevZ = obs[ObsDim + 5]
      let inpEgo = decideDuelInput(egoPol, bot, w[], ego)
      let inpRv = pickRvEvalInput(rvPol, bot, w[], rv, rvFireMode)
      advanceBackend(w[], prev[], (if ego == 0: inpEgo else: inpRv), (if ego == 1: inpEgo else: inpRv), q)
      for i in 0 ..< q.len:
        let ev = q.events[i]
        if ev.kind == evHeImpact and int(ev.sourceId) != ego and lenSq(ev.hitPos - w.tanks[ego].pos) < 6.5'f32 * 6.5'f32:
          result.directImpactsNearEgo += 1
      q.len = 0
      if w.winner >= 0'i8: break
  dealloc(prev); dealloc(w)

proc shufflePerm*(perm: var seq[int]; rng: var uint64) =
  for i in countdown(perm.len - 1, 1):
    let j = int(nextU32(rng) mod uint32(i + 1))
    let tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp

proc hasCliFlag(flag: string): bool =
  for i in 1 .. paramCount():
    if paramStr(i) == flag: return true
  false

proc cliArgVal(prefix, fallback: string): string =
  for i in 1 .. paramCount():
    let s = paramStr(i)
    if s.startsWith(prefix):
      return s[prefix.len ..< s.len]
  fallback

proc parseTrainCfgCli(): TrainCfg =
  result = defaultTrainCfg()
  result.outPath = cliArgVal("--out:", result.outPath)
  result.initFromPath = cliArgVal("--init-from:", "")
  try:
    let uStr = cliArgVal("--updates:", "")
    if uStr.len > 0: result.maxUpdates = parseInt(uStr)
    let wStr = cliArgVal("--warmup:", "")
    if wStr.len > 0: result.warmupUpdates = parseInt(wStr)
    let lStr = cliArgVal("--lr-scale:", "")
    if lStr.len > 0: result.lrScale = float32(parseFloat(lStr))
    let fStr = cliArgVal("--fire-bias:", "")
    if fStr.len > 0: result.initFireBias = float32(parseFloat(fStr))
    let hStr = cliArgVal("--hit-bonus:", "")
    if hStr.len > 0: result.hitBonusScale = float32(parseFloat(hStr))
    let sStr = cliArgVal("--self-pen:", "")
    if sStr.len > 0: result.selfDmgPen = float32(parseFloat(sStr))
  except ErrorCode:
    echo "ERROR: invalid numeric CLI flag for train_selfplay"
    quit(1)
  if hasCliFlag("--no-dr-soil"): result.useDrSoil = false
  if hasCliFlag("--no-league"): result.useLeague = false
  if hasCliFlag("--no-strict"): result.strictGate = false

proc printRolloutTelemetry*(upd, oppVer, oppUpds: int; t: RewardTelemetry) =
  let invN = if t.steps > 0: 1.0 / float64(t.steps) else: 0.0
  echo "  [telem upd=", upd, "] steps=", t.steps, " eps=", t.episodes,
       " meanRew=", t.sumScaledRew * invN,
       " | raw(prog=", t.sumProg, " gate=", t.sumGate, " rvGate=", t.sumRvGate,
       " heHit=", t.sumHeHit, " selfDmg=", t.sumSelfDmg, " belly=", t.sumBelly,
       " flip=", t.sumFlip, " stall=", t.sumStall, " win=", t.sumWin, " loss=", t.sumLoss, ")"
  echo "  [counts upd=", upd, "] gates=", t.nGates, " rvGates=", t.nRvGates,
       " ownImp=", t.nOwnImpacts, " heHits=", t.nHeHits, " selfDmg=", t.nSelfDmg, " bellySteps=", t.nBellySteps,
       " | terms(win=", t.termWin, " loss=", t.termLoss, " flip=", t.termFlip,
       " stall=", t.termStall, " time=", t.termTimeLimit,
       ") | opp(ver=", oppVer, " upds=", oppUpds, " envsSolo=", t.envVsSolo,
       " envsSelf=", t.envVsSelf, " soloSteps=", t.vsSoloSteps, " selfSteps=", t.vsSelfSteps, ")"

proc evalLeagueCheckpoint(pol, soloPol: PpoPolicy; bot: ScriptedBotPolicy): tuple[score, defWin, defClr, fireWin, fireClr, balWin, balClr: int; gateOk: bool] =
  const Seeds = 24
  const HeldOutOff = 500
  let sDef = evalDuelDetailed(pol, soloPol, bot, Seeds, 0, DefaultSoilParams, HeldOutOff)
  let sFire = evalDuelDetailed(pol, soloPol, bot, Seeds, 1, DefaultSoilParams, HeldOutOff)
  let sBal = evalDuelDetailed(pol, soloPol, bot, Seeds, 1, BalancedSoilParams, HeldOutOff)
  let sBalNf = evalDuelDetailed(pol, soloPol, bot, Seeds, 0, BalancedSoilParams, HeldOutOff)
  let dw = (sDef.wins * 100) div Seeds; let dc = (sDef.egoClears * 100) div Seeds
  let fw = (sFire.wins * 100) div Seeds; let fc = (sFire.egoClears * 100) div Seeds
  let bw = (sBal.wins * 100) div Seeds; let bc = (sBal.egoClears * 100) div Seeds
  let bnw = (sBalNf.wins * 100) div Seeds; let bnc = (sBalNf.egoClears * 100) div Seeds
  let gateOk = dw >= 65 and dc >= 30 and sDef.egoShots >= 20 and sBal.egoShots >= 20
  let fireBonus = if sDef.egoShots >= 20 and sBal.egoShots >= 20: 400 else: 0
  let gateBonus = if gateOk: 2000 else: 0
  let sc = gateBonus + fireBonus + dw * 2 + dc * 2 + fw * 2 + fc * 2 + bw * 2 + bc * 2 + bnw + bnc
  echo "  [HELD-OUT] defNF=", dw, "%/", dc, "% (sh=", sDef.egoShots, ") | defFire=", fw, "%/", fc,
       "% (self=", sFire.egoSelfHits, "/", sFire.egoShots, ") | balNF=", bnw, "%/", bnc,
       "% | balFire=", bw, "%/", bc, "% (self=", sBal.egoSelfHits, "/", sBal.egoShots,
       ") | gate=", gateOk, " score=", sc
  (sc, dw, dc, fw, fc, bw, bc, gateOk)

proc activateLeagueEnvs(envs: ptr UncheckedArray[DuelEnv]; lgCount: int) =
  for e in 0 ..< NumEnvs:
    if (e and 7) >= 5 and lgCount > 0:
      envs[e].oppKind = okLeague
      envs[e].vsSelf = true
      envs[e].leagueSlot = e mod lgCount

proc runTrainingLoop*(par, bestPar, oppPar, grad, m1, m2: ptr DuelParams;
                      buf: ptr DuelBatch; wWorks: ptr UncheckedArray[BlasWork];
                      wGrads: ptr UncheckedArray[DuelParams]; envs: ptr UncheckedArray[DuelEnv];
                      soloPol: PpoPolicy; bot: ScriptedBotPolicy; rng: var uint64;
                      maxUpdates: int = PpoUpdates; logEvery: int = 25) =
  let t0 = getMonoTime().ticks
  var actorT = 0; var criticT = 0; var bestScore = -1; var bestWinPct = 0
  var hasSelfOpp = false; var oppVer = 0; var oppUpds = 0
  var perm = newSeq[int](BatchSize)
  for i in 0 ..< BatchSize: perm[i] = i
  for upd in 1 .. maxUpdates:
    collectRollout(par, oppPar, buf, addr wWorks[0], addr wWorks[1], envs, soloPol, hasSelfOpp)
    computeGae(par, buf, addr wWorks[0], envs)
    let criticOnly = upd <= CriticWarmup
    let lr = BaseLr * float32(1.0 - 0.80 * float64(upd) / float64(maxUpdates))
    for _ in 0 ..< PpoEpochs:
      shufflePerm(perm, rng)
      for mb in 0 ..< NumMinibatches:
        ppoMinibatchStep(par, grad, m1, m2, buf, wWorks, wGrads, perm, mb * MbSize, lr, actorT, criticT, criticOnly)
    if upd mod logEvery == 0 or upd == maxUpdates:
      let telem = reduceRolloutTelemetry(envs, NumEnvs)
      echo "--- Update ", upd, "/", maxUpdates, " (meanRew=", telem.sumScaledRew / float64(BatchSize), ") ---"
      printRolloutTelemetry(upd, oppVer, oppUpds, telem)
      let res = evalHeadToHead(paramsToPolicy(par), soloPol, bot, 40, false)
      let score = res.winPct * 2 + res.clearPct
      if score >= bestScore:
        bestScore = score; bestWinPct = res.winPct; bestPar[] = par[]
      if upd >= 50 and bestWinPct >= 60:
        hasSelfOpp = true; oppPar[] = bestPar[]; oppVer = upd; oppUpds += 1
  echo "Training complete in ", float64(getMonoTime().ticks - t0) / 1e9,
       " s (", maxUpdates * BatchSize, " competitive 2-tank steps)"

proc runLeagueTrainingLoop*(par, bestPar, grad, m1, m2: ptr DuelParams;
                            lg: ptr OppLeague; buf: ptr DuelBatch;
                            wWorks: ptr UncheckedArray[BlasWork];
                            wGrads: ptr UncheckedArray[DuelParams];
                            envs: ptr UncheckedArray[DuelEnv];
                            soloPol: PpoPolicy; bot: ScriptedBotPolicy;
                            rng: var uint64; cfg: TrainCfg; logEvery: int = 15) =
  let t0 = getMonoTime().ticks
  var actorT = 0; var criticT = 0
  let initCk = evalLeagueCheckpoint(paramsToPolicy(par), soloPol, bot)
  var bestScore = initCk.score
  var oppVer = 0; var oppUpds = lg.count
  var perm = newSeq[int](BatchSize)
  for i in 0 ..< BatchSize: perm[i] = i
  for upd in 1 .. cfg.maxUpdates:
    collectLeagueRollout(par, lg, buf, addr wWorks[0], addr wWorks[1], addr wWorks[2], envs, soloPol, cfg)
    computeGae(par, buf, addr wWorks[0], envs)
    let criticOnly = upd <= cfg.warmupUpdates
    let lr = BaseLr * cfg.lrScale * float32(1.0 - 0.85 * float64(upd) / float64(cfg.maxUpdates))
    for _ in 0 ..< PpoEpochs:
      shufflePerm(perm, rng)
      for mb in 0 ..< NumMinibatches:
        ppoMinibatchStep(par, grad, m1, m2, buf, wWorks, wGrads, perm, mb * MbSize, lr, actorT, criticT, criticOnly)
    if upd mod logEvery == 0 or upd == cfg.maxUpdates:
      let telem = reduceRolloutTelemetry(envs, NumEnvs)
      echo "--- League Update ", upd, "/", cfg.maxUpdates, " (lr=", lr, ", league=", lg.count, "/", LeagueSlots, ") ---"
      printRolloutTelemetry(upd, oppVer, oppUpds, telem)
      let ck = evalLeagueCheckpoint(paramsToPolicy(par), soloPol, bot)
      if ck.score >= bestScore:
        bestScore = ck.score; bestPar[] = par[]
        if upd >= 15 and (ck.gateOk or ck.defWin >= 55):
          let wasEmpty = lg.count == 0
          pushLeagueSnapshot(lg, bestPar)
          oppVer = upd; oppUpds += 1
          if wasEmpty: activateLeagueEnvs(envs, lg.count)
  echo "League training complete in ", float64(getMonoTime().ticks - t0) / 1e9,
       " s (", cfg.maxUpdates * BatchSize, " competitive 2-tank steps, bestScore=", bestScore, ")"

proc printEvalSummary(label: string; st: EvalStats) =
  let pct = (st.wins * 100) div st.matches
  let cpct = (st.egoClears * 100) div st.matches
  echo "[DIAG ", label, "] wins=", st.wins, "/", st.matches, " (", pct, "%, P0=", st.p0Wins,
       " P1=", st.p1Wins, ") losses=", st.losses, " draws=", st.draws,
       " | clears=", st.egoClears, "/", st.matches, " (", cpct, "%) rvClears=", st.rvClears,
       " | avgGates=", float32(st.egoGatesSum) / float32(st.matches), " vs ",
       float32(st.rvGatesSum) / float32(st.matches)
  echo "  shots(ego=", st.egoShots, " rv=", st.rvShots, ") nearImpacts(egoOnRv=", st.egoNearImpacts,
       " rvOnEgo=", st.rvNearImpacts, " egoSelf=", st.egoSelfHits, " rvSelf=", st.rvSelfHits,
       ") | pairs(1-1=", st.pairOneOne, " 2-0=", st.pairTwoZero, " 0-0=", st.pairZeroZero,
       ") | winType(finish=", st.finishWins, " timeout=", st.timeoutWins,
       " sameFrame=", st.sameFrameFinishes, ")"

proc printShellSummary(label: string; s: ShellObsStats) =
  let f = float64(max(1, s.totalFrames))
  echo "[DIAG SHELL ", label, "] frames=", s.totalFrames,
       " (0sh=", s.frames0Shell, "/", 100.0 * float64(s.frames0Shell) / f,
       "% 1sh=", s.frames1Shell, "/", 100.0 * float64(s.frames1Shell) / f,
       "% 2+sh=", s.frames2PlusShell, "/", 100.0 * float64(s.frames2PlusShell) / f, "%)"
  echo "  transitions(appear=", s.appearCount, " disappear=", s.disappearCount,
       " multiSwitch=", s.switchCount, ") maxDelta(cont=", s.maxDeltaCont,
       " appear=", s.maxDeltaAppear, " disappear=", s.maxDeltaDisappear,
       " switch=", s.maxDeltaSwitch, ") | blastNearFrames=", s.shellsWithinBlast,
       " impactsNearEgo=", s.directImpactsNearEgo,
       " meanSpd=", (if s.speedSamples > 0: s.sumShellSpeed / float64(s.speedSamples) else: 0.0),
       " maxSpd=", s.maxShellSpeed

proc runGradCheckCli(soloPol: PpoPolicy) =
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let work = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  let gc = verifyDuelGradients(par)
  echo "[GRAD-CHECK] ok=", gc.ok, " finite=", gc.finiteOk, " scalarFd=", gc.scalarFdOk,
       " (maxErr=", gc.maxScalarFdErr, ") blasParity=", gc.blasParityOk,
       " (maxErr=", gc.maxBlasParityErr, ") blasFd=", gc.blasFdOk,
       " (maxErr=", gc.maxBlasFdErr, ") clamp=", gc.clampOk, " (maxErr=", gc.maxClampErr, ")"
  let sp0 = verifySoloPreservation(soloPol, par, work, false)
  let sp1 = verifySoloPreservation(soloPol, par, work, true)
  echo "[SOLO-PRESERVE] zeroExtra ok=", sp0.ok, " actErr=", sp0.maxActErr, " critErr=", sp0.maxCritErr,
       " | nonzeroExtra ok=", sp1.ok, " actErr=", sp1.maxActErr, " critErr=", sp1.maxCritErr
  dealloc(work); dealloc(par)
  if not gc.ok or not sp0.ok or not sp1.ok: quit(1)

proc runTrainedRolloutProbe(soloPol, duelPol: PpoPolicy) =
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let w0 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let w1 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let envs = cast[ptr UncheckedArray[DuelEnv]](alloc0(sizeof(DuelEnv) * NumEnvs))
  for i in 0 ..< ActorParams: par.p[i] = duelPol.weights[i]
  par.p[OffALogStd + 0] = -1.2'f32; par.p[OffALogStd + 1] = -1.2'f32
  par.p[OffALogStd + 2] = -0.8'f32; par.p[OffALogStd + 3] = -0.8'f32
  for e in 0 ..< NumEnvs:
    envs[e].rng = 0x5E1F91A7'u64 xor (uint64(e + 1) * 0x9E3779B97F4A7C15'u64)
    resetDuelEnv(envs[e], int32(e * 31 + 1), (if (e mod 5) < 3: 0 else: 1), false)
  for r in 0 ..< 4:
    collectRollout(par, par, buf, w0, w1, envs, soloPol, r >= 1)
    let tr = reduceRolloutTelemetry(envs, NumEnvs)
    printRolloutTelemetry(100 + r, (if r >= 1: 50 else: 0), (if r >= 1: 1 else: 0), tr)
  dealloc(envs); dealloc(w1); dealloc(w0); dealloc(buf); dealloc(par)

proc runRolloutDiagProbe(soloPol, duelPol: PpoPolicy; bot: ScriptedBotPolicy) =
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let oppPar = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let w0 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let w1 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let envs = cast[ptr UncheckedArray[DuelEnv]](alloc0(sizeof(DuelEnv) * NumEnvs))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng); oppPar[] = par[]
  printEvalSummary("VS_INIT_DUEL_UPD0", evalDuelDetailed(duelPol, paramsToPolicy(par), bot, 100, 0))
  for e in 0 ..< NumEnvs:
    envs[e].rng = rng xor (uint64(e + 1) * 0x9E3779B97F4A7C15'u64)
    resetDuelEnv(envs[e], int32(e * 31 + 1), (if (e mod 5) < 3: 0 else: 1), false)
  collectRollout(par, oppPar, buf, w0, w1, envs, soloPol, false)
  printRolloutTelemetry(0, 0, 0, reduceRolloutTelemetry(envs, NumEnvs))
  collectRollout(par, oppPar, buf, w0, w1, envs, soloPol, true)
  printRolloutTelemetry(1, 50, 1, reduceRolloutTelemetry(envs, NumEnvs))
  dealloc(envs); dealloc(w1); dealloc(w0); dealloc(buf); dealloc(oppPar); dealloc(par)
  runTrainedRolloutProbe(soloPol, duelPol)

proc runBenchmarkSuite*(soloPol, duelPol: PpoPolicy; bot: ScriptedBotPolicy;
                        basePol: PpoPolicy; seeds: int = 100) =
  printEvalSummary("DEF_VS_SOLO_NOFIRE", evalDuelDetailed(duelPol, soloPol, bot, seeds, 0, DefaultSoilParams))
  printEvalSummary("DEF_MIRROR_DUEL", evalDuelDetailed(duelPol, duelPol, bot, seeds, 0, DefaultSoilParams))
  printEvalSummary("DEF_VS_SOLO_FIRE", evalDuelDetailed(duelPol, soloPol, bot, seeds, 1, DefaultSoilParams))
  printEvalSummary("DEF_VS_BOT_FIRE", evalDuelDetailed(duelPol, soloPol, bot, seeds, 2, DefaultSoilParams))
  printEvalSummary("BAL_VS_SOLO_NOFIRE", evalDuelDetailed(duelPol, soloPol, bot, seeds, 0, BalancedSoilParams))
  printEvalSummary("BAL_MIRROR_DUEL", evalDuelDetailed(duelPol, duelPol, bot, seeds, 0, BalancedSoilParams))
  printEvalSummary("BAL_VS_SOLO_FIRE", evalDuelDetailed(duelPol, soloPol, bot, seeds, 1, BalancedSoilParams))
  if basePol.loaded and basePol.isDuel:
    printEvalSummary("DEF_VS_SHIPPED_BASE", evalDuelDetailed(duelPol, basePol, bot, seeds, 0, DefaultSoilParams))
    printEvalSummary("BAL_VS_SHIPPED_BASE", evalDuelDetailed(duelPol, basePol, bot, seeds, 0, BalancedSoilParams))

proc runDiagReport*(soloPol, duelPol: PpoPolicy; bot: ScriptedBotPolicy) =
  printEvalSummary("BASE_VS_SOLO_NOFIRE", evalDuelDetailed(duelPol, soloPol, bot, 100, 0))
  printEvalSummary("SYMMETRY_MIRROR_DUEL", evalDuelDetailed(duelPol, duelPol, bot, 100, 0))
  printEvalSummary("VS_SOLO_SCRIPTED_FIRE", evalDuelDetailed(duelPol, soloPol, bot, 100, 1))
  printEvalSummary("VS_BOT_SCRIPTED_FIRE", evalDuelDetailed(duelPol, soloPol, bot, 100, 2))
  printEvalSummary("BAL_VS_SOLO_NOFIRE", evalDuelDetailed(duelPol, soloPol, bot, 100, 0, BalancedSoilParams))
  printEvalSummary("BAL_MIRROR_DUEL", evalDuelDetailed(duelPol, duelPol, bot, 100, 0, BalancedSoilParams))
  printEvalSummary("BAL_VS_SOLO_FIRE", evalDuelDetailed(duelPol, soloPol, bot, 100, 1, BalancedSoilParams))
  printShellSummary("MIRROR_DUEL", probeShellObsMatches(duelPol, duelPol, bot, 100, 0))
  printShellSummary("VS_SOLO_FIRE", probeShellObsMatches(duelPol, soloPol, bot, 100, 1))
  runRolloutDiagProbe(soloPol, duelPol, bot)

proc runEvalOnlyCli(soloPol: PpoPolicy; bot: ScriptedBotPolicy; weightsPath: string) =
  let duelPol = loadPpoPolicy(weightsPath)
  if not duelPol.loaded or not duelPol.isDuel:
    echo "ERROR: failed to load ", weightsPath
    quit(1)
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let work = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  for i in 0 ..< ActorParams: par.p[i] = duelPol.weights[i]
  verifyScalarBlasParity(par, work)
  discard evalHeadToHead(duelPol, soloPol, bot, 100, true)
  dealloc(work); dealloc(par)

proc runFullTrainCli(soloPol: PpoPolicy; bot: ScriptedBotPolicy; cfg: TrainCfg) =
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let bestPar = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let oppPar = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let lg = cast[ptr OppLeague](alloc0(sizeof(OppLeague)))
  let grad = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let m1 = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let m2 = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let wWorks = cast[ptr UncheckedArray[BlasWork]](alloc0(sizeof(BlasWork) * GradWorkers))
  let wGrads = cast[ptr UncheckedArray[DuelParams]](alloc0(sizeof(DuelParams) * GradWorkers))
  let envs = cast[ptr UncheckedArray[DuelEnv]](alloc0(sizeof(DuelEnv) * NumEnvs))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  if cfg.initFromPath.len > 0:
    let warmPol = loadPpoPolicy(cfg.initFromPath)
    if not warmPol.loaded or not warmPol.isDuel or warmPol.weights.len < ActorParams:
      echo "ERROR: failed to load warm-start duel policy: ", cfg.initFromPath
      quit(1)
    for i in 0 ..< ActorParams: par.p[i] = warmPol.weights[i]
    par.p[OffALogStd + 0] = -1.10'f32; par.p[OffALogStd + 1] = -1.10'f32
    par.p[OffALogStd + 2] = -0.75'f32; par.p[OffALogStd + 3] = -0.75'f32
    pushLeagueSnapshot(lg, par)
    echo "Warm-started actor & seeded league[0] from ", cfg.initFromPath
  elif cfg.useLeague:
    par.p[OffAB3 + 3] = cfg.initFireBias
  verifyScalarBlasParity(par, addr wWorks[0])
  bestPar[] = par[]; oppPar[] = par[]
  for e in 0 ..< NumEnvs:
    envs[e].rng = rng xor (uint64(e + 1) * 0x9E3779B97F4A7C15'u64)
    envs[e].drRng = 0xA5A5F00D12345678'u64 xor (uint64(e + 17) * 0xBF58476D1CE4E5B9'u64)
    let nextSlot = if (e mod 5) < 3: 0 else: 1
    if cfg.useLeague:
      let asg = assignLeagueOpp(e, lg.count, envs[e].drRng)
      resetDuelEnvLeague(envs[e], int32(e * 31 + 1), nextSlot, asg.kind, asg.slot, cfg.useDrSoil)
    else:
      resetDuelEnv(envs[e], int32(e * 31 + 1), nextSlot, false)
  if cfg.useLeague:
    runLeagueTrainingLoop(par, bestPar, grad, m1, m2, lg, buf, wWorks, wGrads, envs, soloPol, bot, rng, cfg)
  else:
    runTrainingLoop(par, bestPar, oppPar, grad, m1, m2, buf, wWorks, wGrads, envs, soloPol, bot, rng, cfg.maxUpdates)
  let saved = savePpo2Weights(cfg.outPath, bestPar)
  dealloc(envs); dealloc(wGrads); dealloc(wWorks); dealloc(buf)
  dealloc(m2); dealloc(m1); dealloc(grad); dealloc(lg); dealloc(oppPar); dealloc(bestPar); dealloc(par)
  if not saved:
    echo "ERROR: aborting before reload/eval because checkpoint save failed"
    quit(1)
  let duelPol = loadPpoPolicy(cfg.outPath)
  if not duelPol.loaded or not duelPol.isDuel:
    echo "ERROR: failed to reload saved ", cfg.outPath
    quit(1)
  discard evalHeadToHead(duelPol, soloPol, bot, 100, cfg.strictGate)

proc main() =
  openblas_set_num_threads(1'i32)
  let soloPol = loadPpoPolicy("assets/ppo_weights_h48.bin")
  let bot = initScriptedBot()
  if hasCliFlag("--grad-check"):
    runGradCheckCli(soloPol); return
  let benchPath = cliArgVal("--bench-file:", "")
  if benchPath.len > 0:
    let duelPol = loadPpoPolicy(benchPath)
    if not duelPol.loaded or not duelPol.isDuel:
      echo "ERROR: failed to load ", benchPath; quit(1)
    let basePol = loadPpoPolicy("assets/ppo_weights_h256_duel.bin")
    runBenchmarkSuite(soloPol, duelPol, bot, basePol, 100); return
  if hasCliFlag("--diag-report"):
    let p = cliArgVal("--eval-file:", "assets/ppo_weights_h256_duel.bin")
    let duelPol = loadPpoPolicy(p)
    if not duelPol.loaded or not duelPol.isDuel:
      echo "ERROR: failed to load ", p; quit(1)
    runDiagReport(soloPol, duelPol, bot); return
  if hasCliFlag("--eval-only"):
    let p = cliArgVal("--eval-file:", "assets/ppo_weights_h256_duel.bin")
    runEvalOnlyCli(soloPol, bot, p); return
  runFullTrainCli(soloPol, bot, parseTrainCfgCli())

when isMainModule:
  main()
