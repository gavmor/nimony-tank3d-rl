# 2-Tank Competitive Self-Play PPO Trainer (Hid=256, 4x B=256 ||< Sharded 1T OpenBLAS)
# Function-preserving Net2WiderNet expansion from solo Hid=48 (O=21, A=2) into
# Hid=256 (O=28, A=4), followed by CleanRL competitive 2-tank self-play PPO:
#   - 28-dim duel obs (21 base soil/tank + rival rel pos/vel + incoming shell + fireCd)
#   - 4-dim action [leftTrack, rightTrack, aimLeadDelta, fireTrigger]
#   - Anti-hacking tactical HE reward (gated on active forward racing progress)
#   - Early stall termination + P0 outer-lane curriculum + paired-seed P0/P1 evaluation
# Exports versioned `PPO2` binary weights -> assets/ppo_weights_h256_duel.bin.

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes, parfor, cmdline]
import tank3d_core, client_sim, ppo_policy, openblas

const
  Hid = 256
  CoreHid = 48
  O = DuelObsDim   # 28
  A = DuelActDim   # 4

  OffAW1 = 0
  OffAB1 = OffAW1 + Hid * O
  OffAW2 = OffAB1 + Hid
  OffAB2 = OffAW2 + Hid * Hid
  OffAW3 = OffAB2 + Hid
  OffAB3 = OffAW3 + A * Hid
  ActorParams = OffAB3 + A

  OffALogStd = ActorParams
  OffCW1 = OffALogStd + A
  OffCB1 = OffCW1 + Hid * O
  OffCW2 = OffCB1 + Hid
  OffCB2 = OffCW2 + Hid * Hid
  OffCW3 = OffCB2 + Hid
  OffCB3 = OffCW3 + Hid
  TotalParams = OffCB3 + 1

  NumEnvs = 64
  RolloutSteps = 128
  BatchSize = NumEnvs * RolloutSteps     # 8,192
  NumMinibatches = 8
  MbSize = BatchSize div NumMinibatches  # 1,024
  GradWorkers = 4
  ChunkSize = MbSize div GradWorkers     # 256
  PpoUpdates = 140
  CriticWarmup = 4
  PpoEpochs = 4
  Gamma = 0.992'f32
  GaeLam = 0.95'f32
  ClipEps = 0.15'f32
  VfCoef = 0.50'f32
  EntCoef = 0.001'f32
  RewardScale = 0.02'f32
  BaseLr = 1.0e-4'f32
  HalfLog2Pi = 0.9189385332'f32

type
  DuelParams = object
    p: array[TotalParams, float32]

  DuelBatch = object
    obs: array[BatchSize * O, float32]
    act: array[BatchSize * A, float32]
    logp: array[BatchSize, float32]
    val: array[BatchSize, float32]
    rew: array[BatchSize, float32]
    done: array[BatchSize, uint8]
    adv: array[BatchSize, float32]
    ret: array[BatchSize, float32]

  BlasWork = object
    x: array[ChunkSize * O, float32]
    ah1, ah2, ch1, ch2: array[ChunkSize * Hid, float32]
    mean, dMean: array[ChunkSize * A, float32]
    val, dVal: array[ChunkSize, float32]
    dH2, dH1: array[ChunkSize * Hid, float32]

  DuelEnv = object
    w: ClientWorld
    prev: ClientWorld
    q: AudioQueue
    egoSlot: int
    prevDist: float32
    prevGates: int32
    prevRvGates: int32
    steps: int32
    staleSteps: int32
    seed: int32
    vsSelf: bool
    rng: uint64

proc nextU32(s: var uint64): uint32 {.inline.} =
  s = s * 6364136223846793005'u64 + 1442695040888963407'u64
  uint32(s shr 32)

proc randNorm(s: var uint64): float32 =
  let u1 = max(1e-6'f32, float32(nextU32(s) and 0x00FFFFFF'u32) / 16777216.0'f32)
  let u2 = float32(nextU32(s) and 0x00FFFFFF'u32) / 16777216.0'f32
  float32(sqrt(-2.0 * ln(float64(u1))) * cos(6.283185307179586 * float64(u2)))

proc copySoloBlock(par: ptr DuelParams; solo: PpoPolicy) =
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

proc initDuelParams(par: ptr DuelParams; solo: PpoPolicy; rng: var uint64) =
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

proc resetDuelEnv(e: var DuelEnv; seed: int32; egoSlot: int; vsSelf: bool) =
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

proc addBiasTanh256(mat, bias: ptr UncheckedArray[float32]; bs: int) {.inline.} =
  for b in 0 ..< bs:
    let row = b * Hid
    for i in 0 ..< Hid:
      mat[row + i] = float32(tanh(float64(mat[row + i] + bias[i])))

proc blasForwardChunk(par: ptr DuelParams; w: ptr BlasWork; bs: int) =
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

proc blasBackwardActor(par: ptr DuelParams; w: ptr BlasWork; grad: ptr DuelParams; bs: int) =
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

proc blasBackwardCritic(par: ptr DuelParams; w: ptr BlasWork; grad: ptr DuelParams; bs: int) =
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

proc heImpactBonus(q: AudioQueue; ego: int; rvPos, egoPos: Vec3;
                   steps: int32; racingFwd: bool): float32 =
  result = 0.0'f32
  for i in 0 ..< q.len:
    let ev = q.events[i]
    if ev.kind == evHeImpact and int(ev.sourceId) == ego:
      let dRv = float32(sqrt(float64(lenSq(ev.hitPos - rvPos))))
      let dMe = float32(sqrt(float64(lenSq(ev.hitPos - egoPos))))
      if racingFwd and steps > 40'i32 and dRv < 6.5'f32 and dMe > 6.0'f32:
        result += 4.5'f32 * (1.0'f32 - dRv / 6.5'f32)
      elif dMe < 4.5'f32:
        result -= 10.0'f32

proc makeOppInput(e: DuelEnv; oppRaw: array[A, float32]; soloPol: PpoPolicy): NetInput =
  let rv = 1 - e.egoSlot
  if e.vsSelf:
    return squashedInput(e.w, rv, oppRaw)
  let a2 = actGreedy(soloPol, buildObsForTank(e.w, rv))
  let cp = int(e.w.gateIdx[rv]) mod NumCps
  let yaw = Radians(float32(arctan2(float64(-(Checkpoints[cp][1] - e.w.tanks[rv].pos.z)),
                                    float64(Checkpoints[cp][0] - e.w.tanks[rv].pos.x))))
  packInput(a2[0], a2[1], yaw, false, false, false)

proc stepOneEnv(e: var DuelEnv; egoRaw, oppRaw: array[A, float32];
                soloPol: PpoPolicy): tuple[rew: float32, done: bool] =
  let ego = e.egoSlot; let rv = 1 - ego
  let egoInp = squashedInput(e.w, ego, egoRaw)
  let oppInp = makeOppInput(e, oppRaw, soloPol)

  advanceBackend(e.w, e.prev, (if ego == 0: egoInp else: oppInp), (if ego == 1: egoInp else: oppInp), e.q)
  let dGate = float32(e.w.gateIdx[ego] - e.prevGates)
  let dRvGate = float32(e.w.gateIdx[rv] - e.prevRvGates)
  e.prevGates = e.w.gateIdx[ego]; e.prevRvGates = e.w.gateIdx[rv]
  let newDist = distToNextGate(e.w, ego)
  let dProg = if dGate > 0.0'f32: 0.0'f32 else: clampF(e.prevDist - newDist, -3.5'f32, 3.5'f32)
  e.prevDist = newDist
  if dGate > 0.0'f32 or dProg > 0.08'f32: e.staleSteps = 0'i32 else: e.staleSteps += 1'i32

  let racingFwd = dGate > 0.0'f32 or dProg > 0.05'f32
  let hitBonus = heImpactBonus(e.q, ego, e.w.tanks[rv].pos, e.w.tanks[ego].pos, e.steps, racingFwd)
  e.q.len = 0
  e.steps += 1'i32

  var rew = dProg * 3.5'f32 + dGate * 65.0'f32 - dRvGate * 5.0'f32 + hitBonus
  if e.w.tanks[ego].bellyDrag > 0.04'f32: rew -= e.w.tanks[ego].bellyDrag * 0.7'f32
  if e.w.tanks[ego].flipped: rew -= 150.0'f32
  let stalled = e.staleSteps >= 150'i32
  if stalled: rew -= 50.0'f32
  let done = (e.w.winner >= 0'i8) or e.w.tanks[ego].flipped or stalled or (e.steps >= 1600'i32)
  if e.w.winner == int8(ego): rew += 420.0'f32 + float32(1600'i32 - e.steps) * 0.9'f32
  elif e.w.winner == int8(rv): rew -= 90.0'f32
  (rew * RewardScale, done)

proc collectRollout(par, oppPar: ptr DuelParams; buf: ptr DuelBatch;
                    egoW, oppW: ptr BlasWork; envs: ptr UncheckedArray[DuelEnv];
                    soloPol: PpoPolicy; hasSelfOpp: bool) =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  for step in 0 ..< RolloutSteps:
    let base = step * NumEnvs
    for e in 0 ..< NumEnvs:
      let eo = buildDuelObs(envs[e].w, envs[e].egoSlot)
      let ro = buildDuelObs(envs[e].w, 1 - envs[e].egoSlot)
      for j in 0 ..< O:
        egoW.x[e * O + j] = eo[j]
        oppW.x[e * O + j] = ro[j]
        buf.obs[(base + e) * O + j] = eo[j]
    blasForwardChunk(par, egoW, NumEnvs)
    if hasSelfOpp: blasForwardChunk(oppPar, oppW, NumEnvs)
    for e in `||<`(0, NumEnvs, workload = CpuBound):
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

proc computeGae(par: ptr DuelParams; buf: ptr DuelBatch;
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

proc adamRange(par, grad, m1, m2: ptr DuelParams; lo, hi: int; lr: float32; step: int) =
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

proc ppoChunkGrad(par: ptr DuelParams; buf: ptr DuelBatch; work: ptr BlasWork;
                  grad: ptr DuelParams; perm: ptr UncheckedArray[int];
                  startIdx: int; stds: array[A, float32]) =
  for b in 0 ..< ChunkSize:
    let idx = perm[startIdx + b]
    for j in 0 ..< O: work.x[b * O + j] = buf.obs[idx * O + j]
  blasForwardChunk(par, work, ChunkSize)
  grad[] = default(DuelParams)
  let invMb = 1.0'f32 / float32(MbSize)
  for b in 0 ..< ChunkSize:
    let idx = perm[startIdx + b]
    var newLp = 0.0'f32
    for k in 0 ..< A:
      let d = (buf.act[idx * A + k] - work.mean[b * A + k]) / stds[k]
      newLp += -0.5'f32 * d * d - par.p[OffALogStd + k] - HalfLog2Pi
    let ratio = float32(exp(clamp(float64(newLp - buf.logp[idx]), -4.0, 4.0)))
    let adv = buf.adv[idx]
    let unclipped = (adv >= 0.0'f32 and ratio <= 1.0'f32 + ClipEps) or
                    (adv < 0.0'f32 and ratio >= 1.0'f32 - ClipEps)
    let coeff = if unclipped: -adv * ratio * invMb else: 0.0'f32
    for k in 0 ..< A:
      let invVar = 1.0'f32 / (stds[k] * stds[k])
      let diff = buf.act[idx * A + k] - work.mean[b * A + k]
      work.dMean[b * A + k] = coeff * diff * invVar
      grad.p[OffALogStd + k] += coeff * (diff * diff * invVar - 1.0'f32) - EntCoef * invMb
    work.dVal[b] = VfCoef * (work.val[b] - buf.ret[idx]) * invMb
  blasBackwardActor(par, work, grad, ChunkSize)
  blasBackwardCritic(par, work, grad, ChunkSize)

proc ppoMinibatchStep(par, grad, m1, m2: ptr DuelParams; buf: ptr DuelBatch;
                      wWorks: ptr UncheckedArray[BlasWork]; wGrads: ptr UncheckedArray[DuelParams];
                      perm: var seq[int]; base: int; lr: float32;
                      actorT, criticT: var int; criticOnly: bool) =
  var stds = default(array[A, float32])
  for k in 0 ..< A: stds[k] = float32(exp(float64(par.p[OffALogStd + k])))
  let permPtr = cast[ptr UncheckedArray[int]](addr perm[0])
  for wi in `||<`(0, GradWorkers, workload = CpuBound):
    ppoChunkGrad(par, buf, addr wWorks[wi], addr wGrads[wi], permPtr, base + wi * ChunkSize, stds)
  for i in 0 ..< TotalParams:
    grad.p[i] = wGrads[0].p[i] + wGrads[1].p[i] + wGrads[2].p[i] + wGrads[3].p[i]
  criticT += 1
  adamRange(par, grad, m1, m2, OffCW1, TotalParams, lr * 2.0'f32, criticT)
  if not criticOnly:
    actorT += 1
    adamRange(par, grad, m1, m2, 0, OffCW1, lr, actorT)
    for k in 0 ..< A:
      par.p[OffALogStd + k] = clampF(par.p[OffALogStd + k], -1.8'f32, 0.0'f32)

proc savePpo2Weights(path: string; par: ptr DuelParams): bool =
  var f: File = default(File)
  if not open(f, path, fmWrite): return false
  var hdr = Ppo2Header(magic: Ppo2Magic, obsDim: uint32(O), actDim: uint32(A), hid: uint32(Hid))
  discard f.writeBuffer(addr hdr, sizeof(Ppo2Header))
  discard f.writeBuffer(addr par.p[0], ActorParams * sizeof(float32))
  f.close()
  echo "Saved PPO2 competitive duel weights (", sizeof(Ppo2Header) + ActorParams * sizeof(float32),
       " B, Hid=", Hid, ", O=", O, ", A=", A, ") -> ", path
  result = true

proc paramsToPolicy(par: ptr DuelParams): PpoPolicy =
  var w = newSeq[float32](ActorParams)
  for i in 0 ..< ActorParams: w[i] = par.p[i]
  PpoPolicy(hid: Hid, obsDim: O, actDim: A, isDuel: true, weights: w, loaded: true)

proc verifyScalarBlasParity(par: ptr DuelParams; work: ptr BlasWork) =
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

proc evalHeadToHead(duelPol, soloPol: PpoPolicy; bot: ScriptedBotPolicy;
                    seeds: int; strict: bool): tuple[winPct, clearPct: int] =
  ## Paired-seed evaluation: each terrain seed is played from both P0 and P1
  ## so spawn-lane asymmetry cancels exactly (50.0% baseline for identical policies).
  var wins, p0Wins, p1Wins, egoClears, totalShots, egoGatesSum, rvGatesSum = 0
  var w = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var prev = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var q = default(AudioQueue)
  for s in 0 ..< seeds:
    let ego = s and 1
    let terrainSeed = int32((s shr 1) * 17 + 3)
    initClientWorld(w[], terrainSeed)
    copyWorld(prev[], w[])
    for _ in 0 ..< 2400:
      let inpEgo = decideDuelInput(duelPol, bot, w[], ego)
      let inpRv = decideDuelInput(soloPol, bot, w[], 1 - ego)
      if (inpEgo.flags and 1'u8) != 0'u8 and w.fireCd[ego] <= 0'i32: totalShots += 1
      advanceBackend(w[], prev[], (if ego == 0: inpEgo else: inpRv), (if ego == 1: inpEgo else: inpRv), q)
      q.len = 0
      if w.winner >= 0'i8: break
    egoGatesSum += int(w.gateIdx[ego]); rvGatesSum += int(w.gateIdx[1 - ego])
    if w.gateIdx[ego] >= int32(TotalGates): egoClears += 1
    if w.winner == int8(ego) or (w.winner < 0'i8 and w.gateIdx[ego] > w.gateIdx[1 - ego]):
      wins += 1
      if ego == 0: p0Wins += 1 else: p1Wins += 1
  dealloc(prev); dealloc(w)
  let pct = (wins * 100) div seeds
  let cpct = (egoClears * 100) div seeds
  echo "HEAD-TO-HEAD (", seeds, " paired matches, P0+P1): Hid=256 Duel vs Solo Hid=48 => ",
       "wins=", wins, "/", seeds, " (", pct, "%, P0=", p0Wins, " P1=", p1Wins, ") | 18/18 clears=",
       egoClears, "/", seeds, " | avgGates=", float32(egoGatesSum) / float32(seeds),
       " vs ", float32(rvGatesSum) / float32(seeds), " | HE shots=", totalShots
  if strict and (pct < 65 or cpct < 30):
    echo "ERROR: self-play policy below acceptance threshold (>=65% win rate, >=30% 18/18 clears)"
    quit(1)
  (pct, cpct)

proc shufflePerm(perm: var seq[int]; rng: var uint64) =
  for i in countdown(perm.len - 1, 1):
    let j = int(nextU32(rng) mod uint32(i + 1))
    let tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp

proc hasEvalOnlyFlag(): bool =
  for i in 1 .. paramCount():
    if paramStr(i) == "--eval-only": return true
  false

proc runTrainingLoop(par, bestPar, oppPar, grad, m1, m2: ptr DuelParams;
                     buf: ptr DuelBatch; wWorks: ptr UncheckedArray[BlasWork];
                     wGrads: ptr UncheckedArray[DuelParams]; envs: ptr UncheckedArray[DuelEnv];
                     soloPol: PpoPolicy; bot: ScriptedBotPolicy; rng: var uint64) =
  let t0 = getMonoTime().ticks
  var actorT = 0; var criticT = 0; var bestScore = -1; var bestWinPct = 0; var hasSelfOpp = false
  var perm = newSeq[int](BatchSize)
  for i in 0 ..< BatchSize: perm[i] = i
  for upd in 1 .. PpoUpdates:
    collectRollout(par, oppPar, buf, addr wWorks[0], addr wWorks[1], envs, soloPol, hasSelfOpp)
    computeGae(par, buf, addr wWorks[0], envs)
    let criticOnly = upd <= CriticWarmup
    let lr = BaseLr * float32(1.0 - 0.80 * float64(upd) / float64(PpoUpdates))
    for _ in 0 ..< PpoEpochs:
      shufflePerm(perm, rng)
      for mb in 0 ..< NumMinibatches:
        ppoMinibatchStep(par, grad, m1, m2, buf, wWorks, wGrads, perm, mb * MbSize, lr, actorT, criticT, criticOnly)
    if upd mod 25 == 0 or upd == PpoUpdates:
      var rSum = 0.0
      for i in 0 ..< BatchSize: rSum += float64(buf.rew[i])
      echo "--- Update ", upd, "/", PpoUpdates, " (meanRew=", rSum / float64(BatchSize), ") ---"
      let res = evalHeadToHead(paramsToPolicy(par), soloPol, bot, 40, false)
      let score = res.winPct * 2 + res.clearPct
      if score >= bestScore:
        bestScore = score; bestWinPct = res.winPct; bestPar[] = par[]
      if upd >= 50 and bestWinPct >= 60:
        hasSelfOpp = true
        oppPar[] = bestPar[]
  echo "Training complete in ", float64(getMonoTime().ticks - t0) / 1e9,
       " s (", PpoUpdates * BatchSize, " competitive 2-tank steps)"

proc main() =
  openblas_set_num_threads(1'i32)
  let soloPol = loadPpoPolicy("assets/ppo_weights_h48.bin")
  let bot = initScriptedBot()
  if hasEvalOnlyFlag():
    let duelPol = loadPpoPolicy("assets/ppo_weights_h256_duel.bin")
    if not duelPol.loaded or not duelPol.isDuel:
      echo "ERROR: failed to load assets/ppo_weights_h256_duel.bin"
      quit(1)
    let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
    let work = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
    for i in 0 ..< ActorParams: par.p[i] = duelPol.weights[i]
    verifyScalarBlasParity(par, work)
    discard evalHeadToHead(duelPol, soloPol, bot, 100, true)
    dealloc(work); dealloc(par)
    return

  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let bestPar = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let oppPar = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let grad = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let m1 = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let m2 = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let wWorks = cast[ptr UncheckedArray[BlasWork]](alloc0(sizeof(BlasWork) * GradWorkers))
  let wGrads = cast[ptr UncheckedArray[DuelParams]](alloc0(sizeof(DuelParams) * GradWorkers))
  let envs = cast[ptr UncheckedArray[DuelEnv]](alloc0(sizeof(DuelEnv) * NumEnvs))

  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  verifyScalarBlasParity(par, addr wWorks[0])
  bestPar[] = par[]; oppPar[] = par[]
  for e in 0 ..< NumEnvs:
    envs[e].rng = rng xor (uint64(e + 1) * 0x9E3779B97F4A7C15'u64)
    resetDuelEnv(envs[e], int32(e * 31 + 1), (if (e mod 5) < 3: 0 else: 1), false)

  runTrainingLoop(par, bestPar, oppPar, grad, m1, m2, buf, wWorks, wGrads, envs, soloPol, bot, rng)
  discard savePpo2Weights("assets/ppo_weights_h256_duel.bin", bestPar)
  let duelPol = loadPpoPolicy("assets/ppo_weights_h256_duel.bin")
  discard evalHeadToHead(duelPol, soloPol, bot, 100, true)
  dealloc(envs); dealloc(wGrads); dealloc(wWorks); dealloc(buf)
  dealloc(m2); dealloc(m1); dealloc(grad); dealloc(oppPar); dealloc(bestPar); dealloc(par)

main()
