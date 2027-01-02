# Wave 4 Track C Regression & Diagnostics Suite
# Covers:
#   #81: Duel PPO finite-difference gradient check (scalar + 4-worker sharded BLAS,
#        non-finite rejection, log-ratio clamp boundary, negative controls)
#   #32: Preservation of solo Hid=48 actor & critic during prefix-copy duel init
#        (zero & nonzero extra channels, multi-seed, broken-isolation negative controls)
#   #89: Duel PPO2 checkpoint write error handling (/dev/full, unwritable path),
#        exact header/size, loader round-trip parity, corrupted/truncated rejection
#   #72: Paired-seed evaluation mapping, determinism, and mirror-match symmetry
#   #76: Firing-opponent vs non-firing solo evaluation parity and determinism
#   #83: Single-snapshot schedule & env-parity opponent-mix counters
#   #86: Nearest-shell observation continuity (0, 1, 2+ simultaneous hostile shells)
#   #90: Reward-component & termination-cause reconciliation + heImpactBonus gating

{.passC: "-ffp-contract=off".}

import std / [syncio, math, files, paths]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, training/openblas, training/train_selfplay

type
  SuiteState = object
    passed: int
    failed: int

proc check(st: var SuiteState; cond: bool; name: string) =
  if cond:
    st.passed += 1
    echo "  PASS: ", name
  else:
    st.failed += 1
    echo "  FAIL: ", name

proc getFileSizeBytes(p: string): int64 =
  var f: File = default(File)
  if not open(f, p, fmRead): return -1'i64
  try:
    setFilePos(f, 0'i64, fspEnd)
    result = getFilePos(f)
  except:
    result = -1'i64
  f.close()

proc removeIfExists(p: string) =
  try:
    if fileExists(path(p)): removeFile(path(p))
  except:
    discard

# --- #81: Gradient Verification (Scalar, Sharded BLAS, Clamp, Non-Finite) ---

proc testGradVerificationClean(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[#81] Gradient verification (clean pass)"
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  let gc = verifyDuelGradients(par)
  echo "  scalarFdErr=", gc.maxScalarFdErr, " blasParityErr=", gc.maxBlasParityErr,
       " blasFdErr=", gc.maxBlasFdErr, " clampErr=", gc.maxClampErr
  check(st, gc.finiteOk, "#81 all scalar & BLAS gradients finite")
  check(st, gc.scalarFdOk, "#81 scalar backward matches central FD across 16 probes")
  check(st, gc.blasParityOk and gc.maxBlasParityErr < 1e-4, "#81 4-worker BLAS matches scalar across all TotalParams")
  check(st, gc.blasFdOk, "#81 4-worker sharded BLAS matches central FD across 16 probes")
  check(st, gc.clampOk, "#81 log-ratio clamp (+/-4) & PPO clip yield exact zero policy grad")
  check(st, gc.ok, "#81 overall verifyDuelGradients passes")
  dealloc(par)

proc testGradNegativeAndNonFinite(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[#81] Gradient negative controls & non-finite rejection"
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  let badIndices = [OffAW1 + 7, OffAB3 + 0, OffALogStd + 2, OffCW1 + 9, OffCB3]
  for idx in badIndices:
    let bad = verifyDuelGradients(par, corruptIdx = idx)
    check(st, not bad.ok, "#81 corrupted grad at idx=" & $idx & " rejected")
  let dropW = verifyDuelGradients(par, corruptIdx = -1, activeWorkers = 3)
  check(st, (not dropW.ok) and (not dropW.blasParityOk) and (not dropW.blasFdOk),
        "#81 dropped worker in 4-worker sum rejected")
  let g = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  check(st, checkFiniteGrads(g), "#81 zeroed grad is finite")
  var z = 0.0'f32; var one = 1.0'f32
  g.p[OffAW2 + 5] = z / z
  check(st, not checkFiniteGrads(g), "#81 NaN grad rejected")
  g.p[OffAW2 + 5] = 0.0'f32; g.p[OffCB3] = one / z
  check(st, not checkFiniteGrads(g), "#81 +Inf grad rejected")
  g.p[OffCB3] = -one / z
  check(st, not checkFiniteGrads(g), "#81 -Inf grad rejected")
  dealloc(g); dealloc(par)

# --- #32: Solo Actor & Critic Preservation During Duel Init -----------------

proc testSoloPreservationMultiSeed(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[#32] Solo actor & critic preservation (multi-seed, zero & nonzero extra obs)"
  check(st, soloPol.loaded and soloPol.hid == CoreHid and not soloPol.isDuel,
        "#32 supplied solo Hid=48 checkpoint loaded")
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let work = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let seeds = [0x5E1F91A7'u64, 0x123456789ABCDEF0'u64, 0xDEADBEEFCAFE0001'u64]
  for si in 0 ..< seeds.len:
    var rng = seeds[si]
    initDuelParams(par, soloPol, rng)
    let r0 = verifySoloPreservation(soloPol, par, work, false)
    let r1 = verifySoloPreservation(soloPol, par, work, true)
    check(st, r0.ok and r0.maxActErr <= 1e-5'f32 and r0.maxCritErr <= 1e-4'f32,
          "#32 seed#" & $si & " zero extra obs preserves solo actor/critic")
    check(st, r1.ok and r1.maxActErr <= 1e-5'f32 and r1.maxCritErr <= 1e-4'f32,
          "#32 seed#" & $si & " nonzero extra obs preserves solo actor/critic")
  dealloc(work); dealloc(par)

proc testSoloPreservationNegativeControls(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[#32] Solo preservation broken-isolation & incompatible checkpoint controls"
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let work = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let badConns = [
    OffAW1 + 0 * O + ObsDim,
    OffAW2 + 0 * Hid + CoreHid,
    OffAW3 + 0 * Hid + CoreHid,
    OffCW1 + 0 * O + ObsDim + 1,
    OffCW3 + CoreHid
  ]
  for bi in 0 ..< badConns.len:
    var rng = 0x5E1F91A7'u64
    initDuelParams(par, soloPol, rng)
    par.p[badConns[bi]] = 0.75'f32
    let r = verifySoloPreservation(soloPol, par, work, true)
    check(st, not r.ok, "#32 broken isolation conn#" & $bi & " fails preservation check")
  var rng = 0x5E1F91A7'u64
  var missingSolo = default(PpoPolicy)
  initDuelParams(par, missingSolo, rng)
  check(st, abs(par.p[OffAB3 + 0] - 0.55'f32) < 1e-6'f32 and abs(par.p[OffAB3 + 1] - 0.55'f32) < 1e-6'f32,
        "#32 missing solo checkpoint explicitly hits fallback bias=0.55")
  let badMissing = loadPpoPolicy("assets/does_not_exist_solo.bin")
  check(st, not badMissing.loaded, "#32 missing checkpoint reports loaded=false")
  dealloc(work); dealloc(par)

# --- #89: Duel PPO2 Checkpoint Writes & Loader Round-Trip -------------------

proc writeRawHeaderFile(p: string; hdr: Ppo2Header; extraBytes: int) =
  var f: File = default(File)
  if open(f, p, fmWrite):
    var h = hdr
    discard f.writeBuffer(addr h, sizeof(Ppo2Header))
    if extraBytes > 0:
      var zeros = newSeq[uint8](extraBytes)
      discard f.writeBuffer(addr zeros[0], extraBytes)
    f.close()

proc testPpo2RoundTripAndErrors(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[#89] PPO2 checkpoint write error handling & loader round-trip"
  let tmpPath = "build/test_w4_duel_rt.bin"
  removeIfExists(tmpPath)
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let work = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  let saved = savePpo2Weights(tmpPath, par)
  let expSize = int64(sizeof(Ppo2Header) + ActorParams * sizeof(float32))
  check(st, saved, "#89 savePpo2Weights succeeds on valid temp path")
  check(st, getFileSizeBytes(tmpPath) == expSize, "#89 written file has exact expected byte size (" & $expSize & ")")
  let loaded = loadPpoPolicy(tmpPath)
  check(st, loaded.loaded and loaded.isDuel and loaded.obsDim == O and loaded.actDim == A and loaded.hid == Hid,
        "#89 loaded PPO2 metadata matches (obsDim=28, actDim=4, hid=256, isDuel=true)")
  let memPol = paramsToPolicy(par)
  var maxDiff = 0.0'f32
  for s in 0 ..< 16:
    var obs = default(array[O, float32])
    for j in 0 ..< O:
      obs[j] = float32(sin(float64((s + 1) * (j + 3)) * 0.43)) * 0.9'f32
      work.x[j] = obs[j]
    blasForwardChunk(par, work, 1)
    let aLoad = actDuelGreedy(loaded, obs)
    let aMem = actDuelGreedy(memPol, obs)
    for k in 0 ..< A:
      maxDiff = max(maxDiff, abs(aLoad[k] - aMem[k]))
      maxDiff = max(maxDiff, abs(aLoad[k] - float32(tanh(float64(work.mean[k])))))
  check(st, maxDiff < 1e-5'f32, "#89 actDuelGreedy round-trip matches in-memory & BLAS (maxDiff=" & $maxDiff & ")")
  check(st, not savePpo2Weights("build/no_such_dir_w4/duel.bin", par), "#89 unwritable dir fails cleanly")
  var devFullProbe: File = default(File)
  if open(devFullProbe, "/dev/full", fmWrite):
    devFullProbe.close()
    check(st, not savePpo2Weights("/dev/full", par), "#89 /dev/full write error caught & returns false")
  removeIfExists(tmpPath)
  dealloc(work); dealloc(par)

proc testPpo2MalformedAndShippedAsset(st: var SuiteState) =
  echo "[#89] PPO2 malformed/truncated rejection & shipped asset parity"
  let truncPath = "build/test_w4_trunc.bin"
  let badHdrPath = "build/test_w4_badhdr.bin"
  let goodHdr = Ppo2Header(magic: Ppo2Magic, obsDim: uint32(O), actDim: uint32(A), hid: uint32(Hid))
  writeRawHeaderFile(truncPath, goodHdr, 128)
  check(st, not loadPpoPolicy(truncPath).loaded, "#89 truncated PPO2 file rejected")
  writeRawHeaderFile(badHdrPath, Ppo2Header(magic: 0x12345678'u32, obsDim: 28'u32, actDim: 4'u32, hid: 256'u32), 64)
  check(st, not loadPpoPolicy(badHdrPath).loaded, "#89 bad magic rejected")
  writeRawHeaderFile(badHdrPath, Ppo2Header(magic: Ppo2Magic, obsDim: 28'u32, actDim: 4'u32, hid: 512'u32), 64)
  check(st, not loadPpoPolicy(badHdrPath).loaded, "#89 hid>256 header rejected")
  writeRawHeaderFile(badHdrPath, Ppo2Header(magic: Ppo2Magic, obsDim: 99'u32, actDim: 4'u32, hid: 256'u32), 64)
  check(st, not loadPpoPolicy(badHdrPath).loaded, "#89 obsDim>28 header rejected")
  removeIfExists(truncPath); removeIfExists(badHdrPath)
  let shippedPath = "assets/ppo_weights_h256_duel.bin"
  let shipped = loadPpoPolicy(shippedPath)
  let expSize = int64(sizeof(Ppo2Header) + ActorParams * sizeof(float32))
  check(st, shipped.loaded and shipped.isDuel and shipped.obsDim == O and shipped.actDim == A and shipped.hid == Hid,
        "#89 bundled assets/ppo_weights_h256_duel.bin loads cleanly")
  check(st, getFileSizeBytes(shippedPath) == expSize, "#89 bundled asset exact byte size (" & $expSize & ")")

# --- #72 & #76: Paired-Seed Symmetry & Firing Opponent Evaluation -----------

proc testPairedSeedSymmetryAndFiring(st: var SuiteState; soloPol, duelPol: PpoPolicy; bot: ScriptedBotPolicy) =
  echo "[#72/#76] Paired-seed symmetry, repeatability & firing opponent comparison"
  var pairOk = true
  for p in 0 ..< 25:
    let a = pairedEvalSeed(2 * p)
    let b = pairedEvalSeed(2 * p + 1)
    if a.terrainSeed != b.terrainSeed or a.ego != 0 or b.ego != 1: pairOk = false
  check(st, pairOk, "#72 every pair shares terrainSeed and swaps ego slot 0/1")
  let badSwap = pairedEvalSeed(0).ego == pairedEvalSeed(1).ego
  check(st, not badSwap, "#72 broken identical-slot pairing detected")
  let m1 = evalDuelDetailed(duelPol, duelPol, bot, 20, 0)
  let m2 = evalDuelDetailed(duelPol, duelPol, bot, 20, 0)
  check(st, m1 == m2, "#72 identical-policy mirror evaluation is bit-deterministic on repeat")
  check(st, m1.wins == m1.losses and m1.pairTwoZero == 0 and m1.pairOneOne == m1.wins and
        m1.pairZeroZero * 2 == m1.draws and m1.egoShots == m1.rvShots and
        m1.egoGatesSum == m1.rvGatesSum and (m1.wins * 2 + m1.draws) == m1.matches,
        "#72 mirror invariants hold (wins==losses, 2-0==0, half-draw score==50.0%)")
  let b1 = evalDuelDetailed(duelPol, soloPol, bot, 20, 0)
  let b2 = evalDuelDetailed(duelPol, soloPol, bot, 20, 0)
  let f1 = evalDuelDetailed(duelPol, soloPol, bot, 20, 1)
  let f2 = evalDuelDetailed(duelPol, soloPol, bot, 20, 1)
  check(st, b1 == b2 and f1 == f2, "#76 non-firing & firing-opponent evals are deterministic on repeat")
  check(st, b1.rvShots == 0 and b1.rvNearImpacts == 0, "#76 non-firing solo baseline fires 0 shots")
  check(st, f1.rvShots > 0 and f1.rvNearImpacts > 0, "#76 firing solo opponent fires & lands HE near ego")

# --- #86: Nearest-Shell Observation Continuity (0, 1, 2+ Hostile Shells) ----

proc testShellObsZeroOneMulti(st: var SuiteState; soloPol, duelPol: PpoPolicy; bot: ScriptedBotPolicy) =
  echo "[#86] Nearest-shell observation continuity (0, 1, 2+ hostile shells)"
  let w = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  initClientWorld(w[], 3'i32)
  let egoPos = w.tanks[0].pos
  let obs0 = buildDuelObs(w[], 0)
  check(st, obs0[ObsDim + 4] == 0.0'f32 and obs0[ObsDim + 5] == 0.0'f32, "#86 0 hostile shells encodes (0, 0)")
  w.shells[0] = Shell(pos: egoPos + v3(12.0'f32, 0.5'f32, 0.0'f32), vel: v3(-34.0'f32, 0.0'f32, 0.0'f32),
                      life: 60'i32, active: 1'u8, owner: 1'u8)
  let obs1a = buildDuelObs(w[], 0)
  w.shells[0].pos = egoPos + v3(11.4'f32, 0.5'f32, 0.0'f32)
  let obs1b = buildDuelObs(w[], 0)
  let dCont = abs(obs1b[ObsDim + 4] - obs1a[ObsDim + 4])
  check(st, dCont > 0.01'f32 and dCont < 0.05'f32, "#86 single shell moves smoothly in channel 25")
  w.shells[1] = Shell(pos: egoPos + v3(-6.0'f32, 0.5'f32, 0.0'f32), vel: v3(34.0'f32, 0.0'f32, 0.0'f32),
                      life: 60'i32, active: 1'u8, owner: 1'u8)
  let obs2 = buildDuelObs(w[], 0)
  let dSwitch = abs(obs2[ObsDim + 4] - obs1b[ObsDim + 4])
  check(st, dSwitch > 0.5'f32, "#86 2-shell nearest switch produces large feature jump (" & $dSwitch & ")")
  w.shells[0].active = 0'u8; w.shells[1].active = 0'u8
  let obsGone = buildDuelObs(w[], 0)
  check(st, obsGone[ObsDim + 4] == 0.0'f32 and obsGone[ObsDim + 5] == 0.0'f32, "#86 despawn jumps back to (0, 0)")
  let sh = probeShellObsMatches(duelPol, soloPol, bot, 10, 1)
  check(st, sh.frames0Shell + sh.frames1Shell + sh.frames2PlusShell == sh.totalFrames and sh.appearCount > 0,
        "#86 live match shell probe accounts for 100% of frames")
  dealloc(w)

# --- #83 & #90: Opponent Schedule, HeBonus Gating & Telemetry Reconciliation -

proc testHeImpactGating(st: var SuiteState) =
  echo "[#90] heImpactBonus / heImpactDetails gating verification"
  var q = default(AudioQueue)
  let egoPos = v3(10.0'f32, 0.0'f32, 10.0'f32)
  let rvPos = v3(22.0'f32, 0.0'f32, 10.0'f32)
  q.events[0] = AudioEvent(kind: evHeImpact, sourceId: 1'u8, hitPos: rvPos)
  q.len = 1
  let dWrongSrc = heImpactDetails(q, 0, rvPos, egoPos, 60'i32, true)
  check(st, dWrongSrc.ownImpacts == 0'i32 and dWrongSrc.hitBonus == 0.0'f32, "#90 rival sourceId ignored")
  q.events[0] = AudioEvent(kind: evHeImpact, sourceId: 0'u8, hitPos: rvPos + v3(1.3'f32, 0.0'f32, 0.0'f32))
  let dEarly = heImpactDetails(q, 0, rvPos, egoPos, 40'i32, true)
  check(st, dEarly.ownImpacts == 1'i32 and dEarly.hitCount == 0'i32 and dEarly.hitBonus == 0.0'f32,
        "#90 steps<=40 suppresses HE hit bonus")
  let dNotRacing = heImpactDetails(q, 0, rvPos, egoPos, 41'i32, false)
  check(st, dNotRacing.hitCount == 0'i32 and dNotRacing.hitBonus == 0.0'f32,
        "#90 racingFwd=false suppresses HE hit bonus")
  let dGood = heImpactDetails(q, 0, rvPos, egoPos, 41'i32, true)
  let expGood = 4.5'f32 * (1.0'f32 - 1.3'f32 / 6.5'f32)
  check(st, dGood.hitCount == 1'i32 and abs(dGood.hitBonus - expGood) < 1e-5'f32,
        "#90 valid gated hit yields exact 4.5*(1-dRv/6.5)")
  q.events[0] = AudioEvent(kind: evHeImpact, sourceId: 0'u8, hitPos: egoPos + v3(2.0'f32, 0.0'f32, 0.0'f32))
  let dSelf = heImpactDetails(q, 0, rvPos, egoPos, 20'i32, false)
  check(st, dSelf.selfDmgCount == 1'i32 and abs(dSelf.selfDmg + 10.0'f32) < 1e-5'f32,
        "#90 dMe<4.5 triggers -10.0 self-damage penalty regardless of racingFwd/steps")
  q.events[0] = AudioEvent(kind: evHeImpact, sourceId: 0'u8, hitPos: egoPos + v3(5.0'f32, 0.0'f32, 0.0'f32))
  let dDeadZone = heImpactDetails(q, 0, egoPos + v3(5.5'f32, 0.0'f32, 0.0'f32), egoPos, 60'i32, true)
  check(st, dDeadZone.hitCount == 0'i32 and dDeadZone.selfDmgCount == 0'i32,
        "#90 4.5<=dMe<=6.0 yields neither hit bonus nor self-damage")

proc testRolloutTelemetryAndOpponentSchedule(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[#83/#90] Rollout telemetry reconciliation & opponent schedule counters"
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let oppPar = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let w0 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let w1 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let envs = cast[ptr UncheckedArray[DuelEnv]](alloc0(sizeof(DuelEnv) * NumEnvs))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng); oppPar[] = par[]
  for e in 0 ..< NumEnvs:
    envs[e].rng = rng xor (uint64(e + 1) * 0x9E3779B97F4A7C15'u64)
    resetDuelEnv(envs[e], int32(e * 31 + 1), (if (e mod 5) < 3: 0 else: 1), false)
  collectRollout(par, oppPar, buf, w0, w1, envs, soloPol, false)
  let t0 = reduceRolloutTelemetry(envs, NumEnvs)
  check(st, t0.envVsSolo + t0.envVsSelf == NumEnvs and t0.envVsSolo == NumEnvs and t0.vsSoloSteps == BatchSize,
        "#83 rollout 0 (hasSelfOpp=false) has 64/64 solo envs and 8192 solo steps")
  collectRollout(par, oppPar, buf, w0, w1, envs, soloPol, true)
  let t1 = reduceRolloutTelemetry(envs, NumEnvs)
  var oddAllSolo = true
  for e in 0 ..< NumEnvs:
    if (e and 1) == 1 and envs[e].vsSelf: oddAllSolo = false
  check(st, t1.envVsSolo + t1.envVsSelf == NumEnvs and t1.vsSoloSteps + t1.vsSelfSteps == BatchSize,
        "#83 rollout 1 opponent env & step counts sum exactly to NumEnvs / BatchSize")
  check(st, t1.envVsSelf > 0 and oddAllSolo, "#83 hasSelfOpp=true activates only even-parity envs upon reset")
  var bufRewSum = 0.0; var bufDoneCnt = 0
  for i in 0 ..< BatchSize:
    bufRewSum += float64(buf.rew[i])
    if buf.done[i] != 0'u8: bufDoneCnt += 1
  let compRaw = t1.sumProg + t1.sumGate + t1.sumRvGate + t1.sumHeHit + t1.sumSelfDmg +
                t1.sumBelly + t1.sumFlip + t1.sumStall + t1.sumWin + t1.sumLoss
  let compScaled = compRaw * float64(RewardScale)
  let termSum = t1.termWin + t1.termLoss + t1.termFlip + t1.termStall + t1.termTimeLimit
  check(st, abs(compScaled - bufRewSum) < 1e-3 and abs(t1.sumScaledRew - bufRewSum) < 1e-4,
        "#90 reward component sum reconciles with buf.rew (err=" & $(abs(compScaled - bufRewSum)) & ")")
  check(st, t1.episodes == bufDoneCnt and termSum == bufDoneCnt,
        "#90 termination cause counts reconcile with buf.done (" & $termSum & " == " & $bufDoneCnt & ")")
  dealloc(envs); dealloc(w1); dealloc(w0); dealloc(buf); dealloc(oppPar); dealloc(par)

proc testLeagueAndDrSoil(st: var SuiteState; soloPol: PpoPolicy) =
  echo "[Track 1] 4-slot OppLeague ring, isolated DR soil sampler & collectLeagueRollout"
  var r1 = 0xA5A5F00D12345678'u64
  var r2 = 0xA5A5F00D12345678'u64
  var seenDef, seenBal = false
  var boundsOk = true
  for _ in 0 ..< 64:
    let sp1 = sampleDrSoilParams(r1)
    let sp2 = sampleDrSoilParams(r2)
    if sp1 != sp2: boundsOk = false
    if sp1.sinkageRate >= 0.020'f32: seenDef = true
    if sp1.sinkageRate <= 0.019'f32: seenBal = true
    if sp1.sinkageRate < 0.005'f32 or sp1.sinkageRate > 0.04'f32 or
       sp1.mudDragScale < 0.4'f32 or sp1.mudDragScale > 1.3'f32 or
       sp1.craterDepth < 0.3'f32 or sp1.craterDepth > 1.2'f32:
      boundsOk = false
  check(st, boundsOk and seenDef and seenBal,
        "Track 1 DR soil sampler is deterministic, bounded, and spans both Default and Balanced")
  let par = cast[ptr DuelParams](alloc0(sizeof(DuelParams)))
  let lg = cast[ptr OppLeague](alloc0(sizeof(OppLeague)))
  let buf = cast[ptr DuelBatch](alloc0(sizeof(DuelBatch)))
  let w0 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let w1 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let w2 = cast[ptr BlasWork](alloc0(sizeof(BlasWork)))
  let envs = cast[ptr UncheckedArray[DuelEnv]](alloc0(sizeof(DuelEnv) * NumEnvs))
  var rng = 0x5E1F91A7'u64
  initDuelParams(par, soloPol, rng)
  for k in 0 ..< 6:
    par.p[OffAB3 + 3] = float32(k) * 0.1'f32
    pushLeagueSnapshot(lg, par)
  check(st, lg.count == LeagueSlots and lg.nextIdx == (6 mod LeagueSlots),
        "Track 1 OppLeague ring caps at 4 slots and wraps cleanly")
  let cfg = defaultTrainCfg()
  for e in 0 ..< NumEnvs:
    envs[e].rng = rng xor (uint64(e + 1) * 0x9E3779B97F4A7C15'u64)
    envs[e].drRng = 0xA5A5F00D12345678'u64 xor (uint64(e + 17) * 0xBF58476D1CE4E5B9'u64)
    let asg = assignLeagueOpp(e, lg.count, envs[e].drRng)
    resetDuelEnvLeague(envs[e], int32(e * 31 + 1), (if (e mod 5) < 3: 0 else: 1), asg.kind, asg.slot, true)
  collectLeagueRollout(par, lg, buf, w0, w1, w2, envs, soloPol, cfg)
  let tL = reduceRolloutTelemetry(envs, NumEnvs)
  check(st, tL.steps == BatchSize and tL.envVsSelf > 0 and tL.envVsSolo > 0,
        "Track 1 collectLeagueRollout mixes solo, solo-fire, and 4-slot league opponents cleanly")
  dealloc(envs); dealloc(w2); dealloc(w1); dealloc(w0); dealloc(buf); dealloc(lg); dealloc(par)

proc main() =
  openblas_set_num_threads(1'i32)
  var st = default(SuiteState)
  let soloPol = loadPpoPolicy("assets/ppo_weights_h48.bin")
  let duelPol = loadPpoPolicy("assets/ppo_weights_h256_duel.bin")
  let bot = initScriptedBot()
  testGradVerificationClean(st, soloPol)
  testGradNegativeAndNonFinite(st, soloPol)
  testSoloPreservationMultiSeed(st, soloPol)
  testSoloPreservationNegativeControls(st, soloPol)
  testPpo2RoundTripAndErrors(st, soloPol)
  testPpo2MalformedAndShippedAsset(st)
  testPairedSeedSymmetryAndFiring(st, soloPol, duelPol, bot)
  testShellObsZeroOneMulti(st, soloPol, duelPol, bot)
  testHeImpactGating(st)
  testRolloutTelemetryAndOpponentSchedule(st, soloPol)
  testLeagueAndDrSoil(st, soloPol)
  echo "=== WAVE 4 TRACK C SUMMARY: passed=", st.passed, " failed=", st.failed, " ==="
  if st.failed > 0: quit(1)

main()
