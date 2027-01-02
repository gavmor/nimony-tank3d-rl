# ||<-Parallel 3D SoilParams Sweep Harness (#110)
# Evaluates Bekker-Wong SoilParams presets and single-axis grid points across
# paired-seed 2-tank DR-PPO duels (H256 vs H256 and H256 vs H48) on both
# Side-by-Side and Centerline start formations with zero worker heap allocs.

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes, parfor]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy

const
  MaxSweepSteps* = EpisodeSteps  # 1260 steps (42s @ 30 Hz, canonical RL episode horizon)
  StallStreakTicks* = 90
  StallSpeedThresh* = 0.75'f32
  DefaultPairCount* = 1  # 1 paired seed x 2 slots x 2 formations x 2 matchups = 8 eps/cfg (96 eps total, <6s)
  SweepSeedStride* = 17'i32
  SweepSeedBase* = 3'i32

type
  SweepPreset* = object
    name*: string
    sp*: SoilParams

  MatchupKind* = enum
    mkH256Mirror
    mkH256VsH48

  SweepTask* = object
    cfgIdx*: int
    sp*: SoilParams
    matchup*: MatchupKind
    centerline*: bool
    h256Slot*: int
    terrainSeed*: int32

  EpisodeOutcome* = object
    cfgIdx*: int
    matchup*: MatchupKind
    centerline*: bool
    h256Slot*: int
    steps*: int
    gates*: array[2, int32]
    bellyTicks*: array[2, int]
    stalledTank*: array[2, bool]
    stalledEp*: bool
    winner*: int8        # 0=P0, 1=P1, -1=draw
    h256Won*: int8       # 1=win, 0=loss, -1=draw
    carvedVol*: float32
    maxRut*: float32
    maxRim*: float32
    heImpacts*: int
    finalHash*: uint64

  ConfigSummary* = object
    name*: string
    sp*: SoilParams
    episodes*: int
    totalSteps*: int64
    bellyTickPct*: float64
    stalledEpPct*: float64
    stalledTankPct*: float64
    meanGatesP0*: float64
    meanGatesP1*: float64
    meanGatesTotal*: float64
    p0Wins*: int
    p1Wins*: int
    draws*: int
    h256WinsVsH48*: int
    h256EpsVsH48*: int
    meanCarvedVol*: float64
    meanMaxRut*: float64
    peakMaxRut*: float32
    meanMaxRim*: float64
    peakMaxRim*: float32
    meanHeImpacts*: float64

func makeSp(sink, berm, thixo, mudD, bellyD, cRad, cDep: float32): SoilParams {.inline.} =
  SoilParams(
    sinkageRate: sink,
    bermRatio: berm,
    thixotropy: thixo,
    mudDragScale: mudD,
    bellyDragScale: bellyD,
    craterRadius: cRad,
    craterDepth: cDep
  )

proc defaultSweepPresets*(): seq[SweepPreset] =
  result = @[
    SweepPreset(name: "default",        sp: DefaultSoilParams),
    SweepPreset(name: "balanced",       sp: makeSp(0.016'f32, 0.16'f32, 0.16'f32, 0.68'f32, 0.55'f32, 3.0'f32, 0.60'f32)),
    SweepPreset(name: "firm",           sp: makeSp(0.010'f32, 0.12'f32, 0.10'f32, 0.72'f32, 0.60'f32, 2.9'f32, 0.55'f32)),
    SweepPreset(name: "deep-mud",       sp: makeSp(0.030'f32, 0.22'f32, 0.26'f32, 1.15'f32, 1.15'f32, 3.4'f32, 0.90'f32)),
    SweepPreset(name: "sink-low",       sp: makeSp(0.012'f32, 0.18'f32, 0.22'f32, 1.00'f32, 1.00'f32, 3.2'f32, 0.75'f32)),
    SweepPreset(name: "sink-high",      sp: makeSp(0.040'f32, 0.18'f32, 0.22'f32, 1.00'f32, 1.00'f32, 3.2'f32, 0.75'f32)),
    SweepPreset(name: "belly-low",      sp: makeSp(0.024'f32, 0.18'f32, 0.22'f32, 1.00'f32, 0.40'f32, 3.2'f32, 0.75'f32)),
    SweepPreset(name: "belly-mid",      sp: makeSp(0.024'f32, 0.18'f32, 0.22'f32, 1.00'f32, 0.65'f32, 3.2'f32, 0.75'f32)),
    SweepPreset(name: "mud-low",        sp: makeSp(0.024'f32, 0.18'f32, 0.22'f32, 0.55'f32, 1.00'f32, 3.2'f32, 0.75'f32)),
    SweepPreset(name: "mud-mid",        sp: makeSp(0.024'f32, 0.18'f32, 0.22'f32, 0.75'f32, 1.00'f32, 3.2'f32, 0.75'f32)),
    SweepPreset(name: "crater-shallow", sp: makeSp(0.024'f32, 0.18'f32, 0.22'f32, 1.00'f32, 1.00'f32, 3.2'f32, 0.45'f32)),
    SweepPreset(name: "crater-deep",    sp: makeSp(0.024'f32, 0.18'f32, 0.22'f32, 1.00'f32, 1.00'f32, 3.2'f32, 1.15'f32))
  ]

proc buildSweepTasks*(presets: seq[SweepPreset]; pairCount: int = DefaultPairCount): seq[SweepTask] =
  let total = presets.len * 2 * 2 * pairCount * 2
  result = newSeq[SweepTask](total)
  var k = 0
  for ci in 0 ..< presets.len:
    for formIdx in 0 ..< 2:
      let cl = formIdx == 1
      for p in 0 ..< pairCount:
        let seedA = SweepSeedBase + int32(p) * SweepSeedStride
        let seedB = SweepSeedBase + int32(p + pairCount) * SweepSeedStride
        # H256 vs H256 mirror: pair across two distinct seeds (slot 0 & slot 1 symmetric)
        result[k] = SweepTask(cfgIdx: ci, sp: presets[ci].sp, matchup: mkH256Mirror,
                              centerline: cl, h256Slot: 0, terrainSeed: seedA); k += 1
        result[k] = SweepTask(cfgIdx: ci, sp: presets[ci].sp, matchup: mkH256Mirror,
                              centerline: cl, h256Slot: 1, terrainSeed: seedB); k += 1
        # H256 vs H48 paired seed with exact P0/P1 slot swap
        result[k] = SweepTask(cfgIdx: ci, sp: presets[ci].sp, matchup: mkH256VsH48,
                              centerline: cl, h256Slot: 0, terrainSeed: seedA); k += 1
        result[k] = SweepTask(cfgIdx: ci, sp: presets[ci].sp, matchup: mkH256VsH48,
                              centerline: cl, h256Slot: 1, terrainSeed: seedA); k += 1

proc gridPeakRim(g: SoilGrid): float32 =
  var peak = 0.0'f32
  for i in 0 ..< GridCells:
    let d = g.height[i] - g.baseHeight[i]
    if d > peak: peak = d
  result = peak

proc countHeEvents(q: AudioQueue): int {.inline.} =
  var c = 0
  for i in 0 ..< int(q.len):
    if q.events[i].kind == evHeImpact:
      c += 1
  result = c

proc resolveWinner(w: ClientWorld): int8 {.inline.} =
  if w.winner >= 0'i8: return w.winner
  if w.gateIdx[0] > w.gateIdx[1]: return 0'i8
  if w.gateIdx[1] > w.gateIdx[0]: return 1'i8
  -1'i8

proc stepSlotInput(pol256, pol48: ptr PpoPolicy; bot: ScriptedBotPolicy;
                   w: ClientWorld; task: SweepTask; slot: int): NetInput {.inline.} =
  if task.matchup == mkH256Mirror or slot == task.h256Slot:
    decideDuelInput(pol256[], bot, w, slot)
  else:
    decideDuelInput(pol48[], bot, w, slot)

proc updateTankTelemetry(w: ClientWorld; bellyTicks, bogCur, bogMax: var array[2, int]) {.inline.} =
  for i in 0 ..< 2:
    if w.tanks[i].bellyDrag > 0.0'f32:
      bellyTicks[i] += 1
    let spd2 = w.tanks[i].vel.x * w.tanks[i].vel.x + w.tanks[i].vel.z * w.tanks[i].vel.z
    if spd2 < StallSpeedThresh * StallSpeedThresh:
      bogCur[i] += 1
      if bogCur[i] > bogMax[i]: bogMax[i] = bogCur[i]
    else:
      bogCur[i] = 0

proc runDuelEpisode*(w: var ClientWorld; task: SweepTask;
                     pol256, pol48: ptr PpoPolicy; bot: ScriptedBotPolicy;
                     maxSteps: int = MaxSweepSteps): EpisodeOutcome =
  ## Zero-heap worker hot path: mutates pre-allocated `w`, returns value `EpisodeOutcome`.
  result = default(EpisodeOutcome)
  result.cfgIdx = task.cfgIdx
  result.matchup = task.matchup
  result.centerline = task.centerline
  result.h256Slot = task.h256Slot

  initClientWorld(w, task.terrainSeed, task.centerline)
  w.soilParams = task.sp
  var aq = default(AudioQueue)
  var bellyTicks = [0, 0]
  var bogCur = [0, 0]
  var bogMax = [0, 0]
  var steps = 0

  for s in 0 ..< maxSteps:
    let inp0 = stepSlotInput(pol256, pol48, bot, w, task, 0)
    let inp1 = stepSlotInput(pol256, pol48, bot, w, task, 1)
    stepClientWorld(w, inp0, inp1, aq, isResim = false)
    result.heImpacts += countHeEvents(aq)
    resetAudioQueue(aq)
    updateTankTelemetry(w, bellyTicks, bogCur, bogMax)
    steps = s + 1
    if w.winner >= 0'i8: break

  result.steps = steps
  result.gates = w.gateIdx
  result.bellyTicks = bellyTicks
  for i in 0 ..< 2:
    let lowLap = (w.winner < 0'i8) and (w.gateIdx[i] < int32(NumCps))
    result.stalledTank[i] = (bogMax[i] >= StallStreakTicks) or lowLap
  result.stalledEp = result.stalledTank[0] or result.stalledTank[1]
  result.winner = resolveWinner(w)
  if result.winner < 0'i8: result.h256Won = -1'i8
  elif int(result.winner) == task.h256Slot: result.h256Won = 1'i8
  else: result.h256Won = 0'i8
  result.carvedVol = w.carvedTotal
  result.maxRut = w.maxRut
  result.maxRim = gridPeakRim(w.grid)
  result.finalHash = hashWorldFnv1a(w)

proc runSweepParallel*(tasks: seq[SweepTask]; pol256, pol48: ptr PpoPolicy;
                       bot: ScriptedBotPolicy; maxSteps: int = MaxSweepSteps): seq[EpisodeOutcome] =
  let n = tasks.len
  result = newSeq[EpisodeOutcome](n)
  var worlds = newSeq[ClientWorld](n)
  let wPtr = cast[ptr UncheckedArray[ClientWorld]](addr worlds[0])
  let tPtr = cast[ptr UncheckedArray[SweepTask]](addr tasks[0])
  let oPtr = cast[ptr UncheckedArray[EpisodeOutcome]](addr result[0])
  for i in `||<`(0, n, workload = CpuBound):
    oPtr[i] = runDuelEpisode(wPtr[i], tPtr[i], pol256, pol48, bot, maxSteps)

proc runSweepSerial*(tasks: seq[SweepTask]; pol256, pol48: ptr PpoPolicy;
                     bot: ScriptedBotPolicy; maxSteps: int = MaxSweepSteps): seq[EpisodeOutcome] =
  let n = tasks.len
  result = newSeq[EpisodeOutcome](n)
  var w = default(ClientWorld)
  for i in 0 ..< n:
    result[i] = runDuelEpisode(w, tasks[i], pol256, pol48, bot, maxSteps)

proc accumulateOutcome(s: var ConfigSummary; o: EpisodeOutcome;
                       bellySum, stallTankSum, stallEpSum: var int;
                       g0Sum, g1Sum: var int64;
                       carvedSum, rutSum, rimSum, heSum: var float64) =
  s.episodes += 1
  s.totalSteps += int64(o.steps)
  bellySum += o.bellyTicks[0] + o.bellyTicks[1]
  if o.stalledTank[0]: stallTankSum += 1
  if o.stalledTank[1]: stallTankSum += 1
  if o.stalledEp: stallEpSum += 1
  g0Sum += int64(o.gates[0])
  g1Sum += int64(o.gates[1])
  if o.winner == 0'i8: s.p0Wins += 1
  elif o.winner == 1'i8: s.p1Wins += 1
  else: s.draws += 1
  if o.matchup == mkH256VsH48:
    s.h256EpsVsH48 += 1
    if o.h256Won == 1'i8: s.h256WinsVsH48 += 1
  carvedSum += float64(o.carvedVol)
  rutSum += float64(o.maxRut)
  if o.maxRut > s.peakMaxRut: s.peakMaxRut = o.maxRut
  rimSum += float64(o.maxRim)
  if o.maxRim > s.peakMaxRim: s.peakMaxRim = o.maxRim
  heSum += float64(o.heImpacts)

proc summarizeConfig(preset: SweepPreset; cfgIdx: int;
                     outcomes: seq[EpisodeOutcome];
                     filterForm: int = -1; filterMatch: int = -1): ConfigSummary =
  result = default(ConfigSummary)
  result.name = preset.name
  result.sp = preset.sp
  var bellySum, stallTankSum, stallEpSum = 0
  var g0Sum, g1Sum = 0'i64
  var carvedSum, rutSum, rimSum, heSum = 0.0
  for i in 0 ..< outcomes.len:
    let o = outcomes[i]
    if o.cfgIdx != cfgIdx: continue
    if filterForm == 0 and o.centerline: continue
    if filterForm == 1 and not o.centerline: continue
    if filterMatch == 0 and o.matchup != mkH256Mirror: continue
    if filterMatch == 1 and o.matchup != mkH256VsH48: continue
    accumulateOutcome(result, o, bellySum, stallTankSum, stallEpSum,
                      g0Sum, g1Sum, carvedSum, rutSum, rimSum, heSum)
  if result.episodes > 0:
    let epF = float64(result.episodes)
    let tankTicks = float64(result.totalSteps * 2'i64)
    result.bellyTickPct = if tankTicks > 0.0: 100.0 * float64(bellySum) / tankTicks else: 0.0
    result.stalledEpPct = 100.0 * float64(stallEpSum) / epF
    result.stalledTankPct = 100.0 * float64(stallTankSum) / (epF * 2.0)
    result.meanGatesP0 = float64(g0Sum) / epF
    result.meanGatesP1 = float64(g1Sum) / epF
    result.meanGatesTotal = float64(g0Sum + g1Sum) / epF
    result.meanCarvedVol = carvedSum / epF
    result.meanMaxRut = rutSum / epF
    result.meanMaxRim = rimSum / epF
    result.meanHeImpacts = heSum / epF

proc summarizeSweep*(presets: seq[SweepPreset]; outcomes: seq[EpisodeOutcome];
                     filterForm: int = -1; filterMatch: int = -1): seq[ConfigSummary] =
  result = newSeq[ConfigSummary](presets.len)
  for ci in 0 ..< presets.len:
    result[ci] = summarizeConfig(presets[ci], ci, outcomes, filterForm, filterMatch)

proc fmtFixed(x: float64; dec: int): string =
  let neg = x < 0.0
  let ax = if neg: -x else: x
  var scale = 1.0
  for _ in 0 ..< dec: scale *= 10.0
  let scaled = int64(ax * scale + 0.5)
  let intPart = scaled div int64(scale)
  let fracPart = scaled mod int64(scale)
  var fracStr = $fracPart
  while fracStr.len < dec: fracStr = "0" & fracStr
  let pfx = if neg: "-" else: ""
  if dec == 0: pfx & $intPart else: pfx & $intPart & "." & fracStr

proc padLeft(s: string; w: int): string =
  result = s
  while result.len < w: result = " " & result

proc padRight(s: string; w: int): string =
  result = s
  while result.len < w: result = result & " "

proc printSummaryTable*(title: string; summaries: seq[ConfigSummary]) =
  echo "\n--- ", title, " ---"
  echo "Preset          | Belly% | Stall% |  Gates(P0/P1/Tot) | P0/P1/Dr | H256v48 | Carve(m3) | MaxRut(m) | MaxRim(m) | HE"
  for i in 0 ..< summaries.len:
    let s = summaries[i]
    let gStr = fmtFixed(s.meanGatesP0, 1) & "/" & fmtFixed(s.meanGatesP1, 1) & "/" & fmtFixed(s.meanGatesTotal, 1)
    let wStr = $s.p0Wins & "/" & $s.p1Wins & "/" & $s.draws
    let hStr = $s.h256WinsVsH48 & "/" & $s.h256EpsVsH48
    echo padRight(s.name, 15), " | ",
         padLeft(fmtFixed(s.bellyTickPct, 1), 6), " | ",
         padLeft(fmtFixed(s.stalledEpPct, 1), 6), " | ",
         padLeft(gStr, 17), " | ",
         padLeft(wStr, 8), " | ",
         padLeft(hStr, 7), " | ",
         padLeft(fmtFixed(s.meanCarvedVol, 1), 9), " | ",
         padLeft(fmtFixed(s.meanMaxRut, 2), 9), " | ",
         padLeft(fmtFixed(s.meanMaxRim, 2), 9), " | ",
         fmtFixed(s.meanHeImpacts, 1)

proc main() =
  var pol256 = loadPpoPolicy("assets/ppo_weights_h256_duel.bin")
  var pol48 = loadPpoPolicy("assets/ppo_weights_h48.bin")
  if not pol256.loaded or not pol48.loaded:
    echo "ERROR: failed to load PPO policy weights"
    quit(1)
  let bot = initScriptedBot()
  let presets = defaultSweepPresets()
  let tasks = buildSweepTasks(presets, DefaultPairCount)

  let t0 = getMonoTime()
  let outcomes = runSweepParallel(tasks, addr pol256, addr pol48, bot, MaxSweepSteps)
  let elapsedNs = inNanoseconds(getMonoTime() - t0)
  let elapsedSec = float64(elapsedNs) * 1e-9

  var totalSteps = 0'i64
  for i in 0 ..< outcomes.len: totalSteps += int64(outcomes[i].steps)
  let epsPerSec = float64(totalSteps) / max(1e-6, elapsedSec)

  echo "================================================================================"
  echo "SOILPARAMS ||< PARALLEL SWEEP (#110)"
  echo "Configs: ", presets.len, " | Episodes: ", tasks.len,
       " | Total env-steps: ", totalSteps,
       " | Wall: ", fmtFixed(elapsedSec, 3), "s | Throughput: ",
       fmtFixed(epsPerSec, 0), " env-steps/s"
  echo "================================================================================"

  printSummaryTable("ALL EPISODES (Side-by-Side + Centerline, H256vH256 + H256vH48)",
                    summarizeSweep(presets, outcomes, -1, -1))
  printSummaryTable("SIDE-BY-SIDE FORMATION (centerlineStart=false)",
                    summarizeSweep(presets, outcomes, 0, -1))
  printSummaryTable("CENTERLINE FORMATION (centerlineStart=true)",
                    summarizeSweep(presets, outcomes, 1, -1))
  printSummaryTable("MIRROR DUEL (H256 vs H256)",
                    summarizeSweep(presets, outcomes, -1, 0))
  printSummaryTable("CROSS-POLICY DUEL (H256 vs H48, paired P0/P1 swap)",
                    summarizeSweep(presets, outcomes, -1, 1))

when isMainModule:
  main()
