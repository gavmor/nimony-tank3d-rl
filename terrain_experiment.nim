# terrain_experiment.nim — Host-side Phase 1 & Phase 3 experiment CLI
# Build: nimony c --opt:speed --cpuPreset:x86-64-v3 -o:build/terrain_experiment terrain_experiment.nim
# Run:   ./build/terrain_experiment phase1 [numSamples=1024]
#        OPENBLAS_NUM_THREADS=1 ./build/terrain_experiment phase3 feasible.json assets/ppo_weights_h48.bin

{.passC: "-ffp-contract=off".}

import std / [cmdline, json, math, parfor, random, stats, strutils, syncio]
import tank3d_core
import terrain_config
import ppo_policy

const
  CenterZ          = float32(GridD) * 0.5'f32
  CruiseVel        = 8.0'f32
  MaxTrackVel      = 14.5'f32  # Matches MaxTrackSpeed in tank3d_core.stepTank3D
  NaiveSteerGain   = 4.5'f32
  ProbeTicks       = 300       # 10s at 30 Hz (Phase 1 diagonal crossing)
  PassTicks        = 150       # 5s straight pass (Phase 1 rut saturation)
  TargetLaps       = 5
  MaxEpTicks       = 4500      # 150s cap (30s/lap timeout)
  BinsPerSeg       = 16
  WaypointRadius   = 3.5'f32

  # Phase 1 hard viability gates
  MaxBellyRatio    = 0.05'f32
  MinFwdProgress   = 0.50'f32
  MaxFwdProgress   = 0.85'f32
  MaxEdgeChatter   = 1.25'f32
  MinRutSat        = 1.30'f32
  MaxRutSat        = 2.20'f32

  # Phase 3 Pareto eligibility gates
  MaxPpoBelly      = 0.03'f32
  MaxEdgeActionMsd = 6.0'f32
  MinSkillGapSecs  = 0.25'f32

type
  Vec2f = object
    x, z: float32

  TrackCmd = object
    leftVel, rightVel: float32

  TankDriver = concept
    proc act(d: Self; w: EnvSlot; wpIdx: int): TrackCmd

  ConstDriver = object
    vel: float32

  NaiveDriver = object
    vel, steerGain: float32

  PpoDriver = object
    policy: ptr PolicyWeights

  ProbeStats = object
    completed: bool
    ticks: int
    avgLapSecs, fwdDist, bellyRatio, edgeChatter, edgeActionMsd, lineDiv: float32

  Phase1Row = object
    id: int32
    cfg: TerrainConfig
    bellyDrag, fwdProgress, edgeChatter, rutSat, maxRut5: float32
    feasible: bool

  ParetoRow = object
    id: int32
    cfg: TerrainConfig
    ppoLapSecs, naiveLapSecs, skillGap, lineDiv: float32
    netSkillGap, netLineDiv: float32
    ppoBelly, ppoEdgeMsd, ppoFinish, naiveFinish: float32
    eligible: bool
    paretoRank: int32 # 1 = primary front, 2 = rank-2 fallback, 0 = dominated/ineligible

const
  LoopPts = [
    Vec2f(x: 10.0'f32, z: CenterZ),            # WP 0: soft strip entry
    Vec2f(x: 54.0'f32, z: CenterZ),            # WP 1: soft strip exit
    Vec2f(x: 50.0'f32, z: CenterZ + 14.0'f32), # WP 2: diagonal exit across Bezier edge
    Vec2f(x: 14.0'f32, z: CenterZ + 14.0'f32)  # WP 3: firm return -> diagonal re-entry
  ]
  TotalBins = LoopPts.len * BinsPerSeg
  FixedSeeds = [
    0x1111_2222_3333_4444'u64,
    0x5555_6666_7777_8888'u64,
    0x9999_AAAA_BBBB_CCCC'u64,
    0xDDDD_EEEE_FFFF_0001'u64
  ]

# --- Generic JSON & Recursive Flattened CSV I/O ----------------------------

proc saveJson[T](path: string; data: T) =
  var tree = toJson(data)
  try:
    writeFile(path, $tree)
  except:
    quit("ERROR: failed to write JSON to " & path)

proc loadJson[T](path: string): T =
  try:
    var tree = parseJson(readFile(path))
    result = fromJson(tree, T)
  except:
    quit("ERROR: failed to load JSON from " & path)

proc appendHeader[T: object](buf: var string; x: T; prefix = "")
proc appendRow[T: object](buf: var string; x: T)

proc appendFieldHeader[T: object](buf: var string; col: string; v: T) =
  appendHeader(buf, v, col)

proc appendFieldHeader[T: SomeNumber | bool | string](buf: var string; col: string; v: T) =
  discard v
  if buf.len > 0: buf.add(',')
  buf.add(col)

proc appendHeader[T: object](buf: var string; x: T; prefix = "") =
  for k, v in fieldPairs(x):
    let col = if prefix.len == 0: k else: prefix & "_" & k
    appendFieldHeader(buf, col, v)

proc appendFieldVal[T: object](buf: var string; v: T) =
  appendRow(buf, v)

proc appendFieldVal(buf: var string; v: int32) {.inline.} =
  if buf.len > 0: buf.add(',')
  buf.add($v)

proc appendFieldVal(buf: var string; v: float32) {.inline.} =
  if buf.len > 0: buf.add(',')
  buf.add($v)

proc appendFieldVal(buf: var string; v: bool) {.inline.} =
  if buf.len > 0: buf.add(',')
  buf.add($v)

proc appendFieldVal(buf: var string; v: string) {.inline.} =
  if buf.len > 0: buf.add(',')
  buf.add(v)

proc appendRow[T: object](buf: var string; x: T) =
  for _, v in fieldPairs(x):
    appendFieldVal(buf, v)

proc writeCsv[T: object](path: string; rows: openArray[T]) =
  var f: File
  if not open(f, path, fmWrite):
    quit("ERROR: failed to open " & path & " for writing")
  defer: f.close()
  if rows.len == 0: return
  var buf = ""
  appendHeader(buf, rows[0])
  f.writeLine(buf)
  for i in 0 ..< rows.len:
    buf.setLen(0)
    appendRow(buf, rows[i])
    f.writeLine(buf)

# --- tank3d_core.nim Adapter Hooks -----------------------------------------

proc resetWorld(e: var EnvSlot; seed: uint64) =
  e = default(EnvSlot)
  e.rng = seed
  e.domainRand = 0'i32
  initFlatSoil(e.grid, 2.0'f32)

proc setTankPose(e: var EnvSlot; x, z, yaw: float32) =
  ## Places tank at (x, z) with heading `yaw` radians from +X toward +Z:
  ## fwd = (cos(yaw), 0, sin(yaw)) under tank3d_core's right-handed Y-up Quat.
  var h, soft, rut = 0.0'f32
  sampleSoilObs(e.grid, x, z, h, soft, rut)
  let halfY = -0.5 * float64(yaw)
  e.tank = Tank3D(
    pos: v3(x, h + 1.05'f32, z),
    vel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    q: Quat(x: 0.0'f32, y: float32(sin(halfY)), z: 0.0'f32, w: float32(cos(halfY))),
    angVel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    leftSpin: 0.0'f32, rightSpin: 0.0'f32,
    bellyDrag: 0.0'f32, avgRutUnder: 0.0'f32,
    flipped: false
  )

proc stepTank(e: var EnvSlot; leftTargetVel, rightTargetVel: float32) {.inline.} =
  stepTank3D(e.grid, e.tank, leftTargetVel / MaxTrackVel, rightTargetVel / MaxTrackVel,
             e.carvedTotal, e.maxRut, SoftStripSoilParams)

func maxRutInStrip(soil: SoilGrid): float32 =
  result = 0.0'f32
  for i in 0 ..< GridCells:
    if soil.rutDepth[i] > result:
      result = soil.rutDepth[i]

# --- Drivers (Static Dispatch via TankDriver Concept) ----------------------

func wrapAngle(a: float32): float32 {.inline.} =
  let piF = float32(PI)
  let twoPi = 2.0'f32 * piF
  result = a
  while result > piF:  result -= twoPi
  while result < -piF: result += twoPi

func tankYawXZ(t: Tank3D): float32 {.inline.} =
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  float32(arctan2(float64(fwd.z), float64(fwd.x)))

proc act(d: ConstDriver; w: EnvSlot; wpIdx: int): TrackCmd {.inline.} =
  TrackCmd(leftVel: d.vel, rightVel: d.vel)

proc act(d: NaiveDriver; w: EnvSlot; wpIdx: int): TrackCmd {.inline.} =
  let tgt = LoopPts[wpIdx]
  let desired = float32(arctan2(float64(tgt.z - w.tank.pos.z), float64(tgt.x - w.tank.pos.x)))
  let err = wrapAngle(desired - tankYawXZ(w.tank))
  let base = d.vel * clampF(float32(cos(float64(err))), 0.15'f32, 1.0'f32)
  let turn = clampF(err * d.steerGain, -d.vel, d.vel)
  # +err turns toward +Z (tank right), requiring faster left track than right track
  TrackCmd(leftVel: clampF(base + turn, -d.vel, d.vel),
           rightVel: clampF(base - turn, -d.vel, d.vel))

proc act(d: PpoDriver; w: EnvSlot; wpIdx: int): TrackCmd {.inline.} =
  var obs = default(array[DuelObsDim, float32])
  let nextWp = (wpIdx + 1) mod LoopPts.len
  buildRaceObs(w.grid, w.tank, LoopPts[wpIdx].x, LoopPts[wpIdx].z,
               LoopPts[nextWp].x, LoopPts[nextWp].z, obs)
  let a = inferDeterministic(d.policy[], obs)
  TrackCmd(leftVel: a[0], rightVel: a[1])

# --- Shared Probe Runner (Open-Loop when targetLaps == 0, Closed-Loop > 0) -

func hypotF(a, b: float32): float32 {.inline.} =
  float32(sqrt(float64(a * a + b * b)))

func projectToBin(x, z: float32; segIdx: int): tuple[bin: int, lat: float32] {.inline.} =
  let a = LoopPts[segIdx]
  let b = LoopPts[(segIdx + 1) mod LoopPts.len]
  let dx = b.x - a.x
  let dz = b.z - a.z
  let segLen = max(hypotF(dx, dz), 1e-4'f32)
  let tx = dx / segLen
  let tz = dz / segLen
  let px = x - a.x
  let pz = z - a.z
  let along = clampF(px * tx + pz * tz, 0.0'f32, segLen)
  let localBin = int(clampF((along / segLen) * float32(BinsPerSeg), 0.0'f32, float32(BinsPerSeg - 1)))
  result = (segIdx * BinsPerSeg + localBin, (-tz * px) + (tx * pz))

proc sampleEdgeMetrics(t: Tank3D; cfg: TerrainConfig; cmd, prev: TrackCmd;
                       ticks: int; chatter, edgeAct: var RunningStat) {.inline.} =
  let halfCore = cfg.stripWidth * 0.5'f32
  let distZ = abs(t.pos.z - CenterZ)
  if distZ >= halfCore and distZ <= halfCore + cfg.edgeWidth:
    chatter.push(float64(hypotF(t.angVel.x, t.angVel.z)))
    if ticks > 1:
      let dl = cmd.leftVel - prev.leftVel
      let dr = cmd.rightVel - prev.rightVel
      edgeAct.push(float64(dl * dl + dr * dr))

proc stepClosedLoop(p: Vec3; targetLaps: int; wpIdx, lap: var int;
                    lapEarly, lapLate: var array[TotalBins, RunningStat]) {.inline.} =
  # Compare two flying laps (Lap 2 vs final lap) to eliminate standing-start artifacts.
  let refLap = if targetLaps >= 3: 1 else: 0
  if lap == refLap or lap == targetLaps - 1:
    let seg = (wpIdx + LoopPts.len - 1) mod LoopPts.len
    let proj = projectToBin(p.x, p.z, seg)
    if lap == refLap: lapEarly[proj.bin].push(float64(proj.lat))
    else: lapLate[proj.bin].push(float64(proj.lat))
  let tgt = LoopPts[wpIdx]
  if hypotF(tgt.x - p.x, tgt.z - p.z) <= WaypointRadius:
    wpIdx = (wpIdx + 1) mod LoopPts.len
    if wpIdx == 1:
      lap += 1

proc computeLineDiv(lapEarly, lapLate: array[TotalBins, RunningStat]): float32 =
  var divStat = default(RunningStat)
  for b in 0 ..< TotalBins:
    if lapEarly[b].n > 0 and lapLate[b].n > 0:
      divStat.push(abs(lapLate[b].mean() - lapEarly[b].mean()))
  if divStat.n > 0: float32(divStat.mean()) else: 0.0'f32

proc runProbe[D: TankDriver](
  driver: D; cfg: TerrainConfig; seed: uint64;
  targetLaps, maxTicks: int; startX, startZ, startYaw: float32
): ProbeStats =
  var w = default(EnvSlot)
  resetWorld(w, seed)
  initSoftStrip(w.grid, cfg, CenterZ)
  setTankPose(w, startX, startZ, startYaw)

  var chatter, edgeAct = default(RunningStat)
  var lapEarly, lapLate = default(array[TotalBins, RunningStat])
  var lap, bellyTicks, ticks = 0
  var wpIdx = 1
  var prev = default(TrackCmd)
  let closedLoop = targetLaps > 0

  let stopX = float32(GridW - 6)
  while ticks < maxTicks and (not closedLoop or lap < targetLaps):
    let cmd = driver.act(w, wpIdx)
    stepTank(w, cmd.leftVel, cmd.rightVel)
    ticks += 1
    if w.tank.bellyDrag > 0.0'f32:
      bellyTicks += 1
    sampleEdgeMetrics(w.tank, cfg, cmd, prev, ticks, chatter, edgeAct)
    prev = cmd
    if closedLoop:
      stepClosedLoop(w.tank.pos, targetLaps, wpIdx, lap, lapEarly, lapLate)
    elif w.tank.pos.x >= stopX:
      break

  ProbeStats(
    completed:     not closedLoop or lap >= targetLaps,
    ticks:         ticks,
    avgLapSecs:    (float32(ticks) * Dt) / float32(max(targetLaps, 1)),
    fwdDist:       w.tank.pos.x - startX,
    bellyRatio:    float32(bellyTicks) / float32(max(ticks, 1)),
    edgeChatter:   if chatter.n > 1: float32(chatter.variance()) else: 0.0'f32,
    edgeActionMsd: if edgeAct.n > 0: float32(edgeAct.mean()) else: 0.0'f32,
    lineDiv:       if closedLoop: computeLineDiv(lapEarly, lapLate) else: 0.0'f32
  )

# --- Phase 1: LHS Feasibility Sweep ----------------------------------------

proc sampleLhsDim(rng: var Rand; perm: var seq[int]; lo, hi: float32; outCol: var seq[float32]) =
  rng.shuffle(perm)
  let n = perm.len
  let span = hi - lo
  let invN = 1.0'f32 / float32(n)
  for i in 0 ..< n:
    let u = (float32(perm[i]) + float32(rng.rand(1.0))) * invN
    outCol[i] = lo + u * span

proc generateLHS(n: int; seed: int64): seq[TerrainConfig] =
  var rng = initRand(seed)
  result = newSeq[TerrainConfig](n)
  var perm = newSeq[int](n)
  for i in 0 ..< n: perm[i] = i
  var col = newSeq[float32](n)

  sampleLhsDim(rng, perm, 4.0'f32, 16.0'f32, col)
  for i in 0 ..< n: result[i].stripWidth = col[i]
  sampleLhsDim(rng, perm, 1.0'f32, 6.0'f32, col)
  for i in 0 ..< n: result[i].edgeWidth = col[i]
  sampleLhsDim(rng, perm, 0.02'f32, 0.75'f32, col)
  for i in 0 ..< n: result[i].peakSoftness = col[i]
  sampleLhsDim(rng, perm, 0.05'f32, 0.95'f32, col)
  for i in 0 ..< n: result[i].edgeBezierP1 = col[i]
  sampleLhsDim(rng, perm, 0.05'f32, 0.95'f32, col)
  for i in 0 ..< n: result[i].edgeBezierP2 = col[i]

  for i in 0 ..< n:
    if result[i].edgeBezierP1 > result[i].edgeBezierP2:
      let tmp = result[i].edgeBezierP1
      result[i].edgeBezierP1 = result[i].edgeBezierP2
      result[i].edgeBezierP2 = tmp

proc measureRutSat(cfg: TerrainConfig; maxRut5Out: var float32): float32 =
  var w = default(EnvSlot)
  resetWorld(w, 1337'u64)
  initSoftStrip(w.grid, cfg, CenterZ)
  let stopX = float32(GridW - 6)
  var rut1 = 0.0'f32
  for pass in 1 .. 5:
    setTankPose(w, x = 4.0'f32, z = CenterZ, yaw = 0.0'f32)
    for tick in 0 ..< PassTicks:
      stepTank(w, CruiseVel, CruiseVel)
      if w.tank.pos.x >= stopX:
        break
    if pass == 1:
      rut1 = maxRutInStrip(w.grid)
  let rut5 = maxRutInStrip(w.grid)
  maxRut5Out = rut5
  if rut1 > 1e-4'f32: rut5 / rut1 else: 0.0'f32

proc evalPhase1(id: int; cfg: TerrainConfig): Phase1Row =
  let startZ = CenterZ - (cfg.stripWidth * 0.5'f32) - cfg.edgeWidth
  let p = runProbe(ConstDriver(vel: CruiseVel), cfg, 1337'u64,
                   targetLaps = 0, maxTicks = ProbeTicks,
                   startX = 4.0'f32, startZ = startZ, startYaw = 0.35'f32)
  let fwdProg = p.fwdDist / (CruiseVel * float32(max(p.ticks, 1)) * Dt)
  var maxRut5 = 0.0'f32
  let rutSat = measureRutSat(cfg, maxRut5)
  Phase1Row(
    id: int32(id), cfg: cfg,
    bellyDrag: p.bellyRatio, fwdProgress: fwdProg,
    edgeChatter: p.edgeChatter, rutSat: rutSat, maxRut5: maxRut5,
    feasible: p.bellyRatio <= MaxBellyRatio and
              fwdProg >= MinFwdProgress and fwdProg <= MaxFwdProgress and
              p.edgeChatter <= MaxEdgeChatter and
              rutSat >= MinRutSat and rutSat <= MaxRutSat
  )

proc runPhase1(numSamples: int) =
  let configs = generateLHS(numSamples, seed = 0xCAFEBABE'i64)
  var rows = newSeq[Phase1Row](numSamples)
  let cfgPtr = cast[ptr UncheckedArray[TerrainConfig]](addr configs[0])
  let rowPtr = cast[ptr UncheckedArray[Phase1Row]](addr rows[0])
  for i in `||<`(0, numSamples, workload = CpuBound):
    rowPtr[i] = evalPhase1(i, cfgPtr[i])

  var feasible: seq[TerrainConfig] = @[]
  for i in 0 ..< rows.len:
    if rows[i].feasible:
      feasible.add(rows[i].cfg)
  saveJson("feasible.json", feasible)
  writeCsv("phase1_all.csv", rows)
  echo "Phase 1: ", feasible.len, "/", numSamples, " feasible -> feasible.json, phase1_all.csv"

# --- Phase 3: Frozen DR-PPO vs. Naive Pareto Sweep -------------------------

proc evalPhase3(id: int; cfg: TerrainConfig; weights: ptr PolicyWeights): ParetoRow =
  let naive = NaiveDriver(vel: CruiseVel, steerGain: NaiveSteerGain)
  let ppo   = PpoDriver(policy: weights)
  var pLap, nLap, pDiv, pBelly, pEdge = default(RunningStat)
  var pDone, nDone = 0

  for s in 0 ..< FixedSeeds.len:
    let seed = FixedSeeds[s]
    let z0 = LoopPts[0].z + (float32(s) - 1.5'f32) * 0.35'f32
    let pr = runProbe(ppo,   cfg, seed, TargetLaps, MaxEpTicks, LoopPts[0].x, z0, 0.0'f32)
    let nr = runProbe(naive, cfg, seed, TargetLaps, MaxEpTicks, LoopPts[0].x, z0, 0.0'f32)
    pLap.push(float64(pr.avgLapSecs)); nLap.push(float64(nr.avgLapSecs))
    pDiv.push(float64(pr.lineDiv)); pBelly.push(float64(pr.bellyRatio)); pEdge.push(float64(pr.edgeActionMsd))
    if pr.completed: pDone += 1
    if nr.completed: nDone += 1

  let gap = float32(nLap.mean() - pLap.mean())
  let belly = float32(pBelly.mean())
  let edgeMsd = float32(pEdge.mean())
  ParetoRow(
    id: int32(id), cfg: cfg,
    ppoLapSecs: float32(pLap.mean()), naiveLapSecs: float32(nLap.mean()),
    skillGap: gap, lineDiv: float32(pDiv.mean()),
    ppoBelly: belly, ppoEdgeMsd: edgeMsd,
    ppoFinish: float32(pDone) / float32(FixedSeeds.len),
    naiveFinish: float32(nDone) / float32(FixedSeeds.len),
    eligible: pDone == FixedSeeds.len and belly <= MaxPpoBelly and
              edgeMsd <= MaxEdgeActionMsd and gap >= MinSkillGapSecs
  )

const
  RigidControlCfg = TerrainConfig(
    stripWidth: 0.0'f32, edgeWidth: 0.0'f32, peakSoftness: 0.0'f32,
    edgeBezierP1: 0.5'f32, edgeBezierP2: 0.5'f32
  )

proc applyRigidBaseline(rows: var openArray[ParetoRow]; base: ParetoRow) =
  for i in 0 ..< rows.len:
    rows[i].netSkillGap = rows[i].skillGap - base.skillGap
    rows[i].netLineDiv = rows[i].lineDiv - base.lineDiv

func dominates(a, b: ParetoRow): bool {.inline.} =
  a.netSkillGap >= b.netSkillGap and a.netLineDiv >= b.netLineDiv and
    (a.netSkillGap > b.netSkillGap or a.netLineDiv > b.netLineDiv)

func isDominatedAtRank(rows: openArray[ParetoRow]; i, rank: int): bool =
  for j in 0 ..< rows.len:
    if j != i and rows[j].eligible and (rows[j].paretoRank == 0 or rows[j].paretoRank >= int32(rank)):
      if dominates(rows[j], rows[i]):
        return true
  result = false

proc markPareto(rows: var openArray[ParetoRow]; maxRank = 2) =
  for rank in 1 .. maxRank:
    for i in 0 ..< rows.len:
      if rows[i].eligible and rows[i].paretoRank == 0:
        if not isDominatedAtRank(rows, i, rank):
          rows[i].paretoRank = int32(rank)

proc selectFinalists(rows: openArray[ParetoRow]; rank1Count: var int): seq[ParetoRow] =
  var rank1: seq[ParetoRow] = @[]
  var top2: seq[ParetoRow] = @[]
  for i in 0 ..< rows.len:
    if rows[i].paretoRank == 1'i32:
      rank1.add(rows[i])
      top2.add(rows[i])
    elif rows[i].paretoRank == 2'i32:
      top2.add(rows[i])
  rank1Count = rank1.len
  result = if rank1.len >= 4: rank1 else: top2

proc runPhase3(feasiblePath, weightsPath: string) =
  let configs = loadJson[seq[TerrainConfig]](feasiblePath)
  var weights = loadPolicyWeights(weightsPath)
  if not weights.loaded:
    quit("ERROR: failed to load PPO weights from " & weightsPath)
  let wPtr = addr weights
  let rigidBase = evalPhase3(-1, RigidControlCfg, wPtr)
  var rows = newSeq[ParetoRow](configs.len)
  if configs.len > 0:
    let cfgPtr = cast[ptr UncheckedArray[TerrainConfig]](addr configs[0])
    let rowPtr = cast[ptr UncheckedArray[ParetoRow]](addr rows[0])
    for i in `||<`(0, configs.len, workload = CpuBound):
      rowPtr[i] = evalPhase3(i, cfgPtr[i], wPtr)

  applyRigidBaseline(rows, rigidBase)
  markPareto(rows, maxRank = 2)
  var rank1Len = 0
  let finalists = selectFinalists(rows, rank1Len)
  var finalCfgs: seq[TerrainConfig] = @[]
  for i in 0 ..< finalists.len:
    finalCfgs.add(finalists[i].cfg)
  saveJson("pareto.json", finalCfgs)
  writeCsv("phase3_all.csv", rows)
  writeCsv("pareto_front.csv", finalists)
  echo "Rigid control (S=0): ppoLap=", rigidBase.ppoLapSecs,
       "s, naiveLap=", rigidBase.naiveLapSecs,
       "s, baseSkillGap=", rigidBase.skillGap,
       "s, baseLineDiv=", rigidBase.lineDiv, "m"
  echo "Phase 3: ", configs.len, " evaluated, ", rank1Len, " rank-1, ",
       finalists.len, " saved -> pareto.json"

proc parseNumSamples(arg: string): int =
  try:
    result = parseInt(arg)
  except:
    quit("ERROR: invalid numSamples '" & arg & "'")

proc main() =
  let cmd = if paramCount() >= 1: paramStr(1) else: ""
  case cmd
  of "phase1":
    let n = if paramCount() >= 2: parseNumSamples(paramStr(2)) else: 1024
    runPhase1(n)
  of "phase3":
    if paramCount() < 3:
      quit("Usage: terrain_experiment phase3 <feasible.json> <weights.bin>")
    runPhase3(paramStr(2), paramStr(3))
  else:
    quit("Usage:\n  terrain_experiment phase1 [numSamples=1024]\n  terrain_experiment phase3 <feasible.json> <weights.bin>")

main()
