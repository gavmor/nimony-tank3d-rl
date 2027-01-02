## Stress Test #2: MuJoCo 4.2.0 C-API + Live-Deforming Heightfield + Rollback + std/parfor
## Strict non-nil pointers (zero `lenientnils`); verification invariants exit non-zero on failure.

import std/[syncio, monotimes, parfor, threadpool, math, cmdline, strutils]
import mujoco

proc pthread_self(): uint64 {.importc: "pthread_self", header: "<pthread.h>".}

const
  DefaultXmlPath = "tank_terrain.xml"
  ChassisBodyName = "chassis"
  NumEnvs = 64
  NumWheels = 4
  WheelBodyNames: array[NumWheels, cstring] = [
    "wheel_fl".cstring, "wheel_fr".cstring, "wheel_rl".cstring, "wheel_rr".cstring
  ]
  WheelRadius = 0.35
  InitHeight = 0.5'f32
  RutDelta = 0.002'f32
  BermDelta = 0.001'f32
  RutFloor = 0.25'f32
  BermCap = 0.75'f32
  RollbackConstHorizon = 8
  RollbackVarHorizon = 24
  RollbackExactTol = 0.0

type
  CliConfig = object
    xmlPath: string
    faultVel: bool
    faultNan: bool
    faultRut: bool
    faultParallel: bool
    skipBench: bool
    showHelp: bool

  SceneBodies = object
    chassisId: cint
    wheelIds: array[NumWheels, cint]

  Env = object
    m: ptr mjModel
    d: ptr mjData
    bodies: SceneBodies

  HfieldStats = object
    minH: float64
    maxH: float64
    changed: int
    outOfRange: int

  DiffResult = object
    maxAbs: float64
    nonFinite: int

  ReplayCheck = object
    qpos: DiffResult
    qvel: DiffResult
    integ: DiffResult
    hfield: DiffResult
    ok: bool

  RollbackBuffers = object
    hfieldSnap: seq[cfloat]
    refHfield: seq[cfloat]
    stateIntegSnap: seq[mjtNum]
    refStateInteg: seq[mjtNum]
    gotStateInteg: seq[mjtNum]
    statePhysSnap: seq[mjtNum]
    refQpos: seq[mjtNum]
    refQvel: seq[mjtNum]
    hfieldBytes: int
    nStateInteg: int
    nStatePhys: int

func isFiniteF64(x: float64): bool {.inline.} =
  let c = classify(x)
  c != fcNan and c != fcInf and c != fcNegInf

proc clamp01(v: cfloat): cfloat {.inline.} =
  if v < 0.0'f32: 0.0'f32
  elif v > 1.0'f32: 1.0'f32
  else: v

proc clampInt(v, lo, hi: int): int {.inline.} =
  if v < lo: lo
  elif v > hi: hi
  else: v

proc initFlatTerrain(m: ptr mjModel) =
  let n = int(m.nhfielddata)
  for i in 0 ..< n:
    m.hfield_data[i] = InitHeight

proc displaceBerm(hdata: ptr UncheckedArray[cfloat]; nrow, ncol, cx, cy: int;
                  dxOut, dyOut: float64; bermDelta: cfloat) {.inline.} =
  var bermX = cx
  var bermY = cy
  if abs(dyOut) >= abs(dxOut):
    bermY = if dyOut >= 0.0: cy + 1 else: cy - 1
  else:
    bermX = if dxOut >= 0.0: cx + 1 else: cx - 1
  if bermX >= 0 and bermX < ncol and bermY >= 0 and bermY < nrow:
    let bIdx = bermY * ncol + bermX
    var bh = hdata[bIdx] + bermDelta
    if bh > BermCap: bh = BermCap
    hdata[bIdx] = clamp01(bh)

proc applySoilRutting(m: ptr mjModel; d: ptr mjData; bodies: SceneBodies;
                      rutDelta = RutDelta; bermDelta = BermDelta) {.inline.} =
  let nrow = int(m.hfield_nrow[0])
  let ncol = int(m.hfield_ncol[0])
  let rx = m.hfield_size[0]
  let ry = m.hfield_size[1]
  let zTop = m.hfield_size[2]
  let invSpanX = float64(ncol - 1) / (2.0 * rx)
  let invSpanY = float64(nrow - 1) / (2.0 * ry)
  let hdata = m.hfield_data
  let chassisX = d.xpos[int(bodies.chassisId) * 3 + 0]
  let chassisY = d.xpos[int(bodies.chassisId) * 3 + 1]

  for w in 0 ..< NumWheels:
    let bid = int(bodies.wheelIds[w])
    let wx = d.xpos[bid * 3 + 0]
    let wy = d.xpos[bid * 3 + 1]
    let wz = d.xpos[bid * 3 + 2]
    let cx = clampInt(int((wx + rx) * invSpanX + 0.5), 0, ncol - 1)
    let cy = clampInt(int((wy + ry) * invSpanY + 0.5), 0, nrow - 1)
    let idx = cy * ncol + cx
    let cellH = hdata[idx]
    if wz - WheelRadius <= float64(cellH) * zTop + 0.06 and cellH > RutFloor:
      var nextH = cellH - rutDelta
      if nextH < RutFloor: nextH = RutFloor
      hdata[idx] = clamp01(nextH)
      displaceBerm(hdata, nrow, ncol, cx, cy, wx - chassisX, wy - chassisY, bermDelta)

proc setDrive(d: ptr mjData; leftCtrl, rightCtrl: float64) {.inline.} =
  d.ctrl[0] = leftCtrl   # FL
  d.ctrl[1] = rightCtrl  # FR
  d.ctrl[2] = leftCtrl   # RL
  d.ctrl[3] = rightCtrl  # RR

proc hfieldStats(m: ptr mjModel): HfieldStats =
  let n = int(m.nhfielddata)
  result = HfieldStats(minH: 1e9, maxH: -1e9, changed: 0, outOfRange: 0)
  for i in 0 ..< n:
    let v = float64(m.hfield_data[i])
    if not isFiniteF64(v):
      inc result.outOfRange
    else:
      if v < result.minH: result.minH = v
      if v > result.maxH: result.maxH = v
      if v < 0.0 or v > 1.0: inc result.outOfRange
      if v != float64(InitHeight): inc result.changed

proc totalWheelForceZ(m: ptr mjModel; d: ptr mjData; wheelIds: array[NumWheels, cint]): float64 =
  mj_rnePostConstraint(m, d)
  var sum = 0.0
  for w in 0 ..< NumWheels:
    let bid = int(wheelIds[w])
    # cfrc_ext is [torque_x, torque_y, torque_z, force_x, force_y, force_z]
    sum += d.cfrc_ext[bid * 6 + 5]
  sum

proc compareArrayNum(a, b: ptr UncheckedArray[mjtNum]; n: int): DiffResult =
  result = default(DiffResult)
  for i in 0 ..< n:
    let va = float64(a[i])
    let vb = float64(b[i])
    if not isFiniteF64(va) or not isFiniteF64(vb):
      inc result.nonFinite
    else:
      var diff = va - vb
      if diff < 0.0: diff = -diff
      if not isFiniteF64(diff): inc result.nonFinite
      elif diff > result.maxAbs: result.maxAbs = diff

proc compareArrayF32(a, b: ptr UncheckedArray[cfloat]; n: int): DiffResult =
  result = default(DiffResult)
  for i in 0 ..< n:
    let va = float64(a[i])
    let vb = float64(b[i])
    if not isFiniteF64(va) or not isFiniteF64(vb):
      inc result.nonFinite
    else:
      var diff = va - vb
      if diff < 0.0: diff = -diff
      if not isFiniteF64(diff): inc result.nonFinite
      elif diff > result.maxAbs: result.maxAbs = diff

proc diffOk(r: DiffResult; tol: float64): bool {.inline.} =
  r.nonFinite == 0 and isFiniteF64(r.maxAbs) and r.maxAbs <= tol

proc fmtDiff(r: DiffResult): string =
  if r.nonFinite > 0: "NON-FINITE(" & $r.nonFinite & ")"
  else: $r.maxAbs

proc fmtF(x: float64; decimals = 2): string =
  if not isFiniteF64(x):
    return "NON-FINITE"
  var neg = false
  var v = x
  if v < 0.0:
    neg = true
    v = -v
  var scale = 1.0
  for _ in 0 ..< decimals:
    scale *= 10.0
  let scaled = int64(v * scale + 0.5)
  let scaleI = int64(scale)
  let whole = scaled div scaleI
  let frac = scaled mod scaleI
  result = if neg: "-" else: ""
  result.add($whole)
  if decimals > 0:
    result.add('.')
    var fStr = $frac
    while fStr.len < decimals:
      fStr = "0" & fStr
    result.add(fStr)

proc printUsage() =
  echo "Usage: bench_mujoco [options]"
  echo "  --xml:<path>      Load alternate MuJoCo XML scene (default: tank_terrain.xml)"
  echo "  --skip-bench      Run correctness verifications only (skip timing loops)"
  echo "  --fault-vel       Fault-inject velocity-only mismatch in rollback replay"
  echo "  --fault-nan       Fault-inject IEEE-754 NaN into rollback state & heightfield"
  echo "  --fault-rut       Fault-inject disabled rutting in live soil verification"
  echo "  --fault-parallel  Fault-inject post-parallel heightfield/chassis corruption"
  echo "  --help, -h        Show this help message"

proc applyCliArg(arg: string; cfg: var CliConfig): bool =
  if arg.startsWith("--xml:"):
    cfg.xmlPath = arg[6 .. ^1]
    return cfg.xmlPath.len > 0
  case arg
  of "--fault-vel": cfg.faultVel = true
  of "--fault-nan": cfg.faultNan = true
  of "--fault-rut": cfg.faultRut = true
  of "--fault-parallel": cfg.faultParallel = true
  of "--skip-bench": cfg.skipBench = true
  of "--help", "-h": cfg.showHelp = true
  else:
    echo "ERROR: unknown argument '", arg, "'"
    return false
  true

proc parseCli(cfg: var CliConfig): bool =
  cfg = CliConfig(xmlPath: DefaultXmlPath)
  for i in 1 .. paramCount():
    let arg = paramStr(i)
    if not applyCliArg(arg, cfg):
      printUsage()
      return false
  true

proc validateSceneStructure(m: ptr mjModel): bool =
  result = true
  if m.nhfield < 1 or m.nhfielddata < 1:
    echo "ERROR: scene requires at least 1 heightfield with data (nhfield=",
         m.nhfield, ", nhfielddata=", m.nhfielddata, ")"
    result = false
  if m.nu < NumWheels:
    echo "ERROR: scene requires at least ", NumWheels, " actuators (nu=", m.nu, ")"
    result = false

proc resolveSceneBodies(m: ptr mjModel; bodies: var SceneBodies): bool =
  result = true
  let cid = mj_name2id(m, mjOBJ_BODY, ChassisBodyName.cstring)
  if cid < 0 or int64(cid) >= m.nbody:
    echo "ERROR: required body '", ChassisBodyName,
         "' not found in scene (mj_name2id returned ", cid, ")"
    result = false
  else:
    bodies.chassisId = cid

  for w in 0 ..< NumWheels:
    let wid = mj_name2id(m, mjOBJ_BODY, WheelBodyNames[w])
    if wid < 0 or int64(wid) >= m.nbody:
      echo "ERROR: required body '", WheelBodyNames[w],
           "' not found in scene (mj_name2id returned ", wid, ")"
      result = false
    else:
      bodies.wheelIds[w] = wid

proc deformLeftTrack(m: ptr mjModel; d: ptr mjData; wheelIds: array[NumWheels, cint]) =
  let nrow = int(m.hfield_nrow[0])
  let ncol = int(m.hfield_ncol[0])
  let rx = m.hfield_size[0]
  let ry = m.hfield_size[1]
  let invX = float64(ncol - 1) / (2.0 * rx)
  let invY = float64(nrow - 1) / (2.0 * ry)
  for w in [0, 2]:
    let bid = int(wheelIds[w])
    let cx = clampInt(int((d.xpos[bid * 3 + 0] + rx) * invX + 0.5), 0, ncol - 1)
    let cy = clampInt(int((d.xpos[bid * 3 + 1] + ry) * invY + 0.5), 0, nrow - 1)
    let idx = cy * ncol + cx
    m.hfield_data[idx] = clamp01(max(RutFloor, m.hfield_data[idx] - 0.004'f32))

proc runAsymmetricRutting(masterModel: ptr mjModel; bodies: SceneBodies;
                          faultRut: bool; flZ, frZ: var float64): bool =
  let mOpt = mj_copyModel(nil, masterModel)
  if mOpt == nil:
    echo "ERROR: mj_copyModel failed in asymmetric rutting check"
    return false
  let dOpt = mj_makeData(mOpt)
  if dOpt == nil:
    mj_deleteModel(mOpt)
    echo "ERROR: mj_makeData failed in asymmetric rutting check"
    return false
  initFlatTerrain(mOpt)
  for _ in 1 .. 300:
    setDrive(dOpt, 0.50, 0.50)
    mj_step(mOpt, dOpt)
    if not faultRut:
      deformLeftTrack(mOpt, dOpt, bodies.wheelIds)
  flZ = dOpt.xpos[int(bodies.wheelIds[0]) * 3 + 2]
  frZ = dOpt.xpos[int(bodies.wheelIds[1]) * 3 + 2]
  mj_deleteData(dOpt)
  mj_deleteModel(mOpt)
  true

proc logRuttingStep(s: int; mRigid, mRut: ptr mjModel; dRigid, dRut: ptr mjData;
                    bodies: SceneBodies; dzMm: float64) =
  let cid = int(bodies.chassisId)
  let fzR = totalWheelForceZ(mRigid, dRigid, bodies.wheelIds)
  let fzD = totalWheelForceZ(mRut, dRut, bodies.wheelIds)
  let zR = dRigid.xpos[cid * 3 + 2]
  let zD = dRut.xpos[cid * 3 + 2]
  let xR = dRigid.xpos[cid * 3 + 0]
  let xD = dRut.xpos[cid * 3 + 0]
  echo "  step=", s,
       " | rigid: x=", fmtF(xR, 3), "m z=", fmtF(zR, 4), "m ncon=", dRigid.ncon, " wheelFz=", fmtF(fzR, 1), "N",
       " | rutted: x=", fmtF(xD, 3), "m z=", fmtF(zD, 4), "m ncon=", dRut.ncon, " wheelFz=", fmtF(fzD, 1), "N",
       " | dz=", fmtF(dzMm, 2), "mm dx=", fmtF(xD - xR, 3), "m"

proc evalRuttingInvariants(st: HfieldStats; avgDzMm, minDzMm, flZ, frZ, dxFinal: float64): bool =
  let hfieldOk = st.minH < 0.48 and st.maxH > 0.51 and st.outOfRange == 0
  let sinkOk = isFiniteF64(avgDzMm) and avgDzMm < -25.0 and isFiniteF64(minDzMm) and minDzMm < -40.0
  let tiltOk = isFiniteF64(flZ) and isFiniteF64(frZ) and (flZ - frZ) < -0.05
  let dragOk = isFiniteF64(dxFinal) and abs(dxFinal) > 0.1
  result = hfieldOk and sinkOk and tiltOk and dragOk
  if not result:
    echo "  FAIL [rutting]: hfieldOk=", hfieldOk, " sinkOk=", sinkOk,
         " tiltOk=", tiltOk, " dragOk=", dragOk

proc verifyLiveRutting(masterModel: ptr mjModel; bodies: SceneBodies; faultRut: bool): bool =
  echo "=== 1. Live Soil-Rutting Verification (Rigid vs Deforming 64x48 Heightfield) ==="
  let mRigid = mj_copyModel(nil, masterModel)
  let mRut = mj_copyModel(nil, masterModel)
  if mRigid == nil or mRut == nil:
    if mRigid != nil: mj_deleteModel(mRigid)
    if mRut != nil: mj_deleteModel(mRut)
    echo "ERROR: mj_copyModel failed in verifyLiveRutting"
    return false
  let dRigid = mj_makeData(mRigid)
  let dRut = mj_makeData(mRut)
  if dRigid == nil or dRut == nil:
    if dRigid != nil: mj_deleteData(dRigid)
    if dRut != nil: mj_deleteData(dRut)
    mj_deleteModel(mRut)
    mj_deleteModel(mRigid)
    echo "ERROR: mj_makeData failed in verifyLiveRutting"
    return false

  initFlatTerrain(mRigid)
  initFlatTerrain(mRut)
  const Steps = 500
  var minDzMm = 0.0
  var sumDzMm = 0.0
  let cid = int(bodies.chassisId)
  for s in 1 .. Steps:
    setDrive(dRigid, 0.55, 0.55)
    mj_step(mRigid, dRigid)
    setDrive(dRut, 0.55, 0.55)
    mj_step(mRut, dRut)
    if not faultRut:
      applySoilRutting(mRut, dRut, bodies)
    let dzMm = (dRut.xpos[cid * 3 + 2] - dRigid.xpos[cid * 3 + 2]) * 1000.0
    if dzMm < minDzMm: minDzMm = dzMm
    sumDzMm += dzMm
    if s mod 100 == 0:
      logRuttingStep(s, mRigid, mRut, dRigid, dRut, bodies, dzMm)

  var flZ = 0.0
  var frZ = 0.0
  let asymAllocOk = runAsymmetricRutting(masterModel, bodies, faultRut, flZ, frZ)
  let st = hfieldStats(mRut)
  let dzFinal = dRut.xpos[cid * 3 + 2] - dRigid.xpos[cid * 3 + 2]
  let dxFinal = dRut.xpos[cid * 3 + 0] - dRigid.xpos[cid * 3 + 0]
  let avgDzMm = sumDzMm / float64(Steps)
  echo "  final delta (rutted - rigid): dz=", fmtF(dzFinal * 1000.0, 2),
       "mm (avg=", fmtF(avgDzMm, 2), "mm, max sink=", fmtF(minDzMm, 2), "mm) dx=", fmtF(dxFinal, 3), "m"
  echo "  hfield stats (rutted): min=", fmtF(st.minH, 4), " max=", fmtF(st.maxH, 4),
       " changed_cells=", st.changed, "/", mRut.nhfielddata, " out_of_[0,1]=", st.outOfRange
  echo "  asymmetric left-rut wheel Z: wheel_fl=", fmtF(flZ, 4), "m wheel_fr=", fmtF(frZ, 4),
       "m (delta=", fmtF((flZ - frZ) * 1000.0, 2), "mm)"

  result = asymAllocOk and evalRuttingInvariants(st, avgDzMm, minDzMm, flZ, frZ, dxFinal)
  echo "  VERIFICATION: ", (if result: "PASS (live hfield_data deformation visibly sinks chassis into ruts, raises outer berms, tilts asymmetric wheels, alters x-travel & contact forces)" else: "FAIL")
  echo ""
  mj_deleteData(dRut)
  mj_deleteModel(mRut)
  mj_deleteData(dRigid)
  mj_deleteModel(mRigid)

proc initRollbackBuffers(m: ptr mjModel): RollbackBuffers =
  let nhf = int(m.nhfielddata)
  let nInteg = int(mj_stateSize(m, mjSTATE_INTEGRATION))
  let nPhys = int(mj_stateSize(m, mjSTATE_PHYSICS))
  result = RollbackBuffers(
    hfieldSnap: newSeq[cfloat](nhf),
    refHfield: newSeq[cfloat](nhf),
    stateIntegSnap: newSeq[mjtNum](nInteg),
    refStateInteg: newSeq[mjtNum](nInteg),
    gotStateInteg: newSeq[mjtNum](nInteg),
    statePhysSnap: newSeq[mjtNum](nPhys),
    refQpos: newSeq[mjtNum](int(m.nq)),
    refQvel: newSeq[mjtNum](int(m.nv)),
    hfieldBytes: nhf * sizeof(cfloat),
    nStateInteg: nInteg,
    nStatePhys: nPhys
  )

proc controlForStep(variable: bool; step: int): tuple[l, r: float64] {.inline.} =
  if not variable:
    return (0.70, 0.25)
  case (step div 4) mod 6
  of 0: (0.85, -0.35)
  of 1: (1.00, 1.00)
  of 2: (-0.65, -0.40)
  of 3: (-0.30, 0.90)
  of 4: (0.45, -0.75)
  else: (0.60, 0.80)

proc stepHorizon(m: ptr mjModel; d: ptr mjData; bodies: SceneBodies;
                 horizon: int; variable: bool) =
  for s in 0 ..< horizon:
    let u = controlForStep(variable, s)
    setDrive(d, u.l, u.r)
    mj_step(m, d)
    applySoilRutting(m, d, bodies)

proc captureSnapshot(m: ptr mjModel; d, snapD: ptr mjData; bufs: var RollbackBuffers) =
  discard mj_copyData(snapD, m, d)
  copyMem(addr bufs.hfieldSnap[0], m.hfield_data, bufs.hfieldBytes)
  mj_getState(m, d, addr bufs.stateIntegSnap[0], mjSTATE_INTEGRATION)
  mj_getState(m, d, addr bufs.statePhysSnap[0], mjSTATE_PHYSICS)

proc captureReference(m: ptr mjModel; d: ptr mjData; bufs: var RollbackBuffers) =
  copyMem(addr bufs.refQpos[0], d.qpos, int(m.nq) * sizeof(mjtNum))
  copyMem(addr bufs.refQvel[0], d.qvel, int(m.nv) * sizeof(mjtNum))
  mj_getState(m, d, addr bufs.refStateInteg[0], mjSTATE_INTEGRATION)
  copyMem(addr bufs.refHfield[0], m.hfield_data, bufs.hfieldBytes)

proc evalReplay(m: ptr mjModel; d: ptr mjData; bufs: var RollbackBuffers; tol: float64): ReplayCheck =
  result = default(ReplayCheck)
  mj_getState(m, d, addr bufs.gotStateInteg[0], mjSTATE_INTEGRATION)
  result.qpos = compareArrayNum(d.qpos, cast[ptr UncheckedArray[mjtNum]](addr bufs.refQpos[0]), int(m.nq))
  result.qvel = compareArrayNum(d.qvel, cast[ptr UncheckedArray[mjtNum]](addr bufs.refQvel[0]), int(m.nv))
  result.integ = compareArrayNum(
    cast[ptr UncheckedArray[mjtNum]](addr bufs.gotStateInteg[0]),
    cast[ptr UncheckedArray[mjtNum]](addr bufs.refStateInteg[0]),
    bufs.nStateInteg
  )
  result.hfield = compareArrayF32(
    m.hfield_data,
    cast[ptr UncheckedArray[cfloat]](addr bufs.refHfield[0]),
    int(m.nhfielddata)
  )
  result.ok = diffOk(result.qpos, tol) and diffOk(result.qvel, tol) and
              diffOk(result.integ, tol) and diffOk(result.hfield, tol)

proc reportReplayLine(tag: string; r: ReplayCheck; statusLabel: string) =
  echo "    ", tag, " : dqpos=", fmtDiff(r.qpos),
       " dqvel=", fmtDiff(r.qvel),
       " dinteg=", fmtDiff(r.integ),
       " dhfield=", fmtDiff(r.hfield),
       " [", statusLabel, "]"

proc injectRollbackFault(m: ptr mjModel; d: ptr mjData; cfg: CliConfig; variable: bool) =
  if cfg.faultVel:
    # Deliberate velocity-only perturbation (qpos and hfield remain untouched).
    d.qvel[0] = d.qvel[0] + 1.0e-3
  if cfg.faultNan:
    # Inject NaN into mjtNum state on constant scenario, and into cfloat hfield on variable scenario.
    if not variable:
      d.qpos[0] = NaN
    else:
      m.hfield_data[0] = cfloat(NaN)

proc runRollbackScenario(label: string; m: ptr mjModel; d, snapD: ptr mjData;
                         bodies: SceneBodies; bufs: var RollbackBuffers;
                         horizon: int; variable: bool; cfg: CliConfig): bool =
  captureSnapshot(m, d, snapD, bufs)
  stepHorizon(m, d, bodies, horizon, variable)
  captureReference(m, d, bufs)

  # Re-sim 1: mj_copyData + memcpy(hfield_data)
  discard mj_copyData(d, m, snapD)
  copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)
  stepHorizon(m, d, bodies, horizon, variable)
  let copyRes = evalReplay(m, d, bufs, RollbackExactTol)

  # Re-sim 2: mj_setState(mjSTATE_INTEGRATION) + memcpy(hfield_data)
  mj_setState(m, d, addr bufs.stateIntegSnap[0], mjSTATE_INTEGRATION)
  copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)
  stepHorizon(m, d, bodies, horizon, variable)
  injectRollbackFault(m, d, cfg, variable)
  let integRes = evalReplay(m, d, bufs, RollbackExactTol)

  # Re-sim 3 (informational): mj_setState(mjSTATE_PHYSICS) omits warmstart/time/ctrl
  mj_setState(m, d, addr bufs.statePhysSnap[0], mjSTATE_PHYSICS)
  copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)
  stepHorizon(m, d, bodies, horizon, variable)
  let physRes = evalReplay(m, d, bufs, RollbackExactTol)
  let physFinite = physRes.qpos.nonFinite == 0 and physRes.qvel.nonFinite == 0 and
                   physRes.integ.nonFinite == 0 and physRes.hfield.nonFinite == 0

  # Restore base snapshot cleanly
  discard mj_copyData(d, m, snapD)
  copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)

  echo "  Rollback determinism [", label, ", horizon=", horizon,
       " steps, tol=", RollbackExactTol, ", ncon_start=", d.ncon, "]:"
  reportReplayLine("mj_copyData + hfield       ", copyRes, if copyRes.ok: "PASS" else: "FAIL")
  reportReplayLine("mjSTATE_INTEGRATION + hf   ", integRes, if integRes.ok: "PASS" else: "FAIL")
  reportReplayLine("mjSTATE_PHYSICS + hf (info)", physRes, if physFinite: "INFO/FINITE" else: "FAIL/NON-FINITE")
  result = copyRes.ok and integRes.ok and physFinite
  if not result:
    echo "  FAIL [rollback:", label, "]: replay verification failed (copyOk=",
         copyRes.ok, ", integOk=", integRes.ok, ", physFinite=", physFinite, ")"

proc timeSnapRestoreUs(m: ptr mjModel; d, snapD: ptr mjData;
                       bufs: var RollbackBuffers; mode: int; iters: int): float64 =
  let t0 = getMonoTime().ticks
  for _ in 0 ..< iters:
    case mode
    of 0:
      discard mj_copyData(snapD, m, d)
    of 1:
      discard mj_copyData(snapD, m, d)
      copyMem(addr bufs.hfieldSnap[0], m.hfield_data, bufs.hfieldBytes)
    of 2:
      mj_getState(m, d, addr bufs.stateIntegSnap[0], mjSTATE_INTEGRATION)
      copyMem(addr bufs.hfieldSnap[0], m.hfield_data, bufs.hfieldBytes)
    of 3:
      mj_setState(m, d, addr bufs.stateIntegSnap[0], mjSTATE_INTEGRATION)
      copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)
    of 4:
      mj_getState(m, d, addr bufs.statePhysSnap[0], mjSTATE_PHYSICS)
      copyMem(addr bufs.hfieldSnap[0], m.hfield_data, bufs.hfieldBytes)
    else:
      mj_setState(m, d, addr bufs.statePhysSnap[0], mjSTATE_PHYSICS)
      copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)
  let t1 = getMonoTime().ticks
  float64(t1 - t0) / (1000.0 * float64(iters))

proc timeResim8Us(m: ptr mjModel; d, snapD: ptr mjData; bodies: SceneBodies;
                  bufs: var RollbackBuffers; mode: int; iters: int): float64 =
  let t0 = getMonoTime().ticks
  for _ in 0 ..< iters:
    case mode
    of 0: discard mj_copyData(d, m, snapD)
    of 1: mj_setState(m, d, addr bufs.stateIntegSnap[0], mjSTATE_INTEGRATION)
    else: mj_setState(m, d, addr bufs.statePhysSnap[0], mjSTATE_PHYSICS)
    copyMem(m.hfield_data, addr bufs.hfieldSnap[0], bufs.hfieldBytes)
    stepHorizon(m, d, bodies, RollbackConstHorizon, false)
  let t1 = getMonoTime().ticks
  float64(t1 - t0) / (1000.0 * float64(iters))

proc benchRollbackLatency(m: ptr mjModel; d, snapD: ptr mjData;
                          bodies: SceneBodies; bufs: var RollbackBuffers) =
  const SnapIters = 50_000
  const RollbackIters = 2_000
  for _ in 0 ..< 1000:
    discard mj_copyData(snapD, m, d)

  let usCopyOnly = timeSnapRestoreUs(m, d, snapD, bufs, 0, SnapIters)
  let usCopyPlusHf = timeSnapRestoreUs(m, d, snapD, bufs, 1, SnapIters)
  let usGetIntegPlusHf = timeSnapRestoreUs(m, d, snapD, bufs, 2, SnapIters)
  let usSetIntegPlusHf = timeSnapRestoreUs(m, d, snapD, bufs, 3, SnapIters)
  let usGetPhysPlusHf = timeSnapRestoreUs(m, d, snapD, bufs, 4, SnapIters)
  let usSetPhysPlusHf = timeSnapRestoreUs(m, d, snapD, bufs, 5, SnapIters)

  captureSnapshot(m, d, snapD, bufs)
  let usResim8Copy = timeResim8Us(m, d, snapD, bodies, bufs, 0, RollbackIters)
  let usResim8Integ = timeResim8Us(m, d, snapD, bodies, bufs, 1, RollbackIters)
  let usResim8Phys = timeResim8Us(m, d, snapD, bodies, bufs, 2, RollbackIters)

  echo "  Snapshot / Restore latency (avg over ", SnapIters, " iters):"
  echo "    mj_copyData alone (NO hfield)                : ", fmtF(usCopyOnly, 3), " us"
  echo "    mj_copyData + memcpy(hfield 12,288 B)        : ", fmtF(usCopyPlusHf, 3), " us"
  echo "    mj_getState(INTEGRATION) + memcpy(hfield)    : ", fmtF(usGetIntegPlusHf, 3), " us"
  echo "    mj_setState(INTEGRATION) + memcpy(hfield)    : ", fmtF(usSetIntegPlusHf, 3), " us"
  echo "    mj_getState(PHYSICS) + memcpy(hfield)        : ", fmtF(usGetPhysPlusHf, 3), " us"
  echo "    mj_setState(PHYSICS) + memcpy(hfield)        : ", fmtF(usSetPhysPlusHf, 3), " us"
  echo "  8-step rollback + re-sim latency (avg over ", RollbackIters, " iters):"
  echo "    mj_copyData + hfield + 8x(step+rut)          : ", fmtF(usResim8Copy, 2), " us"
  echo "    mj_setState(INTEGRATION) + hfield + 8x(s+r)  : ", fmtF(usResim8Integ, 2), " us"
  echo "    mj_setState(PHYSICS) + hfield + 8x(s+r)      : ", fmtF(usResim8Phys, 2), " us"

proc printRollbackFootprint(m: ptr mjModel; d: ptr mjData; bufs: RollbackBuffers) =
  echo "  mj_sizeModel(m)       = ", mj_sizeModel(m), " bytes"
  echo "  sizeof(mjData)        = ", sizeof(mjData), " bytes"
  echo "  d.nbuffer             = ", d.nbuffer, " bytes"
  echo "  d.narena (allocated)  = ", d.narena, " bytes (", fmtF(float64(d.narena) / (1024.0 * 1024.0), 2), " MiB)"
  echo "  d.parena (live used)  = ", d.parena, " bytes (maxuse_arena=", d.maxuse_arena, ", maxuse_stack=", d.maxuse_stack, ")"
  echo "  hfield_data (64x48f32)= ", bufs.hfieldBytes, " bytes"
  echo "  mjSTATE_INTEGRATION   = ", bufs.nStateInteg, " doubles (", bufs.nStateInteg * sizeof(mjtNum), " bytes)"
  echo "  mjSTATE_PHYSICS       = ", bufs.nStatePhys, " doubles (", bufs.nStatePhys * sizeof(mjtNum), " bytes)"

proc advanceToActiveContact(m: ptr mjModel; d: ptr mjData; bodies: SceneBodies) =
  var preSteps = 0
  while preSteps < 200 or d.ncon < 2:
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, bodies)
    inc preSteps
    if preSteps > 400: break

proc benchRollback(masterModel: ptr mjModel; bodies: SceneBodies; cfg: CliConfig): bool =
  echo "=== 2. Rollback Memory Footprint, Determinism & Latency ==="
  let m = mj_copyModel(nil, masterModel)
  if m == nil:
    echo "ERROR: mj_copyModel failed in benchRollback"
    return false
  let d = mj_makeData(m)
  let snapD = mj_makeData(m)
  if d == nil or snapD == nil:
    if d != nil: mj_deleteData(d)
    if snapD != nil: mj_deleteData(snapD)
    mj_deleteModel(m)
    echo "ERROR: mj_makeData failed in benchRollback"
    return false

  initFlatTerrain(m)
  advanceToActiveContact(m, d, bodies)
  var bufs = initRollbackBuffers(m)
  printRollbackFootprint(m, d, bufs)

  let okConst = runRollbackScenario(
    "active-contact constant-control", m, d, snapD, bodies, bufs,
    RollbackConstHorizon, false, cfg
  )
  let okVar = runRollbackScenario(
    "active-contact variable-control", m, d, snapD, bodies, bufs,
    RollbackVarHorizon, true, cfg
  )
  result = okConst and okVar
  echo "  ROLLBACK VERIFICATION: ", (if result: "PASS" else: "FAIL")

  if not cfg.skipBench:
    benchRollbackLatency(m, d, snapD, bodies, bufs)
  echo ""

  mj_deleteData(snapD)
  mj_deleteData(d)
  mj_deleteModel(m)

proc runSingleEnvLoop(m: ptr mjModel; d: ptr mjData; bodies: SceneBodies;
                      steps, resetPeriod: int; withRut: bool): tuple[sps: float64; avgNcon: float64] =
  mj_resetData(m, d)
  initFlatTerrain(m)
  var nconSum = 0'i64
  let t0 = getMonoTime().ticks
  for s in 0 ..< steps:
    if s mod resetPeriod == 0:
      mj_resetData(m, d)
      if withRut: initFlatTerrain(m)
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    if withRut:
      applySoilRutting(m, d, bodies)
    nconSum += int64(d.ncon)
  let t1 = getMonoTime().ticks
  let sps = float64(steps) / (float64(t1 - t0) / 1e9)
  (sps, float64(nconSum) / float64(steps))

proc benchSingleEnv(masterModel: ptr mjModel; bodies: SceneBodies): tuple[ok: bool; spsPlain, spsRut: float64] =
  echo "=== 3. Single-Env Throughput Benchmark ==="
  const Warmup = 1000
  const BenchSteps = 20_000
  const ResetPeriod = 500

  let m = mj_copyModel(nil, masterModel)
  if m == nil:
    echo "ERROR: mj_copyModel failed in benchSingleEnv"
    return (false, 1.0, 1.0)
  let d = mj_makeData(m)
  if d == nil:
    mj_deleteModel(m)
    echo "ERROR: mj_makeData failed in benchSingleEnv"
    return (false, 1.0, 1.0)

  initFlatTerrain(m)
  for s in 0 ..< Warmup:
    if s mod ResetPeriod == 0:
      mj_resetData(m, d)
      initFlatTerrain(m)
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)

  let cid = int(bodies.chassisId)
  let plain = runSingleEnvLoop(m, d, bodies, BenchSteps, ResetPeriod, false)
  echo "  Single-env mj_step only      : ", fmtF(plain.sps, 1), " steps/sec (",
       fmtF(1e6 / plain.sps, 2), " us/step, avg ncon=", fmtF(plain.avgNcon, 2),
       ", end xy=(", fmtF(d.xpos[cid * 3], 2), ",", fmtF(d.xpos[cid * 3 + 1], 2), "))"

  let rut = runSingleEnvLoop(m, d, bodies, BenchSteps, ResetPeriod, true)
  echo "  Single-env mj_step + rutting : ", fmtF(rut.sps, 1), " steps/sec (",
       fmtF(1e6 / rut.sps, 2), " us/step, avg ncon=", fmtF(rut.avgNcon, 2),
       ", end z=", fmtF(d.xpos[cid * 3 + 2], 3), "m)"
  echo ""

  mj_deleteData(d)
  mj_deleteModel(m)
  (true, plain.sps, rut.sps)

proc countDistinctThreads(tids: array[NumEnvs, uint64]): int =
  var seen: array[NumEnvs, uint64] = default(array[NumEnvs, uint64])
  var cnt = 0
  for i in 0 ..< NumEnvs:
    let t = tids[i]
    var found = false
    for j in 0 ..< cnt:
      if seen[j] == t:
        found = true
        break
    if not found:
      seen[cnt] = t
      inc cnt
  cnt

proc freeParallelEnvs(envs: var seq[Env]) =
  for i in 0 ..< envs.len:
    mj_deleteData(envs[i].d)
    mj_deleteModel(envs[i].m)
  envs = @[]

proc allocParallelEnvs(masterModel: ptr mjModel; bodies: SceneBodies; envs: var seq[Env]): bool =
  envs = @[]
  for _ in 0 ..< NumEnvs:
    let mi = mj_copyModel(nil, masterModel)
    if mi == nil:
      freeParallelEnvs(envs)
      echo "ERROR: mj_copyModel failed while allocating parallel env"
      return false
    let di = mj_makeData(mi)
    if di == nil:
      mj_deleteModel(mi)
      freeParallelEnvs(envs)
      echo "ERROR: mj_makeData failed while allocating parallel env"
      return false
    initFlatTerrain(mi)
    envs.add(Env(m: mi, d: di, bodies: bodies))
  true

proc checkUniqueModels(envs: seq[Env]): bool =
  result = true
  for i in 0 ..< envs.len:
    for j in (i + 1) ..< envs.len:
      if envs[i].m == envs[j].m:
        result = false

proc resetParallelEnvs(envs: var seq[Env]) =
  for i in 0 ..< envs.len:
    mj_resetData(envs[i].m, envs[i].d)
    initFlatTerrain(envs[i].m)

proc runBatchedParallel(envs: var seq[Env]; steps: int; withRut: bool;
                        tids: var array[NumEnvs, uint64]): float64 =
  resetParallelEnvs(envs)
  let t0 = getMonoTime().ticks
  for i in `||<`(0, NumEnvs, chunkSize = 4, workload = CpuBound):
    tids[i] = pthread_self()
    for _ in 0 ..< steps:
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
      if withRut:
        applySoilRutting(envs[i].m, envs[i].d, envs[i].bodies)
  let t1 = getMonoTime().ticks
  float64(NumEnvs * steps) / (float64(t1 - t0) / 1e9)

proc runSyncParallel(envs: var seq[Env]; steps: int; withRut: bool): float64 =
  resetParallelEnvs(envs)
  let t0 = getMonoTime().ticks
  for _ in 0 ..< steps:
    for i in `||<`(0, NumEnvs, chunkSize = 16, workload = CpuBound):
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
      if withRut:
        applySoilRutting(envs[i].m, envs[i].d, envs[i].bodies)
  let t1 = getMonoTime().ticks
  float64(NumEnvs * steps) / (float64(t1 - t0) / 1e9)

proc checkParallelIntegrity(envs: seq[Env]; chassisId: cint; uniqueModels: bool): bool =
  var allValid = uniqueModels
  var minChanged = 999999
  var maxOor = 0
  let cid = int(chassisId)
  for i in 0 ..< envs.len:
    let st = hfieldStats(envs[i].m)
    if st.changed < minChanged: minChanged = st.changed
    if st.outOfRange > maxOor: maxOor = st.outOfRange
    let z = envs[i].d.xpos[cid * 3 + 2]
    if not (isFiniteF64(z) and z > 0.5 and z < 2.0):
      allValid = false
  if minChanged <= 0 or maxOor > 0:
    allValid = false
  echo "  Post-parallel integrity (64 envs): valid=", allValid,
       " unique_models=", uniqueModels,
       " min_deformed_cells=", minChanged, " out_of_[0,1]=", maxOor
  if not allValid:
    echo "  FAIL [parallel]: integrity invariant violated"
  allValid

proc benchParallel(masterModel: ptr mjModel; bodies: SceneBodies;
                   singlePlain, singleRut: float64; cfg: CliConfig): bool =
  echo "=== 4. Parallel Multi-Env Throughput (64 Envs, 4 Threads via std/parfor ||<) ==="
  # Main thread participates as a worker inside parWait(), so 3 pool workers + main = 4 active threads
  # with zero oversubscription on a 4-core CPU.
  initPool(3)
  echo "  threadpool.workerCount = ", workerCount, " (+ 1 main helper = 4 threads; 64 independent mjModel via mj_copyModel + mjData)"

  var envs: seq[Env] = @[]
  if not allocParallelEnvs(masterModel, bodies, envs):
    return false

  let uniqueModels = checkUniqueModels(envs)
  echo "  Race-free ownership check (64 distinct mjModel* pointers): ", uniqueModels

  const RolloutSteps = 500
  var tids: array[NumEnvs, uint64] = default(array[NumEnvs, uint64])

  if cfg.skipBench:
    discard runBatchedParallel(envs, 50, true, tids)
  else:
    discard runBatchedParallel(envs, 50, true, tids)
    let spsParRollPlain = runBatchedParallel(envs, RolloutSteps, false, tids)
    let threadsPlain = countDistinctThreads(tids)
    let spsParRollRut = runBatchedParallel(envs, RolloutSteps, true, tids)
    let threadsRut = countDistinctThreads(tids)
    let spsParSyncPlain = runSyncParallel(envs, RolloutSteps, false)
    let spsParSyncRut = runSyncParallel(envs, RolloutSteps, true)
    echo "  Parallel 64-env batched rollout (mj_step only, cs=4)     : ", fmtF(spsParRollPlain, 1),
         " env-steps/sec (", fmtF(spsParRollPlain / singlePlain, 2), "x speedup, distinct_threads=", threadsPlain, ")"
    echo "  Parallel 64-env batched rollout (mj_step + rutting, cs=4): ", fmtF(spsParRollRut, 1),
         " env-steps/sec (", fmtF(spsParRollRut / singleRut, 2), "x speedup, distinct_threads=", threadsRut, ")"
    echo "  Parallel 64-env step-sync RL (mj_step only, cs=16)       : ", fmtF(spsParSyncPlain, 1),
         " env-steps/sec (", fmtF(spsParSyncPlain / singlePlain, 2), "x speedup)"
    echo "  Parallel 64-env step-sync RL (mj_step + rutting, cs=16)  : ", fmtF(spsParSyncRut, 1),
         " env-steps/sec (", fmtF(spsParSyncRut / singleRut, 2), "x speedup)"

  if cfg.faultParallel:
    envs[0].m.hfield_data[0] = 2.0'f32
    envs[0].d.xpos[int(bodies.chassisId) * 3 + 2] = -5.0

  result = checkParallelIntegrity(envs, bodies.chassisId, uniqueModels)
  echo ""
  freeParallelEnvs(envs)

proc runAllChecks(masterModel: ptr mjModel; bodies: SceneBodies; cfg: CliConfig): bool =
  let rutOk = verifyLiveRutting(masterModel, bodies, cfg.faultRut)
  let rollbackOk = benchRollback(masterModel, bodies, cfg)
  var singleOk = true
  var singlePlain = 1.0
  var singleRut = 1.0
  if not cfg.skipBench:
    let s = benchSingleEnv(masterModel, bodies)
    singleOk = s.ok
    singlePlain = s.spsPlain
    singleRut = s.spsRut
  let parallelOk = benchParallel(masterModel, bodies, singlePlain, singleRut, cfg)
  result = rutOk and rollbackOk and singleOk and parallelOk
  echo "SUMMARY: rutting=", (if rutOk: "PASS" else: "FAIL"),
       " rollback=", (if rollbackOk: "PASS" else: "FAIL"),
       " parallel=", (if parallelOk: "PASS" else: "FAIL"),
       " => OVERALL ", (if result: "PASS" else: "FAIL")

proc main() =
  var cfg = default(CliConfig)
  if not parseCli(cfg):
    quit(1)
  if cfg.showHelp:
    printUsage()
    return

  echo "MuJoCo C-API Stress Test #2 (Nimony 6.0.0)"
  echo "MuJoCo version: ", mj_versionString(), " (int=", mj_version(), ")"
  var errBuf: array[1024, char] = default(array[1024, char])
  let masterModel = mj_loadXML(toCString(cfg.xmlPath), nil, cast[cstring](addr errBuf[0]), 1024.cint)
  if masterModel == nil:
    echo "ERROR loading XML '", cfg.xmlPath, "': ", cast[cstring](addr errBuf[0])
    quit(1)

  if not validateSceneStructure(masterModel):
    mj_deleteModel(masterModel)
    quit(1)

  var bodies = default(SceneBodies)
  if not resolveSceneBodies(masterModel, bodies):
    mj_deleteModel(masterModel)
    quit(1)

  echo "Scene: ", cfg.xmlPath, " | nq=", masterModel.nq, " nv=", masterModel.nv,
       " nu=", masterModel.nu, " nbody=", masterModel.nbody,
       " hfield=", masterModel.hfield_ncol[0], "x", masterModel.hfield_nrow[0],
       " (", masterModel.hfield_size[0] * 2.0, "m x ", masterModel.hfield_size[1] * 2.0, "m)"
  echo ""

  let allOk = runAllChecks(masterModel, bodies, cfg)
  mj_deleteModel(masterModel)
  if not allOk:
    quit(1)

main()
