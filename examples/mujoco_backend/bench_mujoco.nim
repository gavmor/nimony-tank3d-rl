## Stress Test #2: MuJoCo 4.2.0 C-API + Live-Deforming Heightfield + Rollback + std/parfor
{.feature: "lenientnils".}

import std/[syncio, monotimes, parfor, threadpool]
import mujoco

proc pthread_self(): uint64 {.importc: "pthread_self", header: "<pthread.h>".}

const
  XmlPath = "tank_terrain.xml"
  NumEnvs = 64
  NumWheels = 4
  WheelRadius = 0.35
  InitHeight = 0.5'f32
  RutDelta = 0.002'f32
  BermDelta = 0.001'f32
  RutFloor = 0.25'f32
  BermCap = 0.75'f32

type
  Env = object
    m: ptr mjModel
    d: ptr mjData
    chassisId: cint
    wheelIds: array[NumWheels, cint]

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

proc applySoilRutting(m: ptr mjModel; d: ptr mjData; chassisId: cint;
                      wheelIds: array[NumWheels, cint];
                      rutDelta = RutDelta; bermDelta = BermDelta) {.inline.} =
  let nrow = int(m.hfield_nrow[0])
  let ncol = int(m.hfield_ncol[0])
  let rx = m.hfield_size[0]
  let ry = m.hfield_size[1]
  let zTop = m.hfield_size[2]
  let invSpanX = float64(ncol - 1) / (2.0 * rx)
  let invSpanY = float64(nrow - 1) / (2.0 * ry)
  let hdata = m.hfield_data
  let chassisX = d.xpos[int(chassisId) * 3 + 0]
  let chassisY = d.xpos[int(chassisId) * 3 + 1]

  for w in 0 ..< NumWheels:
    let bid = int(wheelIds[w])
    let wx = d.xpos[bid * 3 + 0]
    let wy = d.xpos[bid * 3 + 1]
    let wz = d.xpos[bid * 3 + 2]

    let cx = clampInt(int((wx + rx) * invSpanX + 0.5), 0, ncol - 1)
    let cy = clampInt(int((wy + ry) * invSpanY + 0.5), 0, nrow - 1)
    let idx = cy * ncol + cx
    let cellH = hdata[idx]
    let terrainZ = float64(cellH) * zTop

    # Only deform when wheel bottom is contacting / penetrating the soil surface
    if wz - WheelRadius <= terrainZ + 0.06:
      if cellH > RutFloor:
        var nextH = cellH - rutDelta
        if nextH < RutFloor: nextH = RutFloor
        hdata[idx] = clamp01(nextH)

        # Displace soil outward away from chassis centerline to form a berm,
        # strictly clamped to [0.0, 1.0].
        let dxOut = wx - chassisX
        let dyOut = wy - chassisY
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

proc setDrive(d: ptr mjData; leftCtrl, rightCtrl: float64) {.inline.} =
  d.ctrl[0] = leftCtrl   # FL
  d.ctrl[1] = rightCtrl  # FR
  d.ctrl[2] = leftCtrl   # RL
  d.ctrl[3] = rightCtrl  # RR

proc hfieldStats(m: ptr mjModel): tuple[minH, maxH: float64; changed: int; outOfRange: int] =
  let n = int(m.nhfielddata)
  var lo = 1e9
  var hi = -1e9
  var chg = 0
  var oor = 0
  for i in 0 ..< n:
    let v = float64(m.hfield_data[i])
    if v < lo: lo = v
    if v > hi: hi = v
    if v < 0.0 or v > 1.0: inc oor
    if v != float64(InitHeight): inc chg
  (lo, hi, chg, oor)

proc totalWheelForceZ(m: ptr mjModel; d: ptr mjData; wheelIds: array[NumWheels, cint]): float64 =
  mj_rnePostConstraint(m, d)
  var sum = 0.0
  for w in 0 ..< NumWheels:
    let bid = int(wheelIds[w])
    # cfrc_ext is [torque_x, torque_y, torque_z, force_x, force_y, force_z]
    sum += d.cfrc_ext[bid * 6 + 5]
  sum

proc maxAbsDiffNum(a, b: ptr UncheckedArray[mjtNum]; n: int): float64 =
  var best = 0.0
  for i in 0 ..< n:
    var diff = a[i] - b[i]
    if diff < 0.0: diff = -diff
    if diff > best: best = diff
  best

proc maxAbsDiffF32(a, b: ptr UncheckedArray[cfloat]; n: int): float64 =
  var best = 0.0
  for i in 0 ..< n:
    var diff = float64(a[i]) - float64(b[i])
    if diff < 0.0: diff = -diff
    if diff > best: best = diff
  best

proc fmtF(x: float64; decimals = 2): string =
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

proc verifyLiveRutting(masterModel: ptr mjModel; chassisId: cint; wheelIds: array[NumWheels, cint]) =
  echo "=== 1. Live Soil-Rutting Verification (Rigid vs Deforming 64x48 Heightfield) ==="
  let mRigid = mj_copyModel(nil, masterModel)
  let dRigid = mj_makeData(mRigid)
  initFlatTerrain(mRigid)

  let mRut = mj_copyModel(nil, masterModel)
  let dRut = mj_makeData(mRut)
  initFlatTerrain(mRut)

  # Drive straight forward for 500 steps (2.5 s)
  const Steps = 500
  var minDzMm = 0.0
  var sumDzMm = 0.0
  for s in 1 .. Steps:
    setDrive(dRigid, 0.55, 0.55)
    mj_step(mRigid, dRigid)

    setDrive(dRut, 0.55, 0.55)
    mj_step(mRut, dRut)
    applySoilRutting(mRut, dRut, chassisId, wheelIds)

    let dzMm = (dRut.xpos[chassisId * 3 + 2] - dRigid.xpos[chassisId * 3 + 2]) * 1000.0
    if dzMm < minDzMm: minDzMm = dzMm
    sumDzMm += dzMm

    if s mod 100 == 0:
      let fzR = totalWheelForceZ(mRigid, dRigid, wheelIds)
      let fzD = totalWheelForceZ(mRut, dRut, wheelIds)
      let zR = dRigid.xpos[chassisId * 3 + 2]
      let zD = dRut.xpos[chassisId * 3 + 2]
      let xR = dRigid.xpos[chassisId * 3 + 0]
      let xD = dRut.xpos[chassisId * 3 + 0]
      echo "  step=", s,
           " | rigid: x=", fmtF(xR, 3), "m z=", fmtF(zR, 4), "m ncon=", dRigid.ncon, " wheelFz=", fmtF(fzR, 1), "N",
           " | rutted: x=", fmtF(xD, 3), "m z=", fmtF(zD, 4), "m ncon=", dRut.ncon, " wheelFz=", fmtF(fzD, 1), "N",
           " | dz=", fmtF(dzMm, 2), "mm dx=", fmtF(xD - xR, 3), "m"

  # Asymmetric left-only rutting to verify chassis roll & wheel-to-wheel Z differential
  let mAsym = mj_copyModel(nil, masterModel)
  let dAsym = mj_makeData(mAsym)
  initFlatTerrain(mAsym)
  for _ in 1 .. 300:
    setDrive(dAsym, 0.50, 0.50)
    mj_step(mAsym, dAsym)
    let nrow = int(mAsym.hfield_nrow[0])
    let ncol = int(mAsym.hfield_ncol[0])
    let rx = mAsym.hfield_size[0]
    let ry = mAsym.hfield_size[1]
    let invX = float64(ncol - 1) / (2.0 * rx)
    let invY = float64(nrow - 1) / (2.0 * ry)
    for w in [0, 2]:
      let bid = int(wheelIds[w])
      let cx = clampInt(int((dAsym.xpos[bid * 3 + 0] + rx) * invX + 0.5), 0, ncol - 1)
      let cy = clampInt(int((dAsym.xpos[bid * 3 + 1] + ry) * invY + 0.5), 0, nrow - 1)
      let idx = cy * ncol + cx
      mAsym.hfield_data[idx] = clamp01(max(RutFloor, mAsym.hfield_data[idx] - 0.004'f32))
  let flZ = dAsym.xpos[wheelIds[0] * 3 + 2]
  let frZ = dAsym.xpos[wheelIds[1] * 3 + 2]

  let st = hfieldStats(mRut)
  let dzFinal = dRut.xpos[chassisId * 3 + 2] - dRigid.xpos[chassisId * 3 + 2]
  let dxFinal = dRut.xpos[chassisId * 3 + 0] - dRigid.xpos[chassisId * 3 + 0]
  let avgDzMm = sumDzMm / float64(Steps)
  echo "  final delta (rutted - rigid): dz=", fmtF(dzFinal * 1000.0, 2),
       "mm (avg=", fmtF(avgDzMm, 2), "mm, max sink=", fmtF(minDzMm, 2), "mm) dx=", fmtF(dxFinal, 3), "m"
  echo "  hfield stats (rutted): min=", fmtF(st.minH, 4), " max=", fmtF(st.maxH, 4),
       " changed_cells=", st.changed, "/", mRut.nhfielddata, " out_of_[0,1]=", st.outOfRange
  echo "  asymmetric left-rut wheel Z: wheel_fl=", fmtF(flZ, 4), "m wheel_fr=", fmtF(frZ, 4),
       "m (delta=", fmtF((flZ - frZ) * 1000.0, 2), "mm)"
  let ok = st.minH < 0.48 and st.maxH > 0.51 and st.outOfRange == 0 and
           avgDzMm < -25.0 and minDzMm < -40.0 and (flZ - frZ) < -0.05 and abs(dxFinal) > 0.1
  echo "  VERIFICATION: ", (if ok: "PASS (live hfield_data deformation visibly sinks chassis into ruts, raises outer berms, tilts asymmetric wheels, alters x-travel & contact forces)" else: "FAIL")
  echo ""

  mj_deleteData(dAsym)
  mj_deleteModel(mAsym)
  mj_deleteData(dRut)
  mj_deleteModel(mRut)
  mj_deleteData(dRigid)
  mj_deleteModel(mRigid)

proc benchRollback(masterModel: ptr mjModel; chassisId: cint; wheelIds: array[NumWheels, cint]) =
  echo "=== 2. Rollback Memory Footprint, Determinism & Latency ==="
  let m = mj_copyModel(nil, masterModel)
  let d = mj_makeData(m)
  let snapD = mj_makeData(m)
  initFlatTerrain(m)

  # Drive at least 200 steps and land on an active-contact frame so arena/contacts are live
  var preSteps = 0
  while preSteps < 200 or d.ncon < 2:
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, chassisId, wheelIds)
    inc preSteps
    if preSteps > 400: break

  let hfieldBytes = int(m.nhfielddata) * sizeof(cfloat)
  let nStateInteg = int(mj_stateSize(m, mjSTATE_INTEGRATION))
  let nStatePhys = int(mj_stateSize(m, mjSTATE_PHYSICS))

  echo "  mj_sizeModel(m)       = ", mj_sizeModel(m), " bytes"
  echo "  sizeof(mjData)        = ", sizeof(mjData), " bytes"
  echo "  d.nbuffer             = ", d.nbuffer, " bytes"
  echo "  d.narena (allocated)  = ", d.narena, " bytes (", fmtF(float64(d.narena) / (1024.0 * 1024.0), 2), " MiB)"
  echo "  d.parena (live used)  = ", d.parena, " bytes (maxuse_arena=", d.maxuse_arena, ", maxuse_stack=", d.maxuse_stack, ")"
  echo "  hfield_data (64x48f32)= ", hfieldBytes, " bytes"
  echo "  mjSTATE_INTEGRATION   = ", nStateInteg, " doubles (", nStateInteg * sizeof(mjtNum), " bytes)"
  echo "  mjSTATE_PHYSICS       = ", nStatePhys, " doubles (", nStatePhys * sizeof(mjtNum), " bytes)"

  var hfieldSnap = newSeq[cfloat](int(m.nhfielddata))
  var stateInteg = newSeq[mjtNum](nStateInteg)
  var statePhys = newSeq[mjtNum](nStatePhys)

  # --- Determinism check over 8-step rollback ---
  discard mj_copyData(snapD, m, d)
  copyMem(addr hfieldSnap[0], m.hfield_data, hfieldBytes)
  mj_getState(m, d, addr stateInteg[0], mjSTATE_INTEGRATION)
  mj_getState(m, d, addr statePhys[0], mjSTATE_PHYSICS)

  # Forward 8 steps (reference)
  for _ in 0 ..< 8:
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, chassisId, wheelIds)

  var refQpos = newSeq[mjtNum](int(m.nq))
  var refHfield = newSeq[cfloat](int(m.nhfielddata))
  copyMem(addr refQpos[0], d.qpos, int(m.nq) * sizeof(mjtNum))
  copyMem(addr refHfield[0], m.hfield_data, hfieldBytes)

  # Re-sim 1: mj_copyData + memcpy(hfield_data)
  discard mj_copyData(d, m, snapD)
  copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
  for _ in 0 ..< 8:
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, chassisId, wheelIds)
  let errCopyQpos = maxAbsDiffNum(d.qpos, cast[ptr UncheckedArray[mjtNum]](addr refQpos[0]), int(m.nq))
  let errCopyH = maxAbsDiffF32(m.hfield_data, cast[ptr UncheckedArray[cfloat]](addr refHfield[0]), int(m.nhfielddata))

  # Re-sim 2: mj_setState(mjSTATE_INTEGRATION) + memcpy(hfield_data)
  mj_setState(m, d, addr stateInteg[0], mjSTATE_INTEGRATION)
  copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
  for _ in 0 ..< 8:
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, chassisId, wheelIds)
  let errIntegQpos = maxAbsDiffNum(d.qpos, cast[ptr UncheckedArray[mjtNum]](addr refQpos[0]), int(m.nq))
  let errIntegH = maxAbsDiffF32(m.hfield_data, cast[ptr UncheckedArray[cfloat]](addr refHfield[0]), int(m.nhfielddata))

  # Re-sim 3: mj_setState(mjSTATE_PHYSICS) + memcpy(hfield_data)
  mj_setState(m, d, addr statePhys[0], mjSTATE_PHYSICS)
  copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
  for _ in 0 ..< 8:
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, chassisId, wheelIds)
  let errPhysQpos = maxAbsDiffNum(d.qpos, cast[ptr UncheckedArray[mjtNum]](addr refQpos[0]), int(m.nq))
  let errPhysH = maxAbsDiffF32(m.hfield_data, cast[ptr UncheckedArray[cfloat]](addr refHfield[0]), int(m.nhfielddata))

  echo "  8-step rollback determinism max|dqpos| / max|dhfield|:"
  echo "    mj_copyData + hfield memcpy        : ", errCopyQpos, " / ", errCopyH
  echo "    mjSTATE_INTEGRATION + hfield memcpy: ", errIntegQpos, " / ", errIntegH
  echo "    mjSTATE_PHYSICS + hfield memcpy    : ", errPhysQpos, " / ", errPhysH

  # Restore back to base snapshot for timing
  discard mj_copyData(d, m, snapD)
  copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)

  const SnapIters = 50_000
  for _ in 0 ..< 1000:
    discard mj_copyData(snapD, m, d)

  var t0 = getMonoTime().ticks
  for _ in 0 ..< SnapIters:
    discard mj_copyData(snapD, m, d)
  var t1 = getMonoTime().ticks
  let usCopyOnly = float64(t1 - t0) / (1000.0 * float64(SnapIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< SnapIters:
    discard mj_copyData(snapD, m, d)
    copyMem(addr hfieldSnap[0], m.hfield_data, hfieldBytes)
  t1 = getMonoTime().ticks
  let usCopyPlusHf = float64(t1 - t0) / (1000.0 * float64(SnapIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< SnapIters:
    mj_getState(m, d, addr stateInteg[0], mjSTATE_INTEGRATION)
    copyMem(addr hfieldSnap[0], m.hfield_data, hfieldBytes)
  t1 = getMonoTime().ticks
  let usGetIntegPlusHf = float64(t1 - t0) / (1000.0 * float64(SnapIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< SnapIters:
    mj_setState(m, d, addr stateInteg[0], mjSTATE_INTEGRATION)
    copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
  t1 = getMonoTime().ticks
  let usSetIntegPlusHf = float64(t1 - t0) / (1000.0 * float64(SnapIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< SnapIters:
    mj_getState(m, d, addr statePhys[0], mjSTATE_PHYSICS)
    copyMem(addr hfieldSnap[0], m.hfield_data, hfieldBytes)
  t1 = getMonoTime().ticks
  let usGetPhysPlusHf = float64(t1 - t0) / (1000.0 * float64(SnapIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< SnapIters:
    mj_setState(m, d, addr statePhys[0], mjSTATE_PHYSICS)
    copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
  t1 = getMonoTime().ticks
  let usSetPhysPlusHf = float64(t1 - t0) / (1000.0 * float64(SnapIters))

  const RollbackIters = 2_000
  discard mj_copyData(snapD, m, d)
  copyMem(addr hfieldSnap[0], m.hfield_data, hfieldBytes)
  mj_getState(m, d, addr stateInteg[0], mjSTATE_INTEGRATION)
  mj_getState(m, d, addr statePhys[0], mjSTATE_PHYSICS)

  t0 = getMonoTime().ticks
  for _ in 0 ..< RollbackIters:
    discard mj_copyData(d, m, snapD)
    copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
    for _ in 0 ..< 8:
      setDrive(d, 0.70, 0.25)
      mj_step(m, d)
      applySoilRutting(m, d, chassisId, wheelIds)
  t1 = getMonoTime().ticks
  let usResim8Copy = float64(t1 - t0) / (1000.0 * float64(RollbackIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< RollbackIters:
    mj_setState(m, d, addr stateInteg[0], mjSTATE_INTEGRATION)
    copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
    for _ in 0 ..< 8:
      setDrive(d, 0.70, 0.25)
      mj_step(m, d)
      applySoilRutting(m, d, chassisId, wheelIds)
  t1 = getMonoTime().ticks
  let usResim8Integ = float64(t1 - t0) / (1000.0 * float64(RollbackIters))

  t0 = getMonoTime().ticks
  for _ in 0 ..< RollbackIters:
    mj_setState(m, d, addr statePhys[0], mjSTATE_PHYSICS)
    copyMem(m.hfield_data, addr hfieldSnap[0], hfieldBytes)
    for _ in 0 ..< 8:
      setDrive(d, 0.70, 0.25)
      mj_step(m, d)
      applySoilRutting(m, d, chassisId, wheelIds)
  t1 = getMonoTime().ticks
  let usResim8Phys = float64(t1 - t0) / (1000.0 * float64(RollbackIters))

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
  echo ""

  mj_deleteData(snapD)
  mj_deleteData(d)
  mj_deleteModel(m)

proc benchSingleEnv(masterModel: ptr mjModel; chassisId: cint; wheelIds: array[NumWheels, cint]): tuple[spsPlain, spsRut: float64] =
  echo "=== 3. Single-Env Throughput Benchmark ==="
  const Warmup = 1000
  const BenchSteps = 20_000
  const ResetPeriod = 500

  let m = mj_copyModel(nil, masterModel)
  let d = mj_makeData(m)
  initFlatTerrain(m)

  for s in 0 ..< Warmup:
    if s mod ResetPeriod == 0:
      mj_resetData(m, d)
      initFlatTerrain(m)
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)

  # Plain mj_step
  mj_resetData(m, d)
  initFlatTerrain(m)
  var nconSum = 0'i64
  var t0 = getMonoTime().ticks
  for s in 0 ..< BenchSteps:
    if s mod ResetPeriod == 0:
      mj_resetData(m, d)
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    nconSum += int64(d.ncon)
  var t1 = getMonoTime().ticks
  let spsPlain = float64(BenchSteps) / (float64(t1 - t0) / 1e9)

  # mj_step + live soil rutting
  mj_resetData(m, d)
  initFlatTerrain(m)
  var nconRutSum = 0'i64
  t0 = getMonoTime().ticks
  for s in 0 ..< BenchSteps:
    if s mod ResetPeriod == 0:
      mj_resetData(m, d)
      initFlatTerrain(m)
    setDrive(d, 0.70, 0.25)
    mj_step(m, d)
    applySoilRutting(m, d, chassisId, wheelIds)
    nconRutSum += int64(d.ncon)
  t1 = getMonoTime().ticks
  let spsRut = float64(BenchSteps) / (float64(t1 - t0) / 1e9)

  echo "  Single-env mj_step only      : ", fmtF(spsPlain, 1), " steps/sec (",
       fmtF(1e6 / spsPlain, 2), " us/step, avg ncon=", fmtF(float64(nconSum) / float64(BenchSteps), 2),
       ", end xy=(", fmtF(d.xpos[chassisId*3], 2), ",", fmtF(d.xpos[chassisId*3+1], 2), "))"
  echo "  Single-env mj_step + rutting : ", fmtF(spsRut, 1), " steps/sec (",
       fmtF(1e6 / spsRut, 2), " us/step, avg ncon=", fmtF(float64(nconRutSum) / float64(BenchSteps), 2),
       ", end z=", fmtF(d.xpos[chassisId*3+2], 3), "m)"
  echo ""

  mj_deleteData(d)
  mj_deleteModel(m)
  (spsPlain, spsRut)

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

proc benchParallel(masterModel: ptr mjModel; chassisId: cint; wheelIds: array[NumWheels, cint];
                   singlePlain, singleRut: float64) =
  echo "=== 4. Parallel Multi-Env Throughput (64 Envs, 4 Threads via std/parfor ||<) ==="
  # Main thread participates as a worker inside parWait(), so 3 pool workers + main = 4 active threads
  # with zero oversubscription on a 4-core CPU.
  initPool(3)
  echo "  threadpool.workerCount = ", workerCount, " (+ 1 main helper = 4 threads; 64 independent mjModel via mj_copyModel + mjData)"

  var envs = newSeq[Env](NumEnvs)
  for i in 0 ..< NumEnvs:
    let mi = mj_copyModel(nil, masterModel)
    let di = mj_makeData(mi)
    initFlatTerrain(mi)
    envs[i] = Env(m: mi, d: di, chassisId: chassisId, wheelIds: wheelIds)

  var uniqueModels = true
  for i in 0 ..< NumEnvs:
    for j in (i + 1) ..< NumEnvs:
      if envs[i].m == envs[j].m:
        uniqueModels = false
  echo "  Race-free ownership check (64 distinct mjModel* pointers): ", uniqueModels

  const RolloutSteps = 500
  const TotalEnvSteps = NumEnvs * RolloutSteps
  var tids: array[NumEnvs, uint64] = default(array[NumEnvs, uint64])

  # Warmup parallel pool
  for i in `||<`(0, NumEnvs, chunkSize = 4, workload = CpuBound):
    for _ in 0 ..< 50:
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
      applySoilRutting(envs[i].m, envs[i].d, envs[i].chassisId, envs[i].wheelIds)

  # A) Batched rollout: 1 ||< join over 64 envs x 500 steps (plain mj_step, chunkSize=4)
  for i in 0 ..< NumEnvs:
    mj_resetData(envs[i].m, envs[i].d)
    initFlatTerrain(envs[i].m)
  var t0 = getMonoTime().ticks
  for i in `||<`(0, NumEnvs, chunkSize = 4, workload = CpuBound):
    tids[i] = pthread_self()
    for _ in 0 ..< RolloutSteps:
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
  var t1 = getMonoTime().ticks
  let spsParRollPlain = float64(TotalEnvSteps) / (float64(t1 - t0) / 1e9)
  let threadsPlain = countDistinctThreads(tids)

  # B) Batched rollout: 1 ||< join over 64 envs x 500 steps (mj_step + rutting, chunkSize=4)
  for i in 0 ..< NumEnvs:
    mj_resetData(envs[i].m, envs[i].d)
    initFlatTerrain(envs[i].m)
  t0 = getMonoTime().ticks
  for i in `||<`(0, NumEnvs, chunkSize = 4, workload = CpuBound):
    tids[i] = pthread_self()
    for _ in 0 ..< RolloutSteps:
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
      applySoilRutting(envs[i].m, envs[i].d, envs[i].chassisId, envs[i].wheelIds)
  t1 = getMonoTime().ticks
  let spsParRollRut = float64(TotalEnvSteps) / (float64(t1 - t0) / 1e9)
  let threadsRut = countDistinctThreads(tids)

  # C) Step-synchronized RL loop: 500 outer steps x ||< over 64 envs (plain mj_step, chunkSize=16)
  for i in 0 ..< NumEnvs:
    mj_resetData(envs[i].m, envs[i].d)
    initFlatTerrain(envs[i].m)
  t0 = getMonoTime().ticks
  for _ in 0 ..< RolloutSteps:
    for i in `||<`(0, NumEnvs, chunkSize = 16, workload = CpuBound):
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
  t1 = getMonoTime().ticks
  let spsParSyncPlain = float64(TotalEnvSteps) / (float64(t1 - t0) / 1e9)

  # D) Step-synchronized RL loop: 500 outer steps x ||< over 64 envs (mj_step + rutting, chunkSize=16)
  for i in 0 ..< NumEnvs:
    mj_resetData(envs[i].m, envs[i].d)
    initFlatTerrain(envs[i].m)
  t0 = getMonoTime().ticks
  for _ in 0 ..< RolloutSteps:
    for i in `||<`(0, NumEnvs, chunkSize = 16, workload = CpuBound):
      setDrive(envs[i].d, 0.70, 0.25)
      mj_step(envs[i].m, envs[i].d)
      applySoilRutting(envs[i].m, envs[i].d, envs[i].chassisId, envs[i].wheelIds)
  t1 = getMonoTime().ticks
  let spsParSyncRut = float64(TotalEnvSteps) / (float64(t1 - t0) / 1e9)

  var allValid = true
  var minChanged = 999999
  var maxOor = 0
  for i in 0 ..< NumEnvs:
    let st = hfieldStats(envs[i].m)
    if st.changed < minChanged: minChanged = st.changed
    if st.outOfRange > maxOor: maxOor = st.outOfRange
    let z = envs[i].d.xpos[chassisId * 3 + 2]
    if not (z > 0.5 and z < 2.0):
      allValid = false

  echo "  Parallel 64-env batched rollout (mj_step only, cs=4)     : ", fmtF(spsParRollPlain, 1),
       " env-steps/sec (", fmtF(spsParRollPlain / singlePlain, 2), "x speedup, distinct_threads=", threadsPlain, ")"
  echo "  Parallel 64-env batched rollout (mj_step + rutting, cs=4): ", fmtF(spsParRollRut, 1),
       " env-steps/sec (", fmtF(spsParRollRut / singleRut, 2), "x speedup, distinct_threads=", threadsRut, ")"
  echo "  Parallel 64-env step-sync RL (mj_step only, cs=16)       : ", fmtF(spsParSyncPlain, 1),
       " env-steps/sec (", fmtF(spsParSyncPlain / singlePlain, 2), "x speedup)"
  echo "  Parallel 64-env step-sync RL (mj_step + rutting, cs=16)  : ", fmtF(spsParSyncRut, 1),
       " env-steps/sec (", fmtF(spsParSyncRut / singleRut, 2), "x speedup)"
  echo "  Post-parallel integrity (64 envs): valid=", allValid,
       " min_deformed_cells=", minChanged, " out_of_[0,1]=", maxOor
  echo ""

  for i in 0 ..< NumEnvs:
    mj_deleteData(envs[i].d)
    mj_deleteModel(envs[i].m)

proc main() =
  echo "MuJoCo C-API Stress Test #2 (Nimony 6.0.0)"
  echo "MuJoCo version: ", mj_versionString(), " (int=", mj_version(), ")"
  var errBuf: array[1024, char] = default(array[1024, char])
  let masterModel = mj_loadXML(XmlPath, nil, cast[cstring](addr errBuf[0]), 1024.cint)
  if masterModel == nil:
    echo "ERROR loading XML: ", cast[cstring](addr errBuf[0])
    return
  echo "Scene: ", XmlPath, " | nq=", masterModel.nq, " nv=", masterModel.nv,
       " nu=", masterModel.nu, " nbody=", masterModel.nbody,
       " hfield=", masterModel.hfield_ncol[0], "x", masterModel.hfield_nrow[0],
       " (", masterModel.hfield_size[0] * 2.0, "m x ", masterModel.hfield_size[1] * 2.0, "m)"
  echo ""

  let chassisId = mj_name2id(masterModel, mjOBJ_BODY, "chassis")
  let wheelIds: array[NumWheels, cint] = [
    mj_name2id(masterModel, mjOBJ_BODY, "wheel_fl"),
    mj_name2id(masterModel, mjOBJ_BODY, "wheel_fr"),
    mj_name2id(masterModel, mjOBJ_BODY, "wheel_rl"),
    mj_name2id(masterModel, mjOBJ_BODY, "wheel_rr")
  ]

  verifyLiveRutting(masterModel, chassisId, wheelIds)
  benchRollback(masterModel, chassisId, wheelIds)
  let (singlePlain, singleRut) = benchSingleEnv(masterModel, chassisId, wheelIds)
  benchParallel(masterModel, chassisId, wheelIds, singlePlain, singleRut)

  mj_deleteModel(masterModel)

main()
