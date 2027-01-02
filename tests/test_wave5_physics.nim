# Wave 5 Track B1 Deterministic Physics Probes & SoilParams Sweep Regression Suite
# Covers:
#   #42: Vehicle contact response across deformed-terrain cell boundaries
#        (flat, undeformed circuit, deep rut/berm, 1-HE & 3-HE crater edges)
#   #45: Client-to-kernel observation grid copy parity & zero-copy benchmark proof
#   #52: Repeated same-location HE crater rim accumulation & combat cadence
#   #110: ||<-parallel SoilParams sweep preset domain, bitwise serial-vs-parallel
#         determinism, and balanced-vs-default stall/deformation verification

{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, game/client/wan_replay, training/soil_sweep

type
  SuiteState = object
    passed: int
    failed: int

  CrossTrace = object
    dist: float32
    maxAy: float32
    maxImpulseNs: float32
    maxRollRate: float32
    maxPitchRate: float32
    maxClearance: float32
    bellyTicks: int
    flipped: bool
    finiteOk: bool
    endPos: Vec3
    endVel: Vec3
    endQ: Quat

proc check(st: var SuiteState; cond: bool; name: string) =
  if cond:
    st.passed += 1
    echo "  PASS: ", name
  else:
    st.failed += 1
    echo "  FAIL: ", name

func f32Bits(x: float32): uint32 {.inline.} =
  var v = x
  cast[ptr uint32](addr v)[]

func isFiniteF32(x: float32): bool {.inline.} =
  (f32Bits(x) and 0x7F800000'u32) != 0x7F800000'u32

func isFiniteVec3(v: Vec3): bool {.inline.} =
  isFiniteF32(v.x) and isFiniteF32(v.y) and isFiniteF32(v.z)

func stableCross(tr: CrossTrace; maxAyLim, minDist: float32): bool {.inline.} =
  tr.finiteOk and (not tr.flipped) and (tr.maxAy < maxAyLim) and (tr.dist >= minDist)

proc vecAngleDeg(a, b: Vec3): float32 =
  let d = clampF(dot(a, b), -1.0'f32, 1.0'f32)
  float32(arccos(float64(d)) * 180.0 / PI)

# --- #42 Helpers: Cell-Boundary Sampling & Controlled Crossings -------------

proc probeNormalLineX(g: SoilGrid; x0, x1, zFixed: float32;
                      maxHGap, maxNormDeg: var float32) =
  maxHGap = 0.0'f32
  maxNormDeg = 0.0'f32
  for ix in (int(x0) + 1) .. int(x1):
    let bx = float32(ix)
    var hL, sL, rL, hR, sR, rR = 0.0'f32
    var nL, nR = v3(0.0'f32, 1.0'f32, 0.0'f32)
    sampleSoil(g, bx - 0.0005'f32, zFixed, hL, sL, rL, nL)
    sampleSoil(g, bx + 0.0005'f32, zFixed, hR, sR, rR, nR)
    let hg = abs(hR - hL)
    let ang = vecAngleDeg(nL, nR)
    if hg > maxHGap: maxHGap = hg
    if ang > maxNormDeg: maxNormDeg = ang

proc initSettledTank(g: var SoilGrid; sx, sz, yawRad: float32; sp: SoilParams): Tank3D =
  var h0, s0, r0 = 0.0'f32
  var n0 = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, sx, sz, h0, s0, r0, n0)
  result = Tank3D(
    pos: v3(sx, h0 + 1.05'f32, sz),
    vel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    q: Quat(x: 0.0'f32, y: float32(sin(float64(yawRad) * 0.5)),
            z: 0.0'f32, w: float32(cos(float64(yawRad) * 0.5))),
    angVel: v3(0.0'f32, 0.0'f32, 0.0'f32)
  )
  var settleSp = sp
  settleSp.sinkageRate = 0.0'f32
  var carved, maxRut = 0.0'f32
  for _ in 0 ..< 20:
    stepTank3D(g, result, 0.0'f32, 0.0'f32, carved, maxRut, settleSp)

proc recordStepPeak(t: Tank3D; g: SoilGrid; prevVy: float32; tr: var CrossTrace) =
  var gh, gs, gr = 0.0'f32
  var gn = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, t.pos.x, t.pos.z, gh, gs, gr, gn)
  let dVy = abs(t.vel.y - prevVy)
  let ay = dVy / Dt
  let imp = 4200.0'f32 * dVy
  let clr = t.pos.y - gh
  if ay > tr.maxAy: tr.maxAy = ay
  if imp > tr.maxImpulseNs: tr.maxImpulseNs = imp
  if abs(t.angVel.x) > tr.maxRollRate: tr.maxRollRate = abs(t.angVel.x)
  if abs(t.angVel.z) > tr.maxPitchRate: tr.maxPitchRate = abs(t.angVel.z)
  if clr > tr.maxClearance: tr.maxClearance = clr

proc runCrossing(gIn: SoilGrid; sx, sz, yawRad: float32;
                 steps: int; sp: SoilParams): CrossTrace =
  result = default(CrossTrace)
  result.finiteOk = true
  var g = gIn
  var t = initSettledTank(g, sx, sz, yawRad, sp)
  var carved, maxRut = 0.0'f32
  var prevVy = t.vel.y
  for k in 0 ..< steps:
    stepTank3D(g, t, 0.90'f32, 0.90'f32, carved, maxRut, sp)
    if not (isFiniteVec3(t.pos) and isFiniteVec3(t.vel) and isFiniteVec3(t.angVel)):
      result.finiteOk = false
    if k >= 10:
      recordStepPeak(t, g, prevVy, result)
    if t.bellyDrag > 0.0'f32: result.bellyTicks += 1
    if t.flipped: result.flipped = true
    prevVy = t.vel.y
  let dx = t.pos.x - sx
  let dz = t.pos.z - sz
  result.dist = float32(sqrt(float64(dx * dx + dz * dz)))
  result.endPos = t.pos
  result.endVel = t.vel
  result.endQ = t.q

proc makeFrozenFastSp(): SoilParams =
  result = DefaultSoilParams
  result.sinkageRate = 0.0'f32
  result.mudDragScale = 0.5'f32

proc buildDeepRutGrid(): SoilGrid =
  result = default(SoilGrid)
  var rng = 0x517CC1B727220A95'u64
  initCircuit(result, rng, 0'i32)
  var carved, maxRut = 0.0'f32
  for _ in 0 ..< 16:
    for iz in 8 .. 20:
      let zf = float32(iz)
      carveMultiPassRut(result, 34.65'f32, zf, 14000.0'f32, 4.0'f32, 0.85'f32, 1.0'f32, 0.0'f32, carved, maxRut)
      carveMultiPassRut(result, 37.35'f32, zf, 14000.0'f32, 4.0'f32, 0.85'f32, 1.0'f32, 0.0'f32, carved, maxRut)

proc testIssue42FlatAndUndeformed(st: var SuiteState) =
  echo "[#42] Cell-boundary contact response: flat & undeformed terrain"
  var gFlat = default(SoilGrid)
  for i in 0 ..< GridCells:
    gFlat.height[i] = 2.0'f32; gFlat.baseHeight[i] = 2.0'f32; gFlat.softness[i] = 0.25'f32
  var hGap, nJump = 0.0'f32
  probeNormalLineX(gFlat, 25.0'f32, 45.0'f32, 11.5'f32, hGap, nJump)
  let trFlat = runCrossing(gFlat, 24.0'f32, 11.5'f32, 0.0'f32, 120, DefaultSoilParams)
  check(st, hGap == 0.0'f32 and nJump == 0.0'f32, "#42 flat grid zero height gap and zero normal jump")
  check(st, stableCross(trFlat, 1.5'f32, 30.0'f32), "#42 flat crossing smooth & stable")

  var gUndef = default(SoilGrid)
  var rng = 0x517CC1B727220A95'u64
  initCircuit(gUndef, rng, 0'i32)
  probeNormalLineX(gUndef, 24.0'f32, 44.0'f32, 11.5'f32, hGap, nJump)
  let trLive = runCrossing(gUndef, 24.0'f32, 11.5'f32, 0.0'f32, 120, DefaultSoilParams)
  let trFast = runCrossing(gUndef, 24.0'f32, 11.5'f32, 0.0'f32, 120, makeFrozenFastSp())
  check(st, hGap < 0.001'f32 and nJump < 0.5'f32, "#42 undeformed circuit continuous height & <0.5 deg normal jump")
  check(st, stableCross(trLive, 5.0'f32, 10.0'f32), "#42 undeformed live crossing stable (maxAy < 5 m/s2)")
  check(st, stableCross(trFast, 5.0'f32, 28.0'f32), "#42 undeformed high-speed crossing stable (maxAy < 5 m/s2)")

proc testIssue42RutCrossings(st: var SuiteState) =
  echo "[#42] Cell-boundary contact response: deep multi-pass rut/berm edges"
  let gRut = buildDeepRutGrid()
  var hGap, nJump = 0.0'f32
  probeNormalLineX(gRut, 31.0'f32, 41.0'f32, 11.5'f32, hGap, nJump)
  let trRut90 = runCrossing(gRut, 28.0'f32, 11.5'f32, 0.0'f32, 140, makeFrozenFastSp())
  let trRut45 = runCrossing(gRut, 29.0'f32, 17.5'f32, float32(PI * 0.25), 140, makeFrozenFastSp())
  check(st, hGap < 0.002'f32 and nJump > 40.0'f32, "#42 deep rut/berm continuous height & expected >40 deg bilinear jump")
  check(st, stableCross(trRut90, 20.0'f32, 25.0'f32), "#42 deep rut 90-deg high-speed crossing stable without flip")
  check(st, stableCross(trRut45, 15.0'f32, 25.0'f32), "#42 deep rut 45-deg oblique crossing stable without flip")

proc testIssue42CraterCrossings(st: var SuiteState) =
  echo "[#42] Cell-boundary contact response: 1-HE & 3-HE crater edges"
  var w1 = default(ClientWorld)
  initClientWorld(w1, 0'i32, false)
  blastCrater(w1, 36.0'f32, 11.5'f32)
  var hGap, nJump = 0.0'f32
  probeNormalLineX(w1.grid, 31.0'f32, 41.0'f32, 11.5'f32, hGap, nJump)
  let trC1 = runCrossing(w1.grid, 28.0'f32, 11.5'f32, 0.0'f32, 140, makeFrozenFastSp())
  let trC1Edge = runCrossing(w1.grid, 28.0'f32, 13.8'f32, 0.0'f32, 140, makeFrozenFastSp())
  let trC1Rep = runCrossing(w1.grid, 28.0'f32, 13.8'f32, 0.0'f32, 140, makeFrozenFastSp())
  check(st, hGap < 0.002'f32 and nJump > 20.0'f32 and nJump < 45.0'f32,
        "#42 1-HE crater continuous height & expected ~29 deg normal jump")
  check(st, stableCross(trC1, 15.0'f32, 25.0'f32) and stableCross(trC1Edge, 25.0'f32, 25.0'f32),
        "#42 1-HE crater center & rim-edge crossings stable without flip")
  let detOk = (f32Bits(trC1Edge.endPos.x) == f32Bits(trC1Rep.endPos.x)) and
              (f32Bits(trC1Edge.endPos.y) == f32Bits(trC1Rep.endPos.y)) and
              (f32Bits(trC1Edge.endVel.y) == f32Bits(trC1Rep.endVel.y))
  check(st, detOk, "#42 crater-edge crossing is bit-exact deterministic")

  var w3 = default(ClientWorld)
  initClientWorld(w3, 0'i32, false)
  for _ in 0 ..< 3: blastCrater(w3, 36.0'f32, 11.5'f32)
  probeNormalLineX(w3.grid, 31.0'f32, 41.0'f32, 11.5'f32, hGap, nJump)
  let trC3 = runCrossing(w3.grid, 28.0'f32, 11.5'f32, 0.0'f32, 140, makeFrozenFastSp())
  let trC3Edge = runCrossing(w3.grid, 28.0'f32, 13.8'f32, 0.0'f32, 140, makeFrozenFastSp())
  check(st, hGap < 0.002'f32 and nJump > 60.0'f32, "#42 3-HE crater continuous height & steep >60 deg normal jump")
  check(st, stableCross(trC3, 20.0'f32, 20.0'f32) and stableCross(trC3Edge, 40.0'f32, 15.0'f32),
        "#42 3-HE crater center & rim-edge crossings remain finite & upright")

# --- #45 Helpers: Zero-Copy Observation Prototype & Parity ------------------

proc cpDirDistLocal(pos: Vec3; gateIdx: int; dirOut: var Vec3; distOut: var float32) {.inline.} =
  let cp = gateIdx mod NumCps
  let gx = Checkpoints[cp][0] - pos.x
  let gz = Checkpoints[cp][1] - pos.z
  distOut = float32(sqrt(float64(gx * gx + gz * gz)))
  let inv = if distOut > 1e-4'f32: 1.0'f32 / distOut else: 0.0'f32
  dirOut = v3(gx * inv, 0.0'f32, gz * inv)

proc fillLookaheadDirect(g: SoilGrid; t: Tank3D; fwd: Vec3; obs: var array[ObsDim, float32]) =
  var hfx = fwd.x
  var hfz = fwd.z
  let hfl = float32(sqrt(float64(hfx * hfx + hfz * hfz)))
  if hfl > 1e-4'f32:
    hfx /= hfl; hfz /= hfl
  else:
    hfx = 1.0'f32; hfz = 0.0'f32
  let hrx = -hfz; let hrz = hfx
  var baseH, baseS, baseR = 0.0'f32
  sampleSoilObs(g, t.pos.x, t.pos.z, baseH, baseS, baseR)
  let latOffs: array[3, float32] = [-4.2'f32, 0.0'f32, 4.2'f32]
  for j in 0 ..< 3:
    var sh, ss, sr = 0.0'f32
    sampleSoilObs(g, t.pos.x + hfx * 6.5'f32 + hrx * latOffs[j],
                  t.pos.z + hfz * 6.5'f32 + hrz * latOffs[j], sh, ss, sr)
    obs[11 + j] = ss
    obs[14 + j] = clampF(sr * 1.6'f32, 0.0'f32, 2.0'f32)
    sampleSoilObs(g, t.pos.x + hfx * 11.5'f32 + hrx * (latOffs[j] * 1.35'f32),
                  t.pos.z + hfz * 11.5'f32 + hrz * (latOffs[j] * 1.35'f32), sh, ss, sr)
    obs[17 + j] = clampF((sh - baseH) * 0.45'f32, -2.0'f32, 2.0'f32)

proc buildObsDirect(g: SoilGrid; t: Tank3D; gateIdx: int32): array[ObsDim, float32] {.noinline.} =
  result = default(array[ObsDim, float32])
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let up = rotVec(t.q, v3(0.0'f32, 1.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))
  var dir0, dir1 = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var d0, d1 = 0.0'f32
  cpDirDistLocal(t.pos, int(gateIdx), dir0, d0)
  cpDirDistLocal(t.pos, int(gateIdx) + 1, dir1, d1)
  result[0] = clampF(dot(t.vel, fwd) / 11.0'f32, -2.0'f32, 2.0'f32)
  result[1] = clampF(dot(t.vel, right) / 6.0'f32, -2.0'f32, 2.0'f32)
  result[2] = clampF(dot(t.vel, up) / 6.0'f32, -2.0'f32, 2.0'f32)
  result[3] = fwd.y
  result[4] = right.y
  result[5] = clampF(dot(t.angVel, up) / 2.2'f32, -2.0'f32, 2.0'f32)
  result[6] = dot(dir0, fwd)
  result[7] = dot(dir0, right)
  result[8] = clampF(d0 / 35.0'f32, 0.0'f32, 1.5'f32)
  result[9] = dot(dir1, fwd)
  result[10] = dot(dir1, right)
  fillLookaheadDirect(g, t, fwd, result)
  result[20] = clampF(t.bellyDrag * 2.0'f32, 0.0'f32, 2.0'f32)

proc obsBitEqual(a, b: array[ObsDim, float32]): bool =
  for i in 0 ..< ObsDim:
    if f32Bits(a[i]) != f32Bits(b[i]): return false
  result = true

proc duelPrefixEqual(a: array[DuelObsDim, float32]; b: array[ObsDim, float32]): bool =
  for i in 0 ..< ObsDim:
    if f32Bits(a[i]) != f32Bits(b[i]): return false
  result = true

proc prepareDeformedWorld(): ClientWorld =
  result = default(ClientWorld)
  initClientWorld(result, 7'i32, false)
  var aq = default(AudioQueue)
  let inp0 = packInput(0.9'f32, 0.7'f32, Radians(0.1'f32), false, false, false)
  let inp1 = packInput(0.8'f32, 0.95'f32, Radians(-0.2'f32), true, false, false)
  for _ in 0 ..< 120:
    stepClientWorld(result, inp0, inp1, aq, false)
    resetAudioQueue(aq)
  result.gateIdx[0] = 3'i32
  result.gateIdx[1] = 11'i32

proc buildObsLegacyCopy(w: ClientWorld; idx: int): array[ObsDim, float32] {.noinline.} =
  var slot = default(EnvSlot)
  slot.grid = w.grid
  slot.tank = w.tanks[idx]
  slot.gateIdx = w.gateIdx[idx]
  result = buildObsArray(slot)

proc testIssue45ObsGridCopy(st: var SuiteState) =
  echo "[#45] Client-to-kernel observation grid copy parity & zero-copy regression guard"
  var w = prepareDeformedWorld()
  for slot in 0 ..< 2:
    let oProd = buildObsForTank(w, slot)
    let oLeg = buildObsLegacyCopy(w, slot)
    let oDir = buildObsDirect(w.grid, w.tanks[slot], w.gateIdx[slot])
    let oDuel = buildDuelObs(w, slot)
    check(st, obsBitEqual(oProd, oLeg), "#45 slot=" & $slot & " production buildObsForTank bit-identical to legacy EnvSlot copy")
    check(st, obsBitEqual(oProd, oDir), "#45 slot=" & $slot & " production buildObsForTank bit-identical to direct obs")
    check(st, duelPrefixEqual(oDuel, oProd), "#45 slot=" & $slot & " buildDuelObs prefix bit-identical to buildObsForTank")

  const N = 25_000
  var accLeg, accProd = 0.0'f64
  var t0 = getMonoTime()
  for i in 0 ..< N:
    w.tanks[i and 1].pos.x += 1e-6'f32
    let o = buildObsLegacyCopy(w, i and 1)
    accLeg += float64(o[0] + o[11] + o[14] + o[17] + o[20])
  let nsLeg = float64(inNanoseconds(getMonoTime() - t0)) / float64(N)

  t0 = getMonoTime()
  for i in 0 ..< N:
    w.tanks[i and 1].pos.x -= 1e-6'f32
    let o = buildObsForTank(w, i and 1)
    accProd += float64(o[0] + o[11] + o[14] + o[17] + o[20])
  let nsProd = float64(inNanoseconds(getMonoTime() - t0)) / float64(N)
  let speedup = nsLeg / max(1.0, nsProd)
  echo "  legacy48KiBCopy=", nsLeg, " ns/call | prod buildObsForTank=", nsProd, " ns/call | speedup=", speedup, "x"
  check(st, abs(accLeg - accProd) < 1e-3 and speedup > 5.0,
        "#45 production buildObsForTank matches legacy copy and is >5x faster (zero 48 KiB copy)")

# --- #52 Helpers: Repeated HE Crater Rim Accumulation -----------------------

proc measureCraterPeak(w: ClientWorld; wx, wz: float32;
                       maxCut, rimPeak: var float32) =
  let cx = int(wx + 0.5'f32)
  let cz = int(wz + 0.5'f32)
  maxCut = 0.0'f32
  rimPeak = 0.0'f32
  for dz in -6 .. 6:
    for dx in -6 .. 6:
      let ix = cx + dx; let iz = cz + dz
      if ix >= 2 and ix < GridW - 2 and iz >= 2 and iz < GridD - 2:
        let idx = cellIdx(ix, iz)
        let d = w.grid.height[idx] - w.grid.baseHeight[idx]
        if -d > maxCut: maxCut = -d
        if d > rimPeak: rimPeak = d

proc testIssue52RepeatedHeCrater(st: var SuiteState) =
  echo "[#52] Repeated same-location HE crater rim accumulation & saturation"
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32, false)
  let wx = 36.0'f32; let wz = 11.5'f32
  var cut1, rim1, cut4, rim4, cut10, rim10, cut20, rim20 = 0.0'f32
  var dCarved1, dCarved10, prevC = 0.0'f32
  for hit in 1 .. 20:
    blastCrater(w, wx, wz)
    let dc = w.carvedTotal - prevC
    prevC = w.carvedTotal
    if hit == 1: dCarved1 = dc; measureCraterPeak(w, wx, wz, cut1, rim1)
    elif hit == 4: measureCraterPeak(w, wx, wz, cut4, rim4)
    elif hit == 10: dCarved10 = dc; measureCraterPeak(w, wx, wz, cut10, rim10)
    elif hit == 20: measureCraterPeak(w, wx, wz, cut20, rim20)

  let expectedSat = 0.55'f32 + 0.98'f32 * 1.15'f32
  let expectedRimCap = 0.72'f32 * DefaultSoilParams.craterDepth
  check(st, abs(cut4 - expectedSat) < 1e-4'f32 and abs(cut20 - expectedSat) < 1e-4'f32,
        "#52 inner crater cut saturates at 1.677m by hit 4 and stays capped at hit 20")
  check(st, rim1 > 0.23'f32 and rim1 < 0.25'f32,
        "#52 1-hit HE rim uplift (~0.24m) is preserved bit-for-bit")
  check(st, rim10 <= expectedRimCap + 1e-4'f32 and rim20 <= expectedRimCap + 1e-4'f32 and rim20 >= expectedRimCap - 0.05'f32,
        "#52 repeated HE rim saturates cleanly at 0.72*depthScale (0.54m) without unbounded spires")
  check(st, dCarved10 < dCarved1 * 0.25'f32,
        "#52 per-hit inner excavation saturates (>75% drop by hit 10)")

  var w1 = default(ClientWorld)
  initClientWorld(w1, 0'i32, false)
  blastCrater(w1, wx, wz)
  let tr1 = runCrossing(w1.grid, 28.0'f32, 11.5'f32, 0.0'f32, 160, DefaultSoilParams)
  let tr20 = runCrossing(w.grid, 28.0'f32, 11.5'f32, 0.0'f32, 160, DefaultSoilParams)
  echo "  1-hit: flipped=", tr1.flipped, " dist=", tr1.dist, "m | 20-hit capped: flipped=", tr20.flipped, " dist=", tr20.dist, "m"
  check(st, (not tr1.flipped) and tr1.dist > 10.0'f32, "#52 1-hit HE crater remains upright & traversable")
  check(st, (not tr20.flipped) and tr20.dist > 6.0'f32, "#52 capped 20-hit HE crater stays upright & clears rim (no spire flip)")

proc drainCombatAudio(aq: var AudioQueue; f: int; fireFrames: var array[8, int];
                      fireCount, impactCount: var int; lastHitX, lastHitZ: var float32) =
  for ei in 0 ..< int(aq.len):
    if aq.events[ei].kind == evCannonFire and fireCount < 8:
      fireFrames[fireCount] = f; fireCount += 1
    elif aq.events[ei].kind == evHeImpact:
      impactCount += 1
      lastHitX = aq.events[ei].hitPos.x; lastHitZ = aq.events[ei].hitPos.z
  resetAudioQueue(aq)

proc testIssue52CombatCadence(st: var SuiteState) =
  echo "[#52] Realistic combat fireCd=42 cadence (5 HE shots via stepClientWorld)"
  var wc = default(ClientWorld)
  initClientWorld(wc, 0'i32, true)
  wc.tanks[1].pos = v3(10.0'f32, 5.0'f32, 36.0'f32)
  var aq = default(AudioQueue)
  var fireFrames = default(array[8, int])
  var fireCount, impactCount = 0
  var lastHitX, lastHitZ = 0.0'f32
  for f in 0 ..< 220:
    let inp0 = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
    let inp1 = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
    stepClientWorld(wc, inp0, inp1, aq, false)
    drainCombatAudio(aq, f, fireFrames, fireCount, impactCount, lastHitX, lastHitZ)
  var cadenceOk = fireCount >= 5
  for k in 1 ..< min(fireCount, 5):
    if fireFrames[k] - fireFrames[k - 1] < 42: cadenceOk = false
  var mCut, rPeak = 0.0'f32
  measureCraterPeak(wc, lastHitX, lastHitZ, mCut, rPeak)
  let trCombat = runCrossing(wc.grid, lastHitX - 10.0'f32, lastHitZ, 0.0'f32, 120, DefaultSoilParams)
  check(st, cadenceOk and impactCount >= 5, "#52 combat cadence fires >=5 HE shots at fireCd>=42 spacing")
  check(st, rPeak > 0.40'f32 and rPeak <= 0.72'f32 * DefaultSoilParams.craterDepth + 0.05'f32 and
        (not trCombat.flipped) and trCombat.dist > 10.0'f32,
        "#52 capped 5-shot combat rim remains upright & traversable")

# --- #110 Helpers: SoilParams Sweep Presets & ||< Bitwise Determinism -------

proc oneOutcomeBitEqual(a, b: EpisodeOutcome): bool {.inline.} =
  let intEq = (a.finalHash == b.finalHash) and (a.steps == b.steps) and
              (a.gates == b.gates) and (a.bellyTicks == b.bellyTicks) and
              (a.winner == b.winner) and (a.heImpacts == b.heImpacts)
  let fEq = (f32Bits(a.carvedVol) == f32Bits(b.carvedVol)) and
            (f32Bits(a.maxRut) == f32Bits(b.maxRut)) and
            (f32Bits(a.maxRim) == f32Bits(b.maxRim))
  intEq and fEq

proc outcomesBitEqual(a, b: seq[EpisodeOutcome]): bool =
  if a.len != b.len: return false
  for i in 0 ..< a.len:
    if not oneOutcomeBitEqual(a[i], b[i]): return false
  result = true

proc testIssue110Presets(st: var SuiteState; presets: seq[SweepPreset]) =
  echo "[#110] SoilParams sweep preset domain validation"
  check(st, presets.len >= 12, "#110 sweep defines >= 12 SoilParams configs")
  var allValid = true
  var foundMask = 0
  for i in 0 ..< presets.len:
    var err = ""
    if not validateSoilParams(presets[i].sp, err): allValid = false
    if presets[i].name == "default" and presets[i].sp == DefaultSoilParams: foundMask = foundMask or 1
    elif presets[i].name == "balanced": foundMask = foundMask or 2
    elif presets[i].name == "firm": foundMask = foundMask or 4
    elif presets[i].name == "deep-mud": foundMask = foundMask or 8
  check(st, allValid, "#110 all 12 sweep presets pass canonical validateSoilParams bounds")
  check(st, foundMask == 15, "#110 includes default, balanced, firm, and deep-mud presets")

proc testIssue110Determinism(st: var SuiteState; presets: seq[SweepPreset];
                             pol256, pol48: ptr PpoPolicy; bot: ScriptedBotPolicy) =
  echo "[#110] Serial vs ||< parallel bitwise determinism across 32 paired episodes"
  var corePresets = @[presets[0], presets[1], presets[2], presets[3]]
  let detTasks = buildSweepTasks(corePresets, pairCount = 1)
  let serOut = runSweepSerial(detTasks, pol256, pol48, bot, maxSteps = 240)
  let parOut1 = runSweepParallel(detTasks, pol256, pol48, bot, maxSteps = 240)
  let parOut2 = runSweepParallel(detTasks, pol256, pol48, bot, maxSteps = 240)
  check(st, outcomesBitEqual(serOut, parOut1),
        "#110 ||< parallel sweep matches serial execution bit-for-bit across 32 episodes")
  check(st, outcomesBitEqual(parOut1, parOut2),
        "#110 repeated ||< parallel sweep is bit-exact deterministic")

proc testIssue110SweepComparison(st: var SuiteState; presets: seq[SweepPreset];
                                 pol256, pol48: ptr PpoPolicy; bot: ScriptedBotPolicy) =
  echo "[#110] Full-horizon default vs balanced sweep separation"
  var cmpPresets = @[presets[0], presets[1]]
  let cmpTasks = buildSweepTasks(cmpPresets, pairCount = 1)
  let cmpOut = runSweepParallel(cmpTasks, pol256, pol48, bot, maxSteps = MaxSweepSteps)
  let sums = summarizeSweep(cmpPresets, cmpOut)
  echo "  default:  belly=", sums[0].bellyTickPct, "% stall=", sums[0].stalledEpPct,
       "% gates=", sums[0].meanGatesTotal, " carved=", sums[0].meanCarvedVol, "m3"
  echo "  balanced: belly=", sums[1].bellyTickPct, "% stall=", sums[1].stalledEpPct,
       "% gates=", sums[1].meanGatesTotal, " carved=", sums[1].meanCarvedVol, "m3"
  check(st, sums[1].bellyTickPct < 10.0 and sums[1].bellyTickPct < sums[0].bellyTickPct * 0.25,
        "#110 balanced preset reduces belly-drag ticks by >75% vs default")
  check(st, sums[1].stalledEpPct < sums[0].stalledEpPct and sums[1].meanGatesTotal > sums[0].meanGatesTotal,
        "#110 balanced preset lowers stall rate and clears more gates than default")
  check(st, sums[1].meanCarvedVol > 25.0 and sums[1].meanMaxRut > 0.5,
        "#110 balanced preset preserves visible rutting & carved soil volume")

proc main() =
  var st = default(SuiteState)
  testIssue42FlatAndUndeformed(st)
  testIssue42RutCrossings(st)
  testIssue42CraterCrossings(st)
  testIssue45ObsGridCopy(st)
  testIssue52RepeatedHeCrater(st)
  testIssue52CombatCadence(st)

  let presets = defaultSweepPresets()
  var pol256 = loadPpoPolicy("assets/ppo_weights_h256_duel.bin")
  var pol48 = loadPpoPolicy("assets/ppo_weights_h48.bin")
  check(st, pol256.loaded and pol256.isDuel and pol48.loaded and (not pol48.isDuel),
        "#110 loaded actual H256 duel and H48 solo PPO weight files")
  let bot = initScriptedBot()
  testIssue110Presets(st, presets)
  testIssue110Determinism(st, presets, addr pol256, addr pol48, bot)
  testIssue110SweepComparison(st, presets, addr pol256, addr pol48, bot)

  echo "================================================================================"
  echo "WAVE 5 TRACK B1 PHYSICS SUITE: ", st.passed, " passed, ", st.failed, " failed"
  echo "================================================================================"
  if st.failed > 0:
    quit(1)

main()
