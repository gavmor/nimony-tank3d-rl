# Shared 3D 6-DOF Tracked Tank + Multi-Lap Deformable Soil Physics Core
# Used by both the C-ABI shared library (tank3d_vec_env.nim) and pure-Nimony PPO (train_ppo.nim).

{.passC: "-ffp-contract=off".}
{.feature: "staticContracts".}

import std / math

const
  GridW* = 64
  GridD* = 48
  GridCells* = GridW * GridD
  CellSize* = 1.0'f32
  Dt* = 1.0'f32 / 30.0'f32
  NumLaps* = 3
  NumCps* = 6
  TotalGates* = NumLaps * NumCps
  EpisodeSteps* = 1260
  GateRadius* = 6.2'f32

  ObsDim* = 21
  ActDim* = 2
  InfoDim* = 4

  Checkpoints*: array[NumCps, array[2, float32]] = [
    [48.0'f32, 11.5'f32],
    [53.5'f32, 24.0'f32],
    [47.0'f32, 36.5'f32],
    [17.0'f32, 36.5'f32],
    [10.5'f32, 24.0'f32],
    [18.0'f32, 11.5'f32]
  ]

  WheelX*: array[6, float32] = [-1.65'f32, 0.0'f32, 1.65'f32, -1.65'f32, 0.0'f32, 1.65'f32]
  WheelZ*: array[6, float32] = [-1.35'f32, -1.35'f32, -1.35'f32, 1.35'f32, 1.35'f32, 1.35'f32]
  WheelRestY* = -0.65'f32
  WheelRadius* = 0.45'f32
  SuspRestLen* = 0.72'f32

type
  Vec3* = object
    x*, y*, z*: float32

  Quat* = object
    x*, y*, z*, w*: float32

  SoilGrid* = object
    height*: array[GridCells, float32]
    baseHeight*: array[GridCells, float32]
    softness*: array[GridCells, float32]
    rutDepth*: array[GridCells, float32]

  SoilParams* = object
    sinkageRate*: float32
    bermRatio*: float32
    thixotropy*: float32
    mudDragScale*: float32
    bellyDragScale*: float32
    craterRadius*: float32
    craterDepth*: float32

  Tank3D* = object
    pos*: Vec3
    vel*: Vec3
    q*: Quat
    angVel*: Vec3
    leftSpin*: float32
    rightSpin*: float32
    bellyDrag*: float32
    avgRutUnder*: float32
    flipped*: bool

const
  DefaultSoilParams* = SoilParams(
    sinkageRate: 0.024'f32,
    bermRatio: 0.18'f32,
    thixotropy: 0.22'f32,
    mudDragScale: 1.0'f32,
    bellyDragScale: 1.0'f32,
    craterRadius: 3.2'f32,
    craterDepth: 0.75'f32
  )

  BalancedSoilParams* = SoilParams(
    sinkageRate: 0.016'f32,
    bermRatio: 0.16'f32,
    thixotropy: 0.16'f32,
    mudDragScale: 0.68'f32,
    bellyDragScale: 0.55'f32,
    craterRadius: 3.0'f32,
    craterDepth: 0.60'f32
  )

func defaultSoilParams*(): SoilParams {.inline.} =
  DefaultSoilParams

func balancedSoilParams*(): SoilParams {.inline.} =
  BalancedSoilParams

type

  EnvSlot* = object
    grid*: SoilGrid
    tank*: Tank3D
    rng*: uint64
    gateIdx*: int32
    stepCount*: int32
    prevDist*: float32
    epReturn*: float32
    carvedTotal*: float32
    maxRut*: float32
    domainRand*: int32

  StepOutcome* = object
    reward*: float32
    done*: bool
    finished*: bool
    truncated*: bool
    flipped*: bool
    epReturn*: float32
    gatesCleared*: int32
    maxRut*: float32
    epSteps*: int32

# --- Math & PRNG helpers ---------------------------------------------------

func v3*(x, y, z: float32): Vec3 {.inline.} =
  Vec3(x: x, y: y, z: z)

func `+`*(a, b: Vec3): Vec3 {.inline.} =
  Vec3(x: a.x + b.x, y: a.y + b.y, z: a.z + b.z)

func `-`*(a, b: Vec3): Vec3 {.inline.} =
  Vec3(x: a.x - b.x, y: a.y - b.y, z: a.z - b.z)

func `*`*(a: Vec3; s: float32): Vec3 {.inline.} =
  Vec3(x: a.x * s, y: a.y * s, z: a.z * s)

func dot*(a, b: Vec3): float32 {.inline.} =
  a.x * b.x + a.y * b.y + a.z * b.z

func cross*(a, b: Vec3): Vec3 {.inline.} =
  Vec3(
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x
  )

func lenSq*(a: Vec3): float32 {.inline.} =
  a.x * a.x + a.y * a.y + a.z * a.z

func clampF*(x, lo, hi: float32): float32 {.inline.} =
  if x < lo: return lo
  if x > hi: return hi
  return x

func normQuat*(q: Quat): Quat {.inline.} =
  let l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
  if l2 < 1e-12'f32:
    return Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32)
  let inv = 1.0'f32 / float32(sqrt(float64(l2)))
  Quat(x: q.x * inv, y: q.y * inv, z: q.z * inv, w: q.w * inv)

func rotVec*(q: Quat; v: Vec3): Vec3 {.inline.} =
  let u = v3(q.x, q.y, q.z)
  let t = cross(u, v) * 2.0'f32
  result = v + t * q.w + cross(u, t)

func rotVecInv*(q: Quat; v: Vec3): Vec3 {.inline.} =
  let qi = Quat(x: -q.x, y: -q.y, z: -q.z, w: q.w)
  rotVec(qi, v)

func integrateQuat*(q: Quat; w: Vec3; dt: float32): Quat {.inline.} =
  let half = 0.5'f32 * dt
  let dx = (w.x * q.w + w.y * q.z - w.z * q.y) * half
  let dy = (w.y * q.w + w.z * q.x - w.x * q.z) * half
  let dz = (w.z * q.w + w.x * q.y - w.y * q.x) * half
  let dw = (-w.x * q.x - w.y * q.y - w.z * q.z) * half
  normQuat(Quat(x: q.x + dx, y: q.y + dy, z: q.z + dz, w: q.w + dw))

func nextU64*(s: var uint64): uint64 =
  var x = s
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  s = x
  result = x * 2685821657736338717'u64

func rand01*(s: var uint64): float32 =
  float32(float64(nextU64(s) shr 11) * (1.0 / 9007199254740992.0))

func randNormal*(s: var uint64): float32 =
  var u1 = float64(nextU64(s) shr 11) * (1.0 / 9007199254740992.0)
  if u1 < 1e-12: u1 = 1e-12
  let u2 = float64(nextU64(s) shr 11) * (1.0 / 9007199254740992.0)
  result = float32(sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2))

func clampGridCoord*(v, lo, hi: int): int {.inline,
    requires: lo <= hi,
    ensures: (result >= lo and result <= hi).} =
  if v < lo: return lo
  if v > hi: return hi
  return v

func cellIdx*(ix, iz: int): int {.inline,
    requires: (ix >= 0 and ix < GridW and iz >= 0 and iz < GridD),
    ensures: (result >= 0 and result < GridCells).} =
  iz * GridW + ix

func heightAt*(g: var SoilGrid; ix, iz: int): var float32 {.establishesBorrow, inline,
    requires: (ix >= 0 and ix < GridW and iz >= 0 and iz < GridD).} =
  let idx = cellIdx(ix, iz)
  {.assert: (idx >= 0 and idx < GridCells).}
  g.height[idx]

func applyCappedCraterRimCell*(g: var SoilGrid; ix, iz: int;
                               rimAdd, depthScale: float32) {.inline,
    requires: (ix >= 0 and ix < GridW and iz >= 0 and iz < GridD).} =
  ## Add HE crater rim uplift capped at `baseHeight + 0.72 * depthScale` (#52)
  ## without lowering terrain already raised above the cap by adjacent berms.
  let idx = cellIdx(ix, iz)
  let safeDepth = if depthScale > 0.0'f32: depthScale else: 0.0'f32
  let maxRim = g.baseHeight[idx] + 0.72'f32 * safeDepth
  let curH = heightAt(g, ix, iz)
  if curH < maxRim:
    heightAt(g, ix, iz) = min(maxRim, curH + rimAdd)

# --- Terrain & Physics -----------------------------------------------------

func mudPatch(x, z, cx, cz, rx, rz: float64): float64 {.inline.} =
  let mx = (x - cx) / rx
  let mz = (z - cz) / rz
  exp(-(mx * mx + mz * mz))

func initCircuitCell(g: var SoilGrid; ix, iz: int; mudShiftX, mudShiftZ: float32) {.
    requires: (ix >= 0 and ix < GridW and iz >= 0 and iz < GridD).} =
  let z = float64(iz)
  let x = float64(ix)
  let ex = (x - 32.0) / 21.5
  let ez = (z - 24.0) / 13.5
  let r = sqrt(ex * ex + ez * ez)

  var h = 2.0 + 0.35 * sin(x * 0.13) * cos(z * 0.15)
  if r < 0.62:
    let t = (0.62 - r) / 0.62
    h += t * t * 3.8
  elif r > 1.24:
    let t = min((r - 1.24) / 0.45, 1.0)
    h += t * t * 2.4

  let trackBand = exp(-((r - 0.98) * (r - 0.98)) / 0.085)
  let eastMud = mudPatch(x, z, 50.0 + float64(mudShiftX) * 0.4, 24.0 + float64(mudShiftZ), 7.5, 8.5)
  let westMud = mudPatch(x, z, 13.5 - float64(mudShiftX) * 0.4, 24.0 - float64(mudShiftZ), 7.5, 8.5)
  let southMud = mudPatch(x, z, 32.0 + float64(mudShiftX), 34.5, 13.0, 4.5)

  h -= 0.55 * (eastMud + westMud) + 0.40 * southMud
  var soft = 0.28 + 0.44 * trackBand + 0.24 * eastMud + 0.24 * westMud + 0.20 * southMud
  if soft > 0.95: soft = 0.95

  let idx = cellIdx(ix, iz)
  g.height[idx] = float32(h)
  g.baseHeight[idx] = float32(h)
  g.softness[idx] = float32(soft)
  g.rutDepth[idx] = 0.0'f32

func stampDomainRandRuts(g: var SoilGrid; rng: var uint64) =
  for rIdx in 0 ..< 3:
    let ang = float64(rand01(rng)) * 2.0 * PI
    let rad = 0.86 + float64(rand01(rng)) * 0.26
    let rx = int(32.0 + cos(ang) * 21.5 * rad)
    let rz = int(24.0 + sin(ang) * 13.5 * rad)
    for dz in -1 .. 1:
      for dx in -2 .. 2:
        let ix = rx + dx
        let iz = rz + dz
        if ix >= 3 and ix < GridW - 3 and iz >= 3 and iz < GridD - 3:
          let idx = cellIdx(ix, iz)
          let cut = 0.45'f32 * (1.0'f32 - float32(abs(dz)) * 0.35'f32)
          g.height[idx] -= cut
          g.rutDepth[idx] += cut

func initCircuit*(g: var SoilGrid; rng: var uint64; domainRand: int32) =
  let mudShiftX = if domainRand != 0: (rand01(rng) - 0.5'f32) * 8.0'f32 else: 0.0'f32
  let mudShiftZ = if domainRand != 0: (rand01(rng) - 0.5'f32) * 6.0'f32 else: 0.0'f32
  for iz in 0 ..< GridD:
    for ix in 0 ..< GridW:
      initCircuitCell(g, ix, iz, mudShiftX, mudShiftZ)
  if domainRand != 0:
    stampDomainRandRuts(g, rng)

func bilerp4(v00, v10, v01, v11, fx, fz: float32): float32 {.inline.} =
  (v00 + (v10 - v00) * fx) * (1.0'f32 - fz) + (v01 + (v11 - v01) * fx) * fz

func sampleSoil*(g: SoilGrid; wx, wz: float32;
                 hOut, softOut, rutOut: var float32; nOut: var Vec3) =
  let cx = clampF(wx / CellSize, 1.0'f32, float32(GridW - 3))
  let cz = clampF(wz / CellSize, 1.0'f32, float32(GridD - 3))
  let ix = clampGridCoord(int(cx), 1, GridW - 3)
  let iz = clampGridCoord(int(cz), 1, GridD - 3)
  let fx = cx - float32(ix)
  let fz = cz - float32(iz)

  let i00 = cellIdx(ix, iz)
  let i10 = cellIdx(ix + 1, iz)
  let i01 = cellIdx(ix, iz + 1)
  let i11 = cellIdx(ix + 1, iz + 1)

  let h00 = g.height[i00]
  let h10 = g.height[i10]
  let h01 = g.height[i01]
  let h11 = g.height[i11]
  hOut = bilerp4(h00, h10, h01, h11, fx, fz)
  softOut = bilerp4(g.softness[i00], g.softness[i10], g.softness[i01], g.softness[i11], fx, fz)
  rutOut = bilerp4(g.rutDepth[i00], g.rutDepth[i10], g.rutDepth[i01], g.rutDepth[i11], fx, fz)

  let dhdx = ((h10 - h00) * (1.0'f32 - fz) + (h11 - h01) * fz) / CellSize
  let dhdz = ((h01 - h00) * (1.0'f32 - fx) + (h11 - h10) * fx) / CellSize
  let invL = 1.0'f32 / float32(sqrt(float64(dhdx * dhdx + 1.0'f32 + dhdz * dhdz)))
  nOut = v3(-dhdx * invL, invL, -dhdz * invL)

func sampleSoilObs*(g: SoilGrid; wx, wz: float32;
                    hOut, softOut, rutOut: var float32) {.inline.} =
  ## Fast bilinear soil probe for observations (omits surface-normal sqrt/div).
  let cx = clampF(wx / CellSize, 1.0'f32, float32(GridW - 3))
  let cz = clampF(wz / CellSize, 1.0'f32, float32(GridD - 3))
  let ix = clampGridCoord(int(cx), 1, GridW - 3)
  let iz = clampGridCoord(int(cz), 1, GridD - 3)
  let fx = cx - float32(ix)
  let fz = cz - float32(iz)

  let i00 = cellIdx(ix, iz)
  let i10 = cellIdx(ix + 1, iz)
  let i01 = cellIdx(ix, iz + 1)
  let i11 = cellIdx(ix + 1, iz + 1)

  hOut = bilerp4(g.height[i00], g.height[i10], g.height[i01], g.height[i11], fx, fz)
  softOut = bilerp4(g.softness[i00], g.softness[i10], g.softness[i01], g.softness[i11], fx, fz)
  rutOut = bilerp4(g.rutDepth[i00], g.rutDepth[i10], g.rutDepth[i01], g.rutDepth[i11], fx, fz)

func depositRutBerm(g: var SoilGrid; ix, iz: int;
                    sideDirX, sideDirZ, berm: float32) {.inline,
    requires: (ix >= 2 and ix < GridW - 2 and iz >= 2 and iz < GridD - 2).} =
  let sx = if sideDirX > 0.35'f32: 1 elif sideDirX < -0.35'f32: -1 else: 0
  let sz = if sideDirZ > 0.35'f32: 1 elif sideDirZ < -0.35'f32: -1 else: 0
  if sx != 0 or sz != 0:
    heightAt(g, ix + sx, iz + sz) += berm
    heightAt(g, ix - sx, iz - sz) += berm
  else:
    heightAt(g, ix, iz + 1) += berm
    heightAt(g, ix, iz - 1) += berm

func carveMultiPassRut*(g: var SoilGrid; wx, wz: float32;
                        loadN, slipSpeed, soft: float32;
                        sideDirX, sideDirZ: float32;
                        carvedTotal: var float32; maxRut: var float32;
                        sp: SoilParams = DefaultSoilParams) =
  let ix = int(wx / CellSize + 0.5'f32)
  let iz = int(wz / CellSize + 0.5'f32)
  if ix < 2 or ix >= GridW - 2 or iz < 2 or iz >= GridD - 2:
    return

  let idx = cellIdx(ix, iz)
  let maxDepth = 0.25'f32 + soft * 1.15'f32
  let curDepth = g.baseHeight[idx] - g.height[idx]
  if curDepth >= maxDepth:
    return

  let pressureTerm = clampF(loadN / 11000.0'f32, 0.0'f32, 2.0'f32)
  let slipTerm = 0.40'f32 + clampF(slipSpeed * 0.22'f32, 0.0'f32, 2.2'f32)
  let churnBoost = 1.0'f32 + min(g.rutDepth[idx] * 0.85'f32, 0.95'f32)
  var delta = soft * soft * pressureTerm * slipTerm * churnBoost * sp.sinkageRate
  if delta < 0.0005'f32:
    return
  if curDepth + delta > maxDepth:
    delta = maxDepth - curDepth

  g.height[idx] -= delta
  g.rutDepth[idx] += delta
  carvedTotal += delta
  if g.rutDepth[idx] > maxRut:
    maxRut = g.rutDepth[idx]

  depositRutBerm(g, ix, iz, sideDirX, sideDirZ, delta * sp.bermRatio)

  if g.softness[idx] > 0.45'f32:
    g.softness[idx] = min(0.98'f32, g.softness[idx] + delta * sp.thixotropy)

func computeContactFrame(fwd, gN: Vec3; tFwd, tLat: var Vec3) {.inline.} =
  tFwd = fwd - gN * dot(fwd, gN)
  let tfL = float32(sqrt(float64(lenSq(tFwd))))
  if tfL > 1e-4'f32: tFwd = tFwd * (1.0'f32 / tfL) else: tFwd = v3(1.0'f32, 0.0'f32, 0.0'f32)
  tLat = cross(gN, tFwd)
  let tlL = float32(sqrt(float64(lenSq(tLat))))
  if tlL > 1e-4'f32: tLat = tLat * (1.0'f32 / tlL) else: tLat = v3(0.0'f32, 0.0'f32, 1.0'f32)

func computeWheelForce(wVel, gN, fwd: Vec3; comp, soft, rut, desiredV: float32;
                       sp: SoilParams; fNormOut, slipOut: var float32): Vec3 =
  let clampedComp = clampF(comp, 0.0'f32, SuspRestLen + 0.55'f32)
  let vNorm = dot(wVel, gN)
  let soilStiff = 26000.0'f32 * (1.0'f32 - 0.48'f32 * soft)
  let soilDamp = 3200.0'f32 * (1.0'f32 + 0.50'f32 * soft)
  var fNorm = clampedComp * soilStiff - vNorm * soilDamp
  if fNorm < 0.0'f32: fNorm = 0.0'f32
  fNormOut = fNorm

  var tFwd = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var tLat = v3(0.0'f32, 0.0'f32, 0.0'f32)
  computeContactFrame(fwd, gN, tFwd, tLat)

  let vLong = dot(wVel, tFwd)
  let vSide = dot(wVel, tLat)
  let slip = desiredV - vLong
  slipOut = slip

  let rutFactor = clampF(rut * 1.15'f32, 0.0'f32, 1.0'f32)
  let muLong = max(0.18'f32, 1.02'f32 - 0.52'f32 * soft - 0.34'f32 * rutFactor)
  let muLat = max(0.30'f32, 1.15'f32 - 0.45'f32 * soft)
  let maxTract = fNorm * muLong
  let fDrive = clampF(slip * 2300.0'f32 * (1.0'f32 - 0.45'f32 * soft - 0.35'f32 * rutFactor), -maxTract, maxTract)
  let fLat = clampF(-vSide * 2500.0'f32, -fNorm * muLat, fNorm * muLat)
  let mudDrag = -vLong * (soft * soft * 950.0'f32 + rutFactor * rutFactor * 1850.0'f32) * sp.mudDragScale

  result = gN * fNorm + tFwd * (fDrive + mudDrag) + tLat * fLat

func stepWheelContact(g: var SoilGrid; t: Tank3D; wi: int;
                      fwd, right: Vec3; force, torque: var Vec3;
                      rutAccum, carvedTotal, maxRut: var float32;
                      sp: SoilParams) {.requires: (wi >= 0 and wi < 6).} =
  let localW = v3(WheelX[wi], WheelRestY, WheelZ[wi])
  let rWorld = rotVec(t.q, localW)
  let wPos = t.pos + rWorld
  let wVel = t.vel + cross(t.angVel, rWorld)

  var gH, soft, rut = 0.0'f32
  var gN = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, wPos.x, wPos.z, gH, soft, rut, gN)

  let comp = gH - (wPos.y - WheelRadius)
  if comp > 0.0'f32:
    let desiredV = if wi < 3: t.leftSpin else: t.rightSpin
    var fNorm, slip = 0.0'f32
    let wf = computeWheelForce(wVel, gN, fwd, comp, soft, rut, desiredV, sp, fNorm, slip)
    force = force + wf
    torque = torque + cross(rWorld, wf)
    carveMultiPassRut(g, wPos.x, wPos.z, fNorm, abs(slip), soft, right.x, right.z, carvedTotal, maxRut, sp)
    rutAccum += rut

func applyBellyContact(g: SoilGrid; t: var Tank3D;
                       force, torque: var Vec3; sp: SoilParams) =
  var hullH, hullSoft, hullRut = 0.0'f32
  var hullN = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, t.pos.x, t.pos.z, hullH, hullSoft, hullRut, hullN)
  let bellyPen = hullH - (t.pos.y - 0.48'f32)
  if bellyPen > 0.0'f32:
    t.bellyDrag = bellyPen
    let bellyLift = bellyPen * 16000.0'f32 - dot(t.vel, hullN) * 3500.0'f32
    if bellyLift > 0.0'f32:
      force = force + hullN * bellyLift
    let dragK = (2600.0'f32 + 4800.0'f32 * hullSoft) * clampF(bellyPen * 2.5'f32, 0.0'f32, 1.6'f32) * sp.bellyDragScale
    force = force - t.vel * dragK
    torque = torque - t.angVel * (dragK * 0.45'f32)
  else:
    t.bellyDrag = 0.0'f32

func integrateTankBody(t: var Tank3D; force, torque: Vec3) =
  const
    InvMass = 1.0'f32 / 4200.0'f32
    InvIx = 1.0'f32 / 3800.0'f32
    InvIy = 1.0'f32 / 7400.0'f32
    InvIz = 1.0'f32 / 6400.0'f32

  let dampedF = force - t.vel * 150.0'f32
  let dampedT = torque - t.angVel * 920.0'f32

  t.vel = t.vel + dampedF * (InvMass * Dt)
  let spd2 = lenSq(t.vel)
  if spd2 > 256.0'f32:
    t.vel = t.vel * (16.0'f32 / float32(sqrt(float64(spd2))))

  let localTau = rotVecInv(t.q, dampedT)
  let localAlpha = v3(localTau.x * InvIx, localTau.y * InvIy, localTau.z * InvIz)
  let worldAlpha = rotVec(t.q, localAlpha)
  t.angVel = t.angVel + worldAlpha * Dt
  let w2 = lenSq(t.angVel)
  if w2 > 25.0'f32:
    t.angVel = t.angVel * (5.0'f32 / float32(sqrt(float64(w2))))

  t.pos = t.pos + t.vel * Dt
  t.q = integrateQuat(t.q, t.angVel, Dt)

  t.pos.x = clampF(t.pos.x, 3.0'f32, float32(GridW - 4))
  t.pos.z = clampF(t.pos.z, 3.0'f32, float32(GridD - 4))

  let newUp = rotVec(t.q, v3(0.0'f32, 1.0'f32, 0.0'f32))
  if newUp.y < 0.25'f32:
    t.flipped = true

func stepTank3D*(g: var SoilGrid; t: var Tank3D;
                 leftCmd, rightCmd: float32;
                 carvedTotal: var float32; maxRut: var float32;
                 sp: SoilParams = DefaultSoilParams) =
  const
    Mass = 4200.0'f32
    Gravity = 9.81'f32
    MaxTrackSpeed = 14.5'f32

  let targetL = clampF(leftCmd, -1.0'f32, 1.0'f32) * MaxTrackSpeed
  let targetR = clampF(rightCmd, -1.0'f32, 1.0'f32) * MaxTrackSpeed
  t.leftSpin = t.leftSpin * 0.72'f32 + targetL * 0.28'f32
  t.rightSpin = t.rightSpin * 0.72'f32 + targetR * 0.28'f32

  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))

  var force = v3(0.0'f32, -Mass * Gravity, 0.0'f32)
  var torque = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var rutAccum = 0.0'f32

  for wi in 0 ..< 6:
    stepWheelContact(g, t, wi, fwd, right, force, torque, rutAccum, carvedTotal, maxRut, sp)

  t.avgRutUnder = rutAccum / 6.0'f32
  applyBellyContact(g, t, force, torque, sp)
  integrateTankBody(t, force, torque)

func checkpointDirDist(pos: Vec3; gateIdx: int;
                       dirOut: var Vec3; distOut: var float32) {.inline.} =
  let cp = clampGridCoord(gateIdx mod NumCps, 0, NumCps - 1)
  let gx = Checkpoints[cp][0] - pos.x
  let gz = Checkpoints[cp][1] - pos.z
  distOut = float32(sqrt(float64(gx * gx + gz * gz)))
  let inv = if distOut > 1e-4'f32: 1.0'f32 / distOut else: 0.0'f32
  dirOut = v3(gx * inv, 0.0'f32, gz * inv)

func fillSoilLookaheadObs(g: SoilGrid; pos: Vec3; fwd: Vec3; obs: var array[ObsDim, float32]) =
  var hfx = fwd.x
  var hfz = fwd.z
  let hfl = float32(sqrt(float64(hfx * hfx + hfz * hfz)))
  if hfl > 1e-4'f32:
    hfx /= hfl
    hfz /= hfl
  else:
    hfx = 1.0'f32
    hfz = 0.0'f32
  let hrx = -hfz
  let hrz = hfx

  var baseH, baseS, baseR = 0.0'f32
  sampleSoilObs(g, pos.x, pos.z, baseH, baseS, baseR)

  let latOffs: array[3, float32] = [-4.2'f32, 0.0'f32, 4.2'f32]
  for j in 0 ..< 3:
    var sh, ss, sr = 0.0'f32
    let px1 = pos.x + hfx * 6.5'f32 + hrx * latOffs[j]
    let pz1 = pos.z + hfz * 6.5'f32 + hrz * latOffs[j]
    sampleSoilObs(g, px1, pz1, sh, ss, sr)
    obs[11 + j] = ss
    obs[14 + j] = clampF(sr * 1.6'f32, 0.0'f32, 2.0'f32)

    let px2 = pos.x + hfx * 11.5'f32 + hrx * (latOffs[j] * 1.35'f32)
    let pz2 = pos.z + hfz * 11.5'f32 + hrz * (latOffs[j] * 1.35'f32)
    sampleSoilObs(g, px2, pz2, sh, ss, sr)
    obs[17 + j] = clampF((sh - baseH) * 0.45'f32, -2.0'f32, 2.0'f32)

func buildObsCore*(g: SoilGrid; t: Tank3D; gateIdx: int32): array[ObsDim, float32] =
  ## Zero-copy observation builder accepting read-only SoilGrid/Tank3D directly (#45).
  result = default(array[ObsDim, float32])
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let up = rotVec(t.q, v3(0.0'f32, 1.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))

  var dir0 = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var dir1 = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var d0, d1 = 0.0'f32
  checkpointDirDist(t.pos, int(gateIdx), dir0, d0)
  checkpointDirDist(t.pos, int(gateIdx) + 1, dir1, d1)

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

  fillSoilLookaheadObs(g, t.pos, fwd, result)
  result[20] = clampF(t.bellyDrag * 2.0'f32, 0.0'f32, 2.0'f32)

func buildObsArray*(e: EnvSlot): array[ObsDim, float32] =
  result = buildObsCore(e.grid, e.tank, e.gateIdx)

func distToCheckpoint(pos: Vec3; gateIdx: int32): float32 {.inline.} =
  let cp = clampGridCoord(int(gateIdx) mod NumCps, 0, NumCps - 1)
  let dx = Checkpoints[cp][0] - pos.x
  let dz = Checkpoints[cp][1] - pos.z
  float32(sqrt(float64(dx * dx + dz * dz)))

func resetSlot*(e: var EnvSlot) =
  initCircuit(e.grid, e.rng, e.domainRand)
  let jitterX = if e.domainRand != 0: (rand01(e.rng) - 0.5'f32) * 3.0'f32 else: 0.0'f32
  let jitterZ = if e.domainRand != 0: (rand01(e.rng) - 0.5'f32) * 2.5'f32 else: 0.0'f32
  let jitterYaw = if e.domainRand != 0: (rand01(e.rng) - 0.5'f32) * 0.35'f32 else: 0.0'f32

  let sx = 30.0'f32 + jitterX
  let sz = 10.5'f32 + jitterZ
  var h, soft, rut = 0.0'f32
  var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(e.grid, sx, sz, h, soft, rut, n)

  let halfY = float64(jitterYaw) * 0.5
  e.tank = Tank3D(
    pos: v3(sx, h + 1.05'f32, sz),
    vel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    q: Quat(x: 0.0'f32, y: float32(sin(halfY)), z: 0.0'f32, w: float32(cos(halfY))),
    angVel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    leftSpin: 0.0'f32, rightSpin: 0.0'f32,
    bellyDrag: 0.0'f32, avgRutUnder: 0.0'f32,
    flipped: false
  )
  e.gateIdx = 0'i32
  e.stepCount = 0'i32
  e.prevDist = distToCheckpoint(e.tank.pos, 0'i32)
  e.epReturn = 0.0'f32
  e.carvedTotal = 0.0'f32
  e.maxRut = 0.0'f32

func evalStepOutcome(e: var EnvSlot; lCmd, rCmd: float32): StepOutcome =
  # Time-limit semantics (#28): EpisodeSteps is an external truncation because
  # remaining time is omitted from ObsDim=21. Precedence when coinciding on
  # step EpisodeSteps: completion/flip (true termination, truncated=false,
  # zero bootstrap) > time limit (external truncation, truncated=true).
  stepTank3D(e.grid, e.tank, lCmd, rCmd, e.carvedTotal, e.maxRut)
  e.stepCount += 1'i32
  let dist = distToCheckpoint(e.tank.pos, e.gateIdx)
  var rew = (e.prevDist - dist) * 3.2'f32
  e.prevDist = dist
  if e.tank.bellyDrag > 0.04'f32:
    rew -= e.tank.bellyDrag * 0.7'f32
  var finished = false
  if dist < GateRadius:
    e.gateIdx += 1'i32
    rew += 55.0'f32
    if int(e.gateIdx) >= TotalGates:
      rew += 300.0'f32 + float32(EpisodeSteps - int(e.stepCount)) * 1.1'f32
      finished = true
    else:
      e.prevDist = distToCheckpoint(e.tank.pos, e.gateIdx)
  let flipped = e.tank.flipped
  if flipped:
    rew -= 150.0'f32
  let terminated = finished or flipped
  let truncated = (not terminated) and (int(e.stepCount) >= EpisodeSteps)
  let done = terminated or truncated
  e.epReturn += rew
  StepOutcome(
    reward: rew, done: done, finished: finished, truncated: truncated,
    flipped: flipped, epReturn: e.epReturn, gatesCleared: e.gateIdx,
    maxRut: e.maxRut, epSteps: e.stepCount
  )

func stepSlot*(e: var EnvSlot; lCmd, rCmd: float32): StepOutcome =
  result = evalStepOutcome(e, lCmd, rCmd)
  if result.done:
    resetSlot(e)

func stepSlotCapture*(e: var EnvSlot; lCmd, rCmd: float32;
                      finalObs: var array[ObsDim, float32]): StepOutcome =
  ## Auto-reset step that captures the pre-reset final observation when
  ## `result.truncated` is true (external time-limit truncation).
  result = evalStepOutcome(e, lCmd, rCmd)
  if result.truncated:
    finalObs = buildObsArray(e)
  if result.done:
    resetSlot(e)
