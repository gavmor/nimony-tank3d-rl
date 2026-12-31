{.passC: "-ffp-contract=off".}

import std / [syncio, math, monotimes, parfor]

const
  GridW = 64
  GridD = 48
  GridCells = GridW * GridD
  CellSize = 1.0'f32
  Dt = 1.0'f32 / 30.0'f32
  NumLaps = 3
  NumCps = 6
  TotalGates = NumLaps * NumCps
  EpisodeSteps = 1260
  GateRadius = 6.2'f32

  # 6-checkpoint closed oval circuit around central island (32, 24)
  Checkpoints: array[NumCps, array[2, float32]] = [
    [48.0'f32, 11.5'f32],  # CP0: North-East entry
    [53.5'f32, 24.0'f32],  # CP1: East muddy hairpin
    [47.0'f32, 36.5'f32],  # CP2: South-East exit
    [17.0'f32, 36.5'f32],  # CP3: South-West mud straight
    [10.5'f32, 24.0'f32],  # CP4: West muddy hairpin
    [18.0'f32, 11.5'f32]   # CP5: North-West back to start/finish
  ]

  ObsDim = 21
  HidDim = 18
  ActDim = 2
  NumWeights = ObsDim * HidDim + HidDim + HidDim * ActDim + ActDim

  WheelX: array[6, float32] = [-1.65'f32, 0.0'f32, 1.65'f32, -1.65'f32, 0.0'f32, 1.65'f32]
  WheelZ: array[6, float32] = [-1.35'f32, -1.35'f32, -1.35'f32, 1.35'f32, 1.35'f32, 1.35'f32]
  WheelRestY = -0.65'f32
  WheelRadius = 0.45'f32
  SuspRestLen = 0.72'f32

type
  Vec3 = object
    x, y, z: float32

  Quat = object
    x, y, z, w: float32

  Policy = object
    w: array[NumWeights, float32]

  SoilGrid = object
    height: array[GridCells, float32]
    baseHeight: array[GridCells, float32]
    softness: array[GridCells, float32]
    rutDepth: array[GridCells, float32]

  Tank3D = object
    pos: Vec3
    vel: Vec3
    q: Quat
    angVel: Vec3
    leftSpin: float32
    rightSpin: float32
    bellyDrag: float32
    avgRutUnder: float32
    flipped: bool

  EvalResult = object
    reward: float32
    gatesCleared: int
    totalCarved: float32
    maxRut: float32
    lapSteps: array[NumLaps, int]
    finished: bool
    flipped: bool
    finishStep: int

# --- 3D Vector & Quaternion Math -------------------------------------------

func v3(x, y, z: float32): Vec3 {.inline.} =
  Vec3(x: x, y: y, z: z)

func `+`(a, b: Vec3): Vec3 {.inline.} =
  Vec3(x: a.x + b.x, y: a.y + b.y, z: a.z + b.z)

func `-`(a, b: Vec3): Vec3 {.inline.} =
  Vec3(x: a.x - b.x, y: a.y - b.y, z: a.z - b.z)

func `*`(a: Vec3; s: float32): Vec3 {.inline.} =
  Vec3(x: a.x * s, y: a.y * s, z: a.z * s)

func dot(a, b: Vec3): float32 {.inline.} =
  a.x * b.x + a.y * b.y + a.z * b.z

func cross(a, b: Vec3): Vec3 {.inline.} =
  Vec3(
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x
  )

func lenSq(a: Vec3): float32 {.inline.} =
  a.x * a.x + a.y * a.y + a.z * a.z

func clampF(x, lo, hi: float32): float32 {.inline.} =
  if x < lo: return lo
  if x > hi: return hi
  return x

func normQuat(q: Quat): Quat {.inline.} =
  let l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
  if l2 < 1e-12'f32:
    return Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32)
  let inv = 1.0'f32 / float32(sqrt(float64(l2)))
  Quat(x: q.x * inv, y: q.y * inv, z: q.z * inv, w: q.w * inv)

func rotVec(q: Quat; v: Vec3): Vec3 {.inline.} =
  let u = v3(q.x, q.y, q.z)
  let t = cross(u, v) * 2.0'f32
  result = v + t * q.w + cross(u, t)

func rotVecInv(q: Quat; v: Vec3): Vec3 {.inline.} =
  let qi = Quat(x: -q.x, y: -q.y, z: -q.z, w: q.w)
  rotVec(qi, v)

func integrateQuat(q: Quat; w: Vec3; dt: float32): Quat {.inline.} =
  let half = 0.5'f32 * dt
  let dx = (w.x * q.w + w.y * q.z - w.z * q.y) * half
  let dy = (w.y * q.w + w.z * q.x - w.x * q.z) * half
  let dz = (w.z * q.w + w.x * q.y - w.y * q.x) * half
  let dw = (-w.x * q.x - w.y * q.y - w.z * q.z) * half
  normQuat(Quat(x: q.x + dx, y: q.y + dy, z: q.z + dz, w: q.w + dw))

proc nextU64(s: var uint64): uint64 =
  var x = s
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  s = x
  result = x * 2685821657736338717'u64

proc randNormal(s: var uint64): float32 =
  var u1 = float64(nextU64(s) shr 11) * (1.0 / 9007199254740992.0)
  if u1 < 1e-12: u1 = 1e-12
  let u2 = float64(nextU64(s) shr 11) * (1.0 / 9007199254740992.0)
  result = float32(sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2))

# --- Multi-Lap 3D Circuit Terrain & Cumulative Multi-Pass Rutting ----------

func cellIdx(ix, iz: int): int {.inline.} =
  iz * GridW + ix

proc initCircuit(g: var SoilGrid) =
  for iz in 0 ..< GridD:
    let z = float64(iz)
    for ix in 0 ..< GridW:
      let x = float64(ix)
      # Normalized elliptical distance from circuit center (32, 24)
      let ex = (x - 32.0) / 21.5
      let ez = (z - 24.0) / 13.5
      let r = sqrt(ex * ex + ez * ez)

      # Raised central highland island + banked outer rim around the circuit
      var h = 2.0 + 0.35 * sin(x * 0.13) * cos(z * 0.15)
      if r < 0.62:
        let t = (0.62 - r) / 0.62
        h += t * t * 3.8
      elif r > 1.24:
        let t = min((r - 1.24) / 0.45, 1.0)
        h += t * t * 2.4

      # Track corridor (r in ~0.72..1.20): softer deformable loam everywhere,
      # with extra-soft muddy inner apexes at East/West hairpins & South stretch!
      let trackBand = exp(-((r - 0.98) * (r - 0.98)) / 0.085)
      let eastMud = exp(-(((x - 50.0) / 7.5) * ((x - 50.0) / 7.5) + ((z - 24.0) / 8.5) * ((z - 24.0) / 8.5)))
      let westMud = exp(-(((x - 13.5) / 7.5) * ((x - 13.5) / 7.5) + ((z - 24.0) / 8.5) * ((z - 24.0) / 8.5)))
      let southMud = exp(-(((x - 32.0) / 13.0) * ((x - 32.0) / 13.0) + ((z - 34.5) / 4.5) * ((z - 34.5) / 4.5)))

      # Slight depressions in the wet mud zones
      h -= 0.55 * (eastMud + westMud) + 0.40 * southMud

      # Softness: ~0.72 across the entire dirt/mud track corridor so EVERY lap carves
      # unmistakable 3D twin ruts (0.3m on Lap 1 -> 0.7m+ on Lap 2 -> 1.1m on Lap 3),
      # and up to 0.95 in the wet muddy hairpins!
      var soft = 0.28 + 0.44 * trackBand + 0.24 * eastMud + 0.24 * westMud + 0.20 * southMud
      if soft > 0.95: soft = 0.95

      let idx = cellIdx(ix, iz)
      g.height[idx] = float32(h)
      g.baseHeight[idx] = float32(h)
      g.softness[idx] = float32(soft)
      g.rutDepth[idx] = 0.0'f32

proc sampleSoil(g: SoilGrid; wx, wz: float32;
                hOut, softOut, rutOut: var float32; nOut: var Vec3) =
  let cx = clampF(wx / CellSize, 1.0'f32, float32(GridW - 3))
  let cz = clampF(wz / CellSize, 1.0'f32, float32(GridD - 3))
  let ix = int(cx)
  let iz = int(cz)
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
  hOut = (h00 + (h10 - h00) * fx) * (1.0'f32 - fz) + (h01 + (h11 - h01) * fx) * fz

  let s00 = g.softness[i00]
  let s10 = g.softness[i10]
  let s01 = g.softness[i01]
  let s11 = g.softness[i11]
  softOut = (s00 + (s10 - s00) * fx) * (1.0'f32 - fz) + (s01 + (s11 - s01) * fx) * fz

  let r00 = g.rutDepth[i00]
  let r10 = g.rutDepth[i10]
  let r01 = g.rutDepth[i01]
  let r11 = g.rutDepth[i11]
  rutOut = (r00 + (r10 - r00) * fx) * (1.0'f32 - fz) + (r01 + (r11 - r01) * fx) * fz

  let dhdx = ((h10 - h00) * (1.0'f32 - fz) + (h11 - h01) * fz) / CellSize
  let dhdz = ((h01 - h00) * (1.0'f32 - fx) + (h11 - h10) * fx) / CellSize
  let invL = 1.0'f32 / float32(sqrt(float64(dhdx * dhdx + 1.0'f32 + dhdz * dhdz)))
  nOut = v3(-dhdx * invL, invL, -dhdz * invL)

proc carveMultiPassRut(g: var SoilGrid; wx, wz: float32;
                       loadN, slipSpeed, soft: float32;
                       sideDirX, sideDirZ: float32;
                       carvedTotal: var float32; maxRut: var float32) =
  let ix = int(wx / CellSize + 0.5'f32)
  let iz = int(wz / CellSize + 0.5'f32)
  if ix < 2 or ix >= GridW - 2 or iz < 2 or iz >= GridD - 2:
    return

  let idx = cellIdx(ix, iz)
  # Deep max rut depth so Laps 1 -> 2 -> 3 progressively dig deeper trenches!
  let maxDepth = 0.25'f32 + soft * 1.15'f32
  let curDepth = g.baseHeight[idx] - g.height[idx]
  if curDepth >= maxDepth:
    return

  let pressureTerm = clampF(loadN / 11000.0'f32, 0.0'f32, 2.0'f32)
  let slipTerm = 0.40'f32 + clampF(slipSpeed * 0.22'f32, 0.0'f32, 2.2'f32)
  # Multi-pass churn: Lap 1 carves ~0.25m, Lap 2 deepens to ~0.60m, Lap 3 digs ~1.0m trenches!
  let churnBoost = 1.0'f32 + min(g.rutDepth[idx] * 0.85'f32, 0.95'f32)
  var delta = soft * soft * pressureTerm * slipTerm * churnBoost * 0.024'f32
  if delta < 0.0005'f32:
    return
  if curDepth + delta > maxDepth:
    delta = maxDepth - curDepth

  g.height[idx] -= delta
  g.rutDepth[idx] += delta
  carvedTotal += delta
  if g.rutDepth[idx] > maxRut:
    maxRut = g.rutDepth[idx]

  # Lateral mud berm displacement beside the tracks
  let sx = if sideDirX > 0.35'f32: 1 elif sideDirX < -0.35'f32: -1 else: 0
  let sz = if sideDirZ > 0.35'f32: 1 elif sideDirZ < -0.35'f32: -1 else: 0
  let berm = delta * 0.18'f32
  if sx != 0 or sz != 0:
    g.height[cellIdx(ix + sx, iz + sz)] += berm
    g.height[cellIdx(ix - sx, iz - sz)] += berm
  else:
    g.height[cellIdx(ix, iz + 1)] += berm
    g.height[cellIdx(ix, iz - 1)] += berm

  # Thixotropic churning: wet soil (soft > 0.45) gets sloppier on repeated passes!
  if g.softness[idx] > 0.45'f32:
    g.softness[idx] = min(0.98'f32, g.softness[idx] + delta * 0.22'f32)

# --- Tank Init, Rut-Aware Observations & Policy ----------------------------

proc initTank(g: SoilGrid): Tank3D =
  var h, soft, rut = 0.0'f32
  var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
  # Start on the North straight at (30, 10.5) facing +X toward CP0
  sampleSoil(g, 30.0'f32, 10.5'f32, h, soft, rut, n)
  result = Tank3D(
    pos: v3(30.0'f32, h + 1.05'f32, 10.5'f32),
    vel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    q: Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32),
    angVel: v3(0.0'f32, 0.0'f32, 0.0'f32),
    leftSpin: 0.0'f32, rightSpin: 0.0'f32,
    bellyDrag: 0.0'f32, avgRutUnder: 0.0'f32,
    flipped: false
  )

proc buildObs(g: SoilGrid; t: Tank3D; gateIdx: int; blindToRuts: bool): array[ObsDim, float32] =
  result = default(array[ObsDim, float32])
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let up = rotVec(t.q, v3(0.0'f32, 1.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))

  let cp0 = gateIdx mod NumCps
  let cp1 = (gateIdx + 1) mod NumCps
  let gx0 = Checkpoints[cp0][0] - t.pos.x
  let gz0 = Checkpoints[cp0][1] - t.pos.z
  let d0 = float32(sqrt(float64(gx0 * gx0 + gz0 * gz0)))
  let inv0 = if d0 > 1e-4'f32: 1.0'f32 / d0 else: 0.0'f32
  let dir0 = v3(gx0 * inv0, 0.0'f32, gz0 * inv0)

  let gx1 = Checkpoints[cp1][0] - t.pos.x
  let gz1 = Checkpoints[cp1][1] - t.pos.z
  let d1 = float32(sqrt(float64(gx1 * gx1 + gz1 * gz1)))
  let inv1 = if d1 > 1e-4'f32: 1.0'f32 / d1 else: 0.0'f32
  let dir1 = v3(gx1 * inv1, 0.0'f32, gz1 * inv1)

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
  var tmpN = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, t.pos.x, t.pos.z, baseH, baseS, baseR, tmpN)

  let latOffs: array[3, float32] = [-4.2'f32, 0.0'f32, 4.2'f32]
  for j in 0 ..< 3:
    var sh, ss, sr = 0.0'f32
    let px1 = t.pos.x + hfx * 6.5'f32 + hrx * latOffs[j]
    let pz1 = t.pos.z + hfz * 6.5'f32 + hrz * latOffs[j]
    sampleSoil(g, px1, pz1, sh, ss, sr, tmpN)
    result[11 + j] = ss
    # Live carved rut sensor! (Zeroed when testing rut-blind policy)
    result[14 + j] = if blindToRuts: 0.0'f32 else: clampF(sr * 1.6'f32, 0.0'f32, 2.0'f32)

    let px2 = t.pos.x + hfx * 11.5'f32 + hrx * (latOffs[j] * 1.35'f32)
    let pz2 = t.pos.z + hfz * 11.5'f32 + hrz * (latOffs[j] * 1.35'f32)
    sampleSoil(g, px2, pz2, sh, ss, sr, tmpN)
    result[17 + j] = clampF((sh - baseH) * 0.45'f32, -2.0'f32, 2.0'f32)

  result[20] = clampF(t.bellyDrag * 2.0'f32, 0.0'f32, 2.0'f32)

proc forwardPolicy(p: Policy; obs: array[ObsDim, float32];
                   leftOut, rightOut: var float32) =
  var hid = default(array[HidDim, float32])
  var idx = 0
  for h in 0 ..< HidDim:
    var acc = 0.0'f32
    for j in 0 ..< ObsDim:
      acc += obs[j] * p.w[idx]
      idx += 1
    hid[h] = acc
  for h in 0 ..< HidDim:
    hid[h] = float32(tanh(float64(hid[h] + p.w[idx])))
    idx += 1
  var o0 = 0.0'f32
  var o1 = 0.0'f32
  for h in 0 ..< HidDim:
    o0 += hid[h] * p.w[idx]
    idx += 1
  for h in 0 ..< HidDim:
    o1 += hid[h] * p.w[idx]
    idx += 1
  leftOut = float32(tanh(float64(o0 + p.w[idx])))
  rightOut = float32(tanh(float64(o1 + p.w[idx + 1])))

# --- 6-DOF Step with Multi-Pass Rut Resistance -----------------------------

proc stepTank3D(g: var SoilGrid; t: var Tank3D;
                leftCmd, rightCmd: float32;
                carvedTotal: var float32; maxRut: var float32) =
  const
    Mass = 4200.0'f32
    InvMass = 1.0'f32 / Mass
    InvIx = 1.0'f32 / 3800.0'f32
    InvIy = 1.0'f32 / 7400.0'f32
    InvIz = 1.0'f32 / 6400.0'f32
    Gravity = 9.81'f32
    MaxTrackSpeed = 14.5'f32

  let targetL = leftCmd * MaxTrackSpeed
  let targetR = rightCmd * MaxTrackSpeed
  t.leftSpin = t.leftSpin * 0.72'f32 + targetL * 0.28'f32
  t.rightSpin = t.rightSpin * 0.72'f32 + targetR * 0.28'f32

  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))

  var force = v3(0.0'f32, -Mass * Gravity, 0.0'f32)
  var torque = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var rutAccum = 0.0'f32

  for wi in 0 ..< 6:
    let localW = v3(WheelX[wi], WheelRestY, WheelZ[wi])
    let rWorld = rotVec(t.q, localW)
    let wPos = t.pos + rWorld
    let wVel = t.vel + cross(t.angVel, rWorld)

    var gH, soft, rut = 0.0'f32
    var gN = v3(0.0'f32, 1.0'f32, 0.0'f32)
    sampleSoil(g, wPos.x, wPos.z, gH, soft, rut, gN)

    let comp = gH - (wPos.y - WheelRadius)
    if comp > 0.0'f32:
      let clampedComp = clampF(comp, 0.0'f32, SuspRestLen + 0.55'f32)
      let vNorm = dot(wVel, gN)
      let soilStiff = 26000.0'f32 * (1.0'f32 - 0.48'f32 * soft)
      let soilDamp = 3200.0'f32 * (1.0'f32 + 0.50'f32 * soft)
      var fNorm = clampedComp * soilStiff - vNorm * soilDamp
      if fNorm < 0.0'f32: fNorm = 0.0'f32

      var tFwd = fwd - gN * dot(fwd, gN)
      let tfL = float32(sqrt(float64(lenSq(tFwd))))
      if tfL > 1e-4'f32: tFwd = tFwd * (1.0'f32 / tfL) else: tFwd = v3(1.0'f32, 0.0'f32, 0.0'f32)
      var tLat = cross(gN, tFwd)
      let tlL = float32(sqrt(float64(lenSq(tLat))))
      if tlL > 1e-4'f32: tLat = tLat * (1.0'f32 / tlL) else: tLat = v3(0.0'f32, 0.0'f32, 1.0'f32)

      let vLong = dot(wVel, tFwd)
      let vSide = dot(wVel, tLat)
      let desiredV = if wi < 3: t.leftSpin else: t.rightSpin
      let slip = desiredV - vLong

      # Multi-pass penalty: driving inside deep previously-carved ruts cuts grip & adds heavy mud drag!
      let rutFactor = clampF(rut * 1.15'f32, 0.0'f32, 1.0'f32)
      let muLong = max(0.18'f32, 1.02'f32 - 0.52'f32 * soft - 0.34'f32 * rutFactor)
      let muLat = max(0.30'f32, 1.15'f32 - 0.45'f32 * soft)
      let maxTract = fNorm * muLong
      let fDrive = clampF(slip * 2300.0'f32 * (1.0'f32 - 0.45'f32 * soft - 0.35'f32 * rutFactor), -maxTract, maxTract)
      let fLat = clampF(-vSide * 2500.0'f32, -fNorm * muLat, fNorm * muLat)

      let mudDrag = -vLong * (soft * soft * 950.0'f32 + rutFactor * rutFactor * 1850.0'f32)

      let wf = gN * fNorm + tFwd * (fDrive + mudDrag) + tLat * fLat
      force = force + wf
      torque = torque + cross(rWorld, wf)

      carveMultiPassRut(g, wPos.x, wPos.z, fNorm, abs(slip), soft, right.x, right.z, carvedTotal, maxRut)
      rutAccum += rut

  t.avgRutUnder = rutAccum / 6.0'f32

  # Belly-out high-centering on center ridge between deep twin ruts
  var hullH, hullSoft, hullRut = 0.0'f32
  var hullN = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, t.pos.x, t.pos.z, hullH, hullSoft, hullRut, hullN)
  let bellyPen = hullH - (t.pos.y - 0.48'f32)
  if bellyPen > 0.0'f32:
    t.bellyDrag = bellyPen
    let bellyLift = bellyPen * 16000.0'f32 - dot(t.vel, hullN) * 3500.0'f32
    if bellyLift > 0.0'f32:
      force = force + hullN * bellyLift
    let dragK = (2600.0'f32 + 4800.0'f32 * hullSoft) * clampF(bellyPen * 2.5'f32, 0.0'f32, 1.6'f32)
    force = force - t.vel * dragK
    torque = torque - t.angVel * (dragK * 0.45'f32)
  else:
    t.bellyDrag = 0.0'f32

  force = force - t.vel * 150.0'f32
  torque = torque - t.angVel * 920.0'f32

  t.vel = t.vel + force * (InvMass * Dt)
  let spd2 = lenSq(t.vel)
  if spd2 > 256.0'f32:
    t.vel = t.vel * (16.0'f32 / float32(sqrt(float64(spd2))))

  let localTau = rotVecInv(t.q, torque)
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

# --- Multi-Lap Evaluation (Persistent Soil Across All 3 Laps!) -------------

proc evalMultiLap(p: Policy; blindToRuts: bool): EvalResult =
  var g = default(SoilGrid)
  initCircuit(g)
  var t = initTank(g)

  var gateIdx = 0
  var prevDist = float32(sqrt(float64(
    (Checkpoints[0][0] - t.pos.x) * (Checkpoints[0][0] - t.pos.x) +
    (Checkpoints[0][1] - t.pos.z) * (Checkpoints[0][1] - t.pos.z)
  )))

  var reward = 0.0'f32
  var carvedTotal = 0.0'f32
  var maxRut = 0.0'f32
  var lapSteps = default(array[NumLaps, int])
  var lastLapEnd = 0
  var finished = false
  var finishStep = EpisodeSteps

  for step in 0 ..< EpisodeSteps:
    let obs = buildObs(g, t, gateIdx, blindToRuts)
    var lCmd, rCmd = 0.0'f32
    forwardPolicy(p, obs, lCmd, rCmd)
    stepTank3D(g, t, lCmd, rCmd, carvedTotal, maxRut)

    let cp = gateIdx mod NumCps
    let dx = Checkpoints[cp][0] - t.pos.x
    let dz = Checkpoints[cp][1] - t.pos.z
    let dist = float32(sqrt(float64(dx * dx + dz * dz)))

    reward += (prevDist - dist) * 3.2'f32
    prevDist = dist

    # Small penalty for dragging belly or churning deep old ruts
    if t.bellyDrag > 0.04'f32:
      reward -= t.bellyDrag * 0.7'f32

    if dist < GateRadius:
      gateIdx += 1
      reward += 55.0'f32
      if gateIdx mod NumCps == 0:
        let lapNum = (gateIdx div NumCps) - 1
        if lapNum >= 0 and lapNum < NumLaps:
          lapSteps[lapNum] = (step + 1) - lastLapEnd
          lastLapEnd = step + 1
      if gateIdx >= TotalGates:
        reward += 300.0'f32 + float32(EpisodeSteps - step) * 1.1'f32
        finished = true
        finishStep = step + 1
        break
      let ncp = gateIdx mod NumCps
      let ndx = Checkpoints[ncp][0] - t.pos.x
      let ndz = Checkpoints[ncp][1] - t.pos.z
      prevDist = float32(sqrt(float64(ndx * ndx + ndz * ndz)))

    if t.flipped:
      reward -= 150.0'f32
      break

  result = EvalResult(
    reward: reward,
    gatesCleared: gateIdx,
    totalCarved: carvedTotal,
    maxRut: maxRut,
    lapSteps: lapSteps,
    finished: finished,
    flipped: t.flipped,
    finishStep: finishStep
  )

# --- Naive Checkpoint-Follower Baseline (Always aims straight at CP, ignores ruts) ---

proc evalNaiveFollower(gOut: var SoilGrid; framesJson: var string;
                       finishedOut: var bool; gatesOut: var int;
                       carvedOut: var float32; maxRutOut: var float32;
                       lapStepsOut: var array[NumLaps, int]) =
  initCircuit(gOut)
  var prevH = gOut.height
  var t = initTank(gOut)
  var gateIdx = 0
  var lastLapEnd = 0
  carvedOut = 0.0'f32
  maxRutOut = 0.0'f32
  finishedOut = false
  lapStepsOut = default(array[NumLaps, int])

  var s = "{\"label\":\"Naive Apex Follower (Stuck in Own Ruts)\",\"frames\":["
  var firstF = true

  for step in 0 ..< EpisodeSteps:
    let cp = gateIdx mod NumCps
    let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
    let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))
    let dx = Checkpoints[cp][0] - t.pos.x
    let dz = Checkpoints[cp][1] - t.pos.z
    let dist = float32(sqrt(float64(dx * dx + dz * dz)))
    let invD = if dist > 1e-4'f32: 1.0'f32 / dist else: 0.0'f32
    let dir = v3(dx * invD, 0.0'f32, dz * invD)
    let align = clampF(dot(dir, fwd), 0.15'f32, 0.95'f32)
    let steer = clampF(dot(dir, right) * 2.0'f32, -1.0'f32, 1.0'f32)
    let lCmd = clampF(align + steer * 0.85'f32, -1.0'f32, 1.0'f32)
    let rCmd = clampF(align - steer * 0.85'f32, -1.0'f32, 1.0'f32)

    stepTank3D(gOut, t, lCmd, rCmd, carvedOut, maxRutOut)

    let dx2 = Checkpoints[cp][0] - t.pos.x
    let dz2 = Checkpoints[cp][1] - t.pos.z
    let dist2 = float32(sqrt(float64(dx2 * dx2 + dz2 * dz2)))
    if dist2 < GateRadius:
      gateIdx += 1
      if gateIdx mod NumCps == 0:
        let lapNum = (gateIdx div NumCps) - 1
        if lapNum >= 0 and lapNum < NumLaps:
          lapStepsOut[lapNum] = (step + 1) - lastLapEnd
          lastLapEnd = step + 1
      if gateIdx >= TotalGates:
        finishedOut = true

    if step mod 8 == 0 or finishedOut or t.flipped or step == EpisodeSteps - 1:
      if not firstF: s.add ","
      firstF = false
      let curLap = min(NumLaps, (gateIdx div NumCps) + 1)
      s.add "{\"s\":" & $step & ",\"l\":" & $curLap & ",\"g\":" & $gateIdx &
            ",\"p\":[" & $int(t.pos.x * 100.0'f32) & "," & $int(t.pos.y * 100.0'f32) & "," & $int(t.pos.z * 100.0'f32) & "]" &
            ",\"q\":[" & $int(t.q.x * 1000.0'f32) & "," & $int(t.q.y * 1000.0'f32) & "," & $int(t.q.z * 1000.0'f32) & "," & $int(t.q.w * 1000.0'f32) & "]" &
            ",\"c\":[" & $int(lCmd * 100.0'f32) & "," & $int(rCmd * 100.0'f32) & "]" &
            ",\"r\":" & $int(t.avgRutUnder * 100.0'f32) & ",\"d\":["
      var firstD = true
      for ci in 0 ..< GridCells:
        if abs(gOut.height[ci] - prevH[ci]) > 0.025'f32:
          if not firstD: s.add ","
          firstD = false
          s.add $ci & "," & $int(gOut.height[ci] * 100.0'f32) & "," & $int(gOut.rutDepth[ci] * 100.0'f32)
          prevH[ci] = gOut.height[ci]
      s.add "]}"
    if finishedOut or t.flipped:
      break

  gatesOut = gateIdx
  s.add "],\"finished\":" & (if finishedOut: "true" else: "false") &
        ",\"gates\":" & $gatesOut &
        ",\"carved\":" & $int(carvedOut * 100.0'f32) &
        ",\"maxRut\":" & $int(maxRutOut * 100.0'f32) &
        ",\"laps\":[" & $lapStepsOut[0] & "," & $lapStepsOut[1] & "," & $lapStepsOut[2] & "]}"
  framesJson = s

proc recordPolicyRun(label: string; p: Policy): string =
  var g = default(SoilGrid)
  initCircuit(g)
  var prevH = g.height
  var t = initTank(g)
  var gateIdx = 0
  var lastLapEnd = 0
  var carvedTotal = 0.0'f32
  var maxRut = 0.0'f32
  var lapSteps = default(array[NumLaps, int])
  var finished = false

  var s = "{\"label\":\"" & label & "\",\"frames\":["
  var firstF = true

  for step in 0 ..< EpisodeSteps:
    let obs = buildObs(g, t, gateIdx, false)
    var lCmd, rCmd = 0.0'f32
    forwardPolicy(p, obs, lCmd, rCmd)
    stepTank3D(g, t, lCmd, rCmd, carvedTotal, maxRut)

    let cp = gateIdx mod NumCps
    let dx = Checkpoints[cp][0] - t.pos.x
    let dz = Checkpoints[cp][1] - t.pos.z
    let dist = float32(sqrt(float64(dx * dx + dz * dz)))
    if dist < GateRadius:
      gateIdx += 1
      if gateIdx mod NumCps == 0:
        let lapNum = (gateIdx div NumCps) - 1
        if lapNum >= 0 and lapNum < NumLaps:
          lapSteps[lapNum] = (step + 1) - lastLapEnd
          lastLapEnd = step + 1
      if gateIdx >= TotalGates:
        finished = true

    if step mod 8 == 0 or finished or t.flipped or step == EpisodeSteps - 1:
      if not firstF: s.add ","
      firstF = false
      let curLap = min(NumLaps, (gateIdx div NumCps) + 1)
      s.add "{\"s\":" & $step & ",\"l\":" & $curLap & ",\"g\":" & $gateIdx &
            ",\"p\":[" & $int(t.pos.x * 100.0'f32) & "," & $int(t.pos.y * 100.0'f32) & "," & $int(t.pos.z * 100.0'f32) & "]" &
            ",\"q\":[" & $int(t.q.x * 1000.0'f32) & "," & $int(t.q.y * 1000.0'f32) & "," & $int(t.q.z * 1000.0'f32) & "," & $int(t.q.w * 1000.0'f32) & "]" &
            ",\"c\":[" & $int(lCmd * 100.0'f32) & "," & $int(rCmd * 100.0'f32) & "]" &
            ",\"r\":" & $int(t.avgRutUnder * 100.0'f32) & ",\"d\":["
      var firstD = true
      for ci in 0 ..< GridCells:
        if abs(g.height[ci] - prevH[ci]) > 0.025'f32:
          if not firstD: s.add ","
          firstD = false
          s.add $ci & "," & $int(g.height[ci] * 100.0'f32) & "," & $int(g.rutDepth[ci] * 100.0'f32)
          prevH[ci] = g.height[ci]
      s.add "]}"
    if finished or t.flipped:
      break

  s.add "],\"finished\":" & (if finished: "true" else: "false") &
        ",\"gates\":" & $gateIdx &
        ",\"carved\":" & $int(carvedTotal * 100.0'f32) &
        ",\"maxRut\":" & $int(maxRut * 100.0'f32) &
        ",\"laps\":[" & $lapSteps[0] & "," & $lapSteps[1] & "," & $lapSteps[2] & "]}"
  result = s

proc main() =
  var rng: uint64 = 0x517CC1B727220A95'u64

  # 1. Measure Naive Checkpoint Follower Baseline (ignores ruts)
  var gBase = default(SoilGrid)
  var baseJson = ""
  var baseFin = false
  var baseGates = 0
  var baseCarved, baseMaxRut = 0.0'f32
  var baseLaps = default(array[NumLaps, int])
  evalNaiveFollower(gBase, baseJson, baseFin, baseGates, baseCarved, baseMaxRut, baseLaps)
  echo "=== Naive Checkpoint Follower (Ignores Ruts) ==="
  echo "  gates=", baseGates, "/", TotalGates,
       " finished=", baseFin,
       " carved=", baseCarved, " maxRut=", baseMaxRut,
       " laps=[", baseLaps[0], ", ", baseLaps[1], ", ", baseLaps[2], "]"

  # 2. Train Rut-Aware 3-Lap ARS Policy (Top-K Elite Antithetic ES) with Nimony ||<
  var meanPol = default(Policy)
  for k in 0 ..< NumWeights:
    meanPol.w[k] = randNormal(rng) * 0.14'f32
  meanPol.w[NumWeights - 2] = 0.70'f32
  meanPol.w[NumWeights - 1] = 0.70'f32

  const
    NumPairs = 24
    PopSize = NumPairs * 2
    TopK = 12
    Generations = 85

  var noises = newSeq[Policy](NumPairs)
  var candidates = newSeq[Policy](PopSize)
  var results = newSeq[EvalResult](PopSize)
  var pairOrder = newSeq[int](NumPairs)
  var pairScore = newSeq[float32](NumPairs)

  var bestPol = meanPol
  var bestRes = evalMultiLap(meanPol, false)
  var totalSteps = 0

  let tStart = getMonoTime().ticks

  for gen in 1 .. Generations:
    let prog = float32(gen - 1) / float32(Generations)
    let sigma = 0.24'f32 * (1.0'f32 - 0.55'f32 * prog)
    let alpha = 0.16'f32 * (1.0'f32 - 0.45'f32 * prog)

    for p in 0 ..< NumPairs:
      for k in 0 ..< NumWeights:
        let eps = randNormal(rng)
        noises[p].w[k] = eps
        candidates[p * 2].w[k] = meanPol.w[k] + sigma * eps
        candidates[p * 2 + 1].w[k] = meanPol.w[k] - sigma * eps

    for i in `||<`(0, PopSize, workload = CpuBound):
      results[i] = evalMultiLap(candidates[i], false)

    totalSteps += PopSize * EpisodeSteps

    var sumR = 0.0'f32
    var genBestIdx = 0
    var finCnt = 0
    for i in 0 ..< PopSize:
      let r = results[i].reward
      sumR += r
      if r > results[genBestIdx].reward: genBestIdx = i
      if results[i].finished: finCnt += 1
      if r > bestRes.reward:
        bestRes = results[i]
        bestPol = candidates[i]

    # ARS top-K elite selection by max(rPlus, rMinus)
    for p in 0 ..< NumPairs:
      pairOrder[p] = p
      let rP = results[p * 2].reward
      let rM = results[p * 2 + 1].reward
      pairScore[p] = if rP > rM: rP else: rM

    # Insertion sort top-K pairs descending
    for a in 0 ..< TopK:
      var bestA = a
      for b in a + 1 ..< NumPairs:
        if pairScore[pairOrder[b]] > pairScore[pairOrder[bestA]]:
          bestA = b
      let tmp = pairOrder[a]
      pairOrder[a] = pairOrder[bestA]
      pairOrder[bestA] = tmp

    # Compute reward std over top-K pairs (2*TopK rewards)
    var topSum = 0.0'f32
    var topSum2 = 0.0'f32
    for a in 0 ..< TopK:
      let p = pairOrder[a]
      let rP = results[p * 2].reward
      let rM = results[p * 2 + 1].reward
      topSum += rP + rM
      topSum2 += rP * rP + rM * rM
    let topMean = topSum / float32(TopK * 2)
    let stdR = float32(sqrt(max(1e-6, float64(topSum2 / float32(TopK * 2) - topMean * topMean))))

    for k in 0 ..< NumWeights:
      var grad = 0.0'f32
      for a in 0 ..< TopK:
        let p = pairOrder[a]
        let rPlus = results[p * 2].reward
        let rMinus = results[p * 2 + 1].reward
        grad += (rPlus - rMinus) * noises[p].w[k]
      meanPol.w[k] += (alpha / (float32(TopK) * stdR)) * grad

    let meanR = sumR / float32(PopSize)
    if gen == 1 or gen mod 10 == 0 or gen == Generations:
      echo "Gen ", gen,
           " | meanR=", int(meanR),
           " | bestGates=", results[genBestIdx].gatesCleared, "/", TotalGates,
           " | fin=", finCnt, "/", PopSize,
           " | bestAllTime=", int(bestRes.reward),
           " (step=", bestRes.finishStep, ", maxRut=", bestRes.maxRut, ")"

  let tEnd = getMonoTime().ticks
  let elapsedSec = float64(tEnd - tStart) / 1_000_000_000.0

  # Ablation test: run the exact same trained policy with rut sensors blinded!
  let blindRes = evalMultiLap(bestPol, true)

  echo ""
  echo "=== 3-Lap Multi-Pass Rutting Summary ==="
  echo "  Rollouts:     ", Generations * PopSize, " (", totalSteps, " max 3D env-steps)"
  echo "  Wall time:    ", elapsedSec, " s"
  echo "  Throughput:   ", int(float64(totalSteps) / elapsedSec), " 3D env-steps/sec"
  echo "  Naive Apex:   gates=", baseGates, "/", TotalGates, " laps=[", baseLaps[0], ",", baseLaps[1], ",", baseLaps[2], "] carved=", baseCarved, " maxRut=", baseMaxRut
  echo "  Trained ES:   gates=", bestRes.gatesCleared, "/", TotalGates, " laps=[", bestRes.lapSteps[0], ",", bestRes.lapSteps[1], ",", bestRes.lapSteps[2], "] total=", bestRes.finishStep, " carved=", bestRes.totalCarved, " maxRut=", bestRes.maxRut
  echo "  Rut-Blinded:  gates=", blindRes.gatesCleared, "/", TotalGates, " laps=[", blindRes.lapSteps[0], ",", blindRes.lapSteps[1], ",", blindRes.lapSteps[2], "] total=", blindRes.finishStep, " maxRut=", blindRes.maxRut

  # Export 3D multi-lap replay JSON
  var g0 = default(SoilGrid)
  initCircuit(g0)
  var json = "{\"w\":" & $GridW & ",\"d\":" & $GridD & ",\"cps\":["
  for i in 0 ..< NumCps:
    if i > 0: json.add ","
    json.add "[" & $int(Checkpoints[i][0] * 10.0'f32) & "," & $int(Checkpoints[i][1] * 10.0'f32) & "]"
  json.add "],\"h\":["
  for ci in 0 ..< GridCells:
    if ci > 0: json.add ","
    json.add $int(g0.baseHeight[ci] * 100.0'f32)
  json.add "],\"s\":["
  for ci in 0 ..< GridCells:
    if ci > 0: json.add ","
    json.add $int(g0.softness[ci] * 100.0'f32)
  json.add "],\"runs\":["
  json.add baseJson
  json.add ","
  json.add recordPolicyRun("Trained 3-Lap Rut-Aware ES", bestPol)
  json.add "]}"

  var f = open("build/tank3d_multilap.json", fmWrite)
  f.write(json)
  f.close()
  echo "  Exported multi-lap replay to build/tank3d_multilap.json"

main()
