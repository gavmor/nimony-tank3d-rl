# Headless Deterministic 2-Tank Simulation & Rollback Module
# Deliberately NEVER imports sdl3_gpu.nim so GPU uploads inside step/re-sim are a compile error.

{.feature: "lenientnils".}
{.passC: "-ffp-contract=off".}

import std / math
import tank3d_core

const
  RingMask* = 15
  RingSize* = 16
  MaxHistory* = 10
  MaxShells* = 8
  MaxFramesBuf* = 8192

type
  Shell* = object
    pos*: Vec3
    vel*: Vec3
    life*: int32
    active*: uint8
    owner*: uint8
    pad0, pad1: uint8

  ClientWorld* = object
    grid*: SoilGrid
    tanks*: array[2, Tank3D]
    turretYaw*: array[2, float32]
    turretPitch*: array[2, float32]
    recoil*: array[2, float32]
    fireCd*: array[2, int32]
    gateIdx*: array[2, int32]
    shells*: array[MaxShells, Shell]
    frame*: int32
    carvedTotal*: float32
    maxRut*: float32
    hits*: int32

  NetInput* = object
    lCmdQ*: int16
    rCmdQ*: int16
    aimYawQ*: int16
    flags*: uint8   # bit 0: fire, bit 1: unflip, bit 2: boost
    pad: uint8

  InputPacket* = object
    latestFrame*: int32
    count*: uint8
    pad0, pad1, pad2: uint8
    hist*: array[MaxHistory, NetInput]

proc cMemcpy*(dst, src: pointer; n: csize_t): pointer {.importc: "memcpy", header: "<string.h>".}
proc cMemset*(dst: pointer; c: cint; n: csize_t): pointer {.importc: "memset", header: "<string.h>".}

proc zeroObj*[T](x: var T) {.inline.} =
  discard cMemset(addr x, 0, csize_t(sizeof(T)))

proc copyWorld*(dst: var ClientWorld; src: ClientWorld) {.inline.} =
  discard cMemcpy(addr dst, addr src, csize_t(sizeof(ClientWorld)))

proc hashWorldFnv1a*(w: ClientWorld): uint64 =
  let p = cast[ptr UncheckedArray[uint8]](addr w)
  var h = 14695981039346656037'u64
  for i in 0 ..< sizeof(ClientWorld):
    h = h xor uint64(p[i])
    h = h * 1099511628211'u64
  result = h

func angleDiff*(target, cur: float32): float32 =
  var d = target - cur
  let twoPi = float32(2.0 * PI)
  let piF = float32(PI)
  while d > piF: d -= twoPi
  while d < -piF: d += twoPi
  result = d

proc initClientWorld*(w: var ClientWorld; domainRand: int32) =
  zeroObj(w)
  var rng = 0x517CC1B727220A95'u64
  initCircuit(w.grid, rng, domainRand)

  let spawns: array[2, array[2, float32]] = [[30.5'f32, 8.8'f32], [29.5'f32, 12.8'f32]]
  for i in 0 ..< 2:
    var h, soft, rut = 0.0'f32
    sampleSoilObs(w.grid, spawns[i][0], spawns[i][1], h, soft, rut)
    w.tanks[i].pos = v3(spawns[i][0], h + 1.05'f32, spawns[i][1])
    w.tanks[i].q = Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32)
    w.turretYaw[i] = 0.0'f32
    w.turretPitch[i] = 0.04'f32

proc buildObsForTank*(w: ClientWorld; idx: int): array[ObsDim, float32] =
  var slot = default(EnvSlot)
  slot.grid = w.grid
  slot.tank = w.tanks[idx]
  slot.gateIdx = w.gateIdx[idx]
  result = buildObsArray(slot)

proc blastCrater*(w: var ClientWorld; wx, wz: float32) =
  let cx = int(wx + 0.5'f32)
  let cz = int(wz + 0.5'f32)
  const R = 3.2'f32
  for dz in -4 .. 4:
    for dx in -4 .. 4:
      let ix = cx + dx
      let iz = cz + dz
      if ix < 2 or ix >= GridW - 2 or iz < 2 or iz >= GridD - 2:
        continue
      let ddx = float32(ix) - wx
      let ddz = float32(iz) - wz
      let dist = float32(sqrt(float64(ddx*ddx + ddz*ddz)))
      let cell = cellIdx(ix, iz)
      if dist < R * 0.72'f32:
        let k = 1.0'f32 - dist / (R * 0.72'f32)
        let maxD = 0.55'f32 + w.grid.softness[cell] * 1.15'f32
        let curD = w.grid.baseHeight[cell] - w.grid.height[cell]
        let cut = min(max(0.0'f32, maxD - curD), k * k * 0.75'f32)
        w.grid.height[cell] -= cut
        w.grid.rutDepth[cell] += cut
        w.grid.softness[cell] = min(0.98'f32, w.grid.softness[cell] + k * 0.25'f32)
        w.carvedTotal += cut
        if w.grid.rutDepth[cell] > w.maxRut:
          w.maxRut = w.grid.rutDepth[cell]
      elif dist < R * 1.25'f32:
        let t = (dist - R * 0.72'f32) / (R * 0.53'f32)
        w.grid.height[cell] += float32(sin(float64(t) * PI)) * 0.24'f32

proc packInput*(lCmd, rCmd, aimYaw: float32; fire, unflip, boost: bool): NetInput =
  result = default(NetInput)
  result.lCmdQ = int16(clampF(lCmd, -1.0'f32, 1.0'f32) * 1000.0'f32)
  result.rCmdQ = int16(clampF(rCmd, -1.0'f32, 1.0'f32) * 1000.0'f32)
  result.aimYawQ = int16(clampF(aimYaw, -3.1415'f32, 3.1415'f32) * 1000.0'f32)
  var fl = 0'u8
  if fire: fl = fl or 1'u8
  if unflip: fl = fl or 2'u8
  if boost: fl = fl or 4'u8
  result.flags = fl

proc inputsEqual*(a, b: NetInput): bool {.inline.} =
  a.lCmdQ == b.lCmdQ and a.rCmdQ == b.rCmdQ and a.aimYawQ == b.aimYawQ and a.flags == b.flags

proc stepClientWorld*(w: var ClientWorld; inp0, inp1: NetInput) =
  let inps = [inp0, inp1]
  for i in 0 ..< 2:
    let lCmd = float32(inps[i].lCmdQ) * 0.001'f32
    let rCmd = float32(inps[i].rCmdQ) * 0.001'f32
    let aimYaw = float32(inps[i].aimYawQ) * 0.001'f32
    let wantFire = (inps[i].flags and 1'u8) != 0'u8
    let wantUnflip = (inps[i].flags and 2'u8) != 0'u8

    if wantUnflip:
      var sh, ss, sr = 0.0'f32
      sampleSoilObs(w.grid, w.tanks[i].pos.x, w.tanks[i].pos.z, sh, ss, sr)
      let fwd = rotVec(w.tanks[i].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
      let hy = float32(arctan2(float64(-fwd.z), float64(fwd.x)))
      w.tanks[i].pos.y = max(w.tanks[i].pos.y + 0.7'f32, sh + 1.25'f32)
      w.tanks[i].q = Quat(x: 0.0'f32, y: float32(sin(float64(hy) * 0.5)), z: 0.0'f32, w: float32(cos(float64(hy) * 0.5)))
      w.tanks[i].angVel = v3(0.0'f32, 0.0'f32, 0.0'f32)
      w.tanks[i].flipped = false

    stepTank3D(w.grid, w.tanks[i], lCmd, rCmd, w.carvedTotal, w.maxRut)

    let dYaw = angleDiff(aimYaw, w.turretYaw[i])
    w.turretYaw[i] += clampF(dYaw, -3.2'f32 * Dt, 3.2'f32 * Dt)
    w.recoil[i] = max(0.0'f32, w.recoil[i] - Dt * 3.2'f32)
    if w.fireCd[i] > 0:
      w.fireCd[i] -= 1'i32

    if wantFire and w.fireCd[i] == 0:
      w.fireCd[i] = 42'i32
      w.recoil[i] = 1.0'f32
      for sIdx in 0 ..< MaxShells:
        if w.shells[sIdx].active == 0'u8:
          let dy = w.turretYaw[i]
          let dp = w.turretPitch[i]
          let dir = v3(
            float32(cos(float64(dy)) * cos(float64(dp))),
            float32(sin(float64(dp))),
            float32(-sin(float64(dy)) * cos(float64(dp)))
          )
          let pivot = w.tanks[i].pos + rotVec(w.tanks[i].q, v3(-0.15'f32, 0.72'f32, 0.0'f32))
          w.shells[sIdx].pos = pivot + dir * 2.8'f32
          w.shells[sIdx].vel = dir * 34.0'f32 + w.tanks[i].vel * 0.35'f32
          w.shells[sIdx].life = 84'i32
          w.shells[sIdx].active = 1'u8
          w.shells[sIdx].owner = uint8(i)
          w.tanks[i].vel = w.tanks[i].vel - dir * 0.45'f32
          break

    if int(w.gateIdx[i]) < TotalGates:
      let cp = int(w.gateIdx[i]) mod NumCps
      let gx = Checkpoints[cp][0] - w.tanks[i].pos.x
      let gz = Checkpoints[cp][1] - w.tanks[i].pos.z
      if gx*gx + gz*gz < GateRadius * GateRadius:
        w.gateIdx[i] += 1'i32

  # Deterministic tank-to-tank elastic bumper collision
  let dx = w.tanks[1].pos.x - w.tanks[0].pos.x
  let dz = w.tanks[1].pos.z - w.tanks[0].pos.z
  let d = float32(sqrt(float64(dx*dx + dz*dz)))
  if d > 1e-4'f32 and d < 3.1'f32:
    w.hits += 1'i32
    let nx = dx / d
    let nz = dz / d
    let pen = (3.1'f32 - d) * 0.5'f32
    w.tanks[0].pos.x -= nx * pen
    w.tanks[0].pos.z -= nz * pen
    w.tanks[1].pos.x += nx * pen
    w.tanks[1].pos.z += nz * pen
    let rvx = w.tanks[1].vel.x - w.tanks[0].vel.x
    let rvz = w.tanks[1].vel.z - w.tanks[0].vel.z
    let vn = rvx * nx + rvz * nz
    if vn < 0.0'f32:
      let imp = -vn * 0.65'f32
      w.tanks[0].vel.x -= nx * imp
      w.tanks[0].vel.z -= nz * imp
      w.tanks[1].vel.x += nx * imp
      w.tanks[1].vel.z += nz * imp

  # Deterministic ballistic HE cratering shells
  for sIdx in 0 ..< MaxShells:
    if w.shells[sIdx].active == 0'u8:
      continue
    w.shells[sIdx].vel.y -= 14.5'f32 * Dt
    w.shells[sIdx].pos = w.shells[sIdx].pos + w.shells[sIdx].vel * Dt
    w.shells[sIdx].life -= 1'i32
    let sp = w.shells[sIdx].pos
    if sp.x < 1.0'f32 or sp.x > float32(GridW - 2) or sp.z < 1.0'f32 or sp.z > float32(GridD - 2) or w.shells[sIdx].life <= 0:
      w.shells[sIdx].active = 0'u8
      continue
    var gh, gs, gr = 0.0'f32
    sampleSoilObs(w.grid, sp.x, sp.z, gh, gs, gr)
    var hit = sp.y <= gh + 0.1'f32
    if not hit:
      for ti in 0 ..< 2:
        if uint8(ti) != w.shells[sIdx].owner:
          let tx = sp.x - w.tanks[ti].pos.x
          let tz = sp.z - w.tanks[ti].pos.z
          if tx*tx + tz*tz < 2.4'f32 * 2.4'f32 and abs(sp.y - w.tanks[ti].pos.y) < 1.8'f32:
            hit = true
    if hit:
      blastCrater(w, sp.x, sp.z)
      for ti in 0 ..< 2:
        let tx = w.tanks[ti].pos.x - sp.x
        let tz = w.tanks[ti].pos.z - sp.z
        let td = float32(sqrt(float64(tx*tx + tz*tz)))
        if td < 6.5'f32:
          let k = (1.0'f32 - td / 6.5'f32) * 4.8'f32
          let invD = if td > 0.2'f32: 1.0'f32 / td else: 0.0'f32
          w.tanks[ti].vel.x += tx * invD * k
          w.tanks[ti].vel.z += tz * invD * k
          w.tanks[ti].vel.y += k * 0.65'f32
      w.shells[sIdx].active = 0'u8

  w.frame += 1'i32

proc rollbackAndResim*(w: var ClientWorld; ring: ptr UncheckedArray[ClientWorld];
                       localInps, remoteInps: ptr UncheckedArray[NetInput];
                       localSlot: int; earliestMispred: int32;
                       rollbackCount, maxRollbackDepth: var int): bool =
  ## Pure headless rollback + re-simulation. Physically cannot invoke GPU uploads
  ## because sdl3_gpu.nim is never imported by this module.
  if earliestMispred >= w.frame:
    return false
  let depth = int(w.frame - earliestMispred)
  if depth >= RingSize:
    return false
  rollbackCount += 1
  if depth > maxRollbackDepth:
    maxRollbackDepth = depth
  let targetFrame = w.frame
  copyWorld(w, ring[int(earliestMispred) and RingMask])
  while w.frame < targetFrame:
    let f = int(w.frame)
    copyWorld(ring[f and RingMask], w)
    let i0 = if localSlot == 0: localInps[f] else: remoteInps[f]
    let i1 = if localSlot == 1: localInps[f] else: remoteInps[f]
    stepClientWorld(w, i0, i1)
  result = true
