# Cross-OS Deterministic Simulation Hash Probe (Issue #88)
# Runs fixed-input solo `tank3d_core` (300 ticks, domainRand=1) and 2-tank + HE crater
# `client_sim` (240 ticks) scenarios, emitting struct layout sizes, raw-byte and
# padding-free field hashes, per-subsystem checksums, and intermediate checkpoints.
# Strict non-nil pointers (zero `lenientnils`).

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim

const
  FnvOffset = 14695981039346656037'u64
  FnvPrime = 1099511628211'u64
  CoreProbeSteps = 300
  ClientProbeFrames = 240

type
  ProbeHashes = object
    primary: uint64
    secondary: uint64

func fnvByte(h: var uint64; b: uint8) {.inline.} =
  h = (h xor uint64(b)) * FnvPrime

func fnvU32(h: var uint64; v: uint32) {.inline.} =
  fnvByte(h, uint8(v and 0xFF'u32))
  fnvByte(h, uint8((v shr 8) and 0xFF'u32))
  fnvByte(h, uint8((v shr 16) and 0xFF'u32))
  fnvByte(h, uint8((v shr 24) and 0xFF'u32))

func fnvI32(h: var uint64; v: int32) {.inline.} =
  fnvU32(h, cast[uint32](v))

func fnvU64(h: var uint64; v: uint64) {.inline.} =
  fnvU32(h, uint32(v and 0xFFFFFFFF'u64))
  fnvU32(h, uint32(v shr 32))

proc fnvF32(h: var uint64; v: float32) {.inline.} =
  var x = v
  fnvU32(h, cast[ptr uint32](addr x)[])

proc fnvVec3(h: var uint64; v: Vec3) {.inline.} =
  fnvF32(h, v.x)
  fnvF32(h, v.y)
  fnvF32(h, v.z)

proc fnvQuat(h: var uint64; q: Quat) {.inline.} =
  fnvF32(h, q.x)
  fnvF32(h, q.y)
  fnvF32(h, q.z)
  fnvF32(h, q.w)

proc hashRawBytes(p: pointer; n: int): uint64 =
  let bytes = cast[ptr UncheckedArray[uint8]](p)
  var h = FnvOffset
  for i in 0 ..< n:
    fnvByte(h, bytes[i])
  result = h

proc hashSoilGrid(g: SoilGrid): uint64 =
  var h = FnvOffset
  for i in 0 ..< GridCells:
    fnvF32(h, g.height[i])
    fnvF32(h, g.baseHeight[i])
    fnvF32(h, g.softness[i])
    fnvF32(h, g.rutDepth[i])
  result = h

proc hashTank3D(t: Tank3D): uint64 =
  var h = FnvOffset
  fnvVec3(h, t.pos)
  fnvVec3(h, t.vel)
  fnvQuat(h, t.q)
  fnvVec3(h, t.angVel)
  fnvF32(h, t.leftSpin)
  fnvF32(h, t.rightSpin)
  fnvF32(h, t.bellyDrag)
  fnvF32(h, t.avgRutUnder)
  fnvByte(h, if t.flipped: 1'u8 else: 0'u8)
  result = h

proc hashObsArray(obs: array[ObsDim, float32]): uint64 =
  var h = FnvOffset
  for i in 0 ..< ObsDim:
    fnvF32(h, obs[i])
  result = h

proc hashEnvScalars(e: EnvSlot): uint64 =
  var h = FnvOffset
  fnvU64(h, e.rng)
  fnvI32(h, e.gateIdx)
  fnvI32(h, e.stepCount)
  fnvF32(h, e.prevDist)
  fnvF32(h, e.epReturn)
  fnvF32(h, e.carvedTotal)
  fnvF32(h, e.maxRut)
  fnvI32(h, e.domainRand)
  result = h

proc combineHashes(vals: openArray[uint64]): uint64 =
  var h = FnvOffset
  for i in 0 ..< vals.len:
    fnvU64(h, vals[i])
  result = h

proc hashClientTankFull(w: ClientWorld; i: int): uint64 =
  var h = FnvOffset
  fnvU64(h, hashTank3D(w.tanks[i]))
  fnvF32(h, w.turretYaw[i])
  fnvF32(h, w.turretPitch[i])
  fnvF32(h, w.recoil[i])
  fnvI32(h, w.fireCd[i])
  fnvI32(h, w.gateIdx[i])
  result = h

proc hashClientShells(shells: array[MaxShells, Shell]): uint64 =
  var h = FnvOffset
  for i in 0 ..< MaxShells:
    fnvByte(h, shells[i].active)
    fnvByte(h, shells[i].owner)
    fnvI32(h, shells[i].life)
    fnvVec3(h, shells[i].pos)
    fnvVec3(h, shells[i].vel)
  result = h

proc hashClientScalars(w: ClientWorld): uint64 =
  var h = FnvOffset
  fnvI32(h, w.frame)
  fnvF32(h, w.carvedTotal)
  fnvF32(h, w.maxRut)
  fnvI32(h, w.hits)
  fnvF32(h, w.soilParams.sinkageRate)
  fnvF32(h, w.soilParams.bermRatio)
  fnvF32(h, w.soilParams.thixotropy)
  fnvF32(h, w.soilParams.mudDragScale)
  fnvF32(h, w.soilParams.bellyDragScale)
  fnvF32(h, w.soilParams.craterRadius)
  fnvF32(h, w.soilParams.craterDepth)
  fnvI32(h, w.finishFrame[0])
  fnvI32(h, w.finishFrame[1])
  fnvByte(h, cast[uint8](w.winner))
  result = h

proc hashClientWorldFields(w: ClientWorld): uint64 =
  let parts = [
    hashSoilGrid(w.grid),
    hashClientTankFull(w, 0),
    hashClientTankFull(w, 1),
    hashClientShells(w.shells),
    hashClientScalars(w)
  ]
  combineHashes(parts)

proc synthProbeInput(slot, f: int): NetInput =
  let t = float32(f) * 0.08'f32 + float32(slot) * 1.1'f32
  let lc = clampF(0.75'f32 + 0.25'f32 * float32(sin(float64(t))), -1.0'f32, 1.0'f32)
  let rc = clampF(0.75'f32 + 0.25'f32 * float32(cos(float64(t * 0.7'f32))), -1.0'f32, 1.0'f32)
  let yaw = Radians(float32(f mod 60) * 0.05'f32)
  let fire = (f == 45 and slot == 0) or (f == 110 and slot == 1)
  let unflip = (f == 180 and slot == 0)
  packInput(lc, rc, yaw, fire, unflip, (f mod 90) < 15)

proc emitCoreReport(slot: EnvSlot; obs: array[ObsDim, float32];
                    fieldH, rawH: uint64) =
  let gH = hashSoilGrid(slot.grid)
  let tH = hashTank3D(slot.tank)
  let oH = hashObsArray(obs)
  let sH = hashEnvScalars(slot)
  echo "CROSS_OS_CORE_HASH=", fieldH
  echo "CROSS_OS_CORE_RAW_HASH=", rawH
  echo "CROSS_OS_CORE_FIELDS grid=", gH, " tank=", tH, " obs=", oH, " scalars=", sH
  echo "CROSS_OS_CORE_SUMMARY steps=", slot.stepCount, " gates=", slot.gateIdx,
       " carved=", slot.carvedTotal, " maxRut=", slot.maxRut

proc probeCoreSim(report: bool): ProbeHashes =
  var slot = cast[ptr EnvSlot](alloc0(sizeof(EnvSlot)))
  slot.rng = 0x517CC1B727220A95'u64
  slot.domainRand = 1'i32
  resetSlot(slot[])
  for f in 0 ..< CoreProbeSteps:
    let lCmd = clampF(0.75'f32 + 0.25'f32 * float32(sin(float64(f) * 0.09)), -1.0'f32, 1.0'f32)
    let rCmd = clampF(0.70'f32 + 0.30'f32 * float32(cos(float64(f) * 0.07)), -1.0'f32, 1.0'f32)
    discard stepSlot(slot[], lCmd, rCmd)
    if report and (f == 0 or f == 59 or f == 179 or f == 299):
      let cpObs = buildObsArray(slot[])
      let cpParts = [hashSoilGrid(slot.grid), hashTank3D(slot.tank),
                     hashObsArray(cpObs), hashEnvScalars(slot[])]
      echo "CORE_CP f=", slot.stepCount, " field=", combineHashes(cpParts)
  let obs = buildObsArray(slot[])
  let parts = [hashSoilGrid(slot.grid), hashTank3D(slot.tank),
               hashObsArray(obs), hashEnvScalars(slot[])]
  let fieldH = combineHashes(parts)
  let rawH = hashRawBytes(slot, sizeof(EnvSlot))
  if report:
    emitCoreReport(slot[], obs, fieldH, rawH)
  dealloc(slot)
  result = ProbeHashes(primary: fieldH, secondary: rawH)

proc emitClientReport(w: ClientWorld; rawH, fieldH: uint64) =
  let gH = hashSoilGrid(w.grid)
  let t0H = hashClientTankFull(w, 0)
  let t1H = hashClientTankFull(w, 1)
  let shH = hashClientShells(w.shells)
  let scH = hashClientScalars(w)
  echo "CROSS_OS_CLIENT_HASH=", rawH
  echo "CROSS_OS_CLIENT_FIELD_HASH=", fieldH
  echo "CROSS_OS_CLIENT_FIELDS grid=", gH, " tank0=", t0H, " tank1=", t1H,
       " shells=", shH, " scalars=", scH
  echo "CROSS_OS_CLIENT_SUMMARY frame=", w.frame, " gates=", w.gateIdx[0], "/", w.gateIdx[1],
       " carved=", w.carvedTotal, " maxRut=", w.maxRut, " hits=", w.hits

proc probeClientSim(report: bool): ProbeHashes =
  var w = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var prev = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  var audioQ = default(AudioQueue)
  initClientWorld(w[], 0'i32)
  copyWorld(prev[], w[])
  if report:
    echo "CLIENT_CP f=0 raw=", stateHash(w[]), " field=", hashClientWorldFields(w[])
  for f in 0 ..< ClientProbeFrames:
    let i0 = synthProbeInput(0, f)
    let i1 = synthProbeInput(1, f)
    advanceBackend(w[], prev[], i0, i1, audioQ)
    audioQ.len = 0
    if report and (w.frame == 1'i32 or w.frame == 60'i32 or w.frame == 120'i32 or w.frame == 240'i32):
      echo "CLIENT_CP f=", w.frame, " raw=", stateHash(w[]), " field=", hashClientWorldFields(w[])
  let rawH = stateHash(w[])
  let fieldH = hashClientWorldFields(w[])
  if report:
    emitClientReport(w[], rawH, fieldH)
  dealloc(prev)
  dealloc(w)
  result = ProbeHashes(primary: rawH, secondary: fieldH)

proc printLayoutSizes() =
  echo "CROSS_OS_LAYOUT sizeof_ClientWorld=", sizeof(ClientWorld),
       " sizeof_SoilGrid=", sizeof(SoilGrid),
       " sizeof_Tank3D=", sizeof(Tank3D),
       " sizeof_Shell=", sizeof(Shell),
       " sizeof_EnvSlot=", sizeof(EnvSlot)

proc main() =
  printLayoutSizes()
  let c1 = probeCoreSim(true)
  let c2 = probeCoreSim(false)
  let w1 = probeClientSim(true)
  let w2 = probeClientSim(false)
  if c1.primary != c2.primary or c1.secondary != c2.secondary:
    echo "ERROR: non-deterministic core probe on same host!"
    quit(1)
  if w1.primary != w2.primary or w1.secondary != w2.secondary:
    echo "ERROR: non-deterministic client probe on same host!"
    quit(1)
  echo "CROSS_OS_PROBE_OK"

main()
