# Headless Deterministic 2-Tank Simulation, Pure Render Projection & Rollback AudioQueue
# Strict non-nil pointers (zero `lenientnils`); NEVER imports sdl3_gpu, cimgui, or miniaudio.
# Tree-local direct-call purity of `deterministicSim:` blocks is checked at compile time by `plugins/check_sim_purity.nim`.

{.passC: "-ffp-contract=off".}
{.feature: "staticContracts".}

import std / math
import game/sim/tank3d_core

template deterministicSim*(body: typed) {.plugin: "plugins/check_sim_purity".}

const
  RingMask* = 15
  RingSize* = 16
  MaxHistory* = 10
  MaxShells* = 8
  MaxFramesBuf* = 8192
  MaxAudioEvents* = 32

# --- Zero-Cost Distinct Types for Frame Counters & Physical Units ----------

type
  SimFrame* = distinct uint32
  Meters* = distinct float32
  Radians* = distinct float32

func toU32*(f: SimFrame): uint32 {.inline.} = uint32(f)
func toInt*(f: SimFrame): int {.inline.} = int(uint32(f))
func `+`*(a, b: SimFrame): SimFrame {.inline.} = SimFrame(uint32(a) + uint32(b))
func `-`*(a, b: SimFrame): SimFrame {.inline.} = SimFrame(uint32(a) - uint32(b))
func `<`*(a, b: SimFrame): bool {.inline.} = uint32(a) < uint32(b)
func `<=`*(a, b: SimFrame): bool {.inline.} = uint32(a) <= uint32(b)
func `==`*(a, b: SimFrame): bool {.inline.} = uint32(a) == uint32(b)
func `$`*(f: SimFrame): string = $uint32(f)

func toF32*(m: Meters): float32 {.inline.} = float32(m)
func `+`*(a, b: Meters): Meters {.inline.} = Meters(float32(a) + float32(b))
func `-`*(a, b: Meters): Meters {.inline.} = Meters(float32(a) - float32(b))
func `<`*(a, b: Meters): bool {.inline.} = float32(a) < float32(b)
func `<=`*(a, b: Meters): bool {.inline.} = float32(a) <= float32(b)
func `==`*(a, b: Meters): bool {.inline.} = float32(a) == float32(b)

func toF32*(r: Radians): float32 {.inline.} = float32(r)
func `+`*(a, b: Radians): Radians {.inline.} = Radians(float32(a) + float32(b))
func `-`*(a, b: Radians): Radians {.inline.} = Radians(float32(a) - float32(b))
func `*`*(a: Radians; s: float32): Radians {.inline.} = Radians(float32(a) * s)
func `<`*(a, b: Radians): bool {.inline.} = float32(a) < float32(b)
func `<=`*(a, b: Radians): bool {.inline.} = float32(a) <= float32(b)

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
    soilParams*: SoilParams
    finishFrame*: array[2, int32]
    winner*: int8

  NetInput* = object
    lCmdQ*: int16
    rCmdQ*: int16
    aimYawQ*: int16
    flags*: uint8   # bit 0: fire, bit 1: unflip, bit 2: boost
    pad: uint8

  InputPacket* = object
    latestFrame*: int32
    count*: uint8
    advFrame*: int8
    pad1, pad2: uint8
    hist*: array[MaxHistory, NetInput]

  SyncCheckPacket* = object
    magic*: uint32
    frame*: SimFrame
    hash*: uint64

const
  SyncCheckMagic* = 0x53594E43'u32  # "SYNC" reliable channel 1 checksum

type
  # --- Read-only Render Projection (output of pure `func interpolate`) ---
  RenderTank* = object
    pos*: Vec3
    q*: Quat
    turretYaw*: Radians
    turretPitch*: Radians
    recoil*: float32
    gateIdx*: int32

  RenderShell* = object
    pos*: Vec3
    vel*: Vec3
    active*: uint8

  RenderState* = object
    tanks*: array[2, RenderTank]
    shells*: array[MaxShells, RenderShell]
    frame*: int32
    carvedTotal*: float32
    maxRut*: float32
    finishFrame*: array[2, int32]
    winner*: int8

  # --- Headless Fixed-Capacity Tagged-Union AudioQueue (zero heap alloc) ---
  AudioKind* = enum
    evCannonFire, evHeImpact, evTrackSlip

  AudioEvent* = object
    frame*: SimFrame
    sourceId*: uint8
    case kind*: AudioKind
    of evCannonFire:
      muzzlePos*: Vec3
    of evHeImpact:
      hitPos*: Vec3
      energy*: float32
    of evTrackSlip:
      slip*: float32
      speed*: float32

  AudioQueue* = object
    events*: array[MaxAudioEvents, AudioEvent]
    len*: range[0 .. MaxAudioEvents]
    dropped*: uint32

  EventWatermarks* = object
    lastCannonFrame*: array[2, SimFrame]
    lastImpactFrame*: array[2, SimFrame]
    lastSlipFrame*: array[2, SimFrame]
    hasCannon*: array[2, bool]
    hasImpact*: array[2, bool]
    hasSlip*: array[2, bool]

  EventDedupBatch* = object
    hasCurFrame*: bool
    curFrame*: SimFrame
    cannonOpen*: array[2, bool]
    impactOpen*: array[2, bool]
    cannonPos*: array[2, array[MaxAudioEvents, Vec3]]
    cannonCount*: array[2, int]
    impactPos*: array[2, array[MaxAudioEvents, Vec3]]
    impactCount*: array[2, int]

  # --- Definition-Site Checked `SimBackend` Concept (zero vtable) ----------
  # Currently implemented solely by `ClientWorld` (`rollbackAndResim` is concrete
  # to `ClientWorld`; `examples/mujoco_backend/` is a standalone C-API PoC).
  SimBackend* = concept
    proc stepSim(b: var Self; inp0, inp1: NetInput; q: var AudioQueue; isResim: bool)
    proc snapshotSim(dst: var Self; src: Self)
    proc stateHash(b: Self): uint64
    proc currentFrame(b: Self): SimFrame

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

func angleDiff*(target, cur: Radians): Radians =
  var d = toF32(target) - toF32(cur)
  let twoPi = float32(2.0 * PI)
  let piF = float32(PI)
  while d > piF: d -= twoPi
  while d < -piF: d += twoPi
  result = Radians(d)

func lerpF(a, b, t: float32): float32 {.inline.} =
  a + (b - a) * t

func lerpV3(a, b: Vec3; t: float32): Vec3 {.inline.} =
  v3(lerpF(a.x, b.x, t), lerpF(a.y, b.y, t), lerpF(a.z, b.z, t))

func nlerpQuat(a, b: Quat; t: float32): Quat {.inline.} =
  let d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
  let s = if d < 0.0'f32: -1.0'f32 else: 1.0'f32
  normQuat(Quat(
    x: a.x + (b.x * s - a.x) * t,
    y: a.y + (b.y * s - a.y) * t,
    z: a.z + (b.z * s - a.z) * t,
    w: a.w + (b.w * s - a.w) * t
  ))

func interpolate*(a, b: ClientWorld; alpha: float32; visualErr: array[2, Vec3]): RenderState =
  ## Pure projection from (prevWorld, currWorld) -> read-only RenderState + rollback visual smoothing.
  result = default(RenderState)
  let t = clampF(alpha, 0.0'f32, 1.0'f32)
  for i in 0 ..< 2:
    result.tanks[i].pos = lerpV3(a.tanks[i].pos, b.tanks[i].pos, t) + visualErr[i]
    result.tanks[i].q = nlerpQuat(a.tanks[i].q, b.tanks[i].q, t)
    result.tanks[i].turretYaw = Radians(a.turretYaw[i]) + angleDiff(Radians(b.turretYaw[i]), Radians(a.turretYaw[i])) * t
    result.tanks[i].turretPitch = Radians(lerpF(a.turretPitch[i], b.turretPitch[i], t))
    result.tanks[i].recoil = lerpF(a.recoil[i], b.recoil[i], t)
    result.tanks[i].gateIdx = b.gateIdx[i]
  for s in 0 ..< MaxShells:
    result.shells[s].active = b.shells[s].active
    if b.shells[s].active != 0'u8:
      if a.shells[s].active != 0'u8:
        result.shells[s].pos = lerpV3(a.shells[s].pos, b.shells[s].pos, t)
      else:
        result.shells[s].pos = b.shells[s].pos
      result.shells[s].vel = b.shells[s].vel
  result.frame = b.frame
  result.carvedTotal = b.carvedTotal
  result.maxRut = b.maxRut
  result.finishFrame = b.finishFrame
  result.winner = b.winner

func pushAudio*(q: var AudioQueue; ev: AudioEvent) {.inline.} =
  ## Append to fixed-capacity queue; explicit drop-newest overflow policy (#78)
  ## increments `q.dropped` (saturating at high(uint32)) instead of dropping silently.
  if q.len < MaxAudioEvents:
    q.events[q.len] = ev
    q.len += 1
  elif q.dropped < high(uint32):
    q.dropped += 1'u32

func resetAudioQueue*(q: var AudioQueue) {.inline.} =
  ## Clear pending events and reset cumulative overflow drop counter.
  q.len = 0
  q.dropped = 0'u32

func pruneAudioQueueFrom*(q: var AudioQueue; fromFrame: SimFrame) =
  ## Reconcile pending undrained presentation events on rollback (#38):
  ## drop queued entries with `ev.frame >= fromFrame`, preserving order of earlier frames.
  let oldLen = int(q.len)
  q.len = 0
  for i in 0 ..< oldLen:
    if q.events[i].frame < fromFrame and q.len < MaxAudioEvents:
      let dst = int(q.len)
      if dst != i:
        q.events[dst] = q.events[i]
      q.len += 1

func resetEventWatermarks*(wm: var EventWatermarks) =
  ## Reset per-match per-(kind, sourceId) SimFrame deduplication watermarks.
  for i in 0 ..< 2:
    wm.lastCannonFrame[i] = SimFrame(0'u32)
    wm.lastImpactFrame[i] = SimFrame(0'u32)
    wm.lastSlipFrame[i] = SimFrame(0'u32)
    wm.hasCannon[i] = false
    wm.hasImpact[i] = false
    wm.hasSlip[i] = false

func posSeenInBatch(buf: array[MaxAudioEvents, Vec3]; count: int; p: Vec3): bool {.
    requires: (count >= 0 and count <= MaxAudioEvents).} =
  for i in 0 ..< count:
    if buf[i].x == p.x and buf[i].y == p.y and buf[i].z == p.z:
      return true
  result = false

func advanceDedupBatchFrame*(b: var EventDedupBatch; frame: SimFrame) =
  if b.hasCurFrame and b.curFrame == frame:
    return
  b.hasCurFrame = true
  b.curFrame = frame
  for s in 0 ..< 2:
    b.cannonOpen[s] = false
    b.impactOpen[s] = false
    b.cannonCount[s] = 0
    b.impactCount[s] = 0

func shouldDispatchPosEvent(hasPrev: var bool; lastFrame: var SimFrame;
                            isOpen: var bool; seen: var array[MaxAudioEvents, Vec3];
                            seenCount: var int; frame: SimFrame; pos: Vec3): bool =
  ## Policy (#38 / #55): per-(kind, sourceId) monotonic SimFrame watermark.
  ## Within the first contiguous run of a new frame, every distinct spatial position
  ## dispatches once; once the frame closes or a position repeats, duplicates are suppressed.
  if not hasPrev or frame > lastFrame:
    hasPrev = true
    lastFrame = frame
    isOpen = true
    seenCount = 1
    seen[0] = pos
    return true
  let cnt = clampGridCoord(seenCount, 0, MaxAudioEvents)
  if frame == lastFrame and isOpen and not posSeenInBatch(seen, cnt, pos):
    if cnt < MaxAudioEvents:
      seen[cnt] = pos
      seenCount = cnt + 1
    return true
  result = false

func shouldDispatchEvent*(wm: var EventWatermarks; batch: var EventDedupBatch;
                          ev: AudioEvent): bool =
  ## Shared rollback-safe presentation filter across AudioEngine, VfxSystem, and GamepadHandle.
  let sid = clampGridCoord(int(ev.sourceId) and 1, 0, 1)
  advanceDedupBatchFrame(batch, ev.frame)
  case ev.kind
  of evCannonFire:
    result = shouldDispatchPosEvent(wm.hasCannon[sid], wm.lastCannonFrame[sid],
                                    batch.cannonOpen[sid], batch.cannonPos[sid],
                                    batch.cannonCount[sid], ev.frame, ev.muzzlePos)
  of evHeImpact:
    result = shouldDispatchPosEvent(wm.hasImpact[sid], wm.lastImpactFrame[sid],
                                    batch.impactOpen[sid], batch.impactPos[sid],
                                    batch.impactCount[sid], ev.frame, ev.hitPos)
  of evTrackSlip:
    if not wm.hasSlip[sid] or ev.frame > wm.lastSlipFrame[sid]:
      wm.hasSlip[sid] = true
      wm.lastSlipFrame[sid] = ev.frame
      result = true
    else:
      result = false

proc initClientWorld*(w: var ClientWorld; domainRand: int32; centerlineStart: bool = false) =
  zeroObj(w)
  w.soilParams = defaultSoilParams()
  w.winner = -1'i8
  var rng = 0x517CC1B727220A95'u64
  if domainRand != 0'i32:
    rng = rng xor (uint64(domainRand) * 0x9E3779B97F4A7C15'u64)
  initCircuit(w.grid, rng, domainRand)

  let spawns: array[2, array[2, float32]] =
    if centerlineStart: [[31.5'f32, 11.0'f32], [25.5'f32, 11.0'f32]]
    else: [[30.5'f32, 8.8'f32], [29.5'f32, 12.8'f32]]
  for i in 0 ..< 2:
    var h, soft, rut = 0.0'f32
    sampleSoilObs(w.grid, spawns[i][0], spawns[i][1], h, soft, rut)
    w.tanks[i].pos = v3(spawns[i][0], h + 1.05'f32, spawns[i][1])
    w.tanks[i].q = Quat(x: 0.0'f32, y: 0.0'f32, z: 0.0'f32, w: 1.0'f32)
    w.turretYaw[i] = 0.0'f32
    w.turretPitch[i] = 0.04'f32

func buildObsForTank*(w: ClientWorld; idx: int): array[ObsDim, float32] =
  ## Zero-copy observation projection (#45): avoids 96 KiB EnvSlot stack memset + SoilGrid memcpy.
  let ti = clampGridCoord(idx, 0, 1)
  result = buildObsCore(w.grid, w.tanks[ti], w.gateIdx[ti])

func blastCrater*(w: var ClientWorld; wx, wz: float32) =
  deterministicSim:
    let cx = int(wx + 0.5'f32)
    let cz = int(wz + 0.5'f32)
    let r = clampF(w.soilParams.craterRadius, 1.0'f32, 6.0'f32)
    let depthScale = clampF(w.soilParams.craterDepth, 0.1'f32, 2.0'f32)
    let span = clampGridCoord(int(r * 1.3'f32) + 1, 1, 16)
    for dz in -span .. span:
      for dx in -span .. span:
        let ix = cx + dx
        let iz = cz + dz
        if ix < 2 or ix >= GridW - 2 or iz < 2 or iz >= GridD - 2:
          continue
        let ddx = float32(ix) - wx
        let ddz = float32(iz) - wz
        let dist = float32(sqrt(float64(ddx*ddx + ddz*ddz)))
        let cell = cellIdx(ix, iz)
        if dist < r * 0.72'f32:
          let k = 1.0'f32 - dist / (r * 0.72'f32)
          let maxD = 0.55'f32 + w.grid.softness[cell] * 1.15'f32
          let curD = w.grid.baseHeight[cell] - w.grid.height[cell]
          let cut = min(max(0.0'f32, maxD - curD), k * k * depthScale)
          w.grid.height[cell] -= cut
          w.grid.rutDepth[cell] += cut
          w.grid.softness[cell] = min(0.98'f32, w.grid.softness[cell] + k * 0.25'f32)
          w.carvedTotal += cut
          if w.grid.rutDepth[cell] > w.maxRut:
            w.maxRut = w.grid.rutDepth[cell]
        elif dist < r * 1.25'f32:
          let t = (dist - r * 0.72'f32) / (r * 0.53'f32)
          let rimAdd = float32(sin(float64(t) * PI)) * 0.24'f32
          applyCappedCraterRimCell(w.grid, ix, iz, rimAdd, depthScale)

func packInput*(lCmd, rCmd: float32; aimYaw: Radians; fire, unflip, boost: bool): NetInput =
  result = default(NetInput)
  result.lCmdQ = int16(clampF(lCmd, -1.0'f32, 1.0'f32) * 1000.0'f32)
  result.rCmdQ = int16(clampF(rCmd, -1.0'f32, 1.0'f32) * 1000.0'f32)
  result.aimYawQ = int16(clampF(toF32(aimYaw), -3.1415'f32, 3.1415'f32) * 1000.0'f32)
  var fl = 0'u8
  if fire: fl = fl or 1'u8
  if unflip: fl = fl or 2'u8
  if boost: fl = fl or 4'u8
  result.flags = fl

func inputsEqual*(a, b: NetInput): bool {.inline.} =
  a.lCmdQ == b.lCmdQ and a.rCmdQ == b.rCmdQ and a.aimYawQ == b.aimYawQ and a.flags == b.flags

func fireTankShell(w: var ClientWorld; i: int; curFrame: SimFrame; audioQ: var AudioQueue) {.
    requires: (i >= 0 and i < 2).} =
  deterministicSim:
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
        let muzzle = pivot + dir * 2.8'f32
        w.shells[sIdx].pos = muzzle
        w.shells[sIdx].vel = dir * 34.0'f32 + w.tanks[i].vel * 0.35'f32
        w.shells[sIdx].life = 84'i32
        w.shells[sIdx].active = 1'u8
        w.shells[sIdx].owner = uint8(i)
        w.tanks[i].vel = w.tanks[i].vel - dir * 0.45'f32
        pushAudio(audioQ, AudioEvent(frame: curFrame, sourceId: uint8(i), kind: evCannonFire, muzzlePos: muzzle))
        break

func checkTankGate(w: var ClientWorld; i: int) {.inline,
    requires: (i >= 0 and i < 2).} =
  deterministicSim:
    if int(w.gateIdx[i]) >= TotalGates: return
    let cp = clampGridCoord(int(w.gateIdx[i]) mod NumCps, 0, NumCps - 1)
    let gx = Checkpoints[cp][0] - w.tanks[i].pos.x
    let gz = Checkpoints[cp][1] - w.tanks[i].pos.z
    if gx*gx + gz*gz < GateRadius * GateRadius:
      w.gateIdx[i] += 1'i32
      if int(w.gateIdx[i]) >= TotalGates and w.finishFrame[i] == 0'i32:
        w.finishFrame[i] = w.frame + 1'i32
        if w.winner < 0'i8: w.winner = int8(i)

func stepSingleTank(w: var ClientWorld; i: int; inp: NetInput; curFrame: SimFrame; audioQ: var AudioQueue) {.
    requires: (i >= 0 and i < 2).} =
  deterministicSim:
    let lCmd = float32(inp.lCmdQ) * 0.001'f32
    let rCmd = float32(inp.rCmdQ) * 0.001'f32
    let aimYaw = Radians(float32(inp.aimYawQ) * 0.001'f32)
    if (inp.flags and 2'u8) != 0'u8:
      var sh, ss, sr = 0.0'f32
      sampleSoilObs(w.grid, w.tanks[i].pos.x, w.tanks[i].pos.z, sh, ss, sr)
      let fwd = rotVec(w.tanks[i].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
      let hy = float32(arctan2(float64(-fwd.z), float64(fwd.x)))
      w.tanks[i].pos.y = max(w.tanks[i].pos.y + 0.7'f32, sh + 1.25'f32)
      w.tanks[i].q = Quat(x: 0.0'f32, y: float32(sin(float64(hy) * 0.5)), z: 0.0'f32, w: float32(cos(float64(hy) * 0.5)))
      w.tanks[i].angVel = v3(0.0'f32, 0.0'f32, 0.0'f32)
      w.tanks[i].flipped = false
    stepTank3D(w.grid, w.tanks[i], lCmd, rCmd, w.carvedTotal, w.maxRut, w.soilParams)
    let dYaw = toF32(angleDiff(aimYaw, Radians(w.turretYaw[i])))
    w.turretYaw[i] += clampF(dYaw, -3.2'f32 * Dt, 3.2'f32 * Dt)
    w.recoil[i] = max(0.0'f32, w.recoil[i] - Dt * 3.2'f32)
    if w.fireCd[i] > 0: w.fireCd[i] -= 1'i32
    if (inp.flags and 1'u8) != 0'u8 and w.fireCd[i] == 0:
      fireTankShell(w, i, curFrame, audioQ)
    checkTankGate(w, i)

func resolveTankBumperCollision(w: var ClientWorld) =
  deterministicSim:
    let dx = w.tanks[1].pos.x - w.tanks[0].pos.x
    let dz = w.tanks[1].pos.z - w.tanks[0].pos.z
    let d = float32(sqrt(float64(dx*dx + dz*dz)))
    if d <= 1e-4'f32 or d >= 3.1'f32: return
    w.hits += 1'i32
    let nx = dx / d
    let nz = dz / d
    let pen = (3.1'f32 - d) * 0.5'f32
    w.tanks[0].pos.x -= nx * pen; w.tanks[0].pos.z -= nz * pen
    w.tanks[1].pos.x += nx * pen; w.tanks[1].pos.z += nz * pen
    let vn = (w.tanks[1].vel.x - w.tanks[0].vel.x) * nx + (w.tanks[1].vel.z - w.tanks[0].vel.z) * nz
    if vn < 0.0'f32:
      let imp = -vn * 0.65'f32
      w.tanks[0].vel.x -= nx * imp; w.tanks[0].vel.z -= nz * imp
      w.tanks[1].vel.x += nx * imp; w.tanks[1].vel.z += nz * imp

func applyHeImpact(w: var ClientWorld; sIdx: int; curFrame: SimFrame; audioQ: var AudioQueue) {.
    requires: (sIdx >= 0 and sIdx < MaxShells).} =
  deterministicSim:
    let sp = w.shells[sIdx].pos
    blastCrater(w, sp.x, sp.z)
    pushAudio(audioQ, AudioEvent(frame: curFrame, sourceId: w.shells[sIdx].owner, kind: evHeImpact, hitPos: sp, energy: 1.0'f32))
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

func shellHitTank(w: ClientWorld; sp: Vec3; owner: uint8): bool =
  deterministicSim:
    for ti in 0 ..< 2:
      if uint8(ti) != owner:
        let tx = sp.x - w.tanks[ti].pos.x
        let tz = sp.z - w.tanks[ti].pos.z
        if tx*tx + tz*tz < 2.4'f32 * 2.4'f32 and abs(sp.y - w.tanks[ti].pos.y) < 1.8'f32:
          return true
    result = false

func stepBallisticShells(w: var ClientWorld; curFrame: SimFrame; audioQ: var AudioQueue) =
  deterministicSim:
    for sIdx in 0 ..< MaxShells:
      if w.shells[sIdx].active == 0'u8: continue
      w.shells[sIdx].vel.y -= 14.5'f32 * Dt
      w.shells[sIdx].pos = w.shells[sIdx].pos + w.shells[sIdx].vel * Dt
      w.shells[sIdx].life -= 1'i32
      let sp = w.shells[sIdx].pos
      let oob = sp.x < 1.0'f32 or sp.x > float32(GridW - 2) or sp.z < 1.0'f32 or sp.z > float32(GridD - 2)
      if oob or w.shells[sIdx].life <= 0:
        w.shells[sIdx].active = 0'u8
        continue
      var gh, gs, gr = 0.0'f32
      sampleSoilObs(w.grid, sp.x, sp.z, gh, gs, gr)
      if sp.y <= gh + 0.1'f32 or shellHitTank(w, sp, w.shells[sIdx].owner):
        applyHeImpact(w, sIdx, curFrame, audioQ)

func stepClientWorld*(w: var ClientWorld; inp0, inp1: NetInput;
                      audioQ: var AudioQueue; isResim: bool) =
  deterministicSim:
    let inps = [inp0, inp1]
    let curFrame = SimFrame(uint32(w.frame))
    for i in 0 ..< 2:
      stepSingleTank(w, i, inps[i], curFrame, audioQ)
    if not isResim:
      for i in 0 ..< 2:
        let spd = float32(sqrt(float64(w.tanks[i].vel.x*w.tanks[i].vel.x + w.tanks[i].vel.z*w.tanks[i].vel.z)))
        let avgSpin = 0.5'f32 * (abs(w.tanks[i].leftSpin) + abs(w.tanks[i].rightSpin))
        let slip = clampF(abs(avgSpin - spd) / 14.5'f32, 0.0'f32, 1.0'f32)
        pushAudio(audioQ, AudioEvent(frame: curFrame, sourceId: uint8(i), kind: evTrackSlip, slip: slip, speed: spd))
    resolveTankBumperCollision(w)
    stepBallisticShells(w, curFrame, audioQ)
    w.frame += 1'i32

# --- SimBackend Concept Conformance for ClientWorld ------------------------

proc stepSim*(b: var ClientWorld; inp0, inp1: NetInput; q: var AudioQueue; isResim: bool) {.inline.} =
  stepClientWorld(b, inp0, inp1, q, isResim)

proc snapshotSim*(dst: var ClientWorld; src: ClientWorld) {.inline.} =
  copyWorld(dst, src)

proc stateHash*(b: ClientWorld): uint64 {.inline.} =
  hashWorldFnv1a(b)

proc currentFrame*(b: ClientWorld): SimFrame {.inline.} =
  SimFrame(uint32(b.frame))

proc advanceBackend*[B: SimBackend](b: var B; prev: var B; inp0, inp1: NetInput; q: var AudioQueue) {.inline.} =
  ## Definition-site concept-checked step + snapshot (currently implemented solely by `ClientWorld`).
  snapshotSim(prev, b)
  stepSim(b, inp0, inp1, q, isResim = false)

func canRollbackTo(w: ClientWorld; ring: ptr UncheckedArray[ClientWorld];
                   earliestMispred: int32): bool {.inline.} =
  if earliestMispred < 0'i32 or earliestMispred >= w.frame:
    return false
  let depth = int(w.frame - earliestMispred)
  depth < RingSize and ring[int(earliestMispred) and RingMask].frame == earliestMispred

proc rollbackAndResim*(w: var ClientWorld; ring: ptr UncheckedArray[ClientWorld];
                       localInps, remoteInps: ptr UncheckedArray[NetInput];
                       localSlot: int; earliestMispred: int32;
                       audioQ: var AudioQueue;
                       rollbackCount, maxRollbackDepth: var int): bool =
  ## Pure headless rollback + re-simulation. Checked at compile time by `plugins/check_sim_purity`.
  ## Reconciles pending undrained AudioQueue events from `earliestMispred` onward before resimulating.
  deterministicSim:
    if not canRollbackTo(w, ring, earliestMispred):
      return false
    let depth = int(w.frame - earliestMispred)
    rollbackCount += 1
    if depth > maxRollbackDepth:
      maxRollbackDepth = depth
    pruneAudioQueueFrom(audioQ, SimFrame(uint32(earliestMispred)))
    let targetFrame = w.frame
    copyWorld(w, ring[int(earliestMispred) and RingMask])
    while w.frame < targetFrame:
      let f = int(w.frame)
      copyWorld(ring[f and RingMask], w)
      let i0 = if localSlot == 0: localInps[f] else: remoteInps[f]
      let i1 = if localSlot == 1: localInps[f] else: remoteInps[f]
      stepClientWorld(w, i0, i1, audioQ, isResim = true)
    result = true
