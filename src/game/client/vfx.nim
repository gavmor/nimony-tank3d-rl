# Pure Client-Side Mud, Muzzle-Flash & HE Explosion Particle VFX (Issue #6)
# Strictly outside `ClientWorld` / `client_sim.nim` so deterministic rollback
# snapshots (49.3 KB) and FNV-1a64 hashes remain 100% untouched.
# Fixed-capacity stack/flat array (`array[256, Particle]`), zero heap allocations,
# rollback-deduplicated via `SimFrame` watermark.

import game/sim/tank3d_core, game/sim/client_sim

const
  MaxParticles* = 256

type
  Particle* = object
    pos*: Vec3
    vel*: Vec3
    col*: Vec3
    life*: float32
    maxLife*: float32
    scale*: float32
    gravity*: float32
    emissive*: float32
    active*: bool

  VfxSystem* = object
    particles*: array[MaxParticles, Particle]
    cursor*: int
    rng*: uint32
    lastFrame*: SimFrame
    hasFrame*: bool
    watermarks*: EventWatermarks

proc initVfxSystem*(): VfxSystem =
  result = default(VfxSystem)
  result.rng = 0x9E3779B9'u32

proc resetVfxWatermarks*(v: var VfxSystem) =
  ## Reset per-match SimFrame VFX deduplication watermarks.
  v.lastFrame = SimFrame(0'u32)
  v.hasFrame = false
  resetEventWatermarks(v.watermarks)

proc nextRandF(v: var VfxSystem): float32 =
  var x = v.rng
  x = x xor (x shl 13)
  x = x xor (x shr 17)
  x = x xor (x shl 5)
  v.rng = x
  float32(x and 0xFFFF'u32) / 65535.0'f32

proc randSigned(v: var VfxSystem): float32 {.inline.} =
  v.nextRandF() * 2.0'f32 - 1.0'f32

proc emitParticle(v: var VfxSystem; pos, vel, col: Vec3;
                  maxLife, scale, gravity, emissive: float32) =
  let idx = v.cursor
  v.cursor = (idx + 1) mod MaxParticles
  v.particles[idx] = Particle(
    pos: pos, vel: vel, col: col, life: maxLife, maxLife: maxLife,
    scale: scale, gravity: gravity, emissive: emissive, active: true
  )

proc spawnMuzzleBurst(v: var VfxSystem; muzzle: Vec3) =
  for i in 0 ..< 10:
    let isFlash = i < 4
    let vel = v3(v.randSigned() * 3.5'f32, 1.2'f32 + v.nextRandF() * 2.8'f32, v.randSigned() * 3.5'f32)
    let col = if isFlash: v3(1.0'f32, 0.82'f32, 0.28'f32) else: v3(0.55'f32, 0.54'f32, 0.50'f32)
    let life = if isFlash: 0.16'f32 else: 0.55'f32 + v.nextRandF() * 0.25'f32
    let sc = if isFlash: 0.34'f32 else: 0.28'f32
    let grav = if isFlash: 0.0'f32 else: 1.8'f32
    emitParticle(v, muzzle, vel, col, life, sc, grav, if isFlash: 1.0'f32 else: 0.15'f32)

proc spawnImpactBurst(v: var VfxSystem; hitPos: Vec3) =
  for i in 0 ..< 26:
    let isFire = i < 10
    let spd = if isFire: 5.5'f32 else: 8.5'f32
    let vel = v3(v.randSigned() * spd, 2.5'f32 + v.nextRandF() * 8.0'f32, v.randSigned() * spd)
    let col = if isFire: v3(1.0'f32, 0.55'f32 + v.nextRandF() * 0.35'f32, 0.14'f32)
              else: v3(0.28'f32, 0.19'f32, 0.11'f32)
    let life = if isFire: 0.32'f32 + v.nextRandF() * 0.18'f32
               else: 0.65'f32 + v.nextRandF() * 0.45'f32
    let sc = if isFire: 0.44'f32 else: 0.24'f32
    let grav = if isFire: 2.0'f32 else: -15.5'f32
    emitParticle(v, hitPos + v3(0.0'f32, 0.25'f32, 0.0'f32), vel, col, life, sc, grav,
                 if isFire: 1.0'f32 else: 0.0'f32)

proc spawnMudSpray(v: var VfxSystem; tk: Tank3D; slip: float32) =
  let rearL = tk.pos + rotVec(tk.q, v3(-1.85'f32, -0.45'f32, -1.32'f32))
  let rearR = tk.pos + rotVec(tk.q, v3(-1.85'f32, -0.45'f32, 1.32'f32))
  let backDir = rotVec(tk.q, v3(-1.0'f32, 0.0'f32, 0.0'f32))
  let power = clampF(slip * 5.5'f32, 1.5'f32, 6.5'f32)
  for side in 0 ..< 2:
    let origin = if side == 0: rearL else: rearR
    let vel = v3(backDir.x * power + v.randSigned() * 1.4'f32,
                 1.6'f32 + v.nextRandF() * 2.8'f32,
                 backDir.z * power + v.randSigned() * 1.4'f32)
    let col = v3(0.24'f32, 0.16'f32, 0.10'f32)
    emitParticle(v, origin, vel, col, 0.45'f32 + v.nextRandF() * 0.25'f32, 0.17'f32, -13.0'f32, 0.0'f32)

proc ingestVfxQueue*(v: var VfxSystem; q: AudioQueue; tanks: array[2, Tank3D]) =
  ## Spawns visual particles from rollback-reconciled AudioEvents using per-(kind, sourceId) watermarks.
  var batch = default(EventDedupBatch)
  for i in 0 ..< int(q.len):
    let ev = q.events[i]
    if shouldDispatchEvent(v.watermarks, batch, ev):
      case ev.kind
      of evCannonFire: spawnMuzzleBurst(v, ev.muzzlePos)
      of evHeImpact: spawnImpactBurst(v, ev.hitPos)
      of evTrackSlip:
        if ev.slip > 0.22'f32 and int(ev.sourceId) < 2:
          spawnMudSpray(v, tanks[int(ev.sourceId)], ev.slip)
      if (not v.hasFrame) or (ev.frame > v.lastFrame):
        v.lastFrame = ev.frame
        v.hasFrame = true

proc stepVfx*(v: var VfxSystem; dt: float32) =
  let d = clampF(dt, 0.001'f32, 0.06'f32)
  for i in 0 ..< MaxParticles:
    if not v.particles[i].active: continue
    v.particles[i].life -= d
    if v.particles[i].life <= 0.0'f32:
      v.particles[i].active = false
      continue
    v.particles[i].vel.y += v.particles[i].gravity * d
    v.particles[i].pos = v.particles[i].pos + v.particles[i].vel * d
