# Rollback-Safe 3D Spatial Audio Engine built on `miniaudio.nim`
# Compiled and linked only when `-d:audio` is enabled (`make client-audio` / `make client-full`).
#
# Compile-time guarantees inherited from `miniaudio.nim`:
#   - All procedural waveforms are baked into `.rodata` `const MonoPcm[N]` arrays
#     at compile time (zero startup synthesis cost, zero heap allocation, mono-enforced).
#   - `VoicePool[6]` sits flat inside `AudioEngine` with move-only RAII `SpatialVoice`
#     (`=copy {.error.}`, `=destroy`) and `range[0 .. N - 1]` bounds-free cursor.
#   - Field order guarantees voices uninit BEFORE `ma_engine_uninit` (reverse field destruction).
#   - Listener basis & rolloff (`AudioMinDist`..`AudioMaxDist`) are derived from `tank3d_core`.

{.feature: "lenientnils".}

import tank3d_core
import client_sim
import miniaudio

const
  WaveSampleRate* = 24000'u32  # Resampled automatically by ma_engine to 48 kHz output
  CannonFrames* = int(WaveSampleRate) div 2       # 0.50 s (12,000 mono f32 samples)
  ImpactFrames* = int(WaveSampleRate) * 3 div 4   # 0.75 s (18,000 mono f32 samples)
  EngineFrames* = int(WaveSampleRate) div 2       # 0.50 s loop (12,000 mono f32 samples)
  CannonVoices* = 6
  ImpactVoices* = 6

# --- Pure CTFE Waveform Synthesis (baked into static .rodata MonoPcm[N]) ---

func ctfeSin(x: float32): float32 =
  const Pi = 3.14159265'f32
  const TwoPi = 6.28318530'f32
  var a = x
  while a > Pi: a -= TwoPi
  while a < -Pi: a += TwoPi
  let b = 4.0'f32 / Pi
  let c = -4.0'f32 / (Pi * Pi)
  let absA = if a < 0.0'f32: -a else: a
  let y = b * a + c * a * absA
  let absY = if y < 0.0'f32: -y else: y
  result = 0.225'f32 * (y * absY - y) + y

func ctfeNoise(state: var uint32): float32 {.inline.} =
  var x = state
  x = x xor (x shl 13)
  x = x xor (x shr 17)
  x = x xor (x shl 5)
  state = x
  result = (float32(x and 0xFFFF'u32) / 32768.0'f32) - 1.0'f32

func bakeCannonPcm[N: static int](): MonoPcm[N] =
  var buf = default(array[N, float32])
  var rng = 0x9E3779B9'u32
  var phase = 0.0'f32
  const TwoPi = 6.28318530'f32
  for i in 0 ..< N:
    let t = float32(i) / float32(N)
    let env = (1.0'f32 - t) * (1.0'f32 - t)
    let freq = 145.0'f32 * (1.0'f32 - 0.74'f32 * t) + 32.0'f32
    phase += TwoPi * freq / float32(WaveSampleRate)
    if phase > TwoPi: phase -= TwoPi
    let crack = if t < 0.07'f32: ctfeNoise(rng) * (1.0'f32 - t / 0.07'f32) else: 0.0'f32
    buf[i] = (ctfeSin(phase) * 0.75'f32 + crack * 0.65'f32) * env * 0.80'f32
  result = MonoPcm[N](buf)

func bakeImpactPcm[N: static int](): MonoPcm[N] =
  var buf = default(array[N, float32])
  var rng = 0x7F4A7C15'u32
  var phase = 0.0'f32
  const TwoPi = 6.28318530'f32
  for i in 0 ..< N:
    let t = float32(i) / float32(N)
    let env = (1.0'f32 - t) * (1.0'f32 - t)
    let freq = 85.0'f32 * (1.0'f32 - 0.60'f32 * t) + 24.0'f32
    phase += TwoPi * freq / float32(WaveSampleRate)
    if phase > TwoPi: phase -= TwoPi
    buf[i] = (ctfeSin(phase) * 0.55'f32 + ctfeNoise(rng) * 0.55'f32) * env * 0.85'f32
  result = MonoPcm[N](buf)

func bakeEnginePcm[N: static int](): MonoPcm[N] =
  var buf = default(array[N, float32])
  const TwoPi = 6.28318530'f32
  for i in 0 ..< N:
    let t = float32(i) / float32(WaveSampleRate)
    buf[i] = (ctfeSin(TwoPi * 44.0'f32 * t) * 0.55'f32 +
              ctfeSin(TwoPi * 88.0'f32 * t) * 0.25'f32) * 0.14'f32
  result = MonoPcm[N](buf)

const
  CannonPcm* = bakeCannonPcm[CannonFrames]()
  ImpactPcm* = bakeImpactPcm[ImpactFrames]()
  EnginePcm* = bakeEnginePcm[EngineFrames]()

# --- Flat Move-Only AudioEngine (zero heap churn, rollback-deduplicated) ---

type
  AudioEngine* = object
    # Declaration order matters: Nimony destroys fields in reverse order, so
    # `engineLoop`, `impactPool`, and `cannonPool` uninit their `ma_sound`s
    # BEFORE `engine` calls `ma_engine_uninit`.
    engine: MaEngineHandle
    cannonPool: VoicePool[CannonVoices]
    impactPool: VoicePool[ImpactVoices]
    engineLoop: SpatialVoice
    lastCannonFrame: array[2, uint32]
    lastImpactFrame: array[2, uint32]
    hasFiredCannon: array[2, bool]
    hasHitImpact: array[2, bool]

proc initAudioEngine*(headless: bool): AudioEngine =
  result = default(AudioEngine)
  result.engine = initMaEngine(headless)
  result.cannonPool = initVoicePool[CannonVoices, CannonFrames](result.engine, CannonPcm, WaveSampleRate)
  result.impactPool = initVoicePool[ImpactVoices, ImpactFrames](result.engine, ImpactPcm, WaveSampleRate)
  result.engineLoop = initSpatialVoice(result.engine, EnginePcm, WaveSampleRate,
                                       spatialized = false, looping = true)
  result.engineLoop.setVolume(0.08'f32)
  result.engineLoop.start()

proc drainAudioQueue*(a: var AudioEngine; q: var AudioQueue; localSlot: int;
                      camPos, camFwd, camUp: Vec3) =
  syncListener(a.engine, camPos, camFwd, camUp)
  for i in 0 ..< int(q.len):
    let ev = q.events[i]
    let sid = int(ev.sourceId) and 1
    case ev.kind
    of evCannonFire:
      if not a.hasFiredCannon[sid] or ev.frame > a.lastCannonFrame[sid]:
        a.hasFiredCannon[sid] = true
        a.lastCannonFrame[sid] = ev.frame
        a.cannonPool.playAt(ev.muzzlePos, 1.0'f32)
    of evHeImpact:
      if not a.hasHitImpact[sid] or ev.frame > a.lastImpactFrame[sid]:
        a.hasHitImpact[sid] = true
        a.lastImpactFrame[sid] = ev.frame
        let vol = if ev.energy > 0.2'f32: ev.energy else: 0.2'f32
        a.impactPool.playAt(ev.hitPos, vol)
    of evTrackSlip:
      if sid == localSlot:
        a.engineLoop.setPitch(0.85'f32 + ev.speed * 0.06'f32)
        a.engineLoop.setVolume(0.06'f32 + ev.slip * 0.22'f32 + ev.speed * 0.01'f32)
  q.len = 0

proc getAudioStats*(a: AudioEngine; cannons, impacts: var uint32; hasDevice: var bool) =
  cannons = a.cannonPool.playCount
  impacts = a.impactPool.playCount
  hasDevice = a.engine.hasDevice
