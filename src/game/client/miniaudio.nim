# Type-Safe Move-Only RAII Bindings for miniaudio's `ma_engine` 3D Spatializer
# Strict non-nil pointers (zero `lenientnils`): C constructors return `nil ptr T`;
# every internal call requires a guaranteed non-nil `ptr T`.
#
# Compile-time invariants enforced here:
#   1. Mono-only spatial buffers via `MonoPcm*[N: static int]`: callers never
#      pass a `channels` argument, so stereo buffers cannot sneak into 3D voices.
#   2. Fixed `VoicePool*[N: static int]` with move-only RAII (`=copy {.error.}`,
#      `=wasMoved`, `=destroy`) and `cursor: range[0 .. N - 1]` (zero bounds checks).
#   3. Listener basis quarantined in `syncListener`, and `Meters` rolloff derived
#      directly from `tank3d_core.GridW * CellSize` with a compile-time invariant.

when defined(macosx):
  {.passL: "-lminiaudio_tank -lpthread -lm -framework CoreAudio -framework AudioToolbox -framework CoreFoundation".}
elif defined(windows):
  {.passL: "-lminiaudio_tank -lole32 -luuid -lwinmm".}
else:
  {.passL: "-lminiaudio_tank -lpthread -lm -ldl".}

import std / math
import game/sim/tank3d_core
import game/sim/client_sim

func ctfeSqrt(x: float32): float32 =
  if x <= 0.0'f32: return 0.0'f32
  result = x
  for _ in 0 ..< 16:
    result = 0.5'f32 * (result + x / result)

const
  ArenaW* = Meters(float32(GridW) * CellSize)
  ArenaD* = Meters(float32(GridD) * CellSize)
  ArenaDiag* = Meters(ctfeSqrt(toF32(ArenaW) * toF32(ArenaW) + toF32(ArenaD) * toF32(ArenaD)))
  AudioOutputRate* = 48000'u32
  AudioMinDist* = Meters(6.0'f32)
  AudioMaxDist* = ArenaDiag  # Full 64x48m arena diagonal (80m); scales if terrain grid is resized

when not (AudioMinDist > Meters(0.0'f32) and AudioMinDist < AudioMaxDist):
  {.error: "Invalid audio rolloff: require 0 < AudioMinDist < AudioMaxDist".}

# --- Raw C-ABI declarations (third_party/miniaudio_shim.c) -----------------
# Fallible constructors return `nil ptr T`; operations accept non-nil `ptr T`.

type
  MaEngine {.importc: "MaEngine", incompleteStruct.} = object
  MaSoundVoice {.importc: "MaSoundVoice", incompleteStruct.} = object

proc ma_shim_engine_create(headless: cint; sampleRate: uint32; outHasDevice: ptr cint): nil ptr MaEngine {.importc, cdecl.}
proc ma_shim_engine_destroy(e: ptr MaEngine) {.importc, cdecl.}
proc ma_shim_listener_set_position(e: ptr MaEngine; x, y, z: cfloat) {.importc, cdecl.}
proc ma_shim_listener_set_direction(e: ptr MaEngine; x, y, z: cfloat) {.importc, cdecl.}
proc ma_shim_listener_set_world_up(e: ptr MaEngine; x, y, z: cfloat) {.importc, cdecl.}
proc ma_shim_voice_create_mono(
  e: ptr MaEngine;
  pcm: ptr float32;
  frames: uint64;
  sampleRate: uint32;
  spatialized: cint;
  looping: cint;
  minDist: cfloat;
  maxDist: cfloat
): nil ptr MaSoundVoice {.importc, cdecl.}
proc ma_shim_voice_destroy(v: ptr MaSoundVoice) {.importc, cdecl.}
proc ma_shim_voice_seek_to_pcm_frame(v: ptr MaSoundVoice; frame: uint64) {.importc, cdecl.}
proc ma_shim_voice_set_position(v: ptr MaSoundVoice; x, y, z: cfloat) {.importc, cdecl.}
proc ma_shim_voice_set_volume(v: ptr MaSoundVoice; volume: cfloat) {.importc, cdecl.}
proc ma_shim_voice_set_pitch(v: ptr MaSoundVoice; pitch: cfloat) {.importc, cdecl.}
proc ma_shim_voice_start(v: ptr MaSoundVoice) {.importc, cdecl.}

# --- 1. Mono-Only Spatial PCM Type -----------------------------------------

type
  MonoPcm*[N: static int] = distinct array[N, float32]

# --- 2. Move-Only RAII Engine, SpatialVoice & Fixed VoicePool --------------

type
  MaEngineHandle* = object
    raw: nil ptr MaEngine
    hasDevice*: bool

proc `=wasMoved`*(e: var MaEngineHandle) =
  e.raw = nil
  e.hasDevice = false

proc `=copy`*(dst: var MaEngineHandle; src: MaEngineHandle) {.error.}

proc `=destroy`*(e: MaEngineHandle) =
  let p = e.raw
  if p != nil:
    ma_shim_engine_destroy(p)

proc initMaEngine*(headless: bool; sampleRate: uint32 = AudioOutputRate): MaEngineHandle =
  result = default(MaEngineHandle)
  var devFlag: cint = 0
  result.raw = ma_shim_engine_create(if headless: 1.cint else: 0.cint, sampleRate, addr devFlag)
  result.hasDevice = devFlag != 0

type
  SpatialVoice* = object
    raw: nil ptr MaSoundVoice

proc `=wasMoved`*(v: var SpatialVoice) =
  v.raw = nil

proc `=copy`*(dst: var SpatialVoice; src: SpatialVoice) {.error.}

proc `=destroy`*(v: SpatialVoice) =
  let p = v.raw
  if p != nil:
    ma_shim_voice_destroy(p)

proc initSpatialVoice*[N: static int](eng: var MaEngineHandle; pcm: MonoPcm[N];
                                      sampleRate: uint32;
                                      spatialized: bool = true;
                                      looping: bool = false): SpatialVoice =
  ## Creates a mono-only `ma_sound` bound directly to a static `MonoPcm[N]` buffer
  ## (zero PCM copy, zero heap synthesis). Rolloff is applied once from sim constants.
  result = default(SpatialVoice)
  let ep = eng.raw
  if ep == nil:
    return
  let arrPtr = cast[ptr array[N, float32]](unsafeAddr pcm)
  result.raw = ma_shim_voice_create_mono(
    ep,
    addr arrPtr[][0],
    uint64(N),
    sampleRate,
    if spatialized: 1.cint else: 0.cint,
    if looping: 1.cint else: 0.cint,
    toF32(AudioMinDist),
    toF32(AudioMaxDist)
  )

proc setVolume*(v: var SpatialVoice; volume: float32) {.inline.} =
  let p = v.raw
  if p != nil:
    ma_shim_voice_set_volume(p, volume)

proc setPitch*(v: var SpatialVoice; pitch: float32) {.inline.} =
  let p = v.raw
  if p != nil:
    ma_shim_voice_set_pitch(p, pitch)

proc start*(v: var SpatialVoice) {.inline.} =
  let p = v.raw
  if p != nil:
    ma_shim_voice_start(p)

type
  VoicePool*[N: static int] = object
    voices: array[N, SpatialVoice]
    cursor: range[0 .. N - 1]
    playCount*: uint32

proc initVoicePool*[N, F: static int](eng: var MaEngineHandle; pcm: MonoPcm[F];
                                      sampleRate: uint32): VoicePool[N] =
  ## Pre-allocates a fixed ring of `N` mono spatialized voices backed by `pcm`.
  result = default(VoicePool[N])
  for i in 0 ..< N:
    result.voices[i] = initSpatialVoice(eng, pcm, sampleRate, spatialized = true, looping = false)

proc playAt*[N: static int](p: var VoicePool[N]; pos: Vec3; volume: float32 = 1.0'f32) =
  let idx = p.cursor
  p.cursor = if idx == N - 1: 0 else: idx + 1
  p.playCount += 1'u32
  let v = p.voices[idx].raw
  if v != nil:
    ma_shim_voice_seek_to_pcm_frame(v, 0'u64)
    ma_shim_voice_set_position(v, pos.x, pos.y, pos.z)
    ma_shim_voice_set_volume(v, volume)
    ma_shim_voice_start(v)

# --- 3. Quarantined World -> miniaudio Listener Basis ----------------------

func safeNorm(v, fallback: Vec3): Vec3 {.inline.} =
  let l = float32(sqrt(float64(v.x * v.x + v.y * v.y + v.z * v.z)))
  if l < 1e-6'f32:
    result = fallback
  else:
    result = Vec3(x: v.x / l, y: v.y / l, z: v.z / l)

proc syncListener*(eng: var MaEngineHandle; camPos, camFwd, camUp: Vec3) =
  ## Single quarantined place mapping our right-handed +Y-up world camera basis
  ## to miniaudio's right-handed (-Z default forward, +Y up) listener basis.
  let ep = eng.raw
  if ep == nil:
    return
  let fwd = safeNorm(camFwd, Vec3(x: 0.0'f32, y: 0.0'f32, z: -1.0'f32))
  let up = safeNorm(camUp, Vec3(x: 0.0'f32, y: 1.0'f32, z: 0.0'f32))
  ma_shim_listener_set_position(ep, camPos.x, camPos.y, camPos.z)
  ma_shim_listener_set_direction(ep, fwd.x, fwd.y, fwd.z)
  ma_shim_listener_set_world_up(ep, up.x, up.y, up.z)
