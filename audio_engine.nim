# Move-Only RAII Spatial Audio Engine (miniaudio 0.11.x)
# Compiled and linked only when `-d:audio` is enabled (`make client-audio` / `make client-full`).
# Enforces rollback-proof event deduplication via `(frame, sourceId, kind)` tracking
# and automatic device/thread shutdown via `=destroy` + deleted `=copy`.

{.feature: "lenientnils".}
{.passL: "-lminiaudio_tank -lpthread -lm -ldl".}

import tank3d_core
import client_sim

type
  MaTankAudio {.importc: "MaTankAudio", incompleteStruct.} = object

proc ma_tank_init(headless: cint): ptr MaTankAudio {.importc, cdecl.}
proc ma_tank_shutdown(a: ptr MaTankAudio) {.importc, cdecl.}
proc ma_tank_set_listener(a: ptr MaTankAudio; x, y, z, rx, rz: cfloat) {.importc, cdecl.}
proc ma_tank_play_cannon(a: ptr MaTankAudio; x, y, z: cfloat) {.importc, cdecl.}
proc ma_tank_play_impact(a: ptr MaTankAudio; x, y, z, energy: cfloat) {.importc, cdecl.}
proc ma_tank_set_track_slip(a: ptr MaTankAudio; slip, speed: cfloat) {.importc, cdecl.}
proc ma_tank_get_counts(a: ptr MaTankAudio; outCannons, outImpacts: ptr uint32; outHasDev: ptr cint) {.importc, cdecl.}

type
  AudioEngine* = object
    raw: ptr MaTankAudio
    lastCannonFrame: array[2, uint32]
    lastImpactFrame: array[2, uint32]
    hasFiredCannon: array[2, bool]
    hasHitImpact: array[2, bool]

proc `=wasMoved`*(x: var AudioEngine) =
  x.raw = nil

proc `=copy`*(dest: var AudioEngine; src: AudioEngine) {.error.}

proc `=destroy`*(x: AudioEngine) =
  if x.raw != nil:
    ma_tank_shutdown(x.raw)

proc initAudioEngine*(headless: bool): AudioEngine =
  result = default(AudioEngine)
  result.raw = ma_tank_init(if headless: 1.cint else: 0.cint)

proc drainAudioQueue*(a: var AudioEngine; q: var AudioQueue; localSlot: int;
                      listenerPos, listenerRight: Vec3) =
  if a.raw == nil:
    q.len = 0
    return
  ma_tank_set_listener(a.raw, listenerPos.x, listenerPos.y, listenerPos.z, listenerRight.x, listenerRight.z)
  for i in 0 ..< int(q.len):
    let ev = q.events[i]
    let sid = int(ev.sourceId) and 1
    case ev.kind
    of evCannonFire:
      if not a.hasFiredCannon[sid] or ev.frame > a.lastCannonFrame[sid]:
        a.hasFiredCannon[sid] = true
        a.lastCannonFrame[sid] = ev.frame
        ma_tank_play_cannon(a.raw, ev.muzzlePos.x, ev.muzzlePos.y, ev.muzzlePos.z)
    of evHeImpact:
      if not a.hasHitImpact[sid] or ev.frame > a.lastImpactFrame[sid]:
        a.hasHitImpact[sid] = true
        a.lastImpactFrame[sid] = ev.frame
        ma_tank_play_impact(a.raw, ev.hitPos.x, ev.hitPos.y, ev.hitPos.z, ev.energy)
    of evTrackSlip:
      if sid == localSlot:
        ma_tank_set_track_slip(a.raw, ev.slip, ev.speed)
  q.len = 0

proc getAudioStats*(a: AudioEngine; cannons, impacts: var uint32; hasDevice: var bool) =
  cannons = 0'u32
  impacts = 0'u32
  hasDevice = false
  if a.raw == nil: return
  var devFlag: cint = 0
  ma_tank_get_counts(a.raw, addr cannons, addr impacts, addr devFlag)
  hasDevice = devFlag != 0
