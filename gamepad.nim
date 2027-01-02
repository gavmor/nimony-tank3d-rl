# Move-Only RAII SDL3 Gamepad & Rollback-Safe Event-Driven Haptics
# Strict non-nil pointers (zero `lenientnils`), `=copy {.error.}` + `=destroy`.

import std / math
import tank3d_core, client_sim, sdl3_gpu

const
  AxisDeadzone = 0.14'f32
  HapticMaxDist* = Meters(float32(GridW))

type
  GamepadHandle* = object
    raw: nil ptr SDL_Gamepad
    instanceId: uint32
    prevBack: bool
    prevNorth: bool
    prevFire: bool
    lastHapticFrame: SimFrame
    hasHapticFrame: bool

  GamepadSample* = object
    active*: bool
    leftCmd*: float32
    rightCmd*: float32
    fire*: bool
    unflip*: bool
    boost*: bool
    cycleCam*: bool

proc `=wasMoved`*(g: var GamepadHandle) =
  g.raw = nil
  g.instanceId = 0'u32

proc `=copy`*(dst: var GamepadHandle; src: GamepadHandle) {.error.}

proc `=destroy`*(g: GamepadHandle) =
  let p = g.raw
  if p != nil:
    SDL_CloseGamepad(p)

proc readButtonEdges(pad: ptr SDL_Gamepad; fireDown, northDown, backDown: var bool) =
  let rt = float32(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)) / 32767.0'f32
  fireDown = rt > 0.55'f32 or SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER)
  northDown = SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_NORTH)
  backDown = SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_BACK)

proc syncGamepadEdges*(g: var GamepadHandle) =
  ## First-sample / phase-boundary edge policy: seed prevFire, prevNorth, and
  ## prevBack from the attached pad (or clear to false if disconnected) so controls
  ## already held on attach or gameplay entry require a fresh press.
  let pad = g.raw
  if pad == nil:
    g.prevFire = false
    g.prevNorth = false
    g.prevBack = false
    return
  readButtonEdges(pad, g.prevFire, g.prevNorth, g.prevBack)

proc resetGamepadHaptics*(g: var GamepadHandle) =
  ## Reset per-match SimFrame haptic watermark without closing or recreating the handle.
  g.lastHapticFrame = SimFrame(0'i32)
  g.hasHapticFrame = false

func gamepadConnected*(g: GamepadHandle): bool {.inline.} =
  g.raw != nil

proc closeGamepad*(g: var GamepadHandle) =
  let p = g.raw
  if p != nil:
    SDL_CloseGamepad(p)
    g.raw = nil
    g.instanceId = 0'u32
  syncGamepadEdges(g)

proc openFirstGamepad*(): GamepadHandle =
  result = default(GamepadHandle)
  var count: cint = 0
  let ids = SDL_GetGamepads(addr count)
  if ids == nil: return
  if count > 0:
    let pad = SDL_OpenGamepad(ids[0])
    if pad != nil:
      result.raw = pad
      result.instanceId = ids[0]
      syncGamepadEdges(result)
  SDL_free(cast[pointer](ids))

proc onGamepadEvent*(g: var GamepadHandle; ev: ptr SDL_Event) =
  if ev.`type` == SDL_EVENT_GAMEPAD_ADDED and g.raw == nil:
    let ge = cast[ptr SDL_GamepadDeviceEvent](ev)
    let pad = SDL_OpenGamepad(ge.which)
    if pad != nil:
      g.raw = pad
      g.instanceId = ge.which
      syncGamepadEdges(g)
  elif ev.`type` == SDL_EVENT_GAMEPAD_REMOVED and g.raw != nil:
    let ge = cast[ptr SDL_GamepadDeviceEvent](ev)
    if ge.which == g.instanceId:
      closeGamepad(g)

func normAxis(raw: int16): float32 {.inline.} =
  let v = clampF(float32(raw) / 32767.0'f32, -1.0'f32, 1.0'f32)
  if abs(v) < AxisDeadzone: 0.0'f32 else: v

proc sampleGamepadDrive(pad: ptr SDL_Gamepad; aimWorld: var Vec3; tankPos: Vec3;
                        twinStick: bool; res: var GamepadSample) =
  let lx = normAxis(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFTX))
  let ly = -normAxis(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFTY))
  let rx = normAxis(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTX))
  let ry = -normAxis(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTY))
  let rt = float32(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)) / 32767.0'f32
  let lt = float32(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER)) / 32767.0'f32
  if twinStick:
    res.leftCmd = ly
    res.rightCmd = ry
  else:
    let thr = clampF(ly + rt - lt, -1.0'f32, 1.0'f32)
    res.leftCmd = clampF(thr + lx * 0.95'f32, -1.0'f32, 1.0'f32)
    res.rightCmd = clampF(thr - lx * 0.95'f32, -1.0'f32, 1.0'f32)
    if rx * rx + ry * ry > 0.04'f32:
      aimWorld = v3(clampF(tankPos.x + rx * 14.0'f32, 2.0'f32, float32(GridW - 3)),
                    tankPos.y,
                    clampF(tankPos.z - ry * 14.0'f32, 2.0'f32, float32(GridD - 3)))

func hasActiveGamepadInput(s: GamepadSample): bool {.inline.} =
  abs(s.leftCmd) > 0.01'f32 or abs(s.rightCmd) > 0.01'f32 or
    s.fire or s.unflip or s.cycleCam or s.boost

proc sampleGamepad*(g: var GamepadHandle; aimWorld: var Vec3; tankPos: Vec3;
                    twinStick: bool): GamepadSample =
  result = default(GamepadSample)
  let pad = g.raw
  if pad == nil: return
  sampleGamepadDrive(pad, aimWorld, tankPos, twinStick, result)
  var fireDown, northDown, backDown = false
  readButtonEdges(pad, fireDown, northDown, backDown)
  result.fire = fireDown and not g.prevFire
  result.unflip = northDown and not g.prevNorth
  result.cycleCam = backDown and not g.prevBack
  result.boost = SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER)
  g.prevFire = fireDown; g.prevNorth = northDown; g.prevBack = backDown
  result.active = hasActiveGamepadInput(result)

proc triggerGamepadEvent(pad: ptr SDL_Gamepad; ev: AudioEvent; localSlot: int; localPos: Vec3) =
  case ev.kind
  of evCannonFire:
    if int(ev.sourceId) == localSlot:
      discard SDL_RumbleGamepad(pad, 26000'u16, 58000'u16, 120'u32)
  of evHeImpact:
    let d = Meters(float32(sqrt(float64(lenSq(ev.hitPos - localPos)))))
    if d < HapticMaxDist:
      let atten = clampF(1.0'f32 - toF32(d) / toF32(HapticMaxDist), 0.0'f32, 1.0'f32)
      let low = uint16(clampF(atten * atten * 62000.0'f32, 0.0'f32, 65535.0'f32))
      discard SDL_RumbleGamepad(pad, low, uint16(low div 3'u16), 220'u32)
  of evTrackSlip:
    if int(ev.sourceId) == localSlot and ev.slip > 0.25'f32:
      let low = uint16(clampF(ev.slip * 14000.0'f32, 0.0'f32, 22000.0'f32))
      discard SDL_RumbleGamepad(pad, low, 0'u16, 45'u32)

proc drainGamepadHaptics*(g: var GamepadHandle; q: AudioQueue;
                          localSlot: int; localPos: Vec3) =
  ## Rollback-safe haptic dispatcher using the same SimFrame watermark as audio_engine.nim.
  let pad = g.raw
  if pad == nil: return
  var newest = g.lastHapticFrame
  var anyNew = false
  for i in 0 ..< q.len:
    let ev = q.events[i]
    if (not g.hasHapticFrame) or (ev.frame > g.lastHapticFrame):
      triggerGamepadEvent(pad, ev, localSlot, localPos)
      if (not anyNew) or (ev.frame > newest):
        newest = ev.frame
        anyNew = true
  if anyNew:
    g.lastHapticFrame = newest
    g.hasHapticFrame = true
