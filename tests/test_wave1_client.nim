# Wave 1 Track C Regression Suite
# Verifies:
#   - #26: Reset audio & gamepad frame watermarks on match restart (actual stepSimTick rematch path)
#   - #30: Prevent ImGui-captured mouse motion from changing gameplay aim; preserve drag & release
#   - #39: Respect ImGui keyboard capture for held gameplay keys while preserving gamepad input
#   - #51: Gamepad button edge first-sample policy across disconnect & reconnect (SDL3 virtual pads)
#   - #61: Flush stale gamepad press edges at offline and networked gameplay phase boundaries
#   - #64: Do not reset match when rematch countdown fails (peer disconnect on tick 0 & mid-countdown)

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, engine/net/enet, engine/net/match_coro, engine/platform/sdl3_gpu, game/client/gamepad
import game/client/tank_client
when defined(audio):
  import game/client/audio_engine

const
  SdlHdr = "<SDL3/SDL.h>"

let
  SDL_JOYSTICK_TYPE_GAMEPAD {.importc, header: SdlHdr.}: uint16

type
  SDL_Joystick {.importc: "SDL_Joystick", header: SdlHdr, incompleteStruct.} = object
  RumbleCb = proc(userdata: nil pointer; low, high: uint16): bool {.cdecl.}
  SDL_VirtualJoystickDesc {.importc: "SDL_VirtualJoystickDesc", header: SdlHdr, bycopy.} = object
    version: uint32
    `type`: uint16
    naxes: uint16
    nbuttons: uint16
    button_mask: uint32
    axis_mask: uint32
    name: nil cstring
    userdata: nil pointer
    Rumble: nil RumbleCb

proc SDL_AttachVirtualJoystick(desc: ptr SDL_VirtualJoystickDesc): uint32 {.importc, header: SdlHdr.}
proc SDL_DetachVirtualJoystick(instance_id: uint32): bool {.importc, header: SdlHdr.}
proc SDL_OpenJoystick(instance_id: uint32): nil ptr SDL_Joystick {.importc, header: SdlHdr.}
proc SDL_CloseJoystick(joy: ptr SDL_Joystick) {.importc, header: SdlHdr.}
proc SDL_SetJoystickVirtualAxis(joy: ptr SDL_Joystick; axis: cint; value: int16): bool {.importc, header: SdlHdr.}
proc SDL_SetJoystickVirtualButton(joy: ptr SDL_Joystick; button: cint; down: bool): bool {.importc, header: SdlHdr.}
proc SDL_UpdateGamepads() {.importc, header: SdlHdr.}

proc testFail(msg: string) =
  echo "FAIL: ", msg
  quit(1)

proc check(cond: bool; msg: string) =
  if not cond:
    testFail(msg)

proc onVirtualRumble(userdata: nil pointer; low, high: uint16): bool {.cdecl.} =
  if userdata != nil and (low > 0'u16 or high > 0'u16):
    let p = cast[ptr int](userdata)
    p[] += 1
  result = true

proc attachVirtualPad(name: cstring; rumbleCounter: nil ptr int = nil): tuple[id: uint32, joy: ptr SDL_Joystick] =
  var desc = default(SDL_VirtualJoystickDesc)
  desc.version = uint32(sizeof(SDL_VirtualJoystickDesc))
  desc.`type` = SDL_JOYSTICK_TYPE_GAMEPAD
  desc.naxes = 6'u16
  desc.nbuttons = 15'u16
  desc.axis_mask = 0x3F'u32
  desc.button_mask = 0x7FFF'u32
  desc.name = name
  if rumbleCounter != nil:
    desc.userdata = cast[pointer](rumbleCounter)
    desc.Rumble = onVirtualRumble
  let id = SDL_AttachVirtualJoystick(addr desc)
  check(id != 0'u32, "SDL_AttachVirtualJoystick failed")
  let j = SDL_OpenJoystick(id)
  if j == nil:
    echo "FAIL: SDL_OpenJoystick failed"
    quit(1)
  discard SDL_SetJoystickVirtualAxis(j, SDL_GAMEPAD_AXIS_LEFT_TRIGGER, -32768'i16)
  discard SDL_SetJoystickVirtualAxis(j, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, -32768'i16)
  SDL_UpdateGamepads()
  result = (id, j)

proc makeGamepadEvent(evType, which: uint32): SDL_Event =
  result = default(SDL_Event)
  let ge = cast[ptr SDL_GamepadDeviceEvent](addr result)
  ge.`type` = evType
  ge.which = which

proc defaultTestCfg(): ClientConfig =
  ClientConfig(
    mode: cmVsAi, explicitMode: true, hostIp: "127.0.0.1", port: 17590'u16,
    roomCode: DefaultRoomCode, weightsPath: "", shaderDir: "build/shaders",
    modelPath: "", shotPath: "", shotOnPhase: "", recordPath: "",
    recordRepPath: "", playRepPath: "", inputDelay: 0,
    cdTicksOverride: 2, shotSteps: 10, maxFrames: 0, initCam: camChase,
    headless: false, localSlot: 0
  )

proc pushCannonAndImpact(q: var AudioQueue; fCannon, fImpact: int32; sid: uint8 = 0'u8) =
  q.len = 0
  q.events[0] = AudioEvent(kind: evCannonFire, sourceId: sid, frame: SimFrame(fCannon),
                           muzzlePos: v3(10.0'f32, 1.0'f32, 10.0'f32))
  q.events[1] = AudioEvent(kind: evHeImpact, sourceId: sid, frame: SimFrame(fImpact),
                           hitPos: v3(12.0'f32, 1.0'f32, 10.0'f32), energy: 0.9'f32)
  q.len = 2

# --- Test 1: Issue #26 (Reset audio & gamepad watermarks on match restart) ---

proc testIssue26MatchRestartWatermarks() =
  echo "[Test #26] Match restart resets audio & gamepad frame watermarks..."
  var rumbleCount = 0
  let vp = attachVirtualPad("Wave1TestPad26", addr rumbleCount)
  var pad = default(GamepadHandle)
  var evAdd = makeGamepadEvent(SDL_EVENT_GAMEPAD_ADDED, vp.id)
  onGamepadEvent(pad, addr evAdd)
  check(gamepadConnected(pad), "#26 virtual pad should be connected")

  var cfg = defaultTestCfg()
  var app = initClientApp(cfg)
  var sched = default(TickScheduler)
  var gpuSess = GpuDisabled()
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()

  var audioPtr: nil pointer = nil
  when defined(audio):
    var audio = initAudioEngine(headless = true)
    audioPtr = addr audio

  # Match 1: dispatch cannon @f=50 and impact @f=60
  var q = default(AudioQueue)
  pushCannonAndImpact(q, 50'i32, 60'i32)
  drainGamepadHaptics(pad, q, 0, v3(10.0'f32, 1.0'f32, 10.0'f32))
  check(rumbleCount == 2, "#26 match 1 should trigger 2 haptic rumbles")
  when defined(audio):
    drainAudioQueue(audio, q, 0, v3(10.0'f32, 2.0'f32, 10.0'f32),
                    v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))
    var ac, ai = 0'u32; var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    check(ac == 1'u32 and ai == 1'u32, "#26 match 1 audio stats should be (1, 1)")

  # Within-match deduplication before reset (same frames 50/60 must be suppressed)
  pushCannonAndImpact(q, 50'i32, 60'i32)
  drainGamepadHaptics(pad, q, 0, v3(10.0'f32, 1.0'f32, 10.0'f32))
  check(rumbleCount == 2, "#26 same-frame haptic dedup before reset failed")
  when defined(audio):
    drainAudioQueue(audio, q, 0, v3(10.0'f32, 2.0'f32, 10.0'f32),
                    v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))
    getAudioStats(audio, ac, ai, hasDev)
    check(ac == 1'u32 and ai == 1'u32, "#26 same-frame audio dedup before reset failed")

  # Drive ACTUAL match reset via stepSimTick -> pollFinishedRematch -> resetMatchWorld
  app.world.frame = 120'i32
  var session = NetSession(
    phase: npFinished, finWinner: 0'u8, finFrames: [120'i32, 0'i32],
    finOnline: false, finLocalPlayer: 0'u8, finHost: nil, finPeer: nil,
    finRematchReady: [false, false]
  )
  sendRematchSignal(session)
  stepSimTick(cfg, app, sched, session, gpuSess, pol, bot, audioPtr, addr pad)
  check(session.phase == npOffline, "#26 offline rematch should transition to npOffline")
  check(app.world.frame == 0'i32, "#26 rematch should reset world frame to 0")
  check(gamepadConnected(pad), "#26 gamepad handle must remain live across match reset")

  # Match 2: dispatch at LOWER frames (5 and 10) than Match 1 (50 and 60)
  pushCannonAndImpact(q, 5'i32, 10'i32)
  drainGamepadHaptics(pad, q, 0, v3(10.0'f32, 1.0'f32, 10.0'f32))
  check(rumbleCount == 4, "#26 match 2 lower-frame haptic events must dispatch after reset")
  when defined(audio):
    drainAudioQueue(audio, q, 0, v3(10.0'f32, 2.0'f32, 10.0'f32),
                    v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))
    getAudioStats(audio, ac, ai, hasDev)
    check(ac == 2'u32 and ai == 2'u32, "#26 match 2 lower-frame audio events must dispatch after reset")

  # Within-match deduplication after reset
  pushCannonAndImpact(q, 5'i32, 10'i32)
  drainGamepadHaptics(pad, q, 0, v3(10.0'f32, 1.0'f32, 10.0'f32))
  check(rumbleCount == 4, "#26 same-frame haptic dedup after reset failed")
  when defined(audio):
    drainAudioQueue(audio, q, 0, v3(10.0'f32, 2.0'f32, 10.0'f32),
                    v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))
    getAudioStats(audio, ac, ai, hasDev)
    check(ac == 2'u32 and ai == 2'u32, "#26 same-frame audio dedup after reset failed")

  # Safe reset with nil audio/gamepad and disconnected gamepad
  var emptyPad = default(GamepadHandle)
  resetMatchWorld(app, keepSoilParams = true, nil, nil)
  resetMatchWorld(app, keepSoilParams = true, nil, addr emptyPad)

  closeGamepad(pad)
  SDL_CloseJoystick(vp.joy)
  discard SDL_DetachVirtualJoystick(vp.id)
  freeClientApp(app)
  echo "  PASS [#26]"

# --- Test 2: Issue #51 (Gamepad button edges across disconnect/reconnect) ---

proc testIssue51GamepadReconnectEdges() =
  echo "[Test #51] Gamepad disconnect/reconnect first-sample edge policy..."
  let vpA = attachVirtualPad("Wave1PadA")
  var pad = default(GamepadHandle)
  var evAddA = makeGamepadEvent(SDL_EVENT_GAMEPAD_ADDED, vpA.id)
  onGamepadEvent(pad, addr evAddA)
  check(gamepadConnected(pad), "#51 Pad A should connect")

  var aim = v3(30.0'f32, 2.0'f32, 20.0'f32)
  let pos = v3(20.0'f32, 2.0'f32, 20.0'f32)

  # Hold axis + RB + NORTH + BACK on Pad A
  discard SDL_SetJoystickVirtualAxis(vpA.joy, SDL_GAMEPAD_AXIS_LEFTY, -32767'i16)
  discard SDL_SetJoystickVirtualButton(vpA.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, true)
  discard SDL_SetJoystickVirtualButton(vpA.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vpA.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()
  let s1 = sampleGamepad(pad, aim, pos, false)
  check(s1.fire and s1.unflip and s1.cycleCam and s1.leftCmd > 0.9'f32,
        "#51 Pad A fresh presses and axis should register")
  let s2 = sampleGamepad(pad, aim, pos, false)
  check((not s2.fire) and (not s2.unflip) and (not s2.cycleCam),
        "#51 Pad A held buttons should not repeat edges")

  # Disconnect Pad A while axis & buttons are active
  var evRemA = makeGamepadEvent(SDL_EVENT_GAMEPAD_REMOVED, vpA.id)
  onGamepadEvent(pad, addr evRemA)
  check(not gamepadConnected(pad), "#51 Pad A should disconnect")
  let sDisc = sampleGamepad(pad, aim, pos, false)
  check((not sDisc.active) and sDisc.leftCmd == 0.0'f32 and sDisc.rightCmd == 0.0'f32 and
        (not sDisc.fire) and (not sDisc.unflip) and (not sDisc.cycleCam),
        "#51 disconnected pad must yield neutral contribution")
  SDL_CloseJoystick(vpA.joy)
  discard SDL_DetachVirtualJoystick(vpA.id)

  # Reconnect Pad B with RB, NORTH, BACK, and RT ALREADY HELD before attach
  let vpB = attachVirtualPad("Wave1PadB")
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, true)
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  discard SDL_SetJoystickVirtualAxis(vpB.joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767'i16)
  SDL_UpdateGamepads()
  var evAddB = makeGamepadEvent(SDL_EVENT_GAMEPAD_ADDED, vpB.id)
  onGamepadEvent(pad, addr evAddB)
  check(gamepadConnected(pad), "#51 Pad B should connect")

  # First sample on Pad B: held controls MUST be suppressed
  let sB0 = sampleGamepad(pad, aim, pos, false)
  check((not sB0.fire) and (not sB0.unflip) and (not sB0.cycleCam),
        "#51 held controls on newly connected Pad B must be suppressed on first sample")

  # Release all on Pad B, then press fresh -> exactly one edge each
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, false)
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_NORTH, false)
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_BACK, false)
  discard SDL_SetJoystickVirtualAxis(vpB.joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, -32768'i16)
  SDL_UpdateGamepads()
  discard sampleGamepad(pad, aim, pos, false)

  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, true)
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vpB.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()
  let sB1 = sampleGamepad(pad, aim, pos, false)
  check(sB1.fire and sB1.unflip and sB1.cycleCam,
        "#51 release + fresh press on Pad B must produce one edge each")

  # Disconnect Pad B while buttons are STILL HELD, then attach Pad C with buttons released
  var evRemB = makeGamepadEvent(SDL_EVENT_GAMEPAD_REMOVED, vpB.id)
  onGamepadEvent(pad, addr evRemB)
  SDL_CloseJoystick(vpB.joy)
  discard SDL_DetachVirtualJoystick(vpB.id)

  let vpC = attachVirtualPad("Wave1PadC")
  var evAddC = makeGamepadEvent(SDL_EVENT_GAMEPAD_ADDED, vpC.id)
  onGamepadEvent(pad, addr evAddC)
  # Press immediately on Pad C without a dummy release -> stale Pad B state must NOT block
  discard SDL_SetJoystickVirtualAxis(vpC.joy, SDL_GAMEPAD_AXIS_LEFTY, -32767'i16)
  discard SDL_SetJoystickVirtualButton(vpC.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, true)
  discard SDL_SetJoystickVirtualButton(vpC.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vpC.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()
  let sC1 = sampleGamepad(pad, aim, pos, false)
  check(sC1.fire and sC1.unflip and sC1.cycleCam and sC1.leftCmd > 0.9'f32,
        "#51 stale Pad B held state must not suppress fresh presses on Pad C")

  closeGamepad(pad)
  SDL_CloseJoystick(vpC.joy)
  discard SDL_DetachVirtualJoystick(vpC.id)
  echo "  PASS [#51]"

# --- ENet loopback helper for #61 (online transition) and #64 (rematch) -----

type
  LoopbackPair = object
    host: ptr ENetHost
    hostPeer: ptr ENetPeer
    client: ptr ENetHost
    clientPeer: ptr ENetPeer

proc connectLoopbackPair(port: uint16): LoopbackPair =
  check(enet_initialize() == 0, "enet_initialize (host) failed")
  check(enet_initialize() == 0, "enet_initialize (client) failed")
  var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: port)
  let h = enet_host_create(addr bindAddr, 2'u, 2'u, 0'u32, 0'u32)
  if h == nil:
    echo "FAIL: enet_host_create (host) failed"
    quit(1)
  let c = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if c == nil:
    echo "FAIL: enet_host_create (client) failed"
    quit(1)
  var dst = default(ENetAddress)
  var ip = "127.0.0.1"
  discard enet_address_set_host(addr dst, toCString(ip))
  dst.port = port
  let cp = enet_host_connect(c, addr dst, 2'u, computeRoomToken(DefaultRoomCode))
  if cp == nil:
    echo "FAIL: enet_host_connect failed"
    quit(1)

  var hp: nil ptr ENetPeer = nil
  var cConn = false
  for _ in 0 ..< 200:
    var ev = default(ENetEvent)
    while enet_host_service(h, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        hp = ev.peer
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        let pkt = ev.packet
        if pkt != nil: enet_packet_destroy(pkt)
    while enet_host_service(c, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        cConn = true
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        let pkt = ev.packet
        if pkt != nil: enet_packet_destroy(pkt)
    if hp != nil and cConn: break
  let hpFinal = hp
  if hpFinal == nil or not cConn:
    echo "FAIL: loopback ENet handshake failed"
    quit(1)
  result = LoopbackPair(host: h, hostPeer: hpFinal, client: c, clientPeer: cp)

# --- Test 3: Issue #61 (Flush stale gamepad edges at gameplay phase entry) --

proc testIssue61PhaseBoundaryFlush() =
  echo "[Test #61] Flush stale gamepad edges at offline & online phase boundaries..."
  let vp = attachVirtualPad("Wave1Pad61")
  var pad = default(GamepadHandle)
  var evAdd = makeGamepadEvent(SDL_EVENT_GAMEPAD_ADDED, vp.id)
  onGamepadEvent(pad, addr evAdd)

  var cfg = defaultTestCfg()
  var app = initClientApp(cfg)
  var sched = default(TickScheduler)
  var gpuSess = GpuDisabled()
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()

  # Subtest 61a: Offline transition npMenu -> npOffline with RB, NORTH, BACK held
  var sess = NetSession(phase: npMenu)
  stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, addr pad)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, true)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()

  sess = NetSession(phase: npOffline)
  stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, addr pad)
  let firstOff = app.localInps[0]
  check((firstOff.flags and 1'u8) == 0'u8, "#61 offline entry suppressed held fire")
  check((firstOff.flags and 2'u8) == 0'u8, "#61 offline entry suppressed held unflip")
  check(app.camMode == camChase, "#61 offline entry suppressed held cycleCam")

  # Release and press fresh during gameplay -> exactly one edge each
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, false)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, false)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, false)
  SDL_UpdateGamepads()
  stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, addr pad)

  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, true)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()
  stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, addr pad)
  let freshOff = app.localInps[2]
  check((freshOff.flags and 1'u8) != 0'u8, "#61 fresh fire after offline entry")
  check((freshOff.flags and 2'u8) != 0'u8, "#61 fresh unflip after offline entry")
  check(app.camMode == camGunner, "#61 fresh cycleCam after offline entry")

  # Subtest 61b: Networked transition npCountdown -> npActive with RT/NORTH/BACK held
  let lp = connectLoopbackPair(17591'u16)
  var netApp = initClientApp(cfg)
  var netSched = default(TickScheduler)
  var netSess = NetSession(phase: npMenu)
  netSched.pending = delay(runCountdown(addr netSched, addr netSess, lp.host, lp.hostPeer, 0'u8, 1'i32, 2'i32))
  stepScheduler(netSched)
  check(netSess.phase == npCountdown, "#61 should enter npCountdown")

  # Release buttons, step 1 countdown tick, then hold RT + NORTH + BACK through countdown end
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, false)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, false)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, false)
  discard SDL_SetJoystickVirtualAxis(vp.joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767'i16)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()

  for _ in 0 ..< 5:
    stepSimTick(cfg, netApp, netSched, netSess, gpuSess, pol, bot, nil, addr pad)
    if netSess.phase == npActive: break
  check(netSess.phase == npActive, "#61 countdown should reach npActive")
  let firstNet = netApp.localInps[0]
  check((firstNet.flags and 1'u8) == 0'u8, "#61 countdown->active suppressed held RT fire")
  check((firstNet.flags and 2'u8) == 0'u8, "#61 countdown->active suppressed held unflip")
  check(netApp.camMode == camChase, "#61 countdown->active suppressed held cycleCam")

  # Release and press fresh in npActive -> exactly one edge each
  discard SDL_SetJoystickVirtualAxis(vp.joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, -32768'i16)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, false)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, false)
  SDL_UpdateGamepads()
  stepSimTick(cfg, netApp, netSched, netSess, gpuSess, pol, bot, nil, addr pad)

  discard SDL_SetJoystickVirtualAxis(vp.joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767'i16)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_NORTH, true)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_BACK, true)
  SDL_UpdateGamepads()
  stepSimTick(cfg, netApp, netSched, netSess, gpuSess, pol, bot, nil, addr pad)
  let freshNet = netApp.localInps[2]
  check((freshNet.flags and 1'u8) != 0'u8, "#61 fresh RT fire in npActive")
  check((freshNet.flags and 2'u8) != 0'u8, "#61 fresh unflip in npActive")
  check(netApp.camMode == camGunner, "#61 fresh cycleCam in npActive")

  shutdownSession(netSess)
  enet_host_destroy(lp.client)
  enet_deinitialize()
  freeClientApp(netApp)
  closeGamepad(pad)
  SDL_CloseJoystick(vp.joy)
  discard SDL_DetachVirtualJoystick(vp.id)
  freeClientApp(app)
  echo "  PASS [#61]"

# --- Test 4: Issue #64 (No rematch reset when rematch countdown fails) ------

proc testIssue64RematchCountdownFailure() =
  echo "[Test #64] Initial & rematch countdown disconnect abort vs successful rematch..."
  var cfg = defaultTestCfg()
  cfg.headless = true
  cfg.cdTicksOverride = 8
  var gpuSess = GpuDisabled()
  let pol = default(PpoPolicy)
  let bot = initScriptedBot()

  # 64a: Initial countdown disconnect -> npTimedOut, single host destroy
  block:
    let lp = connectLoopbackPair(17592'u16)
    var app = initClientApp(cfg)
    var sched = default(TickScheduler)
    var sess = NetSession(phase: npMenu)
    sched.pending = delay(runCountdown(addr sched, addr sess, lp.host, lp.hostPeer, 0'u8, 2'i32, 8'i32))
    stepScheduler(sched)
    check(sess.phase == npCountdown, "#64a should be in npCountdown")
    enet_peer_disconnect(lp.clientPeer, 0'u32)
    enet_host_flush(lp.client)
    for _ in 0 ..< 50:
      var ev = default(ENetEvent)
      discard enet_host_service(lp.client, addr ev, 2'u32)
      stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, nil)
      if sess.phase == npTimedOut: break
    check(sess.phase == npTimedOut and not app.running, "#64a initial countdown disconnect must end in npTimedOut")
    shutdownSession(sess) # Must be safe (host already destroyed once by runCountdown)
    enet_host_destroy(lp.client); enet_deinitialize()
    freeClientApp(app)

  # 64b: Rematch countdown peer disconnect mid-countdown -> NO resetMatchWorld!
  block:
    let lp = connectLoopbackPair(17593'u16)
    var app = initClientApp(cfg)
    app.world.frame = 77'i32
    var sched = default(TickScheduler)
    var sess = NetSession(
      phase: npFinished, finWinner: 0'u8, finFrames: [77'i32, 0'i32],
      finOnline: true, finLocalPlayer: 0'u8, finHost: lp.host, finPeer: lp.hostPeer,
      finRematchReady: [true, false]
    )
    var cSess = NetSession(
      phase: npFinished, finWinner: 0'u8, finFrames: [77'i32, 0'i32],
      finOnline: true, finLocalPlayer: 1'u8, finHost: lp.client, finPeer: lp.clientPeer,
      finRematchReady: [false, false]
    )
    sendRematchSignal(cSess)
    for _ in 0 ..< 30:
      var ev = default(ENetEvent)
      discard enet_host_service(lp.client, addr ev, 2'u32)
      stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, nil)
      if sess.phase == npCountdown: break
    check(sess.phase == npCountdown, "#64b rematch should enter npCountdown")
    check(app.world.frame == 77'i32, "#64b world must NOT reset while rematch countdown is in progress")

    # Inject peer disconnect during rematch countdown
    enet_peer_disconnect(lp.clientPeer, 0'u32)
    enet_host_flush(lp.client)
    for _ in 0 ..< 50:
      var ev = default(ENetEvent)
      discard enet_host_service(lp.client, addr ev, 2'u32)
      stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, nil)
      if sess.phase == npTimedOut: break
    check(sess.phase == npTimedOut and not app.running, "#64b failed rematch countdown must end in npTimedOut")
    check(app.world.frame == 77'i32, "#64b failed rematch countdown must NOT trigger resetMatchWorld")
    shutdownSession(sess)
    enet_host_destroy(lp.client); enet_deinitialize()
    freeClientApp(app)

  # 64c: Rematch disconnect queued immediately when pollFinishedRematch starts countdown
  block:
    let lp = connectLoopbackPair(17594'u16)
    var app = initClientApp(cfg)
    app.world.frame = 88'i32
    var sched = default(TickScheduler)
    var sess = NetSession(
      phase: npFinished, finWinner: 0'u8, finFrames: [88'i32, 0'i32],
      finOnline: true, finLocalPlayer: 0'u8, finHost: lp.host, finPeer: lp.hostPeer,
      finRematchReady: [true, true]
    )
    enet_peer_disconnect(lp.clientPeer, 0'u32)
    enet_host_flush(lp.client)
    SDL_Delay(15'u32)
    stepSimTick(cfg, app, sched, sess, gpuSess, pol, bot, nil, nil)
    check(sess.phase == npTimedOut and not app.running, "#64c immediate disconnect must end in npTimedOut")
    check(app.world.frame == 88'i32, "#64c immediate disconnect must NOT reset world")
    shutdownSession(sess)
    enet_host_destroy(lp.client); enet_deinitialize()
    freeClientApp(app)

  # 64d: Successful online rematch countdown -> resets to frame 0 and enters npActive
  block:
    let lp = connectLoopbackPair(17595'u16)
    var cfgFast = cfg
    cfgFast.cdTicksOverride = 2
    var appH = initClientApp(cfgFast)
    appH.world.frame = 99'i32
    var schedH = default(TickScheduler)
    var sessH = NetSession(
      phase: npFinished, finWinner: 0'u8, finFrames: [99'i32, 0'i32],
      finOnline: true, finLocalPlayer: 0'u8, finHost: lp.host, finPeer: lp.hostPeer,
      finRematchReady: [false, false]
    )
    var sessC = NetSession(
      phase: npFinished, finWinner: 0'u8, finFrames: [99'i32, 0'i32],
      finOnline: true, finLocalPlayer: 1'u8, finHost: lp.client, finPeer: lp.clientPeer,
      finRematchReady: [false, false]
    )
    sendRematchSignal(sessH)
    sendRematchSignal(sessC)
    for _ in 0 ..< 40:
      var ev = default(ENetEvent)
      while enet_host_service(lp.client, addr ev, 2'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
          let pkt = ev.packet
          if pkt != nil: enet_packet_destroy(pkt)
      stepSimTick(cfgFast, appH, schedH, sessH, gpuSess, pol, bot, nil, nil)
      if sessH.phase == npActive: break
    check(sessH.phase == npActive, "#64d successful rematch countdown must enter npActive")
    check(appH.world.frame == 1'i32, "#64d successful rematch must reset to frame 0 then step tick 0 -> 1")
    shutdownSession(sessH)
    enet_host_destroy(lp.client); enet_deinitialize()
    freeClientApp(appH)

  echo "  PASS [#64]"

# --- Test 5: Issue #30 (ImGui-captured mouse motion vs gameplay aim/drag) ---

proc testIssue30MouseCaptureAndDrag() =
  echo "[Test #30] ImGui-captured mouse motion gating and drag-across-UI release..."
  var cfg = defaultTestCfg()
  var app = initClientApp(cfg)
  let eye = v3(32.0'f32, 24.0'f32, 46.0'f32)
  let ctr = v3(32.0'f32, 1.0'f32, 24.0'f32)
  app.lastVp = mat4Mul(mat4PerspZO(Radians(0.78'f32), 1280.0'f32 / 720.0'f32, 0.3'f32, 220.0'f32),
                       mat4LookAt(eye, ctr, v3(0.0'f32, 1.0'f32, 0.0'f32)))
  let initAim = v3(5.0'f32, 0.0'f32, 5.0'f32)
  app.aimWorld = initAim

  var mm = SDL_MouseMotionEvent(`type`: SDL_EVENT_MOUSE_MOTION, x: 640.0'f32, y: 360.0'f32, xrel: 25.0'f32, yrel: -12.0'f32)
  let initYaw = app.orbitYawOff
  let initPitch = app.tuning.orbitPitch

  # 1. Hovering/moving over ImGui (uiMouse=true, dragging=false) must NOT change aimWorld or camera
  handleMouseMotion(addr mm, app, 1280'u32, 720'u32, uiMouse = true)
  check(app.aimWorld.x == initAim.x and app.aimWorld.z == initAim.z,
        "#30 uiMouse=true motion must not change aimWorld")
  check(app.orbitYawOff == initYaw and app.tuning.orbitPitch == initPitch,
        "#30 uiMouse=true motion must not change camera")

  # 2. Clicking RMB inside ImGui (uiMouse=true) must NOT start dragging
  var evDown = default(SDL_Event)
  let mbDown = cast[ptr SDL_MouseButtonEvent](addr evDown)
  mbDown.`type` = SDL_EVENT_MOUSE_BUTTON_DOWN
  mbDown.button = SDL_BUTTON_RIGHT
  handleMouseButtonOrWheel(addr evDown, app, uiMouse = true)
  check(not app.dragging, "#30 RMB down while uiMouse=true must not start drag")

  # 3. Motion outside ImGui (uiMouse=false) MUST update aimWorld via raycastSoil
  handleMouseMotion(addr mm, app, 1280'u32, 720'u32, uiMouse = false)
  check(abs(app.aimWorld.x - initAim.x) > 1.0'f32 or abs(app.aimWorld.z - initAim.z) > 1.0'f32,
        "#30 uiMouse=false motion must update aimWorld via raycastSoil")
  let aimedPos = app.aimWorld

  # 4. Deliberate camera drag starting outside UI -> crossing over UI -> releasing over UI
  handleMouseButtonOrWheel(addr evDown, app, uiMouse = false)
  check(app.dragging, "#30 RMB down outside UI should start drag")
  handleMouseMotion(addr mm, app, 1280'u32, 720'u32, uiMouse = true)
  check(app.orbitYawOff != initYaw, "#30 active camera drag should continue across UI boundary")
  let draggedYaw = app.orbitYawOff

  var evUp = default(SDL_Event)
  let mbUp = cast[ptr SDL_MouseButtonEvent](addr evUp)
  mbUp.`type` = SDL_EVENT_MOUSE_BUTTON_UP
  mbUp.button = SDL_BUTTON_RIGHT
  handleMouseButtonOrWheel(addr evUp, app, uiMouse = true)
  check(not app.dragging, "#30 RMB release over UI must clear dragging (never stuck)")

  # Subsequent motion over UI must leave both camera and aimWorld unchanged
  handleMouseMotion(addr mm, app, 1280'u32, 720'u32, uiMouse = true)
  check(app.orbitYawOff == draggedYaw and app.aimWorld.x == aimedPos.x and app.aimWorld.z == aimedPos.z,
        "#30 post-release motion over UI must not change camera or aimWorld")

  freeClientApp(app)
  echo "  PASS [#30]"

# --- Test 6: Issue #39 (ImGui keyboard capture for held keys + gamepad) -----

proc testIssue39KeyboardCapturePolicy() =
  echo "[Test #39] ImGui keyboard capture gates held keys while preserving gamepad..."
  let vp = attachVirtualPad("Wave1Pad39")
  var pad = default(GamepadHandle)
  var evAdd = makeGamepadEvent(SDL_EVENT_GAMEPAD_ADDED, vp.id)
  onGamepadEvent(pad, addr evAdd)

  var cfg = defaultTestCfg()
  var app = initClientApp(cfg)
  var ks = default(array[512, bool])
  let ksPtr = cast[ptr UncheckedArray[bool]](addr ks[0])

  # Hold W + D + LSHIFT
  ks[SDL_SCANCODE_W] = true
  ks[SDL_SCANCODE_D] = true
  ks[SDL_SCANCODE_LSHIFT] = true

  # Uncaptured: keyboard drives and boosts
  let inpFree = sampleHumanInput(app, 0, nil, ksPtr, uiKb = false)
  check(inpFree.lCmdQ > 0'i16 and (inpFree.flags and 4'u8) != 0'u8,
        "#39 uncaptured keyboard should drive and boost")

  # Capture acquired while keys held: keyboard input yields neutral
  let inpCap = sampleHumanInput(app, 0, nil, ksPtr, uiKb = true)
  check(inpCap.lCmdQ == 0'i16 and inpCap.rCmdQ == 0'i16 and (inpCap.flags and 4'u8) == 0'u8,
        "#39 uiKb=true must gate held W/D/Shift to neutral")

  # Keyboard Space (brake) + S held while uiKb=true MUST NOT interfere with gamepad drive/boost
  ks[SDL_SCANCODE_SPACE] = true
  ks[SDL_SCANCODE_S] = true
  discard SDL_SetJoystickVirtualAxis(vp.joy, SDL_GAMEPAD_AXIS_LEFTY, -32767'i16)
  discard SDL_SetJoystickVirtualButton(vp.joy, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, true)
  SDL_UpdateGamepads()
  let inpPad = sampleHumanInput(app, 0, addr pad, ksPtr, uiKb = true)
  check(inpPad.lCmdQ > 800'i16 and inpPad.rCmdQ > 800'i16 and (inpPad.flags and 4'u8) != 0'u8,
        "#39 gamepad drive & boost must remain active while uiKb=true (even if Space/S held)")

  # Capture released while W still held -> keyboard resumes per held-key policy
  ks[SDL_SCANCODE_SPACE] = false
  ks[SDL_SCANCODE_S] = false
  ks[SDL_SCANCODE_D] = false
  ks[SDL_SCANCODE_LSHIFT] = false
  let inpResume = sampleHumanInput(app, 0, nil, ksPtr, uiKb = false)
  check(inpResume.lCmdQ > 800'i16 and inpResume.rCmdQ > 800'i16,
        "#39 releasing capture with W held should resume keyboard throttle")

  # Release W -> neutral
  ks[SDL_SCANCODE_W] = false
  let inpIdle = sampleHumanInput(app, 0, nil, ksPtr, uiKb = false)
  check(inpIdle.lCmdQ == 0'i16 and inpIdle.rCmdQ == 0'i16,
        "#39 releasing W should return neutral throttle")

  closeGamepad(pad)
  SDL_CloseJoystick(vp.joy)
  discard SDL_DetachVirtualJoystick(vp.id)
  freeClientApp(app)
  echo "  PASS [#39]"

proc main() =
  check(SDL_Init(SDL_INIT_GAMEPAD), "SDL_Init(SDL_INIT_GAMEPAD) failed")
  testIssue26MatchRestartWatermarks()
  testIssue51GamepadReconnectEdges()
  testIssue61PhaseBoundaryFlush()
  testIssue64RematchCountdownFailure()
  testIssue30MouseCaptureAndDrag()
  testIssue39KeyboardCapturePolicy()
  SDL_Quit()
  echo "ALL WAVE 1 TRACK C CLIENT REGRESSION TESTS PASSED!"

main()
