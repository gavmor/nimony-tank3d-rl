# Wave 2 Batch 2 Track B Regression & Capacity Suite — Issues #38 & #78
# Verifies:
#   #38: Rollback reconciliation of pending undrained presentation events across
#        AudioEngine, VfxSystem, and GamepadHandle:
#        - 2 simulation ticks before 1 drain with forced rollback between ticks:
#          unchanged cannon & impact each dispatch exactly once across audio, VFX, haptics.
#        - Pending predicted cannon/impact invalidated before drain -> 0 phantom dispatches.
#        - Newly discovered rollback event:
#          * newer than all prior watermarks -> dispatches once across audio, VFX, haptics.
#          * older than rendered/track-slip or other tank's watermark, but newer than
#            own (kind, sourceId) watermark -> dispatches once across audio, VFX, haptics.
#          * older than or equal to own (kind, sourceId) already-dispatched watermark ->
#            suppressed consistently across audio, VFX, haptics.
#        - Legitimate distinct same-frame events (2-tank fire, 2 same-owner impacts)
#          survive rollback & dispatch observably across all 3 consumers.
#        - Partial rollback preserves earlier pending frames; failed rollback leaves queue intact.
#        - Bit-exact ClientWorld FNV-1a64 hash parity with clean reference run & zero mutation on drain.
#   #78: AudioQueue capacity boundary, explicit drop-newest overflow counter (`dropped*`),
#        memory-guard safety, saturating counter, end-to-end undrained overflow, and
#        empirical multi-tick / rollback-burst occupancy measurements.

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, training/ppo_policy, engine/platform/sdl3_gpu, game/client/gamepad, game/client/vfx, game/client/audio_engine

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

  RumbleLog = object
    total: int
    impulse: int

  GuardedAudioQueue = object
    preGuard: uint64
    q: AudioQueue
    postGuard: uint64

proc SDL_AttachVirtualJoystick(desc: ptr SDL_VirtualJoystickDesc): uint32 {.importc, header: SdlHdr.}
proc SDL_DetachVirtualJoystick(instance_id: uint32): bool {.importc, header: SdlHdr.}
proc SDL_OpenJoystick(instance_id: uint32): nil ptr SDL_Joystick {.importc, header: SdlHdr.}
proc SDL_CloseJoystick(joy: ptr SDL_Joystick) {.importc, header: SdlHdr.}
proc SDL_UpdateGamepads() {.importc, header: SdlHdr.}

proc testFail(msg: string) =
  echo "FAIL: ", msg
  quit(1)

proc check(cond: bool; msg: string) =
  if not cond:
    testFail(msg)

proc onVirtualRumble(userdata: nil pointer; low, high: uint16): bool {.cdecl.} =
  if userdata != nil and (low > 0'u16 or high > 0'u16):
    let p = cast[ptr RumbleLog](userdata)
    p.total += 1
    if high > 0'u16:
      p.impulse += 1
  result = true

proc attachVirtualPad(name: cstring; rumbleLog: ptr RumbleLog): tuple[id: uint32, joy: ptr SDL_Joystick] =
  var desc = default(SDL_VirtualJoystickDesc)
  desc.version = uint32(sizeof(SDL_VirtualJoystickDesc))
  desc.`type` = SDL_JOYSTICK_TYPE_GAMEPAD
  desc.naxes = 6'u16
  desc.nbuttons = 15'u16
  desc.axis_mask = 0x3F'u32
  desc.button_mask = 0x7FFF'u32
  desc.name = name
  desc.userdata = cast[pointer](rumbleLog)
  desc.Rumble = onVirtualRumble
  let id = SDL_AttachVirtualJoystick(addr desc)
  check(id != 0'u32, "SDL_AttachVirtualJoystick failed")
  let j = SDL_OpenJoystick(id)
  if j == nil:
    echo "FAIL: SDL_OpenJoystick failed"
    quit(1)
  SDL_UpdateGamepads()
  result = (id, j)

proc openVirtualGamepad(name: cstring; rumbleLog: ptr RumbleLog): tuple[pad: GamepadHandle, id: uint32, joy: ptr SDL_Joystick] =
  let vp = attachVirtualPad(name, rumbleLog)
  var pad = default(GamepadHandle)
  var evAdd = default(SDL_Event)
  let ge = cast[ptr SDL_GamepadDeviceEvent](addr evAdd)
  ge.`type` = SDL_EVENT_GAMEPAD_ADDED
  ge.which = vp.id
  onGamepadEvent(pad, addr evAdd)
  check(gamepadConnected(pad), "virtual gamepad should connect")
  result = (pad, vp.id, vp.joy)

proc closeVirtualGamepad(pad: var GamepadHandle; id: uint32; joy: ptr SDL_Joystick) =
  closeGamepad(pad)
  SDL_CloseJoystick(joy)
  discard SDL_DetachVirtualJoystick(id)

proc countMuzzleFlashParticles(v: VfxSystem): int =
  ## Each `spawnMuzzleBurst` emits 4 flash particles (`emissive == 1.0`, `maxLife == 0.16`).
  result = 0
  for i in 0 ..< MaxParticles:
    let p = v.particles[i]
    if p.active and p.emissive > 0.9'f32 and p.maxLife < 0.20'f32:
      result += 1

proc countImpactFireParticles(v: VfxSystem): int =
  ## Each `spawnImpactBurst` emits 10 fire particles (`emissive == 1.0`, `maxLife >= 0.30`).
  result = 0
  for i in 0 ..< MaxParticles:
    let p = v.particles[i]
    if p.active and p.emissive > 0.9'f32 and p.maxLife >= 0.30'f32:
      result += 1

proc countQueueKind(q: AudioQueue; kind: AudioKind; sidFilter: int = -1): int =
  result = 0
  for i in 0 ..< int(q.len):
    if q.events[i].kind == kind:
      if sidFilter < 0 or int(q.events[i].sourceId) == sidFilter:
        result += 1

proc drainAll(vfxSys: var VfxSystem; pad: var GamepadHandle; audio: var AudioEngine;
              q: var AudioQueue; w: ClientWorld; localSlot: int = 0) =
  ingestVfxQueue(vfxSys, q, w.tanks)
  drainGamepadHaptics(pad, q, localSlot, w.tanks[localSlot].pos)
  drainAudioQueue(audio, q, localSlot, w.tanks[localSlot].pos,
                  v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))

proc placeShellAboveSoil(w: var ClientWorld; sIdx: int; owner: uint8; wx, wz: float32) =
  var gh, gs, gr = 0.0'f32
  sampleSoilObs(w.grid, wx, wz, gh, gs, gr)
  w.shells[sIdx].pos = v3(wx, gh + 0.25'f32, wz)
  w.shells[sIdx].vel = v3(0.0'f32, -12.0'f32, 0.0'f32)
  w.shells[sIdx].life = 20'i32
  w.shells[sIdx].active = 1'u8
  w.shells[sIdx].owner = owner

proc stepAndRecord(w: var ClientWorld; ring: var array[RingSize, ClientWorld];
                   loc, rem: var array[64, NetInput]; i0, i1: NetInput;
                   q: var AudioQueue) =
  let f = int(w.frame)
  copyWorld(ring[f and RingMask], w)
  loc[f] = i0
  rem[f] = i1
  stepClientWorld(w, i0, i1, q, isResim = false)

# --- Test 1: #38 Two ticks before one drain with forced rollback (unchanged event) ---

proc test38TwoTicksRollbackUnchanged() =
  echo "[Test 1] #38: Two ticks before one drain + forced rollback (unchanged cannon & impact)..."
  let idle = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fire0 = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
  let turn1 = packInput(0.6'f32, -0.6'f32, Radians(0.2'f32), false, false, false)

  # 1a: Unchanged cannon shot by local tank 0 on frame 10 while remote tank 1 input corrects
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad1a", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    for _ in 0 ..< 10:
      stepAndRecord(w, ring, loc, rem, idle, idle, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)
    check(countMuzzleFlashParticles(vfxSys) == 0 and rlog.impulse == 0,
          "#38 1a baseline before frame 10 must have 0 bursts and 0 rumbles")

    # Tick 1 (frame 10): tank 0 fires, tank 1 predicted idle -> DO NOT DRAIN
    stepAndRecord(w, ring, loc, rem, fire0, idle, q)
    check(countQueueKind(q, evCannonFire, 0) == 1, "#38 1a tick 1 should queue 1 cannon event")

    # Forced rollback between ticks: remote tank 1 actually turned on frame 10
    rem[10] = turn1
    var rbCnt, rbMax = 0
    let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, 10'i32, q, rbCnt, rbMax)
    check(didRb and rbCnt == 1 and rbMax == 1, "#38 1a rollback to frame 10 must succeed")
    check(countQueueKind(q, evCannonFire, 0) == 1, "#38 1a rollback must keep exactly 1 cannon event")

    # Tick 2 (frame 11) before single presentation drain
    stepAndRecord(w, ring, loc, rem, idle, turn1, q)
    let hashBeforeDrain = hashWorldFnv1a(w)
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

    var ac, ai = 0'u32; var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    check(countMuzzleFlashParticles(vfxSys) == 4, "#38 1a unchanged shot must spawn exactly 1 muzzle burst (4 flash particles)")
    check(rlog.impulse == 1, "#38 1a unchanged shot must trigger exactly 1 haptic dispatch")
    check(ac == 1'u32 and ai == 0'u32, "#38 1a unchanged shot must play audio once")
    check(hashWorldFnv1a(w) == hashBeforeDrain, "#38 1a drain must not mutate ClientWorld")

    # Verify bit-exact world hash against clean reference simulation with true inputs
    var wRef = default(ClientWorld)
    initClientWorld(wRef, 0'i32)
    var qRef = default(AudioQueue)
    for f in 0 ..< 12:
      qRef.len = 0
      stepClientWorld(wRef, loc[f], rem[f], qRef, isResim = false)
    check(hashWorldFnv1a(w) == hashWorldFnv1a(wRef), "#38 1a rollback hash must match clean reference")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  # 1b: Unchanged HE impact on frame 10 while remote tank 1 input corrects before drain
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad1b", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    for _ in 0 ..< 10:
      stepAndRecord(w, ring, loc, rem, idle, idle, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)

    # Seed shell about to impact near tank 0 on frame 10
    placeShellAboveSoil(w, 0, 0'u8, w.tanks[0].pos.x + 5.0'f32, w.tanks[0].pos.z)
    stepAndRecord(w, ring, loc, rem, idle, idle, q)
    check(countQueueKind(q, evHeImpact, 0) == 1, "#38 1b tick 1 should queue 1 impact event")

    rem[10] = turn1
    var rbCnt, rbMax = 0
    let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, 10'i32, q, rbCnt, rbMax)
    check(didRb and countQueueKind(q, evHeImpact, 0) == 1, "#38 1b rollback must reconcile to 1 impact")
    stepAndRecord(w, ring, loc, rem, idle, turn1, q)
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

    var ac, ai = 0'u32; var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    check(countImpactFireParticles(vfxSys) == 10, "#38 1b unchanged impact must spawn exactly 1 impact burst (10 fire particles)")
    check(rlog.impulse == 1, "#38 1b unchanged impact must trigger exactly 1 haptic dispatch")
    check(ac == 0'u32 and ai == 1'u32, "#38 1b unchanged impact must play audio once")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  echo "  PASS [Test 1]"

# --- Test 2: #38 Pending predicted cannon & impact invalidated before drain ---

proc test38InvalidatedPendingBeforeDrain() =
  echo "[Test 2] #38: Pending predicted cannon & impact invalidated before drain -> 0 phantom effects..."
  let idle = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fire = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
  let aimAtT0 = packInput(0.0'f32, 0.0'f32, Radians(1.57'f32), true, false, false)

  # 2a: Predicted remote cannon fire on frame 10 canceled before drain
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad2a", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    for _ in 0 ..< 10:
      stepAndRecord(w, ring, loc, rem, idle, idle, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)

    # Tick 1 (frame 10): predict remote tank 1 fires -> DO NOT DRAIN
    stepAndRecord(w, ring, loc, rem, idle, fire, q)
    check(countQueueKind(q, evCannonFire, 1) == 1, "#38 2a predicted shot should be pending in audioQ")

    # True remote input for frame 10 is idle (no fire)
    rem[10] = idle
    var rbCnt, rbMax = 0
    let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, 10'i32, q, rbCnt, rbMax)
    check(didRb and countQueueKind(q, evCannonFire) == 0, "#38 2a rollback must prune canceled shot")
    stepAndRecord(w, ring, loc, rem, idle, idle, q)
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

    var ac, ai = 0'u32; var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    check(countMuzzleFlashParticles(vfxSys) == 0, "#38 2a canceled shot must spawn 0 muzzle flashes")
    check(ac == 0'u32 and ai == 0'u32, "#38 2a canceled shot must play 0 audio booms")
    check(rlog.impulse == 0, "#38 2a canceled shot must trigger 0 rumbles")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  # 2b: Predicted remote shot at frame 8 causes a pending predicted HE impact;
  #     rollback to frame 8 cancels the shot so the pending impact is pruned before drain.
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad2b", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    for _ in 0 ..< 8:
      let aimOnly = packInput(0.0'f32, 0.0'f32, Radians(1.57'f32), false, false, false)
      stepAndRecord(w, ring, loc, rem, idle, aimOnly, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)

    stepAndRecord(w, ring, loc, rem, idle, aimAtT0, q)
    if countQueueKind(q, evHeImpact, 1) > 0:
      rem[8] = idle
      var rbCnt, rbMax = 0
      let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                   cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                   cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                   0, 8'i32, q, rbCnt, rbMax)
      check(didRb and countQueueKind(q, evHeImpact) == 0 and countQueueKind(q, evCannonFire) == 0,
            "#38 2b rollback must prune canceled shot and impact")
      stepAndRecord(w, ring, loc, rem, idle, idle, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)
      var ac, ai = 0'u32; var hasDev = false
      getAudioStats(audio, ac, ai, hasDev)
      check(countMuzzleFlashParticles(vfxSys) == 0 and countImpactFireParticles(vfxSys) == 0,
            "#38 2b canceled impact must spawn 0 VFX bursts")
      check(ac == 0'u32 and ai == 0'u32 and rlog.impulse == 0,
            "#38 2b canceled impact must produce 0 audio and 0 haptic rumble")
    else:
      drainAll(vfxSys, vp.pad, audio, q, w, 0)
      var acPrev, aiPrev = 0'u32; var hasDev = false
      getAudioStats(audio, acPrev, aiPrev, hasDev)
      let prevImpulse = rlog.impulse
      var sawPendingImpact = false
      for _ in 0 ..< 10:
        stepAndRecord(w, ring, loc, rem, idle, idle, q)
        if countQueueKind(q, evHeImpact, 1) > 0:
          sawPendingImpact = true
          break
        drainAll(vfxSys, vp.pad, audio, q, w, 0)
      check(sawPendingImpact, "#38 2b predicted shell must produce a pending impact within rollback window")
      rem[8] = idle
      var rbCnt, rbMax = 0
      let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                   cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                   cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                   0, 8'i32, q, rbCnt, rbMax)
      check(didRb and countQueueKind(q, evHeImpact) == 0, "#38 2b rollback must prune pending impact")
      drainAll(vfxSys, vp.pad, audio, q, w, 0)
      var acNow, aiNow = 0'u32
      getAudioStats(audio, acNow, aiNow, hasDev)
      check(countImpactFireParticles(vfxSys) == 0, "#38 2b pruned pending impact must spawn 0 impact VFX")
      check(aiNow == aiPrev and rlog.impulse == prevImpulse,
            "#38 2b pruned pending impact must produce 0 audio impacts and 0 haptic rumbles")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  echo "  PASS [Test 2]"

# --- Test 3: #38 Newly discovered corrected events (newer & older than watermarks) ---

proc test38NewlyDiscoveredCorrectionEvents() =
  echo "[Test 3] #38: Newly discovered rollback events (newer, older-than-other/slip, older-than-own)..."
  let idle = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fire = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
  let aimNorth = packInput(0.0'f32, 0.0'f32, Radians(1.57'f32), false, false, false)
  let fireNorth = packInput(0.0'f32, 0.0'f32, Radians(1.57'f32), true, false, false)

  # 3a: Newly discovered shot + impact NEWER than prior watermark (frame 10 > watermark 9)
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad3a", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    for _ in 0 ..< 10:
      stepAndRecord(w, ring, loc, rem, idle, aimNorth, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)

    # Tick 1 (frame 10): predicted remote tank 1 does NOT fire -> DO NOT DRAIN
    stepAndRecord(w, ring, loc, rem, idle, aimNorth, q)
    check(countQueueKind(q, evCannonFire) == 0, "#38 3a predicted tick has no shot")

    # True remote input fires north straight at tank 0 (muzzle 2.8m away -> immediate hit!)
    rem[10] = fireNorth
    var rbCnt, rbMax = 0
    let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, 10'i32, q, rbCnt, rbMax)
    check(didRb and countQueueKind(q, evCannonFire, 1) == 1, "#38 3a rollback must emit discovered shot")
    stepAndRecord(w, ring, loc, rem, idle, aimNorth, q)
    check(countQueueKind(q, evHeImpact, 1) == 1, "#38 3a discovered shot must produce impact in queue")
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

    var ac, ai = 0'u32; var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    check(countMuzzleFlashParticles(vfxSys) == 4 and ac == 1'u32,
          "#38 3a newly discovered shot (> watermark) must dispatch once in VFX and Audio")
    check(countImpactFireParticles(vfxSys) == 10 and ai == 1'u32 and rlog.impulse == 1,
          "#38 3a newly discovered impact (> watermark) must dispatch once in VFX, Audio, and Haptics")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  # 3b: Newly discovered shot + impact at frame 10 OLDER than rendered slip watermark (12) AND
  #     older than tank 0's cannon watermark (11), while tank 1 has NOT yet dispatched at >= 10.
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad3b", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    for f in 0 ..< 13:
      let i0 = if f == 11: fire else: idle
      stepAndRecord(w, ring, loc, rem, i0, aimNorth, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)

    # Watermarks are now: slip=12, tank 0 cannon=11, tank 1 cannon=unset, tank 1 impact=unset
    check(vfxSys.hasFrame and vfxSys.lastFrame == SimFrame(12'u32),
          "#38 3b VFX overall watermark should be at frame 12")
    let muzzleBefore = countMuzzleFlashParticles(vfxSys)
    let impactBefore = countImpactFireParticles(vfxSys)
    let impulseBefore = rlog.impulse
    var ac0, ai0 = 0'u32; var hasDev = false
    getAudioStats(audio, ac0, ai0, hasDev)
    check(ac0 == 1'u32, "#38 3b tank 0 frame-11 cannon already played")

    # Late remote packet reveals tank 1 actually fired north on frame 10 (< rendered frame 12!)
    rem[10] = fireNorth
    var rbCnt, rbMax = 0
    let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, 10'i32, q, rbCnt, rbMax)
    check(didRb and countQueueKind(q, evCannonFire, 1) == 1,
          "#38 3b rollback must emit late-discovered tank 1 shot at frame 10")
    check(countQueueKind(q, evHeImpact, 1) == 1,
          "#38 3b rollback must emit late-discovered tank 1 impact on frame 10..12")
    stepAndRecord(w, ring, loc, rem, idle, aimNorth, q)
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

    var ac1, ai1 = 0'u32
    getAudioStats(audio, ac1, ai1, hasDev)
    check(ac1 - ac0 == 1'u32,
          "#38 3b late-discovered tank 1 shot (f=10 < slip=12, < t0_cannon=11) must play once in Audio (and NOT replay t0 f=11)")
    check(countMuzzleFlashParticles(vfxSys) - muzzleBefore == 4,
          "#38 3b late-discovered tank 1 shot must spawn 1 muzzle burst in VFX (and NOT duplicate t0 f=11)")
    check(ai1 - ai0 == 1'u32 and countImpactFireParticles(vfxSys) - impactBefore == 10 and
          rlog.impulse - impulseBefore == 1,
          "#38 3b late-discovered tank 1 impact must dispatch once in Audio, VFX, and Haptics")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  # 3c: Newly discovered event OLDER THAN OR EQUAL TO SAME (kind, sourceId) already-dispatched watermark
  #     -> monotonic per-(kind, sid) watermark suppresses consistently across Audio, VFX, and Haptics.
  block:
    var rlog = default(RumbleLog)
    var vp = openVirtualGamepad("W2EventsPad3c", addr rlog)
    var vfxSys = initVfxSystem()
    var audio = initAudioEngine(headless = true)
    var ring = default(array[RingSize, ClientWorld])
    var loc, rem = default(array[64, NetInput])
    var w = default(ClientWorld)
    initClientWorld(w, 0'i32)
    var q = default(AudioQueue)

    # Frame 12: predicted tank 1 fires north (hits tank 0) and ALREADY DRAINS -> watermarks[1] = 12
    for f in 0 ..< 13:
      let i1 = if f == 12: fireNorth else: aimNorth
      stepAndRecord(w, ring, loc, rem, idle, i1, q)
      drainAll(vfxSys, vp.pad, audio, q, w, 0)

    let muzzleBefore = countMuzzleFlashParticles(vfxSys)
    let impactBefore = countImpactFireParticles(vfxSys)
    let impulseBefore = rlog.impulse
    var ac0, ai0 = 0'u32; var hasDev = false
    getAudioStats(audio, ac0, ai0, hasDev)
    check(ac0 == 1'u32 and ai0 == 1'u32 and impulseBefore == 1,
          "#38 3c speculative frame-12 shot+impact already dispatched")

    # Rollback to frame 10 discovers tank 1 actually fired at frame 10 (< already-dispatched 12)
    rem[10] = fireNorth
    rem[12] = aimNorth
    var rbCnt, rbMax = 0
    let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, 10'i32, q, rbCnt, rbMax)
    check(didRb and countQueueKind(q, evCannonFire, 1) == 1 and countQueueKind(q, evHeImpact, 1) == 1,
          "#38 3c rollback emits frame-10 shot+impact into queue")
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

    var ac1, ai1 = 0'u32
    getAudioStats(audio, ac1, ai1, hasDev)
    check(ac1 == ac0 and ai1 == ai0,
          "#38 3c same-(kind,sid) event older than already-dispatched frame 12 must stay suppressed in Audio")
    check(countMuzzleFlashParticles(vfxSys) == muzzleBefore and
          countImpactFireParticles(vfxSys) == impactBefore,
          "#38 3c same-(kind,sid) event older than already-dispatched frame 12 must stay suppressed in VFX")
    check(rlog.impulse == impulseBefore,
          "#38 3c same-(kind,sid) event older than already-dispatched frame 12 must stay suppressed in Haptics")
    closeVirtualGamepad(vp.pad, vp.id, vp.joy)

  echo "  PASS [Test 3]"

# --- Test 4: #38 Legitimate distinct same-frame events, partial/failed rollback, reset ---

proc test38DistinctSameFrameAndRollbackGuards() =
  echo "[Test 4] #38: Distinct same-frame events, partial/failed rollback guards & watermark reset..."
  let idle = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fire = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)
  let fireTurn = packInput(0.5'f32, -0.5'f32, Radians(0.1'f32), true, false, false)

  var rlog = default(RumbleLog)
  var vp = openVirtualGamepad("W2EventsPad4", addr rlog)
  var vfxSys = initVfxSystem()
  var audio = initAudioEngine(headless = true)
  var ring = default(array[RingSize, ClientWorld])
  var loc, rem = default(array[64, NetInput])
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  var q = default(AudioQueue)

  for _ in 0 ..< 10:
    stepAndRecord(w, ring, loc, rem, idle, idle, q)
    drainAll(vfxSys, vp.pad, audio, q, w, 0)

  # Frame 10: BOTH tanks fire AND two same-owner (sid=0) shells impact distinct terrain positions!
  placeShellAboveSoil(w, 0, 0'u8, 16.0'f32, 14.0'f32)
  placeShellAboveSoil(w, 1, 0'u8, 46.0'f32, 32.0'f32)
  stepAndRecord(w, ring, loc, rem, fire, fire, q)
  check(countQueueKind(q, evCannonFire) == 2 and countQueueKind(q, evHeImpact, 0) == 2,
        "#38 4a frame 10 must emit 2 cannons + 2 same-owner impacts")

  # Force rollback on frame 10 (remote tank turns slightly while still firing) before drain
  rem[10] = fireTurn
  var rbCnt, rbMax = 0
  let didRb = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                               cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                               cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                               0, 10'i32, q, rbCnt, rbMax)
  check(didRb, "#38 4a rollback on frame 10 must succeed")

  # Step frame 11 (idle) then rollback ONLY frame 11 (partial rollback: frame 10 MUST survive!)
  stepAndRecord(w, ring, loc, rem, idle, idle, q)
  rem[11] = packInput(0.3'f32, 0.3'f32, Radians(0.0'f32), false, false, false)
  let didPartial = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                    cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                    cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                    0, 11'i32, q, rbCnt, rbMax)
  check(didPartial, "#38 4b partial rollback to frame 11 must succeed")
  check(countQueueKind(q, evCannonFire) == 2 and countQueueKind(q, evHeImpact, 0) == 2,
        "#38 4b partial rollback to frame 11 must preserve pending frame 10 events")

  # Failed rollback (negative / out-of-window earliestMispred) must leave queue untouched
  let lenBeforeFail = int(q.len)
  let didFail = rollbackAndResim(w, cast[ptr UncheckedArray[ClientWorld]](addr ring[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr loc[0]),
                                 cast[ptr UncheckedArray[NetInput]](addr rem[0]),
                                 0, -1'i32, q, rbCnt, rbMax)
  check((not didFail) and int(q.len) == lenBeforeFail,
        "#38 4c failed rollback must not prune or modify audioQ")

  # Single drain across all 3 consumers -> observable distinct counts!
  drainAll(vfxSys, vp.pad, audio, q, w, 0)
  var ac, ai = 0'u32; var hasDev = false
  getAudioStats(audio, ac, ai, hasDev)
  check(countMuzzleFlashParticles(vfxSys) == 8,
        "#38 4a two same-frame cannons must spawn 2 muzzle bursts (8 flash particles)")
  check(countImpactFireParticles(vfxSys) == 20,
        "#38 4a two distinct same-owner impacts must spawn 2 impact bursts (20 fire particles)")
  check(ac == 2'u32 and ai == 2'u32,
        "#38 4a two cannons + two distinct same-owner impacts must all play once in Audio")
  check(rlog.impulse == 3,
        "#38 4a local cannon (1) + two distinct impacts (2) must dispatch 3 rumbles")

  # Match restart resets watermarks across all 3 consumers and re-enables frame 0
  resetVfxWatermarks(vfxSys)
  resetGamepadHaptics(vp.pad)
  resetAudioWatermarks(audio)
  resetAudioQueue(q)
  pushAudio(q, AudioEvent(frame: SimFrame(0'u32), sourceId: 0'u8, kind: evCannonFire,
                          muzzlePos: v3(10.0'f32, 2.0'f32, 10.0'f32)))
  drainAll(vfxSys, vp.pad, audio, q, w, 0)
  getAudioStats(audio, ac, ai, hasDev)
  check(ac == 3'u32 and countMuzzleFlashParticles(vfxSys) == 12 and rlog.impulse == 4,
        "#38 4d match-restart reset must re-enable frame 0 across Audio, VFX, and Haptics")

  closeVirtualGamepad(vp.pad, vp.id, vp.joy)
  echo "  PASS [Test 4]"

# --- Test 5: #78 Exact MaxAudioEvents boundary, drop-newest policy & memory safety ---

proc test78BoundaryAndExplicitOverflow() =
  echo "[Test 5] #78: MaxAudioEvents boundary (32 + 1), explicit dropped counter & canary guards..."
  const
    CanaryPre = 0xDEADBEEFCAFEBABE'u64
    CanaryPost = 0x0123456789ABCDEF'u64

  var gq = GuardedAudioQueue(preGuard: CanaryPre, q: default(AudioQueue), postGuard: CanaryPost)
  for i in 0 ..< MaxAudioEvents:
    pushAudio(gq.q, AudioEvent(
      frame: SimFrame(uint32(i + 1)),
      sourceId: uint8(i and 1),
      kind: evCannonFire,
      muzzlePos: v3(float32(i), 2.0'f32, 10.0'f32)
    ))
  check(int(gq.q.len) == MaxAudioEvents and gq.q.dropped == 0'u32,
        "#78 pushing exactly MaxAudioEvents (32) must fill queue with dropped=0")
  check(gq.preGuard == CanaryPre and gq.postGuard == CanaryPost,
        "#78 memory guards intact at exact capacity")

  # Push 1 more (33rd event): explicit drop-newest policy increments dropped without OOB write
  pushAudio(gq.q, AudioEvent(
    frame: SimFrame(999'u32), sourceId: 0'u8, kind: evHeImpact,
    hitPos: v3(99.0'f32, 1.0'f32, 99.0'f32), energy: 1.0'f32
  ))
  check(int(gq.q.len) == MaxAudioEvents and gq.q.dropped == 1'u32,
        "#78 33rd push must keep len=32 and set dropped=1")
  check(gq.preGuard == CanaryPre and gq.postGuard == CanaryPost,
        "#78 memory guards must remain intact after overflow push")
  for i in 0 ..< MaxAudioEvents:
    check(gq.q.events[i].frame == SimFrame(uint32(i + 1)) and gq.q.events[i].kind == evCannonFire,
          "#78 drop-newest policy must leave existing 32 events unmodified")

  # Push 5 more overflow events
  for k in 0 ..< 5:
    pushAudio(gq.q, AudioEvent(frame: SimFrame(uint32(1000 + k)), sourceId: 1'u8,
                               kind: evTrackSlip, slip: 0.5'f32, speed: 5.0'f32))
  check(int(gq.q.len) == MaxAudioEvents and gq.q.dropped == 6'u32,
        "#78 6 total overflow pushes must record dropped=6")
  check(gq.preGuard == CanaryPre and gq.postGuard == CanaryPost,
        "#78 memory guards intact after multi-event overflow")

  # Drain clears len to 0 while keeping cumulative dropped observable until resetAudioQueue
  var audio = initAudioEngine(headless = true)
  drainAudioQueue(audio, gq.q, 0, v3(32.0'f32, 6.0'f32, 24.0'f32),
                  v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))
  var ac, ai = 0'u32; var hasDev = false
  getAudioStats(audio, ac, ai, hasDev)
  check(gq.q.len == 0 and gq.q.dropped == 6'u32 and ac == uint32(MaxAudioEvents),
        "#78 drain must play all 32 queued events, clear len, and preserve cumulative dropped=6")

  resetAudioQueue(gq.q)
  check(gq.q.len == 0 and gq.q.dropped == 0'u32, "#78 resetAudioQueue must zero len and dropped")

  # Saturating counter check at high(uint32)
  for i in 0 ..< MaxAudioEvents:
    pushAudio(gq.q, AudioEvent(frame: SimFrame(1'u32), sourceId: 0'u8, kind: evTrackSlip, slip: 0.0'f32, speed: 0.0'f32))
  gq.q.dropped = high(uint32)
  pushAudio(gq.q, AudioEvent(frame: SimFrame(2'u32), sourceId: 0'u8, kind: evTrackSlip, slip: 0.0'f32, speed: 0.0'f32))
  check(gq.q.dropped == high(uint32), "#78 dropped counter must saturate at high(uint32) without wrapping")

  # End-to-end undrained multi-tick overflow through stepClientWorld (18 ticks * 2 slip = 36 -> 4 dropped)
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  var qUndrained = default(AudioQueue)
  let idle = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  for _ in 0 ..< 18:
    stepClientWorld(w, idle, idle, qUndrained, isResim = false)
  check(int(qUndrained.len) == MaxAudioEvents and qUndrained.dropped == 4'u32,
        "#78 18 undrained idle ticks must hit len=32 and dropped=4 explicitly")
  echo "  PASS [Test 5]"

# --- Test 6: #78 Empirical end-to-end multi-tick & rollback capacity measurement ---

proc test78EndToEndCapacityMeasurement() =
  echo "[Test 6] #78: Empirical end-to-end AudioQueue occupancy across 2P play & rollback storms..."
  let bot = initScriptedBot()
  let idle = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), false, false, false)
  let fire = packInput(0.0'f32, 0.0'f32, Radians(0.0'f32), true, false, false)

  # 6a: 600-frame representative 2P firing duel (1-tick normal drain & 4-tick hitch drain)
  var w = default(ClientWorld)
  initClientWorld(w, 0'i32)
  var q1, q4 = default(AudioQueue)
  var max1, max4 = 0
  for f in 0 ..< 600:
    let a0 = decide(bot, buildObsForTank(w, 0))
    let a1 = decide(bot, buildObsForTank(w, 1))
    let i0 = packInput(a0[0], a0[1], Radians(float32(f) * 0.03'f32), (f mod 43 == 0), false, false)
    let i1 = packInput(a1[0], a1[1], Radians(-float32(f) * 0.03'f32), (f mod 43 == 0), false, false)
    q1.len = 0
    stepClientWorld(w, i0, i1, q1, isResim = false)
    if int(q1.len) > max1: max1 = int(q1.len)
    for k in 0 ..< int(q1.len): pushAudio(q4, q1.events[k])
    if (f mod 4) == 3:
      if int(q4.len) > max4: max4 = int(q4.len)
      q4.len = 0
  check(q1.dropped == 0'u32 and q4.dropped == 0'u32 and max4 <= 14,
        "#78 6a representative 2P firing duel must stay well under MaxAudioEvents with 0 drops")

  # 6b: 4-tick interactive hitch (100ms dtMs clamp / 31.8ms min tickMs) + 4 rollbacks over
  #     worst-case valid 2P window (2 cannons + 4 impacts) + settle-style 40-rollback storm
  var ring = default(array[RingSize, ClientWorld])
  var loc, rem = default(array[64, NetInput])
  initClientWorld(w, 0'i32)
  var qH = default(AudioQueue)
  for _ in 0 ..< 10:
    stepAndRecord(w, ring, loc, rem, idle, idle, qH)
  qH.len = 0
  for s in 0 ..< 4:
    placeShellAboveSoil(w, s, uint8(s and 1), 12.0'f32 + float32(s) * 8.0'f32, 20.0'f32)
  stepAndRecord(w, ring, loc, rem, fire, fire, qH)
  qH.len = 0 # frame 10 already drained in prior render frame

  var rbCnt, rbMax = 0
  let rPtr = cast[ptr UncheckedArray[ClientWorld]](addr ring[0])
  let lPtr = cast[ptr UncheckedArray[NetInput]](addr loc[0])
  let remPtr = cast[ptr UncheckedArray[NetInput]](addr rem[0])
  var maxHitchRb = 0
  for f in 11 .. 14:
    check(rollbackAndResim(w, rPtr, lPtr, remPtr, 0, 10'i32, qH, rbCnt, rbMax),
          "#78 6b hitch rollback must succeed")
    if int(qH.len) > maxHitchRb: maxHitchRb = int(qH.len)
    stepAndRecord(w, ring, loc, rem, idle, idle, qH)
    if int(qH.len) > maxHitchRb: maxHitchRb = int(qH.len)
  check(qH.dropped == 0'u32 and maxHitchRb <= 14,
        "#78 6b 4-tick hitch + 4 rollbacks with #38 pruning must stay <= 14 with 0 drops")

  # 6c: settleFinalNetPackets-style 40 consecutive rollbacks before 1 drain
  resetAudioQueue(qH)
  var maxSettle = 0
  for _ in 0 ..< 40:
    check(rollbackAndResim(w, rPtr, lPtr, remPtr, 0, 10'i32, qH, rbCnt, rbMax),
          "#78 6c settle rollback must succeed")
    if int(qH.len) > maxSettle: maxSettle = int(qH.len)
  check(qH.dropped == 0'u32 and maxSettle <= 6,
        "#78 6c 40-rollback settle storm with #38 pruning must stay <= 6 with 0 drops")

  # 6d: Seeded MaxShells=8 worst-case single tick + 4-tick hitch
  initClientWorld(w, 0'i32)
  var qSeed = default(AudioQueue)
  for s in 0 ..< MaxShells:
    placeShellAboveSoil(w, s, uint8(s and 1), 10.0'f32 + float32(s) * 5.0'f32, 20.0'f32)
  stepClientWorld(w, fire, fire, qSeed, isResim = false)
  let seedSingle = int(qSeed.len)
  for _ in 0 ..< 3:
    stepClientWorld(w, idle, idle, qSeed, isResim = false)
  let seedFourTick = int(qSeed.len)
  check(qSeed.dropped == 0'u32 and seedFourTick <= 18,
        "#78 6d seeded MaxShells=8 4-tick burst must stay <= 18 with 0 drops")

  echo "  MEASURED: 600f 2P duel max1tick=", max1, " max4tick=", max4,
       " | 4-tick+4RB max=", maxHitchRb,
       " | 40-RB settle max=", maxSettle,
       " | seeded MaxShells=8 1-tick=", seedSingle, " 4-tick=", seedFourTick,
       " (cap=", MaxAudioEvents, ", dropped=0)"
  echo "  PASS [Test 6]"

proc main() =
  check(SDL_Init(SDL_INIT_GAMEPAD), "SDL_Init(SDL_INIT_GAMEPAD) failed")
  test38TwoTicksRollbackUnchanged()
  test38InvalidatedPendingBeforeDrain()
  test38NewlyDiscoveredCorrectionEvents()
  test38DistinctSameFrameAndRollbackGuards()
  test78BoundaryAndExplicitOverflow()
  test78EndToEndCapacityMeasurement()
  SDL_Quit()
  echo "ALL WAVE 2 BATCH 2B EVENTS (#38 & #78) TESTS PASSED!"

main()
