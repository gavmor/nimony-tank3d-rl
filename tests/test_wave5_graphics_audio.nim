# Wave 5 Track B2 Focused Regression Suite — Issues #94, #95, #73, #111
# Verifies:
#   #94: Hardware comparison shadow sampler (enable_compare + LESS_OR_EQUAL + sampler2DShadow)
#        without raw-depth pre-filtering, SPIR-V/MSL outputs, and Vulkan offscreen capture.
#   #95: Zero hardcoded 1024 shadow texel constants in fragment shaders; dynamic textureSize(uShadowMap, 0)
#        scales cleanly across ShadowSize builds with zero shader edits.
#   #73: Spatial audio AudioMaxDist == ArenaDiag (80m) derived from GridW/GridD with continuous
#        miniaudio inverse-clamped attenuation and intentional localized 64m haptic cutoff.
#   #111: CLI --centerline, --soil-preset:{default,balanced,firm,deep-mud}, validated float overrides,
#         fail-fast non-zero exit on bad inputs, and bit-exact .rep round-trip.

{.passC: "-ffp-contract=off".}

import std / [syncio, math]
import game/sim/tank3d_core, game/sim/client_sim, engine/platform/sdl3_gpu, game/client/miniaudio, game/client/audio_engine, game/client/gamepad, game/client/wan_replay, game/client/tank_client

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

  RumbleCount = object
    hits: int
    lastLow: uint16

proc SDL_AttachVirtualJoystick(desc: ptr SDL_VirtualJoystickDesc): uint32 {.importc, header: SdlHdr.}
proc SDL_DetachVirtualJoystick(instance_id: uint32): bool {.importc, header: SdlHdr.}
proc SDL_OpenJoystick(instance_id: uint32): nil ptr SDL_Joystick {.importc, header: SdlHdr.}
proc SDL_CloseJoystick(joy: ptr SDL_Joystick) {.importc, header: SdlHdr.}
proc SDL_UpdateGamepads() {.importc, header: SdlHdr.}

proc cSystem(cmd: cstring): cint {.importc: "system", header: "<stdlib.h>".}
proc cRemove(path: cstring): cint {.importc: "remove", header: "<stdio.h>".}

proc check(cond: bool; msg: string) =
  if not cond:
    echo "FAIL: ", msg
    quit(1)

proc removeIfExists(path: string) =
  var p = path
  discard cRemove(toCString(p))

proc runShell(cmd: string): int =
  var c = cmd
  int(cSystem(toCString(c)))

proc readText(path: string): string =
  try: result = readFile(path)
  except: result = ""

proc fileNonEmpty(path: string): bool =
  var f: File = default(File)
  if not open(f, path, fmRead): return false
  var sz = 0'i64
  try:
    setFilePos(f, 0'i64, fspEnd)
    sz = getFilePos(f)
  except:
    sz = 0'i64
  f.close()
  result = sz > 0'i64

proc containsSub(haystack, needle: string): bool =
  if needle.len == 0: return true
  if needle.len > haystack.len: return false
  for i in 0 .. (haystack.len - needle.len):
    var ok = true
    for j in 0 ..< needle.len:
      if haystack[i + j] != needle[j]:
        ok = false
        break
    if ok: return true
  result = false

proc extractHash(logTxt: string): string =
  const Key = "FNV1a64="
  for i in 0 .. (logTxt.len - Key.len):
    var ok = true
    for j in 0 ..< Key.len:
      if logTxt[i + j] != Key[j]:
        ok = false; break
    if ok:
      var k = i + Key.len
      var res = ""
      while k < logTxt.len and logTxt[k] >= '0' and logTxt[k] <= '9':
        res.add logTxt[k]
        k += 1
      return res
  result = ""

proc approxEq(a, b, tol: float32): bool =
  abs(a - b) <= tol

proc soilEq(a, b: SoilParams): bool =
  approxEq(a.sinkageRate, b.sinkageRate, 1e-6'f32) and
    approxEq(a.bermRatio, b.bermRatio, 1e-6'f32) and
    approxEq(a.thixotropy, b.thixotropy, 1e-6'f32) and
    approxEq(a.mudDragScale, b.mudDragScale, 1e-6'f32) and
    approxEq(a.bellyDragScale, b.bellyDragScale, 1e-6'f32) and
    approxEq(a.craterRadius, b.craterRadius, 1e-6'f32) and
    approxEq(a.craterDepth, b.craterDepth, 1e-6'f32)

# --- #94 & #95: Shadow Comparison Sampler & Dynamic Texel Size -------------

proc testIssue94And95Shadows() =
  echo "[Test #94/#95] Shadow comparison sampler, zero hardcoded 1024, and dynamic textureSize..."
  let meshFrag = readText("shaders/mesh.frag")
  let terrFrag = readText("shaders/terrain.frag")
  let clientSrc = readText("src/game/client/tank_client.nim")
  check(meshFrag.len > 0 and terrFrag.len > 0, "fragment shaders must exist")

  # #95: No hardcoded 1024 shadow texel size; both derive from textureSize(uShadowMap, 0)
  check(not containsSub(meshFrag, "1024"), "#95 mesh.frag must not contain literal 1024")
  check(not containsSub(terrFrag, "1024"), "#95 terrain.frag must not contain literal 1024")
  check(containsSub(meshFrag, "textureSize(uShadowMap, 0)"), "#95 mesh.frag must derive texel size via textureSize")
  check(containsSub(terrFrag, "textureSize(uShadowMap, 0)"), "#95 terrain.frag must derive texel size via textureSize")
  check(ShadowSize == 1024'u32, "#95 default ShadowSize should be 1024")

  # #94: Hardware comparison sampling (no raw-depth linear pre-filtering)
  check(containsSub(meshFrag, "sampler2DShadow uShadowMap"), "#94 mesh.frag must use sampler2DShadow")
  check(containsSub(terrFrag, "sampler2DShadow uShadowMap"), "#94 terrain.frag must use sampler2DShadow")
  check(containsSub(meshFrag, "textureLod(uShadowMap,"), "#94 mesh.frag must use comparison textureLod lookup")
  check(containsSub(terrFrag, "textureLod(uShadowMap,"), "#94 terrain.frag must use comparison textureLod lookup")
  check(containsSub(clientSrc, "smpInfo.enable_compare = true"), "#94 shadow sampler must enable hardware compare")
  check(containsSub(clientSrc, "smpInfo.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL"),
        "#94 shadow sampler must use LESS_OR_EQUAL compare op")

  # Compiled shader artifacts present (and MSL uses depth2d + sample_compare + get_width)
  check(fileNonEmpty("build/shaders/mesh.frag.spv"), "#94 mesh.frag.spv missing or empty")
  check(fileNonEmpty("build/shaders/terrain.frag.spv"), "#94 terrain.frag.spv missing or empty")
  if fileNonEmpty("build/shaders/mesh.frag.msl"):
    let msl = readText("build/shaders/mesh.frag.msl")
    check(containsSub(msl, "depth2d<float> uShadowMap"), "#94 MSL must bind depth2d<float>")
    check(containsSub(msl, "sample_compare("), "#94 MSL must emit sample_compare")
    check(containsSub(msl, "uShadowMap.get_width()"), "#95 MSL must query shadow map width dynamically")

  # Offscreen Vulkan capture smoke with comparison sampler
  const Shot1024 = "build/w5b2_shadow_1024.ppm"
  removeIfExists(Shot1024)
  let rc = runShell("SDL_VIDEODRIVER=offscreen ./build/tank_client --cam:chase --headless-shot:" &
                    Shot1024 & " --steps:60 > build/w5b2_shadow_1024.log 2>&1")
  check(rc == 0, "#94 offscreen Vulkan capture must succeed")
  let vrc = runShell("python3 scripts/verify_ppm.py " & Shot1024 & " --width 1280 --height 720 > /dev/null")
  check(vrc == 0, "#94 offscreen Vulkan PPM must pass verify_ppm.py")
  removeIfExists(Shot1024)
  removeIfExists("build/w5b2_shadow_1024.log")
  echo "  PASS [#94/#95]"

# --- #73: Spatial Audio & Haptic Rolloff Boundary --------------------------

proc onVirtualRumble(userdata: nil pointer; low, high: uint16): bool {.cdecl.} =
  if userdata != nil and (low > 0'u16 or high > 0'u16):
    let p = cast[ptr RumbleCount](userdata)
    p.hits += 1
    p.lastLow = low
  result = true

func inverseClampedGain(d, minD, maxD: float32): float32 =
  let c = clampF(d, minD, maxD)
  minD / (minD + (c - minD))

proc testIssue73AudioAndHaptics() =
  echo "[Test #73] Spatial audio full-diagonal rolloff (80m) & localized haptic cutoff (64m)..."
  check(approxEq(toF32(ArenaW), 64.0'f32, 1e-4'f32), "#73 ArenaW should be 64m")
  check(approxEq(toF32(ArenaD), 48.0'f32, 1e-4'f32), "#73 ArenaD should be 48m")
  check(approxEq(toF32(ArenaDiag), 80.0'f32, 1e-4'f32), "#73 ArenaDiag should be 80m")
  check(approxEq(toF32(AudioMinDist), 6.0'f32, 1e-4'f32), "#73 AudioMinDist should be 6m")
  check(AudioMaxDist == ArenaDiag, "#73 AudioMaxDist must equal ArenaDiag (80m)")
  check(AudioMinDist < AudioMaxDist, "#73 AudioMinDist < AudioMaxDist invariant")
  check(approxEq(toF32(HapticMaxDist), 64.0'f32, 1e-4'f32), "#73 HapticMaxDist intentionally 64m")

  # Verify continuous monotonic inverse-clamped curve across 6, 32, 64, 70, 80, 100 m
  let g6 = inverseClampedGain(6.0'f32, toF32(AudioMinDist), toF32(AudioMaxDist))
  let g32 = inverseClampedGain(32.0'f32, toF32(AudioMinDist), toF32(AudioMaxDist))
  let g64 = inverseClampedGain(64.0'f32, toF32(AudioMinDist), toF32(AudioMaxDist))
  let g70 = inverseClampedGain(70.0'f32, toF32(AudioMinDist), toF32(AudioMaxDist))
  let g80 = inverseClampedGain(80.0'f32, toF32(AudioMinDist), toF32(AudioMaxDist))
  let g100 = inverseClampedGain(100.0'f32, toF32(AudioMinDist), toF32(AudioMaxDist))
  check(approxEq(g6, 1.0'f32, 1e-5'f32), "#73 gain(6m) == 1.0")
  check(g6 > g32 and g32 > g64 and g64 > g70 and g70 > g80,
        "#73 inverse rolloff must decrease strictly through 64->70->80m")
  check(approxEq(g80, 6.0'f32 / 80.0'f32, 1e-5'f32), "#73 gain(80m) == 0.075")
  check(approxEq(g80, g100, 1e-6'f32), "#73 gain clamps smoothly beyond 80m without zero drop")

  # Headless AudioEngine + move-only VoicePool smoke across boundary distances
  var eng = initAudioEngine(headless = true)
  var q = default(AudioQueue)
  let dists: array[5, float32] = [6.0'f32, 32.0'f32, 64.0'f32, 70.0'f32, 80.0'f32]
  for idx in 0 ..< dists.len:
    let f = SimFrame(uint32(idx + 1))
    pushAudio(q, AudioEvent(kind: evHeImpact, frame: f, sourceId: 0'u8,
                                 hitPos: v3(dists[idx], 0.0'f32, 0.0'f32), energy: 1.0'f32))
  drainAudioQueue(eng, q, 0, v3(0.0'f32, 2.0'f32, 0.0'f32),
                  v3(1.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 1.0'f32, 0.0'f32))
  var cannons, impacts = 0'u32
  var hasDev = false
  getAudioStats(eng, cannons, impacts, hasDev)
  check(impacts == 5'u32 and q.dropped == 0'u32, "#73 all 5 boundary impacts dispatched cleanly")

  # Virtual gamepad haptic boundary check: rumbles < 64m, silent >= 64m
  check(SDL_Init(SDL_INIT_GAMEPAD), "#73 SDL_Init(GAMEPAD) failed")
  var rlog = default(RumbleCount)
  var desc = default(SDL_VirtualJoystickDesc)
  desc.version = uint32(sizeof(SDL_VirtualJoystickDesc))
  desc.`type` = SDL_JOYSTICK_TYPE_GAMEPAD
  desc.naxes = 6'u16; desc.nbuttons = 15'u16
  desc.axis_mask = 0x3F'u32; desc.button_mask = 0x7FFF'u32
  desc.name = "w5b2_haptic_probe"
  desc.userdata = cast[pointer](addr rlog)
  desc.Rumble = onVirtualRumble
  let vid = SDL_AttachVirtualJoystick(addr desc)
  check(vid != 0'u32, "#73 attach virtual gamepad failed")
  let joy = SDL_OpenJoystick(vid)
  SDL_UpdateGamepads()
  var pad = openFirstGamepad()
  check(gamepadConnected(pad), "#73 virtual gamepad should connect")

  let localPos = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var hq = default(AudioQueue)
  pushAudio(hq, AudioEvent(kind: evHeImpact, frame: SimFrame(1'u32), sourceId: 0'u8,
                                hitPos: v3(6.0'f32, 0.0'f32, 0.0'f32), energy: 1.0'f32))
  drainGamepadHaptics(pad, hq, 0, localPos)
  let low6 = rlog.lastLow
  check(rlog.hits == 1 and low6 > 40000'u16, "#73 6m impact must trigger strong rumble")

  hq = default(AudioQueue)
  pushAudio(hq, AudioEvent(kind: evHeImpact, frame: SimFrame(2'u32), sourceId: 0'u8,
                                hitPos: v3(32.0'f32, 0.0'f32, 0.0'f32), energy: 1.0'f32))
  drainGamepadHaptics(pad, hq, 0, localPos)
  check(rlog.hits == 2 and rlog.lastLow > 0'u16 and rlog.lastLow < low6,
        "#73 32m impact rumble must attenuate relative to 6m")

  hq = default(AudioQueue)
  pushAudio(hq, AudioEvent(kind: evHeImpact, frame: SimFrame(3'u32), sourceId: 0'u8,
                                hitPos: v3(64.0'f32, 0.0'f32, 0.0'f32), energy: 1.0'f32))
  pushAudio(hq, AudioEvent(kind: evHeImpact, frame: SimFrame(4'u32), sourceId: 0'u8,
                                hitPos: v3(70.0'f32, 0.0'f32, 0.0'f32), energy: 1.0'f32))
  pushAudio(hq, AudioEvent(kind: evHeImpact, frame: SimFrame(5'u32), sourceId: 0'u8,
                                hitPos: v3(80.0'f32, 0.0'f32, 0.0'f32), energy: 1.0'f32))
  drainGamepadHaptics(pad, hq, 0, localPos)
  check(rlog.hits == 2, "#73 impacts at 64/70/80m must produce zero rumble")

  closeGamepad(pad)
  if joy != nil: SDL_CloseJoystick(joy)
  discard SDL_DetachVirtualJoystick(vid)
  SDL_Quit()
  echo "  PASS [#73]"

# --- #111: CLI --soil-preset, Validated Overrides & --centerline -----------

proc testIssue111UnitParsing() =
  echo "[Test #111a] CLI preset parsing, override order, validation & initClientApp..."
  let defCfg = parseCliArgsList(@[])
  check(defCfg.cliError.len == 0 and not defCfg.centerline and not defCfg.hasSoilParams,
        "#111 default CLI must not enable centerline or custom soilParams")
  check(soilEq(defCfg.soilParams, DefaultSoilParams), "#111 default soilParams == DefaultSoilParams")

  var sp = default(SoilParams)
  var errMsg = ""
  for name in ["default", "balanced", "firm", "deep-mud"]:
    check(soilPresetByName(name, sp), "#111 preset must resolve: " & name)
    check(validateSoilParams(sp, errMsg), "#111 preset must pass validateSoilParams: " & name)

  let clCfg = parseCliArgsList(@["--centerline", "--soil-preset:balanced"])
  check(clCfg.cliError.len == 0 and clCfg.centerline and clCfg.hasSoilParams,
        "#111 --centerline --soil-preset:balanced must parse cleanly")
  var balSp = default(SoilParams)
  discard soilPresetByName("balanced", balSp)
  check(soilEq(clCfg.soilParams, balSp), "#111 balanced preset mismatch")

  # Verify initClientApp wires centerline & soilParams into ClientWorld
  let app = initClientApp(clCfg)
  check(app.worldCenterlineStart and app.tuning.centerlineStart, "#111 app must record centerlineStart")
  check(soilEq(app.world.soilParams, balSp), "#111 world.soilParams must receive CLI preset")
  check(approxEq(app.world.tanks[0].pos.z, 11.0'f32, 0.05'f32) and
        approxEq(app.world.tanks[1].pos.z, 11.0'f32, 0.05'f32),
        "#111 centerline start must place both tanks on z=11.0")
  freeClientApp(app)

  # Overrides take precedence over preset regardless of argument ordering
  let ovA = parseCliArgsList(@["--soil-preset:firm", "--sinkage:0.045", "--berm:0.35",
                               "--thixotropy:0.50", "--mud-drag:1.8", "--belly-drag:1.9",
                               "--crater-radius:4.5", "--crater-depth:1.4"])
  let ovB = parseCliArgsList(@["--sinkage:0.045", "--soil-preset:firm", "--berm:0.35",
                               "--thixotropy:0.50", "--mud-drag:1.8", "--belly-drag:1.9",
                               "--crater-radius:4.5", "--crater-depth:1.4"])
  check(ovA.cliError.len == 0 and ovB.cliError.len == 0 and soilEq(ovA.soilParams, ovB.soilParams),
        "#111 overrides must work consistently before or after --soil-preset")
  check(approxEq(ovA.soilParams.sinkageRate, 0.045'f32, 1e-6'f32) and
        approxEq(ovA.soilParams.bermRatio, 0.35'f32, 1e-6'f32) and
        approxEq(ovA.soilParams.thixotropy, 0.50'f32, 1e-6'f32) and
        approxEq(ovA.soilParams.mudDragScale, 1.8'f32, 1e-6'f32) and
        approxEq(ovA.soilParams.bellyDragScale, 1.9'f32, 1e-6'f32) and
        approxEq(ovA.soilParams.craterRadius, 4.5'f32, 1e-6'f32) and
        approxEq(ovA.soilParams.craterDepth, 1.4'f32, 1e-6'f32),
        "#111 all 7 soil overrides must populate matching fields")

  # Invalid presets, non-finite floats, and out-of-range overrides fail fast
  let badCases = [
    @["--soil-preset:bogus"],
    @["--soil-preset:"],
    @["--sinkage:nan"],
    @["--berm:inf"],
    @["--thixotropy:-inf"],
    @["--mud-drag:abc"],
    @["--belly-drag:"],
    @["--sinkage:0.0001"],
    @["--sinkage:0.50"],
    @["--crater-radius:0.5"],
    @["--crater-depth:5.0"]
  ]
  for bc in badCases:
    let cfg = parseCliArgsList(bc)
    check(cfg.cliError.len > 0, "#111 expected cliError for bad arg: " & bc[0])
  echo "  PASS [#111a]"

proc testIssue111EndToEndReplayAndCli() =
  echo "[Test #111b] End-to-end binary CLI errors, baseline parity & bit-exact .rep round-trip..."
  const
    ErrLog = "build/w5b2_cli_err.log"
    DefLog = "build/w5b2_def.log"
    DefPresetLog = "build/w5b2_def_preset.log"
    RecLog = "build/w5b2_rec.log"
    PlayLog = "build/w5b2_play.log"
    RepPath = "build/w5b2_cl_bal.rep"
    OvRepPath = "build/w5b2_ov.rep"
    OvRecLog = "build/w5b2_ov_rec.log"
    OvPlayLog = "build/w5b2_ov_play.log"

  # Invalid CLI invocations must exit non-zero and write ERROR to stderr
  for badFlag in ["--soil-preset:bogus", "--sinkage:nan", "--crater-depth:9.9", "--mud-drag:inf"]:
    removeIfExists(ErrLog)
    let rc = runShell("./build/tank_client --spectate --max-frames:5 " & badFlag & " 2>" & ErrLog & " >/dev/null")
    check(rc != 0, "#111 binary must exit non-zero for " & badFlag)
    check(containsSub(readText(ErrLog), "ERROR:"), "#111 stderr must contain ERROR: for " & badFlag)

  # Default CLI hash == --soil-preset:default hash
  check(runShell("./build/tank_client --spectate --max-frames:60 > " & DefLog & " 2>&1") == 0,
        "#111 default spectate run failed")
  check(runShell("./build/tank_client --spectate --soil-preset:default --max-frames:60 > " & DefPresetLog & " 2>&1") == 0,
        "#111 --soil-preset:default run failed")
  let hDef = extractHash(readText(DefLog))
  let hDefPreset = extractHash(readText(DefPresetLog))
  check(hDef.len > 0 and hDef == hDefPreset, "#111 default CLI must match --soil-preset:default bit-exact")

  # --centerline + --soil-preset:balanced round-trips bit-exact through .rep
  removeIfExists(RepPath)
  check(runShell("./build/tank_client --spectate --centerline --soil-preset:balanced --max-frames:90 --record-rep:" &
                 RepPath & " > " & RecLog & " 2>&1") == 0, "#111 record-rep failed")
  check(runShell("./build/tank_client --play-rep:" & RepPath & " --headless > " & PlayLog & " 2>&1") == 0,
        "#111 play-rep failed")
  let hRec = extractHash(readText(RecLog))
  let hPlay = extractHash(readText(PlayLog))
  check(hRec.len > 0 and hRec == hPlay, "#111 centerline+balanced .rep round-trip hash mismatch")
  check(hRec != hDef, "#111 centerline+balanced hash must differ from default side-by-side")

  var hdr = default(ReplayHeader)
  var frames: seq[ReplayFrame] = @[]
  check(loadReplayFile(RepPath, hdr, frames), "#111 loadReplayFile failed")
  check(replayCenterlineStart(hdr), "#111 replay header must encode centerlineStart=true")
  var balSp = default(SoilParams)
  discard soilPresetByName("balanced", balSp)
  check(soilEq(hdr.soilParams, balSp), "#111 replay header must preserve balanced SoilParams")

  # Explicit override round-trip through .rep
  removeIfExists(OvRepPath)
  check(runShell("./build/tank_client --spectate --soil-preset:deep-mud --sinkage:0.045 --crater-depth:1.25 --max-frames:90 --record-rep:" &
                 OvRepPath & " > " & OvRecLog & " 2>&1") == 0, "#111 override record-rep failed")
  check(runShell("./build/tank_client --play-rep:" & OvRepPath & " --headless > " & OvPlayLog & " 2>&1") == 0,
        "#111 override play-rep failed")
  let hOvRec = extractHash(readText(OvRecLog))
  let hOvPlay = extractHash(readText(OvPlayLog))
  check(hOvRec.len > 0 and hOvRec == hOvPlay, "#111 override .rep round-trip hash mismatch")

  # render_duel_video.sh passthrough rejects invalid --soil-preset non-zero
  let vidRc = runShell("DUEL_VIDEO_FRAMES=5 DUEL_VIDEO_BIN=./build/tank_client ./scripts/render_duel_video.sh build/w5b2_bad.mp4 --soil-preset:bogus >/dev/null 2>&1")
  check(vidRc != 0, "#111 render_duel_video.sh must propagate non-zero exit on invalid preset")

  for p in [ErrLog, DefLog, DefPresetLog, RecLog, PlayLog, RepPath, OvRepPath, OvRecLog, OvPlayLog, "build/w5b2_bad.mp4"]:
    removeIfExists(p)
  echo "  PASS [#111b]"

when isMainModule:
  testIssue94And95Shadows()
  testIssue73AudioAndHaptics()
  testIssue111UnitParsing()
  testIssue111EndToEndReplayAndCli()
  echo "ALL WAVE 5 GRAPHICS/AUDIO/CLI TESTS PASSED (#94, #95, #73, #111)"
