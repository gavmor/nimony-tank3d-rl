# Client HUD Types + Compile-Time Strippable Dear ImGui UI
# (#7 Soil Sandbox, #2 Main Menu & Match Loop, Drivetrain Actuation HUD)
# `cimgui` is imported and linked ONLY when `-d:hud` is defined.

import std / math
import tank3d_core, client_sim, match_coro, sdl3_gpu
when defined(hud):
  import cimgui

const
  DrivetrainHistLen* = 180  # 6.0 s rolling window at 30 Hz sim rate

type
  HudTuning* = object
    chaseDist*: float32
    orbitPitch*: float32
    smoothingRate*: float32
    mouseSteer*: bool
    yawAssist*: bool
    centerlineStart*: bool
    twinStick*: bool
    showGameplayHud*: bool
    showDevOverlay*: bool

  HudDrivetrain* = object
    leftCmd*: float32
    rightCmd*: float32
    leftSpin*: float32
    rightSpin*: float32
    leftSlip*: float32
    rightSlip*: float32
    groundSpeed*: float32
    horizSpeed*: float32
    yawRate*: float32
    slipRatio*: float32
    bellyDrag*: float32
    avgRutUnder*: float32
    turretRelYaw*: float32
    reloadFrac*: float32
    boostActive*: bool
    braking*: bool
    flipped*: bool
    slotIdx*: int32
    isAiDriven*: bool

  DrivetrainHistory* = object
    timeSec*: array[DrivetrainHistLen, float32]
    leftCmdSpd*: array[DrivetrainHistLen, float32]
    rightCmdSpd*: array[DrivetrainHistLen, float32]
    leftSpin*: array[DrivetrainHistLen, float32]
    rightSpin*: array[DrivetrainHistLen, float32]
    fwdSpd*: array[DrivetrainHistLen, float32]
    slipPct*: array[DrivetrainHistLen, float32]
    rutCm*: array[DrivetrainHistLen, float32]
    bellyCm*: array[DrivetrainHistLen, float32]
    diffCmd*: array[DrivetrainHistLen, float32]
    yawRate*: array[DrivetrainHistLen, float32]
    frames*: array[DrivetrainHistLen, int32]
    head*: int32
    count*: int32

  HudTelemetry* = object
    frame*: int32
    rollbacks*: int
    maxRollbackDepth*: int
    carvedTotal*: float32
    maxRut*: float32
    renderAlpha*: float32
    playerPos*: Vec3
    rivalPos*: Vec3
    audioCannons*: uint32
    audioImpacts*: uint32
    frameAdv*: float32
    desyncDetected*: bool

  MenuIntent* = enum
    miNone
    miVsAi
    miSpectate
    miHost
    miJoin

  HudActions* = object
    resetSoilReq*: bool
    menuIntent*: MenuIntent
    rematchReq*: bool
    backToMenuReq*: bool

  HudMenuBufs* = object
    hostIpBuf*: array[64, char]
    portBuf*: array[16, char]
    roomBuf*: array[64, char]

proc copyStrToBuf*(s: string; dst: var openArray[char]) =
  let n = min(s.len, dst.len - 1)
  for i in 0 ..< n: dst[i] = s[i]
  dst[n] = '\0'

proc bufToStr*(src: openArray[char]): string =
  result = ""
  for i in 0 ..< src.len:
    if src[i] == '\0': break
    result.add src[i]

proc initHudMenuBufs*(ip, portStr, room: string): HudMenuBufs =
  result = default(HudMenuBufs)
  copyStrToBuf(ip, result.hostIpBuf)
  copyStrToBuf(portStr, result.portBuf)
  copyStrToBuf(room, result.roomBuf)

proc clampSoilParams*(sp: var SoilParams) =
  sp.sinkageRate = clampF(sp.sinkageRate, 0.002'f32, 0.12'f32)
  sp.bermRatio = clampF(sp.bermRatio, 0.0'f32, 0.60'f32)
  sp.thixotropy = clampF(sp.thixotropy, 0.0'f32, 0.80'f32)
  sp.mudDragScale = clampF(sp.mudDragScale, 0.10'f32, 3.0'f32)
  sp.bellyDragScale = clampF(sp.bellyDragScale, 0.10'f32, 3.0'f32)
  sp.craterRadius = clampF(sp.craterRadius, 1.0'f32, 6.0'f32)
  sp.craterDepth = clampF(sp.craterDepth, 0.10'f32, 2.0'f32)

proc fmtRaceClock*(frame: int32): string =
  let tenths = (int(frame) * 10) div 30
  let totalSec = tenths div 10
  let mins = totalSec div 60
  let secs = totalSec mod 60
  let secPad = if secs < 10: "0" & $secs else: $secs
  $mins & ":" & secPad & "." & $(tenths mod 10)

proc fmtFixed1(v: float32): string =
  let neg = v < 0.0'f32
  let scaled = int(abs(v) * 10.0'f32 + 0.5'f32)
  let sgn = if neg and scaled > 0: "-" else: ""
  sgn & $(scaled div 10) & "." & $(scaled mod 10)

proc fmtSigned1(v: float32): string =
  let scaled = int(abs(v) * 10.0'f32 + 0.5'f32)
  let sgn = if v < 0.0'f32 and scaled > 0: "-" else: "+"
  sgn & $(scaled div 10) & "." & $(scaled mod 10)

proc fmtSigned2(v: float32): string =
  let scaled = int(abs(v) * 100.0'f32 + 0.5'f32)
  let sgn = if v < 0.0'f32 and scaled > 0: "-" else: "+"
  let frac = scaled mod 100
  let fPad = if frac < 10: "0" & $frac else: $frac
  sgn & $(scaled div 100) & "." & fPad

proc computeDrivetrainTelemetry*(rs: RenderState; lastInps: array[2, NetInput];
                                 slot: int; isAiDriven: bool): HudDrivetrain =
  let tk = rs.tanks[slot]
  let inp = lastInps[slot]
  let lCmd = float32(inp.lCmdQ) * 0.001'f32
  let rCmd = float32(inp.rCmdQ) * 0.001'f32
  let fwd = rotVec(tk.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let up = rotVec(tk.q, v3(0.0'f32, 1.0'f32, 0.0'f32))
  let vFwd = dot(tk.vel, fwd)
  let hSpd = float32(sqrt(float64(tk.vel.x * tk.vel.x + tk.vel.z * tk.vel.z)))
  let yawRate = dot(tk.angVel, up)
  let vTrackL = vFwd - yawRate * 1.35'f32
  let vTrackR = vFwd + yawRate * 1.35'f32
  let avgSpin = 0.5'f32 * (abs(tk.leftSpin) + abs(tk.rightSpin))
  let hullYaw = Radians(float32(arctan2(float64(-fwd.z), float64(fwd.x))))
  result = HudDrivetrain(
    leftCmd: lCmd,
    rightCmd: rCmd,
    leftSpin: tk.leftSpin,
    rightSpin: tk.rightSpin,
    leftSlip: tk.leftSpin - vTrackL,
    rightSlip: tk.rightSpin - vTrackR,
    groundSpeed: vFwd,
    horizSpeed: hSpd,
    yawRate: yawRate,
    slipRatio: clampF(abs(avgSpin - hSpd) / MaxTrackSpeed, 0.0'f32, 1.0'f32),
    bellyDrag: tk.bellyDrag,
    avgRutUnder: tk.avgRutUnder,
    turretRelYaw: toF32(angleDiff(tk.turretYaw, hullYaw)),
    reloadFrac: clampF(float32(42'i32 - tk.fireCd) / 42.0'f32, 0.0'f32, 1.0'f32),
    boostActive: (inp.flags and 4'u8) != 0'u8,
    braking: abs(lCmd) < 0.01'f32 and abs(rCmd) < 0.01'f32 and hSpd > 0.35'f32,
    flipped: tk.flipped,
    slotIdx: int32(slot),
    isAiDriven: isAiDriven
  )

proc drivetrainStateLabel*(dt: HudDrivetrain): string =
  if dt.flipped: return "FLIPPED"
  let diff = dt.leftCmd - dt.rightCmd
  let sum = dt.leftCmd + dt.rightCmd
  if dt.braking: return "COAST/BRK"
  if abs(sum) < 0.15'f32 and abs(diff) > 0.20'f32:
    return if diff > 0.0'f32: "PIVOT R" else: "PIVOT L"
  if abs(diff) > 0.25'f32:
    return if diff > 0.0'f32: "STEER R" else: "STEER L"
  if sum > 0.10'f32: return if dt.boostActive: "BOOST FWD" else: "DRIVE FWD"
  if sum < -0.10'f32: return "REVERSE"
  result = "IDLE"

proc rewindDrivetrainHistory*(h: var DrivetrainHistory; minFrame: int32) =
  let cap = int32(DrivetrainHistLen)
  while h.count > 0'i32:
    let lastIdx = (h.head + cap - 1'i32) mod cap
    if h.frames[lastIdx] < minFrame: break
    h.head = lastIdx
    h.count -= 1'i32
  if h.count == 0'i32:
    h.head = 0'i32

proc recordDrivetrainSample*(h: var DrivetrainHistory; frame: int32; dt: HudDrivetrain) =
  let cap = int32(DrivetrainHistLen)
  if h.count > 0'i32:
    let lastIdx = (h.head + cap - 1'i32) mod cap
    if frame <= h.frames[lastIdx]:
      rewindDrivetrainHistory(h, frame)
  let idx = int(h.head)
  h.frames[idx] = frame
  h.timeSec[idx] = float32(frame) * Dt
  h.leftCmdSpd[idx] = dt.leftCmd * MaxTrackSpeed
  h.rightCmdSpd[idx] = dt.rightCmd * MaxTrackSpeed
  h.leftSpin[idx] = dt.leftSpin
  h.rightSpin[idx] = dt.rightSpin
  h.fwdSpd[idx] = dt.groundSpeed
  h.slipPct[idx] = dt.slipRatio * 100.0'f32
  h.rutCm[idx] = clampF(dt.avgRutUnder * 100.0'f32, 0.0'f32, 105.0'f32)
  h.bellyCm[idx] = clampF(dt.bellyDrag * 100.0'f32, 0.0'f32, 105.0'f32)
  h.diffCmd[idx] = dt.leftCmd - dt.rightCmd
  h.yawRate[idx] = dt.yawRate
  h.head = (h.head + 1'i32) mod cap
  if h.count < cap:
    h.count += 1'i32

proc lobbyStatusLabel*(s: NetSession): string =
  case s.phase
  of npMenu: "Main Menu"
  of npOffline: "Offline (PPO / Sandbox)"
  of npWaitingForPeer: "Waiting for peer (" & $(s.waitRemainingMs div 1000'i32) & "s)"
  of npConnecting: "Connecting to host (" & $(s.connRemainingMs div 1000'i32) & "s)"
  of npCountdown: "MATCH COUNTDOWN: " & $s.cdSecondsLeft
  of npActive: "ENet Rollback ACTIVE (P" & $(int(s.localPlayer) + 1) & ")"
  of npFinished: "RACE FINISHED (Winner: P" & $(int(s.finWinner) + 1) & ")"
  of npTimedOut: "Timed out: " & s.reason

when defined(hud):
  proc drawLobbyModalContent(session: NetSession) =
    case session.phase
    of npWaitingForPeer:
      let sec = session.waitRemainingMs div 1000'i32
      let tenth = (session.waitRemainingMs mod 1000'i32) div 100'i32
      var h1 = "HOSTING MATCH - WAITING FOR PEER..."
      var h2 = "Timeout remaining: " & $sec & "." & $tenth & " s"
      var h3 = "Protocol: ENet UDP v" & $NetProtoVersion & " | 30 Hz Memcpy Rollback"
      var h4 = "Render thread: LIVE (non-blocking .passive coroutine)"
      var h5 = "Slot P1: Olive (Host)  |  Slot P2: Cobalt (Waiting...)"
      igTextUnformatted(toCString(h1)); igSeparator()
      igTextUnformatted(toCString(h2)); igTextUnformatted(toCString(h3))
      igTextUnformatted(toCString(h4)); igSeparator()
      igTextUnformatted(toCString(h5))
    of npConnecting:
      let sec = session.connRemainingMs div 1000'i32
      let tenth = (session.connRemainingMs mod 1000'i32) div 100'i32
      var h1 = "JOINING HOST - ENET HANDSHAKE..."
      var h2 = "Timeout remaining: " & $sec & "." & $tenth & " s"
      var h3 = "Render thread: LIVE (non-blocking .passive coroutine)"
      igTextUnformatted(toCString(h1)); igSeparator()
      igTextUnformatted(toCString(h2)); igTextUnformatted(toCString(h3))
    of npCountdown:
      var h1 = "PEER CONNECTED! MATCH STARTING IN " & $session.cdSecondsLeft & "..."
      var h2 = "ENet UDP Keepalive: ACTIVE (non-blocking 0 ms poll)"
      var h3 = "State Snapshot: 49.3 KB flat ClientWorld (1.2 us memcpy)"
      var h4 = "Slot P1: Olive (Host)  vs  Slot P2: Cobalt (Join)"
      var h5 = "Simulation paused until GO - 3D arena live underneath"
      igTextUnformatted(toCString(h1)); igSeparator()
      igTextUnformatted(toCString(h2)); igTextUnformatted(toCString(h3)); igSeparator()
      igTextUnformatted(toCString(h4)); igTextUnformatted(toCString(h5))
    of npTimedOut:
      var h1 = "LOBBY TIMED OUT"
      var h2 = "Reason: " & session.reason
      igTextUnformatted(toCString(h1)); igSeparator()
      igTextUnformatted(toCString(h2))
    of npMenu, npOffline, npActive, npFinished:
      discard

  proc drawMainMenuModal(bufs: var HudMenuBufs; actions: var HudActions; tw, th: uint32) =
    let mw = 460.0'f32
    let mh = 275.0'f32
    igSetNextWindowPos((float32(tw) - mw) * 0.5'f32, (float32(th) - mh) * 0.5'f32)
    igSetNextWindowSize(mw, mh)
    uiWindow("Tank3D RL - Main Menu (Nimony 6.0.0)"):
      var title = "6-DOF Bekker-Wong Tracked Tank Racing"
      igTextUnformatted(toCString(title))
      igSeparator()
      if igButton("Race vs PPO AI"): actions.menuIntent = miVsAi
      igSameLine()
      if igButton("Spectate AI vs AI"): actions.menuIntent = miSpectate
      igSeparator()
      var netHdr = "2-Peer ENet UDP Rollback Match (Proto v" & $NetProtoVersion & ")"
      igTextUnformatted(toCString(netHdr))
      discard igInputText("Host IP", addr bufs.hostIpBuf[0], csize_t(bufs.hostIpBuf.len))
      discard igInputText("UDP Port", addr bufs.portBuf[0], csize_t(bufs.portBuf.len))
      discard igInputText("Room Code", addr bufs.roomBuf[0], csize_t(bufs.roomBuf.len))
      if igButton("Host ENet Match"): actions.menuIntent = miHost
      igSameLine()
      if igButton("Join ENet Match"): actions.menuIntent = miJoin

  proc drawFinishedModal(session: NetSession; rs: RenderState;
                         actions: var HudActions; tw, th: uint32) =
    if session.phase != npFinished: return
    let mw = 460.0'f32
    let mh = 230.0'f32
    igSetNextWindowPos((float32(tw) - mw) * 0.5'f32, (float32(th) - mh) * 0.5'f32)
    igSetNextWindowSize(mw, mh)
    uiWindow("Race Finished - Podium"):
      let wName = if session.finWinner == 0'u8: "P1 (Olive)" else: "P2 (Cobalt)"
      var h1 = "WINNER: " & wName & "  |  Time: " & fmtRaceClock(session.finFrames[int(session.finWinner)])
      var h2 = "Soil Carved: " & $int(rs.carvedTotal) & " m3  |  Max Rut: " & $int(rs.maxRut * 100.0'f32) & " cm"
      igTextUnformatted(toCString(h1))
      igTextUnformatted(toCString(h2))
      igSeparator()
      if session.finOnline:
        var st = "Rematch Ready: P1=" & (if session.finRematchReady[0]: "YES" else: "...") &
                 "  |  P2=" & (if session.finRematchReady[1]: "YES" else: "...")
        igTextUnformatted(toCString(st))
      if igButton("Rematch"): actions.rematchReq = true
      igSameLine()
      if igButton("Back to Menu"): actions.backToMenuReq = true

  # --- Gameplay HUD (Frameless translucent glass, click-through NoInputs) ----

  proc drawTopRaceBanner(rs: RenderState; dt: HudDrivetrain; localSlot: int; tw: uint32) =
    let bw = 448.0'f32
    let x = (float32(tw) - bw) * 0.5'f32
    uiGameplayHud("##gameplay_race_hud", x, 12.0'f32, bw, 32.0'f32, 0.72'f32):
      let myG = int(rs.tanks[localSlot].gateIdx)
      let rvG = int(rs.tanks[1 - localSlot].gateIdx)
      let lap = min(NumLaps, (myG div NumCps) + 1)
      let delta = myG - rvG
      let dStr = if delta >= 0: "+" & $delta else: $delta
      var roleTag = if dt.isAiDriven: "AI" elif localSlot == 0: "P1" else: "P2"
      if delta >= 0:
        igTextColoredRGBA(0.20'f32, 0.88'f32, 0.58'f32, 1.0'f32, toCString(roleTag))
      else:
        igTextColoredRGBA(0.98'f32, 0.75'f32, 0.18'f32, 1.0'f32, toCString(roleTag))
      igSameLine()
      var line = "| LAP " & $lap & "/" & $NumLaps & " | GATE " & $myG & "/" & $TotalGates &
                 " | TIME " & fmtRaceClock(rs.frame) & " | SPLIT " & dStr & "g"
      igTextColoredRGBA(0.93'f32, 0.96'f32, 1.0'f32, 0.96'f32, toCString(line))
    if dt.flipped or dt.bellyDrag > 0.08'f32:
      uiGameplayHud("##gameplay_warn_pill", x, 48.0'f32, bw, 28.0'f32, 0.82'f32):
        if dt.flipped:
          var w = "TANK FLIPPED - Press [F] to upright!"
          igTextColoredRGBA(0.99'f32, 0.36'f32, 0.36'f32, 1.0'f32, toCString(w))
        else:
          var w = "BELLY DRAG (" & $int(dt.bellyDrag * 100.0'f32) & " cm) - Hold Shift or press [F]"
          igTextColoredRGBA(0.99'f32, 0.76'f32, 0.18'f32, 1.0'f32, toCString(w))

  proc drawDrivetrainHeader(dt: HudDrivetrain) =
    let kmh = int(dt.horizSpeed * 3.6'f32 + 0.5'f32)
    let stateTag = drivetrainStateLabel(dt)
    var topLine = "DRIVETRAIN  |  " & fmtFixed1(dt.horizSpeed) & " m/s (" & $kmh &
                  " km/h)  |  YAW " & fmtSigned1(dt.yawRate) & " r/s"
    igTextColoredRGBA(0.92'f32, 0.96'f32, 1.0'f32, 1.0'f32, toCString(topLine))
    var subLine = "Mode: " & stateTag & "  |  Fwd " & fmtSigned1(dt.groundSpeed) & " m/s"
    if dt.flipped:
      igTextColoredRGBA(0.98'f32, 0.35'f32, 0.35'f32, 1.0'f32, toCString(subLine))
    elif dt.bellyDrag > 0.08'f32:
      igTextColoredRGBA(0.98'f32, 0.75'f32, 0.14'f32, 1.0'f32, toCString(subLine))
    else:
      igTextColoredRGBA(0.49'f32, 0.83'f32, 0.99'f32, 0.95'f32, toCString(subLine))

  proc drawDrivetrainMeters(dt: HudDrivetrain) =
    let diffCmd = clampF((dt.leftCmd - dt.rightCmd) * 0.5'f32, -1.0'f32, 1.0'f32)
    var diffLbl = "DIFF (L-R) " & fmtSigned2(dt.leftCmd - dt.rightCmd) &
                  " | SLIP " & $int(dt.slipRatio * 100.0'f32 + 0.5'f32) & "%"
    igDrawBipolarBar(diffCmd, -1.0'f32, 16.0'f32, toCString(diffLbl),
                     0.22'f32, 0.74'f32, 0.97'f32, 0.96'f32, 0.62'f32, 0.04'f32)

    var heLbl = if dt.reloadFrac >= 0.99'f32: "HE CANNON READY"
                else: "HE RELOAD " & $int(dt.reloadFrac * 100.0'f32) & "%"
    heLbl.add " | RUT " & $int(dt.avgRutUnder * 100.0'f32) & "cm | BELLY " &
              $int(dt.bellyDrag * 100.0'f32) & "cm"
    igProgressBarColored(dt.reloadFrac, -1.0'f32, 15.0'f32, toCString(heLbl),
                         0.96'f32, 0.75'f32, 0.18'f32, 0.90'f32)

  proc drawGameplayDrivetrainHud(dt: HudDrivetrain; hist: var DrivetrainHistory; th: uint32) =
    let mw = 408.0'f32
    let mh = 342.0'f32
    let y = max(76.0'f32, float32(th) - mh - 16.0'f32)
    uiGameplayHud("##gameplay_drivetrain", 16.0'f32, y, mw, mh, 0.74'f32):
      drawDrivetrainHeader(dt)
      igDrawDrivetrainPanel(
        dt.leftCmd, dt.rightCmd, dt.leftSpin, dt.rightSpin, MaxTrackSpeed,
        dt.leftSlip, dt.rightSlip, dt.turretRelYaw, dt.bellyDrag, dt.avgRutUnder,
        dt.flipped, dt.boostActive, dt.slotIdx == 1'i32
      )
      igPlotDrivetrainActuation(
        cast[ptr cfloat](addr hist.timeSec[0]),
        cast[ptr cfloat](addr hist.leftCmdSpd[0]),
        cast[ptr cfloat](addr hist.rightCmdSpd[0]),
        cast[ptr cfloat](addr hist.leftSpin[0]),
        cast[ptr cfloat](addr hist.rightSpin[0]),
        cast[ptr cfloat](addr hist.fwdSpd[0]),
        cint(hist.count), cint(hist.head), cint(DrivetrainHistLen),
        cfloat(MaxTrackSpeed), 6.0'f32, 132.0'f32, false
      )
      drawDrivetrainMeters(dt)

  proc drawControlHintPill(tuning: HudTuning; tw, th: uint32) =
    if tuning.showDevOverlay: return
    let pw = 368.0'f32
    let ph = 28.0'f32
    let x = max(16.0'f32, float32(tw) - pw - 16.0'f32)
    let y = max(16.0'f32, float32(th) - ph - 16.0'f32)
    uiGameplayHud("##gameplay_hints", x, y, pw, ph, 0.62'f32):
      var hint = "WASD Drive | LMB HE | [C] Cam | [H] HUD | [F3] Dev"
      igTextColoredRGBA(0.70'f32, 0.80'f32, 0.90'f32, 0.88'f32, toCString(hint))

  proc drawGameplayHud(rs: RenderState; dt: HudDrivetrain; hist: var DrivetrainHistory;
                       tuning: HudTuning; localSlot: int; tw, th: uint32) =
    if not tuning.showGameplayHud: return
    drawTopRaceBanner(rs, dt, localSlot, tw)
    drawGameplayDrivetrainHud(dt, hist, th)
    drawControlHintPill(tuning, tw, th)

  # --- Debug / Dev Menus (Titled interactive tool windows, [F3] / --dev-hud) -

  proc drawDevInspector(session: NetSession; tuning: var HudTuning;
                        telem: var HudTelemetry; soilParams: var SoilParams;
                        actions: var HudActions) =
    uiDevWindow("[DEV] Inspector & Soil Sandbox [F3]", 14.0'f32, 14.0'f32, 365.0'f32, 336.0'f32):
      var phaseLine = "Net: " & lobbyStatusLabel(session)
      igTextUnformatted(toCString(phaseLine)); igSeparator()
      inspect("Tuning", tuning); igSeparator()
      inspect("Telemetry", telem); igSeparator()
      if session.phase == npOffline:
        inspect("Soil Physics (Offline)", soilParams)
        clampSoilParams(soilParams)
        if igButton("Reset Track & Soil Defaults"): actions.resetSoilReq = true
      else:
        inspectReadOnly("Soil Physics (Locked)", soilParams)

  proc drawDevDiagnostics(hist: var DrivetrainHistory; tw, th: uint32) =
    let mw = 436.0'f32
    let mh = 332.0'f32
    let x = max(14.0'f32, float32(tw) - mw - 14.0'f32)
    let y = max(76.0'f32, float32(th) - mh - 14.0'f32)
    uiDevWindow("[DEV] Soil, Slip & Yaw Diagnostics (ImPlot)", x, y, mw, mh):
      igPlotDrivetrainSoilSlip(
        cast[ptr cfloat](addr hist.timeSec[0]),
        cast[ptr cfloat](addr hist.slipPct[0]),
        cast[ptr cfloat](addr hist.rutCm[0]),
        cast[ptr cfloat](addr hist.bellyCm[0]),
        cint(hist.count), cint(hist.head), cint(DrivetrainHistLen),
        6.0'f32, 142.0'f32, true
      )
      igPlotDevYawDiff(
        cast[ptr cfloat](addr hist.timeSec[0]),
        cast[ptr cfloat](addr hist.diffCmd[0]),
        cast[ptr cfloat](addr hist.yawRate[0]),
        cint(hist.count), cint(hist.head), cint(DrivetrainHistLen),
        6.0'f32, 142.0'f32
      )

proc prepareClientHud*(headless: bool; cmd: ptr SDL_GPUCommandBuffer; tw, th: uint32;
                       rs: RenderState; localSlot: int;
                       tuning: var HudTuning; telem: var HudTelemetry;
                       drivetrain: HudDrivetrain; dtHist: var DrivetrainHistory;
                       soilParams: var SoilParams; menuBufs: var HudMenuBufs;
                       session: NetSession; actions: var HudActions) =
  actions = default(HudActions)
  when defined(hud):
    igNewFrame(headless, cint(tw), cint(th))
    if tuning.showDevOverlay:
      drawDevInspector(session, tuning, telem, soilParams, actions)
      drawDevDiagnostics(dtHist, tw, th)

    case session.phase
    of npMenu:
      drawMainMenuModal(menuBufs, actions, tw, th)
    of npOffline, npActive:
      drawGameplayHud(rs, drivetrain, dtHist, tuning, localSlot, tw, th)
    of npWaitingForPeer, npConnecting, npCountdown, npTimedOut:
      let mw = 480.0'f32
      let mh = 210.0'f32
      igSetNextWindowPos((float32(tw) - mw) * 0.5'f32, (float32(th) - mh) * 0.5'f32)
      igSetNextWindowSize(mw, mh)
      uiWindow("ENet Rollback Match Lobby (.passive)"):
        drawLobbyModalContent(session)
    of npFinished:
      drawGameplayHud(rs, drivetrain, dtHist, tuning, localSlot, tw, th)
      drawFinishedModal(session, rs, actions, tw, th)
    igPrepareDrawData(cmd)
  else:
    discard headless; discard cmd; discard tw; discard th; discard rs; discard localSlot
    discard tuning; discard telem; discard drivetrain; discard dtHist
    discard soilParams; discard menuBufs; discard session
