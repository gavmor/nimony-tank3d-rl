# Client HUD Types + Compile-Time Strippable Dear ImGui UI (#7 Soil Sandbox, #2 Main Menu & Match Loop)
# `cimgui` is imported and linked ONLY when `-d:hud` is defined.

import tank3d_core, client_sim, match_coro, sdl3_gpu
when defined(hud):
  import cimgui

type
  HudTuning* = object
    chaseDist*: float32
    orbitPitch*: float32
    smoothingRate*: float32
    mouseSteer*: bool
    yawAssist*: bool
    centerlineStart*: bool
    twinStick*: bool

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

  proc drawTopRaceBanner(rs: RenderState; localSlot: int; tw: uint32) =
    let bw = 420.0'f32
    igSetNextWindowPos((float32(tw) - bw) * 0.5'f32, 12.0'f32)
    igSetNextWindowSize(bw, 56.0'f32)
    uiWindow("Race HUD"):
      let myG = int(rs.tanks[localSlot].gateIdx)
      let rvG = int(rs.tanks[1 - localSlot].gateIdx)
      let lap = min(NumLaps, (myG div NumCps) + 1)
      let delta = myG - rvG
      let dStr = if delta >= 0: "+" & $delta else: $delta
      var line = "Lap " & $lap & "/" & $NumLaps & " | Gate " & $myG & "/" & $TotalGates &
                 " | Time " & fmtRaceClock(rs.frame) & " | Split " & dStr & "g"
      igTextUnformatted(toCString(line))

proc beginClientHud*(headless: bool; tw, th: uint32;
                     rs: RenderState; localSlot: int;
                     tuning: var HudTuning; telem: var HudTelemetry;
                     soilParams: var SoilParams; menuBufs: var HudMenuBufs;
                     session: NetSession; actions: var HudActions) =
  actions = default(HudActions)
  when defined(hud):
    igNewFrame(headless, cint(tw), cint(th))
    igSetNextWindowPos(14.0'f32, 14.0'f32)
    igSetNextWindowSize(365.0'f32, 540.0'f32)
    uiWindow("Tank3D Live Inspector (fieldPairs)"):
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

    case session.phase
    of npMenu:
      drawMainMenuModal(menuBufs, actions, tw, th)
    of npOffline, npActive:
      drawTopRaceBanner(rs, localSlot, tw)
    of npWaitingForPeer, npConnecting, npCountdown, npTimedOut:
      let mw = 480.0'f32
      let mh = 210.0'f32
      igSetNextWindowPos((float32(tw) - mw) * 0.5'f32, (float32(th) - mh) * 0.5'f32)
      igSetNextWindowSize(mw, mh)
      uiWindow("ENet Rollback Match Lobby (.passive)"):
        drawLobbyModalContent(session)
    of npFinished:
      drawTopRaceBanner(rs, localSlot, tw)
      drawFinishedModal(session, rs, actions, tw, th)
  else:
    discard headless; discard tw; discard th; discard rs; discard localSlot
    discard tuning; discard telem; discard soilParams; discard menuBufs; discard session

proc endClientHud*(cmd: ptr SDL_GPUCommandBuffer) =
  when defined(hud):
    igPrepareDrawData(cmd)
  else:
    discard cmd

proc prepareClientHud*(headless: bool; cmd: ptr SDL_GPUCommandBuffer; tw, th: uint32;
                       rs: RenderState; localSlot: int;
                       tuning: var HudTuning; telem: var HudTelemetry;
                       soilParams: var SoilParams; menuBufs: var HudMenuBufs;
                       session: NetSession; actions: var HudActions) =
  beginClientHud(headless, tw, th, rs, localSlot, tuning, telem, soilParams, menuBufs, session, actions)
  endClientHud(cmd)
