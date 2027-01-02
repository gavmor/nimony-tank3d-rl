# Exhaustive `NetSession` Sum Type & Frame-Driven `{.passive.}` Match Lobby
# Strict non-nil pointers (zero `lenientnils`):
#   - `NetPhase` + `NetSession` encode the exact handles valid in each phase so
#     invalid states (reading `peer` while offline/waiting) are unrepresentable.
#   - `runHostLobby`, `runJoinLobby`, and `runCountdown` are straight-line
#     `{.passive.}` coroutines parked once per 30 Hz sim tick via `delay()` +
#     `suspend()`, keeping SDL3/Vulkan rendering & ImGui 100% non-blocking.

import std / syncio
import engine/net/enet

const
  TickMs* = 33'i32  # ~30 Hz fixed simulation step
  NetProtoVersion* = 1'u32
  DefaultRoomCode* = "public"
  DisconnectBadRoomToken* = 0xBAD00001'u32
  RematchMagic* = 0x52454D31'u32  # "REM1" on reliable channel 1

func computeRoomToken*(passphrase: string): uint32 =
  ## Deterministic FNV-1a 32-bit handshake token mixing protocol version and room code.
  var h = 2166136261'u32 xor NetProtoVersion
  h = h * 16777619'u32
  for i in 0 ..< passphrase.len:
    h = h xor uint32(ord(passphrase[i]))
    h = h * 16777619'u32
  result = if h == 0'u32: 1'u32 else: h

# --- 1. Exhaustive NetSession Sum Type (Strict Non-Nil Handles) ------------

type
  NetPhase* = enum
    npMenu
    npOffline
    npWaitingForPeer
    npConnecting
    npCountdown
    npActive
    npFinished
    npTimedOut
    npAborted

  NetSession* = object
    case phase*: NetPhase
    of npMenu, npOffline:
      discard
    of npWaitingForPeer:
      hostWait*: ptr ENetHost
      waitRemainingMs*: int32
    of npConnecting:
      hostConn*: ptr ENetHost
      connectingPeer*: ptr ENetPeer
      connRemainingMs*: int32
    of npCountdown:
      cdHost*: ptr ENetHost
      cdPeer*: ptr ENetPeer
      cdSecondsLeft*: int32
    of npActive:
      host*: ptr ENetHost
      peer*: ptr ENetPeer
      localPlayer*: uint8
    of npFinished:
      finWinner*: uint8
      finFrames*: array[2, int32]
      finOnline*: bool
      finLocalPlayer*: uint8
      finHost*: nil ptr ENetHost
      finPeer*: nil ptr ENetPeer
      finRematchReady*: array[2, bool]
    of npTimedOut:
      reason*: string
    of npAborted:
      abortFrame*: int32
      abortReason*: string

# --- 2. Frame Scheduler (`nextTick` + `stepScheduler`) ---------------------

type
  TickScheduler* = object
    pending*: Continuation  # Parked until the next 30 Hz sim tick

proc nextTick*(sched: ptr TickScheduler) {.passive.} =
  ## Capture resumption point and park until the main loop calls `stepScheduler`.
  ## Kept as `proc` (not `func`) per Nimony 6.0 CPS proc-pointer rules.
  sched[].pending = delay()
  suspend()

proc stepScheduler*(sched: var TickScheduler) =
  ## Resumes the parked `.passive` coroutine and trampolines internal passive-to-passive
  ## handoffs until the coroutine parks at the next `suspend()` or finishes.
  if sched.pending.fn != nil:
    var cur = sched.pending
    sched.pending = default(Continuation)
    while not stopping(cur):
      cur = advance(cur)

# --- 3. Linear `{.passive.}` Lobby, Timeout, Countdown & Rematch -----------

proc disconnectReasonText(data: uint32; fallback: string): string =
  if data == DisconnectBadRoomToken:
    "Invalid room code or protocol mismatch"
  else:
    fallback

proc rejectExtraPeer*(ev: ENetEvent; selectedPeer: ptr ENetPeer) {.inline.} =
  ## Immediately rejects any ENet peer other than `selectedPeer` without letting it affect the match.
  let ep = ev.peer
  if ep != nil and ep != selectedPeer:
    enet_peer_disconnect_now(ep, DisconnectBadRoomToken)

proc abortActiveSession*(s: var NetSession; frame: int32; reason: string) =
  ## Cleanly tears down an active ENet session and enters `npAborted` with an explicit frame and reason.
  if s.phase == npActive:
    enet_peer_disconnect(s.peer, 0'u32)
    enet_host_flush(s.host)
    enet_host_destroy(s.host)
    enet_deinitialize()
  s = NetSession(phase: npAborted, abortFrame: frame, abortReason: reason)

proc handleCountdownEvent(ev: ENetEvent; peer: ptr ENetPeer; msg: var string): bool =
  ## Returns true only when the selected `peer` disconnects during countdown.
  if ev.`type` == ENET_EVENT_TYPE_CONNECT:
    rejectExtraPeer(ev, peer)
  elif ev.`type` == ENET_EVENT_TYPE_DISCONNECT:
    if ev.peer == peer:
      msg = disconnectReasonText(ev.data, "Peer dropped during countdown")
      return true
  elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
    let pkt = ev.packet
    if pkt != nil: enet_packet_destroy(pkt)
    rejectExtraPeer(ev, peer)
  result = false

proc runCountdown*(sched: ptr TickScheduler; session: ptr NetSession;
                   host: ptr ENetHost; peer: ptr ENetPeer;
                   localPlayer: uint8;
                   countdownSecs: int32 = 3'i32;
                   ticksPerSec: int32 = 30'i32) {.passive.} =
  var sec = countdownSecs
  while sec >= 1'i32:
    session[] = NetSession(
      phase: npCountdown, cdHost: host, cdPeer: peer, cdSecondsLeft: sec
    )
    for _ in 0 ..< int(ticksPerSec):
      var ev = default(ENetEvent)
      while enet_host_service(host, addr ev, 0'u32) > 0:
        var msg = ""
        if handleCountdownEvent(ev, peer, msg):
          enet_host_destroy(host)
          enet_deinitialize()
          session[] = NetSession(phase: npTimedOut, reason: msg)
          return
      nextTick(sched)
    sec -= 1'i32

  echo "ENet CONNECTED! Starting deterministic 30 Hz rollback match."
  session[] = NetSession(phase: npActive, host: host, peer: peer, localPlayer: localPlayer)

proc runHostLobby*(sched: ptr TickScheduler; session: ptr NetSession;
                   host: ptr ENetHost; timeoutMs: int32 = 15_000'i32;
                   countdownSecs: int32 = 3'i32;
                   ticksPerSec: int32 = 30'i32;
                   expectedToken: uint32 = computeRoomToken(DefaultRoomCode)) {.passive.} =
  var elapsed = 0'i32
  while elapsed < timeoutMs:
    session[] = NetSession(
      phase: npWaitingForPeer, hostWait: host, waitRemainingMs: timeoutMs - elapsed
    )
    var ev = default(ENetEvent)
    while enet_host_service(host, addr ev, 0'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        let peer = ev.peer
        if peer != nil:
          if ev.data != expectedToken:
            echo "ENet HOST rejected peer: invalid room token or protocol mismatch"
            enet_peer_disconnect(peer, DisconnectBadRoomToken)
            enet_host_flush(host)
          else:
            runCountdown(sched, session, host, peer, localPlayer = 0'u8,
                         countdownSecs = countdownSecs, ticksPerSec = ticksPerSec)
            return
      elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
        let pkt = ev.packet
        if pkt != nil: enet_packet_destroy(pkt)
    nextTick(sched)
    elapsed += TickMs

  enet_host_destroy(host)
  enet_deinitialize()
  session[] = NetSession(phase: npTimedOut, reason: "No peer joined in time")

type
  JoinEventAction = enum
    jeaIgnore, jeaConnected, jeaDisconnected

proc handleJoinEvent(ev: ENetEvent; peer: ptr ENetPeer; msg: var string): JoinEventAction =
  result = jeaIgnore
  if ev.`type` == ENET_EVENT_TYPE_CONNECT:
    let connPeer = ev.peer
    if connPeer != nil and connPeer != peer:
      enet_peer_disconnect_now(connPeer, DisconnectBadRoomToken)
    else:
      result = jeaConnected
  elif ev.`type` == ENET_EVENT_TYPE_DISCONNECT:
    if ev.peer == nil or ev.peer == peer:
      msg = disconnectReasonText(ev.data, "Disconnected by host during handshake")
      result = jeaDisconnected
  elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
    let pkt = ev.packet
    if pkt != nil: enet_packet_destroy(pkt)

proc runJoinLobby*(sched: ptr TickScheduler; session: ptr NetSession;
                   host: ptr ENetHost; peer: ptr ENetPeer;
                   timeoutMs: int32 = 10_000'i32;
                   countdownSecs: int32 = 3'i32;
                   ticksPerSec: int32 = 30'i32) {.passive.} =
  var elapsed = 0'i32
  while elapsed < timeoutMs:
    session[] = NetSession(
      phase: npConnecting, hostConn: host, connectingPeer: peer, connRemainingMs: timeoutMs - elapsed
    )
    var ev = default(ENetEvent)
    while enet_host_service(host, addr ev, 0'u32) > 0:
      var msg = ""
      let act = handleJoinEvent(ev, peer, msg)
      if act == jeaConnected:
        runCountdown(sched, session, host, peer, localPlayer = 1'u8,
                     countdownSecs = countdownSecs, ticksPerSec = ticksPerSec)
        return
      elif act == jeaDisconnected:
        enet_host_destroy(host)
        enet_deinitialize()
        session[] = NetSession(phase: npTimedOut, reason: msg)
        return
    nextTick(sched)
    elapsed += TickMs

  enet_peer_reset(peer)
  enet_host_destroy(host)
  enet_deinitialize()
  session[] = NetSession(phase: npTimedOut, reason: "Connection to host timed out")

proc sendRematchSignal*(s: var NetSession) =
  if s.phase != npFinished: return
  s.finRematchReady[int(s.finLocalPlayer)] = true
  let h = s.finHost
  let p = s.finPeer
  if s.finOnline and h != nil and p != nil:
    var magic = RematchMagic
    let pkt = enet_packet_create(addr magic, uint(sizeof(uint32)), ENET_PACKET_FLAG_RELIABLE)
    if pkt != nil:
      if enet_peer_send(p, 1'u8, pkt) < 0:
        enet_packet_destroy(pkt)
        echo "WARN: enet_peer_send failed for rematch signal"
      else:
        enet_host_flush(h)

proc handleFinishedEvent(s: var NetSession; ev: ENetEvent; p: ptr ENetPeer): bool =
  ## Processes one ENet event during `npFinished`. Returns true if the selected peer disconnected.
  if ev.`type` == ENET_EVENT_TYPE_CONNECT:
    rejectExtraPeer(ev, p)
  elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
    let pkt = ev.packet
    if pkt != nil:
      if ev.peer == p:
        let pData = pkt.data
        if pData != nil and int(pkt.dataLength) == sizeof(uint32):
          let magic = cast[ptr uint32](pData)[]
          if magic == RematchMagic:
            s.finRematchReady[1 - int(s.finLocalPlayer)] = true
      else:
        rejectExtraPeer(ev, p)
      enet_packet_destroy(pkt)
  elif ev.`type` == ENET_EVENT_TYPE_DISCONNECT:
    if ev.peer == p:
      return true
  result = false

proc pollFinishedRematch*(s: var NetSession; sched: ptr TickScheduler;
                          sessionPtr: ptr NetSession; cdTicksPerSec: int32): bool =
  ## Polls reliable channel 1 during `npFinished`. Returns true only when the session
  ## immediately entered a playable rematch phase (`npOffline` or `npActive`); online
  ## multi-tick countdowns remain in `npCountdown` and reset on `npCountdown -> npActive`
  ## so a peer disconnect during countdown never triggers a rematch reset.
  if s.phase != npFinished: return false
  if not s.finOnline:
    if s.finRematchReady[0]:
      s = NetSession(phase: npOffline)
      return true
    return false
  let h = s.finHost
  let p = s.finPeer
  if h == nil or p == nil: return false
  var ev = default(ENetEvent)
  while enet_host_service(h, addr ev, 0'u32) > 0:
    if handleFinishedEvent(s, ev, p):
      enet_host_destroy(h); enet_deinitialize()
      s = NetSession(phase: npTimedOut, reason: "Peer left after race finish")
      return false
  if s.finRematchReady[0] and s.finRematchReady[1]:
    let lp = s.finLocalPlayer
    sched[].pending = delay(runCountdown(sched, sessionPtr, h, p, lp, 3'i32, cdTicksPerSec))
    stepScheduler(sched[])
    return s.phase == npActive
  result = false

proc shutdownSession*(s: var NetSession) =
  case s.phase
  of npMenu, npOffline, npTimedOut, npAborted:
    discard
  of npWaitingForPeer:
    enet_host_destroy(s.hostWait); enet_deinitialize()
  of npConnecting:
    enet_peer_reset(s.connectingPeer); enet_host_destroy(s.hostConn); enet_deinitialize()
  of npCountdown:
    enet_peer_disconnect(s.cdPeer, 0'u32); enet_host_flush(s.cdHost)
    enet_host_destroy(s.cdHost); enet_deinitialize()
  of npActive:
    enet_peer_disconnect(s.peer, 0'u32); enet_host_flush(s.host)
    enet_host_destroy(s.host); enet_deinitialize()
  of npFinished:
    let h = s.finHost
    let p = s.finPeer
    if s.finOnline and h != nil:
      if p != nil: enet_peer_disconnect(p, 0'u32)
      enet_host_flush(h); enet_host_destroy(h); enet_deinitialize()
  s = NetSession(phase: npOffline)
