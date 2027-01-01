# Exhaustive `NetSession` Sum Type & Frame-Driven `{.passive.}` Match Lobby
# Strict non-nil pointers (zero `lenientnils`):
#   - `NetPhase` + `NetSession` encode the exact handles valid in each phase so
#     invalid states (reading `peer` while offline/waiting) are unrepresentable.
#   - `runHostLobby`, `runJoinLobby`, and `runCountdown` are straight-line
#     `{.passive.}` coroutines parked once per 30 Hz sim tick via `delay()` +
#     `suspend()`, keeping SDL3/Vulkan rendering & ImGui 100% non-blocking.

import std / syncio
import enet

const
  TickMs* = 33'i32  # ~30 Hz fixed simulation step

# --- 1. Exhaustive NetSession Sum Type (Strict Non-Nil Handles) ------------

type
  NetPhase* = enum
    npOffline
    npWaitingForPeer
    npConnecting
    npCountdown
    npActive
    npTimedOut

  NetSession* = object
    case phase*: NetPhase
    of npOffline:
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
    of npTimedOut:
      reason*: string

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

# --- 3. Linear `{.passive.}` Lobby, Timeout & 3-2-1 Countdown --------------

proc runCountdown*(sched: ptr TickScheduler; session: ptr NetSession;
                   host: ptr ENetHost; peer: ptr ENetPeer;
                   localPlayer: uint8;
                   countdownSecs: int32 = 3'i32;
                   ticksPerSec: int32 = 30'i32) {.passive.} =
  var sec = countdownSecs
  while sec >= 1'i32:
    session[] = NetSession(
      phase: npCountdown,
      cdHost: host,
      cdPeer: peer,
      cdSecondsLeft: sec
    )
    # Hold each countdown second while keeping ENet alive (strictly non-blocking)
    for _ in 0 ..< int(ticksPerSec):
      var ev = default(ENetEvent)
      while enet_host_service(host, addr ev, 0'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_DISCONNECT:
          enet_host_destroy(host)
          enet_deinitialize()
          session[] = NetSession(phase: npTimedOut, reason: "Peer dropped during countdown")
          return
        if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
          let pkt = ev.packet
          if pkt != nil:
            enet_packet_destroy(pkt)
      nextTick(sched)
    sec -= 1'i32

  echo "ENet CONNECTED! Starting deterministic 30 Hz rollback match."
  session[] = NetSession(
    phase: npActive,
    host: host,
    peer: peer,
    localPlayer: localPlayer
  )

proc runHostLobby*(sched: ptr TickScheduler; session: ptr NetSession;
                   host: ptr ENetHost; timeoutMs: int32 = 15_000'i32;
                   countdownSecs: int32 = 3'i32;
                   ticksPerSec: int32 = 30'i32) {.passive.} =
  var elapsed = 0'i32
  while elapsed < timeoutMs:
    session[] = NetSession(
      phase: npWaitingForPeer,
      hostWait: host,
      waitRemainingMs: timeoutMs - elapsed
    )
    var ev = default(ENetEvent)
    while enet_host_service(host, addr ev, 0'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        let peer = ev.peer
        if peer != nil:
          runCountdown(sched, session, host, peer, localPlayer = 0'u8,
                       countdownSecs = countdownSecs, ticksPerSec = ticksPerSec)
          return
    nextTick(sched)
    elapsed += TickMs

  enet_host_destroy(host)
  enet_deinitialize()
  session[] = NetSession(phase: npTimedOut, reason: "No peer joined in time")

proc runJoinLobby*(sched: ptr TickScheduler; session: ptr NetSession;
                   host: ptr ENetHost; peer: ptr ENetPeer;
                   timeoutMs: int32 = 10_000'i32;
                   countdownSecs: int32 = 3'i32;
                   ticksPerSec: int32 = 30'i32) {.passive.} =
  var elapsed = 0'i32
  while elapsed < timeoutMs:
    session[] = NetSession(
      phase: npConnecting,
      hostConn: host,
      connectingPeer: peer,
      connRemainingMs: timeoutMs - elapsed
    )
    var ev = default(ENetEvent)
    while enet_host_service(host, addr ev, 0'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        let connPeer = ev.peer
        if connPeer != nil:
          runCountdown(sched, session, host, connPeer, localPlayer = 1'u8,
                       countdownSecs = countdownSecs, ticksPerSec = ticksPerSec)
        else:
          runCountdown(sched, session, host, peer, localPlayer = 1'u8,
                       countdownSecs = countdownSecs, ticksPerSec = ticksPerSec)
        return
    nextTick(sched)
    elapsed += TickMs

  enet_peer_reset(peer)
  enet_host_destroy(host)
  enet_deinitialize()
  session[] = NetSession(phase: npTimedOut, reason: "Connection to host timed out")

proc shutdownSession*(s: var NetSession) =
  case s.phase
  of npOffline, npTimedOut:
    discard
  of npWaitingForPeer:
    enet_host_destroy(s.hostWait)
    enet_deinitialize()
  of npConnecting:
    enet_peer_reset(s.connectingPeer)
    enet_host_destroy(s.hostConn)
    enet_deinitialize()
  of npCountdown:
    enet_peer_disconnect(s.cdPeer, 0'u32)
    enet_host_flush(s.cdHost)
    enet_host_destroy(s.cdHost)
    enet_deinitialize()
  of npActive:
    enet_peer_disconnect(s.peer, 0'u32)
    enet_host_flush(s.host)
    enet_host_destroy(s.host)
    enet_deinitialize()
  s = NetSession(phase: npOffline)
