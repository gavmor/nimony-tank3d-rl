# Stress Test #3: ENet UDP Networking + Deterministic memcpy Rollback
# on Flat-Struct 6-DOF Deformable 3D Soil Tank Simulation (Nimony 6.0.0)
#
# Build:
#   nimony c --opt:speed -o:enet_rollback enet_rollback.nim
#   nimony n -d:useLibc --opt:speed -o:enet_rollback_native enet_rollback.nim

import std / [syncio, math, monotimes, assertions]
import tank3d_core
import enet

const
  TotalFrames = 600          # 20 seconds at 30 Hz
  SimHz = 30.0
  SimDurationSec = float64(TotalFrames) / SimHz
  RingSize = 16
  RingMask = RingSize - 1
  HistoryWindow = 10         # Redundant input history per GGPO UDP packet
  MaxPending = 64
  TankRadius = 2.05'f32
  MinTankDist = TankRadius * 2.0'f32

  PortA = 17301'u16
  PortB = 17302'u16

type
  WorldState* = object
    grid*: SoilGrid
    tankA*: Tank3D
    tankB*: Tank3D
    frame*: int32
    carvedTotal*: float32
    maxRut*: float32

  TankInput* = object
    left*: int8
    right*: int8

  InputPacket = object
    latestFrame: int32
    count: uint8
    senderId: uint8
    seq: uint16
    inputs: array[HistoryWindow, TankInput]

  PendingPkt = object
    active: bool
    deliverTick: int32
    pkt: InputPacket

  PeerNode = object
    id: int32                  # 0 = Peer A, 1 = Peer B
    host: ptr ENetHost
    remotePeer: ptr ENetPeer
    world: WorldState
    snapshots: array[RingSize, WorldState]
    localInputs: array[TotalFrames, TankInput]
    remoteInputs: array[TotalFrames, TankInput]
    remoteConfirmed: array[TotalFrames, bool]
    curFrame: int32
    confirmedFrame: int32
    lastConfirmedRemote: TankInput
    hasConfirmedRemote: bool
    nextSeq: uint16
    netRng: uint64
    consecDrops: int32
    pending: array[MaxPending, PendingPkt]
    # Metrics
    rollbacks: int32
    totalResimFrames: int32
    maxRollbackDepth: int32
    snapshotCopies: int64
    snapshotNs: int64
    rollbackNs: int64
    pktsGenerated: int32
    pktsDropped: int32
    pktsSentWire: int32
    pktsRecvWire: int32
    payloadBytesSent: int64
    payloadBytesRecv: int64
    delayFramesSum: int64
    delaySamples: int64

# --- Formatting helpers ----------------------------------------------------

proc toHex64(v: uint64): string =
  const digits = "0123456789abcdef"
  result = newString(16)
  for i in 0 ..< 16:
    let shift = uint64((15 - i) * 4)
    result[i] = digits[int((v shr shift) and 0xF'u64)]

proc fmt2(v: float64): string =
  let scaled = int64(round(v * 100.0))
  let neg = scaled < 0
  let mag = if neg: -scaled else: scaled
  let whole = mag div 100
  let frac = mag mod 100
  result = (if neg: "-" else: "") & $whole & "." & (if frac < 10: "0" else: "") & $frac

# --- Bit-exact raw-byte hashes (FNV-1a 64 + CRC64-ECMA) --------------------

proc fnv1a64(data: pointer; len: int): uint64 =
  let bytes = cast[ptr UncheckedArray[uint8]](data)
  result = 14695981039346656037'u64
  for i in 0 ..< len:
    result = result xor uint64(bytes[i])
    result = result * 1099511628211'u64

proc crc64Ecma(data: pointer; len: int): uint64 =
  const poly = 0xC96C5795D7870F42'u64
  let bytes = cast[ptr UncheckedArray[uint8]](data)
  result = 0xFFFFFFFFFFFFFFFF'u64
  for i in 0 ..< len:
    result = result xor uint64(bytes[i])
    for b in 0 ..< 8:
      if (result and 1'u64) != 0'u64:
        result = (result shr 1) xor poly
      else:
        result = result shr 1
  result = result xor 0xFFFFFFFFFFFFFFFF'u64

proc countDiffBytes(a, b: pointer; len: int): int =
  result = 0
  let pa = cast[ptr UncheckedArray[uint8]](a)
  let pb = cast[ptr UncheckedArray[uint8]](b)
  for i in 0 ..< len:
    if pa[i] != pb[i]:
      result += 1

# --- Deterministic 2-tank world initialization & step ----------------------

proc initTankInPlace(t: var Tank3D; g: SoilGrid; sx, sz, yaw: float32) =
  var h, soft, rut = 0.0'f32
  var n = v3(0.0'f32, 1.0'f32, 0.0'f32)
  sampleSoil(g, sx, sz, h, soft, rut, n)
  let halfY = float64(yaw) * 0.5
  t.pos = v3(sx, h + 1.05'f32, sz)
  t.vel = v3(0.0'f32, 0.0'f32, 0.0'f32)
  t.q = Quat(x: 0.0'f32, y: float32(sin(halfY)), z: 0.0'f32, w: float32(cos(halfY)))
  t.angVel = v3(0.0'f32, 0.0'f32, 0.0'f32)
  t.leftSpin = 0.0'f32
  t.rightSpin = 0.0'f32
  t.bellyDrag = 0.0'f32
  t.avgRutUnder = 0.0'f32
  t.flipped = false

proc initWorld*(w: var WorldState) =
  # Zero entire struct first so all padding bytes (e.g. after Tank3D.flipped) are 0x00.
  zeroMem(addr w, sizeof(WorldState))
  var rng = 0x51A7F00D9E3779B9'u64
  initCircuit(w.grid, rng, 0'i32)
  # Place both tanks close together on the track so they weave across each other's ruts & collide.
  initTankInPlace(w.tankA, w.grid, 26.0'f32, 10.2'f32, -0.10'f32)
  initTankInPlace(w.tankB, w.grid, 26.5'f32, 14.5'f32, 0.14'f32)
  w.frame = 0'i32
  w.carvedTotal = 0.0'f32
  w.maxRut = 0.0'f32

proc resolveTankCollision(a, b: var Tank3D): bool =
  let delta = b.pos - a.pos
  let dist2 = lenSq(delta)
  if dist2 >= MinTankDist * MinTankDist:
    return false

  let dist = float32(sqrt(float64(dist2)))
  let n = if dist > 1e-4'f32: delta * (1.0'f32 / dist) else: v3(1.0'f32, 0.0'f32, 0.0'f32)
  let pen = MinTankDist - dist
  let halfPush = n * (pen * 0.5'f32)
  a.pos = a.pos - halfPush
  b.pos = b.pos + halfPush
  a.pos.x = clampF(a.pos.x, 3.0'f32, float32(GridW - 4))
  a.pos.z = clampF(a.pos.z, 3.0'f32, float32(GridD - 4))
  b.pos.x = clampF(b.pos.x, 3.0'f32, float32(GridW - 4))
  b.pos.z = clampF(b.pos.z, 3.0'f32, float32(GridD - 4))

  let relVel = b.vel - a.vel
  let vn = dot(relVel, n)
  if vn < 0.0'f32:
    const Restitution = 0.35'f32
    let j = -(1.0'f32 + Restitution) * vn * 0.5'f32
    a.vel = a.vel - n * j
    b.vel = b.vel + n * j
    # Glancing angular impulse coupling
    let yawKick = clampF((n.x * relVel.z - n.z * relVel.x) * 0.08'f32, -0.6'f32, 0.6'f32)
    a.angVel.y -= yawKick
    b.angVel.y += yawKick
  return true

proc stepWorld*(w: var WorldState; inA, inB: TankInput): bool =
  let aL = float32(inA.left) * 0.01'f32
  let aR = float32(inA.right) * 0.01'f32
  let bL = float32(inB.left) * 0.01'f32
  let bR = float32(inB.right) * 0.01'f32

  stepTank3D(w.grid, w.tankA, aL, aR, w.carvedTotal, w.maxRut)
  stepTank3D(w.grid, w.tankB, bL, bR, w.carvedTotal, w.maxRut)
  result = resolveTankCollision(w.tankA, w.tankB)
  w.frame += 1'i32

# --- Varied 20-second 2-tank input script (crossing paths + frequent changes) -

func sameInput(a, b: TankInput): bool {.inline.} =
  a.left == b.left and a.right == b.right

proc scriptInput(peerId: int32; frame: int32): TankInput =
  # Quantized throttle/steering script changing every 5-8 frames so delayed/dropped
  # remote inputs trigger realistic GGPO mispredictions and crossing tracks.
  let f = int(frame)
  let phase = f mod 240
  var baseL, baseR: int
  if peerId == 0:
    # Tank A: aggressive oval + slalom + braking bursts
    if phase < 55:
      baseL = 92; baseR = 80
    elif phase < 105:
      baseL = 88; baseR = 32
    elif phase < 155:
      baseL = 78; baseR = 94
    elif phase < 195:
      baseL = 95; baseR = 40
    else:
      baseL = 45; baseR = 90
    # Add frequent 6-frame slalom modulation
    let seg = (f div 6) mod 8
    case seg
    of 0: baseL += 8; baseR -= 14
    of 1: baseL -= 10; baseR += 12
    of 2: baseL += 6; baseR += 6
    of 3: baseL -= 25; baseR -= 15   # brake pulse
    of 4: baseL += 10; baseR -= 20
    of 5: baseL -= 18; baseR += 14
    of 6: baseL += 4; baseR -= 8
    else: baseL -= 12; baseR -= 4
  else:
    # Tank B: counter-weaving line that crosses Tank A's path & ruts
    if phase < 50:
      baseL = 82; baseR = 96
    elif phase < 110:
      baseL = 94; baseR = 38
    elif phase < 160:
      baseL = 86; baseR = 88
    elif phase < 205:
      baseL = 42; baseR = 92
    else:
      baseL = 90; baseR = 48
    let seg = (f div 5) mod 7
    case seg
    of 0: baseL -= 16; baseR += 10
    of 1: baseL += 14; baseR -= 18
    of 2: baseL -= 28; baseR -= 20   # hard brake / drift
    of 3: baseL += 12; baseR += 8
    of 4: baseL -= 8; baseR -= 24
    of 5: baseL += 16; baseR -= 6
    else: baseL -= 10; baseR += 16

  if baseL < -100: baseL = -100
  if baseL > 100: baseL = 100
  if baseR < -100: baseR = -100
  if baseR > 100: baseR = 100
  result = TankInput(left: int8(baseL), right: int8(baseR))

# --- Peer rollback engine & ENet transport ---------------------------------

proc initPeer(p: var PeerNode; id: int32; host: ptr ENetHost; remote: ptr ENetPeer; netSeed: uint64) =
  zeroMem(addr p, sizeof(PeerNode))
  p.id = id
  p.host = host
  p.remotePeer = remote
  p.netRng = netSeed
  initWorld(p.world)
  copyMem(addr p.snapshots[0], addr p.world, sizeof(WorldState))

proc enqueueOutboundPacket(p: var PeerNode; tick: int32; latestFrame: int32; forceNoDrop: bool) =
  var pkt = default(InputPacket)
  zeroMem(addr pkt, sizeof(InputPacket))
  pkt.latestFrame = latestFrame
  let avail = min(HistoryWindow, int(latestFrame) + 1)
  pkt.count = uint8(avail)
  pkt.senderId = uint8(p.id)
  pkt.seq = p.nextSeq
  p.nextSeq += 1'u16
  for k in 0 ..< avail:
    pkt.inputs[k] = p.localInputs[int(latestFrame) - k]

  p.pktsGenerated += 1

  # Inject ~12% unreliable packet loss (capped at 3 consecutive drops so 10-frame history recovers)
  let rDrop = nextU64(p.netRng) mod 100'u64
  if not forceNoDrop and rDrop < 12'u64 and p.consecDrops < 3'i32:
    p.pktsDropped += 1
    p.consecDrops += 1
    return
  p.consecDrops = 0'i32

  # Inject 3-4 frames base latency (~100-133ms at 30 Hz) + occasional jitter up to 6 frames (~200ms)
  let rLat = nextU64(p.netRng) mod 100'u64
  var delay: int32
  if rLat < 50'u64:
    delay = 3'i32
  elif rLat < 82'u64:
    delay = 4'i32
  elif rLat < 94'u64:
    delay = 5'i32
  else:
    delay = 6'i32

  p.delayFramesSum += int64(delay)
  p.delaySamples += 1

  for i in 0 ..< MaxPending:
    if not p.pending[i].active:
      p.pending[i].active = true
      p.pending[i].deliverTick = tick + delay
      p.pending[i].pkt = pkt
      return
  doAssert false, "Pending packet queue overflow"

proc flushDueOutbound(p: var PeerNode; tick: int32) =
  var sentAny = false
  for i in 0 ..< MaxPending:
    if p.pending[i].active and p.pending[i].deliverTick <= tick:
      let epkt = enet_packet_create(addr p.pending[i].pkt, uint(sizeof(InputPacket)),
                                    ENET_PACKET_FLAG_UNSEQUENCED)
      doAssert epkt != nil, "enet_packet_create failed"
      let rc = enet_peer_send(p.remotePeer, 0'u8, epkt)
      doAssert rc == 0, "enet_peer_send failed"
      p.pending[i].active = false
      p.pktsSentWire += 1
      p.payloadBytesSent += int64(sizeof(InputPacket))
      sentAny = true
  if sentAny:
    enet_host_flush(p.host)

proc applyRemotePacket(p: var PeerNode; pkt: InputPacket; earliestMismatch: var int32) =
  let cnt = min(int(pkt.count), HistoryWindow)
  for k in 0 ..< cnt:
    let rf = pkt.latestFrame - int32(k)
    if rf < 0'i32 or rf >= int32(TotalFrames):
      continue
    let trueIn = pkt.inputs[k]
    if not p.remoteConfirmed[int(rf)]:
      p.remoteConfirmed[int(rf)] = true
      if rf < p.curFrame:
        if not sameInput(p.remoteInputs[int(rf)], trueIn):
          if rf < earliestMismatch:
            earliestMismatch = rf
      p.remoteInputs[int(rf)] = trueIn

  # Update latest known confirmed remote input for prediction
  var f = p.curFrame - 1'i32
  if f >= int32(TotalFrames): f = int32(TotalFrames) - 1'i32
  while f >= 0'i32:
    if p.remoteConfirmed[int(f)]:
      p.lastConfirmedRemote = p.remoteInputs[int(f)]
      p.hasConfirmedRemote = true
      break
    f -= 1'i32

proc drainIncomingAndRollback(p: var PeerNode; serviceTimeoutMs: uint32) =
  var earliestMismatch = p.curFrame
  var ev = default(ENetEvent)
  var first = true
  while true:
    let timeout = if first: serviceTimeoutMs else: 0'u32
    first = false
    let rc = enet_host_service(p.host, addr ev, timeout)
    if rc <= 0:
      break
    if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
      let ep = ev.packet
      if ep != nil:
        p.pktsRecvWire += 1
        p.payloadBytesRecv += int64(ep.dataLength)
        if ep.dataLength == uint(sizeof(InputPacket)):
          var pkt = default(InputPacket)
          copyMem(addr pkt, ep.data, sizeof(InputPacket))
          applyRemotePacket(p, pkt, earliestMismatch)
        enet_packet_destroy(ep)

  while p.confirmedFrame < p.curFrame and p.remoteConfirmed[int(p.confirmedFrame)]:
    p.confirmedFrame += 1'i32

  if earliestMismatch < p.curFrame:
    let depth = p.curFrame - earliestMismatch
    doAssert depth < int32(RingSize), "Rollback depth exceeded 16-frame snapshot ring buffer!"
    let t0 = getMonoTime().ticks

    # 1. Restore snapshot via memcpy
    copyMem(addr p.world, addr p.snapshots[int(earliestMismatch) and RingMask], sizeof(WorldState))
    doAssert p.world.frame == earliestMismatch, "Snapshot frame mismatch!"

    # 2. Re-simulate forward from earliestMismatch to curFrame - 1
    var lastKnown = TankInput(left: 0'i8, right: 0'i8)
    var backF = earliestMismatch - 1'i32
    while backF >= 0'i32:
      if p.remoteConfirmed[int(backF)]:
        lastKnown = p.remoteInputs[int(backF)]
        break
      backF -= 1'i32

    var rf = earliestMismatch
    while rf < p.curFrame:
      if rf > earliestMismatch:
        copyMem(addr p.snapshots[int(rf) and RingMask], addr p.world, sizeof(WorldState))
      if p.remoteConfirmed[int(rf)]:
        lastKnown = p.remoteInputs[int(rf)]
      else:
        # Re-predict unconfirmed future frames from updated latest confirmed input
        p.remoteInputs[int(rf)] = lastKnown

      if p.id == 0'i32:
        discard stepWorld(p.world, p.localInputs[int(rf)], p.remoteInputs[int(rf)])
      else:
        discard stepWorld(p.world, p.remoteInputs[int(rf)], p.localInputs[int(rf)])
      rf += 1'i32

    let dtNs = getMonoTime().ticks - t0
    p.rollbackNs += dtNs
    p.rollbacks += 1'i32
    p.totalResimFrames += depth
    if depth > p.maxRollbackDepth:
      p.maxRollbackDepth = depth

proc advanceLocalFrame(p: var PeerNode; tick: int32) =
  let f = p.curFrame
  if f >= int32(TotalFrames):
    return

  # 1. Save WorldState snapshot at start of frame f via memcpy
  let t0 = getMonoTime().ticks
  copyMem(addr p.snapshots[int(f) and RingMask], addr p.world, sizeof(WorldState))
  p.snapshotNs += getMonoTime().ticks - t0
  p.snapshotCopies += 1

  # 2. Local input & predicted (or already-confirmed) remote input
  let loc = scriptInput(p.id, f)
  p.localInputs[int(f)] = loc
  if not p.remoteConfirmed[int(f)]:
    p.remoteInputs[int(f)] = if p.hasConfirmedRemote: p.lastConfirmedRemote else: TankInput(left: 0'i8, right: 0'i8)

  # 3. Deterministic 2-tank physics step
  if p.id == 0'i32:
    discard stepWorld(p.world, loc, p.remoteInputs[int(f)])
  else:
    discard stepWorld(p.world, p.remoteInputs[int(f)], loc)
  p.curFrame += 1'i32

  # 4. Enqueue GGPO redundant input packet into artificial latency/loss link
  enqueueOutboundPacket(p, tick, f, forceNoDrop = false)

# --- Main 2-peer loopback UDP ENet test & micro-benchmarks -----------------

proc runTest() =
  echo "=== Stress Test #3: ENet UDP + Deterministic memcpy Rollback (Nimony 6.0.0) ==="
  when defined(nimNativeBackend):
    echo "Backend: Nimony Native (arkham/nifasm + -d:useLibc)"
  else:
    echo "Backend: Nimony C (gcc)"

  echo "sizeof(SoilGrid)   = ", sizeof(SoilGrid), " bytes"
  echo "sizeof(Tank3D)     = ", sizeof(Tank3D), " bytes"
  echo "sizeof(WorldState) = ", sizeof(WorldState), " bytes (flat, pointer-free value type)"
  echo "sizeof(InputPacket)= ", sizeof(InputPacket), " bytes (10-frame GGPO redundant history)"
  echo "Ring buffer size   = ", RingSize, " snapshots (", RingSize * sizeof(WorldState), " bytes per peer)"

  doAssert enet_initialize() == 0, "enet_initialize failed"
  let ver = enet_linked_version()
  echo "ENet linked version= ", (ver shr 16) and 0xFF'u32, ".", (ver shr 8) and 0xFF'u32, ".", ver and 0xFF'u32

  # Create 2 real ENet UDP hosts on 127.0.0.1 loopback ports
  var addrA = default(ENetAddress)
  var addrB = default(ENetAddress)
  doAssert enet_address_set_host(addr addrA, "127.0.0.1") == 0
  addrA.port = PortA
  doAssert enet_address_set_host(addr addrB, "127.0.0.1") == 0
  addrB.port = PortB

  let hostA = enet_host_create(addr addrA, 2'u, 2'u, 0'u32, 0'u32)
  let hostB = enet_host_create(addr addrB, 2'u, 2'u, 0'u32, 0'u32)
  doAssert hostA != nil and hostB != nil, "Failed to create ENet loopback hosts"

  # Perform real ENet UDP handshake (Peer A -> Peer B)
  let peerAtoB = enet_host_connect(hostA, addr addrB, 2'u, 0'u32)
  doAssert peerAtoB != nil, "enet_host_connect failed"

  var peerBtoA: nil ptr ENetPeer = nil
  var connA = false
  var connB = false
  var ev = default(ENetEvent)
  for attempt in 0 ..< 200:
    if enet_host_service(hostA, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        connA = true
    if enet_host_service(hostB, addr ev, 2'u32) > 0:
      if ev.`type` == ENET_EVENT_TYPE_CONNECT:
        peerBtoA = ev.peer
        connB = true
    if connA and connB:
      break
  doAssert connA and connB and peerBtoA != nil, "ENet loopback UDP handshake failed"
  let peerBtoANonNil = cast[ptr ENetPeer](peerBtoA)
  echo "ENet UDP handshake : CONNECTED (127.0.0.1:", PortA, " <-> 127.0.0.1:", PortB, ")"

  # Record baseline ENet wire bytes after handshake (C backend reads ENetHost struct fields)
  when not defined(nimNativeBackend):
    let sentBaseA = enetHostSentBytes(hostA)
    let sentBaseB = enetHostSentBytes(hostB)
    let recvBaseA = enetHostRecvBytes(hostA)
    let recvBaseB = enetHostRecvBytes(hostB)

  # Heap-allocate PeerNodes (each has a 16-slot WorldState ring buffer = ~800 KB)
  let peerA = cast[ptr PeerNode](alloc0(sizeof(PeerNode)))
  let peerB = cast[ptr PeerNode](alloc0(sizeof(PeerNode)))
  initPeer(peerA[], 0'i32, hostA, peerAtoB, 0xA11CE5EED1234567'u64)
  initPeer(peerB[], 1'i32, hostB, peerBtoANonNil, 0xB0B5EED765432109'u64)

  # Run 600 simulation frames + settle ticks until all delayed packets arrive & confirm
  let tRunStart = getMonoTime().ticks
  var tick = 0'i32
  var settleTicks = 0'i32
  while peerA.confirmedFrame < int32(TotalFrames) or peerB.confirmedFrame < int32(TotalFrames):
    # 1. Flush any delayed outbound packets due on this tick over real ENet UDP sockets
    flushDueOutbound(peerA[], tick)
    flushDueOutbound(peerB[], tick)

    # 2. Drain real UDP receives and trigger GGPO rollback + re-sim on misprediction
    let svcTimeout = if tick >= int32(TotalFrames): 1'u32 else: 0'u32
    drainIncomingAndRollback(peerA[], svcTimeout)
    drainIncomingAndRollback(peerB[], svcTimeout)

    # 3. Advance local simulation up to TotalFrames (600)
    if tick < int32(TotalFrames):
      advanceLocalFrame(peerA[], tick)
      advanceLocalFrame(peerB[], tick)
    else:
      settleTicks += 1'i32
      # Tail redundancy: if the final frame's packet was dropped, resend tail history
      if settleTicks == 4'i32 or settleTicks == 8'i32:
        if peerB.confirmedFrame < int32(TotalFrames):
          enqueueOutboundPacket(peerA[], tick, int32(TotalFrames - 1), forceNoDrop = true)
        if peerA.confirmedFrame < int32(TotalFrames):
          enqueueOutboundPacket(peerB[], tick, int32(TotalFrames - 1), forceNoDrop = true)
      doAssert settleTicks < 60'i32, "Timed out waiting for final frames to settle!"

    tick += 1'i32

  let runWallMs = float64(getMonoTime().ticks - tRunStart) / 1_000_000.0

  # Run lockstep ground-truth reference (0 latency, 0 rollback)
  let refWorld = cast[ptr WorldState](alloc0(sizeof(WorldState)))
  initWorld(refWorld[])
  var collisionFrames = 0'i32
  for f in 0 ..< TotalFrames:
    if stepWorld(refWorld[], scriptInput(0'i32, int32(f)), scriptInput(1'i32, int32(f))):
      collisionFrames += 1'i32

  # Compute bit-exact hashes over raw sizeof(WorldState) bytes
  let fnvA = fnv1a64(addr peerA.world, sizeof(WorldState))
  let fnvB = fnv1a64(addr peerB.world, sizeof(WorldState))
  let fnvR = fnv1a64(addr refWorld[], sizeof(WorldState))
  let crcA = crc64Ecma(addr peerA.world, sizeof(WorldState))
  let crcB = crc64Ecma(addr peerB.world, sizeof(WorldState))
  let crcR = crc64Ecma(addr refWorld[], sizeof(WorldState))
  let diffAB = countDiffBytes(addr peerA.world, addr peerB.world, sizeof(WorldState))
  let diffAR = countDiffBytes(addr peerA.world, addr refWorld[], sizeof(WorldState))

  echo ""
  echo "--- Bit-Exact Determinism Verification (Frame ", peerA.world.frame, ") ---"
  echo "Peer A FNV-1a64    = 0x", toHex64(fnvA), " | CRC64 = 0x", toHex64(crcA)
  echo "Peer B FNV-1a64    = 0x", toHex64(fnvB), " | CRC64 = 0x", toHex64(crcB)
  echo "Ref    FNV-1a64    = 0x", toHex64(fnvR), " | CRC64 = 0x", toHex64(crcR)
  echo "Raw byte diffs     = A vs B: ", diffAB, " bytes | A vs Ref: ", diffAR, " bytes"
  let exactMatch = (fnvA == fnvB) and (fnvA == fnvR) and (crcA == crcB) and (diffAB == 0) and (diffAR == 0)
  echo "BIT-EXACT MATCH    = ", (if exactMatch: "PASS (hashA == hashB == hashRef)" else: "FAIL")

  echo ""
  echo "--- Simulation & Physics Summary (600 frames = 20.0s @ 30 Hz) ---"
  echo "Wall clock (sim+net)= ", fmt2(runWallMs), " ms (settle ticks=", settleTicks, ")"
  echo "Tank A final pos   = (", fmt2(peerA.world.tankA.pos.x), ", ", fmt2(peerA.world.tankA.pos.y), ", ", fmt2(peerA.world.tankA.pos.z), ")"
  echo "Tank B final pos   = (", fmt2(peerA.world.tankB.pos.x), ", ", fmt2(peerA.world.tankB.pos.y), ", ", fmt2(peerA.world.tankB.pos.z), ")"
  echo "Shared soil carved = ", fmt2(peerA.world.carvedTotal), " m3 | maxRut = ", fmt2(peerA.world.maxRut), " m"
  echo "Tank-to-tank hits  = ", collisionFrames, " collision frames"

  # Rollback & Network Stats
  let totalRollbacks = peerA.rollbacks + peerB.rollbacks
  let totalResim = peerA.totalResimFrames + peerB.totalResimFrames
  let maxDepth = max(peerA.maxRollbackDepth, peerB.maxRollbackDepth)
  let liveSnapAvgUs = float64(peerA.snapshotNs + peerB.snapshotNs) /
                      float64(peerA.snapshotCopies + peerB.snapshotCopies) / 1000.0
  let liveRbAvgUs = if totalRollbacks > 0:
                      float64(peerA.rollbackNs + peerB.rollbackNs) / float64(totalRollbacks) / 1000.0
                    else: 0.0
  let avgDelayA = float64(peerA.delayFramesSum) / float64(max(1'i64, peerA.delaySamples))
  let avgDelayB = float64(peerB.delayFramesSum) / float64(max(1'i64, peerB.delaySamples))

  let payloadBwA = float64(peerA.payloadBytesSent) / SimDurationSec
  let payloadBwB = float64(peerB.payloadBytesSent) / SimDurationSec

  echo ""
  echo "--- Rollback & ENet Loopback Wire Metrics ---"
  echo "Peer A rollbacks   = ", peerA.rollbacks, " (max depth=", peerA.maxRollbackDepth, ", resim frames=", peerA.totalResimFrames, ")"
  echo "Peer B rollbacks   = ", peerB.rollbacks, " (max depth=", peerB.maxRollbackDepth, ", resim frames=", peerB.totalResimFrames, ")"
  echo "Total rollbacks    = ", totalRollbacks, " | max rollback depth = ", maxDepth, " frames | total resim = ", totalResim, " frames"
  echo "Packets A->B       = gen=", peerA.pktsGenerated, " dropped=", peerA.pktsDropped,
       " sentWire=", peerA.pktsSentWire, " recvB=", peerB.pktsRecvWire,
       " avgDelay=", fmt2(avgDelayA), " frames (", fmt2(avgDelayA * 1000.0 / SimHz), " ms)"
  echo "Packets B->A       = gen=", peerB.pktsGenerated, " dropped=", peerB.pktsDropped,
       " sentWire=", peerB.pktsSentWire, " recvA=", peerA.pktsRecvWire,
       " avgDelay=", fmt2(avgDelayB), " frames (", fmt2(avgDelayB * 1000.0 / SimHz), " ms)"
  echo "Payload bandwidth  = A: ", fmt2(payloadBwA), " B/s | B: ", fmt2(payloadBwB), " B/s (avg ", fmt2((payloadBwA + payloadBwB) * 0.5), " B/s per peer)"
  when not defined(nimNativeBackend):
    let enetWireSentA = enetHostSentBytes(hostA) - sentBaseA
    let enetWireSentB = enetHostSentBytes(hostB) - sentBaseB
    let enetWireRecvA = enetHostRecvBytes(hostA) - recvBaseA
    let enetWireRecvB = enetHostRecvBytes(hostB) - recvBaseB
    let wireBwA = float64(enetWireSentA) / SimDurationSec
    let wireBwB = float64(enetWireSentB) / SimDurationSec
    echo "ENet UDP wire bytes= A sent ", enetWireSentA, " B (recv ", enetWireRecvA, " B) | B sent ", enetWireSentB, " B (recv ", enetWireRecvB, " B)"
    echo "ENet wire bandwidth= A: ", fmt2(wireBwA), " B/s | B: ", fmt2(wireBwB), " B/s (avg ", fmt2((wireBwA + wireBwB) * 0.5), " B/s per peer)"
  else:
    # ENetHeader(4B) + ENetProtocolSendUnsequenced(8B) = 12B ENet framing per unsequenced packet
    let estWireA = float64(peerA.payloadBytesSent + int64(peerA.pktsSentWire) * 12) / SimDurationSec
    let estWireB = float64(peerB.payloadBytesSent + int64(peerB.pktsSentWire) * 12) / SimDurationSec
    echo "Est ENet wire BW   = A: ", fmt2(estWireA), " B/s | B: ", fmt2(estWireB), " B/s (avg ", fmt2((estWireA + estWireB) * 0.5), " B/s; ENetHost.totalSentData unavailable on native incompleteStruct)"
  echo "Live snapshot avg  = ", fmt2(liveSnapAvgUs), " us/copy | live rollback avg = ", fmt2(liveRbAvgUs), " us/rollback"

  # --- Warm Micro-Benchmarks: memcpy snapshot & 8-frame rollback re-sim ---
  const SnapIters = 20000
  const Rb8Iters = 2000
  let benchDst = cast[ptr WorldState](alloc0(sizeof(WorldState)))
  let benchRing = cast[ptr array[8, WorldState]](alloc0(sizeof(WorldState) * 8))
  copyMem(benchDst, addr peerA.world, sizeof(WorldState))

  # 1. Benchmark memcpy snapshot of WorldState
  let tSnap0 = getMonoTime().ticks
  var snapChecksum = 0'u64
  for i in 0 ..< SnapIters:
    let slot = i and 7
    copyMem(addr benchRing[][slot], benchDst, sizeof(WorldState))
    snapChecksum += uint64(benchRing[][slot].frame)
  let tSnapNs = getMonoTime().ticks - tSnap0
  let snapAvgUs = float64(tSnapNs) / float64(SnapIters) / 1000.0
  let snapGBs = (float64(sizeof(WorldState)) * float64(SnapIters)) / float64(tSnapNs)

  # 2. Benchmark 8-frame rollback: 1 memcpy restore + 8 stepWorld + 7 snapshot memcpy updates
  let baseSnap = cast[ptr WorldState](alloc0(sizeof(WorldState)))
  copyMem(baseSnap, addr peerA.world, sizeof(WorldState))
  let tRb0 = getMonoTime().ticks
  var rbSink = 0.0'f32
  for i in 0 ..< Rb8Iters:
    copyMem(benchDst, baseSnap, sizeof(WorldState))
    for k in 0 ..< 8:
      if k > 0:
        copyMem(addr benchRing[][k], benchDst, sizeof(WorldState))
      let f = int32(300 + k)
      discard stepWorld(benchDst[], scriptInput(0'i32, f), scriptInput(1'i32, f))
    rbSink += benchDst.carvedTotal
  let tRbNs = getMonoTime().ticks - tRb0
  let rb8AvgUs = float64(tRbNs) / float64(Rb8Iters) / 1000.0
  let rb8PctBudget = (rb8AvgUs / 33333.33) * 100.0

  echo ""
  echo "--- Micro-Benchmarks (Warm Cache, Deformed Frame-600 WorldState) ---"
  echo "memcpy snapshot (", sizeof(WorldState), " B) x", SnapIters, " = ", fmt2(snapAvgUs), " us/copy (", fmt2(snapGBs), " GB/s) [sink=", snapChecksum, "]"
  echo "8-frame rollback re-sim x", Rb8Iters, " = ", fmt2(rb8AvgUs), " us/rollback (", fmt2(rb8PctBudget), "% of 33.33ms 30Hz frame budget) [sink=", fmt2(rbSink), "]"

  # Clean shutdown
  dealloc(baseSnap)
  dealloc(benchRing)
  dealloc(benchDst)
  dealloc(refWorld)
  dealloc(peerA)
  dealloc(peerB)
  enet_peer_reset(peerAtoB)
  enet_peer_reset(peerBtoANonNil)
  enet_host_destroy(hostA)
  enet_host_destroy(hostB)
  enet_deinitialize()

  doAssert exactMatch, "Bit-exact determinism check FAILED!"

runTest()
