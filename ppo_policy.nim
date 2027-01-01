# Definition-Site Type-Checked `Policy` Concept, PPO Actor Loader & Scripted Bot
# Supports:
#   - Legacy headerless solo Hid=48 (27,860 B) or Hid=256 (574,484 B) weights
#   - Versioned `PPO2` competitive 2-tank duel weights (obsDim=28, actDim=4, hid=256)

import std / [syncio, math]
import tank3d_core, client_sim

const
  Ppo2Magic* = 0x50504F32'u32  # "PPO2"
  DuelObsDim* = ObsDim + 7     # 21 base + rival(dx,dz,vx,vz) + shell(dx,dz) + fireReady
  DuelActDim* = 4              # [leftTrack, rightTrack, aimLeadDelta, fireTrigger]

type
  Ppo2Header* = object
    magic*: uint32
    obsDim*: uint32
    actDim*: uint32
    hid*: uint32

  # Nimony definition-site type-checked generic contract (zero vtable overhead)
  Policy* = concept
    proc decide(p: Self; obs: array[ObsDim, float32]): array[ActDim, float32]

  PpoPolicy* = object
    hid*: int
    obsDim*: int
    actDim*: int
    isDuel*: bool
    weights*: seq[float32]
    loaded*: bool

  ScriptedBotPolicy* = object
    cruiseThrottle*: float32
    steerGain*: float32

proc expectedParamCount*(hid: int): int {.inline.} =
  let actorN = hid * ObsDim + hid + hid * hid + hid + ActDim * hid + ActDim + ActDim
  let criticN = hid * ObsDim + hid + hid * hid + hid + hid + 1
  actorN + criticN

proc expectedDuelActorParams*(obsDim, actDim, hid: int): int {.inline.} =
  hid * obsDim + hid + hid * hid + hid + actDim * hid + actDim

proc loadPpo2Body(f: var File; hdr: Ppo2Header; sz: int): PpoPolicy =
  result = default(PpoPolicy)
  let o = int(hdr.obsDim); let a = int(hdr.actDim); let h = int(hdr.hid)
  if h <= 0 or h > 256 or o <= 0 or o > DuelObsDim or a <= 0 or a > DuelActDim:
    return
  let needFloats = expectedDuelActorParams(o, a, h)
  let remBytes = sz - sizeof(Ppo2Header)
  if remBytes < needFloats * sizeof(float32):
    return
  var w = newSeq[float32](needFloats)
  if f.readBuffer(addr w[0], needFloats * sizeof(float32)) != needFloats * sizeof(float32):
    return
  result = PpoPolicy(hid: h, obsDim: o, actDim: a, isDuel: (a >= DuelActDim), weights: w, loaded: true)

proc loadPpoPolicy*(path: string): PpoPolicy =
  result = default(PpoPolicy)
  var f: File = default(File)
  if not open(f, path, fmRead): return
  var sz = 0
  try:
    setFilePos(f, 0'i64, fspEnd); sz = int(getFilePos(f)); setFilePos(f, 0'i64, fspSet)
  except:
    f.close(); return
  if sz >= sizeof(Ppo2Header):
    var hdr = default(Ppo2Header)
    let got = f.readBuffer(addr hdr, sizeof(Ppo2Header))
    if got == sizeof(Ppo2Header) and hdr.magic == Ppo2Magic:
      result = loadPpo2Body(f, hdr, sz)
      f.close(); return
    try: setFilePos(f, 0'i64, fspSet)
    except: f.close(); return
  let hid = if sz == expectedParamCount(48) * sizeof(float32): 48
            elif sz == expectedParamCount(256) * sizeof(float32): 256
            else: 0
  if hid == 0:
    f.close(); return
  var w = newSeq[float32](sz div sizeof(float32))
  let ok = f.readBuffer(addr w[0], sz) == sz
  f.close()
  if ok:
    result = PpoPolicy(hid: hid, obsDim: ObsDim, actDim: ActDim, isDuel: false, weights: w, loaded: true)

proc forwardActorRaw(pol: PpoPolicy; x: openArray[float32]; outAct: var openArray[float32]) =
  let h = pol.hid; let o = pol.obsDim; let a = pol.actDim
  let offAB1 = h * o
  let offAW2 = offAB1 + h
  let offAB2 = offAW2 + h * h
  let offAW3 = offAB2 + h
  let offAB3 = offAW3 + a * h
  var h1 = default(array[256, float32])
  var h2 = default(array[256, float32])
  for i in 0 ..< h:
    var acc = pol.weights[offAB1 + i]
    let row = i * o
    for j in 0 ..< o: acc += pol.weights[row + j] * x[j]
    h1[i] = float32(tanh(float64(acc)))
  for i in 0 ..< h:
    var acc = pol.weights[offAB2 + i]
    let row = offAW2 + i * h
    for j in 0 ..< h: acc += pol.weights[row + j] * h1[j]
    h2[i] = float32(tanh(float64(acc)))
  for k in 0 ..< a:
    var acc = pol.weights[offAB3 + k]
    let row = offAW3 + k * h
    for j in 0 ..< h: acc += pol.weights[row + j] * h2[j]
    outAct[k] = float32(tanh(float64(acc)))

proc actGreedy*(pol: PpoPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] =
  result = default(array[ActDim, float32])
  if not pol.loaded or pol.hid <= 0: return
  var padded = default(array[DuelObsDim, float32])
  for i in 0 ..< ObsDim: padded[i] = obs[i]
  var raw = default(array[DuelActDim, float32])
  forwardActorRaw(pol, padded, raw)
  result = [raw[0], raw[1]]

proc actDuelGreedy*(pol: PpoPolicy; obs: array[DuelObsDim, float32]): array[DuelActDim, float32] =
  result = default(array[DuelActDim, float32])
  if not pol.loaded or pol.hid <= 0: return
  forwardActorRaw(pol, obs, result)

proc decide*(pol: PpoPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] {.inline.} =
  actGreedy(pol, obs)

proc initScriptedBot*(cruise: float32 = 0.84'f32; steerGain: float32 = 0.90'f32): ScriptedBotPolicy =
  ScriptedBotPolicy(cruiseThrottle: cruise, steerGain: steerGain)

proc decide*(bot: ScriptedBotPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] =
  # obs[6] = dot(dirToGate, fwd), obs[7] = dot(dirToGate, right)
  let turn = clampF(obs[7] * bot.steerGain, -0.90'f32, 0.90'f32)
  let thr = if obs[6] < 0.0'f32: 0.35'f32 else: bot.cruiseThrottle
  result = [clampF(thr + turn, -1.0'f32, 1.0'f32), clampF(thr - turn, -1.0'f32, 1.0'f32)]

proc actPolicy*[P: Policy](pol: P; obs: array[ObsDim, float32]): array[ActDim, float32] {.inline.} =
  ## Definition-site checked generic policy dispatch (monomorphized, zero vtable).
  decide(pol, obs)

proc buildDuelObs*(w: ClientWorld; slot: int): array[DuelObsDim, float32] =
  result = default(array[DuelObsDim, float32])
  let base = buildObsForTank(w, slot)
  for i in 0 ..< ObsDim: result[i] = base[i]
  let me = w.tanks[slot]
  let rv = w.tanks[1 - slot]
  let invQ = Quat(x: -me.q.x, y: -me.q.y, z: -me.q.z, w: me.q.w)
  let relP = rotVec(invQ, rv.pos - me.pos)
  let relV = rotVec(invQ, rv.vel - me.vel)
  result[ObsDim + 0] = clampF(relP.x / 32.0'f32, -1.0'f32, 1.0'f32)
  result[ObsDim + 1] = clampF(relP.z / 32.0'f32, -1.0'f32, 1.0'f32)
  result[ObsDim + 2] = clampF(relV.x / 15.0'f32, -1.0'f32, 1.0'f32)
  result[ObsDim + 3] = clampF(relV.z / 15.0'f32, -1.0'f32, 1.0'f32)
  var bestD2 = 1e9'f32
  for s in 0 ..< MaxShells:
    if w.shells[s].active != 0'u8 and int(w.shells[s].owner) != slot:
      let sp = rotVec(invQ, w.shells[s].pos - me.pos)
      let d2 = sp.x * sp.x + sp.z * sp.z
      if d2 < bestD2:
        bestD2 = d2
        result[ObsDim + 4] = clampF(sp.x / 24.0'f32, -1.0'f32, 1.0'f32)
        result[ObsDim + 5] = clampF(sp.z / 24.0'f32, -1.0'f32, 1.0'f32)
  result[ObsDim + 6] = if w.fireCd[slot] <= 0'i32: 1.0'f32 else: 0.0'f32

proc decideDuelInput*(pol: PpoPolicy; bot: ScriptedBotPolicy;
                      w: ClientWorld; slot: int): NetInput =
  let me = w.tanks[slot]
  let rv = w.tanks[1 - slot]
  if pol.loaded and pol.isDuel:
    let a = actDuelGreedy(pol, buildDuelObs(w, slot))
    let baseYaw = float32(arctan2(float64(-(rv.pos.z - me.pos.z)), float64(rv.pos.x - me.pos.x)))
    let aimYaw = Radians(baseYaw + a[2] * 0.75'f32)
    let fire = a[3] > 0.10'f32 and w.fireCd[slot] <= 0'i32
    return packInput(a[0], a[1], aimYaw, fire, false, false)
  let obs = buildObsForTank(w, slot)
  let a2 = if pol.loaded: actPolicy(pol, obs) else: actPolicy(bot, obs)
  let cp = int(w.gateIdx[slot]) mod NumCps
  let yaw = Radians(float32(arctan2(float64(-(Checkpoints[cp][1] - me.pos.z)),
                                    float64(Checkpoints[cp][0] - me.pos.x))))
  packInput(a2[0], a2[1], yaw, false, false, false)

# --- Host Experiment Hooks (Phase 3 PPO Evaluation) ------------------------

type
  PolicyWeights* = PpoPolicy

proc loadPolicyWeights*(path: string): PolicyWeights {.inline.} =
  loadPpoPolicy(path)

func unitDirDistXZ(pos: Vec3; tx, tz: float32; dirOut: var Vec3; distOut: var float32) {.inline.} =
  let dx = tx - pos.x
  let dz = tz - pos.z
  distOut = float32(sqrt(float64(dx * dx + dz * dz)))
  let inv = if distOut > 1e-4'f32: 1.0'f32 / distOut else: 0.0'f32
  dirOut = v3(dx * inv, 0.0'f32, dz * inv)

proc fillRaceSoilObs(g: SoilGrid; pos, fwd: Vec3; obs: var array[DuelObsDim, float32]) =
  var hfx = fwd.x
  var hfz = fwd.z
  let hfl = float32(sqrt(float64(hfx * hfx + hfz * hfz)))
  if hfl > 1e-4'f32:
    hfx /= hfl; hfz /= hfl
  else:
    hfx = 1.0'f32; hfz = 0.0'f32
  let hrx = -hfz
  let hrz = hfx
  var baseH, baseS, baseR = 0.0'f32
  sampleSoilObs(g, pos.x, pos.z, baseH, baseS, baseR)
  let latOffs: array[3, float32] = [-4.2'f32, 0.0'f32, 4.2'f32]
  for j in 0 ..< 3:
    var sh, ss, sr = 0.0'f32
    sampleSoilObs(g, pos.x + hfx * 6.5'f32 + hrx * latOffs[j],
                  pos.z + hfz * 6.5'f32 + hrz * latOffs[j], sh, ss, sr)
    obs[11 + j] = ss
    obs[14 + j] = clampF(sr * 1.6'f32, 0.0'f32, 2.0'f32)
    sampleSoilObs(g, pos.x + hfx * 11.5'f32 + hrx * (latOffs[j] * 1.35'f32),
                  pos.z + hfz * 11.5'f32 + hrz * (latOffs[j] * 1.35'f32), sh, ss, sr)
    obs[17 + j] = clampF((sh - baseH) * 0.45'f32, -2.0'f32, 2.0'f32)

proc buildRaceObs*(g: SoilGrid; t: Tank3D; wpX, wpZ, nextX, nextZ: float32;
                   obs: var array[DuelObsDim, float32]) =
  ## Builds the 21-dim tank3d_core observation for arbitrary waypoints (zero-padded to 28 for PPO2).
  obs = default(array[DuelObsDim, float32])
  let fwd = rotVec(t.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let up = rotVec(t.q, v3(0.0'f32, 1.0'f32, 0.0'f32))
  let right = rotVec(t.q, v3(0.0'f32, 0.0'f32, 1.0'f32))
  var dir0, dir1 = v3(0.0'f32, 0.0'f32, 0.0'f32)
  var d0, d1 = 0.0'f32
  unitDirDistXZ(t.pos, wpX, wpZ, dir0, d0)
  unitDirDistXZ(t.pos, nextX, nextZ, dir1, d1)
  obs[0] = clampF(dot(t.vel, fwd) / 11.0'f32, -2.0'f32, 2.0'f32)
  obs[1] = clampF(dot(t.vel, right) / 6.0'f32, -2.0'f32, 2.0'f32)
  obs[2] = clampF(dot(t.vel, up) / 6.0'f32, -2.0'f32, 2.0'f32)
  obs[3] = fwd.y
  obs[4] = right.y
  obs[5] = clampF(dot(t.angVel, up) / 2.2'f32, -2.0'f32, 2.0'f32)
  obs[6] = dot(dir0, fwd)
  obs[7] = dot(dir0, right)
  obs[8] = clampF(d0 / 35.0'f32, 0.0'f32, 1.5'f32)
  obs[9] = dot(dir1, fwd)
  obs[10] = dot(dir1, right)
  fillRaceSoilObs(g, t.pos, fwd, obs)
  obs[20] = clampF(t.bellyDrag * 2.0'f32, 0.0'f32, 2.0'f32)

proc inferDeterministic*(pol: PolicyWeights; obs: array[DuelObsDim, float32]): array[ActDim, float32] =
  ## Deterministic greedy track-velocity inference (m/s) for both solo (21D) and PPO2 (28D) weights.
  const MaxTrackSpeed = 14.5'f32
  result = default(array[ActDim, float32])
  if not pol.loaded or pol.hid <= 0: return
  var raw = default(array[DuelActDim, float32])
  forwardActorRaw(pol, obs, raw)
  result = [raw[0] * MaxTrackSpeed, raw[1] * MaxTrackSpeed]

