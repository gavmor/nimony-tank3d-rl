# Definition-Site Type-Checked `Policy` Concept, PPO Actor Loader & Scripted Bot
# Auto-detects Hid=48 (27,860 B) or Hid=256 (574,484 B) binaries saved by train_ppo.nim.

import std / [syncio, math]
import tank3d_core

type
  # Nimony definition-site type-checked generic contract (zero vtable overhead)
  Policy* = concept
    proc decide(p: Self; obs: array[ObsDim, float32]): array[ActDim, float32]

  PpoPolicy* = object
    hid*: int
    weights*: seq[float32]
    loaded*: bool

  ScriptedBotPolicy* = object
    cruiseThrottle*: float32
    steerGain*: float32

proc expectedParamCount*(hid: int): int {.inline.} =
  # Actor: W1(H*O) + B1(H) + W2(H*H) + B2(H) + W3(A*H) + B3(A) + logStd(A)
  # Critic: W1(H*O) + B1(H) + W2(H*H) + B2(H) + W3(H) + B3(1)
  let actorN = hid * ObsDim + hid + hid * hid + hid + ActDim * hid + ActDim + ActDim
  let criticN = hid * ObsDim + hid + hid * hid + hid + hid + 1
  actorN + criticN

proc loadPpoPolicy*(path: string): PpoPolicy =
  result = PpoPolicy(hid: 0, weights: @[], loaded: false)
  var f: File = default(File)
  if not open(f, path, fmRead):
    return
  var sz = 0
  try:
    setFilePos(f, 0'i64, fspEnd)
    sz = int(getFilePos(f))
    setFilePos(f, 0'i64, fspSet)
  except:
    f.close()
    return
  var hid = 0
  if sz == expectedParamCount(48) * sizeof(float32):
    hid = 48
  elif sz == expectedParamCount(256) * sizeof(float32):
    hid = 256
  else:
    f.close()
    return

  let nFloats = sz div sizeof(float32)
  var w = newSeq[float32](nFloats)
  let nRead = f.readBuffer(addr w[0], sz)
  f.close()
  if nRead != sz:
    return
  result.hid = hid
  result.weights = w
  result.loaded = true

proc actGreedy*(pol: PpoPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] =
  result = default(array[ActDim, float32])
  if not pol.loaded or pol.hid <= 0:
    return

  let h = pol.hid
  let offAW1 = 0
  let offAB1 = offAW1 + h * ObsDim
  let offAW2 = offAB1 + h
  let offAB2 = offAW2 + h * h
  let offAW3 = offAB2 + h
  let offAB3 = offAW3 + ActDim * h

  var h1 = default(array[256, float32])
  var h2 = default(array[256, float32])

  for i in 0 ..< h:
    var acc = pol.weights[offAB1 + i]
    let row = offAW1 + i * ObsDim
    for j in 0 ..< ObsDim:
      acc += pol.weights[row + j] * obs[j]
    h1[i] = float32(tanh(float64(acc)))

  for i in 0 ..< h:
    var acc = pol.weights[offAB2 + i]
    let row = offAW2 + i * h
    for j in 0 ..< h:
      acc += pol.weights[row + j] * h1[j]
    h2[i] = float32(tanh(float64(acc)))

  for a in 0 ..< ActDim:
    var acc = pol.weights[offAB3 + a]
    let row = offAW3 + a * h
    for j in 0 ..< h:
      acc += pol.weights[row + j] * h2[j]
    result[a] = float32(tanh(float64(acc)))

proc decide*(pol: PpoPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] {.inline.} =
  actGreedy(pol, obs)

proc initScriptedBot*(cruise: float32 = 0.84'f32; steerGain: float32 = 0.90'f32): ScriptedBotPolicy =
  ScriptedBotPolicy(cruiseThrottle: cruise, steerGain: steerGain)

proc decide*(bot: ScriptedBotPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] =
  # obs[2] = cos(heading error to next checkpoint), obs[3] = sin(heading error)
  let errSin = obs[3]
  let turn = clampF(errSin * bot.steerGain, -0.85'f32, 0.85'f32)
  let thr = if obs[2] < 0.0'f32: 0.35'f32 else: bot.cruiseThrottle
  result = [clampF(thr - turn, -1.0'f32, 1.0'f32), clampF(thr + turn, -1.0'f32, 1.0'f32)]

proc actPolicy*[P: Policy](pol: P; obs: array[ObsDim, float32]): array[ActDim, float32] {.inline.} =
  ## Definition-site checked generic policy dispatch (monomorphized, zero vtable).
  decide(pol, obs)
