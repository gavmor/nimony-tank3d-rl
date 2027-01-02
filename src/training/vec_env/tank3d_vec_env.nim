# Thin C-ABI shared library wrapper around tank3d_core.nim for Python / PyTorch PPO.
# Build: nimony c --app:lib --opt:speed tank3d_vec_env.nim

import std / parfor
import game/sim/tank3d_core

type
  VecEnvBatch = object
    numEnvs: int32
    envs: ptr UncheckedArray[EnvSlot]

func sanitizeAction(x: float32): float32 {.inline.} =
  # Map NaN to neutral throttle 0.0 so invalid inputs cannot poison physics or
  # trigger soil-grid index defects; +/-Inf and out-of-range finite values are
  # clamped to [-1.0, 1.0] identically by stepTank3D.
  if x != x: return 0.0'f32
  x

func anyStepArgNil(handle: nil pointer; actionsIn, obsOut, rewOut: nil ptr cfloat;
                   doneOut: nil ptr uint8; infoOut: nil ptr cfloat): bool {.inline.} =
  handle == nil or actionsIn == nil or obsOut == nil or
    rewOut == nil or doneOut == nil or infoOut == nil

proc writeObsPtr(e: EnvSlot; dst: ptr UncheckedArray[cfloat]; baseOff: int) {.inline.} =
  let o = buildObsArray(e)
  for k in 0 ..< ObsDim:
    dst[baseOff + k] = cfloat(o[k])

proc writeStepResult(res: StepOutcome; rews, infos: ptr UncheckedArray[cfloat];
                     dones: ptr UncheckedArray[uint8]; i: int) {.inline.} =
  rews[i] = cfloat(res.reward)
  dones[i] = if res.done: 1'u8 else: 0'u8
  let infoOff = i * InfoDim
  if res.done:
    infos[infoOff + 0] = cfloat(res.epReturn)
    infos[infoOff + 1] = cfloat(res.gatesCleared)
    infos[infoOff + 2] = cfloat(res.maxRut)
    infos[infoOff + 3] = if res.finished: 1.0'f32 else: 0.0'f32
  else:
    infos[infoOff + 0] = 0.0'f32
    infos[infoOff + 1] = 0.0'f32
    infos[infoOff + 2] = 0.0'f32
    infos[infoOff + 3] = 0.0'f32

proc stepOneSlot(e: var EnvSlot; acts, obsArr, rews, infos: ptr UncheckedArray[cfloat];
                 dones: ptr UncheckedArray[uint8]; i: int) {.inline.} =
  let lCmd = sanitizeAction(float32(acts[i * ActDim + 0]))
  let rCmd = sanitizeAction(float32(acts[i * ActDim + 1]))
  let res = stepSlot(e, lCmd, rCmd)
  writeStepResult(res, rews, infos, dones, i)
  writeObsPtr(e, obsArr, i * ObsDim)

proc stepOneSlotEx(e: var EnvSlot; acts, obsArr, rews, infos: ptr UncheckedArray[cfloat];
                   dones: ptr UncheckedArray[uint8];
                   truncOut: nil ptr uint8; finalObsOut: nil ptr cfloat; i: int) {.inline.} =
  let lCmd = sanitizeAction(float32(acts[i * ActDim + 0]))
  let rCmd = sanitizeAction(float32(acts[i * ActDim + 1]))
  var finalObs = default(array[ObsDim, float32])
  let res = stepSlotCapture(e, lCmd, rCmd, finalObs)
  writeStepResult(res, rews, infos, dones, i)
  if truncOut != nil:
    let truncs = cast[ptr UncheckedArray[uint8]](truncOut)
    truncs[i] = if res.truncated: 1'u8 else: 0'u8
  if res.truncated and finalObsOut != nil:
    let fobs = cast[ptr UncheckedArray[cfloat]](finalObsOut)
    let baseOff = i * ObsDim
    for k in 0 ..< ObsDim:
      fobs[baseOff + k] = cfloat(finalObs[k])
  writeObsPtr(e, obsArr, i * ObsDim)

proc tank3d_obs_dim*(): cint {.exportc: "tank3d_obs_dim", cdecl.} =
  cint(ObsDim)

proc tank3d_act_dim*(): cint {.exportc: "tank3d_act_dim", cdecl.} =
  cint(ActDim)

proc tank3d_info_dim*(): cint {.exportc: "tank3d_info_dim", cdecl.} =
  cint(InfoDim)

proc tank3d_create*(numEnvs: cint; seed: uint64; domainRand: cint): nil pointer {.exportc: "tank3d_create", cdecl.} =
  let n = if numEnvs < 1: 1 else: int(numEnvs)
  let batchRaw: nil pointer = alloc0(sizeof(VecEnvBatch))
  if batchRaw == nil: return nil
  let envsRaw: nil pointer = alloc0(sizeof(EnvSlot) * n)
  if envsRaw == nil:
    dealloc(batchRaw)
    return nil
  let batch = cast[ptr VecEnvBatch](batchRaw)
  batch.numEnvs = int32(n)
  batch.envs = cast[ptr UncheckedArray[EnvSlot]](envsRaw)
  let baseSeed = if seed == 0'u64: 0x9E3779B97F4A7C15'u64 else: seed
  for i in 0 ..< n:
    batch.envs[i].rng = baseSeed xor (uint64(i + 1) * 0xBF58476D1CE4E5B9'u64)
    batch.envs[i].domainRand = int32(domainRand)
  result = batchRaw

proc tank3d_destroy*(handle: nil pointer) {.exportc: "tank3d_destroy", cdecl.} =
  if handle == nil: return
  let batch = cast[ptr VecEnvBatch](handle)
  if batch.envs != nil:
    dealloc(batch.envs)
  dealloc(batch)

proc tank3d_reset_all*(handle: nil pointer; obsOut: nil ptr cfloat) {.exportc: "tank3d_reset_all", cdecl.} =
  if handle == nil or obsOut == nil: return
  let batch = cast[ptr VecEnvBatch](handle)
  let n = int(batch.numEnvs)
  let envs = batch.envs
  let obsArr = cast[ptr UncheckedArray[cfloat]](obsOut)
  for i in `||<`(0, n, workload = CpuBound):
    resetSlot(envs[i])
    writeObsPtr(envs[i], obsArr, i * ObsDim)

proc tank3d_step*(handle: nil pointer;
                  actionsIn: nil ptr cfloat;
                  obsOut: nil ptr cfloat;
                  rewOut: nil ptr cfloat;
                  doneOut: nil ptr uint8;
                  infoOut: nil ptr cfloat) {.exportc: "tank3d_step", cdecl.} =
  if anyStepArgNil(handle, actionsIn, obsOut, rewOut, doneOut, infoOut): return
  let batch = cast[ptr VecEnvBatch](handle)
  let n = int(batch.numEnvs)
  let envs = batch.envs
  let acts = cast[ptr UncheckedArray[cfloat]](actionsIn)
  let obsArr = cast[ptr UncheckedArray[cfloat]](obsOut)
  let rews = cast[ptr UncheckedArray[cfloat]](rewOut)
  let dones = cast[ptr UncheckedArray[uint8]](doneOut)
  let infos = cast[ptr UncheckedArray[cfloat]](infoOut)
  for i in `||<`(0, n, workload = CpuBound):
    stepOneSlot(envs[i], acts, obsArr, rews, infos, dones, i)

proc tank3d_step_ex*(handle: nil pointer;
                     actionsIn: nil ptr cfloat;
                     obsOut: nil ptr cfloat;
                     rewOut: nil ptr cfloat;
                     doneOut: nil ptr uint8;
                     infoOut: nil ptr cfloat;
                     truncOut: nil ptr uint8;
                     finalObsOut: nil ptr cfloat) {.exportc: "tank3d_step_ex", cdecl.} =
  if anyStepArgNil(handle, actionsIn, obsOut, rewOut, doneOut, infoOut): return
  let batch = cast[ptr VecEnvBatch](handle)
  let n = int(batch.numEnvs)
  let envs = batch.envs
  let acts = cast[ptr UncheckedArray[cfloat]](actionsIn)
  let obsArr = cast[ptr UncheckedArray[cfloat]](obsOut)
  let rews = cast[ptr UncheckedArray[cfloat]](rewOut)
  let dones = cast[ptr UncheckedArray[uint8]](doneOut)
  let infos = cast[ptr UncheckedArray[cfloat]](infoOut)
  for i in `||<`(0, n, workload = CpuBound):
    stepOneSlotEx(envs[i], acts, obsArr, rews, infos, dones, truncOut, finalObsOut, i)
