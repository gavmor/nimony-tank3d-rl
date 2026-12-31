# Thin C-ABI shared library wrapper around tank3d_core.nim for Python / PyTorch PPO.
# Build: nimony c --app:lib --opt:speed tank3d_vec_env.nim

import std / parfor
import tank3d_core

type
  VecEnvBatch = object
    numEnvs: int32
    envs: ptr UncheckedArray[EnvSlot]

proc writeObsPtr(e: EnvSlot; dst: ptr UncheckedArray[cfloat]; baseOff: int) {.inline.} =
  let o = buildObsArray(e)
  for k in 0 ..< ObsDim:
    dst[baseOff + k] = cfloat(o[k])

proc tank3d_obs_dim*(): cint {.exportc: "tank3d_obs_dim", cdecl.} =
  cint(ObsDim)

proc tank3d_act_dim*(): cint {.exportc: "tank3d_act_dim", cdecl.} =
  cint(ActDim)

proc tank3d_info_dim*(): cint {.exportc: "tank3d_info_dim", cdecl.} =
  cint(InfoDim)

proc tank3d_create*(numEnvs: cint; seed: uint64; domainRand: cint): pointer {.exportc: "tank3d_create", cdecl.} =
  let n = if numEnvs < 1: 1 else: int(numEnvs)
  let batch = cast[ptr VecEnvBatch](alloc0(sizeof(VecEnvBatch)))
  batch.numEnvs = int32(n)
  batch.envs = cast[ptr UncheckedArray[EnvSlot]](alloc0(sizeof(EnvSlot) * n))
  let baseSeed = if seed == 0'u64: 0x9E3779B97F4A7C15'u64 else: seed
  for i in 0 ..< n:
    batch.envs[i].rng = baseSeed xor (uint64(i + 1) * 0xBF58476D1CE4E5B9'u64)
    batch.envs[i].domainRand = int32(domainRand)
  result = cast[pointer](batch)

proc tank3d_destroy*(handle: pointer) {.exportc: "tank3d_destroy", cdecl.} =
  if handle == nil: return
  let batch = cast[ptr VecEnvBatch](handle)
  if batch.envs != nil:
    dealloc(batch.envs)
  dealloc(batch)

proc tank3d_reset_all*(handle: pointer; obsOut: ptr cfloat) {.exportc: "tank3d_reset_all", cdecl.} =
  if handle == nil or obsOut == nil: return
  let batch = cast[ptr VecEnvBatch](handle)
  let n = int(batch.numEnvs)
  let envs = batch.envs
  let obsArr = cast[ptr UncheckedArray[cfloat]](obsOut)
  for i in `||<`(0, n, workload = CpuBound):
    resetSlot(envs[i])
    writeObsPtr(envs[i], obsArr, i * ObsDim)

proc tank3d_step*(handle: pointer;
                  actionsIn: ptr cfloat;
                  obsOut: ptr cfloat;
                  rewOut: ptr cfloat;
                  doneOut: ptr uint8;
                  infoOut: ptr cfloat) {.exportc: "tank3d_step", cdecl.} =
  if handle == nil: return
  let batch = cast[ptr VecEnvBatch](handle)
  let n = int(batch.numEnvs)
  let envs = batch.envs
  let acts = cast[ptr UncheckedArray[cfloat]](actionsIn)
  let obsArr = cast[ptr UncheckedArray[cfloat]](obsOut)
  let rews = cast[ptr UncheckedArray[cfloat]](rewOut)
  let dones = cast[ptr UncheckedArray[uint8]](doneOut)
  let infos = cast[ptr UncheckedArray[cfloat]](infoOut)
  for i in `||<`(0, n, workload = CpuBound):
    let lCmd = float32(acts[i * ActDim + 0])
    let rCmd = float32(acts[i * ActDim + 1])
    let res = stepSlot(envs[i], lCmd, rCmd)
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
    writeObsPtr(envs[i], obsArr, i * ObsDim)
