# Native Linux SDL3 + SDL_gpu (Vulkan SPIR-V) 3D Tank Client
# Strict non-nil pointers (zero `lenientnils`) + Nimony 6.0.0 compile-time invariants:
#   - `GpuSession` & `NetSession` exhaustive sum types (impossible states unrepresentable)
#   - `{.passive.}` coroutine match lifecycle (`match_coro.nim`)
#   - Definition-site checked `Policy` & `SimBackend` concepts (`ppo_policy.nim`, `client_sim.nim`)
#   - Zero-cost distinct `SimFrame`, `Meters`, `Radians` units
#   - Live NIF compiler plugin `plugins/check_sim_purity.nim` guarding headless sim
#
# Supports:
#   ./tank_client                           -> Human (WASD+Mouse) vs trained PPO AI (assets/ppo_weights_h48.bin)
#   ./tank_client --spectate                -> Watch two PPO AI tanks race on shared deformable soil
#   ./tank_client --host [port]             -> Host live 2-peer ENet UDP deterministic memcpy rollback match
#   ./tank_client --join <ip> [port]        -> Join live 2-peer ENet UDP rollback match
#   ./tank_client --weights:<path>          -> Load custom Hid=48 or Hid=256 PPO weights
#   ./tank_client --cam:chase|gunner|overview
#   ./tank_client --model:<path>            -> Load articulated glTF 2.0 tank (default assets/tank.glb)
#   ./tank_client --no-gltf                 -> Disable glTF loading and use procedural tank geometry
#   ./tank_client --require-gltf            -> Exit non-zero if any required glTF node (Hull/Turret/Barrel) fails
#   ./tank_client --headless-shot:<out.ppm> -> Render offscreen Vulkan frame (no X11/Wayland needed)
#   ./tank_client --steps:<N>               -> Advance N sim ticks before --headless-shot (default 240)
#   ./tank_client --max-frames:<N>          -> Exit cleanly after N frames and print bit-exact WorldState hash
#   ./tank_client --centerline              -> Start in symmetric centerline staggered formation (z=11.0)
#   ./tank_client --soil-preset:<name>      -> Apply SoilParams preset (default|balanced|firm|deep-mud)
#   ./tank_client --sinkage:<f> --berm:<f> --thixotropy:<f> --mud-drag:<f> --belly-drag:<f> --crater-radius:<f> --crater-depth:<f>
#
# Compile-time optional modules (zero runtime overhead when omitted):
#   -d:hud    -> Dear ImGui (SDL3 + SDL_gpu3) fieldPairs auto-inspector (`make client-hud`)
#   -d:audio  -> miniaudio procedural 3D spatial audio with RAII =destroy (`make client-audio`)

{.passC: "-ffp-contract=off".}

import std / [syncio, math, cmdline, strutils]
import game/sim/tank3d_core
import game/sim/client_sim
import training/ppo_policy
import engine/net/enet
import engine/net/match_coro
import engine/platform/sdl3_gpu
import game/client/client_hud
import game/client/gamepad
import game/client/wan_replay
import engine/platform/cgltf
import game/client/vfx
when defined(hud):
  import engine/platform/cimgui
when defined(audio):
  import game/client/audio_engine

const
  WinWInit = 1280
  WinHInit = 720
when defined(shadowSize512):
  const ShadowSize* = 512'u32
else:
  const ShadowSize* = 1024'u32

type
  Mat4* = array[16, float32]
  Vec4 = array[4, float32]

  TerrainUbo = object
    vp: Mat4
    gridInfo: Vec4

  MeshUbo = object
    mvp: Mat4
    model: Mat4
    params: Vec4

  FragUbo = object
    camPos: Vec4
    fogCol: Vec4
    lightVP: Mat4

  ClientMode* = enum
    cmVsAi, cmSpectate, cmHost, cmJoin

  CamMode* = enum
    camChase, camGunner, camOverview

  GltfNodeOutcome* = object
    loaded*: bool
    status*: GltfLoadStatus
    verts*: uint32

  TankModelReport* = object
    modelPath*: string
    disabled*: bool
    hull*: GltfNodeOutcome
    turret*: GltfNodeOutcome
    barrel*: GltfNodeOutcome

  # Every active GPU handle is strictly non-nil; optional window/readback handles use `nil ptr`.
  GpuMesh = object
    vbo: ptr SDL_GPUBuffer
    vertCount: uint32

  GpuRenderer = object
    dev: ptr SDL_GPUDevice
    win: nil ptr SDL_Window
    headless: bool
    w, h: uint32
    colorFmt: cint
    offColorTex: nil ptr SDL_GPUTexture
    depthTex: nil ptr SDL_GPUTexture
    depthW, depthH: uint32
    soilTex: ptr SDL_GPUTexture
    soilSampler: ptr SDL_GPUSampler
    soilTransfer: ptr SDL_GPUTransferBuffer
    shadowTex: ptr SDL_GPUTexture
    shadowSampler: ptr SDL_GPUSampler
    readbackBuf: nil ptr SDL_GPUTransferBuffer
    terrainPipe: ptr SDL_GPUGraphicsPipeline
    meshPipe: ptr SDL_GPUGraphicsPipeline
    shadowTerrainPipe: ptr SDL_GPUGraphicsPipeline
    shadowMeshPipe: ptr SDL_GPUGraphicsPipeline
    terrainVbo: ptr SDL_GPUBuffer
    terrainIbo: ptr SDL_GPUBuffer
    terrainIdxCount: uint32
    humanHull, humanTurret: GpuMesh
    aiHull, aiTurret: GpuMesh
    barrelMesh: GpuMesh
    modelRep: TankModelReport
    activeGateMesh, idleGateMesh: GpuMesh
    reticleMesh, shellMesh, particleMesh: GpuMesh

  GpuSession* = object
    case
    of GpuDisabled:
      discard
    of GpuActive:
      r: GpuRenderer

# --- Matrix math (column-major, SDL_gpu / Vulkan [0..1] depth, +Y up) ------

func mat4Ident*(): Mat4 =
  result = default(Mat4)
  result[0] = 1.0'f32; result[5] = 1.0'f32; result[10] = 1.0'f32; result[15] = 1.0'f32

func mat4PerspZO*(fovy: Radians; asp, nearZ, farZ: float32): Mat4 =
  result = default(Mat4)
  let f = float32(1.0 / tan(float64(toF32(fovy)) * 0.5))
  let nf = 1.0'f32 / (nearZ - farZ)
  result[0] = f / asp
  result[5] = f
  result[10] = farZ * nf
  result[11] = -1.0'f32
  result[14] = (farZ * nearZ) * nf

func mat4OrthoZO(l, r, b, t, nearZ, farZ: float32): Mat4 =
  result = default(Mat4)
  result[0] = 2.0'f32 / (r - l)
  result[5] = 2.0'f32 / (t - b)
  result[10] = 1.0'f32 / (nearZ - farZ)
  result[12] = -(r + l) / (r - l)
  result[13] = -(t + b) / (t - b)
  result[14] = nearZ / (nearZ - farZ)
  result[15] = 1.0'f32

func mat4Scale(s: float32): Mat4 =
  result = default(Mat4)
  result[0] = s; result[5] = s; result[10] = s; result[15] = 1.0'f32

func mat4LookAt*(eye, ctr, up: Vec3): Mat4 =
  result = default(Mat4)
  var zx = eye.x - ctr.x
  var zy = eye.y - ctr.y
  var zz = eye.z - ctr.z
  var l = float32(sqrt(float64(zx*zx + zy*zy + zz*zz)))
  if l < 1e-6'f32: l = 1.0'f32
  zx /= l; zy /= l; zz /= l

  var xx = up.y * zz - up.z * zy
  var xy = up.z * zx - up.x * zz
  var xz = up.x * zy - up.y * zx
  l = float32(sqrt(float64(xx*xx + xy*xy + xz*xz)))
  if l < 1e-6'f32: l = 1.0'f32
  xx /= l; xy /= l; xz /= l

  let yx = zy * xz - zz * xy
  let yy = zz * xx - zx * xz
  let yz = zx * xy - zy * xx

  result[0] = xx; result[1] = yx; result[2] = zx; result[3] = 0.0'f32
  result[4] = xy; result[5] = yy; result[6] = zy; result[7] = 0.0'f32
  result[8] = xz; result[9] = yz; result[10] = zz; result[11] = 0.0'f32
  result[12] = -(xx*eye.x + xy*eye.y + xz*eye.z)
  result[13] = -(yx*eye.x + yy*eye.y + yz*eye.z)
  result[14] = -(zx*eye.x + zy*eye.y + zz*eye.z)
  result[15] = 1.0'f32

func mat4Mul*(a, b: Mat4): Mat4 =
  result = default(Mat4)
  for c in 0 ..< 4:
    for r in 0 ..< 4:
      result[c*4 + r] =
        a[0*4 + r] * b[c*4 + 0] +
        a[1*4 + r] * b[c*4 + 1] +
        a[2*4 + r] * b[c*4 + 2] +
        a[3*4 + r] * b[c*4 + 3]

func mat4FromQuatPos(q: Quat; p: Vec3): Mat4 =
  result = default(Mat4)
  let x = q.x; let y = q.y; let z = q.z; let w = q.w
  let x2 = x + x; let y2 = y + y; let z2 = z + z
  let xx = x*x2; let xy = x*y2; let xz = x*z2
  let yy = y*y2; let yz = y*z2; let zz = z*z2
  let wx = w*x2; let wy = w*y2; let wz = w*z2
  result[0] = 1.0'f32 - (yy + zz); result[1] = xy + wz; result[2] = xz - wy; result[3] = 0.0'f32
  result[4] = xy - wz; result[5] = 1.0'f32 - (xx + zz); result[6] = yz + wx; result[7] = 0.0'f32
  result[8] = xz + wy; result[9] = yz - wx; result[10] = 1.0'f32 - (xx + yy); result[11] = 0.0'f32
  result[12] = p.x; result[13] = p.y; result[14] = p.z; result[15] = 1.0'f32

func mat4Translate(x, y, z: float32): Mat4 =
  result = mat4Ident()
  result[12] = x; result[13] = y; result[14] = z

func mat4RotY(rad: Radians): Mat4 =
  result = mat4Ident()
  let c = float32(cos(float64(toF32(rad))))
  let s = float32(sin(float64(toF32(rad))))
  result[0] = c; result[2] = -s
  result[8] = s; result[10] = c

func mat4RotZ(rad: Radians): Mat4 =
  result = mat4Ident()
  let c = float32(cos(float64(toF32(rad))))
  let s = float32(sin(float64(toF32(rad))))
  result[0] = c; result[1] = s
  result[4] = -s; result[5] = c

proc mat4Invert(m: Mat4; inv: var Mat4): bool =
  inv = default(Mat4)
  inv[0] = m[5]*m[10]*m[15]-m[5]*m[11]*m[14]-m[9]*m[6]*m[15]+m[9]*m[7]*m[14]+m[13]*m[6]*m[11]-m[13]*m[7]*m[10]
  inv[4] = -m[4]*m[10]*m[15]+m[4]*m[11]*m[14]+m[8]*m[6]*m[15]-m[8]*m[7]*m[14]-m[12]*m[6]*m[11]+m[12]*m[7]*m[10]
  inv[8] = m[4]*m[9]*m[15]-m[4]*m[11]*m[13]-m[8]*m[5]*m[15]+m[8]*m[7]*m[13]+m[12]*m[5]*m[11]-m[12]*m[7]*m[9]
  inv[12] = -m[4]*m[9]*m[14]+m[4]*m[10]*m[13]+m[8]*m[5]*m[14]-m[8]*m[6]*m[13]-m[12]*m[5]*m[10]+m[12]*m[6]*m[9]
  inv[1] = -m[1]*m[10]*m[15]+m[1]*m[11]*m[14]+m[9]*m[2]*m[15]-m[9]*m[3]*m[14]-m[13]*m[2]*m[11]+m[13]*m[3]*m[10]
  inv[5] = m[0]*m[10]*m[15]-m[0]*m[11]*m[14]-m[8]*m[2]*m[15]+m[8]*m[3]*m[14]+m[12]*m[2]*m[11]-m[12]*m[3]*m[10]
  inv[9] = -m[0]*m[9]*m[15]+m[0]*m[11]*m[13]+m[8]*m[1]*m[15]-m[8]*m[3]*m[13]-m[12]*m[1]*m[11]+m[12]*m[3]*m[9]
  inv[13] = m[0]*m[9]*m[14]-m[0]*m[10]*m[13]-m[8]*m[1]*m[14]+m[8]*m[2]*m[13]+m[12]*m[1]*m[10]-m[12]*m[2]*m[9]
  inv[2] = m[1]*m[6]*m[15]-m[1]*m[7]*m[14]-m[5]*m[2]*m[15]+m[5]*m[3]*m[14]+m[13]*m[2]*m[7]-m[13]*m[3]*m[6]
  inv[6] = -m[0]*m[6]*m[15]+m[0]*m[7]*m[14]+m[4]*m[2]*m[15]-m[4]*m[3]*m[14]-m[12]*m[2]*m[7]+m[12]*m[3]*m[6]
  inv[10] = m[0]*m[5]*m[15]-m[0]*m[7]*m[13]-m[4]*m[1]*m[15]+m[4]*m[3]*m[13]+m[12]*m[1]*m[7]-m[12]*m[3]*m[5]
  inv[14] = -m[0]*m[5]*m[14]+m[0]*m[6]*m[13]+m[4]*m[1]*m[14]-m[4]*m[2]*m[13]-m[12]*m[1]*m[6]+m[12]*m[2]*m[5]
  inv[3] = -m[1]*m[6]*m[11]+m[1]*m[7]*m[10]+m[5]*m[2]*m[11]-m[5]*m[3]*m[10]-m[9]*m[2]*m[7]+m[9]*m[3]*m[6]
  inv[7] = m[0]*m[6]*m[11]-m[0]*m[7]*m[10]-m[4]*m[2]*m[11]+m[4]*m[3]*m[10]+m[8]*m[2]*m[7]-m[8]*m[3]*m[6]
  inv[11] = -m[0]*m[5]*m[11]+m[0]*m[7]*m[9]+m[4]*m[1]*m[11]-m[4]*m[3]*m[9]-m[8]*m[1]*m[7]+m[8]*m[3]*m[5]
  inv[15] = m[0]*m[5]*m[10]-m[0]*m[6]*m[9]-m[4]*m[1]*m[10]+m[4]*m[2]*m[9]+m[8]*m[1]*m[6]-m[8]*m[2]*m[5]
  let det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12]
  if abs(det) < 1e-12'f32:
    return false
  let invDet = 1.0'f32 / det
  for i in 0 ..< 16:
    inv[i] *= invDet
  result = true

# --- Procedural 3D Meshes & Shader Loading ---------------------------------

proc readBinaryFile(path: string): seq[uint8] =
  result = @[]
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
  result = newSeq[uint8](sz)
  if sz > 0:
    discard f.readBuffer(addr result[0], sz)
  f.close()

proc appendBox(v: var seq[float32]; cx, cy, cz, hx, hy, hz, r, g, b: float32) =
  let faces: array[6, tuple[n: array[3, float32], pts: array[4, array[3, float32]]]] = [
    ([ 1.0'f32, 0.0'f32, 0.0'f32], [[ hx,-hy,-hz],[ hx, hy,-hz],[ hx, hy, hz],[ hx,-hy, hz]]),
    ([-1.0'f32, 0.0'f32, 0.0'f32], [[-hx,-hy, hz],[-hx, hy, hz],[-hx, hy,-hz],[-hx,-hy,-hz]]),
    ([ 0.0'f32, 1.0'f32, 0.0'f32], [[-hx, hy,-hz],[-hx, hy, hz],[ hx, hy, hz],[ hx, hy,-hz]]),
    ([ 0.0'f32,-1.0'f32, 0.0'f32], [[-hx,-hy, hz],[-hx,-hy,-hz],[ hx,-hy,-hz],[ hx,-hy, hz]]),
    ([ 0.0'f32, 0.0'f32, 1.0'f32], [[-hx,-hy, hz],[ hx,-hy, hz],[ hx, hy, hz],[-hx, hy, hz]]),
    ([ 0.0'f32, 0.0'f32,-1.0'f32], [[ hx,-hy,-hz],[-hx,-hy,-hz],[-hx, hy,-hz],[ hx, hy,-hz]])
  ]
  let triIdx: array[6, int] = [0, 1, 2, 0, 2, 3]
  for f in faces:
    for ti in triIdx:
      let p = f.pts[ti]
      v.add(p[0] + cx); v.add(p[1] + cy); v.add(p[2] + cz)
      v.add(f.n[0]); v.add(f.n[1]); v.add(f.n[2])
      v.add(r); v.add(g); v.add(b)

proc submitBufferUpload(dev: ptr SDL_GPUDevice; tbuf: ptr SDL_GPUTransferBuffer;
                        gpuBuf: ptr SDL_GPUBuffer; sizeBytes: uint32): bool =
  let cmd = SDL_AcquireGPUCommandBuffer(dev)
  if cmd == nil:
    echo "ERROR: SDL_AcquireGPUCommandBuffer failed: ", SDL_GetError()
    return false
  let cp = SDL_BeginGPUCopyPass(cmd)
  if cp == nil:
    echo "ERROR: SDL_BeginGPUCopyPass failed: ", SDL_GetError()
    discard SDL_SubmitGPUCommandBuffer(cmd)
    return false
  var src = SDL_GPUTransferBufferLocation(transfer_buffer: tbuf, offset: 0'u32)
  var dst = SDL_GPUBufferRegion(buffer: gpuBuf, offset: 0'u32, size: sizeBytes)
  SDL_UploadToGPUBuffer(cp, addr src, addr dst, false)
  SDL_EndGPUCopyPass(cp)
  if not SDL_SubmitGPUCommandBuffer(cmd):
    echo "ERROR: SDL_SubmitGPUCommandBuffer failed: ", SDL_GetError()
    return false
  result = true

proc uploadBuffer(dev: ptr SDL_GPUDevice; usage: uint32; data: pointer; sizeBytes: uint32): nil ptr SDL_GPUBuffer =
  var bInfo = default(SDL_GPUBufferCreateInfo)
  bInfo.usage = usage
  bInfo.size = sizeBytes
  let gpuBuf = SDL_CreateGPUBuffer(dev, addr bInfo)
  if gpuBuf == nil:
    return nil

  var tInfo = default(SDL_GPUTransferBufferCreateInfo)
  tInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD
  tInfo.size = sizeBytes
  let tbuf = SDL_CreateGPUTransferBuffer(dev, addr tInfo)
  if tbuf == nil:
    SDL_ReleaseGPUBuffer(dev, gpuBuf)
    return nil

  var ok = false
  let mapped = SDL_MapGPUTransferBuffer(dev, tbuf, false)
  if mapped == nil:
    echo "ERROR: SDL_MapGPUTransferBuffer failed: ", SDL_GetError()
  else:
    discard cMemcpy(mapped, data, csize_t(sizeBytes))
    SDL_UnmapGPUTransferBuffer(dev, tbuf)
    ok = submitBufferUpload(dev, tbuf, gpuBuf, sizeBytes)

  SDL_ReleaseGPUTransferBuffer(dev, tbuf)
  if not ok:
    SDL_ReleaseGPUBuffer(dev, gpuBuf)
    return nil
  result = gpuBuf

proc createGpuMesh(dev: ptr SDL_GPUDevice; verts: var seq[float32]; ok: var bool): ptr SDL_GPUBuffer =
  let byteLen = uint32(verts.len * sizeof(float32))
  let buf = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_VERTEX, addr verts[0], byteLen)
  if buf == nil:
    echo "ERROR: failed to upload GPU mesh buffer"
    ok = false
    quit(1)
  result = buf

proc makeHullMesh(dev: ptr SDL_GPUDevice; hr, hg, hb, sr, sg, sb: float32; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, -0.58, -1.35, 2.08, 0.42, 0.34, 0.14, 0.15, 0.17)
  appendBox(v, 0.0, -0.58,  1.35, 2.08, 0.42, 0.34, 0.14, 0.15, 0.17)
  appendBox(v, 0.0,  0.04,  0.00, 2.15, 0.40, 1.12, hr, hg, hb)
  appendBox(v, 1.25, 0.46,  0.00, 0.72, 0.05, 0.36, sr, sg, sb)
  appendBox(v, 2.14, 0.16, -0.72, 0.08, 0.10, 0.16, 1.0, 0.94, 0.65)
  appendBox(v, 2.14, 0.16,  0.72, 0.08, 0.10, 0.16, 1.0, 0.94, 0.65)
  appendBox(v,-1.35, 0.46,  0.00, 0.55, 0.05, 0.72, 0.18, 0.20, 0.22)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

proc makeTurretMesh(dev: ptr SDL_GPUDevice; tr, tg, tb, ar, ag, ab: float32; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, -0.15, 0.0, 0.0, 0.98, 0.32, 0.78, tr, tg, tb)
  appendBox(v, -0.35, 0.36, -0.22, 0.26, 0.09, 0.26, ar, ag, ab)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

proc makeBarrelMesh(dev: ptr SDL_GPUDevice; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 1.55, 0.02, 0.0, 1.25, 0.10, 0.10, 0.22, 0.26, 0.28)
  appendBox(v, 2.75, 0.02, 0.0, 0.18, 0.14, 0.14, 0.14, 0.16, 0.18)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

func allGltfNodesLoaded*(rep: TankModelReport): bool =
  (not rep.disabled) and rep.hull.loaded and rep.turret.loaded and rep.barrel.loaded

func anyGltfNodeLoaded*(rep: TankModelReport): bool =
  (not rep.disabled) and (rep.hull.loaded or rep.turret.loaded or rep.barrel.loaded)

func mergeNodeOutcome*(a, b: GltfNodeOutcome): GltfNodeOutcome =
  if a.loaded and b.loaded: a
  elif not a.loaded: a
  else: b

proc formatNodeOutcome*(name: string; o: GltfNodeOutcome; disabled: bool): string =
  if o.loaded:
    result = name & "=gltf(" & $o.verts & "v)"
  elif disabled:
    result = name & "=procedural(" & $o.verts & "v, disabled)"
  else:
    result = name & "=procedural(" & $o.verts & "v, " & $gltfStatusName(o.status) & ")"

proc formatTankModelReport*(rep: TankModelReport): string =
  let nodes = formatNodeOutcome("Hull", rep.hull, rep.disabled) & ", " &
              formatNodeOutcome("Turret", rep.turret, rep.disabled) & ", " &
              formatNodeOutcome("Barrel", rep.barrel, rep.disabled)
  if rep.disabled:
    result = "INFO: glTF tank loading disabled (--no-gltf) — using procedural geometry (" & nodes & ")"
  elif allGltfNodesLoaded(rep):
    result = "Loaded glTF 2.0 articulated tank: " & rep.modelPath & " (" & nodes & ")"
  elif anyGltfNodeLoaded(rep):
    result = "WARN: partial glTF 2.0 tank load for " & rep.modelPath &
             " — procedural fallback active (" & nodes & ")"
  else:
    result = "WARN: failed to load glTF 2.0 tank " & rep.modelPath &
             " — using procedural fallback (" & nodes & ")"

proc probeTankGltfNode(glbPath, nodeName: string; procVerts: uint32): GltfNodeOutcome =
  if glbPath.len == 0:
    return GltfNodeOutcome(loaded: false, status: gltfOk, verts: procVerts)
  var v: seq[float32] = @[]
  let st = loadGltfNodeVertsStatus(glbPath, nodeName, 1.0'f32, 1.0'f32, 1.0'f32, v)
  if st == gltfOk:
    return GltfNodeOutcome(loaded: true, status: gltfOk, verts: uint32(v.len div 9))
  GltfNodeOutcome(loaded: false, status: st, verts: procVerts)

proc probeTankGltfReport*(glbPath: string): TankModelReport =
  result = TankModelReport(
    modelPath: glbPath,
    disabled: glbPath.len == 0,
    hull: probeTankGltfNode(glbPath, "Hull", 252'u32),
    turret: probeTankGltfNode(glbPath, "Turret", 72'u32),
    barrel: probeTankGltfNode(glbPath, "Barrel", 72'u32)
  )

proc loadOrMakeHull(dev: ptr SDL_GPUDevice; glbPath: string;
                    hr, hg, hb, sr, sg, sb: float32; ok: var bool;
                    outcome: var GltfNodeOutcome): GpuMesh =
  var v: seq[float32] = @[]
  var st = gltfOk
  if glbPath.len > 0:
    st = loadGltfNodeVertsStatus(glbPath, "Hull", hr, hg, hb, v)
    if st == gltfOk:
      let cnt = uint32(v.len div 9)
      outcome = GltfNodeOutcome(loaded: true, status: gltfOk, verts: cnt)
      return GpuMesh(vbo: createGpuMesh(dev, v, ok), vertCount: cnt)
  result = makeHullMesh(dev, hr, hg, hb, sr, sg, sb, ok)
  outcome = GltfNodeOutcome(loaded: false, status: st, verts: result.vertCount)

proc loadOrMakeTurret(dev: ptr SDL_GPUDevice; glbPath: string;
                      tr, tg, tb, ar, ag, ab: float32; ok: var bool;
                      outcome: var GltfNodeOutcome): GpuMesh =
  var v: seq[float32] = @[]
  var st = gltfOk
  if glbPath.len > 0:
    st = loadGltfNodeVertsStatus(glbPath, "Turret", tr, tg, tb, v)
    if st == gltfOk:
      let cnt = uint32(v.len div 9)
      outcome = GltfNodeOutcome(loaded: true, status: gltfOk, verts: cnt)
      return GpuMesh(vbo: createGpuMesh(dev, v, ok), vertCount: cnt)
  result = makeTurretMesh(dev, tr, tg, tb, ar, ag, ab, ok)
  outcome = GltfNodeOutcome(loaded: false, status: st, verts: result.vertCount)

proc loadOrMakeBarrel(dev: ptr SDL_GPUDevice; glbPath: string; ok: var bool;
                      outcome: var GltfNodeOutcome): GpuMesh =
  var v: seq[float32] = @[]
  var st = gltfOk
  if glbPath.len > 0:
    st = loadGltfNodeVertsStatus(glbPath, "Barrel", 1.0'f32, 1.0'f32, 1.0'f32, v)
    if st == gltfOk:
      let cnt = uint32(v.len div 9)
      outcome = GltfNodeOutcome(loaded: true, status: gltfOk, verts: cnt)
      return GpuMesh(vbo: createGpuMesh(dev, v, ok), vertCount: cnt)
  result = makeBarrelMesh(dev, ok)
  outcome = GltfNodeOutcome(loaded: false, status: st, verts: result.vertCount)

type
  TankGpuMeshes = object
    humanHull, humanTurret: GpuMesh
    aiHull, aiTurret: GpuMesh
    barrelMesh: GpuMesh
    report: TankModelReport

proc loadTankMeshes(dev: ptr SDL_GPUDevice; modelPath: string; ok: var bool): TankGpuMeshes =
  var hOut, ahOut, tOut, atOut, bOut = default(GltfNodeOutcome)
  let humanHull = loadOrMakeHull(dev, modelPath, 0.36, 0.55, 0.23, 0.85, 0.95, 0.25, ok, hOut)
  let humanTurret = loadOrMakeTurret(dev, modelPath, 0.46, 0.67, 0.29, 0.95, 0.78, 0.18, ok, tOut)
  let aiHull = loadOrMakeHull(dev, modelPath, 0.16, 0.44, 0.68, 0.35, 0.85, 0.98, ok, ahOut)
  let aiTurret = loadOrMakeTurret(dev, modelPath, 0.22, 0.56, 0.82, 0.55, 0.92, 1.0, ok, atOut)
  let barrel = loadOrMakeBarrel(dev, modelPath, ok, bOut)
  let rep = TankModelReport(
    modelPath: modelPath,
    disabled: modelPath.len == 0,
    hull: mergeNodeOutcome(hOut, ahOut),
    turret: mergeNodeOutcome(tOut, atOut),
    barrel: bOut
  )
  echo formatTankModelReport(rep)
  result = TankGpuMeshes(
    humanHull: humanHull, humanTurret: humanTurret,
    aiHull: aiHull, aiTurret: aiTurret,
    barrelMesh: barrel, report: rep
  )

proc makeGateMesh(dev: ptr SDL_GPUDevice; r, g, b: float32; active: bool; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  let h = if active: 3.2'f32 else: 1.7'f32
  let w = if active: 3.4'f32 else: 2.2'f32
  appendBox(v, 0.0, h, -w, 0.20, h, 0.20, r, g, b)
  appendBox(v, 0.0, h,  w, 0.20, h, 0.20, r, g, b)
  if active:
    appendBox(v, 0.0, h * 2.0'f32 - 0.35'f32, 0.0, 0.16, 0.35, w + 0.2'f32, r, g, b)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

proc makeReticleMesh(dev: ptr SDL_GPUDevice; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, 0.18,  1.0, 1.0, 0.05, 0.12, 1.0, 0.80, 0.18)
  appendBox(v, 0.0, 0.18, -1.0, 1.0, 0.05, 0.12, 1.0, 0.80, 0.18)
  appendBox(v, 1.0, 0.18,  0.0, 0.12, 0.05, 1.0, 1.0, 0.80, 0.18)
  appendBox(v,-1.0, 0.18,  0.0, 0.12, 0.05, 1.0, 1.0, 0.80, 0.18)
  appendBox(v, 0.0, 0.18,  0.0, 0.18, 0.06, 0.18, 1.0, 0.45, 0.15)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

proc makeShellMesh(dev: ptr SDL_GPUDevice; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, 0.0, 0.0, 0.42, 0.20, 0.20, 1.0, 0.82, 0.25)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

proc makeParticleMesh(dev: ptr SDL_GPUDevice; ok: var bool): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0)
  let buf = createGpuMesh(dev, v, ok)
  result = GpuMesh(vbo: buf, vertCount: uint32(v.len div 9))

proc loadGpuShader(dev: ptr SDL_GPUDevice; shaderDir, baseName: string; stage: cint;
                   numSamplers, numUniforms: uint32): nil ptr SDL_GPUShader =
  let fmts = SDL_GetGPUShaderFormats(dev)
  var ext = ".spv"
  var fmt = SDL_GPU_SHADERFORMAT_SPIRV
  var entry: cstring = "main"
  if (fmts and SDL_GPU_SHADERFORMAT_MSL) != 0'u32:
    ext = ".msl"
    fmt = SDL_GPU_SHADERFORMAT_MSL
    entry = "main0"
  elif (fmts and SDL_GPU_SHADERFORMAT_DXIL) != 0'u32:
    ext = ".dxil"
    fmt = SDL_GPU_SHADERFORMAT_DXIL
    entry = "main"
  let path = shaderDir & "/" & baseName & ext
  var bytes = readBinaryFile(path)
  if bytes.len == 0:
    echo "ERROR: failed to load GPU shader: ", path
    return nil
  var info = default(SDL_GPUShaderCreateInfo)
  info.code_size = csize_t(bytes.len)
  info.code = addr bytes[0]
  info.entrypoint = entry
  info.format = fmt
  info.stage = stage
  info.num_samplers = numSamplers
  info.num_uniform_buffers = numUniforms
  result = SDL_CreateGPUShader(dev, addr info)
  if result == nil:
    echo "ERROR: SDL_CreateGPUShader(", path, "): ", SDL_GetError()

proc ensureDepthTex(r: var GpuRenderer; w, h: uint32) =
  let old = r.depthTex
  if old != nil and r.depthW == w and r.depthH == h:
    return
  if old != nil:
    SDL_ReleaseGPUTexture(r.dev, old)
  var info = default(SDL_GPUTextureCreateInfo)
  info.`type` = SDL_GPU_TEXTURETYPE_2D
  info.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT
  info.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET
  info.width = w
  info.height = h
  info.layer_count_or_depth = 1'u32
  info.num_levels = 1'u32
  info.sample_count = SDL_GPU_SAMPLECOUNT_1
  r.depthTex = SDL_CreateGPUTexture(r.dev, addr info)
  r.depthW = w
  r.depthH = h

type
  GpuDeviceInit = object
    ok: bool
    win: nil ptr SDL_Window
    dev: nil ptr SDL_GPUDevice
    colorFmt: cint
    offColorTex: nil ptr SDL_GPUTexture
    readbackBuf: nil ptr SDL_GPUTransferBuffer

  SoilResources = object
    ok: bool
    tex: nil ptr SDL_GPUTexture
    sampler: nil ptr SDL_GPUSampler
    transfer: nil ptr SDL_GPUTransferBuffer

  ShadowResources = object
    ok: bool
    tex: nil ptr SDL_GPUTexture
    sampler: nil ptr SDL_GPUSampler

  GpuPipelines = object
    ok: bool
    terrain: nil ptr SDL_GPUGraphicsPipeline
    mesh: nil ptr SDL_GPUGraphicsPipeline
    shadowTerrain: nil ptr SDL_GPUGraphicsPipeline
    shadowMesh: nil ptr SDL_GPUGraphicsPipeline

  TerrainBuffers = object
    ok: bool
    vbo: nil ptr SDL_GPUBuffer
    ibo: nil ptr SDL_GPUBuffer
    idxCount: uint32

proc createOffscreenTarget(dev: ptr SDL_GPUDevice; w, h: uint32;
                           colorFmt: cint;
                           init: var GpuDeviceInit) =
  var cInfo = default(SDL_GPUTextureCreateInfo)
  cInfo.`type` = SDL_GPU_TEXTURETYPE_2D
  cInfo.format = colorFmt
  cInfo.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET
  cInfo.width = w
  cInfo.height = h
  cInfo.layer_count_or_depth = 1'u32
  cInfo.num_levels = 1'u32
  cInfo.sample_count = SDL_GPU_SAMPLECOUNT_1
  init.offColorTex = SDL_CreateGPUTexture(dev, addr cInfo)

  var rbInfo = default(SDL_GPUTransferBufferCreateInfo)
  rbInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD
  rbInfo.size = w * h * 4'u32
  init.readbackBuf = SDL_CreateGPUTransferBuffer(dev, addr rbInfo)

proc createSoilResources(dev: ptr SDL_GPUDevice): SoilResources =
  result = default(SoilResources)
  var sInfo = default(SDL_GPUTextureCreateInfo)
  sInfo.`type` = SDL_GPU_TEXTURETYPE_2D
  sInfo.format = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT
  sInfo.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER
  sInfo.width = uint32(GridW)
  sInfo.height = uint32(GridD)
  sInfo.layer_count_or_depth = 1'u32
  sInfo.num_levels = 1'u32
  sInfo.sample_count = SDL_GPU_SAMPLECOUNT_1
  result.tex = SDL_CreateGPUTexture(dev, addr sInfo)

  var smpInfo = default(SDL_GPUSamplerCreateInfo)
  smpInfo.min_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mag_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST
  smpInfo.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  result.sampler = SDL_CreateGPUSampler(dev, addr smpInfo)

  var stInfo = default(SDL_GPUTransferBufferCreateInfo)
  stInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD
  stInfo.size = uint32(GridCells * 4 * sizeof(float32))
  result.transfer = SDL_CreateGPUTransferBuffer(dev, addr stInfo)
  result.ok = result.tex != nil and result.sampler != nil and result.transfer != nil
  if not result.ok:
    echo "ERROR: failed to create soil GPU resources: ", SDL_GetError()

proc createShadowResources(dev: ptr SDL_GPUDevice): ShadowResources =
  result = default(ShadowResources)
  var dInfo = default(SDL_GPUTextureCreateInfo)
  dInfo.`type` = SDL_GPU_TEXTURETYPE_2D
  dInfo.format = SDL_GPU_TEXTUREFORMAT_D32_FLOAT
  dInfo.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET or SDL_GPU_TEXTUREUSAGE_SAMPLER
  dInfo.width = ShadowSize
  dInfo.height = ShadowSize
  dInfo.layer_count_or_depth = 1'u32
  dInfo.num_levels = 1'u32
  dInfo.sample_count = SDL_GPU_SAMPLECOUNT_1
  result.tex = SDL_CreateGPUTexture(dev, addr dInfo)

  var smpInfo = default(SDL_GPUSamplerCreateInfo)
  smpInfo.min_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mag_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST
  smpInfo.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL
  smpInfo.enable_compare = true
  result.sampler = SDL_CreateGPUSampler(dev, addr smpInfo)
  result.ok = result.tex != nil and result.sampler != nil

proc createTerrainPipelines(dev: ptr SDL_GPUDevice;
                            tVert, tFrag, sFrag: ptr SDL_GPUShader;
                            colorFmt: cint; res: var GpuPipelines) =
  var colorDesc = default(SDL_GPUColorTargetDescription)
  colorDesc.format = colorFmt
  var tVbDesc = SDL_GPUVertexBufferDescription(slot: 0'u32, pitch: 8'u32, input_rate: SDL_GPU_VERTEXINPUTRATE_VERTEX, instance_step_rate: 0'u32)
  var tAttr = SDL_GPUVertexAttribute(location: 0'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2, offset: 0'u32)
  var tPipeInfo = default(SDL_GPUGraphicsPipelineCreateInfo)
  tPipeInfo.vertex_shader = tVert
  tPipeInfo.fragment_shader = tFrag
  tPipeInfo.vertex_input_state = SDL_GPUVertexInputState(
    vertex_buffer_descriptions: addr tVbDesc, num_vertex_buffers: 1'u32,
    vertex_attributes: addr tAttr, num_vertex_attributes: 1'u32
  )
  tPipeInfo.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST
  tPipeInfo.rasterizer_state = SDL_GPURasterizerState(
    fill_mode: SDL_GPU_FILLMODE_FILL, cull_mode: SDL_GPU_CULLMODE_NONE,
    front_face: SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE, enable_depth_clip: true
  )
  tPipeInfo.depth_stencil_state = SDL_GPUDepthStencilState(
    compare_op: SDL_GPU_COMPAREOP_LESS, enable_depth_test: true,
    enable_depth_write: true, enable_stencil_test: false
  )
  tPipeInfo.target_info = SDL_GPUGraphicsPipelineTargetInfo(
    color_target_descriptions: addr colorDesc, num_color_targets: 1'u32,
    depth_stencil_format: SDL_GPU_TEXTUREFORMAT_D32_FLOAT, has_depth_stencil_target: true
  )
  res.terrain = SDL_CreateGPUGraphicsPipeline(dev, addr tPipeInfo)

  var stPipeInfo = tPipeInfo
  stPipeInfo.fragment_shader = sFrag
  stPipeInfo.target_info = SDL_GPUGraphicsPipelineTargetInfo(
    color_target_descriptions: nil, num_color_targets: 0'u32,
    depth_stencil_format: SDL_GPU_TEXTUREFORMAT_D32_FLOAT, has_depth_stencil_target: true
  )
  res.shadowTerrain = SDL_CreateGPUGraphicsPipeline(dev, addr stPipeInfo)

proc createMeshPipelines(dev: ptr SDL_GPUDevice;
                         mVert, mFrag, sFrag: ptr SDL_GPUShader;
                         colorFmt: cint; res: var GpuPipelines) =
  var colorDesc = default(SDL_GPUColorTargetDescription)
  colorDesc.format = colorFmt
  var mVbDesc = SDL_GPUVertexBufferDescription(slot: 0'u32, pitch: 36'u32, input_rate: SDL_GPU_VERTEXINPUTRATE_VERTEX, instance_step_rate: 0'u32)
  var mAttrs: array[3, SDL_GPUVertexAttribute] = [
    SDL_GPUVertexAttribute(location: 0'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offset: 0'u32),
    SDL_GPUVertexAttribute(location: 1'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offset: 12'u32),
    SDL_GPUVertexAttribute(location: 2'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offset: 24'u32)
  ]
  var mPipeInfo = default(SDL_GPUGraphicsPipelineCreateInfo)
  mPipeInfo.vertex_shader = mVert
  mPipeInfo.fragment_shader = mFrag
  mPipeInfo.vertex_input_state = SDL_GPUVertexInputState(
    vertex_buffer_descriptions: addr mVbDesc, num_vertex_buffers: 1'u32,
    vertex_attributes: addr mAttrs[0], num_vertex_attributes: 3'u32
  )
  mPipeInfo.primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST
  mPipeInfo.rasterizer_state = SDL_GPURasterizerState(
    fill_mode: SDL_GPU_FILLMODE_FILL, cull_mode: SDL_GPU_CULLMODE_NONE,
    front_face: SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE, enable_depth_clip: true
  )
  mPipeInfo.depth_stencil_state = SDL_GPUDepthStencilState(
    compare_op: SDL_GPU_COMPAREOP_LESS, enable_depth_test: true,
    enable_depth_write: true, enable_stencil_test: false
  )
  mPipeInfo.target_info = SDL_GPUGraphicsPipelineTargetInfo(
    color_target_descriptions: addr colorDesc, num_color_targets: 1'u32,
    depth_stencil_format: SDL_GPU_TEXTUREFORMAT_D32_FLOAT, has_depth_stencil_target: true
  )
  res.mesh = SDL_CreateGPUGraphicsPipeline(dev, addr mPipeInfo)

  var smPipeInfo = mPipeInfo
  smPipeInfo.fragment_shader = sFrag
  smPipeInfo.target_info = SDL_GPUGraphicsPipelineTargetInfo(
    color_target_descriptions: nil, num_color_targets: 0'u32,
    depth_stencil_format: SDL_GPU_TEXTUREFORMAT_D32_FLOAT, has_depth_stencil_target: true
  )
  res.shadowMesh = SDL_CreateGPUGraphicsPipeline(dev, addr smPipeInfo)

proc createGpuPipelines(dev: ptr SDL_GPUDevice; shaderDir: string;
                        colorFmt: cint): GpuPipelines =
  result = default(GpuPipelines)
  let tVert = loadGpuShader(dev, shaderDir, "terrain.vert", SDL_GPU_SHADERSTAGE_VERTEX, 1'u32, 1'u32)
  let tFrag = loadGpuShader(dev, shaderDir, "terrain.frag", SDL_GPU_SHADERSTAGE_FRAGMENT, 1'u32, 1'u32)
  let mVert = loadGpuShader(dev, shaderDir, "mesh.vert", SDL_GPU_SHADERSTAGE_VERTEX, 0'u32, 1'u32)
  let mFrag = loadGpuShader(dev, shaderDir, "mesh.frag", SDL_GPU_SHADERSTAGE_FRAGMENT, 1'u32, 1'u32)
  let sFrag = loadGpuShader(dev, shaderDir, "shadow.frag", SDL_GPU_SHADERSTAGE_FRAGMENT, 0'u32, 0'u32)
  if tVert == nil or tFrag == nil or mVert == nil or mFrag == nil or sFrag == nil:
    return
  createTerrainPipelines(dev, tVert, tFrag, sFrag, colorFmt, result)
  createMeshPipelines(dev, mVert, mFrag, sFrag, colorFmt, result)
  SDL_ReleaseGPUShader(dev, tVert); SDL_ReleaseGPUShader(dev, tFrag)
  SDL_ReleaseGPUShader(dev, mVert); SDL_ReleaseGPUShader(dev, mFrag)
  SDL_ReleaseGPUShader(dev, sFrag)
  result.ok = result.terrain != nil and result.mesh != nil and
              result.shadowTerrain != nil and result.shadowMesh != nil
  if not result.ok:
    echo "ERROR: SDL_CreateGPUGraphicsPipeline failed: ", SDL_GetError()

proc createTerrainBuffers(dev: ptr SDL_GPUDevice): TerrainBuffers =
  result = default(TerrainBuffers)
  var gVerts = newSeq[float32](GridCells * 2)
  for iz in 0 ..< GridD:
    for ix in 0 ..< GridW:
      let i = iz * GridW + ix
      gVerts[i * 2 + 0] = float32(ix)
      gVerts[i * 2 + 1] = float32(iz)
  var gIdx = newSeq[uint16]((GridW - 1) * (GridD - 1) * 6)
  var wi = 0
  for iz in 0 ..< GridD - 1:
    for ix in 0 ..< GridW - 1:
      let i00 = uint16(iz * GridW + ix)
      let i10 = i00 + 1'u16
      let i01 = i00 + uint16(GridW)
      let i11 = i01 + 1'u16
      gIdx[wi] = i00; wi += 1; gIdx[wi] = i01; wi += 1; gIdx[wi] = i10; wi += 1
      gIdx[wi] = i10; wi += 1; gIdx[wi] = i01; wi += 1; gIdx[wi] = i11; wi += 1
  result.vbo = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_VERTEX, addr gVerts[0], uint32(gVerts.len * sizeof(float32)))
  result.ibo = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_INDEX, addr gIdx[0], uint32(gIdx.len * sizeof(uint16)))
  result.idxCount = uint32(gIdx.len)
  result.ok = result.vbo != nil and result.ibo != nil
  if not result.ok:
    echo "ERROR: failed to upload terrain mesh buffers"

proc initGpuDeviceAndWindow(headless: bool; w, h: uint32): GpuDeviceInit =
  result = default(GpuDeviceInit)
  result.colorFmt = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM
  let sdlOk = if not headless:
    SDL_Init(SDL_INIT_VIDEO or SDL_INIT_GAMEPAD) or SDL_Init(SDL_INIT_VIDEO)
  else:
    SDL_Init(SDL_INIT_VIDEO)
  if not sdlOk:
    echo "ERROR: SDL_Init failed: ", SDL_GetError()
    return
  if not headless:
    result.win = SDL_CreateWindow("Tank3D (SDL3 + SDL_gpu)", cint(w), cint(h), SDL_WINDOW_RESIZABLE)
    if result.win == nil:
      echo "ERROR: SDL_CreateWindow failed: ", SDL_GetError()
      return
  let wantFmts = SDL_GPU_SHADERFORMAT_SPIRV or SDL_GPU_SHADERFORMAT_MSL or SDL_GPU_SHADERFORMAT_DXIL
  let drvPref: nil cstring = when defined(macosx) or defined(windows): nil else: "vulkan"
  let createdDev = SDL_CreateGPUDevice(wantFmts, false, drvPref)
  if createdDev == nil:
    echo "ERROR: SDL_CreateGPUDevice failed: ", SDL_GetError()
    return
  result.dev = createdDev
  let drv = SDL_GetGPUDeviceDriver(createdDev)
  if drv != nil: echo "SDL_gpu driver: ", drv
  if headless:
    createOffscreenTarget(createdDev, w, h, result.colorFmt, result)
    result.ok = result.offColorTex != nil and result.readbackBuf != nil
    if not result.ok:
      echo "ERROR: failed to create offscreen render target: ", SDL_GetError()
    return
  let wNonNil = result.win
  if wNonNil == nil or not SDL_ClaimWindowForGPUDevice(createdDev, wNonNil):
    echo "ERROR: SDL_ClaimWindowForGPUDevice failed: ", SDL_GetError()
    return
  result.colorFmt = SDL_GetGPUSwapchainTextureFormat(createdDev, wNonNil)
  result.ok = true

proc initGpuSession(shaderDir, modelPath: string; headless: bool): GpuSession =
  ## Narrows every fallible SDL3 constructor once at the boundary and returns
  ## either `GpuDisabled()` or `GpuActive(r)` where all core handles are non-nil.
  let w = uint32(WinWInit)
  let h = uint32(WinHInit)
  let di = initGpuDeviceAndWindow(headless, w, h)
  let dev = di.dev
  if not di.ok or dev == nil: return GpuDisabled()

  let soil = createSoilResources(dev)
  let sh = createShadowResources(dev)
  let pipes = createGpuPipelines(dev, shaderDir, di.colorFmt)
  let tbuf = createTerrainBuffers(dev)
  let soilTex = soil.tex; let soilSampler = soil.sampler; let soilTransfer = soil.transfer
  let shTex = sh.tex; let shSampler = sh.sampler
  let terrainPipe = pipes.terrain; let meshPipe = pipes.mesh
  let shTerrainPipe = pipes.shadowTerrain; let shMeshPipe = pipes.shadowMesh
  let terrainVbo = tbuf.vbo; let terrainIbo = tbuf.ibo
  if not (soil.ok and sh.ok and pipes.ok and tbuf.ok) or
     soilTex == nil or soilSampler == nil or soilTransfer == nil or
     shTex == nil or shSampler == nil or terrainPipe == nil or meshPipe == nil or
     shTerrainPipe == nil or shMeshPipe == nil or terrainVbo == nil or terrainIbo == nil:
    return GpuDisabled()

  var meshOk = true
  let tm = loadTankMeshes(dev, modelPath, meshOk)
  var rr = GpuRenderer(
    dev: dev, win: di.win, headless: headless, w: w, h: h, colorFmt: di.colorFmt,
    offColorTex: di.offColorTex, depthTex: nil, depthW: 0'u32, depthH: 0'u32,
    soilTex: soilTex, soilSampler: soilSampler, soilTransfer: soilTransfer,
    shadowTex: shTex, shadowSampler: shSampler,
    readbackBuf: di.readbackBuf, terrainPipe: terrainPipe, meshPipe: meshPipe,
    shadowTerrainPipe: shTerrainPipe, shadowMeshPipe: shMeshPipe,
    terrainVbo: terrainVbo, terrainIbo: terrainIbo, terrainIdxCount: tbuf.idxCount,
    humanHull: tm.humanHull, humanTurret: tm.humanTurret,
    aiHull: tm.aiHull, aiTurret: tm.aiTurret,
    barrelMesh: tm.barrelMesh, modelRep: tm.report,
    activeGateMesh: makeGateMesh(dev, 0.14, 0.92, 0.46, true, meshOk),
    idleGateMesh: makeGateMesh(dev, 0.85, 0.68, 0.22, false, meshOk),
    reticleMesh: makeReticleMesh(dev, meshOk),
    shellMesh: makeShellMesh(dev, meshOk),
    particleMesh: makeParticleMesh(dev, meshOk)
  )
  ensureDepthTex(rr, w, h)
  result = GpuActive(r: rr)

proc uploadSoilTexture(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer; g: SoilGrid): bool =
  ## Guaranteed non-nil `r.dev`, `r.soilTransfer`, `r.soilTex`, and `cmd` capability token.
  let mapped = SDL_MapGPUTransferBuffer(r.dev, r.soilTransfer, true)
  if mapped == nil:
    echo "ERROR: SDL_MapGPUTransferBuffer (soil) failed: ", SDL_GetError()
    return false
  let dst = cast[ptr UncheckedArray[float32]](mapped)
  for i in 0 ..< GridCells:
    let o = i * 4
    dst[o + 0] = g.height[i]
    dst[o + 1] = g.baseHeight[i]
    dst[o + 2] = g.softness[i]
    dst[o + 3] = g.rutDepth[i]
  SDL_UnmapGPUTransferBuffer(r.dev, r.soilTransfer)

  let cp = SDL_BeginGPUCopyPass(cmd)
  if cp == nil:
    echo "ERROR: SDL_BeginGPUCopyPass (soil) failed: ", SDL_GetError()
    return false
  var src = SDL_GPUTextureTransferInfo(
    transfer_buffer: r.soilTransfer, offset: 0'u32,
    pixels_per_row: uint32(GridW), rows_per_layer: uint32(GridD)
  )
  var reg = SDL_GPUTextureRegion(
    texture: r.soilTex, mip_level: 0'u32, layer: 0'u32,
    x: 0'u32, y: 0'u32, z: 0'u32, w: uint32(GridW), h: uint32(GridD), d: 1'u32
  )
  SDL_UploadToGPUTexture(cp, addr src, addr reg, true)
  SDL_EndGPUCopyPass(cp)
  result = true

proc drawGpuMesh(cmd: ptr SDL_GPUCommandBuffer; rp: ptr SDL_GPURenderPass;
                 mesh: GpuMesh; vp, model: Mat4; emissive: float32;
                 tint: Vec3 = v3(0.0'f32, 0.0'f32, 0.0'f32)) =
  var ubo = MeshUbo(mvp: mat4Mul(vp, model), model: model, params: [emissive, tint.x, tint.y, tint.z])
  SDL_PushGPUVertexUniformData(cmd, 0'u32, addr ubo, uint32(sizeof(MeshUbo)))
  var vbBind = SDL_GPUBufferBinding(buffer: mesh.vbo, offset: 0'u32)
  SDL_BindGPUVertexBuffers(rp, 0'u32, addr vbBind, 1'u32)
  SDL_DrawGPUPrimitives(rp, mesh.vertCount, 1'u32, 0'u32, 0'u32)

proc drawRenderTanks(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer; rp: ptr SDL_GPURenderPass;
                     rs: RenderState; vp: Mat4) =
  for i in 0 ..< 2:
    let hullM = if i == 0: r.humanHull else: r.aiHull
    let turM = if i == 0: r.humanTurret else: r.aiTurret
    let tk = rs.tanks[i]
    drawGpuMesh(cmd, rp, hullM, vp, mat4FromQuatPos(tk.q, tk.pos), 0.0'f32)

    let pivot = tk.pos + rotVec(tk.q, v3(-0.15'f32, 0.70'f32, 0.0'f32))
    let turMat = mat4Mul(mat4Translate(pivot.x, pivot.y, pivot.z), mat4RotY(tk.turretYaw))
    drawGpuMesh(cmd, rp, turM, vp, turMat, 0.0'f32)

    let barMat = mat4Mul(mat4Mul(turMat, mat4RotZ(tk.turretPitch)), mat4Translate(-tk.recoil * 0.42'f32, 0.0'f32, 0.0'f32))
    drawGpuMesh(cmd, rp, r.barrelMesh, vp, barMat, 0.0'f32)

func computeSunVP(): Mat4 =
  let ctr = v3(32.0'f32, 2.0'f32, 24.0'f32)
  let eye = v3(32.0'f32 + 25.5'f32, 2.0'f32 + 48.0'f32, 24.0'f32 + 19.8'f32)
  mat4Mul(mat4OrthoZO(-46.0'f32, 46.0'f32, -40.0'f32, 40.0'f32, 5.0'f32, 125.0'f32),
          mat4LookAt(eye, ctr, v3(0.0'f32, 1.0'f32, 0.0'f32)))

proc computeCameraPose(rs: RenderState; grid: SoilGrid; focusIdx: int;
                       camMode: CamMode; orbitYawOff: float32; tuning: HudTuning;
                       overYaw, overPitch, overDist: float32;
                       outEye, outCtr: var Vec3) =
  let focusTk = rs.tanks[focusIdx]
  if camMode == camOverview:
    outCtr = v3(32.0'f32, 2.2'f32, 24.0'f32)
    outEye = v3(
      outCtr.x + float32(cos(float64(overPitch)) * cos(float64(overYaw))) * overDist,
      outCtr.y + float32(sin(float64(overPitch))) * overDist,
      outCtr.z + float32(cos(float64(overPitch)) * sin(float64(overYaw))) * overDist
    )
  elif camMode == camGunner:
    let ty = toF32(focusTk.turretYaw)
    let dx = float32(cos(float64(ty)))
    let dz = float32(-sin(float64(ty)))
    outEye = v3(focusTk.pos.x - dx * 5.2'f32, focusTk.pos.y + 3.1'f32, focusTk.pos.z - dz * 5.2'f32)
    outCtr = v3(focusTk.pos.x + dx * 14.0'f32, focusTk.pos.y + 1.0'f32, focusTk.pos.z + dz * 14.0'f32)
  else:
    let fwd = rotVec(focusTk.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
    let hy = float32(arctan2(float64(-fwd.z), float64(fwd.x)))
    let cy = hy + orbitYawOff
    let horiz = float32(cos(float64(tuning.orbitPitch))) * tuning.chaseDist
    let ex = focusTk.pos.x - float32(cos(float64(cy))) * horiz
    let ez = focusTk.pos.z + float32(sin(float64(cy))) * horiz
    var gh, gs, gr = 0.0'f32
    sampleSoilObs(grid, ex, ez, gh, gs, gr)
    let ey = max(focusTk.pos.y + float32(sin(float64(tuning.orbitPitch))) * tuning.chaseDist + 1.8'f32, gh + 1.2'f32)
    outEye = v3(ex, ey, ez)
    outCtr = v3(focusTk.pos.x + float32(cos(float64(hy))) * 3.5'f32, focusTk.pos.y + 1.1'f32, focusTk.pos.z - float32(sin(float64(hy))) * 3.5'f32)

type
  RenderTarget = object
    ok: bool
    tex: nil ptr SDL_GPUTexture
    w, h: uint32

proc acquireRenderTarget(r: var GpuRenderer; cmd: ptr SDL_GPUCommandBuffer): RenderTarget =
  result = default(RenderTarget)
  result.w = r.w
  result.h = r.h
  if r.headless:
    result.tex = r.offColorTex
    result.ok = result.tex != nil
    return
  let win = r.win
  var swTex: nil ptr SDL_GPUTexture = nil
  var tw, th = 0'u32
  if win == nil or not SDL_WaitAndAcquireGPUSwapchainTexture(cmd, win, addr swTex, addr tw, addr th):
    return
  if swTex == nil or tw == 0 or th == 0:
    return
  r.w = tw
  r.h = th
  result.tex = swTex
  result.w = tw
  result.h = th
  result.ok = true

proc drawTerrainPass(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer;
                     rp: ptr SDL_GPURenderPass; pipe: ptr SDL_GPUGraphicsPipeline; vp: Mat4) =
  SDL_BindGPUGraphicsPipeline(rp, pipe)
  var tUbo = TerrainUbo(vp: vp, gridInfo: [float32(GridW), float32(GridD), CellSize, 0.0'f32])
  SDL_PushGPUVertexUniformData(cmd, 0'u32, addr tUbo, uint32(sizeof(TerrainUbo)))
  var soilBind = SDL_GPUTextureSamplerBinding(texture: r.soilTex, sampler: r.soilSampler)
  SDL_BindGPUVertexSamplers(rp, 0'u32, addr soilBind, 1'u32)
  var tvBind = SDL_GPUBufferBinding(buffer: r.terrainVbo, offset: 0'u32)
  SDL_BindGPUVertexBuffers(rp, 0'u32, addr tvBind, 1'u32)
  var tiBind = SDL_GPUBufferBinding(buffer: r.terrainIbo, offset: 0'u32)
  SDL_BindGPUIndexBuffer(rp, addr tiBind, SDL_GPU_INDEXELEMENTSIZE_16BIT)
  SDL_DrawGPUIndexedPrimitives(rp, r.terrainIdxCount, 1'u32, 0'u32, 0'i32, 0'u32)

proc drawShadowPass(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer;
                    rs: RenderState; lightVP: Mat4) =
  var shDepth = default(SDL_GPUDepthStencilTargetInfo)
  shDepth.texture = r.shadowTex
  shDepth.clear_depth = 1.0'f32
  shDepth.load_op = SDL_GPU_LOADOP_CLEAR
  shDepth.store_op = SDL_GPU_STOREOP_STORE
  shDepth.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE
  shDepth.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE
  let sp = SDL_BeginGPURenderPass(cmd, nil, 0'u32, addr shDepth)
  if sp == nil: return
  drawTerrainPass(r, cmd, sp, r.shadowTerrainPipe, lightVP)
  SDL_BindGPUGraphicsPipeline(sp, r.shadowMeshPipe)
  drawRenderTanks(r, cmd, sp, rs, lightVP)
  SDL_EndGPURenderPass(sp)

proc drawVfxParticles(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer;
                      rp: ptr SDL_GPURenderPass; vfx: VfxSystem; vp: Mat4) =
  for i in 0 ..< MaxParticles:
    let p = vfx.particles[i]
    if not p.active: continue
    let frac = clampF(p.life / max(p.maxLife, 0.01'f32), 0.15'f32, 1.0'f32)
    let sc = p.scale * frac
    let m = mat4Mul(mat4Translate(p.pos.x, p.pos.y, p.pos.z), mat4Scale(sc))
    drawGpuMesh(cmd, rp, r.particleMesh, vp, m, p.emissive, p.col)

proc drawWorldMeshes(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer;
                     rp: ptr SDL_GPURenderPass; rs: RenderState; grid: SoilGrid;
                     vfx: VfxSystem; focusIdx: int; vp: Mat4;
                     aimWorld: Vec3; showReticle: bool) =
  SDL_BindGPUGraphicsPipeline(rp, r.meshPipe)
  let targetCp = int(rs.tanks[focusIdx].gateIdx) mod NumCps
  for i in 0 ..< NumCps:
    let gx = Checkpoints[i][0]
    let gz = Checkpoints[i][1]
    let nx = Checkpoints[(i + 1) mod NumCps][0]
    let nz = Checkpoints[(i + 1) mod NumCps][1]
    var gh, gs, gr = 0.0'f32
    sampleSoilObs(grid, gx, gz, gh, gs, gr)
    let tangYaw = Radians(float32(arctan2(float64(-(nz - gz)), float64(nx - gx))))
    let gm = mat4Mul(mat4Translate(gx, gh, gz), mat4RotY(tangYaw))
    if i == targetCp:
      drawGpuMesh(cmd, rp, r.activeGateMesh, vp, gm, 0.55'f32)
    else:
      drawGpuMesh(cmd, rp, r.idleGateMesh, vp, gm, 0.15'f32)

  drawRenderTanks(r, cmd, rp, rs, vp)
  if showReticle:
    var rh, rs2, rr = 0.0'f32
    sampleSoilObs(grid, aimWorld.x, aimWorld.z, rh, rs2, rr)
    drawGpuMesh(cmd, rp, r.reticleMesh, vp, mat4Translate(aimWorld.x, rh + 0.08'f32, aimWorld.z), 0.90'f32)
  for sIdx in 0 ..< MaxShells:
    if rs.shells[sIdx].active != 0'u8:
      let sp = rs.shells[sIdx].pos
      let sy = Radians(float32(arctan2(float64(-rs.shells[sIdx].vel.z), float64(rs.shells[sIdx].vel.x))))
      drawGpuMesh(cmd, rp, r.shellMesh, vp, mat4Mul(mat4Translate(sp.x, sp.y, sp.z), mat4RotY(sy)), 1.0'f32)
  drawVfxParticles(r, cmd, rp, vfx, vp)

proc writePpmScreenshot(mappedPx: pointer; tw, th: uint32; outShotPath: string) =
  let pixels = cast[ptr UncheckedArray[uint8]](mappedPx)
  var rgb = newSeq[uint8](int(tw * th) * 3)
  for p in 0 ..< int(tw * th):
    rgb[p * 3 + 0] = pixels[p * 4 + 0]
    rgb[p * 3 + 1] = pixels[p * 4 + 1]
    rgb[p * 3 + 2] = pixels[p * 4 + 2]
  var f: File = default(File)
  if open(f, outShotPath, fmWrite):
    try: f.write("P6\n" & $tw & " " & $th & "\n255\n")
    except: discard
    discard f.writeBuffer(addr rgb[0], rgb.len)
    f.close()
    echo "Saved offscreen Vulkan render (", tw, "x", th, ") -> ", outShotPath

proc submitAndReadback(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer;
                       targetTex: ptr SDL_GPUTexture; tw, th: uint32;
                       outShotPath: string; outRgbaFile: nil ptr File) =
  let rbBuf = r.readbackBuf
  if not (r.headless and rbBuf != nil and (outShotPath.len > 0 or outRgbaFile != nil)):
    discard SDL_SubmitGPUCommandBuffer(cmd)
    return
  let cp = SDL_BeginGPUCopyPass(cmd)
  if cp != nil:
    var src = SDL_GPUTextureRegion(texture: targetTex, mip_level: 0'u32, layer: 0'u32, x: 0'u32, y: 0'u32, z: 0'u32, w: tw, h: th, d: 1'u32)
    var dst = SDL_GPUTextureTransferInfo(transfer_buffer: rbBuf, offset: 0'u32, pixels_per_row: tw, rows_per_layer: th)
    SDL_DownloadFromGPUTexture(cp, addr src, addr dst)
    SDL_EndGPUCopyPass(cp)
  let rawFence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd)
  if rawFence != nil:
    var fence: ptr SDL_GPUFence = rawFence
    discard SDL_WaitForGPUFences(r.dev, true, addr fence, 1'u32)
    SDL_ReleaseGPUFence(r.dev, fence)
  let mappedPx = SDL_MapGPUTransferBuffer(r.dev, rbBuf, false)
  if mappedPx != nil:
    if outRgbaFile != nil:
      discard outRgbaFile[].writeBuffer(mappedPx, int(tw * th) * 4)
    if outShotPath.len > 0:
      writePpmScreenshot(mappedPx, tw, th, outShotPath)
    SDL_UnmapGPUTransferBuffer(r.dev, rbBuf)

proc drawMainColorPass(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer;
                       targetTex: ptr SDL_GPUTexture; rs: RenderState;
                       grid: SoilGrid; vfx: VfxSystem; focusIdx: int;
                       eye: Vec3; vp, lightVP: Mat4;
                       aimWorld: Vec3; showReticle: bool) =
  var colorInfo = default(SDL_GPUColorTargetInfo)
  colorInfo.texture = targetTex
  colorInfo.clear_color = SDL_FColor(r: 0.08'f32, g: 0.12'f32, b: 0.18'f32, a: 1.0'f32)
  colorInfo.load_op = SDL_GPU_LOADOP_CLEAR; colorInfo.store_op = SDL_GPU_STOREOP_STORE
  var depthInfo = default(SDL_GPUDepthStencilTargetInfo)
  depthInfo.texture = r.depthTex; depthInfo.clear_depth = 1.0'f32
  depthInfo.load_op = SDL_GPU_LOADOP_CLEAR; depthInfo.store_op = SDL_GPU_STOREOP_DONT_CARE
  depthInfo.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE; depthInfo.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE

  let rp = SDL_BeginGPURenderPass(cmd, addr colorInfo, 1'u32, addr depthInfo)
  if rp != nil:
    var fUbo = FragUbo(camPos: [eye.x, eye.y, eye.z, 1.0'f32],
                       fogCol: [0.08'f32, 0.12'f32, 0.18'f32, 1.0'f32],
                       lightVP: lightVP)
    SDL_PushGPUFragmentUniformData(cmd, 0'u32, addr fUbo, uint32(sizeof(FragUbo)))
    var shBind = SDL_GPUTextureSamplerBinding(texture: r.shadowTex, sampler: r.shadowSampler)
    SDL_BindGPUFragmentSamplers(rp, 0'u32, addr shBind, 1'u32)
    drawTerrainPass(r, cmd, rp, r.terrainPipe, vp)
    drawWorldMeshes(r, cmd, rp, rs, grid, vfx, focusIdx, vp, aimWorld, showReticle)
    SDL_EndGPURenderPass(rp)

proc renderScene(r: var GpuRenderer; rs: RenderState; grid: SoilGrid; vfx: VfxSystem;
                 focusIdx: int; camMode: CamMode; orbitYawOff: float32; tuning: var HudTuning;
                 telem: var HudTelemetry; soilParams: var SoilParams;
                 menuBufs: var HudMenuBufs; session: NetSession;
                 hudActions: var HudActions;
                 overYaw, overPitch, overDist: float32;
                 aimWorld: Vec3; showReticle: bool;
                 outVp: var Mat4; outShotPath: string;
                 outRgbaFile: nil ptr File = nil) =
  ## Reads ONLY the immutable interpolated `RenderState` + `grid` — cannot mutate simulation state.
  let cmd = SDL_AcquireGPUCommandBuffer(r.dev)
  if cmd == nil: return
  let rt = acquireRenderTarget(r, cmd)
  let targetTex = rt.tex
  if not rt.ok or targetTex == nil:
    discard SDL_SubmitGPUCommandBuffer(cmd)
    return
  let tw = rt.w
  let th = rt.h

  ensureDepthTex(r, tw, th)
  if not uploadSoilTexture(r, cmd, grid):
    discard SDL_SubmitGPUCommandBuffer(cmd)
    return
  prepareClientHud(r.headless, cmd, tw, th, rs, focusIdx, tuning, telem,
                   soilParams, menuBufs, session, hudActions)

  let lightVP = computeSunVP()
  drawShadowPass(r, cmd, rs, lightVP)

  var eye, ctr = default(Vec3)
  computeCameraPose(rs, grid, focusIdx, camMode, orbitYawOff, tuning, overYaw, overPitch, overDist, eye, ctr)
  let fovy = if camMode == camGunner: Radians(0.85'f32) else: Radians(0.78'f32)
  let vp = mat4Mul(mat4PerspZO(fovy, float32(tw) / float32(th), 0.3'f32, 220.0'f32),
                   mat4LookAt(eye, ctr, v3(0.0'f32, 1.0'f32, 0.0'f32)))
  outVp = vp

  drawMainColorPass(r, cmd, targetTex, rs, grid, vfx, focusIdx, eye, vp, lightVP, aimWorld, showReticle)

  when defined(hud):
    var uiColor = default(SDL_GPUColorTargetInfo)
    uiColor.texture = targetTex; uiColor.load_op = SDL_GPU_LOADOP_LOAD; uiColor.store_op = SDL_GPU_STOREOP_STORE
    let uiPass = SDL_BeginGPURenderPass(cmd, addr uiColor, 1'u32, nil)
    if uiPass != nil:
      igRenderDrawData(cmd, uiPass)
      SDL_EndGPURenderPass(uiPass)

  submitAndReadback(r, cmd, targetTex, tw, th, outShotPath, outRgbaFile)

proc shutdownGpuSession(gs: var GpuSession) =
  case gs
  of GpuDisabled():
    discard
  of GpuActive(r):
    let win = r.win
    if not r.headless and win != nil:
      SDL_ReleaseWindowFromGPUDevice(r.dev, win)
      SDL_DestroyWindow(win)
    SDL_DestroyGPUDevice(r.dev)
    SDL_Quit()
  gs = GpuDisabled()

proc raycastSoil(g: SoilGrid; vp: Mat4; ndcX, ndcY: float32; outHit: var Vec3): bool =
  var invVp = default(Mat4)
  if not mat4Invert(vp, invVp):
    return false
  proc unproj(m: Mat4; x, y, z: float32): Vec3 =
    let ox = m[0]*x + m[4]*y + m[8]*z + m[12]
    let oy = m[1]*x + m[5]*y + m[9]*z + m[13]
    let oz = m[2]*x + m[6]*y + m[10]*z + m[14]
    let ow = m[3]*x + m[7]*y + m[11]*z + m[15]
    v3(ox / ow, oy / ow, oz / ow)

  let p0 = unproj(invVp, ndcX, ndcY, 0.0'f32)
  let p1 = unproj(invVp, ndcX, ndcY, 1.0'f32)
  var rd = p1 - p0
  let l = float32(sqrt(float64(lenSq(rd))))
  if l < 1e-6'f32: return false
  rd = rd * (1.0'f32 / l)

  var prevT = 0.0'f32
  var prevDiff = 1.0'f32
  var t = 1.5'f32
  while t < 130.0'f32:
    let px = p0.x + rd.x * t
    let py = p0.y + rd.y * t
    let pz = p0.z + rd.z * t
    if px >= 0.0'f32 and px <= float32(GridW - 1) and pz >= 0.0'f32 and pz <= float32(GridD - 1):
      var gh, gs, gr = 0.0'f32
      sampleSoilObs(g, px, pz, gh, gs, gr)
      let diff = py - gh
      if diff <= 0.0'f32:
        let frac = prevDiff / (prevDiff - diff + 1e-6'f32)
        let ht = prevT + frac * (t - prevT)
        let hx = clampF(p0.x + rd.x * ht, 2.0'f32, float32(GridW - 3))
        let hz = clampF(p0.z + rd.z * ht, 2.0'f32, float32(GridD - 3))
        sampleSoilObs(g, hx, hz, gh, gs, gr)
        outHit = v3(hx, gh, hz)
        return true
      prevT = t
      prevDiff = diff
    t += 1.0'f32
  result = false

proc safeParseInt(s: string; fallback: int): int =
  try:
    result = parseInt(s)
  except:
    result = fallback

proc decayVisualError(err: var array[2, Vec3]; rate, dtSec: float32) {.inline.} =
  let k = float32(exp(float64(-rate * dtSec)))
  for i in 0 ..< 2:
    err[i] = err[i] * k
    if lenSq(err[i]) < 1e-6'f32:
      err[i] = v3(0.0'f32, 0.0'f32, 0.0'f32)

proc captureRollbackVisualError(oldPos: array[2, Vec3]; newWorld: ClientWorld;
                                err: var array[2, Vec3]) {.inline.} =
  for i in 0 ..< 2:
    let delta = oldPos[i] - newWorld.tanks[i].pos
    if lenSq(delta) < 36.0'f32:
      err[i] = delta
    else:
      err[i] = v3(0.0'f32, 0.0'f32, 0.0'f32)

proc chooseAiAction(pol: PpoPolicy; bot: ScriptedBotPolicy; obs: array[ObsDim, float32]): array[ActDim, float32] {.inline.} =
  ## Dispatches via definition-site checked `Policy` concept (zero vtable).
  if pol.loaded:
    actPolicy(pol, obs)
  else:
    actPolicy(bot, obs)

type
  ClientConfig* = object
    mode*: ClientMode
    explicitMode*: bool
    hostIp*: string
    port*: uint16
    roomCode*: string
    weightsPath*: string
    shaderDir*: string
    modelPath*: string
    requireGltf*: bool
    shotPath*: string
    shotOnPhase*: string
    recordPath*: string
    recordRepPath*: string
    playRepPath*: string
    inputDelay*: int
    cdTicksOverride*: int
    shotSteps*: int
    maxFrames*: int
    initCam*: CamMode
    headless*: bool
    localSlot*: int
    centerline*: bool
    hasSoilParams*: bool
    soilParams*: SoilParams
    cliError*: string

  ClientApp* = object
    prevWorld*: ptr ClientWorld
    world*: ptr ClientWorld
    ring*: ptr UncheckedArray[ClientWorld]
    localInps*: ptr UncheckedArray[NetInput]
    remoteInps*: ptr UncheckedArray[NetInput]
    remoteKnown*: ptr UncheckedArray[uint8]
    audioQ*: AudioQueue
    visualErr*: array[2, Vec3]
    tuning*: HudTuning
    telem*: HudTelemetry
    menuBufs*: HudMenuBufs
    hudActions*: HudActions
    wan*: WanSyncState
    vfx*: VfxSystem
    repFrames*: seq[ReplayFrame]
    repMode*: bool
    worldSeed*: int32
    worldCenterlineStart*: bool
    camMode*: CamMode
    orbitYawOff*: float32
    overYaw*: float32
    overPitch*: float32
    overDist*: float32
    dragging*: bool
    aimWorld*: Vec3
    lastVp*: Mat4
    lastRemote*: NetInput
    lastRemoteFrame*: int32
    rollbackCount*: int
    maxRollbackDepth*: int
    running*: bool
    pendingFire*: bool
    pendingUnflip*: bool
    holdYaw*: Radians
    holdYawActive*: bool
    wasGameplayPhase*: bool
    hudReady*: bool
    lastTitleMs*: uint64

proc soilPresetByName*(name: string; sp: var SoilParams): bool =
  ## Resolves a named CLI SoilParams preset grounded in the #110 sweep harness (#111).
  case name
  of "default":
    sp = DefaultSoilParams
  of "balanced":
    sp = SoilParams(
      sinkageRate: 0.016'f32, bermRatio: 0.16'f32, thixotropy: 0.16'f32,
      mudDragScale: 0.68'f32, bellyDragScale: 0.55'f32,
      craterRadius: 3.0'f32, craterDepth: 0.60'f32
    )
  of "firm":
    sp = SoilParams(
      sinkageRate: 0.010'f32, bermRatio: 0.12'f32, thixotropy: 0.10'f32,
      mudDragScale: 0.72'f32, bellyDragScale: 0.60'f32,
      craterRadius: 2.9'f32, craterDepth: 0.55'f32
    )
  of "deep-mud":
    sp = SoilParams(
      sinkageRate: 0.030'f32, bermRatio: 0.22'f32, thixotropy: 0.26'f32,
      mudDragScale: 1.15'f32, bellyDragScale: 1.15'f32,
      craterRadius: 3.4'f32, craterDepth: 0.90'f32
    )
  else:
    return false
  result = true

proc parseSoilFloat(flag, raw: string; dst: var float32; err: var string): bool =
  if raw.len == 0:
    err = "missing float value for " & flag
    return false
  try:
    let v = float32(parseFloat(raw))
    if not isFiniteF32(v):
      err = "non-finite float for " & flag & ": '" & raw & "'"
      return false
    dst = v
    result = true
  except:
    err = "invalid float for " & flag & ": '" & raw & "'"
    result = false

proc parseSoilOrStartArg(cfg: var ClientConfig; arg: string): bool =
  if arg == "--centerline":
    cfg.centerline = true
    return true
  if arg.startsWith("--soil-preset:"):
    let name = arg.substr(14)
    if not soilPresetByName(name, cfg.soilParams):
      cfg.cliError = "unknown --soil-preset:'" & name & "' (expected: default, balanced, firm, deep-mud)"
    else:
      cfg.hasSoilParams = true
    return true
  result = false

proc parseSoilOverrideArg(cfg: var ClientConfig; arg: string): bool =
  var ok = true
  if arg.startsWith("--sinkage:"):
    ok = parseSoilFloat("--sinkage", arg.substr(10), cfg.soilParams.sinkageRate, cfg.cliError)
  elif arg.startsWith("--berm:"):
    ok = parseSoilFloat("--berm", arg.substr(7), cfg.soilParams.bermRatio, cfg.cliError)
  elif arg.startsWith("--thixotropy:"):
    ok = parseSoilFloat("--thixotropy", arg.substr(13), cfg.soilParams.thixotropy, cfg.cliError)
  elif arg.startsWith("--mud-drag:"):
    ok = parseSoilFloat("--mud-drag", arg.substr(11), cfg.soilParams.mudDragScale, cfg.cliError)
  elif arg.startsWith("--belly-drag:"):
    ok = parseSoilFloat("--belly-drag", arg.substr(13), cfg.soilParams.bellyDragScale, cfg.cliError)
  elif arg.startsWith("--crater-radius:"):
    ok = parseSoilFloat("--crater-radius", arg.substr(16), cfg.soilParams.craterRadius, cfg.cliError)
  elif arg.startsWith("--crater-depth:"):
    ok = parseSoilFloat("--crater-depth", arg.substr(15), cfg.soilParams.craterDepth, cfg.cliError)
  else:
    return false
  if ok:
    cfg.hasSoilParams = true
  result = true

proc parseNetOrCamArg(cfg: var ClientConfig; args: openArray[string]; i: var int): bool =
  result = true
  case args[i]
  of "--vs-ai": cfg.mode = cmVsAi; cfg.explicitMode = true
  of "--spectate": cfg.mode = cmSpectate; cfg.explicitMode = true
  of "--headless": cfg.headless = true; cfg.explicitMode = true
  of "--no-gltf": cfg.modelPath = ""
  of "--require-gltf": cfg.requireGltf = true
  of "--cam:overview": cfg.initCam = camOverview
  of "--cam:gunner": cfg.initCam = camGunner
  of "--cam:chase": cfg.initCam = camChase
  of "--host":
    cfg.mode = cmHost; cfg.explicitMode = true
    if i + 1 < args.len and not args[i + 1].startsWith("--"):
      i += 1; cfg.port = uint16(safeParseInt(args[i], 17400))
  of "--join":
    cfg.mode = cmJoin; cfg.explicitMode = true
    if i + 1 < args.len and not args[i + 1].startsWith("--"):
      i += 1; cfg.hostIp = args[i]
    if i + 1 < args.len and not args[i + 1].startsWith("--"):
      i += 1; cfg.port = uint16(safeParseInt(args[i], 17400))
  else:
    result = false

proc parseValueArg(cfg: var ClientConfig; arg: string) =
  if arg.startsWith("--weights:"): cfg.weightsPath = arg.substr(10)
  elif arg.startsWith("--shaders:"): cfg.shaderDir = arg.substr(10)
  elif arg.startsWith("--model:"): cfg.modelPath = arg.substr(8)
  elif arg.startsWith("--room:"): cfg.roomCode = arg.substr(7)
  elif arg.startsWith("--headless-shot:"): cfg.shotPath = arg.substr(16)
  elif arg.startsWith("--shot-on-phase:"): cfg.shotOnPhase = arg.substr(16)
  elif arg.startsWith("--record-rgba:"): cfg.recordPath = arg.substr(14)
  elif arg.startsWith("--record-rep:"): cfg.recordRepPath = arg.substr(13)
  elif arg.startsWith("--play-rep:"):
    cfg.playRepPath = arg.substr(11); cfg.explicitMode = true
  elif arg.startsWith("--input-delay:"):
    cfg.inputDelay = safeParseInt(arg.substr(14), 0)
  elif arg.startsWith("--cd-ticks:"): cfg.cdTicksOverride = safeParseInt(arg.substr(11), 0)
  elif arg.startsWith("--steps:"): cfg.shotSteps = safeParseInt(arg.substr(8), 240)
  elif arg.startsWith("--max-frames:"): cfg.maxFrames = safeParseInt(arg.substr(13), 0)

proc applySoilOverrides(cfg: var ClientConfig; args: openArray[string]) =
  for k in 0 ..< args.len:
    if cfg.cliError.len > 0: return
    discard parseSoilOverrideArg(cfg, args[k])
  if cfg.cliError.len == 0 and cfg.hasSoilParams:
    var soilErr = ""
    if not validateSoilParams(cfg.soilParams, soilErr):
      cfg.cliError = soilErr

proc parseCliArgsList*(args: openArray[string]): ClientConfig =
  result = ClientConfig(
    mode: cmVsAi, explicitMode: false, hostIp: "127.0.0.1", port: 17400'u16,
    roomCode: DefaultRoomCode, weightsPath: "assets/ppo_weights_h48.bin",
    shaderDir: "build/shaders", modelPath: "assets/tank.glb",
    requireGltf: false, shotPath: "", shotOnPhase: "", recordPath: "",
    recordRepPath: "", playRepPath: "", inputDelay: 0,
    cdTicksOverride: 0, shotSteps: 240, maxFrames: 0, initCam: camChase,
    centerline: false, hasSoilParams: false, soilParams: DefaultSoilParams, cliError: ""
  )
  var i = 0
  while i < args.len and result.cliError.len == 0:
    if not parseNetOrCamArg(result, args, i) and not parseSoilOrStartArg(result, args[i]):
      parseValueArg(result, args[i])
    i += 1
  applySoilOverrides(result, args)
  if result.shotPath.len > 0 or result.recordPath.len > 0 or result.maxFrames > 0:
    result.headless = true
  if result.headless: result.explicitMode = true
  result.localSlot = if result.mode == cmJoin: 1 else: 0

proc parseCliArgs(): ClientConfig =
  var args: seq[string] = @[]
  for i in 1 .. paramCount():
    args.add(paramStr(i))
  parseCliArgsList(args)

func cdTicksFor(cfg: ClientConfig): int32 =
  if cfg.cdTicksOverride > 0: int32(cfg.cdTicksOverride)
  elif cfg.recordPath.len > 0: 20'i32
  elif cfg.headless: 3'i32
  else: 30'i32

proc startNetLobby(cfg: ClientConfig; sched: ptr TickScheduler; session: ptr NetSession): bool =
  if cfg.mode != cmHost and cfg.mode != cmJoin:
    return true
  let cdTicksPerSec = cdTicksFor(cfg)
  let roomToken = computeRoomToken(cfg.roomCode)
  if enet_initialize() != 0:
    echo "ERROR: enet_initialize failed"
    return false
  if cfg.mode == cmHost:
    var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: cfg.port)
    let rawHost = enet_host_create(addr bindAddr, 2'u, 2'u, 0'u32, 0'u32)
    if rawHost == nil:
      echo "ERROR: enet_host_create failed"; enet_deinitialize(); return false
    echo "ENet HOST listening on UDP port ", cfg.port, " (room='", cfg.roomCode, "', proto=v", NetProtoVersion, ")..."
    sched[].pending = delay(runHostLobby(sched, session, rawHost, 15_000'i32, 3'i32, cdTicksPerSec, roomToken))
    stepScheduler(sched[])
    return true
  let rawHost = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
  if rawHost == nil:
    echo "ERROR: enet_host_create failed"; enet_deinitialize(); return false
  var dstAddr = default(ENetAddress)
  var ip = cfg.hostIp
  discard enet_address_set_host(addr dstAddr, toCString(ip))
  dstAddr.port = cfg.port
  let rawPeer = enet_host_connect(rawHost, addr dstAddr, 2'u, roomToken)
  if rawPeer == nil:
    echo "ERROR: enet_host_connect failed"; enet_host_destroy(rawHost); enet_deinitialize(); return false
  echo "ENet JOIN connecting to ", cfg.hostIp, ":", cfg.port, " (room='", cfg.roomCode, "', proto=v", NetProtoVersion, ")..."
  sched[].pending = delay(runJoinLobby(sched, session, rawHost, rawPeer, 10_000'i32, 3'i32, cdTicksPerSec))
  stepScheduler(sched[])
  result = true

proc seedInputDelaySlots(app: var ClientApp) =
  let d = int(app.wan.inputDelay)
  for k in 0 ..< d:
    app.localInps[k] = default(NetInput)
    app.remoteInps[k] = default(NetInput)
    app.remoteKnown[k] = 1'u8

proc initClientApp*(cfg: ClientConfig): ClientApp =
  let prevWorld = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  let world = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  let ring = cast[ptr UncheckedArray[ClientWorld]](alloc0(sizeof(ClientWorld) * RingSize))
  let localInps = cast[ptr UncheckedArray[NetInput]](alloc0(sizeof(NetInput) * MaxFramesBuf))
  let remoteInps = cast[ptr UncheckedArray[NetInput]](alloc0(sizeof(NetInput) * MaxFramesBuf))
  let remoteKnown = cast[ptr UncheckedArray[uint8]](alloc0(MaxFramesBuf))
  initClientWorld(world[], 0'i32, cfg.centerline)
  if cfg.hasSoilParams:
    world.soilParams = cfg.soilParams
  copyWorld(prevWorld[], world[])
  copyWorld(ring[0], world[])
  result = ClientApp(
    prevWorld: prevWorld, world: world, ring: ring,
    localInps: localInps, remoteInps: remoteInps, remoteKnown: remoteKnown,
    audioQ: default(AudioQueue),
    visualErr: [v3(0.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 0.0'f32, 0.0'f32)],
    tuning: HudTuning(chaseDist: 13.5'f32, orbitPitch: 0.36'f32, smoothingRate: 14.0'f32,
                      mouseSteer: false, yawAssist: false, centerlineStart: cfg.centerline, twinStick: false),
    telem: default(HudTelemetry),
    menuBufs: initHudMenuBufs(cfg.hostIp, $cfg.port, cfg.roomCode),
    hudActions: default(HudActions),
    wan: initWanSync(int32(cfg.inputDelay)),
    vfx: initVfxSystem(),
    repFrames: @[], repMode: false, worldSeed: 0'i32, worldCenterlineStart: cfg.centerline,
    camMode: cfg.initCam, orbitYawOff: 0.0'f32,
    overYaw: -1.42'f32, overPitch: 0.80'f32, overDist: 52.0'f32, dragging: false,
    aimWorld: v3(44.0'f32, 2.0'f32, 11.5'f32), lastVp: mat4Ident(),
    lastRemote: default(NetInput), lastRemoteFrame: -1'i32, rollbackCount: 0, maxRollbackDepth: 0,
    running: true, pendingFire: false, pendingUnflip: false,
    holdYaw: Radians(0.0'f32), holdYawActive: false,
    wasGameplayPhase: false, lastTitleMs: 0'u64
  )
  seedInputDelaySlots(result)

proc resetMatchPresentation(audioPtr, padPtr: nil pointer) =
  when defined(audio):
    if audioPtr != nil:
      resetAudioWatermarks(cast[ptr AudioEngine](audioPtr)[])
  else:
    discard audioPtr
  if padPtr != nil:
    resetGamepadHaptics(cast[ptr GamepadHandle](padPtr)[])

proc resetMatchWorld*(app: var ClientApp; keepSoilParams: bool;
                      audioPtr: nil pointer = nil; padPtr: nil pointer = nil) =
  let sp = app.world.soilParams
  let delayN = app.wan.inputDelay
  initClientWorld(app.world[], 0'i32, app.tuning.centerlineStart)
  app.worldSeed = 0'i32
  app.worldCenterlineStart = app.tuning.centerlineStart
  if keepSoilParams:
    app.world.soilParams = sp
  copyWorld(app.prevWorld[], app.world[])
  copyWorld(app.ring[0], app.world[])
  for i in 0 ..< MaxFramesBuf: app.remoteKnown[i] = 0'u8
  resetAudioQueue(app.audioQ)
  app.wan = initWanSync(delayN)
  app.vfx = initVfxSystem()
  seedInputDelaySlots(app)
  app.visualErr = [v3(0.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 0.0'f32, 0.0'f32)]
  app.lastRemote = default(NetInput)
  app.lastRemoteFrame = -1'i32
  app.holdYawActive = false
  app.wasGameplayPhase = false
  app.rollbackCount = 0
  app.maxRollbackDepth = 0
  resetMatchPresentation(audioPtr, padPtr)

proc freeClientApp*(app: ClientApp) =
  dealloc(app.remoteKnown); dealloc(app.remoteInps); dealloc(app.localInps)
  dealloc(app.ring); dealloc(app.world); dealloc(app.prevWorld)

proc updateTelemetry*(app: var ClientApp; rs: RenderState; alpha: float32; localSlot: int) =
  app.telem.frame = rs.frame
  app.telem.rollbacks = app.rollbackCount
  app.telem.maxRollbackDepth = app.maxRollbackDepth
  app.telem.carvedTotal = rs.carvedTotal
  app.telem.maxRut = rs.maxRut
  app.telem.renderAlpha = alpha
  app.telem.playerPos = rs.tanks[localSlot].pos
  app.telem.rivalPos = rs.tanks[1 - localSlot].pos
  app.telem.frameAdv = app.wan.smoothedAdv
  app.telem.desyncDetected = app.wan.desyncDetected
  app.telem.desyncFrame = if app.wan.desyncDetected: int32(toU32(app.wan.desyncFrame)) else: -1'i32

proc renderIfActive(gpuSess: var GpuSession; app: var ClientApp; rs: RenderState;
                    focusIdx: int; orbitYawOff: float32; session: NetSession;
                    showReticle: bool; shotPath: string; vidFile: nil ptr File = nil) =
  case gpuSess
  of GpuDisabled(): discard
  of GpuActive(r):
    renderScene(r, rs, app.world.grid, app.vfx, focusIdx, app.camMode, orbitYawOff, app.tuning,
                app.telem, app.world.soilParams, app.menuBufs, session, app.hudActions,
                app.overYaw, app.overPitch, app.overDist,
                app.aimWorld, showReticle, app.lastVp, shotPath, vidFile)

proc aimYawTowardNextGate(w: ClientWorld; slot: int): Radians =
  let cp = int(w.gateIdx[slot]) mod NumCps
  let dx = Checkpoints[cp][0] - w.tanks[slot].pos.x
  let dz = Checkpoints[cp][1] - w.tanks[slot].pos.z
  Radians(float32(arctan2(float64(-dz), float64(dx))))

proc runHeadlessOfflineCapture(cfg: ClientConfig; app: var ClientApp; gpuSess: var GpuSession;
                               session: NetSession; pol: PpoPolicy; fallbackBot: ScriptedBotPolicy;
                               vidFile: var File; vidOpen: bool;
                               audioPtr: nil pointer) =
  app.tuning.chaseDist = 15.0'f32
  app.tuning.orbitPitch = 0.42'f32
  if vidOpen:
    let rs0 = interpolate(app.prevWorld[], app.world[], 0.0'f32, app.visualErr)
    renderIfActive(gpuSess, app, rs0, 0, -0.35'f32, session, true, "")

  for s in 0 ..< cfg.shotSteps:
    let a0 = chooseAiAction(pol, fallbackBot, buildObsForTank(app.world[], 0))
    let a1 = chooseAiAction(pol, fallbackBot, buildObsForTank(app.world[], 1))
    let fire0 = if vidOpen: (s == 165 or s == 255) else: (s == cfg.shotSteps - 25)
    let fire1 = if vidOpen: (s == 210) else: false
    let inp0 = packInput(a0[0], a0[1], aimYawTowardNextGate(app.world[], 0), fire0, false, false)
    let inp1 = packInput(a1[0], a1[1], aimYawTowardNextGate(app.world[], 1), fire1, false, false)
    advanceBackend(app.world[], app.prevWorld[], inp0, inp1, app.audioQ)
    ingestVfxQueue(app.vfx, app.audioQ, app.world.tanks)
    stepVfx(app.vfx, 1.0'f32 / 30.0'f32)
    when defined(audio):
      let ap = cast[ptr AudioEngine](audioPtr)
      let lFwd = rotVec(app.world.tanks[0].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
      drainAudioQueue(ap[], app.audioQ, 0, app.world.tanks[0].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
    else:
      discard audioPtr
      app.audioQ.len = 0
    if vidOpen:
      if app.camMode == camOverview: app.overYaw += 0.0026'f32
      let rs = interpolate(app.prevWorld[], app.world[], 1.0'f32, app.visualErr)
      updateTelemetry(app, rs, 1.0'f32, 0)
      when defined(audio):
        var hasDev = false
        getAudioStats(cast[ptr AudioEngine](audioPtr)[], app.telem.audioCannons, app.telem.audioImpacts, hasDev)
      app.aimWorld = rs.tanks[1].pos
      renderIfActive(gpuSess, app, rs, 0, -0.35'f32, session, true, "", addr vidFile)

  let rs = interpolate(app.prevWorld[], app.world[], 0.5'f32, app.visualErr)
  updateTelemetry(app, rs, 0.5'f32, 0)
  when defined(audio):
    var hasDev = false
    getAudioStats(cast[ptr AudioEngine](audioPtr)[], app.telem.audioCannons, app.telem.audioImpacts, hasDev)
    echo "Audio stats (dedup): cannons=", app.telem.audioCannons, " impacts=", app.telem.audioImpacts, " hasDevice=", hasDev
  echo "Headless sim advanced ", cfg.shotSteps, " frames | gates=", rs.tanks[0].gateIdx, "/", rs.tanks[1].gateIdx,
       " | carved=", rs.carvedTotal, " m3 | maxRut=", rs.maxRut, " m"
  app.aimWorld = rs.tanks[1].pos
  if cfg.shotPath.len > 0:
    renderIfActive(gpuSess, app, rs, 0, -0.35'f32, session, true, "")
    renderIfActive(gpuSess, app, rs, 0, -0.35'f32, session, true, cfg.shotPath)
  if vidOpen:
    vidFile.close()
    echo "Recorded ", cfg.shotSteps, " RGBA8 frames (1280x720) -> ", cfg.recordPath
  echo "WorldState FNV-1a64 = ", stateHash(app.world[])

proc handleKeyDown*(ke: ptr SDL_KeyboardEvent; app: var ClientApp; cfg: ClientConfig;
                    audioPtr, padPtr: nil pointer) =
  if ke.repeat: return
  if ke.scancode == SDL_SCANCODE_ESCAPE: app.running = false
  elif ke.scancode == SDL_SCANCODE_C:
    app.camMode = if app.camMode == camChase: camGunner elif app.camMode == camGunner: camOverview else: camChase
    app.orbitYawOff = 0.0'f32
  elif ke.scancode == SDL_SCANCODE_M: app.tuning.mouseSteer = not app.tuning.mouseSteer
  elif ke.scancode == SDL_SCANCODE_Y:
    app.tuning.yawAssist = not app.tuning.yawAssist
    app.holdYawActive = false
  elif ke.scancode == SDL_SCANCODE_G:
    app.tuning.centerlineStart = not app.tuning.centerlineStart
    if cfg.mode == cmVsAi or cfg.mode == cmSpectate:
      resetMatchWorld(app, keepSoilParams = true, audioPtr, padPtr)
  elif ke.scancode == SDL_SCANCODE_F:
    app.pendingUnflip = true
    app.holdYawActive = false
  elif ke.scancode == SDL_SCANCODE_R and (cfg.mode == cmVsAi or cfg.mode == cmSpectate):
    resetMatchWorld(app, keepSoilParams = true, audioPtr, padPtr)

proc handleMouseMotion*(mm: ptr SDL_MouseMotionEvent; app: var ClientApp;
                        viewW, viewH: uint32; uiMouse: bool) =
  if app.dragging:
    if app.camMode == camOverview:
      app.overYaw += mm.xrel * 0.008'f32
      app.overPitch = clampF(app.overPitch + mm.yrel * 0.006'f32, 0.20'f32, 1.38'f32)
    else:
      app.orbitYawOff -= mm.xrel * 0.007'f32
      app.tuning.orbitPitch = clampF(app.tuning.orbitPitch + mm.yrel * 0.005'f32, 0.14'f32, 1.15'f32)
  elif not uiMouse and viewW > 0'u32 and viewH > 0'u32:
    let ndcX = (mm.x / float32(viewW)) * 2.0'f32 - 1.0'f32
    let ndcY = 1.0'f32 - (mm.y / float32(viewH)) * 2.0'f32
    discard raycastSoil(app.world.grid, app.lastVp, ndcX, ndcY, app.aimWorld)

proc handleMouseButtonOrWheel*(ev: ptr SDL_Event; app: var ClientApp; uiMouse: bool) =
  if ev.`type` == SDL_EVENT_MOUSE_BUTTON_DOWN and not uiMouse:
    let mb = cast[ptr SDL_MouseButtonEvent](ev)
    if mb.button == SDL_BUTTON_RIGHT or mb.button == SDL_BUTTON_MIDDLE or app.camMode == camOverview:
      app.dragging = true
    elif mb.button == SDL_BUTTON_LEFT:
      app.pendingFire = true
  elif ev.`type` == SDL_EVENT_MOUSE_BUTTON_UP:
    let mb = cast[ptr SDL_MouseButtonEvent](ev)
    if mb.button == SDL_BUTTON_RIGHT or mb.button == SDL_BUTTON_MIDDLE or app.camMode == camOverview:
      app.dragging = false
  elif ev.`type` == SDL_EVENT_MOUSE_WHEEL and not uiMouse:
    let mw = cast[ptr SDL_MouseWheelEvent](ev)
    if app.camMode == camOverview:
      app.overDist = clampF(app.overDist - mw.y * 2.5'f32, 24.0'f32, 92.0'f32)
    else:
      app.tuning.chaseDist = clampF(app.tuning.chaseDist - mw.y * 1.0'f32, 7.5'f32, 28.0'f32)

proc wantHudCaptureMouse(app: ClientApp): bool {.inline.} =
  when defined(hud):
    if app.hudReady: return igWantCaptureMouse()
  else:
    discard app
  result = false

proc wantHudCaptureKeyboard(app: ClientApp): bool {.inline.} =
  when defined(hud):
    if app.hudReady: return igWantCaptureKeyboard()
  else:
    discard app
  result = false

proc pollSdlEvents(app: var ClientApp; cfg: ClientConfig; gpuSess: GpuSession;
                   audioPtr, padPtr: nil pointer) =
  var vw, vh = 0'u32
  case gpuSess
  of GpuDisabled(): discard
  of GpuActive(r): vw = r.w; vh = r.h
  var ev = default(SDL_Event)
  while SDL_PollEvent(addr ev):
    when defined(hud):
      if app.hudReady: igProcessSdlEvent(addr ev)
    if padPtr != nil:
      onGamepadEvent(cast[ptr GamepadHandle](padPtr)[], addr ev)
    let uiMouse = wantHudCaptureMouse(app)
    let uiKb = wantHudCaptureKeyboard(app)
    if ev.`type` == SDL_EVENT_QUIT:
      app.running = false
    elif ev.`type` == SDL_EVENT_KEY_DOWN:
      if not uiKb: handleKeyDown(cast[ptr SDL_KeyboardEvent](addr ev), app, cfg, audioPtr, padPtr)
    elif ev.`type` == SDL_EVENT_MOUSE_MOTION:
      handleMouseMotion(cast[ptr SDL_MouseMotionEvent](addr ev), app, vw, vh, uiMouse)
    else:
      handleMouseButtonOrWheel(addr ev, app, uiMouse)

proc abortOnSyncMismatch(session: var NetSession; app: var ClientApp) =
  let df = int32(toU32(app.wan.desyncFrame))
  let reason = formatSyncMismatchReason(app.wan)
  app.telem.desyncDetected = true
  app.telem.desyncFrame = df
  echo "MATCH ABORTED (SimFrame=", df, "): ", reason
  abortActiveSession(session, df, reason)
  app.running = false

proc abortOnRollbackExhaustion(session: var NetSession; app: var ClientApp;
                               earliestMispred: int32) =
  let depth = app.world.frame - earliestMispred
  app.wan.rollbackExhausted = true
  app.wan.exhaustedFrame = earliestMispred
  if earliestMispred >= 0'i32 and earliestMispred < int32(MaxFramesBuf):
    app.remoteKnown[int(earliestMispred)] = 0'u8
  let reason = "Rollback window exhausted at frame " & $earliestMispred &
               " (depth=" & $depth & " >= " & $RingSize & ")"
  echo "MATCH ABORTED (frame=", earliestMispred, "): ", reason
  abortActiveSession(session, earliestMispred, reason)
  app.running = false

proc abortOnHistoryExhaustion(session: var NetSession; app: var ClientApp;
                              missingFrame: int32) =
  let lag = app.world.frame - missingFrame
  app.wan.rollbackExhausted = true
  app.wan.exhaustedFrame = missingFrame
  let reason = "Input history exhausted: frame " & $missingFrame &
               " unconfirmed after " & $lag & " ticks"
  echo "MATCH ABORTED (frame=", missingFrame, "): ", reason
  abortActiveSession(session, missingFrame, reason)
  app.running = false

proc unpackInputPacket*(pkt: ptr ENetPacket; app: var ClientApp;
                        earliestMispred: var int32; settleMode: bool) =
  let pData = pkt.data
  if pData == nil or int(pkt.dataLength) != sizeof(InputPacket): return
  var ipkt = default(InputPacket)
  discard cMemcpy(addr ipkt, pData, csize_t(sizeof(InputPacket)))
  if ipkt.latestFrame < 0'i32 or ipkt.latestFrame >= int32(MaxFramesBuf) or ipkt.count == 0'u8:
    return
  if not settleMode:
    if int64(ipkt.latestFrame) - int64(app.world.frame) > int64(MaxPacingFrameSkew):
      return
    recordRemoteFrame(app.wan, app.world.frame, ipkt.latestFrame, ipkt.advFrame)
  let cnt = min(int(ipkt.count), MaxHistory)
  let maxF = if settleMode: int(app.world.frame) else: MaxFramesBuf
  for k in 0 ..< cnt:
    let f = int(ipkt.latestFrame) - k
    if f >= 0 and f < maxF:
      let rInp = ipkt.hist[k]
      if app.remoteKnown[f] == 0'u8 or (settleMode and not inputsEqual(app.remoteInps[f], rInp)):
        if f < int(app.world.frame) and not inputsEqual(app.remoteInps[f], rInp):
          if int32(f) < earliestMispred: earliestMispred = int32(f)
        app.remoteInps[f] = rInp
        app.remoteKnown[f] = 1'u8
        if not settleMode and int32(f) > app.lastRemoteFrame:
          app.lastRemoteFrame = int32(f)
          app.lastRemote = rInp

proc handleActiveNetEvent(ev: ENetEvent; selectedPeer: ptr ENetPeer;
                          app: var ClientApp; earliestMispred: var int32;
                          settleMode: bool) =
  if ev.`type` == ENET_EVENT_TYPE_CONNECT:
    rejectExtraPeer(ev, selectedPeer)
  elif ev.`type` == ENET_EVENT_TYPE_RECEIVE:
    let pkt = ev.packet
    if pkt != nil:
      if ev.peer == selectedPeer:
        if not tryHandleSyncPacket(app.wan, pkt):
          unpackInputPacket(pkt, app, earliestMispred, settleMode)
      else:
        rejectExtraPeer(ev, selectedPeer)
      enet_packet_destroy(pkt)
  elif ev.`type` == ENET_EVENT_TYPE_DISCONNECT and not settleMode:
    if ev.peer == selectedPeer:
      echo "ENet peer disconnected."
      app.running = false

proc pumpActiveNet*(session: var NetSession; app: var ClientApp) =
  if session.phase != npActive: return
  let selectedPeer = session.peer
  var ev = default(ENetEvent)
  var earliestMispred = int32(1_000_000)
  while enet_host_service(session.host, addr ev, 0'u32) > 0:
    handleActiveNetEvent(ev, selectedPeer, app, earliestMispred, false)
  if earliestMispred < app.world.frame:
    let oldVis = [app.world.tanks[0].pos + app.visualErr[0], app.world.tanks[1].pos + app.visualErr[1]]
    if rollbackAndResim(app.world[], app.ring, app.localInps, app.remoteInps, int(session.localPlayer),
                        earliestMispred, app.audioQ, app.rollbackCount, app.maxRollbackDepth):
      captureRollbackVisualError(oldVis, app.world[], app.visualErr)
      copyWorld(app.prevWorld[], app.world[])
    else:
      abortOnRollbackExhaustion(session, app, earliestMispred)
      return
  if session.phase == npActive and app.wan.desyncDetected:
    abortOnSyncMismatch(session, app)

proc mergeGamepadInput(app: var ClientApp; padPtr: nil pointer; curSlot: int;
                       lc, rc: var float32; fire, unflip, boost: var bool) =
  if padPtr == nil: return
  let gs = sampleGamepad(cast[ptr GamepadHandle](padPtr)[], app.aimWorld,
                         app.world.tanks[curSlot].pos, app.tuning.twinStick)
  if gs.cycleCam:
    app.camMode = if app.camMode == camChase: camGunner elif app.camMode == camGunner: camOverview else: camChase
    app.orbitYawOff = 0.0'f32
  if gs.active:
    if abs(gs.leftCmd) > 0.01'f32 or abs(gs.rightCmd) > 0.01'f32:
      lc = gs.leftCmd; rc = gs.rightCmd
    if gs.fire: fire = true
    if gs.unflip: unflip = true
    if gs.boost: boost = true

proc applyHumanSteerAssists(app: var ClientApp; curSlot: int; thr: float32;
                            braking: bool; aimYaw: Radians; str: var float32) =
  let tk = app.world.tanks[curSlot]
  let fwd = rotVec(tk.q, v3(1.0'f32, 0.0'f32, 0.0'f32))
  let hy = Radians(float32(arctan2(float64(-fwd.z), float64(fwd.x))))
  if app.tuning.mouseSteer and str == 0.0'f32 and thr > 0.0'f32:
    str = clampF(-toF32(angleDiff(aimYaw, hy)) * 1.4'f32, -1.0'f32, 1.0'f32)
    app.holdYawActive = false
  elif app.tuning.yawAssist and str == 0.0'f32 and thr != 0.0'f32 and not braking:
    if not app.holdYawActive:
      app.holdYaw = hy
      app.holdYawActive = true
    let err = toF32(angleDiff(app.holdYaw, hy))
    let sgn = if thr > 0.0'f32: 1.0'f32 else: -1.0'f32
    str = clampF(sgn * (-err * 4.0'f32 + tk.angVel.y * 0.9'f32), -0.95'f32, 0.95'f32)
  else:
    app.holdYawActive = false

func keyDown(ks: ptr UncheckedArray[bool]; a, b: int): bool {.inline.} =
  ks[a] or ks[b]

proc readKeyboardControls(ks: ptr UncheckedArray[bool]; uiKb: bool;
                          thr, str: var float32; boost, braking: var bool) =
  ## Held-key capture policy: while ImGui wants keyboard capture (`uiKb`),
  ## held keyboard movement, boost, and brake yield neutral input; once capture
  ## clears, live SDL keyboard state resumes on the next sampled tick.
  if uiKb:
    thr = 0.0'f32; str = 0.0'f32; boost = false; braking = false
    return
  thr = (if keyDown(ks, SDL_SCANCODE_W, SDL_SCANCODE_UP): 1.0'f32 else: 0.0'f32) -
        (if keyDown(ks, SDL_SCANCODE_S, SDL_SCANCODE_DOWN): 1.0'f32 else: 0.0'f32)
  str = (if keyDown(ks, SDL_SCANCODE_D, SDL_SCANCODE_RIGHT): 1.0'f32 else: 0.0'f32) -
        (if keyDown(ks, SDL_SCANCODE_A, SDL_SCANCODE_LEFT): 1.0'f32 else: 0.0'f32)
  boost = keyDown(ks, SDL_SCANCODE_LSHIFT, SDL_SCANCODE_RSHIFT)
  braking = ks[SDL_SCANCODE_SPACE]

proc sampleHumanInput*(app: var ClientApp; curSlot: int; padPtr: nil pointer;
                       ks: ptr UncheckedArray[bool]; uiKb: bool): NetInput =
  var thr, str, lc, rc = 0.0'f32
  var boost, braking = false
  readKeyboardControls(ks, uiKb, thr, str, boost, braking)
  var fire = app.pendingFire
  var unflip = app.pendingUnflip
  mergeGamepadInput(app, padPtr, curSlot, lc, rc, fire, unflip, boost)
  let aimYaw = Radians(float32(arctan2(float64(-(app.aimWorld.z - app.world.tanks[curSlot].pos.z)),
                                       float64(app.aimWorld.x - app.world.tanks[curSlot].pos.x))))
  applyHumanSteerAssists(app, curSlot, thr, braking, aimYaw, str)
  if not braking and (thr != 0.0'f32 or str != 0.0'f32):
    if thr == 0.0'f32: lc = str * 0.88'f32; rc = -str * 0.88'f32
    elif thr > 0.0'f32:
      lc = clampF(thr + str * 0.95'f32, -1.0'f32, 1.0'f32)
      rc = clampF(thr - str * 0.95'f32, -1.0'f32, 1.0'f32)
    else:
      lc = clampF(thr - str * 0.95'f32, -1.0'f32, 1.0'f32)
      rc = clampF(thr + str * 0.95'f32, -1.0'f32, 1.0'f32)
  result = packInput(lc, rc, aimYaw, fire, unflip, boost)
  app.pendingFire = false
  app.pendingUnflip = false

proc sampleKeyboardInput(app: var ClientApp; curSlot: int; padPtr: nil pointer): NetInput =
  sampleHumanInput(app, curSlot, padPtr, SDL_GetKeyboardState(nil), wantHudCaptureKeyboard(app))

proc sampleLocalInput(cfg: ClientConfig; app: var ClientApp; curSlot, f: int;
                      pol: PpoPolicy; fallbackBot: ScriptedBotPolicy;
                      padPtr: nil pointer): NetInput =
  if cfg.mode == cmSpectate:
    return decideDuelInput(pol, fallbackBot, app.world[], 0)
  if cfg.headless:
    let aL = chooseAiAction(pol, fallbackBot, buildObsForTank(app.world[], curSlot))
    return packInput(aL[0], aL[1], Radians(float32(f) * 0.02'f32), (f == 60 and curSlot == 0), false, false)
  sampleKeyboardInput(app, curSlot, padPtr)

proc sendAndPredictRemote*(session: NetSession; app: var ClientApp; f, sendFrame: int;
                           pol: PpoPolicy; fallbackBot: ScriptedBotPolicy): NetInput =
  if session.phase == npActive:
    var pktData = default(InputPacket)
    pktData.latestFrame = int32(sendFrame)
    pktData.advFrame = currentAdvByte(app.wan, int32(f))
    var cnt = 0
    for k in 0 ..< MaxHistory:
      if sendFrame - k < 0: break
      pktData.hist[k] = app.localInps[sendFrame - k]
      cnt += 1
    pktData.count = uint8(cnt)
    let ep = enet_packet_create(addr pktData, uint(sizeof(InputPacket)), 0'u32)
    if sendOwnedPacket(app.wan, session.peer, 0'u8, ep):
      enet_host_flush(session.host)
    if app.remoteKnown[f] != 0'u8: return app.remoteInps[f]
    app.remoteInps[f] = app.lastRemote
    return app.lastRemote
  let rInp = decideDuelInput(pol, fallbackBot, app.world[], 1)
  app.remoteInps[f] = rInp
  app.remoteKnown[f] = 1'u8
  result = rInp

proc maybeCaptureLobbyShot(cfg: var ClientConfig; app: var ClientApp;
                           session: NetSession; gpuSess: var GpuSession) =
  let matchWaiting = cfg.shotOnPhase == "waiting" and session.phase == npWaitingForPeer
  let matchCountdown = cfg.shotOnPhase == "countdown" and session.phase == npCountdown
  let matchMenu = cfg.shotOnPhase == "menu" and session.phase == npMenu
  if cfg.shotPath.len == 0 or not (matchWaiting or matchCountdown or matchMenu): return
  let rs = interpolate(app.prevWorld[], app.world[], 0.0'f32, app.visualErr)
  updateTelemetry(app, rs, 0.0'f32, cfg.localSlot)
  renderIfActive(gpuSess, app, rs, cfg.localSlot, -0.35'f32, session, false, "")
  renderIfActive(gpuSess, app, rs, cfg.localSlot, -0.35'f32, session, false, cfg.shotPath)
  cfg.shotOnPhase = ""
  cfg.shotPath = ""
  if cfg.maxFrames == 0: app.running = false

proc maybeFinishRace(cfg: ClientConfig; app: var ClientApp;
                     session: var NetSession; curSlot: int) =
  if app.world.winner < 0'i8 or cfg.maxFrames > 0 or app.repMode: return
  let w = uint8(app.world.winner)
  let ff = app.world.finishFrame
  case session.phase
  of npActive:
    let h = session.host; let p = session.peer; let lp = session.localPlayer
    session = NetSession(
      phase: npFinished, finWinner: w, finFrames: ff, finOnline: true,
      finLocalPlayer: lp, finHost: h, finPeer: p, finRematchReady: [false, false]
    )
  of npOffline:
    session = NetSession(
      phase: npFinished, finWinner: w, finFrames: ff, finOnline: false,
      finLocalPlayer: uint8(curSlot), finHost: nil, finPeer: nil,
      finRematchReady: [false, false]
    )
  of npMenu, npWaitingForPeer, npConnecting, npCountdown, npFinished, npTimedOut, npAborted:
    discard

proc applyMenuIntent(cfg: var ClientConfig; app: var ClientApp;
                     sched: ptr TickScheduler; session: ptr NetSession;
                     audioPtr, padPtr: nil pointer) =
  case app.hudActions.menuIntent
  of miNone: discard
  of miVsAi:
    cfg.mode = cmVsAi; cfg.localSlot = 0
    session[] = NetSession(phase: npOffline)
    resetMatchWorld(app, keepSoilParams = true, audioPtr, padPtr)
  of miSpectate:
    cfg.mode = cmSpectate; cfg.localSlot = 0
    session[] = NetSession(phase: npOffline)
    resetMatchWorld(app, keepSoilParams = true, audioPtr, padPtr)
  of miHost, miJoin:
    cfg.hostIp = bufToStr(app.menuBufs.hostIpBuf)
    cfg.port = uint16(safeParseInt(bufToStr(app.menuBufs.portBuf), 17400))
    cfg.roomCode = bufToStr(app.menuBufs.roomBuf)
    cfg.mode = if app.hudActions.menuIntent == miHost: cmHost else: cmJoin
    cfg.localSlot = if cfg.mode == cmJoin: 1 else: 0
    resetMatchWorld(app, keepSoilParams = false, audioPtr, padPtr)
    if not startNetLobby(cfg, sched, session):
      session[] = NetSession(phase: npMenu)

proc applyHudActions(cfg: var ClientConfig; app: var ClientApp;
                     sched: ptr TickScheduler; session: ptr NetSession;
                     audioPtr, padPtr: nil pointer) =
  if app.hudActions.resetSoilReq and session[].phase == npOffline:
    resetMatchWorld(app, keepSoilParams = false, audioPtr, padPtr)
  if session[].phase == npMenu and app.hudActions.menuIntent != miNone:
    applyMenuIntent(cfg, app, sched, session, audioPtr, padPtr)
  if session[].phase == npFinished:
    if app.hudActions.rematchReq:
      sendRematchSignal(session[])
    elif app.hudActions.backToMenuReq:
      shutdownSession(session[])
      session[] = NetSession(phase: npMenu)
      resetMatchWorld(app, keepSoilParams = false, audioPtr, padPtr)
  app.hudActions = default(HudActions)

proc stepReplayTick(app: var ClientApp) =
  let f = int(app.world.frame)
  if f >= app.repFrames.len:
    app.running = false
    return
  let rf = app.repFrames[f]
  advanceBackend(app.world[], app.prevWorld[], rf.i0, rf.i1, app.audioQ)

proc stepGameplayTick*(cfg: ClientConfig; app: var ClientApp;
                       session: var NetSession;
                       pol: PpoPolicy; fallbackBot: ScriptedBotPolicy;
                       padPtr: nil pointer) =
  if app.repMode:
    stepReplayTick(app); return
  if not app.wasGameplayPhase:
    app.wasGameplayPhase = true
    if padPtr != nil:
      syncGamepadEdges(cast[ptr GamepadHandle](padPtr)[])
  pumpActiveNet(session, app)
  if not app.running or session.phase == npAborted: return
  let f = int(app.world.frame)
  if (cfg.maxFrames > 0 and f >= cfg.maxFrames) or f >= MaxFramesBuf:
    app.running = false
    return
  if session.phase == npActive:
    advanceConfirmedFrame(app.wan, app.remoteKnown, app.world.frame)
    let nextUnconf = app.wan.confirmedFrame + 1'i32
    if app.world.frame - nextUnconf >= int32(RingSize):
      abortOnHistoryExhaustion(session, app, nextUnconf)
      return
  let curSlot = if session.phase == npActive: int(session.localPlayer) else: cfg.localSlot
  let targetF = min(f + int(app.wan.inputDelay), MaxFramesBuf - 1)
  let lInp = sampleLocalInput(cfg, app, curSlot, f, pol, fallbackBot, padPtr)
  app.localInps[targetF] = lInp
  let activeLocal = app.localInps[f]
  copyWorld(app.ring[f and RingMask], app.world[])
  let rInp = sendAndPredictRemote(session, app, f, targetF, pol, fallbackBot)
  let i0 = if curSlot == 0: activeLocal else: rInp
  let i1 = if curSlot == 1: activeLocal else: rInp
  advanceBackend(app.world[], app.prevWorld[], i0, i1, app.audioQ)
  advanceConfirmedFrame(app.wan, app.remoteKnown, app.world.frame)
  maybeSendSyncCheck(app.wan, session, app.world.frame, app.ring)
  if session.phase == npActive and app.wan.desyncDetected:
    abortOnSyncMismatch(session, app)
    return
  maybeFinishRace(cfg, app, session, curSlot)

proc stepSimTick*(cfg: var ClientConfig; app: var ClientApp; sched: var TickScheduler;
                  session: var NetSession; gpuSess: var GpuSession;
                  pol: PpoPolicy; fallbackBot: ScriptedBotPolicy;
                  audioPtr, padPtr: nil pointer) =
  let prevPhase = session.phase
  stepScheduler(sched)
  if prevPhase == npCountdown and session.phase == npActive:
    resetMatchWorld(app, keepSoilParams = true, audioPtr, padPtr)
  case session.phase
  of npMenu, npWaitingForPeer, npConnecting, npCountdown:
    app.wasGameplayPhase = false
    maybeCaptureLobbyShot(cfg, app, session, gpuSess)
  of npFinished:
    app.wasGameplayPhase = false
    if pollFinishedRematch(session, addr sched, addr session, cdTicksFor(cfg)):
      resetMatchWorld(app, keepSoilParams = (session.phase == npOffline), audioPtr, padPtr)
    elif session.phase == npTimedOut:
      echo "ERROR: ", session.reason
      app.running = false
  of npTimedOut:
    app.wasGameplayPhase = false
    echo "ERROR: ", session.reason
    app.running = false
  of npAborted:
    app.wasGameplayPhase = false
    app.running = false
  of npOffline, npActive:
    stepGameplayTick(cfg, app, session, pol, fallbackBot, padPtr)

proc formatWindowTitle*(app: ClientApp; session: NetSession; localSlot: int): string =
  let tk = app.world.tanks[localSlot]
  let spd = int(sqrt(float64(tk.vel.x*tk.vel.x + tk.vel.z*tk.vel.z)) * 10.0)
  let lap = min(NumLaps, int(app.world.gateIdx[localSlot]) div NumCps + 1)
  let syncTag = if app.wan.desyncDetected and session.phase != npAborted:
                  " | " & formatSyncMismatch(app.wan)
                else: ""
  "Tank3D [" & lobbyStatusLabel(session) & "] | L" & $lap & " G" &
    $app.world.gateIdx[localSlot] & "/" & $TotalGates & " | " &
    $(spd div 10) & "." & $(spd mod 10) & " m/s | rut " &
    $(int(app.world.maxRut * 100.0)) & "cm | RB " & $app.rollbackCount &
    " (max " & $app.maxRollbackDepth & "f)" & syncTag

proc renderInteractiveFrame(cfg: ClientConfig; app: var ClientApp; session: NetSession;
                            gpuSess: var GpuSession; accumMs: float64; renderDtSec: float32;
                            audioPtr: nil pointer; padPtr: nil pointer) =
  case gpuSess
  of GpuDisabled(): app.audioQ.len = 0
  of GpuActive(r):
    decayVisualError(app.visualErr, app.tuning.smoothingRate, renderDtSec)
    ingestVfxQueue(app.vfx, app.audioQ, app.world.tanks)
    stepVfx(app.vfx, renderDtSec)
    let alpha = clampF(float32(accumMs / 33.3333), 0.0'f32, 1.0'f32)
    let rs = interpolate(app.prevWorld[], app.world[], alpha, app.visualErr)
    if padPtr != nil:
      drainGamepadHaptics(cast[ptr GamepadHandle](padPtr)[], app.audioQ,
                          cfg.localSlot, app.world.tanks[cfg.localSlot].pos)
    when defined(audio):
      var camEye, camCtr = default(Vec3)
      computeCameraPose(rs, app.world.grid, cfg.localSlot, app.camMode, app.orbitYawOff,
                        app.tuning, app.overYaw, app.overPitch, app.overDist, camEye, camCtr)
      let camFwd = v3(camCtr.x - camEye.x, camCtr.y - camEye.y, camCtr.z - camEye.z)
      let ap = cast[ptr AudioEngine](audioPtr)
      drainAudioQueue(ap[], app.audioQ, cfg.localSlot, camEye, camFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
      var hasDev = false
      getAudioStats(ap[], app.telem.audioCannons, app.telem.audioImpacts, hasDev)
    else:
      discard audioPtr; app.audioQ.len = 0
    updateTelemetry(app, rs, alpha, cfg.localSlot)
    renderScene(r, rs, app.world.grid, app.vfx, cfg.localSlot, app.camMode, app.orbitYawOff,
                app.tuning, app.telem, app.world.soilParams, app.menuBufs, session,
                app.hudActions, app.overYaw, app.overPitch, app.overDist,
                app.aimWorld, cfg.mode != cmSpectate, app.lastVp, "")
    let nowMs = SDL_GetTicks()
    if nowMs - app.lastTitleMs >= 160'u64 or session.phase == npAborted or app.wan.desyncDetected:
      app.lastTitleMs = nowMs
      var title = formatWindowTitle(app, session, cfg.localSlot)
      let win = r.win
      if win != nil: discard SDL_SetWindowTitle(win, toCString(title))

proc renderHeadlessFrame(cfg: ClientConfig; app: var ClientApp; session: NetSession;
                         gpuSess: var GpuSession; vidFile: var File; vidOpen: bool;
                         audioPtr: nil pointer) =
  ingestVfxQueue(app.vfx, app.audioQ, app.world.tanks)
  stepVfx(app.vfx, 1.0'f32 / 30.0'f32)
  when defined(audio):
    let ap = cast[ptr AudioEngine](audioPtr)
    let lFwd = rotVec(app.world.tanks[cfg.localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
    drainAudioQueue(ap[], app.audioQ, cfg.localSlot, app.world.tanks[cfg.localSlot].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
  else:
    discard audioPtr; app.audioQ.len = 0
  if not vidOpen: return
  if app.camMode == camOverview: app.overYaw += 0.0022'f32
  decayVisualError(app.visualErr, app.tuning.smoothingRate, 1.0'f32 / 30.0'f32)
  let rs = interpolate(app.prevWorld[], app.world[], 1.0'f32, app.visualErr)
  updateTelemetry(app, rs, 1.0'f32, cfg.localSlot)
  when defined(audio):
    var hasDev = false
    getAudioStats(cast[ptr AudioEngine](audioPtr)[], app.telem.audioCannons, app.telem.audioImpacts, hasDev)
  app.aimWorld = rs.tanks[1 - cfg.localSlot].pos
  renderIfActive(gpuSess, app, rs, cfg.localSlot, -0.35'f32, session, false, "", addr vidFile)

proc settleOneNetStep(app: var ClientApp; session: var NetSession): bool =
  if session.phase != npActive: return false
  let selectedPeer = session.peer
  var ev = default(ENetEvent)
  var earliestMispred = int32(1_000_000)
  while enet_host_service(session.host, addr ev, 5'u32) > 0:
    handleActiveNetEvent(ev, selectedPeer, app, earliestMispred, true)
  if earliestMispred < app.world.frame:
    if not rollbackAndResim(app.world[], app.ring, app.localInps, app.remoteInps,
                            int(session.localPlayer), earliestMispred, app.audioQ,
                            app.rollbackCount, app.maxRollbackDepth):
      abortOnRollbackExhaustion(session, app, earliestMispred)
      return false
    copyWorld(app.prevWorld[], app.world[])
  advanceConfirmedFrame(app.wan, app.remoteKnown, app.world.frame)
  if session.phase == npActive and app.wan.desyncDetected:
    abortOnSyncMismatch(session, app)
    return false
  result = true

proc settleFinalNetPackets*(cfg: ClientConfig; app: var ClientApp; session: var NetSession;
                            gpuSess: var GpuSession; audioPtr: nil pointer) =
  if session.phase != npActive or (cfg.maxFrames <= 0 and cfg.recordRepPath.len == 0):
    return
  for _ in 0 ..< 40:
    if not settleOneNetStep(app, session): break
    if cfg.maxFrames <= 0 and app.wan.confirmedFrame + 1'i32 >= app.world.frame: break
  when defined(audio):
    let lFwd = rotVec(app.world.tanks[cfg.localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
    drainAudioQueue(cast[ptr AudioEngine](audioPtr)[], app.audioQ, cfg.localSlot,
                    app.world.tanks[cfg.localSlot].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
  else:
    discard audioPtr; app.audioQ.len = 0
  if cfg.shotPath.len > 0:
    let rs = interpolate(app.prevWorld[], app.world[], 1.0'f32, app.visualErr)
    renderIfActive(gpuSess, app, rs, cfg.localSlot, -0.35'f32, session, false, cfg.shotPath)

proc runInteractiveLoop(cfg: var ClientConfig; app: var ClientApp; sched: var TickScheduler;
                        session: var NetSession; gpuSess: var GpuSession;
                        pol: PpoPolicy; fallbackBot: ScriptedBotPolicy;
                        vidFile: var File; vidOpen: bool;
                        audioPtr: nil pointer; padPtr: nil pointer) =
  if vidOpen:
    let rs0 = interpolate(app.prevWorld[], app.world[], 0.0'f32, app.visualErr)
    renderIfActive(gpuSess, app, rs0, cfg.localSlot, -0.35'f32, session, false, "")
  var lastTickMs = if not cfg.headless: SDL_GetTicks() else: 0'u64
  var accumMs = 0.0
  while app.running:
    var renderDtSec = 1.0'f32 / 60.0'f32
    if not cfg.headless: pollSdlEvents(app, cfg, gpuSess, audioPtr, padPtr)
    var ticksToRun = 0
    if cfg.headless:
      ticksToRun = 1
      if not app.repMode: SDL_Delay(2'u32)
    else:
      let nowMs = SDL_GetTicks()
      let dtMs = min(float64(nowMs - lastTickMs), 100.0)
      renderDtSec = float32(dtMs * 0.001); accumMs += dtMs; lastTickMs = nowMs
      let tickMs = if session.phase == npActive: effectiveTickMs(app.wan) else: 33.3333
      while accumMs >= tickMs: ticksToRun += 1; accumMs -= tickMs
    for _ in 0 ..< ticksToRun:
      stepSimTick(cfg, app, sched, session, gpuSess, pol, fallbackBot, audioPtr, padPtr)
      if not app.running: break
    if not cfg.headless:
      renderInteractiveFrame(cfg, app, session, gpuSess, accumMs, renderDtSec, audioPtr, padPtr)
      applyHudActions(cfg, app, addr sched, addr session, audioPtr, padPtr)
    else:
      renderHeadlessFrame(cfg, app, session, gpuSess, vidFile, vidOpen, audioPtr)

proc openRecordFile(cfg: ClientConfig; vidFile: var File): bool =
  if cfg.recordPath.len == 0: return false
  if open(vidFile, cfg.recordPath, fmWrite): return true
  echo "ERROR: failed to open video output: ", cfg.recordPath
  result = false

proc formatDoneSummary*(app: ClientApp; session: NetSession; audioStr: string): string =
  let syncStr = if app.wan.desyncDetected: " | " & formatSyncMismatch(app.wan) else: ""
  let abortStr = if session.phase == npAborted:
                   " | ABORTED@f=" & $session.abortFrame & "(" & session.abortReason & ")"
                 else: ""
  let dropStr = if app.audioQ.dropped > 0'u32: " | audioDrop=" & $app.audioQ.dropped else: ""
  "DONE | frame=" & $app.world.frame & " | gates=" & $app.world.gateIdx[0] & "/" & $app.world.gateIdx[1] &
    " | carved=" & $app.world.carvedTotal & " | maxRut=" & $app.world.maxRut &
    " | rollbacks=" & $app.rollbackCount & " (maxDepth=" & $app.maxRollbackDepth & ")" &
    audioStr & dropStr & syncStr & abortStr & " | FNV1a64=" & $stateHash(app.world[])

proc printDoneSummary(app: ClientApp; session: NetSession; audioPtr: nil pointer) =
  var audioStr = ""
  when defined(audio):
    if audioPtr != nil:
      var ac, ai = 0'u32; var hasDev = false
      getAudioStats(cast[ptr AudioEngine](audioPtr)[], ac, ai, hasDev)
      audioStr = " | audio(cannons=" & $ac & ",impacts=" & $ai & ")"
  else:
    discard audioPtr
  echo formatDoneSummary(app, session, audioStr)

proc logLoadedPolicy(cfg: ClientConfig; pol: PpoPolicy) =
  if pol.loaded:
    echo "Loaded PPO policy: ", cfg.weightsPath, " (Hid=", pol.hid, ", ", pol.weights.len, " params)"
  elif cfg.mode == cmVsAi or cfg.mode == cmSpectate:
    echo "INFO: PPO weights not found at ", cfg.weightsPath, " — using ScriptedBotPolicy via Policy concept"

proc initNetSession(cfg: ClientConfig): NetSession =
  when defined(hud):
    if not cfg.headless and not cfg.explicitMode:
      return NetSession(phase: npMenu)
  if cfg.shotOnPhase == "menu":
    return NetSession(phase: npMenu)
  NetSession(phase: npOffline)

proc initReplayPlayback*(cfg: ClientConfig; app: var ClientApp): bool =
  if cfg.playRepPath.len == 0: return true
  var hdr = default(ReplayHeader)
  var frames: seq[ReplayFrame] = @[]
  if not loadReplayFile(cfg.playRepPath, hdr, frames):
    return false
  var soilErr = ""
  if not validateSoilParams(hdr.soilParams, soilErr):
    echo "ERROR: ", soilErr, " in ", cfg.playRepPath
    return false
  let clStart = replayCenterlineStart(hdr)
  initClientWorld(app.world[], hdr.seed, clStart)
  app.world.soilParams = hdr.soilParams
  app.worldSeed = hdr.seed
  app.worldCenterlineStart = clStart
  app.tuning.centerlineStart = clStart
  copyWorld(app.prevWorld[], app.world[])
  app.repFrames = frames
  app.repMode = true
  echo "Loaded deterministic replay: ", cfg.playRepPath, " (", app.repFrames.len,
       " frames, centerlineStart=", clStart, ")"
  result = true

proc saveRecordedReplay*(cfg: ClientConfig; app: ClientApp;
                         status: var ReplayRecordStatus): bool =
  status = rrsSkipped
  if cfg.recordRepPath.len == 0 or app.world.frame <= 0'i32: return true
  let info = analyzeReplayConfirmation(app.remoteKnown, int(app.world.frame))
  if info.confirmedPrefix <= 0:
    echo "WARN: replay recording skipped — 0/", info.totalFrames,
         " frames have confirmed remote inputs (first unconfirmed frame=",
         info.firstUnconfirmed, ") -> ", cfg.recordRepPath
    status = rrsNoConfirmed
    return false
  if info.unconfirmedCount > 0:
    echo "WARN: replay recording incomplete — ", info.unconfirmedCount, "/", info.totalFrames,
         " frames lack confirmed remote inputs (first unconfirmed frame=",
         info.firstUnconfirmed, "); saving confirmed prefix [0..<",
         info.confirmedPrefix, "] only -> ", cfg.recordRepPath
  let i0 = if cfg.localSlot == 0: app.localInps else: app.remoteInps
  let i1 = if cfg.localSlot == 0: app.remoteInps else: app.localInps
  if not saveReplayFile(cfg.recordRepPath, app.worldSeed, app.world.soilParams,
                        i0, i1, info.confirmedPrefix, app.worldCenterlineStart):
    echo "ERROR: replay recording failed -> ", cfg.recordRepPath
    status = rrsWriteFailed
    return false
  status = if info.unconfirmedCount == 0: rrsConfirmedFull else: rrsConfirmedPrefix
  result = true

proc maybeSaveReplay*(cfg: ClientConfig; app: ClientApp): bool =
  var st = rrsSkipped
  saveRecordedReplay(cfg, app, st)

proc dispatchClientMode(cfg: var ClientConfig; app: var ClientApp;
                        sched: var TickScheduler; session: var NetSession;
                        gpuSess: var GpuSession; pol: PpoPolicy;
                        fallbackBot: ScriptedBotPolicy;
                        vidFile: var File; vidOpen: bool;
                        audioPtr, padPtr: nil pointer): bool =
  result = true
  if not initReplayPlayback(cfg, app):
    shutdownSession(session)
    return false
  let offlineCapture = (cfg.shotPath.len > 0 or vidOpen) and
                       cfg.mode != cmHost and cfg.mode != cmJoin and
                       cfg.shotOnPhase.len == 0 and not app.repMode
  if offlineCapture:
    runHeadlessOfflineCapture(cfg, app, gpuSess, session, pol, fallbackBot, vidFile, vidOpen, audioPtr)
  else:
    runInteractiveLoop(cfg, app, sched, session, gpuSess, pol, fallbackBot, vidFile, vidOpen, audioPtr, padPtr)
    settleFinalNetPackets(cfg, app, session, gpuSess, audioPtr)
    result = maybeSaveReplay(cfg, app)
    if vidOpen: vidFile.close()
    printDoneSummary(app, session, audioPtr)
    shutdownSession(session)

proc verifyRequiredGltf(cfg: ClientConfig; gpuSess: GpuSession): bool =
  if not cfg.requireGltf: return true
  var rep = default(TankModelReport)
  case gpuSess
  of GpuActive(r):
    rep = r.modelRep
  of GpuDisabled():
    rep = probeTankGltfReport(cfg.modelPath)
    echo formatTankModelReport(rep)
  if allGltfNodesLoaded(rep): return true
  echo "ERROR: --require-gltf failed: required glTF nodes (Hull, Turret, Barrel) did not all load"
  result = false

proc initClientGpu(cfg: ClientConfig; session: var NetSession;
                   gpuSess: var GpuSession): bool =
  let wantGpu = (not cfg.headless) or (cfg.shotPath.len > 0) or (cfg.recordPath.len > 0)
  gpuSess = if wantGpu: initGpuSession(cfg.shaderDir, cfg.modelPath, cfg.headless) else: GpuDisabled()
  if wantGpu:
    case gpuSess
    of GpuDisabled():
      echo "ERROR: GPU initialization failed for requested render/capture mode"
      shutdownSession(session)
      return false
    of GpuActive(r): discard r
  if not verifyRequiredGltf(cfg, gpuSess):
    shutdownSession(session)
    shutdownGpuSession(gpuSess)
    return false
  result = true

proc cGetenv(name: cstring): nil cstring {.importc: "getenv", header: "<stdlib.h>".}

proc bundledDataDir(): string =
  result = ""
  let raw = cGetenv("TANK3D_DATA_DIR")
  if raw != nil:
    result = $raw

proc fileReadable(path: string): bool =
  if path.len == 0: return false
  var f: File = default(File)
  if open(f, path, fmRead):
    f.close()
    return true
  result = false

proc shaderDirReady(dir: string): bool =
  fileReadable(dir & "/terrain.vert.spv") or
    fileReadable(dir & "/terrain.vert.msl") or
    fileReadable(dir & "/terrain.vert.dxil")

proc resolveBundledFile(path, baseDir: string): string =
  if path.len == 0 or baseDir.len == 0 or fileReadable(path):
    return path
  let cand = baseDir & "/" & path
  if fileReadable(cand): cand else: path

proc resolveBundledPaths*(cfg: var ClientConfig) =
  let baseDir = bundledDataDir()
  if baseDir.len == 0: return
  cfg.weightsPath = resolveBundledFile(cfg.weightsPath, baseDir)
  cfg.modelPath = resolveBundledFile(cfg.modelPath, baseDir)
  if not shaderDirReady(cfg.shaderDir):
    let cand = baseDir & "/" & cfg.shaderDir
    if shaderDirReady(cand): cfg.shaderDir = cand

proc main() =
  var cfg = parseCliArgs()
  if cfg.cliError.len > 0:
    stderr.writeLine("ERROR: " & cfg.cliError)
    quit(1)
  resolveBundledPaths(cfg)
  let pol = loadPpoPolicy(cfg.weightsPath)
  let fallbackBot = initScriptedBot()
  logLoadedPolicy(cfg, pol)

  var sched = default(TickScheduler)
  var session = initNetSession(cfg)
  if not startNetLobby(cfg, addr sched, addr session): return

  var gpuSess = GpuDisabled()
  if not initClientGpu(cfg, session, gpuSess): quit(1)

  var vidFile: File = default(File)
  let vidOpen = openRecordFile(cfg, vidFile)
  if cfg.recordPath.len > 0 and not vidOpen:
    shutdownSession(session); shutdownGpuSession(gpuSess); quit(1)

  when defined(hud):
    var hud = default(HudCtx)
    case gpuSess
    of GpuDisabled(): discard
    of GpuActive(r):
      hud = initHudCtx(r.win, r.dev, r.colorFmt, SDL_GPU_TEXTUREFORMAT_D32_FLOAT, r.w, r.h, cfg.headless)

  var audioPtr: nil pointer = nil
  when defined(audio):
    var audio = initAudioEngine(cfg.headless)
    audioPtr = addr audio

  var pad = if not cfg.headless: openFirstGamepad() else: default(GamepadHandle)
  let padPtr: nil pointer = if not cfg.headless: addr pad else: nil

  var app = initClientApp(cfg)
  when defined(hud):
    app.hudReady = isActive(hud)
  let runOk = dispatchClientMode(cfg, app, sched, session, gpuSess, pol, fallbackBot, vidFile, vidOpen, audioPtr, padPtr)

  closeGamepad(pad)
  when defined(hud):
    `=destroy`(hud)
    `=wasMoved`(hud)
  shutdownGpuSession(gpuSess)
  freeClientApp(app)
  if not runOk: quit(1)

when isMainModule:
  main()
