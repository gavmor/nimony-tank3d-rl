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
#   ./tank_client --headless-shot:<out.ppm> -> Render offscreen Vulkan frame (no X11/Wayland needed)
#   ./tank_client --steps:<N>               -> Advance N sim ticks before --headless-shot (default 240)
#   ./tank_client --max-frames:<N>          -> Exit cleanly after N frames and print bit-exact WorldState hash
#
# Compile-time optional modules (zero runtime overhead when omitted):
#   -d:hud    -> Dear ImGui (SDL3 + SDL_gpu3) fieldPairs auto-inspector (`make client-hud`)
#   -d:audio  -> miniaudio procedural 3D spatial audio with RAII =destroy (`make client-audio`)

{.passC: "-ffp-contract=off".}

import std / [syncio, math, cmdline, strutils]
import tank3d_core
import client_sim
import ppo_policy
import enet
import match_coro
import sdl3_gpu
when defined(hud):
  import cimgui
when defined(audio):
  import audio_engine

const
  WinWInit = 1280
  WinHInit = 720

type
  Mat4 = array[16, float32]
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

  ClientMode = enum
    cmVsAi, cmSpectate, cmHost, cmJoin

  CamMode = enum
    camChase, camGunner, camOverview

  # Reflected automatically by cimgui.inspect via `fieldPairs` when `-d:hud` is enabled
  HudTuning = object
    chaseDist: float32
    orbitPitch: float32
    smoothingRate: float32
    mouseSteer: bool

  HudTelemetry = object
    frame: int32
    rollbacks: int
    maxRollbackDepth: int
    carvedTotal: float32
    maxRut: float32
    renderAlpha: float32
    audioCannons: uint32
    audioImpacts: uint32
    playerPos: Vec3
    rivalPos: Vec3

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
    readbackBuf: nil ptr SDL_GPUTransferBuffer
    terrainPipe: ptr SDL_GPUGraphicsPipeline
    meshPipe: ptr SDL_GPUGraphicsPipeline
    terrainVbo: ptr SDL_GPUBuffer
    terrainIbo: ptr SDL_GPUBuffer
    terrainIdxCount: uint32
    humanHull, humanTurret: GpuMesh
    aiHull, aiTurret: GpuMesh
    barrelMesh: GpuMesh
    activeGateMesh, idleGateMesh: GpuMesh
    reticleMesh, shellMesh: GpuMesh

  GpuSession = object
    case
    of GpuDisabled:
      discard
    of GpuActive:
      r: GpuRenderer

# --- Matrix math (column-major, SDL_gpu / Vulkan [0..1] depth, +Y up) ------

func mat4Ident(): Mat4 =
  result = default(Mat4)
  result[0] = 1.0'f32; result[5] = 1.0'f32; result[10] = 1.0'f32; result[15] = 1.0'f32

func mat4PerspZO(fovy: Radians; asp, nearZ, farZ: float32): Mat4 =
  result = default(Mat4)
  let f = float32(1.0 / tan(float64(toF32(fovy)) * 0.5))
  let nf = 1.0'f32 / (nearZ - farZ)
  result[0] = f / asp
  result[5] = f
  result[10] = farZ * nf
  result[11] = -1.0'f32
  result[14] = (farZ * nearZ) * nf

func mat4LookAt(eye, ctr, up: Vec3): Mat4 =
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

func mat4Mul(a, b: Mat4): Mat4 =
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
  let mapped = SDL_MapGPUTransferBuffer(dev, tbuf, false)
  if mapped != nil:
    discard cMemcpy(mapped, data, csize_t(sizeBytes))
    SDL_UnmapGPUTransferBuffer(dev, tbuf)

  let cmd = SDL_AcquireGPUCommandBuffer(dev)
  if cmd != nil:
    let cp = SDL_BeginGPUCopyPass(cmd)
    if cp != nil:
      var src = SDL_GPUTransferBufferLocation(transfer_buffer: tbuf, offset: 0'u32)
      var dst = SDL_GPUBufferRegion(buffer: gpuBuf, offset: 0'u32, size: sizeBytes)
      SDL_UploadToGPUBuffer(cp, addr src, addr dst, false)
      SDL_EndGPUCopyPass(cp)
    discard SDL_SubmitGPUCommandBuffer(cmd)
  SDL_ReleaseGPUTransferBuffer(dev, tbuf)
  result = gpuBuf

proc createGpuMesh(dev: ptr SDL_GPUDevice; verts: var seq[float32]; ok: var bool): ptr SDL_GPUBuffer =
  let byteLen = uint32(verts.len * sizeof(float32))
  let buf = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_VERTEX, addr verts[0], byteLen)
  if buf == nil:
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

proc loadSpirvShader(dev: ptr SDL_GPUDevice; path: string; stage: cint;
                     numSamplers, numUniforms: uint32): nil ptr SDL_GPUShader =
  var bytes = readBinaryFile(path)
  if bytes.len == 0:
    echo "ERROR: failed to load SPIR-V shader: ", path
    return nil
  var info = default(SDL_GPUShaderCreateInfo)
  info.code_size = csize_t(bytes.len)
  info.code = addr bytes[0]
  info.entrypoint = "main"
  info.format = SDL_GPU_SHADERFORMAT_SPIRV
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

proc initGpuSession(shaderDir: string; headless: bool): GpuSession =
  ## Narrows every fallible SDL3 constructor once at the boundary and returns
  ## either `GpuDisabled()` or `GpuActive(r)` where all core handles are non-nil.
  let w = uint32(WinWInit)
  let h = uint32(WinHInit)

  if not SDL_Init(SDL_INIT_VIDEO):
    echo "ERROR: SDL_Init failed: ", SDL_GetError()
    return GpuDisabled()

  var win: nil ptr SDL_Window = nil
  if not headless:
    win = SDL_CreateWindow("Tank3D (SDL3 + Vulkan SDL_gpu)", cint(WinWInit), cint(WinHInit), SDL_WINDOW_RESIZABLE)
    if win == nil:
      echo "ERROR: SDL_CreateWindow failed: ", SDL_GetError()
      return GpuDisabled()

  let dev = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, "vulkan")
  if dev == nil:
    echo "ERROR: SDL_CreateGPUDevice(vulkan) failed: ", SDL_GetError()
    return GpuDisabled()
  let drv = SDL_GetGPUDeviceDriver(dev)
  if drv != nil:
    echo "SDL_gpu driver: ", drv

  var colorFmt = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM
  var offColorTex: nil ptr SDL_GPUTexture = nil
  var readbackBuf: nil ptr SDL_GPUTransferBuffer = nil
  if headless:
    var cInfo = default(SDL_GPUTextureCreateInfo)
    cInfo.`type` = SDL_GPU_TEXTURETYPE_2D
    cInfo.format = colorFmt
    cInfo.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET
    cInfo.width = w
    cInfo.height = h
    cInfo.layer_count_or_depth = 1'u32
    cInfo.num_levels = 1'u32
    cInfo.sample_count = SDL_GPU_SAMPLECOUNT_1
    offColorTex = SDL_CreateGPUTexture(dev, addr cInfo)

    var rbInfo = default(SDL_GPUTransferBufferCreateInfo)
    rbInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD
    rbInfo.size = w * h * 4'u32
    readbackBuf = SDL_CreateGPUTransferBuffer(dev, addr rbInfo)
  else:
    if win == nil or not SDL_ClaimWindowForGPUDevice(dev, win):
      echo "ERROR: SDL_ClaimWindowForGPUDevice failed: ", SDL_GetError()
      return GpuDisabled()
    colorFmt = SDL_GetGPUSwapchainTextureFormat(dev, win)

  # Dynamic 64x48 RGBA32F GPU Soil Texture (R=height, G=baseHeight, B=softness, A=rutDepth)
  var sInfo = default(SDL_GPUTextureCreateInfo)
  sInfo.`type` = SDL_GPU_TEXTURETYPE_2D
  sInfo.format = SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT
  sInfo.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER
  sInfo.width = uint32(GridW)
  sInfo.height = uint32(GridD)
  sInfo.layer_count_or_depth = 1'u32
  sInfo.num_levels = 1'u32
  sInfo.sample_count = SDL_GPU_SAMPLECOUNT_1
  let soilTex = SDL_CreateGPUTexture(dev, addr sInfo)

  var smpInfo = default(SDL_GPUSamplerCreateInfo)
  smpInfo.min_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mag_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST
  smpInfo.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  let soilSampler = SDL_CreateGPUSampler(dev, addr smpInfo)

  var stInfo = default(SDL_GPUTransferBufferCreateInfo)
  stInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD
  stInfo.size = uint32(GridCells * 4 * sizeof(float32))
  let soilTransfer = SDL_CreateGPUTransferBuffer(dev, addr stInfo)

  if soilTex == nil or soilSampler == nil or soilTransfer == nil:
    echo "ERROR: failed to create soil GPU resources: ", SDL_GetError()
    return GpuDisabled()

  let tVert = loadSpirvShader(dev, shaderDir & "/terrain.vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1'u32, 1'u32)
  let tFrag = loadSpirvShader(dev, shaderDir & "/terrain.frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 0'u32, 1'u32)
  let mVert = loadSpirvShader(dev, shaderDir & "/mesh.vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 0'u32, 1'u32)
  let mFrag = loadSpirvShader(dev, shaderDir & "/mesh.frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 0'u32, 1'u32)
  if tVert == nil or tFrag == nil or mVert == nil or mFrag == nil:
    return GpuDisabled()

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
  let terrainPipe = SDL_CreateGPUGraphicsPipeline(dev, addr tPipeInfo)

  var mVbDesc = SDL_GPUVertexBufferDescription(slot: 0'u32, pitch: 36'u32, input_rate: SDL_GPU_VERTEXINPUTRATE_VERTEX, instance_step_rate: 0'u32)
  var mAttrs: array[3, SDL_GPUVertexAttribute] = [
    SDL_GPUVertexAttribute(location: 0'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offset: 0'u32),
    SDL_GPUVertexAttribute(location: 1'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offset: 12'u32),
    SDL_GPUVertexAttribute(location: 2'u32, buffer_slot: 0'u32, format: SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3, offset: 24'u32)
  ]
  var mPipeInfo = tPipeInfo
  mPipeInfo.vertex_shader = mVert
  mPipeInfo.fragment_shader = mFrag
  mPipeInfo.vertex_input_state = SDL_GPUVertexInputState(
    vertex_buffer_descriptions: addr mVbDesc, num_vertex_buffers: 1'u32,
    vertex_attributes: addr mAttrs[0], num_vertex_attributes: 3'u32
  )
  let meshPipe = SDL_CreateGPUGraphicsPipeline(dev, addr mPipeInfo)

  SDL_ReleaseGPUShader(dev, tVert)
  SDL_ReleaseGPUShader(dev, tFrag)
  SDL_ReleaseGPUShader(dev, mVert)
  SDL_ReleaseGPUShader(dev, mFrag)
  if terrainPipe == nil or meshPipe == nil:
    echo "ERROR: SDL_CreateGPUGraphicsPipeline failed: ", SDL_GetError()
    return GpuDisabled()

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
      gIdx[wi] = i00; wi += 1
      gIdx[wi] = i01; wi += 1
      gIdx[wi] = i10; wi += 1
      gIdx[wi] = i10; wi += 1
      gIdx[wi] = i01; wi += 1
      gIdx[wi] = i11; wi += 1
  let terrainVbo = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_VERTEX, addr gVerts[0], uint32(gVerts.len * sizeof(float32)))
  let terrainIbo = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_INDEX, addr gIdx[0], uint32(gIdx.len * sizeof(uint16)))
  if terrainVbo == nil or terrainIbo == nil:
    echo "ERROR: failed to upload terrain mesh buffers"
    return GpuDisabled()

  var meshOk = true
  var rr = GpuRenderer(
    dev: dev,
    win: win,
    headless: headless,
    w: w,
    h: h,
    colorFmt: colorFmt,
    offColorTex: offColorTex,
    depthTex: nil,
    depthW: 0'u32,
    depthH: 0'u32,
    soilTex: soilTex,
    soilSampler: soilSampler,
    soilTransfer: soilTransfer,
    readbackBuf: readbackBuf,
    terrainPipe: terrainPipe,
    meshPipe: meshPipe,
    terrainVbo: terrainVbo,
    terrainIbo: terrainIbo,
    terrainIdxCount: uint32(gIdx.len),
    humanHull: makeHullMesh(dev, 0.36, 0.55, 0.23, 0.85, 0.95, 0.25, meshOk),
    humanTurret: makeTurretMesh(dev, 0.46, 0.67, 0.29, 0.95, 0.78, 0.18, meshOk),
    aiHull: makeHullMesh(dev, 0.16, 0.44, 0.68, 0.35, 0.85, 0.98, meshOk),
    aiTurret: makeTurretMesh(dev, 0.22, 0.56, 0.82, 0.55, 0.92, 1.0, meshOk),
    barrelMesh: makeBarrelMesh(dev, meshOk),
    activeGateMesh: makeGateMesh(dev, 0.14, 0.92, 0.46, true, meshOk),
    idleGateMesh: makeGateMesh(dev, 0.85, 0.68, 0.22, false, meshOk),
    reticleMesh: makeReticleMesh(dev, meshOk),
    shellMesh: makeShellMesh(dev, meshOk)
  )
  ensureDepthTex(rr, w, h)
  result = GpuActive(r: rr)

proc uploadSoilTexture(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer; g: SoilGrid) =
  ## Guaranteed non-nil `r.dev`, `r.soilTransfer`, `r.soilTex`, and `cmd` capability token.
  let mapped = SDL_MapGPUTransferBuffer(r.dev, r.soilTransfer, true)
  if mapped != nil:
    let dst = cast[ptr UncheckedArray[float32]](mapped)
    for i in 0 ..< GridCells:
      let o = i * 4
      dst[o + 0] = g.height[i]
      dst[o + 1] = g.baseHeight[i]
      dst[o + 2] = g.softness[i]
      dst[o + 3] = g.rutDepth[i]
    SDL_UnmapGPUTransferBuffer(r.dev, r.soilTransfer)

  let cp = SDL_BeginGPUCopyPass(cmd)
  if cp != nil:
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

proc drawGpuMesh(cmd: ptr SDL_GPUCommandBuffer; rp: ptr SDL_GPURenderPass;
                 mesh: GpuMesh; vp, model: Mat4; emissive: float32) =
  var ubo = MeshUbo(mvp: mat4Mul(vp, model), model: model, params: [emissive, 0.0'f32, 0.0'f32, 0.0'f32])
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

proc lobbyStatusText(s: NetSession): string =
  case s.phase
  of npOffline: "Offline (Local)"
  of npWaitingForPeer: "Waiting for peer (" & $(s.waitRemainingMs div 1000'i32) & "s)"
  of npConnecting: "Connecting to host (" & $(s.connRemainingMs div 1000'i32) & "s)"
  of npCountdown: "MATCH COUNTDOWN: " & $s.cdSecondsLeft
  of npActive: "ENet Rollback ACTIVE (P" & $(int(s.localPlayer) + 1) & ")"
  of npTimedOut: "Timed out: " & s.reason

proc renderScene(r: var GpuRenderer; rs: RenderState; grid: SoilGrid; focusIdx: int;
                 camMode: CamMode; orbitYawOff: float32; tuning: var HudTuning;
                 telem: var HudTelemetry; session: NetSession;
                 overYaw, overPitch, overDist: float32;
                 aimWorld: Vec3; showReticle: bool;
                 outVp: var Mat4; outShotPath: string;
                 outRgbaFile: nil ptr File = nil) =
  ## Reads ONLY the immutable interpolated `RenderState` + `grid` — cannot mutate simulation state.
  let cmd = SDL_AcquireGPUCommandBuffer(r.dev)
  if cmd == nil: return

  var targetTex: nil ptr SDL_GPUTexture = nil
  var tw = r.w
  var th = r.h
  if r.headless:
    targetTex = r.offColorTex
  else:
    let win = r.win
    if win == nil or not SDL_WaitAndAcquireGPUSwapchainTexture(cmd, win, addr targetTex, addr tw, addr th):
      discard SDL_SubmitGPUCommandBuffer(cmd)
      return
    if targetTex == nil or tw == 0 or th == 0:
      discard SDL_SubmitGPUCommandBuffer(cmd)
      return
    r.w = tw; r.h = th

  if targetTex == nil:
    discard SDL_SubmitGPUCommandBuffer(cmd)
    return

  ensureDepthTex(r, tw, th)
  uploadSoilTexture(r, cmd, grid)

  # Prepare ImGui draw data before render pass (when `-d:hud` is enabled)
  when defined(hud):
    igNewFrame(r.headless, cint(tw), cint(th))
    igSetNextWindowPos(14.0'f32, 14.0'f32)
    igSetNextWindowSize(365.0'f32, 480.0'f32)
    uiWindow("Tank3D Live Inspector (fieldPairs)"):
      var phaseLine = "Net: " & lobbyStatusText(session)
      igTextUnformatted(toCString(phaseLine))
      igSeparator()
      inspect("Tuning", tuning)
      igSeparator()
      inspect("Telemetry", telem)

    # Exhaustive Lobby / Countdown Modal driven directly by `.passive` NetSession
    case session.phase
    of npOffline, npActive:
      discard
    of npWaitingForPeer, npConnecting, npCountdown, npTimedOut:
      let mw = 480.0'f32
      let mh = 210.0'f32
      igSetNextWindowPos((float32(tw) - mw) * 0.5'f32, (float32(th) - mh) * 0.5'f32)
      igSetNextWindowSize(mw, mh)
      uiWindow("ENet Rollback Match Lobby (.passive)"):
        case session.phase
        of npWaitingForPeer:
          let sec = session.waitRemainingMs div 1000'i32
          let tenth = (session.waitRemainingMs mod 1000'i32) div 100'i32
          var h1 = "HOSTING MATCH - WAITING FOR PEER..."
          var h2 = "Timeout remaining: " & $sec & "." & $tenth & " s"
          var h3 = "Protocol: ENet UDP | 30 Hz Deterministic Memcpy Rollback"
          var h4 = "Render thread: LIVE (non-blocking .passive coroutine)"
          var h5 = "Slot P1: Olive (Host)  |  Slot P2: Cobalt (Waiting...)"
          igTextUnformatted(toCString(h1))
          igSeparator()
          igTextUnformatted(toCString(h2))
          igTextUnformatted(toCString(h3))
          igTextUnformatted(toCString(h4))
          igSeparator()
          igTextUnformatted(toCString(h5))
        of npConnecting:
          let sec = session.connRemainingMs div 1000'i32
          let tenth = (session.connRemainingMs mod 1000'i32) div 100'i32
          var h1 = "JOINING HOST - ENET HANDSHAKE..."
          var h2 = "Timeout remaining: " & $sec & "." & $tenth & " s"
          var h3 = "Render thread: LIVE (non-blocking .passive coroutine)"
          igTextUnformatted(toCString(h1))
          igSeparator()
          igTextUnformatted(toCString(h2))
          igTextUnformatted(toCString(h3))
        of npCountdown:
          var h1 = "PEER CONNECTED! MATCH STARTING IN " & $session.cdSecondsLeft & "..."
          var h2 = "ENet UDP Keepalive: ACTIVE (non-blocking 0 ms poll)"
          var h3 = "State Snapshot: 49.3 KB flat ClientWorld (1.2 us memcpy)"
          var h4 = "Slot P1: Olive (Host)  vs  Slot P2: Cobalt (Join)"
          var h5 = "Simulation paused until GO - 3D arena live underneath"
          igTextUnformatted(toCString(h1))
          igSeparator()
          igTextUnformatted(toCString(h2))
          igTextUnformatted(toCString(h3))
          igSeparator()
          igTextUnformatted(toCString(h4))
          igTextUnformatted(toCString(h5))
        of npTimedOut:
          var h1 = "LOBBY TIMED OUT"
          var h2 = "Reason: " & session.reason
          igTextUnformatted(toCString(h1))
          igSeparator()
          igTextUnformatted(toCString(h2))
        of npOffline, npActive:
          discard
    igPrepareDrawData(cmd)
  else:
    discard telem
    discard session

  var eye = default(Vec3)
  var ctr = default(Vec3)
  computeCameraPose(rs, grid, focusIdx, camMode, orbitYawOff, tuning, overYaw, overPitch, overDist, eye, ctr)

  let fovy = if camMode == camGunner: Radians(0.85'f32) else: Radians(0.78'f32)
  let proj = mat4PerspZO(fovy, float32(tw) / float32(th), 0.3'f32, 220.0'f32)
  let view = mat4LookAt(eye, ctr, v3(0.0'f32, 1.0'f32, 0.0'f32))
  let vp = mat4Mul(proj, view)
  outVp = vp

  var colorInfo = default(SDL_GPUColorTargetInfo)
  colorInfo.texture = targetTex
  colorInfo.clear_color = SDL_FColor(r: 0.08'f32, g: 0.12'f32, b: 0.18'f32, a: 1.0'f32)
  colorInfo.load_op = SDL_GPU_LOADOP_CLEAR
  colorInfo.store_op = SDL_GPU_STOREOP_STORE

  var depthInfo = default(SDL_GPUDepthStencilTargetInfo)
  depthInfo.texture = r.depthTex
  depthInfo.clear_depth = 1.0'f32
  depthInfo.load_op = SDL_GPU_LOADOP_CLEAR
  depthInfo.store_op = SDL_GPU_STOREOP_DONT_CARE
  depthInfo.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE
  depthInfo.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE

  let rp = SDL_BeginGPURenderPass(cmd, addr colorInfo, 1'u32, addr depthInfo)
  if rp != nil:
    var fUbo = FragUbo(camPos: [eye.x, eye.y, eye.z, 1.0'f32], fogCol: [0.08'f32, 0.12'f32, 0.18'f32, 1.0'f32])
    SDL_PushGPUFragmentUniformData(cmd, 0'u32, addr fUbo, uint32(sizeof(FragUbo)))

    # 1. GPU-Displaced 64x48 Deformable Soil Mesh
    SDL_BindGPUGraphicsPipeline(rp, r.terrainPipe)
    var tUbo = TerrainUbo(vp: vp, gridInfo: [float32(GridW), float32(GridD), CellSize, 0.0'f32])
    SDL_PushGPUVertexUniformData(cmd, 0'u32, addr tUbo, uint32(sizeof(TerrainUbo)))
    var soilBind = SDL_GPUTextureSamplerBinding(texture: r.soilTex, sampler: r.soilSampler)
    SDL_BindGPUVertexSamplers(rp, 0'u32, addr soilBind, 1'u32)
    var tvBind = SDL_GPUBufferBinding(buffer: r.terrainVbo, offset: 0'u32)
    SDL_BindGPUVertexBuffers(rp, 0'u32, addr tvBind, 1'u32)
    var tiBind = SDL_GPUBufferBinding(buffer: r.terrainIbo, offset: 0'u32)
    SDL_BindGPUIndexBuffer(rp, addr tiBind, SDL_GPU_INDEXELEMENTSIZE_16BIT)
    SDL_DrawGPUIndexedPrimitives(rp, r.terrainIdxCount, 1'u32, 0'u32, 0'i32, 0'u32)

    # 2. 3D Meshes (Checkpoints, Interpolated Tanks, Reticle, Interpolated HE Shells)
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

    SDL_EndGPURenderPass(rp)

  # 3. Optional Dear ImGui HUD overlay pass (load existing color, no depth target)
  when defined(hud):
    var uiColor = default(SDL_GPUColorTargetInfo)
    uiColor.texture = targetTex
    uiColor.load_op = SDL_GPU_LOADOP_LOAD
    uiColor.store_op = SDL_GPU_STOREOP_STORE
    let uiPass = SDL_BeginGPURenderPass(cmd, addr uiColor, 1'u32, nil)
    if uiPass != nil:
      igRenderDrawData(cmd, uiPass)
      SDL_EndGPURenderPass(uiPass)

  let rbBuf = r.readbackBuf
  if r.headless and rbBuf != nil and (outShotPath.len > 0 or outRgbaFile != nil):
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
      SDL_UnmapGPUTransferBuffer(r.dev, rbBuf)
  else:
    discard SDL_SubmitGPUCommandBuffer(cmd)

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

proc main() =
  var mode = cmVsAi
  var hostIp = "127.0.0.1"
  var port = 17400'u16
  var weightsPath = "assets/ppo_weights_h48.bin"
  var shaderDir = "build/shaders"
  var shotPath = ""
  var shotOnPhase = ""
  var recordPath = ""
  var cdTicksOverride = 0
  var shotSteps = 240
  var maxFrames = 0
  var initCam = camChase

  var i = 1
  while i <= paramCount():
    let arg = paramStr(i)
    if arg == "--vs-ai":
      mode = cmVsAi
    elif arg == "--spectate":
      mode = cmSpectate
    elif arg == "--host":
      mode = cmHost
      if i + 1 <= paramCount() and not paramStr(i + 1).startsWith("--"):
        i += 1
        port = uint16(safeParseInt(paramStr(i), 17400))
    elif arg == "--join":
      mode = cmJoin
      if i + 1 <= paramCount() and not paramStr(i + 1).startsWith("--"):
        i += 1
        hostIp = paramStr(i)
      if i + 1 <= paramCount() and not paramStr(i + 1).startsWith("--"):
        i += 1
        port = uint16(safeParseInt(paramStr(i), 17400))
    elif arg.startsWith("--weights:"):
      weightsPath = arg.substr(10)
    elif arg.startsWith("--shaders:"):
      shaderDir = arg.substr(10)
    elif arg.startsWith("--headless-shot:"):
      shotPath = arg.substr(16)
    elif arg.startsWith("--shot-on-phase:"):
      shotOnPhase = arg.substr(16)
    elif arg.startsWith("--record-rgba:"):
      recordPath = arg.substr(14)
    elif arg.startsWith("--cd-ticks:"):
      cdTicksOverride = safeParseInt(arg.substr(11), 0)
    elif arg.startsWith("--steps:"):
      shotSteps = safeParseInt(arg.substr(8), 240)
    elif arg.startsWith("--max-frames:"):
      maxFrames = safeParseInt(arg.substr(13), 0)
    elif arg == "--cam:overview":
      initCam = camOverview
    elif arg == "--cam:gunner":
      initCam = camGunner
    elif arg == "--cam:chase":
      initCam = camChase
    i += 1

  let headless = shotPath.len > 0 or recordPath.len > 0 or maxFrames > 0
  let localSlot = if mode == cmJoin: 1 else: 0

  let pol = loadPpoPolicy(weightsPath)
  let fallbackBot = initScriptedBot()
  if pol.loaded:
    echo "Loaded PPO policy: ", weightsPath, " (Hid=", pol.hid, ", ", pol.weights.len, " params)"
  elif mode == cmVsAi or mode == cmSpectate:
    echo "INFO: PPO weights not found at ", weightsPath, " — using ScriptedBotPolicy via Policy concept"

  # Non-blocking `.passive` ENet lobby + 3-2-1 countdown driven by 30 Hz TickScheduler
  var sched = default(TickScheduler)
  var session = NetSession(phase: npOffline)
  let cdTicksPerSec = if cdTicksOverride > 0: int32(cdTicksOverride)
                      elif recordPath.len > 0: 20'i32
                      elif headless: 3'i32
                      else: 30'i32

  if mode == cmHost or mode == cmJoin:
    if enet_initialize() != 0:
      echo "ERROR: enet_initialize failed"
      return
    if mode == cmHost:
      var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: port)
      let rawHost = enet_host_create(addr bindAddr, 2'u, 2'u, 0'u32, 0'u32)
      if rawHost == nil:
        echo "ERROR: enet_host_create failed"
        enet_deinitialize()
        return
      echo "ENet HOST listening on UDP port ", port, " — waiting for client (--join)..."
      sched.pending = delay(runHostLobby(addr sched, addr session, rawHost,
                                         timeoutMs = 15_000'i32, countdownSecs = 3'i32,
                                         ticksPerSec = cdTicksPerSec))
      stepScheduler(sched)  # Enter npWaitingForPeer immediately before first render frame
    else:
      let rawHost = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
      if rawHost == nil:
        echo "ERROR: enet_host_create failed"
        enet_deinitialize()
        return
      var dstAddr = default(ENetAddress)
      discard enet_address_set_host(addr dstAddr, toCString(hostIp))
      dstAddr.port = port
      let rawPeer = enet_host_connect(rawHost, addr dstAddr, 2'u, 0'u32)
      if rawPeer == nil:
        echo "ERROR: enet_host_connect failed"
        enet_host_destroy(rawHost)
        enet_deinitialize()
        return
      echo "ENet JOIN connecting to ", hostIp, ":", port, "..."
      sched.pending = delay(runJoinLobby(addr sched, addr session, rawHost, rawPeer,
                                         timeoutMs = 10_000'i32, countdownSecs = 3'i32,
                                         ticksPerSec = cdTicksPerSec))
      stepScheduler(sched)  # Enter npConnecting immediately before first render frame

  let wantGpu = (not headless) or (shotPath.len > 0) or (recordPath.len > 0)
  var gpuSess: GpuSession = if wantGpu: initGpuSession(shaderDir, headless) else: GpuDisabled()
  if wantGpu:
    case gpuSess
    of GpuDisabled():
      shutdownSession(session)
      return
    of GpuActive(r):
      discard r

  var vidFile: File = default(File)
  var vidOpen = false
  if recordPath.len > 0:
    if open(vidFile, recordPath, fmWrite):
      vidOpen = true
    else:
      echo "ERROR: failed to open video output: ", recordPath
      shutdownSession(session)
      shutdownGpuSession(gpuSess)
      return

  when defined(hud):
    var hud = default(HudCtx)
    case gpuSess
    of GpuDisabled():
      discard
    of GpuActive(r):
      hud = initHudCtx(r.win, r.dev, r.colorFmt, SDL_GPU_TEXTUREFORMAT_D32_FLOAT, r.w, r.h, headless)

  when defined(audio):
    var audio = initAudioEngine(headless)

  # Heap-allocate prevWorld + currWorld (value-copied each tick in ~1.2 us) + rollback ring
  let prevWorld = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  let world = cast[ptr ClientWorld](alloc0(sizeof(ClientWorld)))
  let ring = cast[ptr UncheckedArray[ClientWorld]](alloc0(sizeof(ClientWorld) * RingSize))
  let localInps = cast[ptr UncheckedArray[NetInput]](alloc0(sizeof(NetInput) * MaxFramesBuf))
  let remoteInps = cast[ptr UncheckedArray[NetInput]](alloc0(sizeof(NetInput) * MaxFramesBuf))
  let remoteKnown = cast[ptr UncheckedArray[uint8]](alloc0(MaxFramesBuf))
  initClientWorld(world[], 0'i32)
  copyWorld(prevWorld[], world[])
  copyWorld(ring[0], world[])

  var audioQ = default(AudioQueue)
  var visualErr: array[2, Vec3] = [v3(0.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 0.0'f32, 0.0'f32)]
  var tuning = HudTuning(chaseDist: 13.5'f32, orbitPitch: 0.36'f32, smoothingRate: 14.0'f32, mouseSteer: false)
  var telem = default(HudTelemetry)

  var camMode = initCam
  var orbitYawOff = 0.0'f32
  var overYaw = -1.42'f32
  var overPitch = 0.80'f32
  var overDist = 52.0'f32
  var dragging = false
  var aimWorld = v3(44.0'f32, 2.0'f32, 11.5'f32)
  var lastVp = mat4Ident()
  var lastRemote = default(NetInput)
  var rollbackCount = 0
  var maxRollbackDepth = 0

  # Fast-path headless Vulkan render / video capture (--headless-shot or --record-rgba without ENet)
  if (shotPath.len > 0 or vidOpen) and mode != cmHost and mode != cmJoin:
    tuning.chaseDist = 15.0'f32
    tuning.orbitPitch = 0.42'f32
    if vidOpen:
      # Warm up Dear ImGui frame 1 before streaming recorded frames
      let rs0 = interpolate(prevWorld[], world[], 0.0'f32, visualErr)
      case gpuSess
      of GpuDisabled(): discard
      of GpuActive(r):
        renderScene(r, rs0, world.grid, 0, camMode, -0.35'f32, tuning, telem, session,
                    overYaw, overPitch, overDist, aimWorld, true, lastVp, "")

    for s in 0 ..< shotSteps:
      let obs0 = buildObsForTank(world[], 0)
      let obs1 = buildObsForTank(world[], 1)
      let a0 = chooseAiAction(pol, fallbackBot, obs0)
      let a1 = chooseAiAction(pol, fallbackBot, obs1)
      let cp0 = int(world.gateIdx[0]) mod NumCps
      let yaw0 = Radians(float32(arctan2(float64(-(Checkpoints[cp0][1] - world.tanks[0].pos.z)), float64(Checkpoints[cp0][0] - world.tanks[0].pos.x))))
      let cp1 = int(world.gateIdx[1]) mod NumCps
      let yaw1 = Radians(float32(arctan2(float64(-(Checkpoints[cp1][1] - world.tanks[1].pos.z)), float64(Checkpoints[cp1][0] - world.tanks[1].pos.x))))
      let fire0 = if vidOpen: (s == 165 or s == 255) else: (s == shotSteps - 25)
      let fire1 = if vidOpen: (s == 210) else: false
      let inp0 = packInput(a0[0], a0[1], yaw0, fire0, false, false)
      let inp1 = packInput(a1[0], a1[1], yaw1, fire1, false, false)
      advanceBackend(world[], prevWorld[], inp0, inp1, audioQ)
      when defined(audio):
        let lFwd = rotVec(world.tanks[0].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
        drainAudioQueue(audio, audioQ, 0, world.tanks[0].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
      else:
        audioQ.len = 0

      if vidOpen:
        if camMode == camOverview:
          overYaw += 0.0026'f32
        let rs = interpolate(prevWorld[], world[], 1.0'f32, visualErr)
        telem.frame = rs.frame
        telem.rollbacks = rollbackCount
        telem.maxRollbackDepth = maxRollbackDepth
        telem.carvedTotal = rs.carvedTotal
        telem.maxRut = rs.maxRut
        telem.renderAlpha = 1.0'f32
        telem.playerPos = rs.tanks[0].pos
        telem.rivalPos = rs.tanks[1].pos
        when defined(audio):
          var hasDev = false
          getAudioStats(audio, telem.audioCannons, telem.audioImpacts, hasDev)
        aimWorld = rs.tanks[1].pos
        case gpuSess
        of GpuDisabled(): discard
        of GpuActive(r):
          renderScene(r, rs, world.grid, 0, camMode, -0.35'f32, tuning, telem, session,
                      overYaw, overPitch, overDist, aimWorld, true, lastVp, "", addr vidFile)

    let rs = interpolate(prevWorld[], world[], 0.5'f32, visualErr)
    telem.frame = rs.frame
    telem.rollbacks = rollbackCount
    telem.maxRollbackDepth = maxRollbackDepth
    telem.carvedTotal = rs.carvedTotal
    telem.maxRut = rs.maxRut
    telem.renderAlpha = 0.5'f32
    telem.playerPos = rs.tanks[0].pos
    telem.rivalPos = rs.tanks[1].pos
    when defined(audio):
      var hasDev = false
      getAudioStats(audio, telem.audioCannons, telem.audioImpacts, hasDev)
      echo "Audio stats (dedup): cannons=", telem.audioCannons, " impacts=", telem.audioImpacts, " hasDevice=", hasDev

    echo "Headless sim advanced ", shotSteps, " frames | gates=", rs.tanks[0].gateIdx, "/", rs.tanks[1].gateIdx,
         " | carved=", rs.carvedTotal, " m3 | maxRut=", rs.maxRut, " m"
    aimWorld = rs.tanks[1].pos
    if shotPath.len > 0:
      case gpuSess
      of GpuDisabled(): discard
      of GpuActive(r):
        # Frame 1 warms up Dear ImGui layout & font atlas; Frame 2 captures final composite
        renderScene(r, rs, world.grid, 0, camMode, -0.35'f32, tuning, telem, session,
                    overYaw, overPitch, overDist, aimWorld, true, lastVp, "")
        renderScene(r, rs, world.grid, 0, camMode, -0.35'f32, tuning, telem, session,
                    overYaw, overPitch, overDist, aimWorld, true, lastVp, shotPath)
    if vidOpen:
      vidFile.close()
      echo "Recorded ", shotSteps, " RGBA8 frames (1280x720) -> ", recordPath
    echo "WorldState FNV-1a64 = ", stateHash(world[])
    when defined(hud):
      `=destroy`(hud)
      `=wasMoved`(hud)
    shutdownGpuSession(gpuSess)
    dealloc(remoteKnown); dealloc(remoteInps); dealloc(localInps); dealloc(ring); dealloc(world); dealloc(prevWorld)
    return

  # Interactive (or --max-frames ENet rollback) 30 Hz sim + unlocked render interpolation loop
  if vidOpen:
    let rs0 = interpolate(prevWorld[], world[], 0.0'f32, visualErr)
    case gpuSess
    of GpuDisabled(): discard
    of GpuActive(r):
      renderScene(r, rs0, world.grid, localSlot, camMode, -0.35'f32, tuning, telem, session,
                  overYaw, overPitch, overDist, aimWorld, false, lastVp, "")

  var running = true
  var pendingFire = false
  var pendingUnflip = false
  var lastTickMs = if not headless: SDL_GetTicks() else: 0'u64
  var accumMs = 0.0
  var lastTitleMs = 0'u64

  while running:
    var renderDtSec = 1.0'f32 / 60.0'f32
    if not headless:
      var ev = default(SDL_Event)
      while SDL_PollEvent(addr ev):
        when defined(hud):
          igProcessSdlEvent(addr ev)
        if ev.`type` == SDL_EVENT_QUIT:
          running = false
        elif ev.`type` == SDL_EVENT_KEY_DOWN:
          var uiKb = false
          when defined(hud): uiKb = igWantCaptureKeyboard()
          if not uiKb:
            let ke = cast[ptr SDL_KeyboardEvent](addr ev)
            if not ke.repeat:
              if ke.scancode == SDL_SCANCODE_ESCAPE: running = false
              elif ke.scancode == SDL_SCANCODE_C:
                camMode = if camMode == camChase: camGunner elif camMode == camGunner: camOverview else: camChase
                orbitYawOff = 0.0'f32
              elif ke.scancode == SDL_SCANCODE_M: tuning.mouseSteer = not tuning.mouseSteer
              elif ke.scancode == SDL_SCANCODE_F: pendingUnflip = true
              elif ke.scancode == SDL_SCANCODE_R and (mode == cmVsAi or mode == cmSpectate):
                initClientWorld(world[], 0'i32)
                copyWorld(prevWorld[], world[])
                visualErr = [v3(0.0'f32, 0.0'f32, 0.0'f32), v3(0.0'f32, 0.0'f32, 0.0'f32)]
        elif ev.`type` == SDL_EVENT_MOUSE_BUTTON_DOWN:
          var uiMouse = false
          when defined(hud): uiMouse = igWantCaptureMouse()
          if not uiMouse:
            let mb = cast[ptr SDL_MouseButtonEvent](addr ev)
            if mb.button == SDL_BUTTON_RIGHT or mb.button == SDL_BUTTON_MIDDLE or camMode == camOverview:
              dragging = true
            elif mb.button == SDL_BUTTON_LEFT:
              pendingFire = true
        elif ev.`type` == SDL_EVENT_MOUSE_BUTTON_UP:
          let mb = cast[ptr SDL_MouseButtonEvent](addr ev)
          if mb.button == SDL_BUTTON_RIGHT or mb.button == SDL_BUTTON_MIDDLE or camMode == camOverview:
            dragging = false
        elif ev.`type` == SDL_EVENT_MOUSE_MOTION:
          let mm = cast[ptr SDL_MouseMotionEvent](addr ev)
          if dragging:
            if camMode == camOverview:
              overYaw += mm.xrel * 0.008'f32
              overPitch = clampF(overPitch + mm.yrel * 0.006'f32, 0.20'f32, 1.38'f32)
            else:
              orbitYawOff -= mm.xrel * 0.007'f32
              tuning.orbitPitch = clampF(tuning.orbitPitch + mm.yrel * 0.005'f32, 0.14'f32, 1.15'f32)
          else:
            case gpuSess
            of GpuDisabled(): discard
            of GpuActive(r):
              if r.w > 0 and r.h > 0:
                let ndcX = (mm.x / float32(r.w)) * 2.0'f32 - 1.0'f32
                let ndcY = 1.0'f32 - (mm.y / float32(r.h)) * 2.0'f32
                discard raycastSoil(world.grid, lastVp, ndcX, ndcY, aimWorld)
        elif ev.`type` == SDL_EVENT_MOUSE_WHEEL:
          var uiMouse = false
          when defined(hud): uiMouse = igWantCaptureMouse()
          if not uiMouse:
            let mw = cast[ptr SDL_MouseWheelEvent](addr ev)
            if camMode == camOverview:
              overDist = clampF(overDist - mw.y * 2.5'f32, 24.0'f32, 92.0'f32)
            else:
              tuning.chaseDist = clampF(tuning.chaseDist - mw.y * 1.0'f32, 7.5'f32, 28.0'f32)

    # Advance 30 Hz fixed-timestep scheduler + simulation
    var ticksToRun = 0
    if headless:
      ticksToRun = 1
      SDL_Delay(2'u32)
    else:
      let nowMs = SDL_GetTicks()
      let dtMs = min(float64(nowMs - lastTickMs), 100.0)
      renderDtSec = float32(dtMs * 0.001)
      accumMs += dtMs
      lastTickMs = nowMs
      while accumMs >= 33.3333:
        ticksToRun += 1
        accumMs -= 33.3333

    for _ in 0 ..< ticksToRun:
      # Advance the non-blocking `.passive` lobby / countdown coroutine by 1 tick
      stepScheduler(sched)

      # Exhaustive dispatch on NetSession phase: rollback/net I/O only in npActive!
      case session.phase
      of npWaitingForPeer, npConnecting, npCountdown:
        # Sim stays paused; SDL3 + Vulkan + ImGui keep rendering live lobby at full Hz
        let wantShot =
          (shotPath.len > 0) and
          ((shotOnPhase == "waiting" and session.phase == npWaitingForPeer) or
           (shotOnPhase == "countdown" and session.phase == npCountdown))
        if wantShot:
          let rs = interpolate(prevWorld[], world[], 0.0'f32, visualErr)
          telem.frame = rs.frame
          telem.carvedTotal = rs.carvedTotal
          telem.maxRut = rs.maxRut
          telem.playerPos = rs.tanks[localSlot].pos
          telem.rivalPos = rs.tanks[1 - localSlot].pos
          case gpuSess
          of GpuDisabled(): discard
          of GpuActive(r):
            renderScene(r, rs, world.grid, localSlot, camMode, -0.35'f32, tuning, telem, session,
                        overYaw, overPitch, overDist, aimWorld, false, lastVp, "")
            renderScene(r, rs, world.grid, localSlot, camMode, -0.35'f32, tuning, telem, session,
                        overYaw, overPitch, overDist, aimWorld, false, lastVp, shotPath)
          shotOnPhase = ""
          shotPath = ""
          if maxFrames == 0:
            running = false
            break
      of npTimedOut:
        echo "ERROR: ", session.reason
        running = false
        break
      of npOffline, npActive:
        if session.phase == npActive:
          # Pump incoming ENet packets & run headless memcpy rollback
          var ev = default(ENetEvent)
          var earliestMispred = int32(1_000_000)
          while enet_host_service(session.host, addr ev, 0'u32) > 0:
            if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
              let pkt = ev.packet
              if pkt != nil:
                let pData = pkt.data
                if pData != nil and int(pkt.dataLength) == sizeof(InputPacket):
                  var ipkt = default(InputPacket)
                  discard cMemcpy(addr ipkt, pData, csize_t(sizeof(InputPacket)))
                  let cnt = min(int(ipkt.count), MaxHistory)
                  for k in 0 ..< cnt:
                    let f = int(ipkt.latestFrame) - k
                    if f >= 0 and f < MaxFramesBuf:
                      let rInp = ipkt.hist[k]
                      if remoteKnown[f] == 0'u8:
                        if f < int(world.frame) and not inputsEqual(remoteInps[f], rInp):
                          if int32(f) < earliestMispred:
                            earliestMispred = int32(f)
                        remoteInps[f] = rInp
                        remoteKnown[f] = 1'u8
                        if f >= int(world.frame) - 1:
                          lastRemote = rInp
                enet_packet_destroy(pkt)
            elif ev.`type` == ENET_EVENT_TYPE_DISCONNECT:
              echo "ENet peer disconnected."
              running = false

          if earliestMispred < world.frame:
            let oldVis = [world.tanks[0].pos + visualErr[0], world.tanks[1].pos + visualErr[1]]
            if rollbackAndResim(world[], ring, localInps, remoteInps, int(session.localPlayer),
                                earliestMispred, audioQ, rollbackCount, maxRollbackDepth):
              captureRollbackVisualError(oldVis, world[], visualErr)
              copyWorld(prevWorld[], world[])

        let f = int(world.frame)
        if maxFrames > 0 and f >= maxFrames:
          running = false
          break
        if f >= MaxFramesBuf:
          running = false
          break

        let curSlot = if session.phase == npActive: int(session.localPlayer) else: localSlot
        var lInp = default(NetInput)
        if mode == cmSpectate:
          let obs0 = buildObsForTank(world[], 0)
          let a0 = chooseAiAction(pol, fallbackBot, obs0)
          lInp = packInput(a0[0], a0[1], Radians(0.0'f32), false, false, false)
        elif headless:
          let obsL = buildObsForTank(world[], curSlot)
          let aL = chooseAiAction(pol, fallbackBot, obsL)
          lInp = packInput(aL[0], aL[1], Radians(float32(f) * 0.02'f32), (f == 60 and curSlot == 0), false, false)
        else:
          let ks = SDL_GetKeyboardState(nil)
          var thr = 0.0'f32
          var str = 0.0'f32
          if ks[SDL_SCANCODE_W] or ks[SDL_SCANCODE_UP]: thr += 1.0'f32
          if ks[SDL_SCANCODE_S] or ks[SDL_SCANCODE_DOWN]: thr -= 1.0'f32
          if ks[SDL_SCANCODE_D] or ks[SDL_SCANCODE_RIGHT]: str += 1.0'f32
          if ks[SDL_SCANCODE_A] or ks[SDL_SCANCODE_LEFT]: str -= 1.0'f32
          let braking = ks[SDL_SCANCODE_SPACE]
          let boost = ks[SDL_SCANCODE_LSHIFT] or ks[SDL_SCANCODE_RSHIFT]
          let aimYaw = Radians(float32(arctan2(float64(-(aimWorld.z - world.tanks[curSlot].pos.z)),
                                               float64(aimWorld.x - world.tanks[curSlot].pos.x))))
          if tuning.mouseSteer and str == 0.0'f32 and thr > 0.0'f32:
            let fwd = rotVec(world.tanks[curSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
            let hy = Radians(float32(arctan2(float64(-fwd.z), float64(fwd.x))))
            str = clampF(-toF32(angleDiff(aimYaw, hy)) * 1.4'f32, -1.0'f32, 1.0'f32)
          var lc = 0.0'f32
          var rc = 0.0'f32
          if not braking:
            if thr == 0.0'f32 and str != 0.0'f32:
              lc = str * 0.88'f32; rc = -str * 0.88'f32
            elif thr > 0.0'f32:
              lc = clampF(thr + str * 0.95'f32, -1.0'f32, 1.0'f32)
              rc = clampF(thr - str * 0.95'f32, -1.0'f32, 1.0'f32)
            elif thr < 0.0'f32:
              lc = clampF(thr - str * 0.95'f32, -1.0'f32, 1.0'f32)
              rc = clampF(thr + str * 0.95'f32, -1.0'f32, 1.0'f32)
          lInp = packInput(lc, rc, aimYaw, pendingFire, pendingUnflip, boost)
          pendingFire = false
          pendingUnflip = false

        localInps[f] = lInp
        copyWorld(ring[f and RingMask], world[])

        var rInp = default(NetInput)
        if session.phase == npActive:
          var pktData = default(InputPacket)
          pktData.latestFrame = int32(f)
          var cnt = 0
          for k in 0 ..< MaxHistory:
            let hf = f - k
            if hf < 0: break
            pktData.hist[k] = localInps[hf]
            cnt += 1
          pktData.count = uint8(cnt)
          let ep = enet_packet_create(addr pktData, uint(sizeof(InputPacket)), 0'u32)
          if ep != nil:
            discard enet_peer_send(session.peer, 0'u8, ep)
          enet_host_flush(session.host)

          if remoteKnown[f] != 0'u8:
            rInp = remoteInps[f]
          else:
            rInp = lastRemote
            remoteInps[f] = rInp
        else:
          let obs1 = buildObsForTank(world[], 1)
          let a1 = chooseAiAction(pol, fallbackBot, obs1)
          let cp1 = int(world.gateIdx[1]) mod NumCps
          let y1 = Radians(float32(arctan2(float64(-(Checkpoints[cp1][1] - world.tanks[1].pos.z)),
                                           float64(Checkpoints[cp1][0] - world.tanks[1].pos.x))))
          rInp = packInput(a1[0], a1[1], y1, false, false, false)

        let i0 = if curSlot == 0: lInp else: rInp
        let i1 = if curSlot == 1: lInp else: rInp
        advanceBackend(world[], prevWorld[], i0, i1, audioQ)

    if not headless:
      case gpuSess
      of GpuDisabled():
        audioQ.len = 0
      of GpuActive(r):
        decayVisualError(visualErr, tuning.smoothingRate, renderDtSec)
        let alpha = clampF(float32(accumMs / 33.3333), 0.0'f32, 1.0'f32)
        let rs = interpolate(prevWorld[], world[], alpha, visualErr)

        when defined(audio):
          var camEye = default(Vec3)
          var camCtr = default(Vec3)
          computeCameraPose(rs, world.grid, localSlot, camMode, orbitYawOff, tuning,
                            overYaw, overPitch, overDist, camEye, camCtr)
          let camFwd = v3(camCtr.x - camEye.x, camCtr.y - camEye.y, camCtr.z - camEye.z)
          drainAudioQueue(audio, audioQ, localSlot, camEye, camFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
        else:
          audioQ.len = 0

        telem.frame = rs.frame
        telem.rollbacks = rollbackCount
        telem.maxRollbackDepth = maxRollbackDepth
        telem.carvedTotal = rs.carvedTotal
        telem.maxRut = rs.maxRut
        telem.renderAlpha = alpha
        telem.playerPos = rs.tanks[localSlot].pos
        telem.rivalPos = rs.tanks[1 - localSlot].pos
        when defined(audio):
          var hasDev = false
          getAudioStats(audio, telem.audioCannons, telem.audioImpacts, hasDev)

        renderScene(r, rs, world.grid, localSlot, camMode, orbitYawOff, tuning, telem, session,
                    overYaw, overPitch, overDist, aimWorld, mode != cmSpectate, lastVp, "")

        let nowMs = SDL_GetTicks()
        if nowMs - lastTitleMs >= 160'u64:
          lastTitleMs = nowMs
          let tk = world.tanks[localSlot]
          let spd = int(sqrt(float64(tk.vel.x*tk.vel.x + tk.vel.z*tk.vel.z)) * 10.0)
          let lap = min(NumLaps, int(world.gateIdx[localSlot]) div NumCps + 1)
          var title = "Tank3D [" & lobbyStatusText(session) & "] | L" & $lap & " G" &
                      $world.gateIdx[localSlot] & "/" & $TotalGates & " | " &
                      $(spd div 10) & "." & $(spd mod 10) & " m/s | rut " &
                      $(int(world.maxRut * 100.0)) & "cm | RB " & $rollbackCount & " (max " & $maxRollbackDepth & "f)"
          let win = r.win
          if win != nil:
            discard SDL_SetWindowTitle(win, toCString(title))
    else:
      when defined(audio):
        let lFwd = rotVec(world.tanks[localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
        drainAudioQueue(audio, audioQ, localSlot, world.tanks[localSlot].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
      else:
        audioQ.len = 0

      if vidOpen:
        if camMode == camOverview:
          overYaw += 0.0022'f32
        decayVisualError(visualErr, tuning.smoothingRate, 1.0'f32 / 30.0'f32)
        let rs = interpolate(prevWorld[], world[], 1.0'f32, visualErr)
        telem.frame = rs.frame
        telem.rollbacks = rollbackCount
        telem.maxRollbackDepth = maxRollbackDepth
        telem.carvedTotal = rs.carvedTotal
        telem.maxRut = rs.maxRut
        telem.renderAlpha = 1.0'f32
        telem.playerPos = rs.tanks[localSlot].pos
        telem.rivalPos = rs.tanks[1 - localSlot].pos
        when defined(audio):
          var hasDev = false
          getAudioStats(audio, telem.audioCannons, telem.audioImpacts, hasDev)
        aimWorld = rs.tanks[1 - localSlot].pos
        case gpuSess
        of GpuDisabled(): discard
        of GpuActive(r):
          renderScene(r, rs, world.grid, localSlot, camMode, -0.35'f32, tuning, telem, session,
                      overYaw, overPitch, overDist, aimWorld, false, lastVp, "", addr vidFile)

  # Settle final delayed ENet packets in --max-frames CI mode (only when npActive)
  if maxFrames > 0 and session.phase == npActive:
    for _ in 0 ..< 40:
      var ev = default(ENetEvent)
      var earliestMispred = int32(1_000_000)
      while enet_host_service(session.host, addr ev, 5'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
          let pkt = ev.packet
          if pkt != nil:
            let pData = pkt.data
            if pData != nil and int(pkt.dataLength) == sizeof(InputPacket):
              var ipkt = default(InputPacket)
              discard cMemcpy(addr ipkt, pData, csize_t(sizeof(InputPacket)))
              let cnt = min(int(ipkt.count), MaxHistory)
              for k in 0 ..< cnt:
                let f = int(ipkt.latestFrame) - k
                if f >= 0 and f < int(world.frame):
                  let rInp = ipkt.hist[k]
                  if remoteKnown[f] == 0'u8 or not inputsEqual(remoteInps[f], rInp):
                    if int32(f) < earliestMispred: earliestMispred = int32(f)
                    remoteInps[f] = rInp
                    remoteKnown[f] = 1'u8
            enet_packet_destroy(pkt)
      discard rollbackAndResim(world[], ring, localInps, remoteInps, int(session.localPlayer),
                               earliestMispred, audioQ, rollbackCount, maxRollbackDepth)
    when defined(audio):
      let lFwd = rotVec(world.tanks[localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
      drainAudioQueue(audio, audioQ, localSlot, world.tanks[localSlot].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
    else:
      audioQ.len = 0

    if shotPath.len > 0:
      case gpuSess
      of GpuDisabled(): discard
      of GpuActive(r):
        let rs = interpolate(prevWorld[], world[], 1.0'f32, visualErr)
        renderScene(r, rs, world.grid, localSlot, camMode, -0.35'f32, tuning, telem, session,
                    overYaw, overPitch, overDist, aimWorld, false, lastVp, shotPath)

  if vidOpen:
    vidFile.close()

  var audioStr = ""
  when defined(audio):
    var ac, ai = 0'u32
    var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    audioStr = " | audio(cannons=" & $ac & ",impacts=" & $ai & ")"

  echo "DONE | frame=", world.frame, " | gates=", world.gateIdx[0], "/", world.gateIdx[1],
       " | carved=", world.carvedTotal, " | maxRut=", world.maxRut,
       " | rollbacks=", rollbackCount, " (maxDepth=", maxRollbackDepth, ")",
       audioStr, " | FNV1a64=", stateHash(world[])

  shutdownSession(session)

  when defined(hud):
    `=destroy`(hud)
    `=wasMoved`(hud)

  shutdownGpuSession(gpuSess)
  dealloc(remoteKnown); dealloc(remoteInps); dealloc(localInps); dealloc(ring); dealloc(world); dealloc(prevWorld)

main()
