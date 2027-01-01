# Native Linux SDL3 + SDL_gpu (Vulkan SPIR-V) 3D Tank Client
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

{.feature: "lenientnils".}
{.passC: "-ffp-contract=off".}

import std / [syncio, math, cmdline, strutils]
import tank3d_core
import client_sim
import ppo_policy
import enet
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

  GpuMesh = object
    vbo: ptr SDL_GPUBuffer
    vertCount: uint32

  GpuRenderer = object
    dev: ptr SDL_GPUDevice
    win: ptr SDL_Window
    headless: bool
    w, h: uint32
    colorFmt: cint
    offColorTex: ptr SDL_GPUTexture
    depthTex: ptr SDL_GPUTexture
    depthW, depthH: uint32
    soilTex: ptr SDL_GPUTexture
    soilSampler: ptr SDL_GPUSampler
    soilTransfer: ptr SDL_GPUTransferBuffer
    readbackBuf: ptr SDL_GPUTransferBuffer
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

# --- Matrix math (column-major, SDL_gpu / Vulkan [0..1] depth, +Y up) ------

func mat4Ident(): Mat4 =
  result = default(Mat4)
  result[0] = 1.0'f32; result[5] = 1.0'f32; result[10] = 1.0'f32; result[15] = 1.0'f32

func mat4PerspZO(fovy, asp, nearZ, farZ: float32): Mat4 =
  result = default(Mat4)
  let f = float32(1.0 / tan(float64(fovy) * 0.5))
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

func mat4RotY(rad: float32): Mat4 =
  result = mat4Ident()
  let c = float32(cos(float64(rad)))
  let s = float32(sin(float64(rad)))
  result[0] = c; result[2] = -s
  result[8] = s; result[10] = c

func mat4RotZ(rad: float32): Mat4 =
  result = mat4Ident()
  let c = float32(cos(float64(rad)))
  let s = float32(sin(float64(rad)))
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

proc uploadBuffer(dev: ptr SDL_GPUDevice; usage: uint32; data: pointer; sizeBytes: uint32): ptr SDL_GPUBuffer =
  var bInfo = default(SDL_GPUBufferCreateInfo)
  bInfo.usage = usage
  bInfo.size = sizeBytes
  result = SDL_CreateGPUBuffer(dev, addr bInfo)

  var tInfo = default(SDL_GPUTransferBufferCreateInfo)
  tInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD
  tInfo.size = sizeBytes
  let tbuf = SDL_CreateGPUTransferBuffer(dev, addr tInfo)
  let mapped = SDL_MapGPUTransferBuffer(dev, tbuf, false)
  discard cMemcpy(mapped, data, csize_t(sizeBytes))
  SDL_UnmapGPUTransferBuffer(dev, tbuf)

  let cmd = SDL_AcquireGPUCommandBuffer(dev)
  let cp = SDL_BeginGPUCopyPass(cmd)
  var src = SDL_GPUTransferBufferLocation(transfer_buffer: tbuf, offset: 0'u32)
  var dst = SDL_GPUBufferRegion(buffer: result, offset: 0'u32, size: sizeBytes)
  SDL_UploadToGPUBuffer(cp, addr src, addr dst, false)
  SDL_EndGPUCopyPass(cp)
  discard SDL_SubmitGPUCommandBuffer(cmd)
  SDL_ReleaseGPUTransferBuffer(dev, tbuf)

proc createGpuMesh(dev: ptr SDL_GPUDevice; verts: var seq[float32]): GpuMesh =
  result = default(GpuMesh)
  let byteLen = uint32(verts.len * sizeof(float32))
  result.vbo = uploadBuffer(dev, SDL_GPU_BUFFERUSAGE_VERTEX, addr verts[0], byteLen)
  result.vertCount = uint32(verts.len div 9)

proc makeHullMesh(dev: ptr SDL_GPUDevice; hr, hg, hb, sr, sg, sb: float32): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, -0.58, -1.35, 2.08, 0.42, 0.34, 0.14, 0.15, 0.17)
  appendBox(v, 0.0, -0.58,  1.35, 2.08, 0.42, 0.34, 0.14, 0.15, 0.17)
  appendBox(v, 0.0,  0.04,  0.00, 2.15, 0.40, 1.12, hr, hg, hb)
  appendBox(v, 1.25, 0.46,  0.00, 0.72, 0.05, 0.36, sr, sg, sb)
  appendBox(v, 2.14, 0.16, -0.72, 0.08, 0.10, 0.16, 1.0, 0.94, 0.65)
  appendBox(v, 2.14, 0.16,  0.72, 0.08, 0.10, 0.16, 1.0, 0.94, 0.65)
  appendBox(v,-1.35, 0.46,  0.00, 0.55, 0.05, 0.72, 0.18, 0.20, 0.22)
  result = createGpuMesh(dev, v)

proc makeTurretMesh(dev: ptr SDL_GPUDevice; tr, tg, tb, ar, ag, ab: float32): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, -0.15, 0.0, 0.0, 0.98, 0.32, 0.78, tr, tg, tb)
  appendBox(v, -0.35, 0.36, -0.22, 0.26, 0.09, 0.26, ar, ag, ab)
  result = createGpuMesh(dev, v)

proc makeBarrelMesh(dev: ptr SDL_GPUDevice): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 1.55, 0.02, 0.0, 1.25, 0.10, 0.10, 0.22, 0.26, 0.28)
  appendBox(v, 2.75, 0.02, 0.0, 0.18, 0.14, 0.14, 0.14, 0.16, 0.18)
  result = createGpuMesh(dev, v)

proc makeGateMesh(dev: ptr SDL_GPUDevice; r, g, b: float32; active: bool): GpuMesh =
  var v: seq[float32] = @[]
  let h = if active: 3.2'f32 else: 1.7'f32
  let w = if active: 3.4'f32 else: 2.2'f32
  appendBox(v, 0.0, h, -w, 0.20, h, 0.20, r, g, b)
  appendBox(v, 0.0, h,  w, 0.20, h, 0.20, r, g, b)
  if active:
    appendBox(v, 0.0, h * 2.0'f32 - 0.35'f32, 0.0, 0.16, 0.35, w + 0.2'f32, r, g, b)
  result = createGpuMesh(dev, v)

proc makeReticleMesh(dev: ptr SDL_GPUDevice): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, 0.18,  1.0, 1.0, 0.05, 0.12, 1.0, 0.80, 0.18)
  appendBox(v, 0.0, 0.18, -1.0, 1.0, 0.05, 0.12, 1.0, 0.80, 0.18)
  appendBox(v, 1.0, 0.18,  0.0, 0.12, 0.05, 1.0, 1.0, 0.80, 0.18)
  appendBox(v,-1.0, 0.18,  0.0, 0.12, 0.05, 1.0, 1.0, 0.80, 0.18)
  appendBox(v, 0.0, 0.18,  0.0, 0.18, 0.06, 0.18, 1.0, 0.45, 0.15)
  result = createGpuMesh(dev, v)

proc makeShellMesh(dev: ptr SDL_GPUDevice): GpuMesh =
  var v: seq[float32] = @[]
  appendBox(v, 0.0, 0.0, 0.0, 0.42, 0.20, 0.20, 1.0, 0.82, 0.25)
  result = createGpuMesh(dev, v)

proc loadSpirvShader(dev: ptr SDL_GPUDevice; path: string; stage: cint;
                     numSamplers, numUniforms: uint32): ptr SDL_GPUShader =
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
  if r.depthTex != nil and r.depthW == w and r.depthH == h:
    return
  if r.depthTex != nil:
    SDL_ReleaseGPUTexture(r.dev, r.depthTex)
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

proc initGpuRenderer(r: var GpuRenderer; shaderDir: string; headless: bool): bool =
  zeroObj(r)
  r.headless = headless
  r.w = uint32(WinWInit)
  r.h = uint32(WinHInit)

  if not SDL_Init(SDL_INIT_VIDEO):
    echo "ERROR: SDL_Init failed: ", SDL_GetError()
    return false

  if not headless:
    r.win = SDL_CreateWindow("Tank3D (SDL3 + Vulkan SDL_gpu)", cint(WinWInit), cint(WinHInit), SDL_WINDOW_RESIZABLE)
    if r.win == nil:
      echo "ERROR: SDL_CreateWindow failed: ", SDL_GetError()
      return false

  r.dev = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, "vulkan")
  if r.dev == nil:
    echo "ERROR: SDL_CreateGPUDevice(vulkan) failed: ", SDL_GetError()
    return false
  echo "SDL_gpu driver: ", SDL_GetGPUDeviceDriver(r.dev)

  if headless:
    r.colorFmt = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM
    var cInfo = default(SDL_GPUTextureCreateInfo)
    cInfo.`type` = SDL_GPU_TEXTURETYPE_2D
    cInfo.format = r.colorFmt
    cInfo.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET
    cInfo.width = r.w
    cInfo.height = r.h
    cInfo.layer_count_or_depth = 1'u32
    cInfo.num_levels = 1'u32
    cInfo.sample_count = SDL_GPU_SAMPLECOUNT_1
    r.offColorTex = SDL_CreateGPUTexture(r.dev, addr cInfo)

    var rbInfo = default(SDL_GPUTransferBufferCreateInfo)
    rbInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD
    rbInfo.size = r.w * r.h * 4'u32
    r.readbackBuf = SDL_CreateGPUTransferBuffer(r.dev, addr rbInfo)
  else:
    if not SDL_ClaimWindowForGPUDevice(r.dev, r.win):
      echo "ERROR: SDL_ClaimWindowForGPUDevice failed: ", SDL_GetError()
      return false
    r.colorFmt = SDL_GetGPUSwapchainTextureFormat(r.dev, r.win)

  ensureDepthTex(r, r.w, r.h)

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
  r.soilTex = SDL_CreateGPUTexture(r.dev, addr sInfo)

  var smpInfo = default(SDL_GPUSamplerCreateInfo)
  smpInfo.min_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mag_filter = SDL_GPU_FILTER_LINEAR
  smpInfo.mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST
  smpInfo.address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  smpInfo.address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE
  r.soilSampler = SDL_CreateGPUSampler(r.dev, addr smpInfo)

  var stInfo = default(SDL_GPUTransferBufferCreateInfo)
  stInfo.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD
  stInfo.size = uint32(GridCells * 4 * sizeof(float32))
  r.soilTransfer = SDL_CreateGPUTransferBuffer(r.dev, addr stInfo)

  let tVert = loadSpirvShader(r.dev, shaderDir & "/terrain.vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 1'u32, 1'u32)
  let tFrag = loadSpirvShader(r.dev, shaderDir & "/terrain.frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 0'u32, 1'u32)
  let mVert = loadSpirvShader(r.dev, shaderDir & "/mesh.vert.spv", SDL_GPU_SHADERSTAGE_VERTEX, 0'u32, 1'u32)
  let mFrag = loadSpirvShader(r.dev, shaderDir & "/mesh.frag.spv", SDL_GPU_SHADERSTAGE_FRAGMENT, 0'u32, 1'u32)
  if tVert == nil or tFrag == nil or mVert == nil or mFrag == nil:
    return false

  var colorDesc = default(SDL_GPUColorTargetDescription)
  colorDesc.format = r.colorFmt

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
  r.terrainPipe = SDL_CreateGPUGraphicsPipeline(r.dev, addr tPipeInfo)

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
  r.meshPipe = SDL_CreateGPUGraphicsPipeline(r.dev, addr mPipeInfo)

  SDL_ReleaseGPUShader(r.dev, tVert)
  SDL_ReleaseGPUShader(r.dev, tFrag)
  SDL_ReleaseGPUShader(r.dev, mVert)
  SDL_ReleaseGPUShader(r.dev, mFrag)
  if r.terrainPipe == nil or r.meshPipe == nil:
    echo "ERROR: SDL_CreateGPUGraphicsPipeline failed: ", SDL_GetError()
    return false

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
  r.terrainVbo = uploadBuffer(r.dev, SDL_GPU_BUFFERUSAGE_VERTEX, addr gVerts[0], uint32(gVerts.len * sizeof(float32)))
  r.terrainIbo = uploadBuffer(r.dev, SDL_GPU_BUFFERUSAGE_INDEX, addr gIdx[0], uint32(gIdx.len * sizeof(uint16)))
  r.terrainIdxCount = uint32(gIdx.len)

  r.humanHull = makeHullMesh(r.dev, 0.36, 0.55, 0.23, 0.85, 0.95, 0.25)
  r.humanTurret = makeTurretMesh(r.dev, 0.46, 0.67, 0.29, 0.95, 0.78, 0.18)
  r.aiHull = makeHullMesh(r.dev, 0.16, 0.44, 0.68, 0.35, 0.85, 0.98)
  r.aiTurret = makeTurretMesh(r.dev, 0.22, 0.56, 0.82, 0.55, 0.92, 1.0)
  r.barrelMesh = makeBarrelMesh(r.dev)
  r.activeGateMesh = makeGateMesh(r.dev, 0.14, 0.92, 0.46, true)
  r.idleGateMesh = makeGateMesh(r.dev, 0.85, 0.68, 0.22, false)
  r.reticleMesh = makeReticleMesh(r.dev)
  r.shellMesh = makeShellMesh(r.dev)
  result = true

proc uploadSoilTexture(r: GpuRenderer; cmd: ptr SDL_GPUCommandBuffer; g: SoilGrid) =
  ## Requires the `cmd` capability token acquired only after sim/rollback settles.
  let dst = cast[ptr UncheckedArray[float32]](SDL_MapGPUTransferBuffer(r.dev, r.soilTransfer, true))
  for i in 0 ..< GridCells:
    let o = i * 4
    dst[o + 0] = g.height[i]
    dst[o + 1] = g.baseHeight[i]
    dst[o + 2] = g.softness[i]
    dst[o + 3] = g.rutDepth[i]
  SDL_UnmapGPUTransferBuffer(r.dev, r.soilTransfer)

  let cp = SDL_BeginGPUCopyPass(cmd)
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
    let ty = focusTk.turretYaw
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

proc renderScene(r: var GpuRenderer; rs: RenderState; grid: SoilGrid; focusIdx: int;
                 camMode: CamMode; orbitYawOff: float32; tuning: var HudTuning;
                 telem: var HudTelemetry;
                 overYaw, overPitch, overDist: float32;
                 aimWorld: Vec3; showReticle: bool;
                 outVp: var Mat4; outShotPath: string) =
  ## Reads ONLY the immutable interpolated `RenderState` + `grid` — cannot mutate simulation state.
  let cmd = SDL_AcquireGPUCommandBuffer(r.dev)
  if cmd == nil: return

  var targetTex: ptr SDL_GPUTexture = nil
  var tw = r.w
  var th = r.h
  if r.headless:
    targetTex = r.offColorTex
  else:
    if not SDL_WaitAndAcquireGPUSwapchainTexture(cmd, r.win, addr targetTex, addr tw, addr th):
      discard SDL_SubmitGPUCommandBuffer(cmd)
      return
    if targetTex == nil or tw == 0 or th == 0:
      discard SDL_SubmitGPUCommandBuffer(cmd)
      return
    r.w = tw; r.h = th

  ensureDepthTex(r, tw, th)
  uploadSoilTexture(r, cmd, grid)

  # Prepare ImGui draw data before render pass (when `-d:hud` is enabled)
  when defined(hud):
    igNewFrame(r.headless, cint(tw), cint(th))
    igSetNextWindowPos(14.0'f32, 14.0'f32)
    igSetNextWindowSize(365.0'f32, 460.0'f32)
    uiWindow("Tank3D Live Inspector (fieldPairs)"):
      inspect("Tuning", tuning)
      igSeparator()
      inspect("Telemetry", telem)
    igPrepareDrawData(cmd)
  else:
    discard telem

  var eye = default(Vec3)
  var ctr = default(Vec3)
  computeCameraPose(rs, grid, focusIdx, camMode, orbitYawOff, tuning, overYaw, overPitch, overDist, eye, ctr)

  let fovy = if camMode == camGunner: 0.85'f32 else: 0.78'f32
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
    let tangYaw = float32(arctan2(float64(-(nz - gz)), float64(nx - gx)))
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
      let sy = float32(arctan2(float64(-rs.shells[sIdx].vel.z), float64(rs.shells[sIdx].vel.x)))
      drawGpuMesh(cmd, rp, r.shellMesh, vp, mat4Mul(mat4Translate(sp.x, sp.y, sp.z), mat4RotY(sy)), 1.0'f32)

  SDL_EndGPURenderPass(rp)

  # 3. Optional Dear ImGui HUD overlay pass (load existing color, no depth target)
  when defined(hud):
    var uiColor = default(SDL_GPUColorTargetInfo)
    uiColor.texture = targetTex
    uiColor.load_op = SDL_GPU_LOADOP_LOAD
    uiColor.store_op = SDL_GPU_STOREOP_STORE
    let uiPass = SDL_BeginGPURenderPass(cmd, addr uiColor, 1'u32, nil)
    igRenderDrawData(cmd, uiPass)
    SDL_EndGPURenderPass(uiPass)

  if r.headless and outShotPath.len > 0:
    let cp = SDL_BeginGPUCopyPass(cmd)
    var src = SDL_GPUTextureRegion(texture: targetTex, mip_level: 0'u32, layer: 0'u32, x: 0'u32, y: 0'u32, z: 0'u32, w: tw, h: th, d: 1'u32)
    var dst = SDL_GPUTextureTransferInfo(transfer_buffer: r.readbackBuf, offset: 0'u32, pixels_per_row: tw, rows_per_layer: th)
    SDL_DownloadFromGPUTexture(cp, addr src, addr dst)
    SDL_EndGPUCopyPass(cp)
    var fence = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd)
    discard SDL_WaitForGPUFences(r.dev, true, addr fence, 1'u32)
    SDL_ReleaseGPUFence(r.dev, fence)

    let pixels = cast[ptr UncheckedArray[uint8]](SDL_MapGPUTransferBuffer(r.dev, r.readbackBuf, false))
    var rgb = newSeq[uint8](int(tw * th) * 3)
    for p in 0 ..< int(tw * th):
      rgb[p * 3 + 0] = pixels[p * 4 + 0]
      rgb[p * 3 + 1] = pixels[p * 4 + 1]
      rgb[p * 3 + 2] = pixels[p * 4 + 2]
    SDL_UnmapGPUTransferBuffer(r.dev, r.readbackBuf)

    var f: File = default(File)
    if open(f, outShotPath, fmWrite):
      try: f.write("P6\n" & $tw & " " & $th & "\n255\n")
      except: discard
      discard f.writeBuffer(addr rgb[0], rgb.len)
      f.close()
      echo "Saved offscreen Vulkan render (", tw, "x", th, ") -> ", outShotPath
  else:
    discard SDL_SubmitGPUCommandBuffer(cmd)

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

proc main() =
  var mode = cmVsAi
  var hostIp = "127.0.0.1"
  var port = 17400'u16
  var weightsPath = "assets/ppo_weights_h48.bin"
  var shaderDir = "build/shaders"
  var shotPath = ""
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

  let headless = shotPath.len > 0 or maxFrames > 0
  let localSlot = if mode == cmJoin: 1 else: 0

  var pol = loadPpoPolicy(weightsPath)
  if pol.loaded:
    echo "Loaded PPO policy: ", weightsPath, " (Hid=", pol.hid, ", ", pol.weights.len, " params)"
  elif mode == cmVsAi or mode == cmSpectate:
    echo "WARNING: could not load PPO policy at ", weightsPath, " (AI will idle)"

  # ENet setup for --host / --join
  var enetHost: nil ptr ENetHost = nil
  var enetPeer: nil ptr ENetPeer = nil
  if mode == cmHost or mode == cmJoin:
    if enet_initialize() != 0:
      echo "ERROR: enet_initialize failed"
      return
    if mode == cmHost:
      var bindAddr = ENetAddress(host: ENET_HOST_ANY, port: port)
      enetHost = enet_host_create(addr bindAddr, 2'u, 2'u, 0'u32, 0'u32)
      echo "ENet HOST listening on UDP port ", port, " — waiting for client (--join)..."
    else:
      enetHost = enet_host_create(nil, 1'u, 2'u, 0'u32, 0'u32)
      if enetHost == nil:
        echo "ERROR: enet_host_create failed"
        enet_deinitialize()
        return
      var dstAddr = default(ENetAddress)
      discard enet_address_set_host(addr dstAddr, toCString(hostIp))
      dstAddr.port = port
      enetPeer = enet_host_connect(enetHost, addr dstAddr, 2'u, 0'u32)
      echo "ENet JOIN connecting to ", hostIp, ":", port, "..."

    if enetHost == nil:
      echo "ERROR: enet_host_create failed"
      enet_deinitialize()
      return

    var connected = false
    for waitTick in 0 ..< 1000:
      var ev = default(ENetEvent)
      while enet_host_service(enetHost, addr ev, 10'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_CONNECT:
          enetPeer = ev.peer
          connected = true
          echo "ENet CONNECTED! Starting deterministic 30 Hz rollback match."
          break
      if connected: break
    if not connected:
      echo "ERROR: ENet handshake timed out."
      enet_host_destroy(enetHost)
      enet_deinitialize()
      return

  var renderer = default(GpuRenderer)
  let wantGpu = (not headless) or (shotPath.len > 0)
  if wantGpu:
    if not initGpuRenderer(renderer, shaderDir, headless):
      return

  when defined(hud):
    var hud = if wantGpu: initHudCtx(renderer.win, renderer.dev, renderer.colorFmt,
                                     SDL_GPU_TEXTUREFORMAT_D32_FLOAT, renderer.w, renderer.h, headless)
              else: default(HudCtx)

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

  # Fast-path headless Vulkan render verification (--headless-shot without ENet)
  if shotPath.len > 0 and mode != cmHost and mode != cmJoin:
    for s in 0 ..< shotSteps:
      copyWorld(prevWorld[], world[])
      let obs0 = buildObsForTank(world[], 0)
      let obs1 = buildObsForTank(world[], 1)
      let a0 = if pol.loaded: actGreedy(pol, obs0) else: [0.85'f32, 0.78'f32]
      let a1 = if pol.loaded: actGreedy(pol, obs1) else: [0.82'f32, 0.85'f32]
      let cp0 = int(world.gateIdx[0]) mod NumCps
      let yaw0 = float32(arctan2(float64(-(Checkpoints[cp0][1] - world.tanks[0].pos.z)), float64(Checkpoints[cp0][0] - world.tanks[0].pos.x)))
      let cp1 = int(world.gateIdx[1]) mod NumCps
      let yaw1 = float32(arctan2(float64(-(Checkpoints[cp1][1] - world.tanks[1].pos.z)), float64(Checkpoints[cp1][0] - world.tanks[1].pos.x)))
      let fire0 = (s == shotSteps - 25)
      let inp0 = packInput(a0[0], a0[1], yaw0, fire0, false, false)
      let inp1 = packInput(a1[0], a1[1], yaw1, false, false, false)
      stepClientWorld(world[], inp0, inp1, audioQ, isResim = false)
      when defined(audio):
        let lFwd = rotVec(world.tanks[0].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
        drainAudioQueue(audio, audioQ, 0, world.tanks[0].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
      else:
        audioQ.len = 0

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
    tuning.chaseDist = 15.0'f32
    tuning.orbitPitch = 0.42'f32
    renderScene(renderer, rs, world.grid, 0, camMode, -0.35'f32, tuning, telem,
                overYaw, overPitch, overDist, aimWorld, true, lastVp, shotPath)
    echo "WorldState FNV-1a64 = ", hashWorldFnv1a(world[])
    when defined(hud):
      `=destroy`(hud)
      `=wasMoved`(hud)
    SDL_DestroyGPUDevice(renderer.dev)
    SDL_Quit()
    dealloc(remoteKnown); dealloc(remoteInps); dealloc(localInps); dealloc(ring); dealloc(world); dealloc(prevWorld)
    return

  # Interactive (or --max-frames ENet rollback) 30 Hz sim + unlocked render interpolation loop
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
          elif renderer.w > 0 and renderer.h > 0:
            let ndcX = (mm.x / float32(renderer.w)) * 2.0'f32 - 1.0'f32
            let ndcY = 1.0'f32 - (mm.y / float32(renderer.h)) * 2.0'f32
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

    # Pump ENet incoming packets & apply rollback + visual smoothing capture
    if enetHost != nil:
      var ev = default(ENetEvent)
      var earliestMispred = int32(1_000_000)
      while enet_host_service(enetHost, addr ev, 0'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
          let pkt = ev.packet
          if pkt != nil and pkt.data != nil and int(pkt.dataLength) == sizeof(InputPacket):
            var ipkt = default(InputPacket)
            discard cMemcpy(addr ipkt, pkt.data, csize_t(sizeof(InputPacket)))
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
          if pkt != nil:
            enet_packet_destroy(pkt)
        elif ev.`type` == ENET_EVENT_TYPE_DISCONNECT:
          echo "ENet peer disconnected."
          running = false

      if earliestMispred < world.frame:
        let oldVis = [world.tanks[0].pos + visualErr[0], world.tanks[1].pos + visualErr[1]]
        if rollbackAndResim(world[], ring, localInps, remoteInps, localSlot,
                            earliestMispred, audioQ, rollbackCount, maxRollbackDepth):
          captureRollbackVisualError(oldVis, world[], visualErr)
          copyWorld(prevWorld[], world[])

    # Advance 30 Hz fixed-timestep simulation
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
      let f = int(world.frame)
      if maxFrames > 0 and f >= maxFrames:
        running = false
        break
      if f >= MaxFramesBuf:
        running = false
        break

      copyWorld(prevWorld[], world[])

      var lInp = default(NetInput)
      if mode == cmSpectate:
        let obs0 = buildObsForTank(world[], 0)
        let a0 = if pol.loaded: actGreedy(pol, obs0) else: [0.0'f32, 0.0'f32]
        lInp = packInput(a0[0], a0[1], 0.0'f32, false, false, false)
      elif headless:
        let obsL = buildObsForTank(world[], localSlot)
        let aL = if pol.loaded: actGreedy(pol, obsL) else: [0.85'f32, 0.78'f32]
        lInp = packInput(aL[0], aL[1], float32(f) * 0.02'f32, (f == 60 and localSlot == 0), false, false)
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
        let aimYaw = float32(arctan2(float64(-(aimWorld.z - world.tanks[localSlot].pos.z)),
                                     float64(aimWorld.x - world.tanks[localSlot].pos.x)))
        if tuning.mouseSteer and str == 0.0'f32 and thr > 0.0'f32:
          let fwd = rotVec(world.tanks[localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
          let hy = float32(arctan2(float64(-fwd.z), float64(fwd.x)))
          str = clampF(-angleDiff(aimYaw, hy) * 1.4'f32, -1.0'f32, 1.0'f32)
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

      if enetHost != nil and enetPeer != nil:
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
          discard enet_peer_send(enetPeer, 0'u8, ep)
        enet_host_flush(enetHost)

      var rInp = default(NetInput)
      if mode == cmVsAi or mode == cmSpectate:
        let obs1 = buildObsForTank(world[], 1)
        let a1 = if pol.loaded: actGreedy(pol, obs1) else: [0.0'f32, 0.0'f32]
        let cp1 = int(world.gateIdx[1]) mod NumCps
        let y1 = float32(arctan2(float64(-(Checkpoints[cp1][1] - world.tanks[1].pos.z)),
                                 float64(Checkpoints[cp1][0] - world.tanks[1].pos.x)))
        rInp = packInput(a1[0], a1[1], y1, false, false, false)
      else:
        if remoteKnown[f] != 0'u8:
          rInp = remoteInps[f]
        else:
          rInp = lastRemote
          remoteInps[f] = rInp

      let i0 = if localSlot == 0: lInp else: rInp
      let i1 = if localSlot == 1: lInp else: rInp
      stepClientWorld(world[], i0, i1, audioQ, isResim = false)

    if not headless and wantGpu:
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

      renderScene(renderer, rs, world.grid, localSlot, camMode, orbitYawOff, tuning, telem,
                  overYaw, overPitch, overDist, aimWorld, mode != cmSpectate, lastVp, "")

      let nowMs = SDL_GetTicks()
      if nowMs - lastTitleMs >= 160'u64:
        lastTitleMs = nowMs
        let tk = world.tanks[localSlot]
        let spd = int(sqrt(float64(tk.vel.x*tk.vel.x + tk.vel.z*tk.vel.z)) * 10.0)
        let lap = min(NumLaps, int(world.gateIdx[localSlot]) div NumCps + 1)
        let mTag = case mode
          of cmVsAi: "vs PPO"
          of cmSpectate: "Spectate"
          of cmHost: "ENet HOST"
          of cmJoin: "ENet JOIN"
        var title = "Tank3D [" & mTag & "] | L" & $lap & " G" & $world.gateIdx[localSlot] & "/" & $TotalGates &
                    " | " & $(spd div 10) & "." & $(spd mod 10) & " m/s | rut " &
                    $(int(world.maxRut * 100.0)) & "cm | RB " & $rollbackCount & " (max " & $maxRollbackDepth & "f)"
        discard SDL_SetWindowTitle(renderer.win, toCString(title))
    else:
      when defined(audio):
        let lFwd = rotVec(world.tanks[localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
        drainAudioQueue(audio, audioQ, localSlot, world.tanks[localSlot].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
      else:
        audioQ.len = 0

  # Settle final delayed ENet packets in --max-frames CI mode
  if enetHost != nil and maxFrames > 0:
    for _ in 0 ..< 40:
      var ev = default(ENetEvent)
      var earliestMispred = int32(1_000_000)
      while enet_host_service(enetHost, addr ev, 5'u32) > 0:
        if ev.`type` == ENET_EVENT_TYPE_RECEIVE:
          let pkt = ev.packet
          if pkt != nil and pkt.data != nil and int(pkt.dataLength) == sizeof(InputPacket):
            var ipkt = default(InputPacket)
            discard cMemcpy(addr ipkt, pkt.data, csize_t(sizeof(InputPacket)))
            let cnt = min(int(ipkt.count), MaxHistory)
            for k in 0 ..< cnt:
              let f = int(ipkt.latestFrame) - k
              if f >= 0 and f < int(world.frame):
                let rInp = ipkt.hist[k]
                if remoteKnown[f] == 0'u8 or not inputsEqual(remoteInps[f], rInp):
                  if int32(f) < earliestMispred: earliestMispred = int32(f)
                  remoteInps[f] = rInp
                  remoteKnown[f] = 1'u8
          if pkt != nil: enet_packet_destroy(pkt)
      discard rollbackAndResim(world[], ring, localInps, remoteInps, localSlot,
                               earliestMispred, audioQ, rollbackCount, maxRollbackDepth)
    when defined(audio):
      let lFwd = rotVec(world.tanks[localSlot].q, v3(1.0'f32, 0.0'f32, 0.0'f32))
      drainAudioQueue(audio, audioQ, localSlot, world.tanks[localSlot].pos, lFwd, v3(0.0'f32, 1.0'f32, 0.0'f32))
    else:
      audioQ.len = 0

    if shotPath.len > 0 and wantGpu:
      let rs = interpolate(prevWorld[], world[], 1.0'f32, visualErr)
      renderScene(renderer, rs, world.grid, localSlot, camMode, -0.35'f32, tuning, telem,
                  overYaw, overPitch, overDist, aimWorld, false, lastVp, shotPath)

  var audioStr = ""
  when defined(audio):
    var ac, ai = 0'u32
    var hasDev = false
    getAudioStats(audio, ac, ai, hasDev)
    audioStr = " | audio(cannons=" & $ac & ",impacts=" & $ai & ")"

  echo "DONE | frame=", world.frame, " | gates=", world.gateIdx[0], "/", world.gateIdx[1],
       " | carved=", world.carvedTotal, " | maxRut=", world.maxRut,
       " | rollbacks=", rollbackCount, " (maxDepth=", maxRollbackDepth, ")",
       audioStr, " | FNV1a64=", hashWorldFnv1a(world[])

  if enetHost != nil:
    if enetPeer != nil: enet_peer_disconnect(enetPeer, 0'u32)
    enet_host_flush(enetHost)
    enet_host_destroy(enetHost)
    enet_deinitialize()

  when defined(hud):
    `=destroy`(hud)
    `=wasMoved`(hud)

  if wantGpu:
    if not headless and renderer.win != nil:
      SDL_ReleaseWindowFromGPUDevice(renderer.dev, renderer.win)
      SDL_DestroyWindow(renderer.win)
    SDL_DestroyGPUDevice(renderer.dev)
    SDL_Quit()

  dealloc(remoteKnown); dealloc(remoteInps); dealloc(localInps); dealloc(ring); dealloc(world); dealloc(prevWorld)

main()
