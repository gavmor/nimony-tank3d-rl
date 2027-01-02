# Minimal pure-Nimony importc binding to SDL3 (3.2+ / 3.4+) Windowing, Input & SDL_gpu (Vulkan SPIR-V)
# Zero C shim files required; relies on `nimony c` (C backend) to resolve exact C layouts from <SDL3/SDL.h>.
# Strict non-nil pointers: C constructors return `nil ptr T`; internal GPU calls require non-nil `ptr T`.
{.passL: "-lSDL3".}

const
  SdlHdr = "<SDL3/SDL.h>"

  # SDL_Init flags
  SDL_INIT_VIDEO* = 0x00000020'u32

  # SDL_WindowFlags
  SDL_WINDOW_RESIZABLE* = 0x0000000000000020'u64
  SDL_WINDOW_HIDDEN*    = 0x0000000000000008'u64

  # SDL_EventType values
  SDL_EVENT_QUIT*              = 0x100'u32
  SDL_EVENT_KEY_DOWN*          = 0x300'u32
  SDL_EVENT_KEY_UP*            = 0x301'u32
  SDL_EVENT_MOUSE_MOTION*      = 0x400'u32
  SDL_EVENT_MOUSE_BUTTON_DOWN* = 0x401'u32
  SDL_EVENT_MOUSE_BUTTON_UP*   = 0x402'u32
  SDL_EVENT_MOUSE_WHEEL*       = 0x403'u32

  # Mouse buttons
  SDL_BUTTON_LEFT*   = 1'u8
  SDL_BUTTON_MIDDLE* = 2'u8
  SDL_BUTTON_RIGHT*  = 3'u8

  # Common USB HID Scancodes (matching SDL_scancode.h)
  SDL_SCANCODE_A*      = 4
  SDL_SCANCODE_C*      = 6
  SDL_SCANCODE_D*      = 7
  SDL_SCANCODE_F*      = 9
  SDL_SCANCODE_G*      = 10
  SDL_SCANCODE_M*      = 16
  SDL_SCANCODE_R*      = 21
  SDL_SCANCODE_S*      = 22
  SDL_SCANCODE_W*      = 26
  SDL_SCANCODE_Y*      = 28
  SDL_SCANCODE_ESCAPE* = 41
  SDL_SCANCODE_SPACE*  = 44
  SDL_SCANCODE_RIGHT*  = 79
  SDL_SCANCODE_LEFT*   = 80
  SDL_SCANCODE_DOWN*   = 81
  SDL_SCANCODE_UP*     = 82
  SDL_SCANCODE_LSHIFT* = 225
  SDL_SCANCODE_RSHIFT* = 229

  # GPU bitflags
  SDL_GPU_SHADERFORMAT_SPIRV* = 1'u32 shl 1
  SDL_GPU_SHADERFORMAT_DXBC*  = 1'u32 shl 2
  SDL_GPU_SHADERFORMAT_DXIL*  = 1'u32 shl 3
  SDL_GPU_SHADERFORMAT_MSL*   = 1'u32 shl 4

  SDL_GPU_TEXTUREUSAGE_SAMPLER*              = 1'u32 shl 0
  SDL_GPU_TEXTUREUSAGE_COLOR_TARGET*         = 1'u32 shl 1
  SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET* = 1'u32 shl 2

  SDL_GPU_BUFFERUSAGE_VERTEX* = 1'u32 shl 0
  SDL_GPU_BUFFERUSAGE_INDEX*  = 1'u32 shl 1

# C-header-resolved enum constants (immutable let, no hardcoded enum ordinals)
let
  SDL_GPU_SHADERSTAGE_VERTEX* {.importc: "SDL_GPU_SHADERSTAGE_VERTEX", header: SdlHdr.}: cint
  SDL_GPU_SHADERSTAGE_FRAGMENT* {.importc: "SDL_GPU_SHADERSTAGE_FRAGMENT", header: SdlHdr.}: cint

  SDL_GPU_TEXTURETYPE_2D* {.importc: "SDL_GPU_TEXTURETYPE_2D", header: SdlHdr.}: cint
  SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM* {.importc: "SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM", header: SdlHdr.}: cint
  SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT* {.importc: "SDL_GPU_TEXTUREFORMAT_R32G32B32A32_FLOAT", header: SdlHdr.}: cint
  SDL_GPU_TEXTUREFORMAT_D32_FLOAT* {.importc: "SDL_GPU_TEXTUREFORMAT_D32_FLOAT", header: SdlHdr.}: cint

  SDL_GPU_SAMPLECOUNT_1* {.importc: "SDL_GPU_SAMPLECOUNT_1", header: SdlHdr.}: cint
  SDL_GPU_VERTEXINPUTRATE_VERTEX* {.importc: "SDL_GPU_VERTEXINPUTRATE_VERTEX", header: SdlHdr.}: cint
  SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2* {.importc: "SDL_GPU_VERTEXELEMENTFORMAT_FLOAT2", header: SdlHdr.}: cint
  SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3* {.importc: "SDL_GPU_VERTEXELEMENTFORMAT_FLOAT3", header: SdlHdr.}: cint
  SDL_GPU_PRIMITIVETYPE_TRIANGLELIST* {.importc: "SDL_GPU_PRIMITIVETYPE_TRIANGLELIST", header: SdlHdr.}: cint
  SDL_GPU_FILLMODE_FILL* {.importc: "SDL_GPU_FILLMODE_FILL", header: SdlHdr.}: cint
  SDL_GPU_CULLMODE_NONE* {.importc: "SDL_GPU_CULLMODE_NONE", header: SdlHdr.}: cint
  SDL_GPU_CULLMODE_BACK* {.importc: "SDL_GPU_CULLMODE_BACK", header: SdlHdr.}: cint
  SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE* {.importc: "SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_NEVER* {.importc: "SDL_GPU_COMPAREOP_NEVER", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_LESS* {.importc: "SDL_GPU_COMPAREOP_LESS", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_EQUAL* {.importc: "SDL_GPU_COMPAREOP_EQUAL", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_LESS_OR_EQUAL* {.importc: "SDL_GPU_COMPAREOP_LESS_OR_EQUAL", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_GREATER* {.importc: "SDL_GPU_COMPAREOP_GREATER", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_NOT_EQUAL* {.importc: "SDL_GPU_COMPAREOP_NOT_EQUAL", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_GREATER_OR_EQUAL* {.importc: "SDL_GPU_COMPAREOP_GREATER_OR_EQUAL", header: SdlHdr.}: cint
  SDL_GPU_COMPAREOP_ALWAYS* {.importc: "SDL_GPU_COMPAREOP_ALWAYS", header: SdlHdr.}: cint
  SDL_GPU_LOADOP_LOAD* {.importc: "SDL_GPU_LOADOP_LOAD", header: SdlHdr.}: cint
  SDL_GPU_LOADOP_CLEAR* {.importc: "SDL_GPU_LOADOP_CLEAR", header: SdlHdr.}: cint
  SDL_GPU_LOADOP_DONT_CARE* {.importc: "SDL_GPU_LOADOP_DONT_CARE", header: SdlHdr.}: cint
  SDL_GPU_STOREOP_STORE* {.importc: "SDL_GPU_STOREOP_STORE", header: SdlHdr.}: cint
  SDL_GPU_STOREOP_DONT_CARE* {.importc: "SDL_GPU_STOREOP_DONT_CARE", header: SdlHdr.}: cint
  SDL_GPU_FILTER_LINEAR* {.importc: "SDL_GPU_FILTER_LINEAR", header: SdlHdr.}: cint
  SDL_GPU_FILTER_NEAREST* {.importc: "SDL_GPU_FILTER_NEAREST", header: SdlHdr.}: cint
  SDL_GPU_SAMPLERMIPMAPMODE_NEAREST* {.importc: "SDL_GPU_SAMPLERMIPMAPMODE_NEAREST", header: SdlHdr.}: cint
  SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE* {.importc: "SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE", header: SdlHdr.}: cint
  SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD* {.importc: "SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD", header: SdlHdr.}: cint
  SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD* {.importc: "SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD", header: SdlHdr.}: cint
  SDL_GPU_INDEXELEMENTSIZE_16BIT* {.importc: "SDL_GPU_INDEXELEMENTSIZE_16BIT", header: SdlHdr.}: cint

type
  SDL_Window* {.importc: "SDL_Window", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUDevice* {.importc: "SDL_GPUDevice", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUShader* {.importc: "SDL_GPUShader", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUGraphicsPipeline* {.importc: "SDL_GPUGraphicsPipeline", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUTexture* {.importc: "SDL_GPUTexture", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUSampler* {.importc: "SDL_GPUSampler", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUBuffer* {.importc: "SDL_GPUBuffer", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUTransferBuffer* {.importc: "SDL_GPUTransferBuffer", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUCommandBuffer* {.importc: "SDL_GPUCommandBuffer", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUCopyPass* {.importc: "SDL_GPUCopyPass", header: SdlHdr, incompleteStruct.} = object
  SDL_GPURenderPass* {.importc: "SDL_GPURenderPass", header: SdlHdr, incompleteStruct.} = object
  SDL_GPUFence* {.importc: "SDL_GPUFence", header: SdlHdr, incompleteStruct.} = object

  # Event structs are intentionally partial read-only views populated by SDL_PollEvent.
  SDL_Event* {.importc: "SDL_Event", header: SdlHdr, bycopy.} = object
    `type`*: uint32

  SDL_KeyboardEvent* {.importc: "SDL_KeyboardEvent", header: SdlHdr, bycopy.} = object
    `type`*: uint32
    scancode*: cint
    down*: bool
    repeat*: bool

  SDL_MouseMotionEvent* {.importc: "SDL_MouseMotionEvent", header: SdlHdr, bycopy.} = object
    `type`*: uint32
    state*: uint32
    x*: cfloat
    y*: cfloat
    xrel*: cfloat
    yrel*: cfloat

  SDL_MouseButtonEvent* {.importc: "SDL_MouseButtonEvent", header: SdlHdr, bycopy.} = object
    `type`*: uint32
    button*: uint8
    down*: bool
    x*: cfloat
    y*: cfloat

  SDL_MouseWheelEvent* {.importc: "SDL_MouseWheelEvent", header: SdlHdr, bycopy.} = object
    `type`*: uint32
    x*: cfloat
    y*: cfloat

  SDL_FColor* {.importc: "SDL_FColor", header: SdlHdr, bycopy.} = object
    r*, g*, b*, a*: cfloat

  # SDL_GPU structs below are aligned field-for-field with pinned SDL 3.4.22 (<SDL3/SDL_gpu.h>).
  # Nimony 6.0.0 lowers default(T) and named-field T(...) for importc structs to C99 designated-
  # initializer compound literals `(T){ .field = ... }`, which zero-initialize every omitted
  # subobject (ISO C99 6.7.8 / C11 6.7.9); declaring all header fields makes every field
  # both explicitly initialized and addressable from Nimony (verified by tests/test_sdl3_abi.nim).
  SDL_GPUShaderCreateInfo* {.importc: "SDL_GPUShaderCreateInfo", header: SdlHdr, bycopy.} = object
    code_size*: csize_t
    code*: nil ptr uint8
    entrypoint*: nil cstring
    format*: uint32
    stage*: cint
    num_samplers*: uint32
    num_storage_textures*: uint32
    num_storage_buffers*: uint32
    num_uniform_buffers*: uint32
    props*: uint32

  SDL_GPUVertexBufferDescription* {.importc: "SDL_GPUVertexBufferDescription", header: SdlHdr, bycopy.} = object
    slot*: uint32
    pitch*: uint32
    input_rate*: cint
    instance_step_rate*: uint32

  SDL_GPUVertexAttribute* {.importc: "SDL_GPUVertexAttribute", header: SdlHdr, bycopy.} = object
    location*: uint32
    buffer_slot*: uint32
    format*: cint
    offset*: uint32

  SDL_GPUVertexInputState* {.importc: "SDL_GPUVertexInputState", header: SdlHdr, bycopy.} = object
    vertex_buffer_descriptions*: nil ptr SDL_GPUVertexBufferDescription
    num_vertex_buffers*: uint32
    vertex_attributes*: nil ptr SDL_GPUVertexAttribute
    num_vertex_attributes*: uint32

  SDL_GPUStencilOpState* {.importc: "SDL_GPUStencilOpState", header: SdlHdr, bycopy.} = object
    fail_op*: cint
    pass_op*: cint
    depth_fail_op*: cint
    compare_op*: cint

  SDL_GPUColorTargetBlendState* {.importc: "SDL_GPUColorTargetBlendState", header: SdlHdr, bycopy.} = object
    src_color_blendfactor*: cint
    dst_color_blendfactor*: cint
    color_blend_op*: cint
    src_alpha_blendfactor*: cint
    dst_alpha_blendfactor*: cint
    alpha_blend_op*: cint
    color_write_mask*: uint8
    enable_blend*: bool
    enable_color_write_mask*: bool
    padding1*: uint8
    padding2*: uint8

  SDL_GPURasterizerState* {.importc: "SDL_GPURasterizerState", header: SdlHdr, bycopy.} = object
    fill_mode*: cint
    cull_mode*: cint
    front_face*: cint
    depth_bias_constant_factor*: cfloat
    depth_bias_clamp*: cfloat
    depth_bias_slope_factor*: cfloat
    enable_depth_bias*: bool
    enable_depth_clip*: bool
    padding1*: uint8
    padding2*: uint8

  SDL_GPUMultisampleState* {.importc: "SDL_GPUMultisampleState", header: SdlHdr, bycopy.} = object
    sample_count*: cint
    sample_mask*: uint32
    enable_mask*: bool
    enable_alpha_to_coverage*: bool
    padding2*: uint8
    padding3*: uint8

  SDL_GPUDepthStencilState* {.importc: "SDL_GPUDepthStencilState", header: SdlHdr, bycopy.} = object
    compare_op*: cint
    back_stencil_state*: SDL_GPUStencilOpState
    front_stencil_state*: SDL_GPUStencilOpState
    compare_mask*: uint8
    write_mask*: uint8
    enable_depth_test*: bool
    enable_depth_write*: bool
    enable_stencil_test*: bool
    padding1*: uint8
    padding2*: uint8
    padding3*: uint8

  SDL_GPUColorTargetDescription* {.importc: "SDL_GPUColorTargetDescription", header: SdlHdr, bycopy.} = object
    format*: cint
    blend_state*: SDL_GPUColorTargetBlendState

  SDL_GPUGraphicsPipelineTargetInfo* {.importc: "SDL_GPUGraphicsPipelineTargetInfo", header: SdlHdr, bycopy.} = object
    color_target_descriptions*: nil ptr SDL_GPUColorTargetDescription
    num_color_targets*: uint32
    depth_stencil_format*: cint
    has_depth_stencil_target*: bool
    padding1*: uint8
    padding2*: uint8
    padding3*: uint8

  SDL_GPUGraphicsPipelineCreateInfo* {.importc: "SDL_GPUGraphicsPipelineCreateInfo", header: SdlHdr, bycopy.} = object
    vertex_shader*: nil ptr SDL_GPUShader
    fragment_shader*: nil ptr SDL_GPUShader
    vertex_input_state*: SDL_GPUVertexInputState
    primitive_type*: cint
    rasterizer_state*: SDL_GPURasterizerState
    multisample_state*: SDL_GPUMultisampleState
    depth_stencil_state*: SDL_GPUDepthStencilState
    target_info*: SDL_GPUGraphicsPipelineTargetInfo
    props*: uint32

  SDL_GPUTextureCreateInfo* {.importc: "SDL_GPUTextureCreateInfo", header: SdlHdr, bycopy.} = object
    `type`*: cint
    format*: cint
    usage*: uint32
    width*: uint32
    height*: uint32
    layer_count_or_depth*: uint32
    num_levels*: uint32
    sample_count*: cint
    props*: uint32

  SDL_GPUSamplerCreateInfo* {.importc: "SDL_GPUSamplerCreateInfo", header: SdlHdr, bycopy.} = object
    min_filter*: cint
    mag_filter*: cint
    mipmap_mode*: cint
    address_mode_u*: cint
    address_mode_v*: cint
    address_mode_w*: cint
    mip_lod_bias*: cfloat
    max_anisotropy*: cfloat
    compare_op*: cint
    min_lod*: cfloat
    max_lod*: cfloat
    enable_anisotropy*: bool
    enable_compare*: bool
    padding1*: uint8
    padding2*: uint8
    props*: uint32

  SDL_GPUBufferCreateInfo* {.importc: "SDL_GPUBufferCreateInfo", header: SdlHdr, bycopy.} = object
    usage*: uint32
    size*: uint32
    props*: uint32

  SDL_GPUTransferBufferCreateInfo* {.importc: "SDL_GPUTransferBufferCreateInfo", header: SdlHdr, bycopy.} = object
    usage*: cint
    size*: uint32
    props*: uint32

  SDL_GPUColorTargetInfo* {.importc: "SDL_GPUColorTargetInfo", header: SdlHdr, bycopy.} = object
    texture*: nil ptr SDL_GPUTexture
    mip_level*: uint32
    layer_or_depth_plane*: uint32
    clear_color*: SDL_FColor
    load_op*: cint
    store_op*: cint
    resolve_texture*: nil ptr SDL_GPUTexture
    resolve_mip_level*: uint32
    resolve_layer*: uint32
    cycle*: bool
    cycle_resolve_texture*: bool
    padding1*: uint8
    padding2*: uint8

  SDL_GPUDepthStencilTargetInfo* {.importc: "SDL_GPUDepthStencilTargetInfo", header: SdlHdr, bycopy.} = object
    texture*: nil ptr SDL_GPUTexture
    clear_depth*: cfloat
    load_op*: cint
    store_op*: cint
    stencil_load_op*: cint
    stencil_store_op*: cint
    cycle*: bool
    clear_stencil*: uint8
    mip_level*: uint8
    layer*: uint8

  SDL_GPUTextureTransferInfo* {.importc: "SDL_GPUTextureTransferInfo", header: SdlHdr, bycopy.} = object
    transfer_buffer*: nil ptr SDL_GPUTransferBuffer
    offset*: uint32
    pixels_per_row*: uint32
    rows_per_layer*: uint32

  SDL_GPUTextureRegion* {.importc: "SDL_GPUTextureRegion", header: SdlHdr, bycopy.} = object
    texture*: nil ptr SDL_GPUTexture
    mip_level*: uint32
    layer*: uint32
    x*, y*, z*: uint32
    w*, h*, d*: uint32

  SDL_GPUTransferBufferLocation* {.importc: "SDL_GPUTransferBufferLocation", header: SdlHdr, bycopy.} = object
    transfer_buffer*: nil ptr SDL_GPUTransferBuffer
    offset*: uint32

  SDL_GPUBufferRegion* {.importc: "SDL_GPUBufferRegion", header: SdlHdr, bycopy.} = object
    buffer*: nil ptr SDL_GPUBuffer
    offset*: uint32
    size*: uint32

  SDL_GPUBufferBinding* {.importc: "SDL_GPUBufferBinding", header: SdlHdr, bycopy.} = object
    buffer*: nil ptr SDL_GPUBuffer
    offset*: uint32

  SDL_GPUTextureSamplerBinding* {.importc: "SDL_GPUTextureSamplerBinding", header: SdlHdr, bycopy.} = object
    texture*: nil ptr SDL_GPUTexture
    sampler*: nil ptr SDL_GPUSampler

# Core SDL3 lifecycle & input (explicit nil ptr returns on fallible C constructors)
proc SDL_Init*(flags: uint32): bool {.importc, header: SdlHdr.}
proc SDL_Quit*() {.importc, header: SdlHdr.}
proc SDL_GetError*(): cstring {.importc, header: SdlHdr.}
proc SDL_CreateWindow*(title: cstring; w, h: cint; flags: uint64): nil ptr SDL_Window {.importc, header: SdlHdr.}
proc SDL_DestroyWindow*(window: ptr SDL_Window) {.importc, header: SdlHdr.}
proc SDL_SetWindowTitle*(window: ptr SDL_Window; title: cstring): bool {.importc, header: SdlHdr.}
proc SDL_GetWindowSizeInPixels*(window: ptr SDL_Window; w, h: ptr cint): bool {.importc, header: SdlHdr.}
proc SDL_PollEvent*(event: ptr SDL_Event): bool {.importc, header: SdlHdr.}
proc SDL_GetKeyboardState*(numkeys: nil ptr cint): ptr UncheckedArray[bool] {.importc, header: SdlHdr.}
proc SDL_GetMouseState*(x, y: ptr cfloat): uint32 {.importc, header: SdlHdr.}
proc SDL_GetTicks*(): uint64 {.importc, header: SdlHdr.}
proc SDL_Delay*(ms: uint32) {.importc, header: SdlHdr.}

# SDL_gpu API: constructors return `nil ptr T`; operations require guaranteed non-nil `ptr T`
proc SDL_CreateGPUDevice*(format_flags: uint32; debug_mode: bool; name: nil cstring): nil ptr SDL_GPUDevice {.importc, header: SdlHdr.}
proc SDL_DestroyGPUDevice*(device: ptr SDL_GPUDevice) {.importc, header: SdlHdr.}
proc SDL_GetGPUDeviceDriver*(device: ptr SDL_GPUDevice): nil cstring {.importc, header: SdlHdr.}
proc SDL_ClaimWindowForGPUDevice*(device: ptr SDL_GPUDevice; window: ptr SDL_Window): bool {.importc, header: SdlHdr.}
proc SDL_ReleaseWindowFromGPUDevice*(device: ptr SDL_GPUDevice; window: ptr SDL_Window) {.importc, header: SdlHdr.}
proc SDL_GetGPUSwapchainTextureFormat*(device: ptr SDL_GPUDevice; window: ptr SDL_Window): cint {.importc, header: SdlHdr.}

proc SDL_CreateGPUShader*(device: ptr SDL_GPUDevice; createinfo: ptr SDL_GPUShaderCreateInfo): nil ptr SDL_GPUShader {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUShader*(device: ptr SDL_GPUDevice; shader: ptr SDL_GPUShader) {.importc, header: SdlHdr.}
proc SDL_CreateGPUGraphicsPipeline*(device: ptr SDL_GPUDevice; createinfo: ptr SDL_GPUGraphicsPipelineCreateInfo): nil ptr SDL_GPUGraphicsPipeline {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUGraphicsPipeline*(device: ptr SDL_GPUDevice; pipeline: ptr SDL_GPUGraphicsPipeline) {.importc, header: SdlHdr.}

proc SDL_CreateGPUTexture*(device: ptr SDL_GPUDevice; createinfo: ptr SDL_GPUTextureCreateInfo): nil ptr SDL_GPUTexture {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUTexture*(device: ptr SDL_GPUDevice; texture: ptr SDL_GPUTexture) {.importc, header: SdlHdr.}
proc SDL_CreateGPUSampler*(device: ptr SDL_GPUDevice; createinfo: ptr SDL_GPUSamplerCreateInfo): nil ptr SDL_GPUSampler {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUSampler*(device: ptr SDL_GPUDevice; sampler: ptr SDL_GPUSampler) {.importc, header: SdlHdr.}

proc SDL_CreateGPUBuffer*(device: ptr SDL_GPUDevice; createinfo: ptr SDL_GPUBufferCreateInfo): nil ptr SDL_GPUBuffer {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUBuffer*(device: ptr SDL_GPUDevice; buffer: ptr SDL_GPUBuffer) {.importc, header: SdlHdr.}
proc SDL_CreateGPUTransferBuffer*(device: ptr SDL_GPUDevice; createinfo: ptr SDL_GPUTransferBufferCreateInfo): nil ptr SDL_GPUTransferBuffer {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUTransferBuffer*(device: ptr SDL_GPUDevice; transfer_buffer: ptr SDL_GPUTransferBuffer) {.importc, header: SdlHdr.}
proc SDL_MapGPUTransferBuffer*(device: ptr SDL_GPUDevice; transfer_buffer: ptr SDL_GPUTransferBuffer; cycle: bool): nil pointer {.importc, header: SdlHdr.}
proc SDL_UnmapGPUTransferBuffer*(device: ptr SDL_GPUDevice; transfer_buffer: ptr SDL_GPUTransferBuffer) {.importc, header: SdlHdr.}

proc SDL_AcquireGPUCommandBuffer*(device: ptr SDL_GPUDevice): nil ptr SDL_GPUCommandBuffer {.importc, header: SdlHdr.}
proc SDL_SubmitGPUCommandBuffer*(command_buffer: ptr SDL_GPUCommandBuffer): bool {.importc, header: SdlHdr.}
proc SDL_SubmitGPUCommandBufferAndAcquireFence*(command_buffer: ptr SDL_GPUCommandBuffer): nil ptr SDL_GPUFence {.importc, header: SdlHdr.}
proc SDL_WaitForGPUFences*(device: ptr SDL_GPUDevice; wait_all: bool; fences: ptr (ptr SDL_GPUFence); num_fences: uint32): bool {.importc, header: SdlHdr.}
proc SDL_ReleaseGPUFence*(device: ptr SDL_GPUDevice; fence: ptr SDL_GPUFence) {.importc, header: SdlHdr.}
proc SDL_WaitAndAcquireGPUSwapchainTexture*(command_buffer: ptr SDL_GPUCommandBuffer; window: ptr SDL_Window;
                                            swapchain_texture: ptr (nil ptr SDL_GPUTexture);
                                            swapchain_texture_width, swapchain_texture_height: ptr uint32): bool {.importc, header: SdlHdr.}

proc SDL_BeginGPUCopyPass*(command_buffer: ptr SDL_GPUCommandBuffer): nil ptr SDL_GPUCopyPass {.importc, header: SdlHdr.}
proc SDL_UploadToGPUBuffer*(copy_pass: ptr SDL_GPUCopyPass; source: ptr SDL_GPUTransferBufferLocation;
                            destination: ptr SDL_GPUBufferRegion; cycle: bool) {.importc, header: SdlHdr.}
proc SDL_UploadToGPUTexture*(copy_pass: ptr SDL_GPUCopyPass; source: ptr SDL_GPUTextureTransferInfo;
                             destination: ptr SDL_GPUTextureRegion; cycle: bool) {.importc, header: SdlHdr.}
proc SDL_DownloadFromGPUTexture*(copy_pass: ptr SDL_GPUCopyPass; source: ptr SDL_GPUTextureRegion;
                                 destination: ptr SDL_GPUTextureTransferInfo) {.importc, header: SdlHdr.}
proc SDL_EndGPUCopyPass*(copy_pass: ptr SDL_GPUCopyPass) {.importc, header: SdlHdr.}

proc SDL_BeginGPURenderPass*(command_buffer: ptr SDL_GPUCommandBuffer;
                             color_target_infos: nil ptr SDL_GPUColorTargetInfo; num_color_targets: uint32;
                             depth_stencil_target_info: nil ptr SDL_GPUDepthStencilTargetInfo): nil ptr SDL_GPURenderPass {.importc, header: SdlHdr.}
proc SDL_BindGPUGraphicsPipeline*(render_pass: ptr SDL_GPURenderPass; graphics_pipeline: ptr SDL_GPUGraphicsPipeline) {.importc, header: SdlHdr.}
proc SDL_BindGPUVertexBuffers*(render_pass: ptr SDL_GPURenderPass; first_slot: uint32;
                               bindings: ptr SDL_GPUBufferBinding; num_bindings: uint32) {.importc, header: SdlHdr.}
proc SDL_BindGPUIndexBuffer*(render_pass: ptr SDL_GPURenderPass; binding: ptr SDL_GPUBufferBinding; index_element_size: cint) {.importc, header: SdlHdr.}
proc SDL_BindGPUVertexSamplers*(render_pass: ptr SDL_GPURenderPass; first_slot: uint32;
                                texture_sampler_bindings: ptr SDL_GPUTextureSamplerBinding; num_bindings: uint32) {.importc, header: SdlHdr.}
proc SDL_BindGPUFragmentSamplers*(render_pass: ptr SDL_GPURenderPass; first_slot: uint32;
                                  texture_sampler_bindings: ptr SDL_GPUTextureSamplerBinding; num_bindings: uint32) {.importc, header: SdlHdr.}
proc SDL_GetGPUShaderFormats*(device: ptr SDL_GPUDevice): uint32 {.importc, header: SdlHdr.}
proc SDL_PushGPUVertexUniformData*(command_buffer: ptr SDL_GPUCommandBuffer; slot_index: uint32;
                                   data: pointer; length: uint32) {.importc, header: SdlHdr.}
proc SDL_PushGPUFragmentUniformData*(command_buffer: ptr SDL_GPUCommandBuffer; slot_index: uint32;
                                     data: pointer; length: uint32) {.importc, header: SdlHdr.}
proc SDL_DrawGPUPrimitives*(render_pass: ptr SDL_GPURenderPass; num_vertices, num_instances, first_vertex, first_instance: uint32) {.importc, header: SdlHdr.}
proc SDL_DrawGPUIndexedPrimitives*(render_pass: ptr SDL_GPURenderPass; num_indices, num_instances, first_index: uint32;
                                   vertex_offset: int32; first_instance: uint32) {.importc, header: SdlHdr.}
proc SDL_EndGPURenderPass*(render_pass: ptr SDL_GPURenderPass) {.importc, header: SdlHdr.}

# --- SDL3 Gamepad & Rumble Haptics (strict non-nil boundary) ---------------
let
  SDL_INIT_GAMEPAD* {.importc, header: SdlHdr.}: uint32
  SDL_EVENT_GAMEPAD_ADDED* {.importc, header: SdlHdr.}: uint32
  SDL_EVENT_GAMEPAD_REMOVED* {.importc, header: SdlHdr.}: uint32
  SDL_GAMEPAD_AXIS_LEFTX* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_AXIS_LEFTY* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_AXIS_RIGHTX* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_AXIS_RIGHTY* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_AXIS_LEFT_TRIGGER* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_AXIS_RIGHT_TRIGGER* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_BUTTON_NORTH* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_BUTTON_BACK* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER* {.importc, header: SdlHdr.}: cint
  SDL_GAMEPAD_BUTTON_LEFT_SHOULDER* {.importc, header: SdlHdr.}: cint

type
  SDL_Gamepad* {.importc: "SDL_Gamepad", header: SdlHdr, incompleteStruct.} = object
  SDL_GamepadDeviceEvent* {.importc: "SDL_GamepadDeviceEvent", header: SdlHdr, bycopy.} = object
    `type`*: uint32
    reserved*: uint32
    timestamp*: uint64
    which*: uint32

proc SDL_free*(mem: pointer) {.importc, header: SdlHdr.}
proc SDL_GetGamepads*(count: ptr cint): nil ptr UncheckedArray[uint32] {.importc, header: SdlHdr.}
proc SDL_OpenGamepad*(instance_id: uint32): nil ptr SDL_Gamepad {.importc, header: SdlHdr.}
proc SDL_CloseGamepad*(gamepad: ptr SDL_Gamepad) {.importc, header: SdlHdr.}
proc SDL_GetGamepadID*(gamepad: ptr SDL_Gamepad): uint32 {.importc, header: SdlHdr.}
proc SDL_GetGamepadAxis*(gamepad: ptr SDL_Gamepad; axis: cint): int16 {.importc, header: SdlHdr.}
proc SDL_GetGamepadButton*(gamepad: ptr SDL_Gamepad; button: cint): bool {.importc, header: SdlHdr.}
proc SDL_RumbleGamepad*(gamepad: ptr SDL_Gamepad; low_freq, high_freq: uint16; duration_ms: uint32): bool {.importc, header: SdlHdr.}
