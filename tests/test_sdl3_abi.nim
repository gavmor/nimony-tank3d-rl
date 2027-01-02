# C + Nimony ABI verification for sdl3_gpu.nim against pinned SDL 3.4.22 (<SDL3/SDL_gpu.h>).
# Verifies sizeof(T), offsetof(T, field), and sizeof(field) for all 24 SDL_GPU* structs,
# plus runtime omitted-field zero-initialization after 0xA5 byte poisoning.

import std/syncio
import engine/platform/sdl3_gpu

type
  AbiFieldLayout = object
    offset: csize_t
    size: csize_t

proc abi_check_shader_create_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_vertex_buffer_desc(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_vertex_attr(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_vertex_input_state(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_stencil_op_state(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_color_target_blend_state(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_rasterizer_state(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_multisample_state(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_depth_stencil_state(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_color_target_desc(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_pipeline_target_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_pipeline_create_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_texture_create_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_sampler_create_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_buffer_create_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_transfer_buffer_create_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_color_target_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_depth_target_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_tex_transfer_info(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_tex_region(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_transfer_buf_loc(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_buf_region(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_buf_binding(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}
proc abi_check_tex_sampler_binding(nimSize: csize_t; nf: ptr AbiFieldLayout): cint {.importc, cdecl.}

proc abi_poison_bytes(p: pointer; n: csize_t) {.importc, cdecl.}
proc abi_verify_sampler_omitted_zero(s: ptr SDL_GPUSamplerCreateInfo): cint {.importc, cdecl.}
proc abi_verify_sampler_compare_fields(s: ptr SDL_GPUSamplerCreateInfo): cint {.importc, cdecl.}
proc abi_verify_rasterizer_omitted_zero(r: ptr SDL_GPURasterizerState): cint {.importc, cdecl.}
proc abi_verify_depth_stencil_omitted_zero(d: ptr SDL_GPUDepthStencilState): cint {.importc, cdecl.}
proc abi_verify_pipeline_omitted_zero(p: ptr SDL_GPUGraphicsPipelineCreateInfo): cint {.importc, cdecl.}
proc abi_verify_color_target_desc_omitted_zero(d: ptr SDL_GPUColorTargetDescription): cint {.importc, cdecl.}
proc abi_verify_color_target_info_omitted_zero(c: ptr SDL_GPUColorTargetInfo): cint {.importc, cdecl.}
proc abi_verify_depth_target_info_omitted_zero(d: ptr SDL_GPUDepthStencilTargetInfo): cint {.importc, cdecl.}

template fld(base, field: untyped): AbiFieldLayout =
  AbiFieldLayout(
    offset: csize_t(cast[uint](addr field) - cast[uint](addr base)),
    size: csize_t(sizeof(field))
  )

proc check(ok: cint; label: string; failures: var int) =
  if ok == 0:
    echo "FAIL: ", label
    inc failures
  else:
    echo "PASS: ", label

proc verifyShaderAndVertexStructs(failures: var int) =
  var sh = default(SDL_GPUShaderCreateInfo)
  var shF = [
    fld(sh, sh.code_size), fld(sh, sh.code), fld(sh, sh.entrypoint),
    fld(sh, sh.format), fld(sh, sh.stage), fld(sh, sh.num_samplers),
    fld(sh, sh.num_storage_textures), fld(sh, sh.num_storage_buffers),
    fld(sh, sh.num_uniform_buffers), fld(sh, sh.props)
  ]
  check(abi_check_shader_create_info(csize_t(sizeof(sh)), addr shF[0]), "SDL_GPUShaderCreateInfo", failures)

  var vb = default(SDL_GPUVertexBufferDescription)
  var vbF = [fld(vb, vb.slot), fld(vb, vb.pitch), fld(vb, vb.input_rate), fld(vb, vb.instance_step_rate)]
  check(abi_check_vertex_buffer_desc(csize_t(sizeof(vb)), addr vbF[0]), "SDL_GPUVertexBufferDescription", failures)

  var va = default(SDL_GPUVertexAttribute)
  var vaF = [fld(va, va.location), fld(va, va.buffer_slot), fld(va, va.format), fld(va, va.offset)]
  check(abi_check_vertex_attr(csize_t(sizeof(va)), addr vaF[0]), "SDL_GPUVertexAttribute", failures)

  var vi = default(SDL_GPUVertexInputState)
  var viF = [
    fld(vi, vi.vertex_buffer_descriptions), fld(vi, vi.num_vertex_buffers),
    fld(vi, vi.vertex_attributes), fld(vi, vi.num_vertex_attributes)
  ]
  check(abi_check_vertex_input_state(csize_t(sizeof(vi)), addr viF[0]), "SDL_GPUVertexInputState", failures)

proc verifyPipelineSubStateStructs(failures: var int) =
  var so = default(SDL_GPUStencilOpState)
  var soF = [fld(so, so.fail_op), fld(so, so.pass_op), fld(so, so.depth_fail_op), fld(so, so.compare_op)]
  check(abi_check_stencil_op_state(csize_t(sizeof(so)), addr soF[0]), "SDL_GPUStencilOpState", failures)

  var bs = default(SDL_GPUColorTargetBlendState)
  var bsF = [
    fld(bs, bs.src_color_blendfactor), fld(bs, bs.dst_color_blendfactor),
    fld(bs, bs.color_blend_op), fld(bs, bs.src_alpha_blendfactor),
    fld(bs, bs.dst_alpha_blendfactor), fld(bs, bs.alpha_blend_op),
    fld(bs, bs.color_write_mask), fld(bs, bs.enable_blend),
    fld(bs, bs.enable_color_write_mask), fld(bs, bs.padding1), fld(bs, bs.padding2)
  ]
  check(abi_check_color_target_blend_state(csize_t(sizeof(bs)), addr bsF[0]), "SDL_GPUColorTargetBlendState", failures)

  var rs = default(SDL_GPURasterizerState)
  var rsF = [
    fld(rs, rs.fill_mode), fld(rs, rs.cull_mode), fld(rs, rs.front_face),
    fld(rs, rs.depth_bias_constant_factor), fld(rs, rs.depth_bias_clamp),
    fld(rs, rs.depth_bias_slope_factor), fld(rs, rs.enable_depth_bias),
    fld(rs, rs.enable_depth_clip), fld(rs, rs.padding1), fld(rs, rs.padding2)
  ]
  check(abi_check_rasterizer_state(csize_t(sizeof(rs)), addr rsF[0]), "SDL_GPURasterizerState", failures)

  var ms = default(SDL_GPUMultisampleState)
  var msF = [
    fld(ms, ms.sample_count), fld(ms, ms.sample_mask), fld(ms, ms.enable_mask),
    fld(ms, ms.enable_alpha_to_coverage), fld(ms, ms.padding2), fld(ms, ms.padding3)
  ]
  check(abi_check_multisample_state(csize_t(sizeof(ms)), addr msF[0]), "SDL_GPUMultisampleState", failures)

proc verifyPipelineStructs(failures: var int) =
  var ds = default(SDL_GPUDepthStencilState)
  var dsF = [
    fld(ds, ds.compare_op), fld(ds, ds.back_stencil_state), fld(ds, ds.front_stencil_state),
    fld(ds, ds.compare_mask), fld(ds, ds.write_mask), fld(ds, ds.enable_depth_test),
    fld(ds, ds.enable_depth_write), fld(ds, ds.enable_stencil_test),
    fld(ds, ds.padding1), fld(ds, ds.padding2), fld(ds, ds.padding3)
  ]
  check(abi_check_depth_stencil_state(csize_t(sizeof(ds)), addr dsF[0]), "SDL_GPUDepthStencilState", failures)

  var cd = default(SDL_GPUColorTargetDescription)
  var cdF = [fld(cd, cd.format), fld(cd, cd.blend_state)]
  check(abi_check_color_target_desc(csize_t(sizeof(cd)), addr cdF[0]), "SDL_GPUColorTargetDescription", failures)

  var ti = default(SDL_GPUGraphicsPipelineTargetInfo)
  var tiF = [
    fld(ti, ti.color_target_descriptions), fld(ti, ti.num_color_targets),
    fld(ti, ti.depth_stencil_format), fld(ti, ti.has_depth_stencil_target),
    fld(ti, ti.padding1), fld(ti, ti.padding2), fld(ti, ti.padding3)
  ]
  check(abi_check_pipeline_target_info(csize_t(sizeof(ti)), addr tiF[0]), "SDL_GPUGraphicsPipelineTargetInfo", failures)

  var gp = default(SDL_GPUGraphicsPipelineCreateInfo)
  var gpF = [
    fld(gp, gp.vertex_shader), fld(gp, gp.fragment_shader), fld(gp, gp.vertex_input_state),
    fld(gp, gp.primitive_type), fld(gp, gp.rasterizer_state), fld(gp, gp.multisample_state),
    fld(gp, gp.depth_stencil_state), fld(gp, gp.target_info), fld(gp, gp.props)
  ]
  check(abi_check_pipeline_create_info(csize_t(sizeof(gp)), addr gpF[0]), "SDL_GPUGraphicsPipelineCreateInfo", failures)

proc verifyResourceCreateInfoStructs(failures: var int) =
  var tx = default(SDL_GPUTextureCreateInfo)
  var txF = [
    fld(tx, tx.`type`), fld(tx, tx.format), fld(tx, tx.usage), fld(tx, tx.width),
    fld(tx, tx.height), fld(tx, tx.layer_count_or_depth), fld(tx, tx.num_levels),
    fld(tx, tx.sample_count), fld(tx, tx.props)
  ]
  check(abi_check_texture_create_info(csize_t(sizeof(tx)), addr txF[0]), "SDL_GPUTextureCreateInfo", failures)

  var sp = default(SDL_GPUSamplerCreateInfo)
  var spF = [
    fld(sp, sp.min_filter), fld(sp, sp.mag_filter), fld(sp, sp.mipmap_mode),
    fld(sp, sp.address_mode_u), fld(sp, sp.address_mode_v), fld(sp, sp.address_mode_w),
    fld(sp, sp.mip_lod_bias), fld(sp, sp.max_anisotropy), fld(sp, sp.compare_op),
    fld(sp, sp.min_lod), fld(sp, sp.max_lod), fld(sp, sp.enable_anisotropy),
    fld(sp, sp.enable_compare), fld(sp, sp.padding1), fld(sp, sp.padding2), fld(sp, sp.props)
  ]
  check(abi_check_sampler_create_info(csize_t(sizeof(sp)), addr spF[0]), "SDL_GPUSamplerCreateInfo", failures)

  var bf = default(SDL_GPUBufferCreateInfo)
  var bfF = [fld(bf, bf.usage), fld(bf, bf.size), fld(bf, bf.props)]
  check(abi_check_buffer_create_info(csize_t(sizeof(bf)), addr bfF[0]), "SDL_GPUBufferCreateInfo", failures)

  var tb = default(SDL_GPUTransferBufferCreateInfo)
  var tbF = [fld(tb, tb.usage), fld(tb, tb.size), fld(tb, tb.props)]
  check(abi_check_transfer_buffer_create_info(csize_t(sizeof(tb)), addr tbF[0]), "SDL_GPUTransferBufferCreateInfo", failures)

proc verifyPassAndTransferStructs(failures: var int) =
  var ct = default(SDL_GPUColorTargetInfo)
  var ctF = [
    fld(ct, ct.texture), fld(ct, ct.mip_level), fld(ct, ct.layer_or_depth_plane),
    fld(ct, ct.clear_color), fld(ct, ct.load_op), fld(ct, ct.store_op),
    fld(ct, ct.resolve_texture), fld(ct, ct.resolve_mip_level), fld(ct, ct.resolve_layer),
    fld(ct, ct.cycle), fld(ct, ct.cycle_resolve_texture), fld(ct, ct.padding1), fld(ct, ct.padding2)
  ]
  check(abi_check_color_target_info(csize_t(sizeof(ct)), addr ctF[0]), "SDL_GPUColorTargetInfo", failures)

  var dt = default(SDL_GPUDepthStencilTargetInfo)
  var dtF = [
    fld(dt, dt.texture), fld(dt, dt.clear_depth), fld(dt, dt.load_op), fld(dt, dt.store_op),
    fld(dt, dt.stencil_load_op), fld(dt, dt.stencil_store_op), fld(dt, dt.cycle),
    fld(dt, dt.clear_stencil), fld(dt, dt.mip_level), fld(dt, dt.layer)
  ]
  check(abi_check_depth_target_info(csize_t(sizeof(dt)), addr dtF[0]), "SDL_GPUDepthStencilTargetInfo", failures)

  var tt = default(SDL_GPUTextureTransferInfo)
  var ttF = [fld(tt, tt.transfer_buffer), fld(tt, tt.offset), fld(tt, tt.pixels_per_row), fld(tt, tt.rows_per_layer)]
  check(abi_check_tex_transfer_info(csize_t(sizeof(tt)), addr ttF[0]), "SDL_GPUTextureTransferInfo", failures)

  var tr = default(SDL_GPUTextureRegion)
  var trF = [
    fld(tr, tr.texture), fld(tr, tr.mip_level), fld(tr, tr.layer),
    fld(tr, tr.x), fld(tr, tr.y), fld(tr, tr.z), fld(tr, tr.w), fld(tr, tr.h), fld(tr, tr.d)
  ]
  check(abi_check_tex_region(csize_t(sizeof(tr)), addr trF[0]), "SDL_GPUTextureRegion", failures)

proc verifyBindingStructs(failures: var int) =
  var tl = default(SDL_GPUTransferBufferLocation)
  var tlF = [fld(tl, tl.transfer_buffer), fld(tl, tl.offset)]
  check(abi_check_transfer_buf_loc(csize_t(sizeof(tl)), addr tlF[0]), "SDL_GPUTransferBufferLocation", failures)

  var br = default(SDL_GPUBufferRegion)
  var brF = [fld(br, br.buffer), fld(br, br.offset), fld(br, br.size)]
  check(abi_check_buf_region(csize_t(sizeof(br)), addr brF[0]), "SDL_GPUBufferRegion", failures)

  var bb = default(SDL_GPUBufferBinding)
  var bbF = [fld(bb, bb.buffer), fld(bb, bb.offset)]
  check(abi_check_buf_binding(csize_t(sizeof(bb)), addr bbF[0]), "SDL_GPUBufferBinding", failures)

  var ts = default(SDL_GPUTextureSamplerBinding)
  var tsF = [fld(ts, ts.texture), fld(ts, ts.sampler)]
  check(abi_check_tex_sampler_binding(csize_t(sizeof(ts)), addr tsF[0]), "SDL_GPUTextureSamplerBinding", failures)

proc verifyOmittedFieldZeroInitA(failures: var int) =
  var smp = default(SDL_GPUSamplerCreateInfo)
  abi_poison_bytes(addr smp, csize_t(sizeof(smp)))
  smp = SDL_GPUSamplerCreateInfo(min_filter: SDL_GPU_FILTER_LINEAR)
  check(abi_verify_sampler_omitted_zero(addr smp), "zero-init omitted SDL_GPUSamplerCreateInfo", failures)

  abi_poison_bytes(addr smp, csize_t(sizeof(smp)))
  smp = SDL_GPUSamplerCreateInfo(
    min_filter: SDL_GPU_FILTER_LINEAR, mag_filter: SDL_GPU_FILTER_LINEAR,
    address_mode_u: SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
    address_mode_v: SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
    address_mode_w: SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
    mip_lod_bias: 0.5'f32, max_anisotropy: 4.0'f32,
    compare_op: SDL_GPU_COMPAREOP_LESS_OR_EQUAL,
    min_lod: 0.25'f32, max_lod: 8.0'f32,
    enable_anisotropy: true, enable_compare: true
  )
  check(abi_verify_sampler_compare_fields(addr smp), "compare-sampler SDL_GPUSamplerCreateInfo", failures)

  var rast = default(SDL_GPURasterizerState)
  abi_poison_bytes(addr rast, csize_t(sizeof(rast)))
  rast = SDL_GPURasterizerState(
    fill_mode: SDL_GPU_FILLMODE_FILL, cull_mode: SDL_GPU_CULLMODE_BACK,
    front_face: SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE, enable_depth_clip: true
  )
  check(abi_verify_rasterizer_omitted_zero(addr rast), "zero-init omitted SDL_GPURasterizerState", failures)

proc verifyOmittedFieldZeroInitB(failures: var int) =
  var ds = default(SDL_GPUDepthStencilState)
  abi_poison_bytes(addr ds, csize_t(sizeof(ds)))
  ds = SDL_GPUDepthStencilState(
    compare_op: SDL_GPU_COMPAREOP_LESS, enable_depth_test: true,
    enable_depth_write: true, enable_stencil_test: false
  )
  check(abi_verify_depth_stencil_omitted_zero(addr ds), "zero-init omitted SDL_GPUDepthStencilState", failures)

  var pipe = default(SDL_GPUGraphicsPipelineCreateInfo)
  abi_poison_bytes(addr pipe, csize_t(sizeof(pipe)))
  pipe = default(SDL_GPUGraphicsPipelineCreateInfo)
  check(abi_verify_pipeline_omitted_zero(addr pipe), "zero-init default SDL_GPUGraphicsPipelineCreateInfo", failures)

  var cdesc = default(SDL_GPUColorTargetDescription)
  abi_poison_bytes(addr cdesc, csize_t(sizeof(cdesc)))
  cdesc = SDL_GPUColorTargetDescription(format: SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM)
  check(abi_verify_color_target_desc_omitted_zero(addr cdesc), "zero-init omitted SDL_GPUColorTargetDescription", failures)

  var ct = default(SDL_GPUColorTargetInfo)
  abi_poison_bytes(addr ct, csize_t(sizeof(ct)))
  ct = SDL_GPUColorTargetInfo(load_op: SDL_GPU_LOADOP_CLEAR, store_op: SDL_GPU_STOREOP_STORE, cycle: true)
  check(abi_verify_color_target_info_omitted_zero(addr ct), "zero-init omitted SDL_GPUColorTargetInfo", failures)

  var dt = default(SDL_GPUDepthStencilTargetInfo)
  abi_poison_bytes(addr dt, csize_t(sizeof(dt)))
  dt = SDL_GPUDepthStencilTargetInfo(
    clear_depth: 1.0'f32, load_op: SDL_GPU_LOADOP_CLEAR, store_op: SDL_GPU_STOREOP_STORE,
    stencil_load_op: SDL_GPU_LOADOP_DONT_CARE, stencil_store_op: SDL_GPU_STOREOP_DONT_CARE, cycle: true
  )
  check(abi_verify_depth_target_info_omitted_zero(addr dt), "zero-init omitted SDL_GPUDepthStencilTargetInfo", failures)

proc main() =
  var failures = 0
  verifyShaderAndVertexStructs(failures)
  verifyPipelineSubStateStructs(failures)
  verifyPipelineStructs(failures)
  verifyResourceCreateInfoStructs(failures)
  verifyPassAndTransferStructs(failures)
  verifyBindingStructs(failures)
  verifyOmittedFieldZeroInitA(failures)
  verifyOmittedFieldZeroInitB(failures)
  if failures > 0:
    echo "SDL3 GPU ABI TEST FAILED: ", failures, " failure(s)"
    quit(1)
  echo "ALL 24 SDL_GPU STRUCT LAYOUTS + 8 ZERO-INIT/COMPARE CHECKS PASSED!"

main()
