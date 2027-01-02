/* C-side SDL 3.4.22 ABI verification helper for tests/test_sdl3_abi.nim.
 * Independently compiles against <SDL3/SDL.h> (pinned SDL 3.4.22) and compares
 * sizeof(T), offsetof(T, field), and sizeof(field) against Nimony's layout,
 * plus verifies omitted-field zero-initialization after 0xA5 stack poisoning. */

#include <SDL3/SDL.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct AbiFieldLayout {
  size_t offset;
  size_t size;
} AbiFieldLayout;

static int abi_check_struct_fields(const char* sname,
                                   size_t nim_size, size_t c_size,
                                   const AbiFieldLayout* nim_fields,
                                   const AbiFieldLayout* c_fields,
                                   const char* const* fnames,
                                   size_t nfields) {
  int ok = 1;
  if (nim_size != c_size) {
    fprintf(stderr, "ABI FAIL [%s]: sizeof Nim=%zu != C=%zu\n", sname, nim_size, c_size);
    ok = 0;
  }
  for (size_t i = 0; i < nfields; ++i) {
    if (nim_fields[i].offset != c_fields[i].offset ||
        nim_fields[i].size != c_fields[i].size) {
      fprintf(stderr,
              "ABI FAIL [%s.%s]: Nim(off=%zu,size=%zu) != C(off=%zu,size=%zu)\n",
              sname, fnames[i],
              nim_fields[i].offset, nim_fields[i].size,
              c_fields[i].offset, c_fields[i].size);
      ok = 0;
    }
  }
  return ok;
}

#define FL(T, f) { offsetof(T, f), sizeof(((T*)0)->f) }

int abi_check_shader_create_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUShaderCreateInfo, code_size),
    FL(SDL_GPUShaderCreateInfo, code),
    FL(SDL_GPUShaderCreateInfo, entrypoint),
    FL(SDL_GPUShaderCreateInfo, format),
    FL(SDL_GPUShaderCreateInfo, stage),
    FL(SDL_GPUShaderCreateInfo, num_samplers),
    FL(SDL_GPUShaderCreateInfo, num_storage_textures),
    FL(SDL_GPUShaderCreateInfo, num_storage_buffers),
    FL(SDL_GPUShaderCreateInfo, num_uniform_buffers),
    FL(SDL_GPUShaderCreateInfo, props),
  };
  const char* const fn[] = {
    "code_size", "code", "entrypoint", "format", "stage",
    "num_samplers", "num_storage_textures", "num_storage_buffers",
    "num_uniform_buffers", "props"
  };
  return abi_check_struct_fields("SDL_GPUShaderCreateInfo", nim_size,
      sizeof(SDL_GPUShaderCreateInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_vertex_buffer_desc(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUVertexBufferDescription, slot),
    FL(SDL_GPUVertexBufferDescription, pitch),
    FL(SDL_GPUVertexBufferDescription, input_rate),
    FL(SDL_GPUVertexBufferDescription, instance_step_rate),
  };
  const char* const fn[] = { "slot", "pitch", "input_rate", "instance_step_rate" };
  return abi_check_struct_fields("SDL_GPUVertexBufferDescription", nim_size,
      sizeof(SDL_GPUVertexBufferDescription), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_vertex_attr(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUVertexAttribute, location),
    FL(SDL_GPUVertexAttribute, buffer_slot),
    FL(SDL_GPUVertexAttribute, format),
    FL(SDL_GPUVertexAttribute, offset),
  };
  const char* const fn[] = { "location", "buffer_slot", "format", "offset" };
  return abi_check_struct_fields("SDL_GPUVertexAttribute", nim_size,
      sizeof(SDL_GPUVertexAttribute), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_vertex_input_state(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUVertexInputState, vertex_buffer_descriptions),
    FL(SDL_GPUVertexInputState, num_vertex_buffers),
    FL(SDL_GPUVertexInputState, vertex_attributes),
    FL(SDL_GPUVertexInputState, num_vertex_attributes),
  };
  const char* const fn[] = {
    "vertex_buffer_descriptions", "num_vertex_buffers",
    "vertex_attributes", "num_vertex_attributes"
  };
  return abi_check_struct_fields("SDL_GPUVertexInputState", nim_size,
      sizeof(SDL_GPUVertexInputState), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_stencil_op_state(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUStencilOpState, fail_op),
    FL(SDL_GPUStencilOpState, pass_op),
    FL(SDL_GPUStencilOpState, depth_fail_op),
    FL(SDL_GPUStencilOpState, compare_op),
  };
  const char* const fn[] = { "fail_op", "pass_op", "depth_fail_op", "compare_op" };
  return abi_check_struct_fields("SDL_GPUStencilOpState", nim_size,
      sizeof(SDL_GPUStencilOpState), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_color_target_blend_state(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUColorTargetBlendState, src_color_blendfactor),
    FL(SDL_GPUColorTargetBlendState, dst_color_blendfactor),
    FL(SDL_GPUColorTargetBlendState, color_blend_op),
    FL(SDL_GPUColorTargetBlendState, src_alpha_blendfactor),
    FL(SDL_GPUColorTargetBlendState, dst_alpha_blendfactor),
    FL(SDL_GPUColorTargetBlendState, alpha_blend_op),
    FL(SDL_GPUColorTargetBlendState, color_write_mask),
    FL(SDL_GPUColorTargetBlendState, enable_blend),
    FL(SDL_GPUColorTargetBlendState, enable_color_write_mask),
    FL(SDL_GPUColorTargetBlendState, padding1),
    FL(SDL_GPUColorTargetBlendState, padding2),
  };
  const char* const fn[] = {
    "src_color_blendfactor", "dst_color_blendfactor", "color_blend_op",
    "src_alpha_blendfactor", "dst_alpha_blendfactor", "alpha_blend_op",
    "color_write_mask", "enable_blend", "enable_color_write_mask",
    "padding1", "padding2"
  };
  return abi_check_struct_fields("SDL_GPUColorTargetBlendState", nim_size,
      sizeof(SDL_GPUColorTargetBlendState), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_rasterizer_state(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPURasterizerState, fill_mode),
    FL(SDL_GPURasterizerState, cull_mode),
    FL(SDL_GPURasterizerState, front_face),
    FL(SDL_GPURasterizerState, depth_bias_constant_factor),
    FL(SDL_GPURasterizerState, depth_bias_clamp),
    FL(SDL_GPURasterizerState, depth_bias_slope_factor),
    FL(SDL_GPURasterizerState, enable_depth_bias),
    FL(SDL_GPURasterizerState, enable_depth_clip),
    FL(SDL_GPURasterizerState, padding1),
    FL(SDL_GPURasterizerState, padding2),
  };
  const char* const fn[] = {
    "fill_mode", "cull_mode", "front_face",
    "depth_bias_constant_factor", "depth_bias_clamp", "depth_bias_slope_factor",
    "enable_depth_bias", "enable_depth_clip", "padding1", "padding2"
  };
  return abi_check_struct_fields("SDL_GPURasterizerState", nim_size,
      sizeof(SDL_GPURasterizerState), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_multisample_state(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUMultisampleState, sample_count),
    FL(SDL_GPUMultisampleState, sample_mask),
    FL(SDL_GPUMultisampleState, enable_mask),
    FL(SDL_GPUMultisampleState, enable_alpha_to_coverage),
    FL(SDL_GPUMultisampleState, padding2),
    FL(SDL_GPUMultisampleState, padding3),
  };
  const char* const fn[] = {
    "sample_count", "sample_mask", "enable_mask",
    "enable_alpha_to_coverage", "padding2", "padding3"
  };
  return abi_check_struct_fields("SDL_GPUMultisampleState", nim_size,
      sizeof(SDL_GPUMultisampleState), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_depth_stencil_state(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUDepthStencilState, compare_op),
    FL(SDL_GPUDepthStencilState, back_stencil_state),
    FL(SDL_GPUDepthStencilState, front_stencil_state),
    FL(SDL_GPUDepthStencilState, compare_mask),
    FL(SDL_GPUDepthStencilState, write_mask),
    FL(SDL_GPUDepthStencilState, enable_depth_test),
    FL(SDL_GPUDepthStencilState, enable_depth_write),
    FL(SDL_GPUDepthStencilState, enable_stencil_test),
    FL(SDL_GPUDepthStencilState, padding1),
    FL(SDL_GPUDepthStencilState, padding2),
    FL(SDL_GPUDepthStencilState, padding3),
  };
  const char* const fn[] = {
    "compare_op", "back_stencil_state", "front_stencil_state",
    "compare_mask", "write_mask",
    "enable_depth_test", "enable_depth_write", "enable_stencil_test",
    "padding1", "padding2", "padding3"
  };
  return abi_check_struct_fields("SDL_GPUDepthStencilState", nim_size,
      sizeof(SDL_GPUDepthStencilState), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_color_target_desc(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUColorTargetDescription, format),
    FL(SDL_GPUColorTargetDescription, blend_state),
  };
  const char* const fn[] = { "format", "blend_state" };
  return abi_check_struct_fields("SDL_GPUColorTargetDescription", nim_size,
      sizeof(SDL_GPUColorTargetDescription), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_pipeline_target_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUGraphicsPipelineTargetInfo, color_target_descriptions),
    FL(SDL_GPUGraphicsPipelineTargetInfo, num_color_targets),
    FL(SDL_GPUGraphicsPipelineTargetInfo, depth_stencil_format),
    FL(SDL_GPUGraphicsPipelineTargetInfo, has_depth_stencil_target),
    FL(SDL_GPUGraphicsPipelineTargetInfo, padding1),
    FL(SDL_GPUGraphicsPipelineTargetInfo, padding2),
    FL(SDL_GPUGraphicsPipelineTargetInfo, padding3),
  };
  const char* const fn[] = {
    "color_target_descriptions", "num_color_targets",
    "depth_stencil_format", "has_depth_stencil_target",
    "padding1", "padding2", "padding3"
  };
  return abi_check_struct_fields("SDL_GPUGraphicsPipelineTargetInfo", nim_size,
      sizeof(SDL_GPUGraphicsPipelineTargetInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_pipeline_create_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUGraphicsPipelineCreateInfo, vertex_shader),
    FL(SDL_GPUGraphicsPipelineCreateInfo, fragment_shader),
    FL(SDL_GPUGraphicsPipelineCreateInfo, vertex_input_state),
    FL(SDL_GPUGraphicsPipelineCreateInfo, primitive_type),
    FL(SDL_GPUGraphicsPipelineCreateInfo, rasterizer_state),
    FL(SDL_GPUGraphicsPipelineCreateInfo, multisample_state),
    FL(SDL_GPUGraphicsPipelineCreateInfo, depth_stencil_state),
    FL(SDL_GPUGraphicsPipelineCreateInfo, target_info),
    FL(SDL_GPUGraphicsPipelineCreateInfo, props),
  };
  const char* const fn[] = {
    "vertex_shader", "fragment_shader", "vertex_input_state",
    "primitive_type", "rasterizer_state", "multisample_state",
    "depth_stencil_state", "target_info", "props"
  };
  return abi_check_struct_fields("SDL_GPUGraphicsPipelineCreateInfo", nim_size,
      sizeof(SDL_GPUGraphicsPipelineCreateInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_texture_create_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUTextureCreateInfo, type),
    FL(SDL_GPUTextureCreateInfo, format),
    FL(SDL_GPUTextureCreateInfo, usage),
    FL(SDL_GPUTextureCreateInfo, width),
    FL(SDL_GPUTextureCreateInfo, height),
    FL(SDL_GPUTextureCreateInfo, layer_count_or_depth),
    FL(SDL_GPUTextureCreateInfo, num_levels),
    FL(SDL_GPUTextureCreateInfo, sample_count),
    FL(SDL_GPUTextureCreateInfo, props),
  };
  const char* const fn[] = {
    "type", "format", "usage", "width", "height",
    "layer_count_or_depth", "num_levels", "sample_count", "props"
  };
  return abi_check_struct_fields("SDL_GPUTextureCreateInfo", nim_size,
      sizeof(SDL_GPUTextureCreateInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_sampler_create_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUSamplerCreateInfo, min_filter),
    FL(SDL_GPUSamplerCreateInfo, mag_filter),
    FL(SDL_GPUSamplerCreateInfo, mipmap_mode),
    FL(SDL_GPUSamplerCreateInfo, address_mode_u),
    FL(SDL_GPUSamplerCreateInfo, address_mode_v),
    FL(SDL_GPUSamplerCreateInfo, address_mode_w),
    FL(SDL_GPUSamplerCreateInfo, mip_lod_bias),
    FL(SDL_GPUSamplerCreateInfo, max_anisotropy),
    FL(SDL_GPUSamplerCreateInfo, compare_op),
    FL(SDL_GPUSamplerCreateInfo, min_lod),
    FL(SDL_GPUSamplerCreateInfo, max_lod),
    FL(SDL_GPUSamplerCreateInfo, enable_anisotropy),
    FL(SDL_GPUSamplerCreateInfo, enable_compare),
    FL(SDL_GPUSamplerCreateInfo, padding1),
    FL(SDL_GPUSamplerCreateInfo, padding2),
    FL(SDL_GPUSamplerCreateInfo, props),
  };
  const char* const fn[] = {
    "min_filter", "mag_filter", "mipmap_mode",
    "address_mode_u", "address_mode_v", "address_mode_w",
    "mip_lod_bias", "max_anisotropy", "compare_op",
    "min_lod", "max_lod", "enable_anisotropy", "enable_compare",
    "padding1", "padding2", "props"
  };
  return abi_check_struct_fields("SDL_GPUSamplerCreateInfo", nim_size,
      sizeof(SDL_GPUSamplerCreateInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_buffer_create_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUBufferCreateInfo, usage),
    FL(SDL_GPUBufferCreateInfo, size),
    FL(SDL_GPUBufferCreateInfo, props),
  };
  const char* const fn[] = { "usage", "size", "props" };
  return abi_check_struct_fields("SDL_GPUBufferCreateInfo", nim_size,
      sizeof(SDL_GPUBufferCreateInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_transfer_buffer_create_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUTransferBufferCreateInfo, usage),
    FL(SDL_GPUTransferBufferCreateInfo, size),
    FL(SDL_GPUTransferBufferCreateInfo, props),
  };
  const char* const fn[] = { "usage", "size", "props" };
  return abi_check_struct_fields("SDL_GPUTransferBufferCreateInfo", nim_size,
      sizeof(SDL_GPUTransferBufferCreateInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_color_target_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUColorTargetInfo, texture),
    FL(SDL_GPUColorTargetInfo, mip_level),
    FL(SDL_GPUColorTargetInfo, layer_or_depth_plane),
    FL(SDL_GPUColorTargetInfo, clear_color),
    FL(SDL_GPUColorTargetInfo, load_op),
    FL(SDL_GPUColorTargetInfo, store_op),
    FL(SDL_GPUColorTargetInfo, resolve_texture),
    FL(SDL_GPUColorTargetInfo, resolve_mip_level),
    FL(SDL_GPUColorTargetInfo, resolve_layer),
    FL(SDL_GPUColorTargetInfo, cycle),
    FL(SDL_GPUColorTargetInfo, cycle_resolve_texture),
    FL(SDL_GPUColorTargetInfo, padding1),
    FL(SDL_GPUColorTargetInfo, padding2),
  };
  const char* const fn[] = {
    "texture", "mip_level", "layer_or_depth_plane", "clear_color",
    "load_op", "store_op", "resolve_texture", "resolve_mip_level",
    "resolve_layer", "cycle", "cycle_resolve_texture", "padding1", "padding2"
  };
  return abi_check_struct_fields("SDL_GPUColorTargetInfo", nim_size,
      sizeof(SDL_GPUColorTargetInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_depth_target_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUDepthStencilTargetInfo, texture),
    FL(SDL_GPUDepthStencilTargetInfo, clear_depth),
    FL(SDL_GPUDepthStencilTargetInfo, load_op),
    FL(SDL_GPUDepthStencilTargetInfo, store_op),
    FL(SDL_GPUDepthStencilTargetInfo, stencil_load_op),
    FL(SDL_GPUDepthStencilTargetInfo, stencil_store_op),
    FL(SDL_GPUDepthStencilTargetInfo, cycle),
    FL(SDL_GPUDepthStencilTargetInfo, clear_stencil),
    FL(SDL_GPUDepthStencilTargetInfo, mip_level),
    FL(SDL_GPUDepthStencilTargetInfo, layer),
  };
  const char* const fn[] = {
    "texture", "clear_depth", "load_op", "store_op",
    "stencil_load_op", "stencil_store_op", "cycle",
    "clear_stencil", "mip_level", "layer"
  };
  return abi_check_struct_fields("SDL_GPUDepthStencilTargetInfo", nim_size,
      sizeof(SDL_GPUDepthStencilTargetInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_tex_transfer_info(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUTextureTransferInfo, transfer_buffer),
    FL(SDL_GPUTextureTransferInfo, offset),
    FL(SDL_GPUTextureTransferInfo, pixels_per_row),
    FL(SDL_GPUTextureTransferInfo, rows_per_layer),
  };
  const char* const fn[] = {
    "transfer_buffer", "offset", "pixels_per_row", "rows_per_layer"
  };
  return abi_check_struct_fields("SDL_GPUTextureTransferInfo", nim_size,
      sizeof(SDL_GPUTextureTransferInfo), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_tex_region(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUTextureRegion, texture),
    FL(SDL_GPUTextureRegion, mip_level),
    FL(SDL_GPUTextureRegion, layer),
    FL(SDL_GPUTextureRegion, x),
    FL(SDL_GPUTextureRegion, y),
    FL(SDL_GPUTextureRegion, z),
    FL(SDL_GPUTextureRegion, w),
    FL(SDL_GPUTextureRegion, h),
    FL(SDL_GPUTextureRegion, d),
  };
  const char* const fn[] = {
    "texture", "mip_level", "layer", "x", "y", "z", "w", "h", "d"
  };
  return abi_check_struct_fields("SDL_GPUTextureRegion", nim_size,
      sizeof(SDL_GPUTextureRegion), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_transfer_buf_loc(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUTransferBufferLocation, transfer_buffer),
    FL(SDL_GPUTransferBufferLocation, offset),
  };
  const char* const fn[] = { "transfer_buffer", "offset" };
  return abi_check_struct_fields("SDL_GPUTransferBufferLocation", nim_size,
      sizeof(SDL_GPUTransferBufferLocation), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_buf_region(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUBufferRegion, buffer),
    FL(SDL_GPUBufferRegion, offset),
    FL(SDL_GPUBufferRegion, size),
  };
  const char* const fn[] = { "buffer", "offset", "size" };
  return abi_check_struct_fields("SDL_GPUBufferRegion", nim_size,
      sizeof(SDL_GPUBufferRegion), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_buf_binding(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUBufferBinding, buffer),
    FL(SDL_GPUBufferBinding, offset),
  };
  const char* const fn[] = { "buffer", "offset" };
  return abi_check_struct_fields("SDL_GPUBufferBinding", nim_size,
      sizeof(SDL_GPUBufferBinding), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

int abi_check_tex_sampler_binding(size_t nim_size, const AbiFieldLayout* nf) {
  const AbiFieldLayout cf[] = {
    FL(SDL_GPUTextureSamplerBinding, texture),
    FL(SDL_GPUTextureSamplerBinding, sampler),
  };
  const char* const fn[] = { "texture", "sampler" };
  return abi_check_struct_fields("SDL_GPUTextureSamplerBinding", nim_size,
      sizeof(SDL_GPUTextureSamplerBinding), nf, cf, fn, sizeof(cf)/sizeof(cf[0]));
}

/* Runtime poisoning + zero-initialization verification */

void abi_poison_bytes(void* p, size_t n) {
  memset(p, 0xA5, n);
}

int abi_verify_sampler_omitted_zero(const SDL_GPUSamplerCreateInfo* s) {
  return s->min_filter == SDL_GPU_FILTER_LINEAR &&
         s->mag_filter == SDL_GPU_FILTER_NEAREST &&
         s->mipmap_mode == SDL_GPU_SAMPLERMIPMAPMODE_NEAREST &&
         s->address_mode_u == SDL_GPU_SAMPLERADDRESSMODE_REPEAT &&
         s->address_mode_v == SDL_GPU_SAMPLERADDRESSMODE_REPEAT &&
         s->address_mode_w == SDL_GPU_SAMPLERADDRESSMODE_REPEAT &&
         s->mip_lod_bias == 0.0f &&
         s->max_anisotropy == 0.0f &&
         s->compare_op == SDL_GPU_COMPAREOP_INVALID &&
         s->min_lod == 0.0f &&
         s->max_lod == 0.0f &&
         s->enable_anisotropy == false &&
         s->enable_compare == false &&
         s->padding1 == 0 &&
         s->padding2 == 0 &&
         s->props == 0;
}

int abi_verify_sampler_compare_fields(const SDL_GPUSamplerCreateInfo* s) {
  return s->min_filter == SDL_GPU_FILTER_LINEAR &&
         s->mag_filter == SDL_GPU_FILTER_LINEAR &&
         s->address_mode_u == SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE &&
         s->address_mode_v == SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE &&
         s->address_mode_w == SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE &&
         s->mip_lod_bias == 0.5f &&
         s->max_anisotropy == 4.0f &&
         s->compare_op == SDL_GPU_COMPAREOP_LESS_OR_EQUAL &&
         s->min_lod == 0.25f &&
         s->max_lod == 8.0f &&
         s->enable_anisotropy == true &&
         s->enable_compare == true &&
         s->padding1 == 0 &&
         s->padding2 == 0 &&
         s->props == 0;
}

int abi_verify_rasterizer_omitted_zero(const SDL_GPURasterizerState* r) {
  return r->fill_mode == SDL_GPU_FILLMODE_FILL &&
         r->cull_mode == SDL_GPU_CULLMODE_BACK &&
         r->front_face == SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE &&
         r->depth_bias_constant_factor == 0.0f &&
         r->depth_bias_clamp == 0.0f &&
         r->depth_bias_slope_factor == 0.0f &&
         r->enable_depth_bias == false &&
         r->enable_depth_clip == true &&
         r->padding1 == 0 &&
         r->padding2 == 0;
}

int abi_verify_depth_stencil_omitted_zero(const SDL_GPUDepthStencilState* d) {
  return d->compare_op == SDL_GPU_COMPAREOP_LESS &&
         d->back_stencil_state.fail_op == 0 &&
         d->back_stencil_state.pass_op == 0 &&
         d->back_stencil_state.depth_fail_op == 0 &&
         d->back_stencil_state.compare_op == 0 &&
         d->front_stencil_state.fail_op == 0 &&
         d->front_stencil_state.pass_op == 0 &&
         d->front_stencil_state.depth_fail_op == 0 &&
         d->front_stencil_state.compare_op == 0 &&
         d->compare_mask == 0 &&
         d->write_mask == 0 &&
         d->enable_depth_test == true &&
         d->enable_depth_write == true &&
         d->enable_stencil_test == false &&
         d->padding1 == 0 &&
         d->padding2 == 0 &&
         d->padding3 == 0;
}

int abi_verify_pipeline_omitted_zero(const SDL_GPUGraphicsPipelineCreateInfo* p) {
  return p->vertex_shader == NULL &&
         p->fragment_shader == NULL &&
         p->vertex_input_state.vertex_buffer_descriptions == NULL &&
         p->vertex_input_state.num_vertex_buffers == 0 &&
         p->vertex_input_state.vertex_attributes == NULL &&
         p->vertex_input_state.num_vertex_attributes == 0 &&
         p->primitive_type == 0 &&
         p->rasterizer_state.enable_depth_bias == false &&
         p->rasterizer_state.depth_bias_slope_factor == 0.0f &&
         p->multisample_state.sample_count == SDL_GPU_SAMPLECOUNT_1 &&
         p->multisample_state.sample_mask == 0 &&
         p->multisample_state.enable_mask == false &&
         p->multisample_state.enable_alpha_to_coverage == false &&
         p->multisample_state.padding2 == 0 &&
         p->multisample_state.padding3 == 0 &&
         p->depth_stencil_state.compare_mask == 0 &&
         p->depth_stencil_state.write_mask == 0 &&
         p->target_info.color_target_descriptions == NULL &&
         p->target_info.num_color_targets == 0 &&
         p->target_info.has_depth_stencil_target == false &&
         p->target_info.padding1 == 0 &&
         p->target_info.padding2 == 0 &&
         p->target_info.padding3 == 0 &&
         p->props == 0;
}

int abi_verify_color_target_desc_omitted_zero(const SDL_GPUColorTargetDescription* d) {
  const SDL_GPUColorTargetBlendState* b = &d->blend_state;
  return d->format == SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM &&
         b->src_color_blendfactor == 0 &&
         b->dst_color_blendfactor == 0 &&
         b->color_blend_op == 0 &&
         b->src_alpha_blendfactor == 0 &&
         b->dst_alpha_blendfactor == 0 &&
         b->alpha_blend_op == 0 &&
         b->color_write_mask == 0 &&
         b->enable_blend == false &&
         b->enable_color_write_mask == false &&
         b->padding1 == 0 &&
         b->padding2 == 0;
}

int abi_verify_color_target_info_omitted_zero(const SDL_GPUColorTargetInfo* c) {
  return c->texture == NULL &&
         c->mip_level == 0 &&
         c->layer_or_depth_plane == 0 &&
         c->clear_color.r == 0.0f &&
         c->load_op == SDL_GPU_LOADOP_CLEAR &&
         c->store_op == SDL_GPU_STOREOP_STORE &&
         c->resolve_texture == NULL &&
         c->resolve_mip_level == 0 &&
         c->resolve_layer == 0 &&
         c->cycle == true &&
         c->cycle_resolve_texture == false &&
         c->padding1 == 0 &&
         c->padding2 == 0;
}

int abi_verify_depth_target_info_omitted_zero(const SDL_GPUDepthStencilTargetInfo* d) {
  return d->texture == NULL &&
         d->clear_depth == 1.0f &&
         d->load_op == SDL_GPU_LOADOP_CLEAR &&
         d->store_op == SDL_GPU_STOREOP_STORE &&
         d->stencil_load_op == SDL_GPU_LOADOP_DONT_CARE &&
         d->stencil_store_op == SDL_GPU_STOREOP_DONT_CARE &&
         d->cycle == true &&
         d->clear_stencil == 0 &&
         d->mip_level == 0 &&
         d->layer == 0;
}
