/* Thin C-ABI shim over single-header cgltf.h (MIT).
 * Unpacks named articulated glTF 2.0 nodes ("Hull", "Turret", "Barrel") into
 * flat interleaved 9-float (36 B) vertices: (pos.xyz, normal.xyz, color.rgb)
 * matching tank_client.nim's meshPipe vertex layout.
 * Vertices with COLOR_0.a < 0.5 receive team tint multiplication so a single
 * .glb renders both P1 (Olive) and P2 (Cobalt) while preserving dark gunmetal
 * tracks and bright headlights.
 *
 * Strict validation policy (issue #102):
 * - Rejects malformed files, failed buffer loads, cgltf_validate failures,
 *   unsupported (non-triangle) primitive modes (no silent skipping), missing
 *   or non-VEC3/non-FLOAT POSITION, invalid NORMAL/COLOR_0/indices accessors,
 *   sparse/unbacked accessors, out-of-bounds indices, non-finite coordinates,
 *   vertex-count/byte-size overflows, and allocation failures.
 * - Never returns partial vertices on error: frees partial storage and sets
 *   *outVerts = NULL, *outVertCount = 0. */

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef enum TankGltfStatus {
  TANK_GLTF_OK = 0,
  TANK_GLTF_ERR_ARGS = 1,
  TANK_GLTF_ERR_PARSE = 2,
  TANK_GLTF_ERR_BUFFERS = 3,
  TANK_GLTF_ERR_VALIDATE = 4,
  TANK_GLTF_ERR_NODE_NOT_FOUND = 5,
  TANK_GLTF_ERR_UNSUPPORTED_PRIMITIVE = 6,
  TANK_GLTF_ERR_INVALID_ATTRIBUTE = 7,
  TANK_GLTF_ERR_INVALID_INDICES = 8,
  TANK_GLTF_ERR_OVERFLOW = 9,
  TANK_GLTF_ERR_ALLOC = 10,
  TANK_GLTF_ERR_EMPTY = 11
} TankGltfStatus;

/* Guarantees vcount <= UINT32_MAX, vcount * 9 <= INT32_MAX, and
 * vcount * 9 * sizeof(float) <= UINT32_MAX for GPU buffer uploads. */
#define TANK_GLTF_DEFAULT_MAX_VERTS ((size_t)(UINT32_MAX / (9u * sizeof(float))))

#ifdef TANK_GLTF_TEST_HOOKS
static int g_test_alloc_fail_after = -1;
static int g_test_alloc_calls = 0;
static size_t g_test_max_verts = 0;

void tank_gltf_test_reset_hooks(void) {
  g_test_alloc_fail_after = -1;
  g_test_alloc_calls = 0;
  g_test_max_verts = 0;
}

void tank_gltf_test_set_alloc_fail_after(int fail_after_calls) {
  g_test_alloc_fail_after = fail_after_calls;
  g_test_alloc_calls = 0;
}

void tank_gltf_test_set_max_verts(size_t max_verts) {
  g_test_max_verts = max_verts;
}

static void* tank_gltf_realloc(void* p, size_t n) {
  if (g_test_alloc_fail_after >= 0 && g_test_alloc_calls >= g_test_alloc_fail_after) {
    return NULL;
  }
  g_test_alloc_calls += 1;
  return realloc(p, n);
}

static size_t tank_gltf_max_verts(void) {
  return g_test_max_verts > 0 ? g_test_max_verts : TANK_GLTF_DEFAULT_MAX_VERTS;
}
#else
#define tank_gltf_realloc(p, n) realloc((p), (n))
#define tank_gltf_max_verts() TANK_GLTF_DEFAULT_MAX_VERTS
#endif

static int is_finite_f32(float x) {
  uint32_t bits = 0;
  memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) != 0x7f800000u;
}

static int is_finite_vec3(const float v[3]) {
  return is_finite_f32(v[0]) && is_finite_f32(v[1]) && is_finite_f32(v[2]);
}

static int validate_accessor_bounds(const cgltf_accessor* acc) {
  if (!acc || acc->is_sparse || acc->count == 0) return 0;
  const cgltf_buffer_view* bv = acc->buffer_view;
  if (!bv || !bv->buffer || !bv->buffer->data) return 0;
  if (bv->offset > bv->buffer->size || bv->size > bv->buffer->size - bv->offset) return 0;
  cgltf_size elem_size = cgltf_calc_size(acc->type, acc->component_type);
  if (elem_size == 0) return 0;
  cgltf_size stride = acc->stride ? acc->stride : elem_size;
  if (stride < elem_size) return 0;
  if (acc->offset > bv->size || (bv->size - acc->offset) < elem_size) return 0;
  cgltf_size avail_tail = bv->size - acc->offset - elem_size;
  if ((acc->count - 1) > (avail_tail / stride)) return 0;
  return 1;
}

typedef struct PrimAccessors {
  const cgltf_accessor* pos;
  const cgltf_accessor* nrm;
  const cgltf_accessor* col;
  const cgltf_accessor* idx;
  cgltf_size vert_attr_count;
  cgltf_size draw_count;
} PrimAccessors;

static int validate_primitive(const cgltf_primitive* prim, PrimAccessors* out) {
  memset(out, 0, sizeof(*out));
  if (prim->type != cgltf_primitive_type_triangles) {
    return TANK_GLTF_ERR_UNSUPPORTED_PRIMITIVE;
  }
  if (prim->attributes_count == 0) {
    return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
  }

  for (cgltf_size a = 0; a < prim->attributes_count; ++a) {
    const cgltf_attribute* attr = &prim->attributes[a];
    if (!attr->data || attr->data->count == 0) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
    if (attr->type == cgltf_attribute_type_position) {
      if (out->pos) return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
      out->pos = attr->data;
    } else if (attr->type == cgltf_attribute_type_normal) {
      if (out->nrm) return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
      out->nrm = attr->data;
    } else if (attr->type == cgltf_attribute_type_color && attr->index == 0) {
      if (out->col) return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
      out->col = attr->data;
    }
  }

  if (!out->pos) return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
  if (out->pos->type != cgltf_type_vec3 ||
      out->pos->component_type != cgltf_component_type_r_32f ||
      out->pos->normalized ||
      !validate_accessor_bounds(out->pos)) {
    return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
  }

  cgltf_size vcnt = out->pos->count;
  for (cgltf_size a = 0; a < prim->attributes_count; ++a) {
    if (prim->attributes[a].data->count != vcnt) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
  }

  if (out->nrm) {
    if (out->nrm->type != cgltf_type_vec3 ||
        out->nrm->component_type != cgltf_component_type_r_32f ||
        out->nrm->normalized ||
        !validate_accessor_bounds(out->nrm)) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
  }

  if (out->col) {
    int ok_type = (out->col->type == cgltf_type_vec3 || out->col->type == cgltf_type_vec4);
    int ok_comp = (out->col->component_type == cgltf_component_type_r_32f) ||
                  ((out->col->component_type == cgltf_component_type_r_8u ||
                    out->col->component_type == cgltf_component_type_r_16u) &&
                   out->col->normalized);
    if (!ok_type || !ok_comp || !validate_accessor_bounds(out->col)) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
  }

  out->vert_attr_count = vcnt;
  if (prim->indices) {
    const cgltf_accessor* idx = prim->indices;
    int ok_icomp = (idx->component_type == cgltf_component_type_r_8u ||
                    idx->component_type == cgltf_component_type_r_16u ||
                    idx->component_type == cgltf_component_type_r_32u);
    if (!ok_icomp ||
        idx->type != cgltf_type_scalar ||
        idx->normalized ||
        !validate_accessor_bounds(idx) ||
        idx->stride != cgltf_component_size(idx->component_type) ||
        (idx->count % 3) != 0) {
      return TANK_GLTF_ERR_INVALID_INDICES;
    }
    out->idx = idx;
    out->draw_count = idx->count;
  } else {
    if ((vcnt % 3) != 0) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
    out->draw_count = vcnt;
  }
  return TANK_GLTF_OK;
}

static int append_vertex(float** buf, size_t* count, size_t* cap,
                         size_t max_verts,
                         const float pos[3], const float nrm[3],
                         const float col[3]) {
  if (*count >= max_verts) return TANK_GLTF_ERR_OVERFLOW;
  if (*count >= *cap) {
    size_t ncap = (*cap == 0) ? 256 : ((*cap > max_verts / 2) ? max_verts : (*cap * 2));
    if (ncap <= *count) return TANK_GLTF_ERR_OVERFLOW;
    if (ncap > SIZE_MAX / (9u * sizeof(float))) return TANK_GLTF_ERR_OVERFLOW;
    float* nb = (float*)tank_gltf_realloc(*buf, ncap * 9u * sizeof(float));
    if (!nb) return TANK_GLTF_ERR_ALLOC;
    *buf = nb;
    *cap = ncap;
  }
  float* dst = (*buf) + (*count) * 9u;
  dst[0] = pos[0]; dst[1] = pos[1]; dst[2] = pos[2];
  dst[3] = nrm[0]; dst[4] = nrm[1]; dst[5] = nrm[2];
  dst[6] = col[0]; dst[7] = col[1]; dst[8] = col[2];
  *count += 1;
  return TANK_GLTF_OK;
}

static int read_prim_vertex(const cgltf_primitive* prim, const PrimAccessors* pa,
                            cgltf_size vidx,
                            float tintR, float tintG, float tintB,
                            float outPos[3], float outNrm[3], float outCol[3]) {
  if (vidx >= pa->vert_attr_count) return TANK_GLTF_ERR_INVALID_INDICES;

  if (!cgltf_accessor_read_float(pa->pos, vidx, outPos, 3) || !is_finite_vec3(outPos)) {
    return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
  }

  if (pa->nrm) {
    if (!cgltf_accessor_read_float(pa->nrm, vidx, outNrm, 3) || !is_finite_vec3(outNrm)) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
  } else {
    outNrm[0] = 0.0f; outNrm[1] = 1.0f; outNrm[2] = 0.0f;
  }

  float col4[4] = {1.0f, 1.0f, 1.0f, 0.0f};
  if (pa->col) {
    if (!cgltf_accessor_read_float(pa->col, vidx, col4, 4)) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
    if (!is_finite_vec3(col4) || !is_finite_f32(col4[3])) {
      return TANK_GLTF_ERR_INVALID_ATTRIBUTE;
    }
  } else if (prim->material && prim->material->has_pbr_metallic_roughness) {
    const float* bc = prim->material->pbr_metallic_roughness.base_color_factor;
    col4[0] = bc[0]; col4[1] = bc[1]; col4[2] = bc[2]; col4[3] = 0.0f;
  }

  if (col4[3] < 0.5f) {
    outCol[0] = col4[0] * tintR;
    outCol[1] = col4[1] * tintG;
    outCol[2] = col4[2] * tintB;
  } else {
    outCol[0] = col4[0];
    outCol[1] = col4[1];
    outCol[2] = col4[2];
  }
  return TANK_GLTF_OK;
}

int tank_gltf_load_node_status(const char* path, const char* nodeName,
                               float tintR, float tintG, float tintB,
                               float** outVerts, uint32_t* outVertCount) {
  if (outVerts) *outVerts = NULL;
  if (outVertCount) *outVertCount = 0;
  if (!path || !nodeName || !outVerts || !outVertCount) return TANK_GLTF_ERR_ARGS;

  cgltf_options opts;
  memset(&opts, 0, sizeof(opts));
  cgltf_data* data = NULL;
  if (cgltf_parse_file(&opts, path, &data) != cgltf_result_success) {
    return TANK_GLTF_ERR_PARSE;
  }
  if (cgltf_load_buffers(&opts, data, path) != cgltf_result_success) {
    cgltf_free(data);
    return TANK_GLTF_ERR_BUFFERS;
  }
  if (cgltf_validate(data) != cgltf_result_success) {
    cgltf_free(data);
    return TANK_GLTF_ERR_VALIDATE;
  }

  const cgltf_node* target = NULL;
  for (cgltf_size i = 0; i < data->nodes_count; ++i) {
    if (data->nodes[i].name && strcmp(data->nodes[i].name, nodeName) == 0 && data->nodes[i].mesh) {
      target = &data->nodes[i];
      break;
    }
  }
  if (!target) {
    cgltf_free(data);
    return TANK_GLTF_ERR_NODE_NOT_FOUND;
  }

  const cgltf_mesh* mesh = target->mesh;
  if (mesh->primitives_count == 0) {
    cgltf_free(data);
    return TANK_GLTF_ERR_EMPTY;
  }

  const size_t max_verts = tank_gltf_max_verts();
  float* verts = NULL;
  size_t vcount = 0, vcap = 0;
  int status = TANK_GLTF_OK;

  for (cgltf_size p = 0; p < mesh->primitives_count; ++p) {
    const cgltf_primitive* prim = &mesh->primitives[p];
    PrimAccessors pa;
    status = validate_primitive(prim, &pa);
    if (status != TANK_GLTF_OK) break;

    if (pa.draw_count > max_verts || vcount > max_verts - pa.draw_count) {
      status = TANK_GLTF_ERR_OVERFLOW;
      break;
    }

    for (cgltf_size k = 0; k < pa.draw_count; ++k) {
      cgltf_size vidx = pa.idx ? cgltf_accessor_read_index(pa.idx, k) : k;
      float pos[3], nrm[3], col[3];
      status = read_prim_vertex(prim, &pa, vidx, tintR, tintG, tintB, pos, nrm, col);
      if (status != TANK_GLTF_OK) break;
      status = append_vertex(&verts, &vcount, &vcap, max_verts, pos, nrm, col);
      if (status != TANK_GLTF_OK) break;
    }
    if (status != TANK_GLTF_OK) break;
  }

  cgltf_free(data);
  if (status != TANK_GLTF_OK) {
    free(verts);
    return status;
  }
  if (vcount == 0 || !verts) {
    free(verts);
    return TANK_GLTF_ERR_EMPTY;
  }
  if (vcount > (size_t)UINT32_MAX) {
    free(verts);
    return TANK_GLTF_ERR_OVERFLOW;
  }
  *outVerts = verts;
  *outVertCount = (uint32_t)vcount;
  return TANK_GLTF_OK;
}

int tank_gltf_load_node(const char* path, const char* nodeName,
                        float tintR, float tintG, float tintB,
                        float** outVerts, uint32_t* outVertCount) {
  return tank_gltf_load_node_status(path, nodeName, tintR, tintG, tintB,
                                    outVerts, outVertCount) == TANK_GLTF_OK ? 1 : 0;
}

const char* tank_gltf_status_name(int status) {
  switch (status) {
    case TANK_GLTF_OK: return "ok";
    case TANK_GLTF_ERR_ARGS: return "invalid_args";
    case TANK_GLTF_ERR_PARSE: return "parse_error";
    case TANK_GLTF_ERR_BUFFERS: return "buffer_load_error";
    case TANK_GLTF_ERR_VALIDATE: return "validation_error";
    case TANK_GLTF_ERR_NODE_NOT_FOUND: return "node_not_found";
    case TANK_GLTF_ERR_UNSUPPORTED_PRIMITIVE: return "unsupported_primitive_mode";
    case TANK_GLTF_ERR_INVALID_ATTRIBUTE: return "invalid_attribute";
    case TANK_GLTF_ERR_INVALID_INDICES: return "invalid_indices";
    case TANK_GLTF_ERR_OVERFLOW: return "vertex_count_overflow";
    case TANK_GLTF_ERR_ALLOC: return "allocation_failed";
    case TANK_GLTF_ERR_EMPTY: return "empty_mesh";
    default: return "unknown_error";
  }
}

void tank_gltf_free_verts(float* verts) {
  free(verts);
}
