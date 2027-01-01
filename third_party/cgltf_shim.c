/* Thin C-ABI shim over single-header cgltf.h (MIT).
 * Unpacks named articulated glTF 2.0 nodes ("Hull", "Turret", "Barrel") into
 * flat interleaved 9-float (36 B) vertices: (pos.xyz, normal.xyz, color.rgb)
 * matching tank_client.nim's meshPipe vertex layout.
 * Vertices with COLOR_0.a < 0.5 receive team tint multiplication so a single
 * .glb renders both P1 (Olive) and P2 (Cobalt) while preserving dark gunmetal
 * tracks and bright headlights. */

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void append_vertex(float** buf, size_t* count, size_t* cap,
                          const float pos[3], const float nrm[3],
                          const float col[3]) {
  if (*count >= *cap) {
    size_t ncap = (*cap == 0) ? 256 : (*cap * 2);
    float* nb = (float*)realloc(*buf, ncap * 9 * sizeof(float));
    if (!nb) return;
    *buf = nb;
    *cap = ncap;
  }
  float* dst = (*buf) + (*count) * 9;
  dst[0] = pos[0]; dst[1] = pos[1]; dst[2] = pos[2];
  dst[3] = nrm[0]; dst[4] = nrm[1]; dst[5] = nrm[2];
  dst[6] = col[0]; dst[7] = col[1]; dst[8] = col[2];
  *count += 1;
}

static void read_prim_vertex(const cgltf_primitive* prim, cgltf_size vidx,
                             float tintR, float tintG, float tintB,
                             float outPos[3], float outNrm[3], float outCol[3]) {
  outPos[0] = outPos[1] = outPos[2] = 0.0f;
  outNrm[0] = 0.0f; outNrm[1] = 1.0f; outNrm[2] = 0.0f;
  float col4[4] = {1.0f, 1.0f, 1.0f, 0.0f};
  int hasColor = 0;

  for (cgltf_size a = 0; a < prim->attributes_count; ++a) {
    const cgltf_attribute* attr = &prim->attributes[a];
    if (attr->type == cgltf_attribute_type_position) {
      cgltf_accessor_read_float(attr->data, vidx, outPos, 3);
    } else if (attr->type == cgltf_attribute_type_normal) {
      cgltf_accessor_read_float(attr->data, vidx, outNrm, 3);
    } else if (attr->type == cgltf_attribute_type_color) {
      cgltf_accessor_read_float(attr->data, vidx, col4, 4);
      hasColor = 1;
    }
  }
  if (!hasColor && prim->material && prim->material->has_pbr_metallic_roughness) {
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
}

int tank_gltf_load_node(const char* path, const char* nodeName,
                        float tintR, float tintG, float tintB,
                        float** outVerts, uint32_t* outVertCount) {
  if (!path || !nodeName || !outVerts || !outVertCount) return 0;
  *outVerts = NULL;
  *outVertCount = 0;

  cgltf_options opts;
  memset(&opts, 0, sizeof(opts));
  cgltf_data* data = NULL;
  if (cgltf_parse_file(&opts, path, &data) != cgltf_result_success) return 0;
  if (cgltf_load_buffers(&opts, data, path) != cgltf_result_success) {
    cgltf_free(data);
    return 0;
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
    return 0;
  }

  float* verts = NULL;
  size_t vcount = 0, vcap = 0;
  const cgltf_mesh* mesh = target->mesh;
  for (cgltf_size p = 0; p < mesh->primitives_count; ++p) {
    const cgltf_primitive* prim = &mesh->primitives[p];
    if (prim->type != cgltf_primitive_type_triangles) continue;
    cgltf_size n = prim->indices ? prim->indices->count :
                   (prim->attributes_count > 0 ? prim->attributes[0].data->count : 0);
    for (cgltf_size k = 0; k < n; ++k) {
      cgltf_size vidx = prim->indices ? cgltf_accessor_read_index(prim->indices, k) : k;
      float pos[3], nrm[3], col[3];
      read_prim_vertex(prim, vidx, tintR, tintG, tintB, pos, nrm, col);
      append_vertex(&verts, &vcount, &vcap, pos, nrm, col);
    }
  }

  cgltf_free(data);
  if (vcount == 0 || !verts) {
    free(verts);
    return 0;
  }
  *outVerts = verts;
  *outVertCount = (uint32_t)vcount;
  return 1;
}

void tank_gltf_free_verts(float* verts) {
  free(verts);
}
