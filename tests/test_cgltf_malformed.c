/* Malformed & unsupported glTF 2.0 rejection test suite for third_party/cgltf_shim.c.
 *
 * Build against production static library:
 *   gcc -O2 -Wall -Wextra tests/test_cgltf_malformed.c "$HOME/deps/lib/libgltf_tank.a" \
 *       -o build/test_cgltf_malformed
 *
 * Build with deterministic alloc-failure & vertex-count overflow hooks:
 *   gcc -O2 -Wall -Wextra -DTANK_GLTF_TEST_HOOKS -I"$HOME/deps/cgltf" \
 *       tests/test_cgltf_malformed.c third_party/cgltf_shim.c \
 *       -o build/test_cgltf_malformed_hooks
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int tank_gltf_load_node(const char* path, const char* nodeName,
                               float tintR, float tintG, float tintB,
                               float** outVerts, uint32_t* outVertCount);
extern int tank_gltf_load_node_status(const char* path, const char* nodeName,
                                      float tintR, float tintG, float tintB,
                                      float** outVerts, uint32_t* outVertCount);
extern const char* tank_gltf_status_name(int status);
extern void tank_gltf_free_verts(float* verts);

#ifdef TANK_GLTF_TEST_HOOKS
extern void tank_gltf_test_reset_hooks(void);
extern void tank_gltf_test_set_alloc_fail_after(int fail_after_calls);
extern void tank_gltf_test_set_max_verts(size_t max_verts);
#endif

enum {
  ST_OK = 0,
  ST_ARGS = 1,
  ST_PARSE = 2,
  ST_BUFFERS = 3,
  ST_VALIDATE = 4,
  ST_NODE_NOT_FOUND = 5,
  ST_UNSUPPORTED_PRIMITIVE = 6,
  ST_INVALID_ATTRIBUTE = 7,
  ST_INVALID_INDICES = 8,
  ST_OVERFLOW = 9,
  ST_ALLOC = 10,
  ST_EMPTY = 11
};

static int g_pass = 0;
static int g_fail = 0;

static void write_le32(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
  p[2] = (uint8_t)((v >> 16) & 0xffu);
  p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static int write_glb(const char* path, const char* json_str,
                     const void* bin_data, size_t bin_len, size_t truncate_bytes) {
  size_t jlen = strlen(json_str);
  size_t jpad = (jlen + 3u) & ~3u;
  size_t bpad = (bin_len + 3u) & ~3u;
  size_t total = 12u + 8u + jpad + (bin_len > 0 ? (8u + bpad) : 0u);

  uint8_t* buf = (uint8_t*)calloc(1, total);
  if (!buf) return 0;

  write_le32(buf + 0, 0x46546C67u); /* "glTF" */
  write_le32(buf + 4, 2u);
  write_le32(buf + 8, (uint32_t)total);

  write_le32(buf + 12, (uint32_t)jpad);
  write_le32(buf + 16, 0x4E4F534Au); /* "JSON" */
  memcpy(buf + 20, json_str, jlen);
  for (size_t i = jlen; i < jpad; ++i) buf[20 + i] = ' ';

  if (bin_len > 0) {
    size_t boff = 20u + jpad;
    write_le32(buf + boff + 0, (uint32_t)bpad);
    write_le32(buf + boff + 4, 0x004E4942u); /* "BIN\0" */
    memcpy(buf + boff + 8, bin_data, bin_len);
  }

  size_t write_len = (truncate_bytes < total) ? (total - truncate_bytes) : 0u;
  FILE* f = fopen(path, "wb");
  if (!f) {
    free(buf);
    return 0;
  }
  size_t nw = fwrite(buf, 1, write_len, f);
  fclose(f);
  free(buf);
  return nw == write_len;
}

static void expect_ok(const char* label, const char* path, const char* node,
                      uint32_t expected_verts) {
  float* verts = (float*)(uintptr_t)0x1;
  uint32_t count = 999999u;
  int st = tank_gltf_load_node_status(path, node, 0.45f, 0.55f, 0.35f, &verts, &count);
  if (st != ST_OK || verts == NULL || count != expected_verts) {
    fprintf(stderr, "FAIL [%s]: expected OK (%u verts), got status=%d (%s) verts=%p count=%u\n",
            label, expected_verts, st, tank_gltf_status_name(st), (void*)verts, count);
    if (verts && verts != (float*)(uintptr_t)0x1) tank_gltf_free_verts(verts);
    g_fail++;
    return;
  }
  tank_gltf_free_verts(verts);
  /* Also verify legacy boolean wrapper returns 1. */
  verts = NULL;
  count = 0;
  int ok = tank_gltf_load_node(path, node, 0.45f, 0.55f, 0.35f, &verts, &count);
  if (ok != 1 || verts == NULL || count != expected_verts) {
    fprintf(stderr, "FAIL [%s legacy wrapper]: ok=%d count=%u\n", label, ok, count);
    if (verts) tank_gltf_free_verts(verts);
    g_fail++;
    return;
  }
  tank_gltf_free_verts(verts);
  printf("PASS [%s]: OK (%u verts)\n", label, expected_verts);
  g_pass++;
}

static void expect_reject(const char* label, const char* path, const char* node,
                          int expected_st_a, int expected_st_b) {
  float* verts = (float*)(uintptr_t)0x1;
  uint32_t count = 777u;
  int st = tank_gltf_load_node_status(path, node, 1.0f, 1.0f, 1.0f, &verts, &count);
  int st_match = (st != ST_OK) &&
                 (expected_st_a == 0 || st == expected_st_a || st == expected_st_b);
  if (!st_match || verts != NULL || count != 0u) {
    fprintf(stderr, "FAIL [%s]: expected reject (%d/%d), got status=%d (%s) verts=%p count=%u\n",
            label, expected_st_a, expected_st_b, st, tank_gltf_status_name(st),
            (void*)verts, count);
    if (verts && verts != (float*)(uintptr_t)0x1) tank_gltf_free_verts(verts);
    g_fail++;
    return;
  }
  /* Also verify legacy boolean wrapper returns 0 and leaves outputs NULL/0. */
  verts = (float*)(uintptr_t)0x1;
  count = 777u;
  int ok = tank_gltf_load_node(path, node, 1.0f, 1.0f, 1.0f, &verts, &count);
  if (ok != 0 || verts != NULL || count != 0u) {
    fprintf(stderr, "FAIL [%s legacy wrapper]: expected 0/NULL/0, got ok=%d verts=%p count=%u\n",
            label, ok, (void*)verts, count);
    g_fail++;
    return;
  }
  printf("PASS [%s]: rejected (%s)\n", label, tank_gltf_status_name(st));
  g_pass++;
}

int main(void) {
  const char* tmp_path = "/tmp/tank3d_test_malformed_fixture.glb";

  /* 1. Valid bundled assets/tank.glb (exact baseline counts preserved) */
  expect_ok("tank.glb Hull", "assets/tank.glb", "Hull", 1464u);
  expect_ok("tank.glb Turret", "assets/tank.glb", "Turret", 144u);
  expect_ok("tank.glb Barrel", "assets/tank.glb", "Barrel", 228u);
  expect_reject("tank.glb missing node", "assets/tank.glb", "MissingNode",
                ST_NODE_NOT_FOUND, ST_NODE_NOT_FOUND);

  /* 2. Valid indexed triangle glTF fixture (UNSIGNED_SHORT indices) */
  {
    struct { float pos[9]; uint16_t idx[3]; uint16_t pad; } bin = {
      { 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f,  0.0f, 1.0f, 0.0f },
      { 0, 1, 2 }, 0
    };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,\"mode\":4}]}],"
      "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":1,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}"
      "],"
      "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":6}"
      "],"
      "\"buffers\":[{\"byteLength\":44}]}";
    write_glb(tmp_path, j, &bin, sizeof(bin), 0);
    expect_ok("valid indexed triangle", tmp_path, "Hull", 3u);
  }

  /* 3. Truncated GLB file */
  {
    float pos[9] = { 0,0,0, 1,0,0, 0,1,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
      "\"buffers\":[{\"byteLength\":36}]}";
    write_glb(tmp_path, j, pos, sizeof(pos), 16);
    expect_reject("truncated GLB", tmp_path, "Hull", ST_PARSE, ST_BUFFERS);
  }

  /* 4. Non-triangle primitive mode alone (LINES = 1) */
  {
    float pos[9] = { 0,0,0, 1,0,0, 0,1,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":1}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
      "\"buffers\":[{\"byteLength\":36}]}";
    write_glb(tmp_path, j, pos, sizeof(pos), 0);
    expect_reject("non-triangle mode LINES", tmp_path, "Hull",
                  ST_UNSUPPORTED_PRIMITIVE, ST_UNSUPPORTED_PRIMITIVE);
  }

  /* 5. Mixed valid TRIANGLES (mode=4) + unsupported TRIANGLE_STRIP (mode=5) -> NO silent partial! */
  {
    float pos[9] = { 0,0,0, 1,0,0, 0,1,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":["
        "{\"attributes\":{\"POSITION\":0},\"mode\":4},"
        "{\"attributes\":{\"POSITION\":0},\"mode\":5}"
      "]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
      "\"buffers\":[{\"byteLength\":36}]}";
    write_glb(tmp_path, j, pos, sizeof(pos), 0);
    expect_reject("mixed TRIANGLES + TRIANGLE_STRIP", tmp_path, "Hull",
                  ST_UNSUPPORTED_PRIMITIVE, ST_UNSUPPORTED_PRIMITIVE);
  }

  /* 6. Missing POSITION attribute (only NORMAL present) */
  {
    float nrm[9] = { 0,1,0, 0,1,0, 0,1,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"NORMAL\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
      "\"buffers\":[{\"byteLength\":36}]}";
    write_glb(tmp_path, j, nrm, sizeof(nrm), 0);
    expect_reject("missing POSITION attribute", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_INVALID_ATTRIBUTE);
  }

  /* 7. Non-VEC3 POSITION attribute (VEC2) */
  {
    float pos2[6] = { 0,0, 1,0, 0,1 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC2\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":24}],"
      "\"buffers\":[{\"byteLength\":24}]}";
    write_glb(tmp_path, j, pos2, sizeof(pos2), 0);
    expect_reject("non-VEC3 POSITION (VEC2)", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_INVALID_ATTRIBUTE);
  }

  /* 8. Unsupported POSITION componentType (SHORT = 5122 instead of FLOAT = 5126) */
  {
    int16_t pos_i16[12] = { 0,0,0, 1,0,0, 0,1,0, 0,0,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5122,\"count\":3,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":24}],"
      "\"buffers\":[{\"byteLength\":24}]}";
    write_glb(tmp_path, j, pos_i16, sizeof(pos_i16), 0);
    expect_reject("unsupported POSITION componentType SHORT", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_VALIDATE);
  }

  /* 9. Unsupported index componentType (FLOAT = 5126) */
  {
    struct { float pos[9]; float idx[3]; } bin = {
      { 0,0,0, 1,0,0, 0,1,0 }, { 0.0f, 1.0f, 2.0f }
    };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,\"mode\":4}]}],"
      "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":3,\"type\":\"SCALAR\"}"
      "],"
      "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":12}"
      "],"
      "\"buffers\":[{\"byteLength\":48}]}";
    write_glb(tmp_path, j, &bin, sizeof(bin), 0);
    expect_reject("unsupported index componentType FLOAT", tmp_path, "Hull",
                  ST_VALIDATE, ST_INVALID_INDICES);
  }

  /* 10. Sparse indices accessor */
  {
    struct { float pos[9]; uint16_t sp_idx[1]; uint16_t sp_val[1]; } bin = {
      { 0,0,0, 1,0,0, 0,1,0 }, { 1 }, { 2 }
    };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,\"mode\":4}]}],"
      "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\","
          "\"sparse\":{\"count\":1,"
            "\"indices\":{\"bufferView\":1,\"byteOffset\":0,\"componentType\":5123},"
            "\"values\":{\"bufferView\":2,\"byteOffset\":0}}}"
      "],"
      "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":2},"
        "{\"buffer\":0,\"byteOffset\":38,\"byteLength\":2}"
      "],"
      "\"buffers\":[{\"byteLength\":40}]}";
    write_glb(tmp_path, j, &bin, sizeof(bin), 0);
    expect_reject("sparse indices accessor", tmp_path, "Hull",
                  ST_INVALID_INDICES, ST_VALIDATE);
  }

  /* 11. Sparse POSITION accessor */
  {
    struct { uint16_t sp_idx[1]; uint16_t pad; float sp_val[3]; } bin = {
      { 0 }, 0, { 1.0f, 2.0f, 3.0f }
    };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":["
        "{\"componentType\":5126,\"count\":3,\"type\":\"VEC3\","
          "\"sparse\":{\"count\":1,"
            "\"indices\":{\"bufferView\":0,\"byteOffset\":0,\"componentType\":5123},"
            "\"values\":{\"bufferView\":1,\"byteOffset\":0}}}"
      "],"
      "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":2},"
        "{\"buffer\":0,\"byteOffset\":4,\"byteLength\":12}"
      "],"
      "\"buffers\":[{\"byteLength\":16}]}";
    write_glb(tmp_path, j, &bin, sizeof(bin), 0);
    expect_reject("sparse POSITION accessor", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_VALIDATE);
  }

  /* 12. Out-of-bounds vertex index */
  {
    struct { float pos[9]; uint16_t idx[3]; uint16_t pad; } bin = {
      { 0,0,0, 1,0,0, 0,1,0 }, { 0, 1, 99 }, 0
    };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1,\"mode\":4}]}],"
      "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":1,\"componentType\":5123,\"count\":3,\"type\":\"SCALAR\"}"
      "],"
      "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":6}"
      "],"
      "\"buffers\":[{\"byteLength\":44}]}";
    write_glb(tmp_path, j, &bin, sizeof(bin), 0);
    expect_reject("out-of-bounds index (99 >= 3)", tmp_path, "Hull",
                  ST_VALIDATE, ST_INVALID_INDICES);
  }

  /* 13. Mismatched attribute counts (POSITION count=3, NORMAL count=6) */
  {
    float bin[27] = {0};
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},\"mode\":4}]}],"
      "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":6,\"type\":\"VEC3\"}"
      "],"
      "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36},"
        "{\"buffer\":0,\"byteOffset\":36,\"byteLength\":72}"
      "],"
      "\"buffers\":[{\"byteLength\":108}]}";
    write_glb(tmp_path, j, bin, sizeof(bin), 0);
    expect_reject("mismatched attribute counts", tmp_path, "Hull",
                  ST_VALIDATE, ST_INVALID_ATTRIBUTE);
  }

  /* 14. BufferView too small for accessor count */
  {
    float pos[9] = { 0,0,0, 1,0,0, 0,1,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":6,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
      "\"buffers\":[{\"byteLength\":36}]}";
    write_glb(tmp_path, j, pos, sizeof(pos), 0);
    expect_reject("bufferView too small for accessor", tmp_path, "Hull",
                  ST_VALIDATE, ST_INVALID_ATTRIBUTE);
  }

  /* 15. Non-multiple-of-3 vertex count for TRIANGLES */
  {
    float pos[12] = { 0,0,0, 1,0,0, 0,1,0, 1,1,0 };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":4,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":48}],"
      "\"buffers\":[{\"byteLength\":48}]}";
    write_glb(tmp_path, j, pos, sizeof(pos), 0);
    expect_reject("non-multiple-of-3 triangle vertex count", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_INVALID_ATTRIBUTE);
  }

  /* 16. Non-finite POSITION coordinate (NaN) */
  {
    float pos[9] = { 0.0f, 0.0f, 0.0f,  1.0f, NAN, 0.0f,  0.0f, 1.0f, 0.0f };
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}],"
      "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":36}],"
      "\"buffers\":[{\"byteLength\":36}]}";
    write_glb(tmp_path, j, pos, sizeof(pos), 0);
    expect_reject("non-finite POSITION (NaN)", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_INVALID_ATTRIBUTE);
  }

  /* 17. Unbacked POSITION accessor (no bufferView) */
  {
    const char* j =
      "{\"asset\":{\"version\":\"2.0\"},"
      "\"nodes\":[{\"name\":\"Hull\",\"mesh\":0}],"
      "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"mode\":4}]}],"
      "\"accessors\":[{\"componentType\":5126,\"count\":3,\"type\":\"VEC3\"}]}";
    write_glb(tmp_path, j, NULL, 0, 0);
    expect_reject("unbacked POSITION (no bufferView)", tmp_path, "Hull",
                  ST_INVALID_ATTRIBUTE, ST_INVALID_ATTRIBUTE);
  }

  /* 18. Invalid null arguments */
  {
    float* verts = (float*)(uintptr_t)0x1;
    uint32_t count = 5u;
    int st = tank_gltf_load_node_status(NULL, "Hull", 1.0f, 1.0f, 1.0f, &verts, &count);
    if (st != ST_ARGS || verts != NULL || count != 0u) {
      fprintf(stderr, "FAIL [null path arg]: st=%d verts=%p count=%u\n", st, (void*)verts, count);
      g_fail++;
    } else {
      printf("PASS [null path arg]: rejected (%s)\n", tank_gltf_status_name(st));
      g_pass++;
    }
  }

#ifdef TANK_GLTF_TEST_HOOKS
  /* 19. Deterministic first-allocation failure */
  tank_gltf_test_reset_hooks();
  tank_gltf_test_set_alloc_fail_after(0);
  expect_reject("alloc failure on initial realloc", "assets/tank.glb", "Hull",
                ST_ALLOC, ST_ALLOC);

  /* 20. Deterministic mid-growth realloc failure (after 256 verts allocated -> NO partial return!) */
  tank_gltf_test_reset_hooks();
  tank_gltf_test_set_alloc_fail_after(1);
  expect_reject("alloc failure on growth realloc (no partial verts)", "assets/tank.glb", "Hull",
                ST_ALLOC, ST_ALLOC);

  /* 21. Deterministic vertex-count overflow / max-verts limit */
  tank_gltf_test_reset_hooks();
  tank_gltf_test_set_max_verts(100u);
  expect_reject("vertex-count overflow guard", "assets/tank.glb", "Hull",
                ST_OVERFLOW, ST_OVERFLOW);

  tank_gltf_test_reset_hooks();
#endif

  remove(tmp_path);
  printf("\ncgltf malformed test summary: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
