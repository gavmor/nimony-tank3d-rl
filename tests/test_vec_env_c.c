/*
 * C ABI conformance, runtime-init, null-guard, and non-finite action test
 * for tank3d_vec_env.h + build/libtank3d_env.so.
 *
 * Covers:
 *   - #75: Compiles against tank3d_vec_env.h with strict C11 warnings, binds
 *          every exported symbol through its exact declared function-pointer
 *          type, links against build/libtank3d_env.so, and checks pure
 *          dimension getters (21, 2, 4).
 *   - #98: Verifies Nimony 6.0.0 runtime initialization (NimMain):
 *          demonstrates in an isolated child process that omitting NimMain()
 *          allows pure dimension getters but faults on tank3d_create(), while
 *          calling NimMain() once (and idempotently again) makes the full
 *          create/reset/step/destroy lifecycle succeed.
 *   - #91: Verifies NULL handle and NULL buffer arguments to tank3d_reset_all
 *          and tank3d_step are safe no-ops leaving state & outputs untouched.
 *   - #74: Verifies NaN -> 0.0f and +/-Inf / extreme finite -> +/-1.0f at the
 *          C ABI boundary with bitwise equivalence and unaffected finite slots.
 *
 * Platform scope: verified on Linux with GCC/Clang against libtank3d_env.so.
 * Does not claim C++ or cross-compiler ABI compatibility beyond the tested
 * toolchain/platform.
 */

#define _POSIX_C_SOURCE 200809L

#include "tank3d_vec_env.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#define TANK3D_HAS_POSIX_FORK 1
#else
#define TANK3D_HAS_POSIX_FORK 0
#endif

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

/* #75: Exact function-pointer type bindings for every declared C ABI symbol. */
typedef void (*fn_nim_main_t)(void);
typedef int32_t (*fn_dim_t)(void);
typedef void* (*fn_create_t)(int32_t, uint64_t, int32_t);
typedef void (*fn_destroy_t)(void*);
typedef void (*fn_reset_all_t)(void*, float*);
typedef void (*fn_step_t)(void*, const float*, float*, float*, uint8_t*, float*);

static void check_header_symbols_and_dims(void) {
  fn_nim_main_t volatile p_nim_main = NimMain;
  fn_dim_t volatile p_obs_dim = tank3d_obs_dim;
  fn_dim_t volatile p_act_dim = tank3d_act_dim;
  fn_dim_t volatile p_info_dim = tank3d_info_dim;
  fn_create_t volatile p_create = tank3d_create;
  fn_destroy_t volatile p_destroy = tank3d_destroy;
  fn_reset_all_t volatile p_reset_all = tank3d_reset_all;
  fn_step_t volatile p_step = tank3d_step;

  CHECK(p_nim_main != NULL, "NimMain symbol must be non-NULL");
  CHECK(p_obs_dim != NULL, "tank3d_obs_dim symbol must be non-NULL");
  CHECK(p_act_dim != NULL, "tank3d_act_dim symbol must be non-NULL");
  CHECK(p_info_dim != NULL, "tank3d_info_dim symbol must be non-NULL");
  CHECK(p_create != NULL, "tank3d_create symbol must be non-NULL");
  CHECK(p_destroy != NULL, "tank3d_destroy symbol must be non-NULL");
  CHECK(p_reset_all != NULL, "tank3d_reset_all symbol must be non-NULL");
  CHECK(p_step != NULL, "tank3d_step symbol must be non-NULL");

  /* Pure dimension getters work before NimMain(). */
  CHECK(p_obs_dim() == 21, "tank3d_obs_dim() must equal 21");
  CHECK(p_act_dim() == 2, "tank3d_act_dim() must equal 2");
  CHECK(p_info_dim() == 4, "tank3d_info_dim() must equal 4");
  printf("PASS [#75]: C header prototype/link check & dimension getters (21, 2, 4)\n");
}

static void check_uninitialized_behavior_in_child(void) {
#if TANK3D_HAS_POSIX_FORK
  fflush(stdout);
  fflush(stderr);
  pid_t pid = fork();
  CHECK(pid >= 0, "fork() failed for uninitialized NimMain check");
  if (pid == 0) {
    /* Pure getters succeed without NimMain(). */
    if (tank3d_obs_dim() != 21 || tank3d_act_dim() != 2 || tank3d_info_dim() != 4) {
      _exit(2);
    }
    /* Allocating entry point without NimMain() faults on Nimony 6.0.0. */
    void* h = tank3d_create(2, 42ULL, 0);
    if (h != NULL) {
      tank3d_destroy(h);
    }
    _exit(0);
  }
  int status = 0;
  CHECK(waitpid(pid, &status, 0) == pid, "waitpid() failed");
  CHECK(WIFSIGNALED(status),
        "expected tank3d_create() without NimMain() to terminate by signal (SIGSEGV)");
  printf("PASS [#98]: omitted NimMain() confirmed to fault in child (signal %d)\n",
         WTERMSIG(status));
#else
  printf("SKIP [#98]: fork() unavailable on this platform for uninitialized-child probe\n");
#endif
}

static void check_lifecycle_and_clamp(void) {
  /* #98: Call NimMain() once, then verify idempotent second call. */
  NimMain();
  NimMain();

  const int32_t obs_dim = tank3d_obs_dim();
  const int32_t act_dim = tank3d_act_dim();
  const int32_t info_dim = tank3d_info_dim();

  /* Clamping contract for direct C callers: num_envs < 1 clamps to 1. */
  void* h0 = tank3d_create(0, 7ULL, 0);
  CHECK(h0 != NULL, "tank3d_create(0, ...) should clamp to 1 env and succeed");
  float obs1[21];
  float act1[2] = {0.5f, 0.5f};
  float rew1[1] = {0.0f};
  uint8_t done1[1] = {0};
  float info1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  tank3d_reset_all(h0, obs1);
  tank3d_step(h0, act1, obs1, rew1, done1, info1);
  for (int k = 0; k < obs_dim; ++k) {
    CHECK(isfinite(obs1[k]), "clamped env obs must be finite");
  }
  CHECK(isfinite(rew1[0]), "clamped env reward must be finite");
  tank3d_destroy(h0);

  /* Normal multi-env batch lifecycle. */
  const int32_t n = 4;
  void* h = tank3d_create(n, 42ULL, 1);
  CHECK(h != NULL, "tank3d_create(4, 42, 1) returned NULL");
  float obs[4 * 21];
  float acts[4 * 2] = {0.8f, 0.6f, -0.4f, 0.7f, 0.0f, 0.0f, 1.0f, -1.0f};
  float rew[4];
  uint8_t done[4];
  float info[4 * 4];
  tank3d_reset_all(h, obs);
  for (int k = 0; k < n * obs_dim; ++k) {
    CHECK(isfinite(obs[k]), "post-reset obs must be finite");
  }
  for (int step = 0; step < 5; ++step) {
    tank3d_step(h, acts, obs, rew, done, info);
  }
  for (int k = 0; k < n * obs_dim; ++k) {
    CHECK(isfinite(obs[k]), "post-step obs must be finite");
  }
  for (int i = 0; i < n; ++i) {
    CHECK(isfinite(rew[i]), "post-step reward must be finite");
    CHECK(done[i] == 0 || done[i] == 1, "done flag must be 0 or 1");
  }
  for (int k = 0; k < n * info_dim; ++k) {
    CHECK(isfinite(info[k]), "post-step info must be finite");
  }
  (void)act_dim;
  tank3d_destroy(h);
  printf("PASS [#98]: NimMain() init + idempotency + full C lifecycle verified\n");
}

static void check_null_buffer_guards(void) {
  const int32_t n = 4;
  const int32_t obs_len = n * 21;
  const int32_t info_len = n * 4;
  const float sentinel_f = -999.25f;
  const uint8_t sentinel_u8 = 0xA5u;

  tank3d_destroy(NULL);

  void* h_null = tank3d_create(n, 1234ULL, 1);
  void* h_ref = tank3d_create(n, 1234ULL, 1);
  CHECK(h_null != NULL && h_ref != NULL, "tank3d_create failed in null-guard test");

  float obs_null[4 * 21];
  float obs_ref[4 * 21];
  tank3d_reset_all(h_null, obs_null);
  tank3d_reset_all(h_ref, obs_ref);
  CHECK(memcmp(obs_null, obs_ref, sizeof(obs_null)) == 0,
        "initial reset must match reference");

  /* Fill scratch output buffers with sentinels. */
  float obs_s[4 * 21];
  float rew_s[4];
  uint8_t done_s[4];
  float info_s[4 * 4];
  float acts[4 * 2] = {0.75f, 0.50f, -0.25f, 0.80f, 0.10f, -0.10f, 0.90f, 0.90f};
  for (int k = 0; k < obs_len; ++k) obs_s[k] = sentinel_f;
  for (int k = 0; k < n; ++k) {
    rew_s[k] = sentinel_f;
    done_s[k] = sentinel_u8;
  }
  for (int k = 0; k < info_len; ++k) info_s[k] = sentinel_f;

  /* tank3d_reset_all null guards */
  tank3d_reset_all(NULL, obs_s);
  tank3d_reset_all(h_null, NULL);

  /* tank3d_step null guards: each of the 6 pointer arguments NULL separately */
  tank3d_step(NULL, acts, obs_s, rew_s, done_s, info_s);
  tank3d_step(h_null, NULL, obs_s, rew_s, done_s, info_s);
  tank3d_step(h_null, acts, NULL, rew_s, done_s, info_s);
  tank3d_step(h_null, acts, obs_s, NULL, done_s, info_s);
  tank3d_step(h_null, acts, obs_s, rew_s, NULL, info_s);
  tank3d_step(h_null, acts, obs_s, rew_s, done_s, NULL);

  /* Verify no sentinel output buffer was modified by any rejected call. */
  for (int k = 0; k < obs_len; ++k) {
    CHECK(memcmp(&obs_s[k], &sentinel_f, sizeof(float)) == 0,
          "obs_s was mutated by NULL-argument call");
  }
  for (int k = 0; k < n; ++k) {
    CHECK(memcmp(&rew_s[k], &sentinel_f, sizeof(float)) == 0,
          "rew_s was mutated by NULL-argument call");
    CHECK(done_s[k] == sentinel_u8, "done_s was mutated by NULL-argument call");
  }
  for (int k = 0; k < info_len; ++k) {
    CHECK(memcmp(&info_s[k], &sentinel_f, sizeof(float)) == 0,
          "info_s was mutated by NULL-argument call");
  }

  /* Verify subsequent valid step on h_null matches untouched h_ref bitwise. */
  float rew_ref[4];
  uint8_t done_ref[4];
  float info_ref[4 * 4];
  tank3d_step(h_null, acts, obs_s, rew_s, done_s, info_s);
  tank3d_step(h_ref, acts, obs_ref, rew_ref, done_ref, info_ref);

  CHECK(memcmp(obs_s, obs_ref, sizeof(obs_s)) == 0, "post-null obs diverged from baseline");
  CHECK(memcmp(rew_s, rew_ref, sizeof(rew_s)) == 0, "post-null rew diverged from baseline");
  CHECK(memcmp(done_s, done_ref, sizeof(done_s)) == 0, "post-null done diverged from baseline");
  CHECK(memcmp(info_s, info_ref, sizeof(info_s)) == 0, "post-null info diverged from baseline");

  tank3d_destroy(h_null);
  tank3d_destroy(h_ref);
  printf("PASS [#91]: NULL handle & NULL buffer guards preserve state and outputs\n");
}

static void check_non_finite_actions(void) {
  const int32_t n = 6;
  void* h_nf = tank3d_create(n, 777ULL, 0);
  void* h_ref = tank3d_create(n, 777ULL, 0);
  CHECK(h_nf != NULL && h_ref != NULL, "tank3d_create failed in non-finite test");

  float obs_nf[6 * 21], obs_ref[6 * 21];
  float rew_nf[6], rew_ref[6];
  uint8_t done_nf[6], done_ref[6];
  float info_nf[6 * 4], info_ref[6 * 4];

  tank3d_reset_all(h_nf, obs_nf);
  tank3d_reset_all(h_ref, obs_ref);

  const float qnan = NAN;
  const float pos_inf = INFINITY;
  const float neg_inf = -INFINITY;

  float acts_nf[6 * 2] = {
      qnan,    0.50f,     /* slot 0: NaN left -> 0.0f */
      -qnan,   qnan,      /* slot 1: both NaN -> (0.0f, 0.0f) */
      pos_inf, -0.25f,    /* slot 2: +Inf -> +1.0f */
      neg_inf, 0.25f,     /* slot 3: -Inf -> -1.0f */
      1e30f,   -1e30f,    /* slot 4: extreme finite -> (+1.0f, -1.0f) */
      0.85f,   0.60f,     /* slot 5: normal unaffected slot */
  };
  float acts_ref[6 * 2] = {
      0.0f,  0.50f,
      0.0f,  0.0f,
      1.0f,  -0.25f,
      -1.0f, 0.25f,
      1.0f,  -1.0f,
      0.85f, 0.60f,
  };

  for (int step = 0; step < 15; ++step) {
    tank3d_step(h_nf, acts_nf, obs_nf, rew_nf, done_nf, info_nf);
    tank3d_step(h_ref, acts_ref, obs_ref, rew_ref, done_ref, info_ref);

    for (int k = 0; k < n * 21; ++k) {
      CHECK(isfinite(obs_nf[k]), "non-finite action produced non-finite obs");
    }
    for (int i = 0; i < n; ++i) {
      CHECK(isfinite(rew_nf[i]), "non-finite action produced non-finite rew");
    }
    CHECK(memcmp(obs_nf, obs_ref, sizeof(obs_nf)) == 0,
          "non-finite sanitized obs must match finite reference bitwise");
    CHECK(memcmp(rew_nf, rew_ref, sizeof(rew_nf)) == 0,
          "non-finite sanitized rew must match finite reference bitwise");
    CHECK(memcmp(done_nf, done_ref, sizeof(done_nf)) == 0,
          "non-finite sanitized done must match finite reference bitwise");
    CHECK(memcmp(info_nf, info_ref, sizeof(info_nf)) == 0,
          "non-finite sanitized info must match finite reference bitwise");
  }

  tank3d_destroy(h_nf);
  tank3d_destroy(h_ref);
  printf("PASS [#74]: C ABI NaN/+-Inf/extreme finite actions match reference bitwise\n");
}

int main(int argc, char** argv) {
  if (argc > 1 && strcmp(argv[1], "--no-init") == 0) {
    /* Diagnostic mode: call allocating API without NimMain(). */
    printf("Running without NimMain(): dims=(%d, %d, %d)\n",
           tank3d_obs_dim(), tank3d_act_dim(), tank3d_info_dim());
    fflush(stdout);
    void* h = tank3d_create(1, 42ULL, 0);
    if (h != NULL) tank3d_destroy(h);
    return 0;
  }

  check_header_symbols_and_dims();
  check_uninitialized_behavior_in_child();
  check_lifecycle_and_clamp();
  check_null_buffer_guards();
  check_non_finite_actions();
  printf("ALL C ABI TESTS PASSED (#74, #75, #91, #98)\n");
  return 0;
}
