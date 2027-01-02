#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// Runtime initialization, lifecycle, and threading contract (Nimony 6.0.0)
// ---------------------------------------------------------------------------
// - Runtime init (#98): Direct C callers MUST call NimMain() once on the
//   calling OS thread before invoking tank3d_create(), tank3d_reset_all(),
//   tank3d_step(), or tank3d_destroy(). Pure dimension getters
//   (tank3d_obs_dim, tank3d_act_dim, tank3d_info_dim) may be called before or
//   after NimMain(). Repeated NimMain() calls on the same thread are
//   idempotent no-ops.
// - Lifecycle & call order (#70): tank3d_create() allocates and seeds slots
//   without initializing terrain or tank geometry. Callers MUST call
//   tank3d_reset_all() at least once before tank3d_step(). Output buffers
//   passed to tank3d_reset_all() / tank3d_step() hold unspecified contents
//   until written by those calls. After tank3d_destroy(handle), the handle is
//   invalid and must not be reused.
// - Threading & concurrency (#70): Nimony's allocator region is thread-local
//   to the OS thread that invokes NimMain(). Cross-thread or concurrent calls
//   from foreign OS threads — whether on the same handle or distinct handles —
//   are NOT supported. Invoke all lifecycle calls sequentially on the
//   NimMain() thread; multi-core parallelism is handled internally via ||<.
// - Buffer sizes & null arguments (#21, #91): All buffer arguments must point
//   to contiguous row-major storage with at least the element counts listed
//   below (where N = num_envs < 1 ? 1 : num_envs). The C ABI cannot validate
//   arbitrary non-NULL pointers or allocation lengths; callers are responsible
//   for passing valid, sufficiently sized buffers. Passing NULL for handle or
//   any required buffer pointer to tank3d_reset_all() or tank3d_step() is a
//   safe no-op that leaves environment state and outputs untouched.
void NimMain(void);

// Observation (21 floats per env; obs_out needs >= N * tank3d_obs_dim() floats):
//   [0..2]   chassis velocity in body frame (fwd, lat, up)
//   [3..5]   pitch sin, roll sin, yaw rate
//   [6..8]   current checkpoint dir (fwd, right) and normalized dist
//   [9..10]  next checkpoint dir (fwd, right)
//   [11..13] near-ahead (+6.5m) mud softness (left, center, right)
//   [14..16] near-ahead (+6.5m) live carved rutDepth (left, center, right)
//   [17..19] mid-ahead (+11.5m) relative elevation (left, center, right)
//   [20]     chassis belly-pan mud drag
int32_t tank3d_obs_dim(void);

// Action (2 floats per env; actions_in needs >= N * tank3d_act_dim() floats):
//   [left_track_throttle, right_track_throttle]
// Expected domain: finite float32 values in [-1.0, 1.0].
// Non-finite / out-of-range behavior at the C ABI boundary (#74):
//   - NaN is sanitized to 0.0f (neutral throttle) before stepping.
//   - +Inf and values > 1.0f clamp to +1.0f; -Inf and values < -1.0f clamp to -1.0f.
//   - Finite values in [-1.0, 1.0] pass through bitwise unchanged.
int32_t tank3d_act_dim(void);

// Terminal episode info (4 floats per env; info_out needs >= N * tank3d_info_dim() floats):
//   Populated when done_out[i] == 1; zeroed otherwise:
//   [0] episode_return, [1] gates_cleared (out of 18), [2] max_rut_m, [3] finished (0/1)
int32_t tank3d_info_dim(void);

// Creates a batch of N = (num_envs < 1 ? 1 : num_envs) uninitialized slots.
// Returns an opaque handle, or NULL if native allocation fails.
void* tank3d_create(int32_t num_envs, uint64_t seed, int32_t domain_rand);

// Releases a handle created by tank3d_create(). Passing NULL is a safe no-op.
void  tank3d_destroy(void* handle);

// Zero-copy vectorized reset & step (parallelized across CPU cores via Nimony ||<).
// Automatically resets terminated/truncated environments in place.
// Minimum contiguous buffer lengths for N = (num_envs < 1 ? 1 : num_envs):
//   actions_in : N * tank3d_act_dim()  floats
//   obs_out    : N * tank3d_obs_dim()  floats
//   rew_out    : N                     floats
//   done_out   : N                     uint8_t
//   info_out   : N * tank3d_info_dim() floats
// Safe no-op (leaves state and outputs untouched) if handle or any buffer is NULL.
void tank3d_reset_all(void* handle, float* obs_out);
void tank3d_step(void* handle,
                 const float* actions_in,
                 float* obs_out,
                 float* rew_out,
                 uint8_t* done_out,
                 float* info_out);

// Extended auto-reset step exposing external time-limit truncation (#28).
// Because remaining episode time is omitted from ObsDim=21, reaching
// EpisodeSteps (1260) without completing or flipping is an external truncation
// rather than an intrinsic terminal state. Precedence on a coinciding step:
//   completion / flip (true termination: trunc_out[i]==0, zero bootstrap)
//   > time limit (external truncation: trunc_out[i]==1, bootstrap from
//     V(final_obs_out[i]) and cut the GAE trace across the auto-reset).
// Identical physics, auto-reset, and required buffers to tank3d_step(), plus:
//   trunc_out     : N uint8_t (optional, may be NULL) — 1 on time-limit
//                   truncation, 0 otherwise.
//   final_obs_out : N * tank3d_obs_dim() floats (optional, may be NULL) —
//                   populated with the pre-reset final observation when
//                   trunc_out[i] == 1; untouched otherwise.
// Safe no-op if handle or any required buffer (actions_in..info_out) is NULL.
void tank3d_step_ex(void* handle,
                    const float* actions_in,
                    float* obs_out,
                    float* rew_out,
                    uint8_t* done_out,
                    float* info_out,
                    uint8_t* trunc_out,
                    float* final_obs_out);

#ifdef __cplusplus
}
#endif
