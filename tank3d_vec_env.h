#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Observation (21 floats):
//   [0..2]   chassis velocity in body frame (fwd, lat, up)
//   [3..5]   pitch sin, roll sin, yaw rate
//   [6..8]   current checkpoint dir (fwd, right) and normalized dist
//   [9..10]  next checkpoint dir (fwd, right)
//   [11..13] near-ahead (+6.5m) mud softness (left, center, right)
//   [14..16] near-ahead (+6.5m) live carved rutDepth (left, center, right)
//   [17..19] mid-ahead (+11.5m) relative elevation (left, center, right)
//   [20]     chassis belly-pan mud drag
int32_t tank3d_obs_dim(void);

// Action (2 floats in [-1, 1]): [left_track_throttle, right_track_throttle]
int32_t tank3d_act_dim(void);

// Terminal episode info (4 floats, populated when done_out[i] == 1):
//   [0] episode_return, [1] gates_cleared (out of 18), [2] max_rut_m, [3] finished (0/1)
int32_t tank3d_info_dim(void);

void* tank3d_create(int32_t num_envs, uint64_t seed, int32_t domain_rand);
void  tank3d_destroy(void* handle);

// Zero-copy vectorized reset & step (parallelized across CPU cores via Nimony ||<).
// Automatically resets terminated/truncated environments in place.
void tank3d_reset_all(void* handle, float* obs_out);
void tank3d_step(void* handle,
                 const float* actions_in,
                 float* obs_out,
                 float* rew_out,
                 uint8_t* done_out,
                 float* info_out);

#ifdef __cplusplus
}
#endif
