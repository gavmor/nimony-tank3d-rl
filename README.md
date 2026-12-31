# nimony-tank3d-rl

A pure-[Nimony 6.0.0](https://nimony.org/) **6-DOF 3D tracked tank** simulation on a **2.5D multi-lap deformable soil grid** (Bekker–Wong-inspired rut carving, lateral mud berms, thixotropic multi-pass soil churning, and hull belly-out drag), featuring:

1. **Zero-dependency pure-Nimony PPO (`train_ppo.nim`)** — Actor-Critic MLP, analytical backprop (with startup finite-difference gradcheck), GAE, parallel `||<` rollouts + minibatch gradient accumulation, and Adam. Runs with **zero Python and zero PyTorch** (and even zero C compiler via `nimony n`).
2. **Playable 3D WebGL Human Tank Racer (`play.html`)** — Zero-dependency browser racer with **WASD + Mouse controls** (differential track steering, mouse-aimed 3D turret, left-click terrain-cratering HE shells, right-drag camera orbit, optional mouse-steer assist) racing head-to-head against the embedded Nimony-trained PPO AI tank on the **same shared deformable soil grid**.
3. **Standalone pure-Nimony ARS (`tank3d_multilap.nim`)** — Top-K antithetic Evolution Strategies trainer + sparse 3D replay exporter.
4. **Optional zero-copy C-ABI shared library (`libtank3d_env.so`) + PyTorch PPO (`train_ppo.py`)** — For plugging into external Python RL stacks (CleanRL / PufferLib / PyTorch).

## Measured Results (4-Core Xeon CPU)

| Mode | Details | Throughput / Wall Time | Result |
| :--- | :--- | :--- | :--- |
| **Pure-Nimony PPO** (`make ppo-native`) | 64 envs × 128 steps × 180 updates (1.47M steps, `21→48→48→2/1`, domain-randomized) | **48.9k end-to-end steps/sec** incl. backprop + Adam (**30.2 s** total) | **18/18 gates** on fixed 3-lap circuit; **13/16 (81%)** finish all 3 laps on unseen domain-randomized mud/rut tracks |
| **Pure-Nimony ARS** (`make es`) | 48 envs × 85 gens (up to 5.14M steps, fixed 3-lap circuit) | **~2.0M 3D env-steps/sec** (**2.6 s** total) | **18/18 gates** in 1,166 steps (`0.94 m` max rut) |
| **Python `ctypes` → `libtank3d_env.so`** (`make bench`) | 64–128 vectorized envs via `||<` | **~1.05M–1.22M 3D env-steps/sec** | 106 KB `.so`, linked only against `libc.so.6` |

## Repository Layout

| File | Description |
| :--- | :--- |
| `tank3d_core.nim` | Shared 6-DOF tracked tank physics, 2.5D multi-pass deformable soil grid, observations, and `EnvSlot` |
| `train_ppo.nim` | Zero-dependency pure-Nimony PPO trainer (backprop, gradcheck, GAE, parallel minibatch grads, Adam) |
| `play.html` | Self-contained 3D WebGL human tank racer (WASD + Mouse controls + embedded Nimony PPO AI opponent) |
| `tank3d_multilap.nim` | Standalone pure-Nimony 3-lap ARS trainer + sparse 3D replay exporter |
| `tank3d_vec_env.nim` | Thin C-ABI shared library wrapper (`nimony c --app:lib`) around `tank3d_core.nim` |
| `tank3d_vec_env.h` | C ABI header documenting exported functions and buffer layouts |
| `tank3d_env.py` | Zero-copy Python `ctypes` wrapper (`Tank3DVecEnv`) for PyTorch, NumPy, or stdlib |
| `train_ppo.py` | CleanRL-style PyTorch PPO trainer wired directly to `libtank3d_env.so` |
| `Makefile` | Targets for pure-Nimony PPO, ARS, `.so` build, Python benchmark, PyTorch PPO, and browser play |

## Quick Start

Requires [Nimony 6.0.0](https://nimony.org/download.html) on `PATH` (or just open `play.html` directly in any browser with zero dependencies!).

```bash
# 0. Drive a tank yourself with WASD + Mouse against the trained PPO AI!
make play                # serves play.html on http://localhost:8080/play.html

# 1. Train PPO completely in pure Nimony (no Python, no PyTorch)
make ppo-native          # via C backend (--opt:speed)
# or with Nimony's own native backend (no C compiler required!):
make ppo-native-n

# 2. Run pure-Nimony 3-lap ARS (~2.6 s on 4 cores)
make es

# 3. Build build/libtank3d_env.so and benchmark the Python C-ABI bridge
make bench

# 4. Optional: train via PyTorch PPO against libtank3d_env.so
make ppo-torch
```

## Observation, Action & Info Layout

- **Observation (`21` × `float32`):**
  - `[0..2]` body-frame velocity `(fwd, lat, up)`
  - `[3..5]` pitch `sin`, roll `sin`, yaw rate
  - `[6..8]` current checkpoint direction `(fwd, right)` and normalized distance
  - `[9..10]` next checkpoint direction `(fwd, right)`
  - `[11..13]` near-ahead (`+6.5 m`) mud softness `(left, center, right)`
  - `[14..16]` near-ahead (`+6.5 m`) live carved `rutDepth` `(left, center, right)`
  - `[17..19]` mid-ahead (`+11.5 m`) relative elevation `(left, center, right)`
  - `[20]` chassis belly-pan mud drag
- **Action (`2` × `float32` in `[-1, 1]`):** `[left_track_throttle, right_track_throttle]`
- **Terminal Info (`4` × `float32`, valid when `done[i] == 1`):** `[episode_return, gates_cleared, max_rut_m, finished_flag]`

## License

MIT
