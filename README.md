# nimony-tank3d-rl

A pure-[Nimony 6.0.0](https://nimony.org/) **6-DOF 3D tracked tank** simulation on a **2.5D multi-lap deformable soil grid** (Bekker–Wong-inspired rut carving, lateral mud berms, thixotropic multi-pass soil churning, and hull belly-out drag), exported as a zero-copy C-ABI shared library (`libtank3d_env.so`) for **PyTorch PPO** alongside a standalone pure-Nimony parallel Evolution Strategies (ARS) trainer.

## Highlights

- **Zero external C/C++ dependencies:** Pure Nimony 6.0.0 (`libtank3d_env.so` is ~106 KB, linked only against `libc.so.6`).
- **6-DOF tracked vehicle physics:** Quaternion kinematics, body-frame inertia (pitch/roll/yaw), 6 spring-damper road-wheels (3 left, 3 right), differential left/right tread drive, and high-centered belly-pan mud drag.
- **Persistent 3-lap deformable soil (`64×48`):** Wheel load and slip carve 3D trenches, push displaced mud outward into lateral berms, and churn wet soil across repeated passes (`Lap 1 → Lap 2 → Lap 3`).
- **Multi-core vectorized stepping via Nimony `||<`:** All `N` environments step concurrently across CPU cores using `std/parfor` (`workload = CpuBound`), with automatic in-place episode resets and optional per-episode domain randomization (shifted mud bogs + pre-carved traffic ruts).
- **Zero-copy Python bridge:** `tank3d_env.py` passes raw `float32*` / `uint8*` pointers directly from PyTorch CPU tensors (`tensor.data_ptr()`), NumPy arrays, or stdlib `ctypes` buffers.

### Measured Throughput (4-Core Xeon CPU)

| Mode | Vectorized Envs | Throughput |
| :--- | ---: | ---: |
| Pure Nimony (`nimony c --opt:speed`, `||<`) | 48 | **~2.0M 3D env-steps/sec** |
| Python `ctypes` → `libtank3d_env.so` (`||<`) | 64 | **~1.21M 3D env-steps/sec** |
| Python `ctypes` → `libtank3d_env.so` (`||<`) | 128 | **~1.22M 3D env-steps/sec** |

## Repository Layout

| File | Description |
| :--- | :--- |
| `tank3d_vec_env.nim` | Vectorized 3-lap 6-DOF deformable-soil environment exporting the C ABI (`--app:lib`) |
| `tank3d_vec_env.h` | C header documenting the 7 exported functions and observation/action/info layouts |
| `tank3d_env.py` | Zero-copy Python `ctypes` wrapper (`Tank3DVecEnv`) for PyTorch, NumPy, or stdlib |
| `train_ppo.py` | CleanRL-style continuous-action PyTorch PPO trainer wired directly to `libtank3d_env.so` |
| `tank3d_multilap.nim` | Standalone pure-Nimony 3-lap ARS trainer + sparse 3D replay exporter |
| `Makefile` | Build, benchmark, ES, and PPO targets |

## Quick Start

Requires [Nimony 6.0.0](https://nimony.org/download.html) on `PATH` and a C compiler (`gcc`/`clang`) for `--app:lib`.

```bash
# 1. Build build/libtank3d_env.so and run the Python zero-copy benchmark
make bench

# 2. Run PyTorch PPO training (requires torch)
python3 train_ppo.py --num-envs 64 --total-steps 2000000
# Or train on the fixed 3-lap circuit without domain randomization:
python3 train_ppo.py --num-envs 64 --total-steps 2000000 --no-domain-rand

# 3. Run the standalone pure-Nimony 3-lap ARS trainer (~2.5s on 4 cores)
make es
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
