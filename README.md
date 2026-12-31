# nimony-tank3d-rl

A pure-[Nimony 6.0.0](https://nimony.org/) **6-DOF 3D tracked tank** simulation on a **2.5D multi-lap deformable soil grid** (Bekker–Wong-inspired rut carving, lateral mud berms, thixotropic multi-pass soil churning, and hull belly-out drag), featuring:

1. **Pure-Nimony + Optional OpenBLAS PPO (`train_ppo.nim`, `openblas.nim`)** — Actor-Critic MLP (`Hid=48` or `-d:hid256` 144k params), analytical backprop (with startup gradcheck), GAE, parallel `||<` rollouts + sharded single-threaded `cblas_sgemm` (`-d:useBlas -d:blasParChunks`), and Adam. Zero external dependencies by default; `11 LOC` pure `importc` to `libopenblas` for up to **6.02×** faster backprop.
2. **Deterministic ENet UDP Rollback (`enet_rollback.nim`, `enet.nim`)** — `76 LOC` pure `importc` to `libenet`, flat value-type `WorldState` (`49,308 B`, single `memcpy` snapshots in **`1.33 µs`**), **`17.2 µs`** 8-frame rollback re-sim (`0.05%` of a 30 Hz frame), **`1.0 KB/s`** wire bandwidth, and verified bit-exact FNV-1a64 parity across 229 rollbacks + 11% packet loss.
3. **Playable 3D WebGL Human Tank Racer (`play.html`)** — Zero-dependency browser racer with **WASD + Mouse controls** (differential track steering, mouse-aimed 3D turret, left-click terrain-cratering HE shells, right-drag camera orbit, optional mouse-steer assist) racing head-to-head against the embedded Nimony-trained PPO AI tank on the **same shared deformable soil grid**.
4. **Standalone pure-Nimony ARS (`tank3d_multilap.nim`)** — Top-K antithetic Evolution Strategies trainer + sparse 3D replay exporter.
5. **Optional C-ABI shared library (`libtank3d_env.so`) + PyTorch PPO (`train_ppo.py`)** and **MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)** — Alternative articulated rigid-body backend with live `hfield_data` rutting and `0.195 µs` `mj_getState(INTEGRATION)` snapshots.

## Measured Results (4-vCPU Xeon Platinum 8581C, Zero-Contention)

| Mode | Details | Throughput / Latency | Result |
| :--- | :--- | :--- | :--- |
| **Pure-Nimony Physics (`tank3d_core.nim`)** | 64 envs × 4T (`nimony c --opt:speed --cpuPreset:x86-64-v3`, `-ffp-contract=off`, bounds checks ON) | **2.66M–3.43M env-steps/sec** | Bit-exact IEEE-754 parity with Rust (`2.81M`) & strict-FP C++ (`3.13M`) |
| **OpenBLAS PPO (`make ppo-blas`)** | `Hid=48` (6.9k params), `4×B=256` `||<` + `OPENBLAS_NUM_THREADS=1` | **70.7k end-to-end steps/sec** (**1.94×** backprop vs scalar) | **18/18 gates** fixed; **81%** unseen domain-randomized 3-lap tracks |
| **OpenBLAS PPO (`make ppo-blas-256`)** | `Hid=256` (144k params), `4×B=256` `||<` + `OPENBLAS_NUM_THREADS=1` | **13.1k end-to-end steps/sec** (**6.02×** backprop vs scalar) | Full-param BLAS vs scalar gradcheck diff `5.96e-8` |
| **ENet UDP Rollback (`make rollback`)** | 2-peer loopback UDP, ~125 ms delay, 11% drops, 600 frames | **`1.33 µs`** `memcpy` snap / **`17.2 µs`** 8-frame re-sim / **`1.0 KB/s`** wire | **Bit-exact** `0x6fc6d84d83a5d0f2` (`0/49,308` byte diffs across 229 rollbacks) |
| **Python `ctypes` → `libtank3d_env.so`** (`make bench`) | 64 vectorized envs via `||<` | **~1.27M 3D env-steps/sec** | 110 KB `.so`, linked only against `libc.so.6` |
| **MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)** | 64 race-free `mjModel`s + live `hfield_data` rutting | **`138.7k` env-steps/sec** / **`0.195 µs`** `mj_getState` + hfield snap | Archived PoC for articulated rigid-body needs |

## Repository Layout

| File | Description |
| :--- | :--- |
| `tank3d_core.nim` | Shared 6-DOF tracked tank physics, 2.5D multi-pass deformable soil grid (`{.passC: "-ffp-contract=off".}`), `sampleSoilObs`, and `EnvSlot` |
| `train_ppo.nim` | Pure-Nimony PPO trainer with optional batched OpenBLAS (`-d:useBlas -d:blasParChunks -d:hid256`) |
| `openblas.nim` | Minimal 11-LOC pure `importc` binding to `cblas_sgemm` (`-lopenblas`) |
| `enet.nim` | Minimal 76-LOC pure `importc` binding to `libenet` 1.3.x (`-lenet`) |
| `enet_rollback.nim` | 2-peer loopback UDP GGPO-style deterministic `memcpy` rollback verifier + micro-benchmarks |
| `play.html` | Self-contained 3D WebGL human tank racer (WASD + Mouse controls + embedded Nimony PPO AI opponent) |
| `tank3d_multilap.nim` | Standalone pure-Nimony 3-lap ARS trainer + sparse 3D replay exporter |
| `tank3d_vec_env.nim` / `.h` | Thin C-ABI shared library wrapper (`nimony c --app:lib`) around `tank3d_core.nim` |
| `tank3d_env.py` / `train_ppo.py` | Zero-copy Python `ctypes` wrapper (`Tank3DVecEnv`) and CleanRL-style PyTorch PPO trainer |
| `examples/mujoco_backend/` | MuJoCo 4.2.0 C-API proof-of-concept (`88 LOC` `importc`, live `hfield_data`, `0.195 µs` `mj_getState` snapshots) |
| `Makefile` | Targets for OpenBLAS/pure-Nimony PPO, ENet rollback, ARS, `.so` benchmark, PyTorch PPO, and browser play |

## Quick Start

Requires [Nimony 6.0.0](https://nimony.org/download.html) on `PATH` (optional: `libopenblas-dev` for `ppo-blas*`, `libenet-dev` for `rollback`—or just open `play.html` directly in any browser with zero dependencies).

```bash
# 0. Drive a tank yourself with WASD + Mouse against the trained PPO AI!
make play                # serves play.html on http://localhost:8080/play.html

# 1. Run deterministic 2-peer ENet UDP + memcpy rollback verification
make rollback

# 2. Train PPO in Nimony with sharded 1T OpenBLAS (or zero-dep scalar)
make ppo-blas            # Hid=48, 4x B=256 ||< + OPENBLAS_NUM_THREADS=1 (~70.7k sps)
make ppo-blas-256        # Hid=256 (144k params, ~6.0x faster backprop)
make ppo-native          # zero external dependencies (scalar loops)

# 3. Quick 16-update OpenBLAS PPO throughput benchmark
make ppo-bench

# 4. Run pure-Nimony 3-lap ARS or Python C-ABI benchmark
make es
make bench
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
