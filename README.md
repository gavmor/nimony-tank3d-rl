# nimony-tank3d-rl

A pure-[Nimony 6.0.0](https://nimony.org/) **6-DOF 3D tracked tank** simulation on a **2.5D multi-lap deformable soil grid** (Bekker–Wong-inspired rut carving, lateral mud berms, thixotropic multi-pass soil churning, and hull belly-out drag), featuring:

1. **Pure-Nimony + Optional OpenBLAS PPO (`train_ppo.nim`, `openblas.nim`, `ppo_policy.nim`)** — Actor-Critic MLP (`Hid=48` or `-d:hid256` 144k params), analytical backprop (with startup gradcheck), GAE, parallel `||<` rollouts + sharded single-threaded `cblas_sgemm` (`-d:useBlas -d:blasParChunks`), and Adam. Zero external dependencies by default; `11 LOC` pure `importc` to `libopenblas` for up to **6.02×** faster backprop. Pre-trained `Hid=48` weights are committed under `assets/ppo_weights_h48.bin` (28 KB).
2. **Native Linux SDL3 + `SDL_gpu` (Vulkan SPIR-V) Client (`tank_client.nim`, `sdl3_gpu.nim`, `client_sim.nim`, `shaders/`)** — Native Wayland/X11 Vulkan client (`186 KB` binary, zero C shims) with GPU `RGBA32F` heightmap displacement (`64×48` live rut/berm/softness texture uploaded only after sim/rollback settles via `SDL_GPUCommandBuffer` capability + headless `client_sim.nim` module boundary), WASD+mouse turret aim & HE cratering, live `assets/ppo_weights_h48.bin` AI opponent, and live 2-peer ENet UDP rollback (`--host` / `--join`).
3. **Deterministic ENet UDP Rollback (`enet_rollback.nim`, `enet.nim`)** — `76 LOC` pure `importc` to `libenet`, flat value-type `WorldState` (`49,308 B`, single `memcpy` snapshots in **`1.20 µs`**), **`16.79 µs`** 8-frame rollback re-sim (`0.05%` of a 30 Hz frame), **`1.0 KB/s`** wire bandwidth, and verified bit-exact FNV-1a64 parity across 229 rollbacks + 11% packet loss.
4. **Playable 3D WebGL Browser Racer (`play.html`)** — Zero-dependency standalone HTML racer (WASD + Mouse controls + embedded Q8 PPO AI rival) that runs directly in any browser without installing SDL3.
5. **Standalone pure-Nimony ARS (`tank3d_multilap.nim`)**, **optional C-ABI `.so` + PyTorch PPO (`train_ppo.py`)**, and **MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)**.

## Measured Results (4-vCPU Xeon Platinum 8581C, Zero-Contention)

| Mode | Details | Throughput / Latency | Result |
| :--- | :--- | :--- | :--- |
| **Pure-Nimony Physics (`tank3d_core.nim`)** | 64 envs × 4T (`nimony c --opt:speed --cpuPreset:x86-64-v3`, `-ffp-contract=off`, bounds checks ON) | **2.66M–3.43M env-steps/sec** | Bit-exact IEEE-754 parity with Rust (`2.81M`) & strict-FP C++ (`3.13M`) |
| **OpenBLAS PPO (`make ppo-blas`)** | `Hid=48` (6.9k params), `4×B=256` `||<` + `OPENBLAS_NUM_THREADS=1` | **69.8k–70.7k end-to-end steps/sec** (**1.94×** backprop vs scalar) | **18/18 gates** fixed; **81%** unseen domain-randomized 3-lap tracks |
| **OpenBLAS PPO (`make ppo-blas-256`)** | `Hid=256` (144k params), `4×B=256` `||<` + `OPENBLAS_NUM_THREADS=1` | **13.1k end-to-end steps/sec** (**6.02×** backprop vs scalar) | Full-param BLAS vs scalar gradcheck diff `5.96e-8` |
| **ENet UDP Rollback (`make rollback`)** | 2-peer loopback UDP, ~125 ms delay, 11% drops, 600 frames | **`1.20 µs`** `memcpy` snap / **`16.79 µs`** 8-frame re-sim / **`1.0 KB/s`** wire | **Bit-exact** `0x6fc6d84d83a5d0f2` (`0/49,308` byte diffs across 229 rollbacks) |
| **Native SDL3 + Vulkan Client (`make client`)** | Wayland/X11 + `SDL_gpu` Vulkan SPIR-V + live 2-process ENet `--host`/`--join` + pure `RenderState` interpolation & rollback smoothing | **190 KB** lean (`1.2 MB` `-d:hud`, `1.7 MB` `-d:hud -d:audio`) | Verified offscreen Vulkan `1280×720` render + live ImGui `fieldPairs` HUD + bit-exact 2-process rollback (`cannons=1, impacts=1` dedup across 333 rollbacks) |
| **Python `ctypes` → `libtank3d_env.so`** (`make bench`) | 64 vectorized envs via `||<` | **~1.27M 3D env-steps/sec** | 110 KB `.so`, linked only against `libc.so.6` |
| **MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)** | 64 race-free `mjModel`s (`<size memory="512K"/>`) + live `hfield_data` | **`176.6k` env-steps/sec** / **`0.180 µs`** `mj_getState` + hfield snap | Archived PoC for articulated rigid-body needs |

## Repository Layout

| File | Description |
| :--- | :--- |
| `tank3d_core.nim` | Shared 6-DOF tracked tank physics, 2.5D multi-pass deformable soil grid (`{.passC: "-ffp-contract=off".}`), `sampleSoilObs`, and `EnvSlot` |
| `client_sim.nim` | Headless deterministic 2-tank + HE crater + `memcpy` rollback + pure `func interpolate` (`RenderState`) + stack-allocated `AudioQueue` (never imports `sdl3_gpu`, `cimgui`, or `audio_engine`) |
| `tank_client.nim` | Native Linux SDL3 + `SDL_gpu` Vulkan client (WASD+mouse, PPO AI, rollback visual error smoothing, live 2-peer ENet `--host`/`--join`, offscreen `--headless-shot`) |
| `sdl3_gpu.nim` | Pure-Nimony `importc` binding to SDL3 windowing, input, and `SDL_gpu` Vulkan API (0 C shim) |
| `cimgui.nim` / `third_party/cimgui_sdl3.cpp` | Compile-time gated (`-d:hud`) Dear ImGui `SDL3 + SDL_gpu3` HUD with move-only RAII, scoped `uiWindow`/`uiTree` templates, and `fieldPairs` auto-inspector |
| `audio_engine.nim` / `third_party/miniaudio_shim.c` | Compile-time gated (`-d:audio`) move-only RAII (`=destroy` + deleted `=copy`) `miniaudio` `ma_engine` 3D spatial audio with rollback-proof `(frame, sourceId)` deduplication |
| `shaders/` | Vulkan GLSL 450 shaders (`terrain.{vert,frag}` GPU `RGBA32F` heightmap displacement + `mesh.{vert,frag}` lit 3D meshes) |
| `ppo_policy.nim` | Standalone PPO actor loader + greedy inference (auto-detects `Hid=48` or `Hid=256` binaries) |
| `assets/ppo_weights_h48.bin` | Pre-trained 28 KB `Hid=48` PPO weights (18/18 gates) for immediate out-of-the-box play |
| `train_ppo.nim` | Pure-Nimony PPO trainer with optional batched OpenBLAS (`-d:useBlas -d:blasParChunks -d:hid256`) |
| `openblas.nim` / `enet.nim` | Minimal pure `importc` bindings to `cblas_sgemm` (`11 LOC`) and `libenet` (`76 LOC`) |
| `enet_rollback.nim` | 2-peer loopback UDP GGPO-style deterministic `memcpy` rollback verifier + micro-benchmarks |
| `play.html` | Self-contained browser 3D WebGL human tank racer (WASD + Mouse controls + embedded Q8 PPO AI) |
| `examples/mujoco_backend/` | MuJoCo 4.2.0 C-API proof-of-concept (`88 LOC` `importc`, live `hfield_data`, `0.180 µs` `mj_getState` snapshots) |
| `Makefile` | Targets for native SDL3/Vulkan client (`client`, `client-hud`, `client-audio`, `client-full`), SPIR-V shaders, OpenBLAS/pure-Nimony PPO, ENet rollback, ARS, and browser play |

## Quick Start

Requires [Nimony 6.0.0](https://nimony.org/download.html) on `PATH` (optional: `SDL3` + `glslc`/`glslangValidator` + `libenet-dev` for `make client`; `libimgui_sdl3.a` for `client-hud`; `libminiaudio_tank.a` for `client-audio`; `libopenblas-dev` for `make ppo-blas*`; or open `play.html` directly in any browser with zero dependencies).

```bash
# 0. Native Linux SDL3 + Vulkan 3D client (Wayland/X11)
make client                                       # lean 190 KB binary (SPIR-V + SDL3 + ENet + interpolation)
make client-hud                                   # + Dear ImGui SDL_gpu3 fieldPairs inspector (-d:hud)
make client-full                                  # + Dear ImGui HUD + miniaudio ma_engine 3D audio (-d:hud -d:audio)
./build/tank_client                               # Human (WASD+Mouse) vs assets/ppo_weights_h48.bin
./build/tank_client --spectate                    # Watch two PPO AI tanks race on live rutting soil
./build/tank_client --host 17400                  # Host live 2-peer ENet UDP rollback match
./build/tank_client --join 127.0.0.1 17400        # Join live 2-peer ENet UDP rollback match
make client-shot                                  # Offscreen Vulkan render verification (llvmpipe/GPU)
make client-net-test                              # Automated 2-process bit-exact UDP rollback check

# 1. Browser fallback (zero native deps)
make play                                         # serves play.html on http://localhost:8080/play.html

# 2. Deterministic ENet UDP + memcpy rollback benchmark
make rollback

# 3. Train PPO in Nimony with sharded 1T OpenBLAS (or zero-dep scalar)
make ppo-blas            # Hid=48, 4x B=256 ||< + OPENBLAS_NUM_THREADS=1 (~70.7k sps)
make ppo-blas-256        # Hid=256 (144k params, ~6.0x faster backprop)
make ppo-native          # zero external dependencies (scalar loops)
make ppo-bench           # quick 16-update OpenBLAS PPO benchmark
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
