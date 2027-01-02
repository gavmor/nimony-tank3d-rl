# nimony-tank3d-rl

[![CI & Release](https://github.com/gavmor/nimony-tank3d-rl/actions/workflows/ci-release.yml/badge.svg)](https://github.com/gavmor/nimony-tank3d-rl/actions/workflows/ci-release.yml)
[![Latest Release](https://img.shields.io/github/v/release/gavmor/nimony-tank3d-rl?label=latest%20release)](https://github.com/gavmor/nimony-tank3d-rl/releases/latest)
[![FLMM Maintainability](https://img.shields.io/badge/FLMM-5%2F5%20stars%20(H%3D0%25)-brightgreen)](#nimony-600-compile-time-architecture--invariant-suite)

A [Nimony 6.0.0](https://nimony.org/) **6-DOF 3D tracked tank** simulation, RL trainer, and cross-platform native `SDL3` + `SDL_gpu` multiplayer client on a **2.5D multi-lap deformable soil grid** (Bekker–Wong-inspired rut carving, lateral mud berms, thixotropic multi-pass soil churning, HE cratering, and hull belly-out drag).

> **Download & Play Immediately:** Every green `main` push publishes portable pre-built bundles on [**Latest Releases**](https://github.com/gavmor/nimony-tank3d-rl/releases/latest) (all 3 OSes bit-exact hash-verified in CI):
> - **Linux `x86_64` Single-File Executable** (`nimony-tank3d-rl-*-linux-x86_64` — **single-file clickable ELF binary**, no extraction/FUSE needed, links only `libc.so.6`, embeds `tank_client_full` + `libSDL3` + `libenet` + shaders + glTF + PPO weights; just `chmod +x` and double-click or run from anywhere)
> - **Linux `x86_64` Tarball** (`.tar.gz` — all 4 client tiers, `enet_rollback`, `libtank3d_env.so`, `$ORIGIN/lib` bundling `libSDL3` + `libenet`)
> - **macOS `arm64`** (`.tar.gz` — Apple Silicon Metal MSL + SPIR-V, `@executable_path/lib` bundling `libSDL3` + `libenet`)
> - **Windows `x86_64`** (`.zip` — Direct3D 12 DXIL + Vulkan SPIR-V, bundling `SDL3.dll` + transitive `libiconv-2.dll` + static `ENet` + MinGW runtime)
> - **`play.html`** — Zero-dependency standalone 3D WebGL browser racer (human vs embedded Q8 PPO AI, parity-verified against Nimony)
> - **`duel-ppo-race.mp4`** & **`SHA256SUMS.txt`** — 15 s 720p H.264 DR-PPO duel visual smoketest video and release checksums

| Competitive `Hid=256` Self-Play Duel (glTF 2.0 + Hardware PCF Shadows + HE VFX) | Full-Circuit Deformable Soil Overview & `fieldPairs` HUD |
| :---: | :---: |
| ![Chase view of glTF 2.0 tanks carving ruts and firing HE shells](docs/chase_duel.png) | ![Overview of 64x48m deformable soil circuit with ImGui inspector](docs/overview_hud.png) |

---

## Core Architecture

1. **Pure-Nimony + Sharded 1T OpenBLAS PPO & 2-Tank Competitive Self-Play (`train_ppo.nim`, `train_selfplay.nim`, `ppo_policy.nim`)**
   - Solo time-trial PPO (`Hid=48` or `-d:hid256` 144k params, analytical backprop with startup gradcheck covering 25 layer probes incl. `OffCB1`/`OffCB2`, exact saturated log-ratio clamp derivatives, Pardo et al. 2018 external time-limit truncation bootstrapping via `stepSlotCapture`, `||<` parallel rollouts + `4×B=256` sharded 1T `cblas_sgemm` via 11 LOC `importc` to `libopenblas`).
   - **2-Tank Competitive Self-Play PPO (`train_selfplay.nim`)**: function-preserving Net2WiderNet expansion from solo `Hid=48` (`O=21, A=2`) into `Hid=256` (`O=28, A=4` with rival relative pose/velocity, incoming shell proximity, cooldown, turret lead, and tactical HE fire trigger). Bundled in `assets/ppo_weights_h256_duel.bin` (`291 KB`, versioned `PPO2` header) alongside `assets/ppo_weights_h48.bin` (`28 KB`), both validated fail-closed for IEEE-754 finiteness in `ppo_policy.nim`.
   - **Zero-Copy Observation Projection & `||<` 3D Soil Sweep (`tank3d_core.nim`, `soil_sweep.nim`)**: `client_sim.buildObsForTank` delegates directly to `tank3d_core.buildObsCore` (`20.8×` faster than copying 48 KiB `SoilGrid` into `EnvSlot`, bit-exact `0.0` diff); `soil_sweep.nim` sweeps `SoilParams` grids across `||<` workers with zero worker-loop heap allocations (`96` full episodes / `118k` env-steps in `4.8 s`).
2. **Cross-Platform `SDL3` + `SDL_gpu` Native 3D Client (`tank_client.nim`, `sdl3_gpu.nim`, `cgltf.nim`, `vfx.nim`, `gamepad.nim`)**
   - Queries `SDL_GetGPUShaderFormats(dev)` at startup to automatically load **Vulkan SPIR-V** (`.spv`), **Apple Metal** (`.msl`), or **Direct3D 12** (`.dxil`) compiled from one shared GLSL 450 shader set (`shaders/`).
   - Live `64×48` `RGBA32F` GPU heightmap displacement uploaded strictly after sim/rollback settles via `SDL_GPUCommandBuffer` capability token + headless `client_sim.nim` module boundary.
   - **glTF 2.0 articulated tank meshes** (`assets/tank.glb` loaded via `cgltf.h` v1.15 -> `Hull`, `Turret`, `Barrel` with team tinting, `--require-gltf`, and `--no-gltf` procedural fallback), **1024×1024 directional depth shadow map with hardware comparison 3×3 PCF (`sampler2DShadow`) + dynamic `textureSize(uShadowMap, 0)`**, and zero-allocation stack-allocated client-side **mud spray / muzzle flash / HE smoke VFX** (`vfx.nim`).
   - **Compile-time strippable tiers**: lean `tank_client` (`445 KB`), `-d:hud` Dear ImGui `v1.93.1` (`client_hud.nim` with main menu, Host/Join/room-code picker, live offline Bekker–Wong soil sandbox via `fieldPairs`, Yaw Assist / Centerline Start Grid toggles, race podium & rematch), `-d:audio` `miniaudio 0.11.26` 3D spatializer (`miniaudio.nim`, `audio_engine.nim`, `80 m` full-diagonal rolloff), or `-d:hud -d:audio` (`tank_client_full`, `2.1 MB`).
   - **CLI Soil Presets & Controls**: `--soil-preset:{default,balanced,firm,deep-mud}`, validated per-field overrides (`--sinkage`, `--berm`, `--thixotropy`, `--mud-drag`, `--belly-drag`, `--crater-radius`, `--crater-depth`), and `--centerline` (all round-tripping bit-exact through `.rep` replays); **WASD+Mouse + `SDL_Gamepad` + Twin-Stick** controls with rollback-safe `SimFrame` rumble haptics (`gamepad.nim`).
3. **WAN-Hardened Deterministic ENet UDP Rollback & `.rep` Replays (`enet_rollback.nim`, `match_coro.nim`, `wan_replay.nim`, `wan_test.nim`)**
   - `76 LOC` pure `importc` to `libenet`, flat value-type `WorldState` (`1.20 µs` `memcpy` snapshots, `16.79–17.45 µs` 8-frame re-sim, `1.0 KB/s` wire bandwidth), and explicit ring-cap pacing + wire input sanitization.
   - Non-blocking 30 Hz `.passive` coroutine match lifecycle (`npMenu → npWaitingForPeer / npConnecting → npCountdown → npActive → npFinished → rematch`), deterministic 32-bit FNV-1a room-code & protocol-version filter in ENet `CONNECT` `data` (`--room:<code>`, non-cryptographic — see [Threat Model](#multiplayer-networking--room-code-threat-model)), GGPO `--input-delay:0..4` + clock-drift pacing, periodic 60-frame `SimFrame` FNV-1a64 desync detector on reliable channel 1, and portable `.rep` deterministic replays (`--record-rep` / `--play-rep`, preserving `SoilParams` & `centerlineStart`).
4. **Hardened Standalone WebGL Racer (`play.html`), Pure-Nimony ARS (`tank3d_multilap.nim`), Cross-Platform C-ABI RL Library (`tank3d_vec_env.nim`, `train_ppo.py`), & Archived MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)**
   - `play.html` stays 100% single-file offline (zero external URLs/deps), with CI-verified bit-for-bit `H256` duel + `H48` solo Q8 weight exports (`scripts/export_play_weights.py`), verbatim JS-vs-Nimony terrain physics parity (`tests/test_play_html.mjs`), WebGL shader compile/link error overlays, and `webglcontextlost`/`webglcontextrestored` resource recovery.
   - `libtank3d_env.{so,dylib,dll}` exposes `tank3d_step` + additive `tank3d_step_ex` (Pardo truncation `final_obs` capture), validated across Linux (`x86_64`) and macOS (`arm64`) CI.

---

## Nimony 6.0.0 Compile-Time Architecture & Invariant Suite

Rather than relying on runtime assertions or defensive null checks, this repo encodes its core safety and determinism invariants directly in Nimony 6.0.0's type system and compiler pipeline — verified on every commit by `make test-invariants` (all **16** compile-time proofs: 14 negative + 2 positive controls + **`5/5` FLMM** maintainability gate):

1. **Zero `lenientnils` Repo-Wide:** Strict non-nil `ptr` / `cstring` enforced across all `.nim` modules (including `examples/mujoco_backend/`). Fallible C constructors (`SDL_CreateGPUDevice`, `ma_shim_engine_create`, `SDL_OpenGamepad`, `mj_loadXML`) return `nil ptr T`, are narrowed once at the boundary into `GpuSession` / `NetSession` / `AudioState` / `GamepadHandle`, and every internal proc takes guaranteed non-nil `ptr T`.
2. **`.passive` Coroutines (`match_coro.nim`):** Linear, non-blocking 30 Hz state machines (`delay()` + `suspend()` on a 1-slot `TickScheduler`) driving the ENet `--host`/`--join` handshake, room-code/protocol-version filtering, 3-2-1 countdown, timeout transitions, and post-match rematch voting without blocking the 60–144 Hz SDL3 render loop.
3. **Compile-Time Mono Spatial Audio (`miniaudio.nim`):** `MonoPcm*[N: static int]` enforces mono-only 3D buffers at compile time (CTFE-baked into `.rodata`), move-only RAII (`=copy {.error.}`, `=wasMoved`, `=destroy`) locks down `SpatialVoice` & `VoicePool[N]` (`cursor: range[0..N-1]`), and attenuation `Meters` rolloff derives `AudioMaxDist = ArenaDiag` (`80.0 m`) directly from `ArenaW` and `ArenaD` at compile time.
4. **Move-Only RAII Gamepad & Haptics (`gamepad.nim`):** `GamepadHandle` deletes `=copy` (`{.error.}`) and auto-closes via `=destroy`, while rumble impulses deduplicate against `SimFrame` watermarks so ENet rollbacks never double-rumble.
5. **Definition-Site Checked Concepts (`ppo_policy.nim`, `client_sim.nim`):** `Policy` (`decide(p, obs)`) and `SimBackend` (`stepSim`, `snapshotSim`, `stateHash`, `currentFrame`) monomorphize with zero vtable overhead and fail at instantiation if any conformance drifts. `ClientWorld` is currently the sole `SimBackend` conformance (`rollbackAndResim` is concrete to `ClientWorld`; `examples/mujoco_backend/` is an archived standalone C-API PoC, not a drop-in `SimBackend` backend).
6. **Zero-Cost `distinct` Units (`client_sim.nim`):** `SimFrame` (`distinct uint32`), `Meters` (`distinct float32`), and `Radians` (`distinct float32`) prevent mixing render ticks with sim frames or degrees with radians at zero runtime cost.
7. **Live NIF Compiler Plugin (`plugins/check_sim_purity.nim`) & `5/5` FLMM Gate (`scripts/check_flmm.py`):** A Nimony template plugin (`template deterministicSim*(body: typed)`) walks the immediate typed NIF AST of each `deterministicSim:` block (guarding `stepClientWorld`, `rollbackAndResim`, and `client_sim.nim` tick helpers) and rejects direct `CallX`/`CmdX` calls whose resolved callee basename is in `ForbiddenCalls` (heap alloc/resize: `alloc*`/`realloc`/`newSeq`/`setLen`/`newString*`; RNG/wall-clock: `rand`/`randomize`/`SDL_GetTicks`/`epochTime`/`getTime`; GPU/HUD/audio/stdout I/O: `SDL_AcquireGPUCommandBuffer`/`SDL_UploadToGPUTexture`/`SDL_BeginGPURenderPass`/`igNewFrame`/`igPrepareDrawData`/`ma_shim_voice_start`/`echo`/`write`/`writeLine`). **Exact scope:** this is a tree-local syntactic/symbol check (after template expansion, before `{.inline.}` expansion), **not** a whole-program purity or type-validation proof — it does not ban `add`, does not resolve indirect proc-variable calls, and does not inspect bodies of unannotated helpers, foreign modules (`tank3d_core.nim`), stdlib internals, or permitted C `importc` calls (`memcpy`/`memset`). `scripts/check_flmm.py` enforces **Ozturk (2025) `5/5` FLMM** (`H = 0.0%`, `VH = 0.0%`, `M <= 25.0%`) across all **24** root/plugin `.nim` files (`9,558 LOC`, `613` procs: `L=90.0% M=10.0% H=0.0% VH=0.0%`).

---

## Measured Results (4-vCPU Xeon Platinum 8581C, Zero-Contention)

| Mode | Details | Throughput / Latency | Result |
| :--- | :--- | :--- | :--- |
| **Pure-Nimony Physics (`tank3d_core.nim`)** | 64 envs × 4T (`nimony c --opt:speed --cpuPreset:x86-64-v3`, `-ffp-contract=off`, bounds checks ON) | **2.66M–3.43M env-steps/sec** | Bit-exact IEEE-754 parity with Rust (`2.81M`) & strict-FP C++ (`3.13M`) |
| **Cross-OS Determinism (`make test-cross-os-hash`)** | Linux `x86_64` GCC vs macOS `arm64` Clang vs Windows `x86_64` UCRT64 | Enforced on every CI push | **100% bit-identical** (`core=521219377019393788`, `client=1368095660827110168`) |
| **Zero-Copy Observation (`buildObsForTank`)** | `tank3d_core.buildObsCore` direct pass vs legacy 48 KiB `EnvSlot` copy (`#45`) | **`109.3 ns/call`** (**`20.8×`** faster vs `2,274 ns`) | Bit-exact `0.0` float32 diff; eliminates 96 KiB stack `memset`+`memcpy` per call |
| **`||<` 3D `SoilParams` Sweep (`make soil-sweep`)** | 12 configs × 8 full episodes (`118,284` env-steps, both formations & policies) | **`4.78 s`** (**`24.8k` env-steps/sec** on 4 cores) | `balanced` preset cuts stalls **`87.5% → 0.0%`** & lifts gates `17.4 → 24.4` |
| **Solo OpenBLAS PPO (`make ppo-blas`)** | `Hid=48` (6.9k params), `4×B=256` `||<` + `OPENBLAS_NUM_THREADS=1` | **69.8k–70.7k end-to-end steps/sec** (**1.94×** vs scalar) | **18/18 gates** fixed; **81%** unseen 3-lap tracks (`assets/ppo_weights_h48.bin`) |
| **Competitive Self-Play PPO (`make ppo-selfplay`)** | `Hid=256` (`O=28, A=4`, `PPO2`), `4×B=256` `||<` 1T OpenBLAS, Net2WiderNet + self-play | **`8.20e-8`** 4-worker BLAS-vs-scalar parity | **74/100 (74%)** paired P0+P1 win rate vs solo `Hid=48`; see `docs/selfplay_diagnostics.md` |
| **ENet UDP Rollback (`make rollback`)** | 2-peer loopback UDP, ~125 ms delay, 11% drops, 600 frames | **`1.20 µs`** `memcpy` snap / **`17.45 µs`** 8-frame re-sim / **`1.0 KB/s`** wire | **Bit-exact** `0/49,308` byte diffs across 229 rollbacks |
| **WAN Rollback & Replay (`make client-wan-test`)** | 1,200f simulated WAN (140 ms RTT ±25 ms, 5% loss, 2% skew, `delay=2`) + live `.rep` | `maxRollbackDepth=4`, 1-bit flip detected at next 60f checkpoint | **Bit-exact** across Host, Join, and `--play-rep` (`FNV1a64` identical) |
| **Native `SDL_gpu` Client (`make client*`)** | Vulkan SPIR-V / Metal MSL / D3D12 DXIL + glTF 2.0 + hardware PCF shadows + ImGui + 3D audio | **445 KB** lean (`2.1 MB` full HUD+Audio) | Verified on Linux (`llvmpipe` offscreen + 15s H.264 duel video), macOS `arm64`, and Windows `x86_64` |
| **Python `ctypes` → `libtank3d_env.{so,dylib}`** (`make bench`) | 64 vectorized envs via `||<`, additive `tank3d_step_ex` truncation API | **~1.27M 3D env-steps/sec** | `119 KB` `.so` (`libc.so.6` only); CI-verified on Linux `x86_64` & macOS `arm64` |
| **Browser `play.html` Parity (`make test-play-html`)** | Verbatim `play.html` JS vs Nimony `tank3d_core`/`client_sim` (5 scenarios + Q8) | `posErr=5.79e-6`, `hErr=1.12e-5` (3,072 cells) | Bit-exact Q8 payload match for both `H256` duel (`74,268 B`) & `H48` solo (`3,530 B`) |
| **MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)** | 64 race-free `mjModel`s (`<size memory="512K"/>`) + live `hfield_data` | **`155k–177k` env-steps/sec** / **`0.198 µs`** `mj_getState` + hfield snap | `0.0` drift on `qpos`/`qvel`/`mjSTATE_INTEGRATION`/`hfield` (8 & 24 steps), `8/8` fault checks, `5/5` FLMM |

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `tank3d_core.nim` | Shared 6-DOF tracked tank physics, 2.5D multi-pass Bekker–Wong soil grid (`SoilParams`, `{.passC: "-ffp-contract=off".}`), `sampleSoilObs`, zero-copy `buildObsCore`, and `stepSlotCapture` |
| `client_sim.nim` | Headless deterministic 2-tank + HE crater + `memcpy` rollback + `SimBackend` concept + `func interpolate` (`RenderState`) + `SimFrame`/`Meters`/`Radians` + stack-allocated `AudioQueue` |
| `tank_client.nim` | Cross-platform `SDL3` + `SDL_gpu` client (Vulkan/Metal/D3D12, hardware PCF shadows, glTF 2.0 tanks, rollback smoothing, `--soil-preset`, `--centerline`, live ENet `--host`/`--join`, `--record-rep`/`--play-rep`, `--record-rgba`, `--shot-on-phase`) |
| `sdl3_gpu.nim` | Pure-Nimony strict non-nil `importc` binding to SDL3 windowing, input, `SDL_Gamepad`, and `SDL_gpu` (0 C shim, ABI-verified against SDL `3.4.22` headers) |
| `client_hud.nim` / `cimgui.nim` | Compile-time gated (`-d:hud`) Dear ImGui `v1.93.1` HUD: main menu, Host/Join/room picker, live offline Bekker–Wong `fieldPairs` soil sandbox, Yaw Assist / Centerline Grid toggles, race podium, and rematch overlay (`third_party/cimgui_sdl3.cpp`) |
| `miniaudio.nim` / `audio_engine.nim` | Compile-time gated (`-d:audio`) `MonoPcm[N]` CTFE waveforms, move-only `VoicePool[N]`, `ArenaDiag` (`80 m`) compile-time rolloff, and `SimFrame`-deduplicated `miniaudio 0.11.26` 3D spatializer (`third_party/miniaudio_shim.c`) |
| `cgltf.nim` / `assets/tank.glb` | Thin `cgltf.h` v1.15 loader (`third_party/cgltf_shim.c`) + CC0 procedural glTF 2.0 articulated tank generator (`scripts/gen_tank_glb.py`) |
| `vfx.nim` | Pure client-side stack-allocated (`array[256, Particle]`) mud spray, muzzle flash, and HE smoke/ember VFX synced to `SimFrame` |
| `gamepad.nim` | Move-only RAII `SDL_Gamepad` hot-plug controller (WASD-style + twin-stick) & rollback-safe `SimFrame` rumble haptics |
| `match_coro.nim` | Exhaustive `NetSession` sum type + non-blocking 30 Hz `.passive` coroutine lobby, deterministic 32-bit FNV-1a room-code/protocol filter (non-cryptographic), 3-2-1 countdown, and rematch voting |
| `wan_replay.nim` / `wan_test.nim` | GGPO `--input-delay`, clock-drift pacing, 60-frame FNV-1a64 desync detector, `.rep` replay recorder/player (preserving `SoilParams` & `centerlineStart`), and 1,200-frame simulated WAN stress test |
| `ppo_policy.nim` | Definition-site checked `Policy` concept + fail-closed IEEE-754 finiteness loader for legacy headerless (`Hid=48`/`Hid=256`) and versioned `PPO2` duel weights |
| `train_ppo.nim` / `train_selfplay.nim` | Solo PPO trainer (`-d:useBlas -d:blasParChunks -d:hid256`) and 2-tank competitive self-play PPO trainer (`assets/ppo_weights_h256_duel.bin`) |
| `soil_sweep.nim` | Zero-heap `||<`-parallel 3D `SoilParams` sweep harness benchmarking mud sinkage, belly drag, stalls, gate throughput, and rut/rim geometry across presets & formations (`make soil-sweep`) |
| `tank3d_vec_env.nim` / `tank3d_env.py` / `train_ppo.py` | Cross-platform C-ABI shared library (`tank3d_step` + `tank3d_step_ex`), Python `ctypes`/NumPy/PyTorch wrapper, and validated PyTorch PPO trainer |
| `tank3d_multilap.nim` | Pure-Nimony Augmented Random Search (ARS) trainer with 0-ULP `tank3d_core.stepSlot` scoring parity and bitwise serial-vs-`||<` determinism |
| `openblas.nim` / `enet.nim` | Minimal cross-platform `importc` bindings to `cblas_sgemm` (`11 LOC`) and `libenet` (`76 LOC`) |
| `enet_rollback.nim` | 2-peer loopback UDP GGPO-style deterministic `memcpy` rollback verifier + micro-benchmarks |
| `shaders/` | GLSL 450 shaders (`terrain.{vert,frag}`, `mesh.{vert,frag}`, `shadow.frag`) compiled to `.spv`, `.msl`, and `.dxil` with hardware `sampler2DShadow` PCF & dynamic `textureSize` |
| `plugins/check_sim_purity.nim` | Live Nimony NIF template plugin rejecting direct denylisted alloc/RNG/clock/IO/GPU/HUD/audio calls inside `deterministicSim:` blocks (tree-local, not call-graph) |
| `scripts/` | `build_deps.sh`, `trusted_digests.sha256`, `verify_sha256.sh`, `check_prereqs.sh`, `compile_shaders.sh`, `test_invariants.sh`, `check_flmm.py`, `check_cpu_baseline.py`, `verify_ppm.py`, `export_play_weights.py`, `gen_tank_glb.py`, `render_duel_video.sh`, `package_release{,_macos,_win}.sh` |
| `tests/` | 23 automated regression, ABI, determinism, gradient, browser-parity, physics, supply-chain, and Makefile portability test suites (`make test-wave1`..`test-wave6`) |
| `docs/` | Empirical & engineering audit reports: [`threat_model.md`](docs/threat_model.md), [`supply_chain.md`](docs/supply_chain.md), [`soil_sweep_report.md`](docs/soil_sweep_report.md), [`selfplay_diagnostics.md`](docs/selfplay_diagnostics.md), [`ars_eval_report.md`](docs/ars_eval_report.md), [`play_html_parity.md`](docs/play_html_parity.md), [`shadow_audio_investigation.md`](docs/shadow_audio_investigation.md) |
| `.github/workflows/ci-release.yml` | 3-OS CI & automated release pipeline (`ubuntu-24.04`, `macos-latest` arm64, `windows-2022` x86_64) with SHA-256 download verification & cross-OS hash comparison |
| `play.html` | Self-contained zero-dependency 3D WebGL browser tank racer (WASD+Mouse vs embedded Q8 `H256`/`H48` PPO AI, WebGL shader/context-loss handling, Nimony physics parity) |
| `examples/mujoco_backend/` | Archived standalone MuJoCo 4.2.0 C-API proof-of-concept (`test_mujoco_faults.sh` 8/8 checks, `0.198 µs` `mj_getState` snapshots, zero `lenientnils`, `5/5` FLMM; does not implement `SimBackend` or `EnvSlot`) |

---

## Controls

| Action | Keyboard + Mouse | Gamepad (`SDL_Gamepad`) |
| :--- | :--- | :--- |
| **Drive / Steer** | `W`/`S` throttle, `A`/`D` steer (`Shift` boost) | Left stick (or `LT`/`RT` twin-stick) |
| **Aim Turret** | Mouse cursor over terrain | Right stick |
| **Fire HE Shell** | Left Click or `Space` | `RB` or `RT` |
| **Cycle Camera** (`Chase` / `Overview` / `Gunner`) | `C` | `Back` / `View` |
| **Toggle Yaw Assist / Centerline Start Grid** | `Y` / `G` | HUD checkboxes |
| **Unflip Tank** | `R` | `Y` / `Triangle` |
| **Reset / Rematch / Quit** | `F` / HUD buttons / `Esc` | `LB` / `Esc` |

---

## Quick Start

Download a pre-built release from [Releases](https://github.com/gavmor/nimony-tank3d-rl/releases/latest), open `play.html` directly in any browser, or build from source using the per-OS prerequisites below.

### Compiler Requirement (Nimony 6.0.0)

- **Pinned & CI-verified build:** **`nimony 6.0.0-a02d1c5c4`** on `PATH` (from [`nightly-6.0.0-a02d1c5c4`](https://github.com/nim-lang/nimony-website/releases/tag/nightly-6.0.0-a02d1c5c4): `nimony-6.0.0-a02d1c5c4-linux_amd64.tar.xz`, `macos_arm64.tar.xz`, or `windows_amd64.zip`). Newer Nimony 6.0.0 nightlies may work, but CI enforces exact strict-non-nil / NIF-plugin compatibility against `6.0.0-a02d1c5c4`.
- **Production backend (`nimony c`) vs native backend (`nimony n`):** All production builds, clients, and shared libraries use **`nimony c`** (C backend with `-ffp-contract=off` and `--cpuPreset:x86-64-v3` on `x86_64`). The experimental native backend (`nimony n`, `make ppo-native-n`) supports executables only (no `--app:lib`) and must not be passed `--cpuPreset:x86-64-v3` (see issue `#1`).

> **CPU Baseline (`x86_64` releases):** Prebuilt Linux and Windows `x86_64` bundles target **`x86-64-v3`** (AVX2, BMI1/BMI2; Intel Haswell 2013+ / AMD Excavator 2015+) with `-ffp-contract=off` (0 FMA, 0 AVX-512), verified per release by `scripts/check_cpu_baseline.py`.
> The `x86-64-v3` requirement comes from the compiled Nimony client/RL binaries (bundled `libSDL3` uses runtime CPU dispatch and `libenet` is `x86-64-v1`); a Vulkan 1.1+ (Linux/Windows) or Direct3D 12 (Windows) GPU driver is required for 3D rendering.
> To build from source for older `x86_64` CPUs without AVX2/BMI2, override the preset with `make C_PRESET="" lib rollback client client-hud client-audio client-full`.

### Prerequisites by OS (System Packages vs `make deps`)

**What `make deps` (`scripts/build_deps.sh`) builds automatically:**
- **SDL3 `3.4.22`** into `$SDL3_PREFIX` (default `$HOME/sdl3` on Linux/macOS; on Windows MSYS2 it uses the preinstalled `/ucrt64` package from `mingw-w64-ucrt-x86_64-sdl3`)
- **Dear ImGui `v1.93.1`** (`libimgui_sdl3.a`), **miniaudio `0.11.26`** (`libminiaudio_tank.a`), and **cgltf `v1.15`** (`libgltf_tank.a`) into `$DEPS_DIR/lib` (default `$HOME/deps/lib`)
- **ENet `v1.3.18`** (`libenet.a` + `$DEPS_DIR/include/enet/enet.h`) **on Windows MSYS2 only**

**What `make deps` does NOT install (must be installed via host package manager):**
- **ENet on Linux & macOS:** `libenet-dev` (Ubuntu/Debian) or `brew install enet` (macOS) — required by `rollback`, `client*`, `wan-test`, and network tests.
- **Shader compilers:** `glslangValidator` (`glslang-tools` / `glslang`) or `glslc` (`shaderc`) is **required** for Vulkan SPIR-V (`.spv`). `spirv-cross` is **optional on Linux** but **required on macOS** (Metal `.msl`) and **Windows** (HLSL intermediate for DXIL). `dxc` (Windows 10/11 SDK `dxc.exe`) is **optional** for Direct3D 12 `.dxil` locally and required in Windows CI/release builds.
- **OpenBLAS:** `libopenblas-dev` (Linux) — **optional** for clients; **required** for `ppo-blas`, `ppo-blas-256`, `ppo-bench`, `ppo-selfplay`, `test-wave4-ppo`, and `test-wave4-selfplay`.
- **Python 3:** **Required** for `test-invariants` / `check-flmm`, `bench`, `test-vec-env`, `test-ctypes-env`, `test-train-ppo-py`, `test-play-html`, `ppo-torch` (plus PyTorch), and `play`.
- **Node.js (`node`):** **Optional** — required only for `test-play-html` / `test-wave5`.

#### Linux (Ubuntu 24.04 / Debian — matches CI)

```bash
# Required for `make deps`, `make client*`, `make rollback`, `make shaders`, `make test-invariants`
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config curl python3 \
  libenet-dev libvulkan-dev glslang-tools \
  libx11-dev libxext-dev libxrandr-dev libxcursor-dev \
  libxi-dev libxfixes-dev libxss-dev libxtst-dev \
  libwayland-dev libxkbcommon-dev libdecor-0-dev libegl-dev

# Optional: OpenBLAS PPO targets, offscreen llvmpipe Vulkan, release packaging & showcase video, play.html tests
sudo apt-get install -y \
  libopenblas-dev mesa-vulkan-drivers vulkan-tools patchelf ffmpeg nodejs
```

#### macOS (Apple Silicon `arm64`, Metal — matches CI)

```bash
xcode-select --install                                    # clang, clang++, make, ar, python3
brew install enet glslang spirv-cross cmake ninja         # ENet + SPIR-V/Metal shader compilers + SDL3 build tools
```

> **Note (macOS local execution):** When running locally compiled client binaries outside a packaged release bundle, set `export DYLD_LIBRARY_PATH="${SDL3_PREFIX:-$HOME/sdl3}/lib:/opt/homebrew/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"` so `dyld` resolves `libSDL3.dylib`.

#### Windows (MSYS2 `UCRT64`, `x86_64`, Vulkan/DX12 — matches CI)

Open the **MSYS2 UCRT64** shell and install the exact CI package set plus GNU `make`:

```bash
pacman -S --needed \
  make \
  mingw-w64-ucrt-x86_64-gcc \
  mingw-w64-ucrt-x86_64-sdl3 \
  mingw-w64-ucrt-x86_64-glslang \
  mingw-w64-ucrt-x86_64-spirv-cross \
  mingw-w64-ucrt-x86_64-python
```

Install Nimony `6.0.0-a02d1c5c4` (`nimony-6.0.0-a02d1c5c4-windows_amd64.zip`) into `C:\nimony`, then run the same portable Make targets as Linux/macOS:

```bash
export PATH="/c/nimony/bin:$PATH"
# Optional: Windows 10/11 SDK dxc.exe is auto-detected by `make shaders` under
# '/c/Program Files (x86)/Windows Kits/10/bin/*/x64/dxc.exe' (or set DXC=/path/to/dxc.exe)
# for Direct3D 12 .dxil shaders; Vulkan .spv shaders build without dxc.exe.

make deps                                                 # Builds ImGui, miniaudio, cgltf & static ENet 1.3.18 into $DEPS_DIR
make rollback client client-hud client-audio client-full  # Emits build/*.exe (runs enet_rollback.exe)
make test-cross-os-hash                                   # Cross-OS deterministic simulation hash probe
make test-invariants                                      # 16 compile-time proofs + 5/5 FLMM gate
make client-net-test client-net-test-full client-net-auth-test client-wan-test
make release-pkg VERSION=local                            # Packages & verifies portable Windows .zip
```

### Dependency Discovery Precedence (`SDL3_PREFIX` & `DEPS_DIR`)

`Makefile` and `scripts/build_deps.sh` share one consistent prefix contract:

- **`DEPS_DIR`** defaults to `$(HOME)/deps`, automatically deriving `DEPS_INC ?= $(DEPS_DIR)/include` (added to `CPATH`, including MSYS2 ENet `<enet/enet.h>`) and `DEPS_LIB ?= $(DEPS_DIR)/lib` (added to `LIBRARY_PATH`). Running `DEPS_DIR=/custom/deps make deps` followed by `DEPS_DIR=/custom/deps make client-full` discovers both headers and static archives automatically without exporting `DEPS_LIB` separately; explicit `DEPS_INC` / `DEPS_LIB` overrides still take precedence.
- **`SDL3_PREFIX`** resolves in strict priority order so a system `pkg-config sdl3` never silently overrides the pinned SDL `3.4.22` installed by `make deps`:
  1. **Explicit `SDL3_PREFIX`** (CLI or environment override — also forwarded to `make deps`)
  2. **Pinned local prefix `$(HOME)/sdl3`** (selected whenever `$(HOME)/sdl3/include/SDL3/SDL.h` exists)
  3. **System `pkg-config --variable=prefix sdl3`** fallback (expects SDL 3.2+ / 3.4+; to force a system install when `$(HOME)/sdl3` exists, pass `SDL3_PREFIX="$(pkg-config --variable=prefix sdl3)"`)
  4. **Platform fallback** (`/ucrt64` on MSYS2/MINGW, `$(BREW_PREFIX)` on macOS, `/usr` on Linux)

### Build, Play & Verify (Linux / macOS)

```bash
# 0. Build SHA-256-verified pinned native dependencies (SDL 3.4.22, ImGui v1.93.1, miniaudio 0.11.26, cgltf 1.15)
#    Verifies host tools upfront (scripts/check_prereqs.sh) and archive digests (scripts/trusted_digests.sha256).
make deps

# 1. Compile cross-platform shaders & native 3D client tiers
make client                                       # lean 445 KB binary (SDL_gpu + glTF + hardware PCF shadows + ENet)
make client-hud                                   # + Dear ImGui v1.93.1 Menu, Soil Sandbox & Lobby HUD (-d:hud)
make client-audio                                 # + miniaudio 3D spatial audio (-d:audio)
make client-full                                  # + HUD + 3D spatial audio (-d:hud -d:audio, 2.1 MB)

# 2. Play, spectate, tune soil presets, host/join, or record replays
./build/tank_client_full                                                # Main menu / Human vs PPO AI
./build/tank_client_full --weights:assets/ppo_weights_h256_duel.bin     # Human vs Hid=256 competitive HE-firing AI
./build/tank_client_full --weights:assets/ppo_weights_h256_duel.bin --spectate --centerline --soil-preset:balanced
./build/tank_client_full --host 17400 --room:mud2026 --input-delay:2 --record-rep:match.rep
./build/tank_client_full --join 127.0.0.1 17400 --room:mud2026 --input-delay:2
./build/tank_client_full --play-rep:match.rep                           # Deterministic replay playback
./build/tank_client_full --cam:chase --record-rgba:frames.rgba --steps:300
./build/tank_client_full --host 17400 --shot-on-phase:countdown --headless-shot:lobby.ppm

# 3. Run compile-time invariants, FLMM 5/5 gate, full Wave 1–6 verification & networking tests
make test-invariants                              # 16 compile-time proofs (14 negative + 2 positive) + 5/5 FLMM gate
make check-flmm                                   # Ozturk (2025) FLMM 5/5 check standalone
make test-cross-os-hash                           # Cross-OS bit-exact core + client simulation hash probe
make test-wave1 test-wave2 test-wave4 test-wave5 test-wave6
make client-shot                                  # Offscreen Vulkan render verification (llvmpipe/GPU)
make client-net-test                              # 2-process bit-exact ENet rollback
make client-net-test-full                         # 2-process rollback + spatial audio deduplication
make client-net-auth-test                         # Mismatched room-code rejection + matching-code parity (filter test, not security)
make client-wan-test                              # 1,200f WAN jitter/loss/skew + desync detector + .rep roundtrip
make release-pkg VERSION=local                    # Build & smoke-test portable OS release archive
make release-video                                # Render 15s 720p H.264 DR-PPO duel smoketest (accepts DUEL_VIDEO_ARGS)

# 4. Sweep 3D SoilParams & train PPO in Nimony (sharded 1T OpenBLAS or zero-dep scalar)
make soil-sweep                                   # ||<-parallel 3D SoilParams sweep (12 presets, 96 episodes in ~4.8s)
make ppo-selfplay                                 # 2-tank competitive Hid=256 self-play PPO (4x B=256 ||<)
./build/train_selfplay --eval-only                # Verify scalar/BLAS parity & 100-match paired P0+P1 win rate
make ppo-blas                                     # Solo Hid=48 (~70.7k sps)
make ppo-blas-256                                 # Solo Hid=256 (144k params, ~6.0x faster backprop)
make ppo-native                                   # Zero external dependencies (scalar loops)
make ppo-bench                                    # Quick 16-update OpenBLAS PPO benchmark
make rollback                                     # Headless ENet UDP + memcpy rollback benchmark

# 5. Browser fallback (zero native deps, parity-verified by `make test-play-html`)
make play                                         # serves play.html on http://localhost:8080/play.html
```

### Target / Platform Support Matrix

| Make Target(s) | Linux `x86_64` | macOS `arm64` | Windows MSYS2 `UCRT64` | Notes / Extra Dependencies |
| :--- | :---: | :---: | :---: | :--- |
| `deps`, `shaders`, `client`, `client-hud`, `client-audio`, `client-full` | CI-verified | CI-verified | CI-verified | Emits `build/tank_client*` on Unix, `build/tank_client*.exe` on Windows |
| `rollback`, `wan-test`, `test-cross-os-hash`, `test-invariants`, `check-flmm` | CI-verified | CI-verified | CI-verified | `test-invariants` / `check-flmm` require Python 3 |
| `client-net-test`, `client-net-test-full`, `client-net-auth-test`, `client-wan-test` | CI-verified | CI-verified | CI-verified | Loopback 2-peer ENet + `.rep` tests (run via POSIX/MSYS2 bash) |
| `release-pkg` | CI-verified | CI-verified | CI-verified | Dispatches to `package_release.sh` (Linux, needs `patchelf`), `package_release_macos.sh`, or `package_release_win.sh` |
| `lib` (default `all`), `test-ctypes-env` | CI-verified | CI-verified | Portable | Emits `libtank3d_env.{so,dylib,dll}` & auto-loads in `tank3d_env.py` |
| `bench`, `test-vec-env` | CI-verified | Portable | Portable | C ABI (`test_vec_env_c.c`) + Python ABI (`test_vec_env_abi.py`) |
| `ppo-blas`, `ppo-blas-256`, `ppo-bench`, `ppo-selfplay`, `test-wave4-ppo`, `test-wave4-selfplay` | CI-verified | Requires OpenBLAS | Requires OpenBLAS | Links `-lopenblas` (`libopenblas-dev` on Linux) |
| `ppo-torch` | Supported | Portable | Portable | Requires Python 3 + PyTorch + `make lib` |
| `es`, `ppo-native`, `soil-sweep`, `test-ppo-loader`, `test-wave4-ars`, `test-wave5-physics`, `test-train-ppo-py`, `play` | Supported | Supported | Supported | Zero native graphics/BLAS deps (`test-train-ppo-py` & `play` need Python 3) |
| `ppo-native-n` | Experimental | Experimental | Experimental | `nimony n` native backend (executables-only, no `--cpuPreset`) |
| `test-wave1`, `test-wave2`, `test-gltf-nodes`, `test-wave5-graphics-audio` | CI-verified | Portable | Portable | Requires `make deps` + ENet + shaders; CI currently runs on Linux |
| `test-play-html`, `test-wave5` | CI-verified | Supported | Supported | Requires Python 3 + Node.js (`node`) |
| `test-wave6`, `test-wave6-deps`, `test-wave6-makefile` | CI-verified | Supported | Supported | Isolated supply-chain SHA-256, dependency pin, preflight & `make -n` tests (see [`docs/supply_chain.md`](docs/supply_chain.md)) |
| `client-shot`, `release-video` | CI-verified | Linux-oriented | Linux-oriented | Offscreen Vulkan (`SDL_VIDEODRIVER=offscreen`, `llvmpipe`/GPU); `release-video` requires `ffmpeg` |

---

## Multiplayer Networking & Room-Code Threat Model

The `--room:<code>` flag (default `"public"`) is a **non-cryptographic room-label and protocol-version filter**, not an authentication or encryption mechanism. See **[`docs/threat_model.md`](docs/threat_model.md)** for the full threat model and implementation audit.

- **How it works:** `computeRoomToken` (`match_coro.nim`) hashes `NetProtoVersion` (`1`) and the room code with a deterministic, unkeyed **32-bit FNV-1a** function (mapping `0` to `1`). The joining peer sends that `uint32` in the cleartext ENet UDP `CONNECT` header `data` field (`enet_host_connect`), and `runHostLobby` disconnects mismatches with `DisconnectBadRoomToken` (`0xBAD00001`).
- **What it DOES provide:** Accidental cross-room and protocol-version filtering between cooperative, friendly peers so builds on different room labels or incompatible `NetProtoVersion` values do not join the wrong lobby.
- **What it DOES NOT provide:**
  - **No encryption / confidentiality:** All ENet UDP packets (`CONNECT` `data`, channel-0 `InputPacket`, channel-1 `SyncCheckPacket` & `RematchMagic`) are sent in cleartext.
  - **No cryptographic authentication:** No key, salt, nonce, MAC, or challenge–response; the joining peer does not authenticate the host.
  - **No anti-replay, anti-spoofing, MITM, brute-force, or DoS protection:** Any on-path observer can capture and replay the static 32-bit token verbatim, inject/spoof UDP packets, or fill the host's 2-peer UDP lobby (`ENET_HOST_ANY` / `0.0.0.0`).
  - **No local secrecy:** `tank_client.nim:startNetLobby` prints `room='<roomCode>'` verbatim to stdout; `--room:<code>` is visible in CLI history/`ps`; the HUD `"Room Code"` field (`client_hud.nim`) is unmasked text. **Never reuse passwords or secrets as room codes.**
- **Test scope (`make client-net-auth-test`):** Retained under its existing target name for CI continuity; it verifies functional mismatch rejection (`frame=0`, `"Invalid room code or protocol mismatch"`) and subsequent matching-code `FNV1a64` parity—it does **not** test cryptographic security, anti-replay, or DoS resistance.
- **Deployment guidance:** Use directly on a **trusted LAN**, or tunnel UDP through an encrypted, authenticated overlay VPN (**WireGuard**, **Tailscale**, etc.) when playing over the public Internet/WAN. Do not port-forward the host UDP port directly to untrusted networks assuming `--room` provides access control.

---

## Observation, Action & Info Layout

- **Base Observation (`ObsDim = 21` × `float32`):**
  - `[0..2]` body-frame velocity `(fwd, lat, up)`
  - `[3..5]` pitch `sin`, roll `sin`, yaw rate
  - `[6..8]` current checkpoint direction `(fwd, right)` and normalized distance
  - `[9..10]` next checkpoint direction `(fwd, right)`
  - `[11..13]` near-ahead (`+6.5 m`) mud softness `(left, center, right)`
  - `[14..16]` near-ahead (`+6.5 m`) live carved `rutDepth` `(left, center, right)`
  - `[17..19]` mid-ahead (`+11.5 m`) relative elevation `(left, center, right)`
  - `[20]` chassis belly-pan mud drag
- **Competitive Duel Extension (`DuelObsDim = 28` × `float32`, `PPO2`):**
  - `[21..24]` rival relative `(dx, dz, vx, vz)` in ego body frame
  - `[25..26]` nearest incoming enemy HE shell `(dx, dz)` in ego body frame
  - `[27]` cannon ready flag (`fireCd == 0`)
- **Action Space:**
  - Solo (`ActDim = 2` in `[-1, 1]`): `[left_track_throttle, right_track_throttle]`
  - Competitive Duel (`DuelActDim = 4` in `[-1, 1]`): `[left_track, right_track, turret_aim_lead, he_fire_trigger]`
- **Terminal Info (`4` × `float32`, valid when `done[i] == 1`):** `[episode_return, gates_cleared, max_rut_m, finished_flag]`; `tank3d_step_ex` / `Tank3DVecEnv.step_ex()` additionally reports external time-limit `truncated[i]` (`uint8`) and pre-reset `final_obs[i]` (`ObsDim × float32`) for Pardo et al. (2018) value bootstrapping.

## License

MIT
