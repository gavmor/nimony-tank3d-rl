# nimony-tank3d-rl

[![CI & Release](https://github.com/gavmor/nimony-tank3d-rl/actions/workflows/ci-release.yml/badge.svg)](https://github.com/gavmor/nimony-tank3d-rl/actions/workflows/ci-release.yml)
[![Latest Release](https://img.shields.io/github/v/release/gavmor/nimony-tank3d-rl?label=latest%20release)](https://github.com/gavmor/nimony-tank3d-rl/releases/latest)
[![FLMM Maintainability](https://img.shields.io/badge/FLMM-5%2F5%20stars%20(H%3D0%25)-brightgreen)](#nimony-600-compile-time-architecture--invariant-suite)

A [Nimony 6.0.0](https://nimony.org/) **6-DOF 3D tracked tank** simulation, RL trainer, and cross-platform native `SDL3` + `SDL_gpu` multiplayer client on a **2.5D multi-lap deformable soil grid** (Bekker–Wong-inspired rut carving, lateral mud berms, thixotropic multi-pass soil churning, HE cratering, and hull belly-out drag).

> **Download & Play Immediately:** Every green `main` push publishes portable pre-built bundles on [**Latest Releases**](https://github.com/gavmor/nimony-tank3d-rl/releases/latest):
> - **Linux `x86_64`** (`.tar.gz` — Vulkan SPIR-V, `$ORIGIN/lib` bundling `libSDL3` + `libenet`, `libtank3d_env.so`)
> - **macOS `arm64`** (`.tar.gz` — Apple Silicon Metal MSL + SPIR-V, `@executable_path/lib` bundling `libSDL3` + `libenet`)
> - **Windows `x86_64`** (`.zip` — Direct3D 12 DXIL + Vulkan SPIR-V, bundling `SDL3.dll` + static `ENet` + MinGW runtime)
> - **`play.html`** — Zero-dependency standalone 3D WebGL browser racer (human vs Q8 PPO AI)

| Competitive `Hid=256` Self-Play Duel (glTF 2.0 + PCF Shadows + HE VFX) | Full-Circuit Deformable Soil Overview & `fieldPairs` HUD |
| :---: | :---: |
| ![Chase view of glTF 2.0 tanks carving ruts and firing HE shells](docs/chase_duel.png) | ![Overview of 64x48m deformable soil circuit with ImGui inspector](docs/overview_hud.png) |

---

## Core Architecture

1. **Pure-Nimony + Sharded 1T OpenBLAS PPO & 2-Tank Competitive Self-Play (`train_ppo.nim`, `train_selfplay.nim`, `ppo_policy.nim`)**
   - Solo time-trial PPO (`Hid=48` or `-d:hid256` 144k params, analytical backprop with startup gradcheck, `||<` parallel rollouts + `4×B=256` sharded 1T `cblas_sgemm` via 11 LOC `importc` to `libopenblas`).
   - **2-Tank Competitive Self-Play PPO (`train_selfplay.nim`)**: function-preserving Net2WiderNet expansion from solo `Hid=48` (`O=21, A=2`) into `Hid=256` (`O=28, A=4` with rival relative pose/velocity, incoming shell proximity, cooldown, turret lead, and tactical HE fire trigger). Bundled in `assets/ppo_weights_h256_duel.bin` (`290 KB`, versioned `PPO2` header) alongside `assets/ppo_weights_h48.bin` (`28 KB`).
2. **Cross-Platform `SDL3` + `SDL_gpu` Native 3D Client (`tank_client.nim`, `sdl3_gpu.nim`, `cgltf.nim`, `vfx.nim`, `gamepad.nim`)**
   - Queries `SDL_GetGPUShaderFormats(dev)` at startup to automatically load **Vulkan SPIR-V** (`.spv`), **Apple Metal** (`.msl`), or **Direct3D 12** (`.dxil`) compiled from one shared GLSL 450 shader set (`shaders/`).
   - Live `64×48` `RGBA32F` GPU heightmap displacement uploaded strictly after sim/rollback settles via `SDL_GPUCommandBuffer` capability token + headless `client_sim.nim` module boundary.
   - **glTF 2.0 articulated tank meshes** (`assets/tank.glb` loaded via `cgltf.h` v1.15 -> `Hull`, `Turret`, `Barrel` with team tinting and `--no-gltf` procedural fallback), **1024×1024 directional depth shadow map + 3×3 PCF**, and zero-allocation stack-allocated client-side **mud spray / muzzle flash / HE smoke VFX** (`vfx.nim`).
   - **Compile-time strippable tiers**: lean `tank_client` (`374 KB`), `-d:hud` Dear ImGui `v1.93.1` (`client_hud.nim` with main menu, Host/Join/room-code picker, live offline Bekker–Wong soil sandbox via `fieldPairs`, race podium & rematch), `-d:audio` `miniaudio 0.11.26` 3D spatializer (`miniaudio.nim`, `audio_engine.nim`), or `-d:hud -d:audio` (`tank_client_full`).
   - **WASD+Mouse + `SDL_Gamepad` + Twin-Stick** controls with rollback-safe `SimFrame` rumble haptics (`gamepad.nim`).
3. **WAN-Hardened Deterministic ENet UDP Rollback & `.rep` Replays (`enet_rollback.nim`, `match_coro.nim`, `wan_replay.nim`, `wan_test.nim`)**
   - `76 LOC` pure `importc` to `libenet`, flat value-type `WorldState` (`1.20 µs` `memcpy` snapshots, `16.79 µs` 8-frame re-sim, `1.0 KB/s` wire bandwidth).
   - Non-blocking 30 Hz `.passive` coroutine match lifecycle (`npMenu → npWaitingForPeer / npConnecting → npCountdown → npActive → npFinished → rematch`), deterministic 32-bit FNV-1a room-code & protocol-version filter in ENet `CONNECT` `data` (`--room:<code>`, non-cryptographic — see [Threat Model](#multiplayer-networking--room-code-threat-model)), GGPO `--input-delay:0..4` + clock-drift pacing, periodic 60-frame `SimFrame` FNV-1a64 desync detector on reliable channel 1, and portable `.rep` deterministic replays (`--record-rep` / `--play-rep`).
4. **Playable 3D WebGL Browser Racer (`play.html`)**, **pure-Nimony ARS (`tank3d_multilap.nim`)**, **C-ABI `.so` + PyTorch PPO (`tank3d_vec_env.nim`, `train_ppo.py`)**, and **archived standalone MuJoCo 4.2.0 C-API PoC (`examples/mujoco_backend/`)**.

---

## Nimony 6.0.0 Compile-Time Architecture & Invariant Suite

Rather than relying on runtime assertions or defensive null checks, this repo encodes its core safety and determinism invariants directly in Nimony 6.0.0's type system and compiler pipeline — verified on every commit by `make test-invariants` (all **16** compile-time proofs: 14 negative + 2 positive controls + **`5/5` FLMM** maintainability gate):

1. **Zero `lenientnils` Repo-Wide:** Strict non-nil `ptr` / `cstring` enforced across all `.nim` modules. Fallible C constructors (`SDL_CreateGPUDevice`, `ma_shim_engine_create`, `SDL_OpenGamepad`) return `nil ptr T`, are narrowed once at the boundary into `GpuSession` / `NetSession` / `AudioState` / `GamepadHandle`, and every internal proc takes guaranteed non-nil `ptr T`.
2. **`.passive` Coroutines (`match_coro.nim`):** Linear, non-blocking 30 Hz state machines (`delay()` + `suspend()` on a 1-slot `TickScheduler`) driving the ENet `--host`/`--join` handshake, room-code/protocol-version filtering, 3-2-1 countdown, timeout transitions, and post-match rematch voting without blocking the 60–144 Hz SDL3 render loop.
3. **Compile-Time Mono Spatial Audio (`miniaudio.nim`):** `MonoPcm*[N: static int]` enforces mono-only 3D buffers at compile time (CTFE-baked into `.rodata`), move-only RAII (`=copy {.error.}`, `=wasMoved`, `=destroy`) locks down `SpatialVoice` & `VoicePool[N]` (`cursor: range[0..N-1]`), and attenuation `Meters` rolloff derives directly from `GridW * CellSize`.
4. **Move-Only RAII Gamepad & Haptics (`gamepad.nim`):** `GamepadHandle` deletes `=copy` (`{.error.}`) and auto-closes via `=destroy`, while rumble impulses deduplicate against `SimFrame` watermarks so ENet rollbacks never double-rumble.
5. **Definition-Site Checked Concepts (`ppo_policy.nim`, `client_sim.nim`):** `Policy` (`decide(p, obs)`) and `SimBackend` (`stepSim`, `snapshotSim`, `stateHash`, `currentFrame`) monomorphize with zero vtable overhead and fail at instantiation if any conformance drifts. `ClientWorld` is currently the sole `SimBackend` conformance (`rollbackAndResim` is concrete to `ClientWorld`; `examples/mujoco_backend/` is an archived standalone C-API PoC, not a drop-in `SimBackend` backend).
6. **Zero-Cost `distinct` Units (`client_sim.nim`):** `SimFrame` (`distinct uint32`), `Meters` (`distinct float32`), and `Radians` (`distinct float32`) prevent mixing render ticks with sim frames or degrees with radians at zero runtime cost.
7. **Live NIF Compiler Plugin (`plugins/check_sim_purity.nim`) & `5/5` FLMM Gate (`scripts/check_flmm.py`):** A Nimony template plugin (`template deterministicSim*(body: typed)`) walks the immediate typed NIF AST of each `deterministicSim:` block (guarding `stepClientWorld`, `rollbackAndResim`, and `client_sim.nim` tick helpers) and rejects direct `CallX`/`CmdX` calls whose resolved callee basename is in `ForbiddenCalls` (heap alloc/resize: `alloc*`/`realloc`/`newSeq`/`setLen`/`newString*`; RNG/wall-clock: `rand`/`randomize`/`SDL_GetTicks`/`epochTime`/`getTime`; GPU/HUD/audio/stdout I/O: `SDL_AcquireGPUCommandBuffer`/`SDL_UploadToGPUTexture`/`SDL_BeginGPURenderPass`/`igNewFrame`/`igPrepareDrawData`/`ma_shim_voice_start`/`echo`/`write`/`writeLine`). **Exact scope:** this is a tree-local syntactic/symbol check (after template expansion, before `{.inline.}` expansion), **not** a whole-program purity or type-validation proof — it does not ban `add`, does not resolve indirect proc-variable calls, and does not inspect bodies of unannotated helpers, foreign modules (`tank3d_core.nim`), stdlib internals, or permitted C `importc` calls (`memcpy`/`memset`). `scripts/check_flmm.py` enforces **Ozturk (2025) `5/5` FLMM** (`H = 0.0%`, `VH = 0.0%`, `M <= 25.0%`) across all 23 `.nim` files.

---

## Measured Results (4-vCPU Xeon Platinum 8581C, Zero-Contention)

| Mode | Details | Throughput / Latency | Result |
| :--- | :--- | :--- | :--- |
| **Pure-Nimony Physics (`tank3d_core.nim`)** | 64 envs × 4T (`nimony c --opt:speed --cpuPreset:x86-64-v3`, `-ffp-contract=off`, bounds checks ON) | **2.66M–3.43M env-steps/sec** | Bit-exact IEEE-754 parity with Rust (`2.81M`) & strict-FP C++ (`3.13M`) |
| **Solo OpenBLAS PPO (`make ppo-blas`)** | `Hid=48` (6.9k params), `4×B=256` `||<` + `OPENBLAS_NUM_THREADS=1` | **69.8k–70.7k end-to-end steps/sec** (**1.94×** vs scalar) | **18/18 gates** fixed; **81%** unseen 3-lap tracks (`assets/ppo_weights_h48.bin`) |
| **Competitive Self-Play PPO (`make ppo-selfplay`)** | `Hid=256` (`O=28, A=4`, `PPO2`), `4×B=256` `||<` 1T OpenBLAS, Net2WiderNet + self-play | **`5.96e-8`** scalar-vs-BLAS parity | **74/100 (74%)** paired P0+P1 win rate vs solo `Hid=48` (`P0=39/50, P1=35/50`, `avgGates=10.87 vs 5.81`, `515` surgical HE shots) |
| **ENet UDP Rollback (`make rollback`)** | 2-peer loopback UDP, ~125 ms delay, 11% drops, 600 frames | **`1.20 µs`** `memcpy` snap / **`16.79 µs`** 8-frame re-sim / **`1.0 KB/s`** wire | **Bit-exact** `0/49,308` byte diffs across 229 rollbacks |
| **WAN Rollback & Replay (`make client-wan-test`)** | 1,200f simulated WAN (140 ms RTT ±25 ms, 5% loss, 2% skew, `delay=2`) + live `.rep` | `maxRollbackDepth=4`, 1-bit flip detected at next 60f checkpoint | **Bit-exact** across Host, Join, and `--play-rep` (`FNV1a64` identical) |
| **Native `SDL_gpu` Client (`make client*`)** | Vulkan SPIR-V / Metal MSL / D3D12 DXIL + glTF 2.0 + 1024×1024 PCF shadows + ImGui + 3D audio | **374 KB** lean (`2.0 MB` full HUD+Audio) | Verified on Linux (`llvmpipe` offscreen + 2-peer live), macOS `arm64`, and Windows `x86_64` |
| **Python `ctypes` → `libtank3d_env.so`** (`make bench`) | 64 vectorized envs via `||<` | **~1.27M 3D env-steps/sec** | 110 KB `.so`, linked only against `libc.so.6` |
| **MuJoCo 4.2.0 PoC (`examples/mujoco_backend/`)** | 64 race-free `mjModel`s (`<size memory="512K"/>`) + live `hfield_data` | **`176.6k` env-steps/sec** / **`0.180 µs`** `mj_getState` + hfield snap | Archived standalone C-API PoC (not a `SimBackend` / `EnvSlot` backend) |

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `tank3d_core.nim` | Shared 6-DOF tracked tank physics, 2.5D multi-pass Bekker–Wong soil grid (`SoilParams`, `{.passC: "-ffp-contract=off".}`), `sampleSoilObs`, and `EnvSlot` |
| `client_sim.nim` | Headless deterministic 2-tank + HE crater + `memcpy` rollback + `SimBackend` concept + `func interpolate` (`RenderState`) + `SimFrame`/`Meters`/`Radians` + stack-allocated `AudioQueue` |
| `tank_client.nim` | Cross-platform `SDL3` + `SDL_gpu` client (Vulkan/Metal/D3D12, 1024×1024 PCF shadows, glTF 2.0 tanks, rollback smoothing, live ENet `--host`/`--join`, `--record-rep`/`--play-rep`, `--record-rgba`, `--shot-on-phase`) |
| `sdl3_gpu.nim` | Pure-Nimony strict non-nil `importc` binding to SDL3 windowing, input, `SDL_Gamepad`, and `SDL_gpu` (0 C shim) |
| `client_hud.nim` / `cimgui.nim` | Compile-time gated (`-d:hud`) Dear ImGui `v1.93.1` HUD: main menu, Host/Join/room picker, live offline Bekker–Wong `fieldPairs` soil sandbox, race podium, and rematch overlay (`third_party/cimgui_sdl3.cpp`) |
| `miniaudio.nim` / `audio_engine.nim` | Compile-time gated (`-d:audio`) `MonoPcm[N]` CTFE waveforms, move-only `VoicePool[N]`, and `SimFrame`-deduplicated `miniaudio 0.11.26` 3D spatializer (`third_party/miniaudio_shim.c`) |
| `cgltf.nim` / `assets/tank.glb` | Thin `cgltf.h` v1.15 loader (`third_party/cgltf_shim.c`) + CC0 procedural glTF 2.0 articulated tank generator (`scripts/gen_tank_glb.py`) |
| `vfx.nim` | Pure client-side stack-allocated (`array[256, Particle]`) mud spray, muzzle flash, and HE smoke/ember VFX synced to `SimFrame` |
| `gamepad.nim` | Move-only RAII `SDL_Gamepad` hot-plug controller (WASD-style + twin-stick) & rollback-safe `SimFrame` rumble haptics |
| `match_coro.nim` | Exhaustive `NetSession` sum type + non-blocking 30 Hz `.passive` coroutine lobby, deterministic 32-bit FNV-1a room-code/protocol filter (non-cryptographic), 3-2-1 countdown, and rematch voting |
| `wan_replay.nim` / `wan_test.nim` | GGPO `--input-delay`, clock-drift pacing, 60-frame FNV-1a64 desync detector, `.rep` replay recorder/player, and 1,200-frame simulated WAN stress test |
| `ppo_policy.nim` | Definition-site checked `Policy` concept + loader for legacy headerless (`Hid=48`/`Hid=256`) and versioned `PPO2` duel weights |
| `train_ppo.nim` / `train_selfplay.nim` | Solo PPO trainer (`-d:useBlas -d:blasParChunks -d:hid256`) and 2-tank competitive self-play PPO trainer (`assets/ppo_weights_h256_duel.bin`) |
| `openblas.nim` / `enet.nim` | Minimal cross-platform `importc` bindings to `cblas_sgemm` (`11 LOC`) and `libenet` (`76 LOC`) |
| `enet_rollback.nim` | 2-peer loopback UDP GGPO-style deterministic `memcpy` rollback verifier + micro-benchmarks |
| `shaders/` | GLSL 450 shaders (`terrain.{vert,frag}`, `mesh.{vert,frag}`, `shadow.frag`) compiled to `.spv`, `.msl`, and `.dxil` |
| `plugins/check_sim_purity.nim` | Live Nimony NIF template plugin rejecting direct denylisted alloc/RNG/clock/IO/GPU/HUD/audio calls inside `deterministicSim:` blocks (tree-local, not call-graph) |
| `scripts/` | `build_deps.sh`, `compile_shaders.sh`, `test_invariants.sh`, `check_flmm.py`, `gen_tank_glb.py`, `package_release{,_macos,_win}.sh` |
| `docs/threat_model.md` | Multiplayer networking & `--room:<code>` threat model, exact non-guarantees, plaintext logging behavior, and LAN/VPN deployment guidance |
| `.github/workflows/ci-release.yml` | 3-OS CI & automated release pipeline (`ubuntu-24.04`, `macos-latest` arm64, `windows-2022` x86_64) |
| `play.html` | Self-contained zero-dependency 3D WebGL browser tank racer (WASD+Mouse vs embedded Q8 PPO AI) |
| `examples/mujoco_backend/` | Archived standalone MuJoCo 4.2.0 C-API proof-of-concept (`88 LOC` `importc`, live `hfield_data`, `0.180 µs` `mj_getState` snapshots; does not implement `SimBackend` or `EnvSlot`) |

---

## Controls

| Action | Keyboard + Mouse | Gamepad (`SDL_Gamepad`) |
| :--- | :--- | :--- |
| **Drive / Steer** | `W`/`S` throttle, `A`/`D` steer (`Shift` boost) | Left stick (or `LT`/`RT` twin-stick) |
| **Aim Turret** | Mouse cursor over terrain | Right stick |
| **Fire HE Shell** | Left Click or `Space` | `RB` or `RT` |
| **Cycle Camera** (`Chase` / `Overview` / `Gunner`) | `C` | `Back` / `View` |
| **Unflip Tank** | `R` | `Y` / `Triangle` |
| **Reset / Rematch / Quit** | `F` / HUD buttons / `Esc` | `LB` / `Esc` |

---

## Quick Start

Requires [Nimony 6.0.0](https://nimony.org/download.html) on `PATH` (or download a pre-built release from [Releases](https://github.com/gavmor/nimony-tank3d-rl/releases/latest), or open `play.html` directly in any browser).

> **CPU Baseline (`x86_64` releases):** Prebuilt Linux and Windows `x86_64` bundles target **`x86-64-v3`** (AVX2, BMI1/BMI2; Intel Haswell 2013+ / AMD Excavator 2015+) with `-ffp-contract=off` (0 FMA, 0 AVX-512), verified per release by `scripts/check_cpu_baseline.py`.
> The `x86-64-v3` requirement comes from the compiled Nimony client/RL binaries (bundled `libSDL3` uses runtime CPU dispatch and `libenet` is `x86-64-v1`); a Vulkan 1.1+ (Linux/Windows) or Direct3D 12 (Windows) GPU driver is required for 3D rendering.
> To build from source for older `x86_64` CPUs without AVX2/BMI2, override the preset with `make C_PRESET="" lib rollback client client-hud client-audio client-full`.

```bash
# 0. Build pinned native dependencies (SDL 3.4.22, ImGui v1.93.1, miniaudio 0.11.26, cgltf 1.15)
make deps

# 1. Compile cross-platform shaders & native 3D client tiers
make client                                       # lean 374 KB binary (SDL_gpu + glTF + shadows + ENet)
make client-hud                                   # + Dear ImGui v1.93.1 Menu, Soil Sandbox & Lobby HUD (-d:hud)
make client-audio                                 # + miniaudio 3D spatial audio (-d:audio)
make client-full                                  # + HUD + 3D spatial audio (-d:hud -d:audio)

# 2. Play, spectate, host/join, or record replays
./build/tank_client_full                                                # Main menu / Human vs PPO AI
./build/tank_client_full --weights:assets/ppo_weights_h256_duel.bin     # Human vs Hid=256 competitive HE-firing AI
./build/tank_client_full --weights:assets/ppo_weights_h256_duel.bin --spectate
./build/tank_client_full --host 17400 --room:mud2026 --input-delay:2 --record-rep:match.rep
./build/tank_client_full --join 127.0.0.1 17400 --room:mud2026 --input-delay:2
./build/tank_client_full --play-rep:match.rep                           # Deterministic replay playback
./build/tank_client_full --cam:chase --record-rgba:frames.rgba --steps:300
./build/tank_client_full --host 17400 --shot-on-phase:countdown --headless-shot:lobby.ppm

# 3. Run compile-time invariant suite, FLMM 5/5 gate & networking tests
make test-invariants                              # 16 compile-time proofs (14 negative + 2 positive) + 5/5 FLMM gate
make check-flmm                                   # Ozturk (2025) FLMM 5/5 check standalone
make client-shot                                  # Offscreen Vulkan render verification (llvmpipe/GPU)
make client-net-test                              # 2-process bit-exact ENet rollback
make client-net-test-full                         # 2-process rollback + spatial audio deduplication
make client-net-auth-test                         # Mismatched room-code rejection + matching-code parity (filter test, not security)
make client-wan-test                              # 1,200f WAN jitter/loss/skew + desync detector + .rep roundtrip
make release-pkg VERSION=local                    # Build & smoke-test portable Linux tarball

# 4. Train PPO in Nimony (sharded 1T OpenBLAS or zero-dep scalar)
make ppo-selfplay                                 # 2-tank competitive Hid=256 self-play PPO (4x B=256 ||<)
./build/train_selfplay --eval-only                # Verify scalar/BLAS parity & 100-match paired P0+P1 win rate
make ppo-blas                                     # Solo Hid=48 (~70.7k sps)
make ppo-blas-256                                 # Solo Hid=256 (144k params, ~6.0x faster backprop)
make ppo-native                                   # Zero external dependencies (scalar loops)
make ppo-bench                                    # Quick 16-update OpenBLAS PPO benchmark
make rollback                                     # Headless ENet UDP + memcpy rollback benchmark

# 5. Browser fallback (zero native deps)
make play                                         # serves play.html on http://localhost:8080/play.html
```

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
- **Terminal Info (`4` × `float32`, valid when `done[i] == 1`):** `[episode_return, gates_cleared, max_rut_m, finished_flag]`

## License

MIT
