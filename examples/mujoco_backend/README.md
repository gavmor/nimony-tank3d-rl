# MuJoCo 4.2.0 Standalone C-API Proof-of-Concept (`examples/mujoco_backend/`)

This example demonstrates calling **MuJoCo 4.2.0's native C API** directly from Nimony 6.0.0 (**90 LOC** pure `importc` in `mujoco.nim`, **0 lines of C shim**, **zero `lenientnils`**) with:

- Live `m->hfield_data` soil rutting (`64×48` heightfield strictly clamped to `[0.0, 1.0]`, zero cache invalidation needed)
- Race-free 64-environment parallel rollouts across Nimony `std/parfor` (`||<`) using per-worker `mj_copyModel` + `mj_makeData`
- Verified same-process rollback replay via `mj_getState(mjSTATE_INTEGRATION)` / `mj_setState(mjSTATE_INTEGRATION)` + `memcpy(hfield_data)` (`~0.19 µs`, ~25× faster than `mj_copyData`)
- `<size memory="512K"/>` in `tank_terrain.xml` to avoid MuJoCo's `14.0 MiB`/env default `narena` allocation across 64 workers
- Exit-code observable correctness verification (`quit(1)` on scene load failure, missing required bodies, rutting invariant failure, rollback mismatch/non-finite state, or parallel integrity failure; throughput timings remain purely informational)

> **Scope & Backend Boundary (Archived Standalone PoC — NOT a drop-in backend):**
> This directory is a standalone Nimony↔MuJoCo C-interop benchmark and reference example, **not** an interchangeable `SimBackend` (`client_sim.nim`) or `EnvSlot` (`tank3d_core.nim`) backend.
> - `ClientWorld` is currently the sole `SimBackend` conformance in the repository (`rollbackAndResim` is concrete to `ClientWorld`, and `SimBackend` operates on 2-tank `NetInput` + a mutable `AudioQueue`).
> - `bench_mujoco.nim` imports only `mujoco` + stdlib modules and does not implement `SimBackend` or the solo `EnvSlot` step/observation contract.
> - Physical and observation semantics are intentionally unreconciled with the native Bekker–Wong simulation: `tank_terrain.xml` uses Z-up gravity (`0 0 -9.81`), a `0.005 s` timestep, 4 wheeled hinge contacts, and a single chassis on a clamped `[0, 1]` heightfield, whereas `tank3d_core.nim` / `client_sim.nim` use Y-up coordinates, `Dt = 1/30 s`, 6 wheel contacts, multi-pass thixotropic Bekker–Wong softness/rutting, 2 tanks, HE shells/craters, and the 21/28-float RL observation layout.
> - For tracked-tank RL training and tight rollback budgets, the native flat-struct Bekker–Wong solver (`tank3d_core.nim`) runs **~23× faster** (`3.17M–3.43M` vs. `139k` env-steps/sec) with zero external MuJoCo binary dependencies. Treat this example as a starting reference only if you build a separate MuJoCo-based project requiring general-purpose articulated rigid-body contacts.

## Quick Start (Linux x86_64)

> Requires **`nimony c`** (C backend). Do not build with `nimony n -d:useLibc`—the native backend does not parse `<mujoco/mujoco.h>` partial struct offsets.

```bash
cd examples/mujoco_backend

# 1. Download MuJoCo 4.2.0 prebuilt C release (not committed to git)
gh release download 4.2.0 -R google-deepmind/mujoco --pattern '*linux-x86_64.tar.gz'
tar -xzf mujoco-4.2.0-linux-x86_64.tar.gz

# 2. Build & run verification + rollback + 64-env ||< benchmark
#    (Optionally override SDK path with -d:mujocoRoot:/path/to/mujoco-4.2.0)
nimony c --opt:speed --cpuPreset:x86-64-v3 -o:bench_mujoco bench_mujoco.nim
./bench_mujoco

# 3. Run automated verification & fault-injection suite (exits 0 only if all 8 checks pass)
MUJOCO_ROOT=/path/to/mujoco-4.2.0 ./test_mujoco_faults.sh
```

## Verification Invariants & CLI Options

`bench_mujoco` separates **correctness invariants** (which exit non-zero via `quit(1)` with a diagnostic on failure) from **informational throughput/latency measurements** (which never fail a run):

1. **Scene load & pre-step body validation**: Immediately after `mj_loadXML`, `bench_mujoco` verifies heightfield/actuator counts and checks `mj_name2id` (`>= 0`) for `chassis`, `wheel_fl`, `wheel_fr`, `wheel_rl`, and `wheel_rr` once before creating `mjData`, indexing `d.xpos`/`d.cfrc_ext`, or stepping (zero hot-path overhead).
2. **Live soil-rutting verification**: Checks heightfield depression/berm bounds (`[0, 1]`, finite), chassis sinkage, asymmetric wheel tilt, and longitudinal drag delta.
3. **Rollback replay verification**: Checks preallocated `mj_copyData + hfield` and `mj_setState(mjSTATE_INTEGRATION) + hfield` replays with explicit IEEE-754 non-finite (`NaN`/`±Inf`) detection across `qpos`, `qvel`, full `mjSTATE_INTEGRATION`, and `hfield_data`.
4. **Parallel multi-env integrity**: Checks 64 pairwise-distinct `mjModel*` pointers and post-parallel heightfield/chassis validity across all 64 environments.

Supported CLI flags:
- `--xml:<path>` — load an alternate MuJoCo XML scene (default: `tank_terrain.xml`)
- `--skip-bench` — run correctness verifications only (skip informational timing loops)
- `--fault-vel` — inject a velocity-only perturbation (`qvel[0] += 1e-3`, `qpos` untouched) into rollback replay
- `--fault-nan` — inject IEEE-754 `NaN` into both `mjtNum` state (`qpos`) and `float32` `hfield_data` during rollback replay
- `--fault-rut` — disable soil deformation during live rutting verification
- `--fault-parallel` — corrupt post-parallel heightfield and chassis Z before integrity checking

## Verified Rollback Determinism Scope

The rollback checks in `bench_mujoco.nim` and `test_mujoco_faults.sh` verify **same-process, same-binary replay determinism** only:

- **MuJoCo version**: `4.2.0` (`mj_version() == 4002000`)
- **Platform & build**: Linux `x86_64` (`nimony c --opt:speed --cpuPreset:x86-64-v3`, `-ffp-contract=off`)
- **Verified scenarios & horizons** (both starting from an active-contact rutted state with `ncon >= 2`, `dt = 0.005 s`):
  1. **Active-contact constant-control**: `8` steps (`0.04 s`)
  2. **Active-contact variable-control**: `24` steps (`0.12 s`, 6-phase differential throttle/steering/braking schedule)
- **Compared state & tolerance**:
  - `qpos` (`nq = 11`), `qvel` (`nv = 10`), full `mjSTATE_INTEGRATION` (`82` doubles: `time`, `qpos`, `qvel`, `qacc_warmstart`, `ctrl`, `qfrc_applied`, `xfrc_applied`), and `hfield_data` (`3072` `float32` cells)
  - Explicit tolerance: `0.0` with explicit IEEE-754 non-finite rejection (`nonFinite == 0`)
  - Both `mj_copyData + hfield memcpy` and `mj_setState(mjSTATE_INTEGRATION) + hfield memcpy` pass at `0.0` max absolute difference on both horizons.
  - `mjSTATE_PHYSICS` (`21` doubles) is reported informatively because it omits `mjSTATE_WARMSTART` (`qacc_warmstart`), `mjSTATE_TIME`, and `mjSTATE_USER` (`ctrl`/applied forces); on MuJoCo 4.2.0 this exhibits small solver warm-start drift (`~2.2e-16`–`1.4e-14`) and un-restored `time` (`0.04 s` / `0.12 s`).
- **Non-claim**: Cross-platform, cross-architecture, cross-compiler, or cross-MuJoCo-version bit-exactness is **not** tested or claimed here.

## Measured Results (Linux x86_64, MuJoCo 4.2.0)

| Metric | Measured |
| :--- | ---: |
| Pure `importc` wrapper (`mujoco.nim`) | `90 LOC` (`0` C shim, `0` `lenientnils`) |
| Live rutting (500 steps) | `-101.1 mm` peak sink, `-1.714 m` travel loss, `0` out-of-`[0,1]` clamps |
| Rollback parity (`INTEGRATION`, 8-step const & 24-step var) | `0.0` max abs diff across `qpos`, `qvel`, `mjSTATE_INTEGRATION` (82 f64), `hfield_data` (3072 f32) |
| `mj_getState(INTEGRATION)` + `memcpy(hfield)` | **`~0.19 µs`** save / **`~0.16–0.20 µs`** restore (~25× faster than `mj_copyData`) |
| 8-step rollback + re-sim (`INTEGRATION`) | **`~119–154 µs`** (`<0.5%` of 33.3 ms 30 Hz frame) |
| Parallel 64-env `||<` batched (`mj_step` / `+ rutting`) | `50k–80k` / `91k–152k` env-steps/sec (hardware-dependent, informational) |
