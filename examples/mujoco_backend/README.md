# MuJoCo 4.2.0 Standalone C-API Proof-of-Concept (`examples/mujoco_backend/`)

This example demonstrates calling **MuJoCo 4.2.0's native C API** directly from Nimony 6.0.0 (**88 LOC** pure `importc` in `mujoco.nim`, **0 lines of C shim**) with:

- Live `m->hfield_data` soil rutting (`64×48` heightfield strictly clamped to `[0.0, 1.0]`, zero cache invalidation needed)
- Race-free 64-environment parallel rollouts across Nimony `std/parfor` (`||<`) using per-worker `mj_copyModel` + `mj_makeData`
- Bit-exact rollback snapshots via `mj_getState(mjSTATE_INTEGRATION)` + `memcpy(hfield_data)` (**`0.195 µs`**, **25× faster** than `mj_copyData`)
- `<size memory="512K"/>` in `tank_terrain.xml` to avoid MuJoCo's `14.0 MiB`/env default `narena` allocation across 64 workers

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
nimony c --opt:speed --cpuPreset:x86-64-v3 -o:bench_mujoco bench_mujoco.nim
./bench_mujoco
```

## Measured Results (4-vCPU Xeon 8581C, Zero-Contention)

| Metric | Measured |
| :--- | ---: |
| Pure `importc` wrapper (`mujoco.nim`) | `88 LOC` (`0` C shim) |
| Live rutting (500 steps) | `-101.1 mm` peak sink, `-1.714 m` travel loss, `0` out-of-`[0,1]` clamps |
| `mj_getState(INTEGRATION)` + `memcpy(hfield)` | **`0.195 µs`** save / **`0.196 µs`** restore (bit-exact `0.0` drift, **25× faster** than `mj_copyData`) |
| 8-step rollback + re-sim (`INTEGRATION`) | **`115.8 µs`** (`0.35%` of 33.3 ms 30 Hz frame) |
| Parallel 64-env `||<` batched (`mj_step` / `+ rutting`) | `74.0k` / `138.7k` env-steps/sec |
