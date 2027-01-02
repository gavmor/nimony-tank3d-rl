# Wave 5 Track B1 Empirical Report: Physics Probes & `||<` `SoilParams` Sweep

**Scope:** Issues `#42`, `#45`, `#52`, and `#110` in `gavmor/nimony-tank3d-rl`  
**Toolchain:** Nimony `6.0.0 [linux; amd64]`, GCC `13.3.0`, release flags `nimony c --opt:speed --cpuPreset:x86-64-v3 -p:.` (`-ffp-contract=off`), 4 CPU cores  
**Artifacts:** [`soil_sweep.nim`](../soil_sweep.nim), [`tests/test_wave5_physics.nim`](../tests/test_wave5_physics.nim)

---

## Executive Summary & Recommendations

| Issue | Empirical Finding | Action Recommendation |
| :--- | :--- | :--- |
| **#42** Cell-boundary contact response | `sampleSoil` height is `C⁰` continuous (`≤ 0.0007 m` across `±0.0005 m`), while surface normals jump `29°–76°` on steep rut/crater crests as expected for piecewise-bilinear 1 m cells. Across all tested flat, undeformed, deep-rut, and 1-HE/3-HE crater crossings (live and high-speed), the 6-wheel suspension + 4,200 kg chassis inertia absorbs transitions with **0 flips, 0 NaNs, and deterministic trajectories**. | **Close without physics changes.** Do not add cross-cell normal filtering; it would alter trained PPO policies and golden hashes for no reproduced defect. |
| **#45** Observation grid copy (`buildObsForTank`) | **NOT optimized away.** Disassembly proves `buildObsForTank` allocates a 49,376 B stack frame (12 stack-probe pages), calls `memset(49264)` and `memcpy(49152)` — **98,416 B of memory traffic per call**. Direct read-only parameter passing (`g: SoilGrid; t: Tank3D; gateIdx: int32`) lowers to C pointers automatically, is **26.5× faster** (`90.7 ns` vs `2,400.5 ns/call`), and is **bit-exact identical (`0.0` drift)**. | **YES — apply tiny zero-drift refactor** after Wave 5 subagents return: extract `buildObsCore(g: SoilGrid; t: Tank3D; gateIdx: int32)` in `tank3d_core.nim` and delegate `buildObsArray` + `buildObsForTank` to it. Cuts `decideDuelInput(H48)` time by ~33% and removes 96 KiB/call stack traffic in `train_selfplay.nim`. |
| **#52** Repeated HE crater rim accumulation | Inner crater cut saturates strictly at `maxD = 0.55 + 0.98×1.15 = 1.677 m` by hit 3–4, while rim cells grow linearly at **`+0.24 m/hit` unbounded** (`1.20 m` at hit 5, `2.40 m` at hit 10, `4.78 m` at hit 20). Exact-spot hits block tanks at `N=5` and **flip tanks at `N=10, 20`**. Recoil-dispersed combat fire (`fireCd=42`, 5 shots) softens peak rim to `1.095 m` (still traversable). | **Keep untouched in Wave 5B** to preserve golden hashes; at the next physics-baseline bump, add a 3-line rim height cap (`maxRim = 0.72'f32` or `0.72'f32 * depthScale`) in `blastCrater` that preserves 1-hit craters bit-for-bit while eliminating infinite spires. |
| **#110** `||<` `SoilParams` sweep | Under `DefaultSoilParams`, 2-tank duels suffer **39.7%–45.4% belly-drag ticks** and **87.5% stalled episodes** (100% P1 stall on `Centerline` with `0.0` gates). Single-axis sensitivity proves `sinkageRate` is the primary stall lever and `mudDragScale` is secondary (`bellyDragScale` alone cannot rescue wheel sinkage). Recommended `balanced` preset cuts belly drag to **1.1%–1.6%**, drops stalls to **0.0%**, lifts total gates from `15.7–17.4` to `23.4–24.4`, and preserves `46.4–46.8 m³` carved volume / `0.83–0.94 m` ruts. | **Keep `DefaultSoilParams` unchanged** for trained checkpoint/hash stability unless explicitly retrained; expose **`default`, `balanced`, `firm`, and `deep-mud`** presets (exact values below) in `tank_client.nim` (`#111`). |

### Recommended `SoilParams` Preset Table (for `#111` / `tank_client.nim`)

All four presets pass `wan_replay.validateSoilParams` and `client_hud.clampSoilParams` strictly:

| Preset | `sinkageRate` | `bermRatio` | `thixotropy` | `mudDragScale` | `bellyDragScale` | `craterRadius` | `craterDepth` | Intended Feel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`default`** | `0.024` | `0.18` | `0.22` | `1.00` | `1.00` | `3.2` | `0.75` | Exact `DefaultSoilParams` (bit-exact replay/policy baseline) |
| **`balanced`** *(recommended play preset)* | `0.016` | `0.16` | `0.16` | `0.68` | `0.55` | `3.0` | `0.60` | Dramatic ruts (`~0.83–0.94 m`) & craters with **0.0% stalls** on both formations |
| **`firm`** | `0.010` | `0.12` | `0.10` | `0.72` | `0.60` | `2.9` | `0.55` | Fast hardpack racing (`~25–26` gates, light `0.6–0.8 m` ruts, low drag) |
| **`deep-mud`** | `0.030` | `0.22` | `0.26` | `1.15` | `1.15` | `3.4` | `0.90` | Heavy mud survival challenge (`~110 m³` carved, `2.2 m` ruts, heavy bogging) |

---

## 1. Issue `#42`: Vehicle Contact Response Across Deformed-Terrain Cell Boundaries

### Methodology
Using `SoilGrid`, `Tank3D`, `sampleSoil`, `stepTank3D`, `carveMultiPassRut`, and `blastCrater` directly (deterministic, zero-heap), we evaluated:
1. **Static grid-boundary discontinuity probes** straddling integer cell boundaries `ix ± 0.0005 m` (`CellSize = 1.0 m`), recording max height gap `|h(x⁺) - h(x⁻)|` and max surface-normal jump `arccos(dot(n⁻, n⁺))`.
2. **Dynamic vehicle crossing traces** (`0.90` symmetric throttle after 20-tick settle, ignoring first 10 launch ticks) under both **live `DefaultSoilParams`** and **frozen-terrain high-speed mode** (`sinkageRate = 0.0, mudDragScale = 0.5`) to isolate pure cell-boundary normal-jump dynamics from concurrent self-carving.

### Baseline Measurements

| Scenario | Static Height Gap (`±0.5 mm`) | Static Normal Jump | Drive Dist (m) | Max `|a_y|` (m/s² / g) | Peak Impulse (N·s) | Max Roll / Pitch Rate (rad/s) | Max Roll / Pitch Accel (rad/s²) | Max Clearance `y - gH` (m) | Flipped / Finite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Flat synthetic** (live) | `0.00000 m` | `0.00°` | `36.00` | `0.62` (`0.06 g`) | `86.6` | `0.00 / 0.22` | `0.00 / 0.87` | `0.80` | `false / true` |
| **Undeformed circuit** (live) | `0.00001 m` | `0.10°` | `16.49` | `2.06` (`0.21 g`) | `288.0` | `0.11 / 0.18` | `0.95 / 1.61` | `0.69` | `false / true` |
| **Undeformed circuit** (frozen fast) | `0.00001 m` | `0.10°` | `32.96` | `2.95` (`0.30 g`) | `412.4` | `0.51 / 0.33` | `1.07 / 0.89` | `0.83` | `false / true` |
| **Deep 16-pass rut/berm 90°** (live) | `0.00027 m` | `72.89°` | `8.60` | `5.24` (`0.53 g`) | `734.0` | `0.41 / 0.54` | `6.66 / 4.20` | `1.04` | `false / true` |
| **Deep 16-pass rut/berm 90°** (frozen fast) | `0.00027 m` | `72.89°` | `32.25` | `12.68` (`1.29 g`) | `1,775.4` | `0.39 / 0.84` | `11.35 / 11.82` | `1.43` | `false / true` |
| **Deep 16-pass rut/berm 45°** (frozen fast) | `0.00027 m` | `72.89°` | `34.22` | `8.91` (`0.91 g`) | `1,247.3` | `1.01 / 0.68` | `9.02 / 8.86` | `1.24` | `false / true` |
| **1-HE crater center** (live) | `0.00023 m` | `29.16°` | `12.60` | `3.49` (`0.36 g`) | `488.1` | `0.27 / 0.42` | `2.63 / 4.36` | `0.93` | `false / true` |
| **1-HE crater center** (frozen fast) | `0.00023 m` | `29.16°` | `32.83` | `8.51` (`0.87 g`) | `1,190.9` | `0.44 / 0.92` | `2.98 / 6.63` | `1.22` | `false / true` |
| **1-HE crater rim edge** (frozen fast) | `0.00023 m` | `29.16°` | `32.61` | `16.79` (`1.71 g`) | `2,350.7` | `1.07 / 0.60` | `15.42 / 9.16` | `2.03` | `false / true` |
| **3-HE crater center** (live) | `0.00068 m` | `76.02°` | `7.70` | `6.05` (`0.62 g`) | `847.0` | `0.40 / 0.85` | `4.22 / 5.26` | `1.13` | `false / true` |
| **3-HE crater center** (frozen fast) | `0.00068 m` | `76.02°` | `26.28` | `13.29` (`1.35 g`) | `1,860.4` | `0.62 / 1.31` | `11.74 / 13.13` | `2.72` | `false / true` |
| **3-HE crater rim edge** (frozen fast) | `0.00068 m` | `76.02°` | `22.08` | `31.20` (`3.18 g`) | `4,368.3` | `1.25 / 0.99` | `13.04 / 10.57` | `2.26` | `false / true` |

### Analysis & Verdict
- **Expected piecewise-bilinear behavior vs defect:** On a `1.0 m` bilinear grid, a `0.54 m` rut next to a `0.20 m` berm changes slope from `+0.74` to `-0.74` across a single grid vertex (`2 · atan(0.74) ≈ 73°`), and a 3-hit crater reaches `76°` at its nadir. Height remains strictly continuous (`< 0.7 mm` across a `1 mm` step).
- **Physical absorption:** Because the 6 roadwheels span `3.3 m × 2.7 m` (`WheelX = [-1.65, 0, +1.65]`, `WheelZ = ±1.35`), they cross 1 m cell boundaries asynchronously, and the soft-soil spring-damper (`soilStiff`, `soilDamp`) + 4,200 kg body inertia filter the normal discontinuity naturally. Even hitting a 3-HE rim edge at ~7 m/s produces a realistic suspension hop (`3.18 g`, `1.25 rad/s` roll) without flipping, diverging, or losing determinism.
- **Criteria & recommendation:** No material handling or stability defect was reproduced (`0` flips, `0` NaNs, bit-exact determinism verified in `tests/test_wave5_physics.nim`). **Retain `sampleSoil` unchanged.**

---

## 2. Issue `#45`: Client-to-Kernel Observation Grid Copy (`buildObsForTank`)

### Generated C & Disassembly Evidence
Compiled with exact repository release flags:
```bash
nimony c --opt:speed --cpuPreset:x86-64-v3 -p:. ...
# Compiler: Nimony 6.0.0 [linux; amd64] -> GCC 13.3.0 (-ffp-contract=off)
```

1. **Generated C (`clie796jn1.c:861`):**
   ```c
   X60Qt_0_IAarrayAfS32ZS21_clie796jn1 buildObsForTank_0_clie796jn1(
       ClientWorld_0_clie796jn1* w_2, NI64 idx_0) {
     EnvSlot_0_tanpda72f1 slot_0 = { /* 49,264 B zero-init */ };
     slot_0.grid_0 = (*w_2).grid_0; /* 49,152 B struct copy */
     ...
     return buildObsArray_0_tanpda72f1(&slot_0);
   }
   ```
   Because `buildObsArray` resides in a separate C translation unit (`tanpda72f1.c` vs `clie796jn1.c`) without LTO, GCC cannot elide `slot_0`.

2. **Verified `objdump -d` disassembly of `buildObsForTank_0_clie796jn1`:**
   ```asm
   15d6f: lea    -0xc000(%rsp),%r11       ; 49,152 B stack-probe loop (12x 4 KiB pages)
   15d77: sub    $0x1000,%rsp
   15d7e: orq    $0x0,(%rsp)
   15d83: cmp    %r11,%rsp
   15d86: jne    15d77
   15d88: sub    $0xe0,%rsp               ; total stack frame: 49,376 B
   ...
   15daf: mov    $0xc070,%edx             ; 49,264 B = sizeof(EnvSlot)
   15dba: call   1230 <memset@plt>        ; ZEROES 49,264 B on stack every call!
   15dbf: mov    $0xc000,%edx             ; 49,152 B = sizeof(SoilGrid)
   15dca: call   1280 <memcpy@plt>        ; COPIES 49,152 B SoilGrid every call!
   ```
   **Total unnecessary memory traffic per call: 98,416 bytes (96.1 KiB)** plus 12 page-probe instructions.

3. **Zero-copy prototype (`buildObsDirectVal(g: SoilGrid; t: Tank3D; gateIdx: int32)`):**
   Nimony 6 automatically passes immutable large value parameters by C pointer:
   ```c
   buildObsDirectVal(SoilGrid_0_tanpda72f1* g_1, Tank3D_0_tanpda72f1* t_0, NI32 gateIdx_0)
   ```
   Disassembly confirms a **`0x118` (280 B) stack frame**, **zero `memset`**, and **zero `memcpy`**.

### Benchmark Results (100,000 calls, consumed accumulator, both tank slots)

| Routine | Time (ns/call) | Speedup vs Current | Max Float32 Diff (`slot 0` / `slot 1`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `client_sim.buildObsForTank` (current) | **2,400.5 ns** | 1.0× | baseline | `memset(49264)` + `memcpy(49152)` per call |
| `buildObsDirectVal(g: SoilGrid; t: Tank3D; gateIdx: int32)` | **90.7 ns** | **26.5×** | **`0.0` / `0.0`** (bit-exact) | Idiomatic Nimony value params -> C pointers |
| `buildObsDirectPtr(g: ptr SoilGrid; t: Tank3D; gateIdx: int32)` | **91.6 ns** | **26.2×** | **`0.0` / `0.0`** (bit-exact) | Same speed; explicit `ptr` unnecessary |
| Context: `decideDuelInput(H48)` (current) | `6,887.2 ns` | — | — | Copy overhead is **33.5%** of total H48 inference |
| Context: `decideDuelInput(H256)` (current) | `64,031.2 ns` | — | — | Copy overhead is **3.6%** of H256 inference (~295 µs/step in 64-env `train_selfplay`) |

### Coordinator Refactor Recommendation
**Strongly YES.** After Wave 5 subagents return, apply a 10-line, zero-drift, zero-abstraction refactor:
1. In `tank3d_core.nim`: extract `proc buildObsCore*(g: SoilGrid; t: Tank3D; gateIdx: int32): array[ObsDim, float32]` (and update `fillSoilLookaheadObs` to take `(g: SoilGrid; pos: Vec3; fwd: Vec3; obs: var array[ObsDim, float32])`). Keep `proc buildObsArray*(e: EnvSlot)` as a 1-line wrapper calling `buildObsCore(e.grid, e.tank, e.gateIdx)` so C ABI and all solo callers remain unchanged.
2. In `client_sim.nim`: replace the body of `buildObsForTank*(w: ClientWorld; idx: int)` with `buildObsCore(w.grid, w.tanks[idx], w.gateIdx[idx])`.

This delivers a **26.5×** speedup on `buildObsForTank`, **~33%** speedup on `H48` inference, **~3.6%** speedup on `H256` inference, and **0.0 bit-exact drift** across every observation channel, with zero pointer syntax and zero new abstractions.

---

## 3. Issue `#52`: Repeated HE Crater Rim Accumulation

### Same-Location Saturation vs Rim Growth (`blastCrater`)
In `client_sim.nim:376–389`, inner-cell excavation is capped at `maxD = 0.55 + softness * 1.15` (hard ceiling **`1.677 m`** once `softness` caps at `0.98`), while rim cells (`0.72r ≤ dist < 1.25r`) unconditionally add `sin(t * PI) * 0.24 m` on every impact regardless of `cut`.

#### Location A: Track Straight `(36.0, 11.5)` (initial `softness = 0.695`)
| Hits (`N`) | Inner Center Cut (m) | Rim Peak Height (m) | `Rim / Cut` | `ΔCarved` on Hit `N` (m³) | Cumulative Carved (m³) | Center `softness` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.460` | `0.239` | `0.52×` | `2.072` | `2.072` | `0.891` |
| 2 | `0.920` | `0.478` | `0.52×` | `2.072` | `4.145` | `0.980` *(sat)* |
| 3 | `1.379` | `0.717` | `0.52×` | `2.072` | `6.217` | `0.980` |
| 4 | **`1.677`** *(sat)* | `0.956` | `0.57×` | `1.748` | `7.965` | `0.980` |
| 5 | `1.677` | `1.195` | `0.71×` | `1.153` | `9.118` | `0.980` |
| 10 | `1.677` | `2.390` | `1.43×` | `0.358` | `13.641` | `0.980` |
| 20 | `1.677` | **`4.780`** | **`2.85×`** | `0.175` | `16.920` | `0.980` |

#### Location B: East Mud `(50.0, 24.0)` (initial `softness = 0.866`)
| Hits (`N`) | Inner Center Cut (m) | Rim Peak Height (m) | `Rim / Cut` | `ΔCarved` on Hit `N` (m³) | Cumulative Carved (m³) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `0.750` | `0.240` | `0.32×` | `2.216` | `2.216` |
| 2 | `1.500` | `0.480` | `0.32×` | `2.216` | `4.432` |
| 3 | **`1.677`** *(sat)* | `0.720` | `0.43×` | `1.643` | `6.075` |
| 5 | `1.677` | `1.200` | `0.72×` | `1.466` | `9.006` |
| 10 | `1.677` | `2.400` | `1.43×` | `0.505` | `13.434` |
| 20 | `1.677` | **`4.799`** | **`2.86×`** | `0.057` | `16.242` |

### Gameplay Traversability & Realistic Combat Cadence
Driving a full-throttle tank from `x = 28.0` for 160 ticks toward an `N`-hit crater at `(36.0, 11.5)`:

| `N` Hits | Rim Peak (m) | Live `DefaultSoilParams` Dist / Belly / Flip | Frozen Fast Dist / Belly / Flip | Gameplay Severity |
| ---: | ---: | :--- | :--- | :--- |
| **1** | `0.24 m` | `13.39 m` / `74` / `false` | `33.85 m` / `0` / `false` | Traversable tactical crater |
| **2** | `0.48 m` | `9.34 m` / `68` / `false` | `34.92 m` / `2` / `false` | Noticeable berm, traversable |
| **3** | `0.72 m` | `7.76 m` / `53` / `false` | `31.74 m` / `6` / `false` | Formidable berm; high-centers slow tanks |
| **5** | `1.20 m` | `5.12 m` / `99` / `false` | `21.90 m` / `21` / `false` | **Blocks standard-speed tank** (`~5.6 s` single-tank spam) |
| **10** | `2.40 m` | `3.92 m` / `72` / **`true`** | `8.02 m` / `109` / `false` | **Impassable wall; flips live tank** |
| **20** | `4.80 m` | `2.50 m` / `78` / **`true`** | `8.83 m` / `70` / **`true`** | **4.8 m vertical spire; flips even high-speed tanks** |

- **Realistic combat cadence (`fireCd = 42` frames = 1.4 s/shot via `stepClientWorld`):** Firing 5–6 consecutive HE shells from a stationary tank introduces slight chassis recoil shifts (`vel -= dir * 0.45`), spreading impact centers over `x = 48.86..53.40` (`~4.5 m`). Peak rim reaches **`1.095 m`** after 5 shots (`17.29 m³` carved), and a full-throttle tank still clears it upright (`dist = 14.62 m`, `maxAy = 0.52 g`, `belly = 18/120`, `flipped = false`).
- **Observed live-duel rim heights (from `#110` sweep):** Under `default`, mean episode max rim is `0.77–0.80 m`; under `deep-mud` / `sink-high` (where immobilized tanks repeatedly shell each other in place for 15–20 shots), episode max rims already reach **`1.36–2.55 m`**, directly reproducing `#52` in live AI matches!

### Design Recommendation
- **Do NOT mandate strict soil mass conservation** (not required by gameplay).
- **Recommended fix (deferred to next physics-baseline / retrain bump so current golden hashes remain bit-exact):** Cap cumulative rim elevation above `baseHeight` inside `blastCrater` (`client_sim.nim:388–389`):
  ```nim
  let maxRim = 0.72'f32 # ~3 single-hit rims; preserves 1-hit craters bit-for-bit
  let curRim = max(0.0'f32, w.grid.height[cell] - w.grid.baseHeight[cell])
  let addRim = min(max(0.0'f32, maxRim - curRim), float32(sin(float64(t) * PI)) * 0.24'f32)
  w.grid.height[cell] += addRim
  ```
  This 3-line change keeps 1-hit and 2-hit craters **bit-exact identical**, lets 3 overlapping hits build a formidable `0.72 m` tactical berm, and eliminates `1.2–4.8 m` blocking/flipping ring-wall exploits completely with zero extra loops or allocations.

---

## 4. Issue `#110`: `||<`-Parallel 3D `SoilParams` Sweep Harness

### Architecture & Determinism Verification
- Implemented in [`soil_sweep.nim`](../soil_sweep.nim) using Nimony's `||<` structured parallelism (`for i in ||<(0, n, workload = CpuBound)`) with pre-allocated `worlds: seq[ClientWorld]` and read-only `ptr PpoPolicy` policy sharing. Generated C inspection confirms **zero heap allocations inside `runDuelEpisode` and the `||<` worker body**.
- Evaluates **12 `SoilParams` configs** (4 named presets + 8 single-axis sensitivity points) across **both start formations** (`Side-by-Side` and `Centerline`) and **both actual PPO policy matchups** (`assets/ppo_weights_h256_duel.bin` mirror duel + `H256` vs `assets/ppo_weights_h48.bin` with paired `P0`/`P1` slot swap) over the canonical `EpisodeSteps = 1260` horizon (42 s @ 30 Hz).
- **Performance:** Default 96-episode sweep (`118,284 env-steps`) completes in **`4.777 s`** locally (**`24,763 env-steps/s`** across 4 cores — comfortably under the 10-second target). Extended 192-episode sweep (`237,409 env-steps`, `DefaultPairCount = 2`) ran in `10.479 s` (`22,655 env-steps/s`) with identical qualitative rankings.
- **Bitwise determinism:** [`tests/test_wave5_physics.nim`](../tests/test_wave5_physics.nim) verifies **100% bit-exact equality** (`finalHash`, `steps`, `gates`, `bellyTicks`, `carvedVol`, `maxRut`, `maxRim`) between serial and `||<` parallel execution across 32 paired episodes, and across repeated parallel runs.

### Default 96-Episode Sweep Results (`4.777 s`, `24,763 env-steps/s`, `MaxSweepSteps = 1260`)

#### All Episodes Combined (Side-by-Side + Centerline, `H256vH256` + `H256vH48`, 8 eps/cfg)
| Preset | Belly% | Stall% | Gates (`P0 / P1 / Tot`) | `P0/P1/Dr` | `H256v48` | Carve (m³) | MaxRut (m) | MaxRim (m) | Mean HE |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `default` | `39.7` | `87.5` | `14.9 / 2.5 / 17.4` | `7/1/0` | `2/4` | `78.5` | `1.99` | `0.80` | `11.3` |
| **`balanced`** | **`1.6`** | **`0.0`** | **`12.4 / 12.0 / 24.4`** | **`5/2/1`** | `1/4` | **`46.8`** | **`0.94`** | **`0.51`** | `7.0` |
| **`firm`** | **`2.6`** | `12.5` | **`12.5 / 13.0 / 25.5`** | **`5/3/0`** | `0/4` | `27.1` | `0.84` | `0.41` | `6.4` |
| **`deep-mud`** | `72.2` | `100.0` | `3.4 / 3.5 / 6.9` | `5/2/1` | `2/4` | `110.2` | `2.20` | `1.36` | `17.1` |
| `sink-low` (`0.012`) | `0.6` | `0.0` | `13.9 / 12.8 / 26.6` | `6/2/0` | `0/4` | `43.1` | `0.92` | `0.41` | `5.9` |
| `sink-high` (`0.040`) | `82.3` | `100.0` | `5.1 / 0.0 / 5.1` | `5/0/3` | `0/4` | `86.9` | `2.51` | `1.57` | `17.0` |
| `belly-low` (`0.40`) | `39.1` | `87.5` | `14.6 / 3.1 / 17.8` | `7/1/0` | `2/4` | `79.8` | `2.01` | `0.80` | `10.5` |
| `belly-mid` (`0.65`) | `40.4` | `87.5` | `14.3 / 2.6 / 16.9` | `7/1/0` | `2/4` | `76.0` | `1.86` | `0.68` | `8.5` |
| `mud-low` (`0.55`) | `27.8` | `75.0` | `10.1 / 6.4 / 16.5` | `5/2/1` | `1/4` | `71.6` | `1.72` | `0.75` | `8.8` |
| `mud-mid` (`0.75`) | `32.8` | `62.5` | `11.3 / 4.0 / 15.3` | `8/0/0` | `2/4` | `69.8` | `1.56` | `0.56` | `6.6` |
| `crater-shallow` (`0.45`) | `42.5` | `87.5` | `12.1 / 4.4 / 16.5` | `5/2/1` | `3/4` | `59.9` | `1.87` | `0.64` | `6.4` |
| `crater-deep` (`1.15`) | `42.9` | `100.0` | `12.5 / 4.4 / 16.9` | `5/3/0` | `3/4` | `81.4` | `1.82` | `0.74` | `9.3` |

#### Extended 192-Episode Confirmation (`DefaultPairCount = 2`, 16 eps/cfg, `237,409 env-steps`)
| Preset | All Belly% | All Stall% | All Gates (`P0/P1/Tot`) | Side-by-Side (`Belly% / Stall% / Gates`) | Centerline (`Belly% / Stall% / Gates`) | `P0/P1/Dr` | `H256v48` | Carve (m³) | MaxRut (m) | MaxRim (m) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `default` | `45.4` | `87.5` | `11.9/3.8/15.7` | `32.8% / 75.0% / 17.3` | `58.5% / 100.0% / 14.1 (P1=0.0)` | `12/3/1` | `5/8` | `72.1` | `1.86` | `0.77` |
| **`balanced`** | **`1.1`** | **`0.0`** | **`11.4/12.1/23.4`** | **`0.4% / 0.0% / 25.0`** | **`1.8% / 0.0% / 21.9 (P1=12.0)`** | **`9/6/1`** | `1/8` | **`46.4`** | **`0.83`** | **`0.45`** |
| **`firm`** | **`2.6`** | `12.5` | **`11.6/13.1/24.7`** | **`0.3% / 0.0% / 25.8`** | `4.8% / 25.0% / 23.6 (P1=12.8)` | **`9/7/0`** | `0/8` | `28.2` | `0.75` | `0.40` |
| **`deep-mud`** | `71.3` | `100.0` | `4.0/3.6/7.6` | `67.5% / 100.0% / 7.9` | `75.0% / 100.0% / 7.4 (P1=0.0)` | `9/5/2` | `4/8` | `109.5` | `2.22` | `1.42` |
| `sink-low` | `3.1` | `6.3` | `14.2/12.0/26.2` | `0.3% / 0.0% / 27.9` | `5.9% / 12.5% / 24.5 (P1=10.5)` | `14/2/0` | `2/8` | `44.7` | `0.93` | `0.42` |

### Key Physical & RL Insights from the Sweep
1. **Why `Centerline` P1 chronically stalls under `DefaultSoilParams`:** On `centerlineStart = true`, P0 spawns at `(31.5, 11.0)` directly ahead of P1 at `(25.5, 11.0)`. At `sinkageRate = 0.024`, P0's launch ruts + P1's own launch sinkage push P1 onto its belly before reaching turn 1, dropping P1 to **`0.0` gates** across all 8 Centerline episodes (`P0/P1 = 8/0`). Under `balanced`, P1 rises from **`0.0` -> `12.0` gates** (`0.0%` stalls, `1.8%` belly ticks).
2. **Parameter sensitivity hierarchy:**
   - **#1 lever — `sinkageRate`:** Halving `sinkageRate` alone (`0.024 -> 0.012`, `sink-low`) slashes belly drag from `45.4% -> 3.1%` and stalls from `87.5% -> 6.3%`, boosting total gates from `15.7 -> 26.2`.
   - **#2 lever — `mudDragScale`:** Lowering `mudDragScale` (`1.0 -> 0.55`, `mud-low`) cuts belly drag to `14.4%` and stalls to `43.8%` — helpful, but insufficient alone without moderating `sinkageRate`.
   - **Weak lever alone — `bellyDragScale`:** Cutting `bellyDragScale` by 60% (`1.0 -> 0.40`, `belly-low`) barely moves belly drag (`45.4% -> 43.6%`) or stalls (`87.5% -> 81.3%`) because once wheel sinkage exceeds hull clearance, wheel traction `muLong = max(0.18, 1.02 - 0.52*soft - 0.34*rutFactor)` + `mudDrag` already immobilize the tank.
   - **Avoid over-reducing `mudDragScale`:** An earlier `firm` trial with `mudDragScale = 0.45` actually *increased* stalls to `50%` because `DefaultSoilParams`-trained PPO policies entered corners too fast and slid onto steep outer embankments. Calibrating `firm` at `mudDragScale = 0.72` with low `sinkageRate = 0.010` dropped its stall rate to `12.5%` (`0.0%` Side-by-Side) and raised total gates to `24.7–25.5`.
3. **Policy-distribution shift (`H256 vs H48`) & baseline stability:** `ppo_weights_h256_duel.bin` beats `H48` `5/8` under `default` (where HE disruption & mud-recovery tactics trained on `DefaultSoilParams` pay off), but loses `1/8` under `balanced` and `0/8` under `firm` (where pure racing speed dominates and `H48` never pauses to aim/weave). **Therefore `DefaultSoilParams` and golden hashes MUST stay untouched** unless the project explicitly commits to a new `balanced`-physics DR-PPO retrain + `play.html` weight re-export. Meanwhile, exposing `default`, `balanced`, `firm`, and `deep-mud` as runtime presets in `tank_client.nim` (`#111`) gives players immediate stall-free racing without breaking determinism or trained checkpoints.

---

## 5. Verification Commands

```bash
export PATH="/home/antigravity/nimony/bin:$PATH"

# 1. Run ||<-parallel 12-config SoilParams sweep (< 5s locally)
nimony c --opt:speed --cpuPreset:x86-64-v3 --nimcache:build/nc_w5b1_soil_sweep -p:. -o:build/soil_sweep soil_sweep.nim
./build/soil_sweep

# 2. Run Wave 5 Track B1 deterministic physics & sweep regression suite (34 checks)
nimony c --opt:speed --cpuPreset:x86-64-v3 --nimcache:build/nc_w5b1_test -p:. -o:build/test_wave5_physics tests/test_wave5_physics.nim
./build/test_wave5_physics

# 3. Verify 5/5 FLMM maintainability gate (H=0.0%, VH=0.0%)
python3 scripts/check_flmm.py --min-stars 5 --max-h-pct 0.0 --max-vh-pct 0.0
```
