# ARS Multi-Lap Held-Out Randomized Evaluation Report (Issue #43)

## 1. Benchmark Setup & Reproducibility

- **Binary / Build**: `nimony c --opt:speed --cpuPreset:x86-64-v3 -r tank3d_multilap.nim` (`Nimony 6.0.0`, `-ffp-contract=off`).
- **Scoring Contract (#63)**: `tank3d_multilap.nim:stepArsSlot` is bitwise-aligned with `tank3d_core.nim:stepSlot` (same progress, belly drag, gate bonus, 1-based `e.stepCount` finish bonus, flip penalty, and per-step accumulation into `e.epReturn`, omitting only trailing `resetSlot` so terminal state is retained).
- **Frozen Policy**: Best-all-time policy (`bestPol`, 434 `float32` weights, `HidDim = 18`) trained for `Generations = 85` (`NumPairs = 24`, `PopSize = 48`, `TopK = 12`, `ArsTrainRngSeed = 0x517CC1B727220A95`) on the fixed deterministic track (`DefaultEvalSeed = 0x9E3779B97F4A7C15`, `domainRand = 0`).
- **Held-Out Randomized Seed Set (`domainRand = 1`)**: 16 reproducible, non-zero, pairwise-distinct seeds disjoint from `DefaultEvalSeed`, `ArsTrainRngSeed`, and PPO eval seeds (`777`, `999`):
  - Formula: `heldOutSeed(i) = 0xD1B54A32D192ED03'u64 xor (uint64(i + 1) * 0x9E3779B97F4A7C15'u64)` for `i in 0 ..< 16`.
  - Under `domainRand = 1`, `tank3d_core.nim:resetSlot` applies seeded mud-patch shifts (`initCircuit`), 3 stamped pre-existing ruts (`stampDomainRandRuts`), and initial spawn position/yaw jitter.
  - Verified by `tests/test_wave4_ars.nim`: all 16 held-out initial environments have distinct FNV-1a64 `EnvSlot` state hashes (all distinct from the fixed track), and repeated runs on the same build produce character-for-character and bit-for-bit identical per-seed results (`REPEAT_RUN_IDENTICAL_OK`).

## 2. Aggregate Summary: Fixed Training Track vs. Held-Out Randomized Tracks

| Condition | Domain Rand | Seeds | 3-Lap Finishes | Lap 1 Done | Lap 2 Done | Flips | Mean Gates | Mean Return | Mean Carved Soil | Mean Max Rut | Fastest 3-Lap Step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Apex Baseline (Fixed Track) | `0` | 1 | 0 / 1 (0.0%) | 0 / 1 | 0 / 1 | 0 / 1 | 2.000 / 18 | -517 | 32.04 | 1.465 m | — (1260) |
| **Frozen ARS — Fixed Track (Normal Obs)** | `0` | 1 | **1 / 1 (100.0%)** | **1 / 1** | **1 / 1** | 0 / 1 | **18.000 / 18** | **2452** | 35.58 | 1.105 m | **1155** (`[414,369,372]`) |
| Frozen ARS — Fixed Track (Rut-Lookahead Ablation) | `0` | 1 | 1 / 1 (100.0%) | 1 / 1 | 1 / 1 | 0 / 1 | 18.000 / 18 | 2452 | 35.58 | 1.105 m | 1155 (`[414,369,372]`) |
| **Frozen ARS — Held-Out (Normal Obs)** | `1` | 16 | **1 / 16 (6.25%)** | 6 / 16 | 2 / 16 | 0 / 16 | **5.125 / 18** | **106** | 37.82 | 1.419 m | 1167 (`[430,370,367]`) |
| **Frozen ARS — Held-Out (Rut-Lookahead Ablation)** | `1` | 16 | **1 / 16 (6.25%)** | 3 / 16 | 3 / 16 | **2 / 16** | **5.063 / 18** | **77** | 36.72 | 1.397 m | 1166 (`[429,370,367]`) |

> **Ablation Caveat**: "Rut-Lookahead-Masked Ablation" zeroes `obs[14..16]` (the 6.5 m forward rut-depth lookahead probes) **at inference time only** on the same frozen policy—it is **not** a separately flat-trained policy. All other terrain-related observations remain active and unmasked: soil softness lookahead (`obs[11..13]`), terrain height lookahead (`obs[17..19]`), hull belly drag (`obs[20]`), and chassis pitch/roll (`obs[3..4]`).

## 3. Per-Seed Held-Out Results (`domainRand = 1`, 16 Unseen Seeds)

| Idx | Seed (`uint64`) | Normal Gates | Normal Fin / Flip | Normal Step | Normal Return | Normal Carved | Normal MaxRut | Normal Laps | Ablation Gates | Ablation Fin / Flip | Ablation Return | Ablation Carved | Ablation MaxRut |
|---:|---|---:|:---:|---:|---:|---:|---:|---|---:|:---:|---:|---:|---:|
| 0 | `5729198350995591446` | 3/18 | F / F | 1260 | -167 | 39.69 | 1.377 | `[0,0,0]` | 3/18 | F / F | -484 | 34.87 | 1.377 |
| 1 | `17139496492206527785` | 10/18 | F / F | 1260 | 874 | 59.19 | 1.381 | `[495,0,0]` | 5/18 | F / F | 99 | 45.52 | 1.328 |
| 2 | `798024571667978556` | 5/18 | F / F | 1260 | 56 | 53.27 | 1.635 | `[0,0,0]` | 12/18 | F / F | 1327 | 73.87 | 1.390 |
| 3 | `12207196830156135767` | 9/18 | F / F | 1260 | 777 | 54.73 | 1.377 | `[483,0,0]` | 5/18 | F / F | 123 | 47.66 | 1.412 |
| 4 | `14312486541218709866` | 2/18 | F / F | 1260 | -571 | 33.97 | 1.435 | `[0,0,0]` | 2/18 | F / F | -568 | 34.14 | 1.441 |
| 5 | `7276005458642208125` | 3/18 | F / F | 1260 | 85 | 36.12 | 1.659 | `[0,0,0]` | 2/18 | F / F | -546 | 29.76 | 1.473 |
| 6 | `9381312624439560592` | 0/18 | F / F | 1260 | -784 | 15.39 | 1.377 | `[0,0,0]` | 0/18 | F / **T** | -745 | 19.96 | 1.377 |
| 7 | `2309933163138321835` | 6/18 | F / F | 1260 | 282 | 48.09 | 1.480 | `[449,0,0]` | 5/18 | F / **T** | 279 | 47.03 | 1.675 |
| 8 | `6793132170384552382` | 1/18 | F / F | 1260 | -668 | 23.59 | 1.377 | `[0,0,0]` | 1/18 | F / F | -501 | 21.95 | 1.377 |
| 9 | `18419593885320361425` | 6/18 | F / F | 1260 | 186 | 52.00 | 1.468 | `[437,0,0]` | 5/18 | F / F | -36 | 39.30 | 1.370 |
| 10 | `2150311362824354276` | 1/18 | F / F | 1260 | -711 | 23.56 | 1.377 | `[0,0,0]` | 1/18 | F / F | -707 | 23.49 | 1.377 |
| 11 | `13487434823315176959` | 1/18 | F / F | 1260 | -845 | 27.41 | 1.377 | `[0,0,0]` | 1/18 | F / F | -845 | 27.41 | 1.377 |
| 12 | `15664755740124028946` | **18/18** | **T** / F | **1167** | **2438** | 35.65 | 1.214 | `[430,370,367]` | **18/18** | **T** / F | **2438** | 36.39 | 1.214 |
| 13 | `8556243451853677605` | 12/18 | F / F | 1260 | 1205 | 49.65 | 1.446 | `[404,391,0]` | 16/18 | F / F | 1844 | 55.53 | 1.420 |
| 14 | `10733603951028971576` | 0/18 | F / F | 1260 | -652 | 13.81 | 1.377 | `[0,0,0]` | 0/18 | F / F | -652 | 13.84 | 1.377 |
| 15 | `3657716354602314835` | 5/18 | F / F | 1260 | 203 | 39.02 | 1.355 | `[0,0,0]` | 5/18 | F / F | 213 | 36.84 | 1.375 |

## 4. Findings, Limitations & Decision

1. **Severe fixed-track overfitting**: Although the frozen ARS policy clears **18/18 gates in 1155 steps** (`R = 2452`) on the fixed deterministic track, on 16 unseen `domainRand = 1` tracks it completes all 3 laps on only **1/16 seeds (6.25%)**, averaging **5.125/18 gates** (`R = 106`) with deeper ruts (`meanMaxRut = 1.419 m` vs `1.105 m`) and more soil carved (`37.82` vs `35.58`) due to stalling in soft mud.
2. **Why rut-lookahead ablation has minimal effect on fixed vs. held-out**: Replay inspection (`build/tank3d_multilap.json`) shows the fixed-track policy rides the firm banked outer bowl (`r ≈ 1.22..1.32`, where `avgRutUnder ≈ 0.00`) while clipping the outer edge of each `6.2 m` checkpoint radius. On the fixed track, masking `obs[14..16]` produces identical laps (`[414,369,372]`, `1155` steps). On held-out randomized tracks, normal vs. masked mean gates are close (`5.125` vs `5.063`) and finish count is identical (`1/16`), though normal observations complete Lap 1 on twice as many seeds (`6/16` vs `3/16`), earn higher mean return (`106` vs `77`), and avoid flips (`0/16` vs `2/16`).
3. **Limitations**:
   - Measures one frozen 85-generation ARS training seed (`ArsTrainRngSeed`); policy variance across training seeds is not yet measured.
   - `domainRand = 1` bundles spawn jitter, mud-patch shifts, and 3 stamped ruts together; individual variation factors are not isolated here.
4. **Decision on follow-up**: **Yes — a separate paired-seed randomized-training experiment is strongly justified** by the measured `18/18 -> 5.125/18` (`1/16` finish) generalization drop. That future experiment should preserve common random numbers across each `(+delta, -delta)` perturbation pair (enforced in `tests/test_wave4_ars.nim` for #53) and evaluate on this exact same disjoint 16-seed held-out set before making any claims of improved generalization.
