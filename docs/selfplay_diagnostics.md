# Duel Self-Play PPO Diagnostics & Verification Report

This report documents the Wave 4 Track C verification and empirical measurements for [`train_selfplay.nim`](file:///home/antigravity/gavmor/nimony-tank3d-rl/train_selfplay.nim) against the bundled checkpoints [`assets/ppo_weights_h48.bin`](file:///home/antigravity/gavmor/nimony-tank3d-rl/assets/ppo_weights_h48.bin) and [`assets/ppo_weights_h256_duel.bin`](file:///home/antigravity/gavmor/nimony-tank3d-rl/assets/ppo_weights_h256_duel.bin).

All measurements were produced deterministically with `OPENBLAS_NUM_THREADS=1` using:
- `./build/train_selfplay --eval-only`
- `./build/train_selfplay --grad-check`
- `./build/train_selfplay --diag-report`
- `./build/test_wave4_selfplay`

---

## 1. Strict Verification Findings (#81, #32, #89)

### Issue #81 — Duel PPO Finite-Difference Gradient Verification & Backward Bug Fix
- **Real backward-pass bug found and fixed**:
  In `train_selfplay.nim` (`ppoChunkGrad` -> refactored into [`ppoSampleHead`](file:///home/antigravity/gavmor/nimony-tank3d-rl/train_selfplay.nim#L555-L584)), `ratio = exp(clamp(logRatio, -4.0, 4.0))` clamped `logRatio` to `[-4.0, +4.0]`, but `coeff` only checked PPO clip bounds (`unclipped`), NOT whether `logRatio` was inside `(-4.0, +4.0)`.
  - When `logRatio >= +4.0` and `adv < 0`, `ratio = exp(4.0) ≈ 54.6` is constant (clamped), so the exact derivative of the clamped objective is `0`, yet the old backward emitted a large phantom gradient `-adv * 54.6 * invMb`.
  - When `logRatio <= -4.0` and `adv >= 0`, `ratio = exp(-4.0) ≈ 0.0183` is constant (clamped), yet the old backward emitted `-adv * 0.0183 * invMb`.
  - **Fix**: Guard `coeff` with `unclipped and unclamped` where `unclamped = logRatio > -LogRatioClamp and logRatio < LogRatioClamp`.
- **Measured float32 verification results** (16 probes spanning `AW1, AB1, AW2, AB2, AW3, AB3, ALogStd[0..3], CW1, CB1, CW2, CB2, CW3, CB3`, central FD `Eps = 3e-3`):
  - **Scalar backward vs central FD (`B=16`)**: `maxErr = 2.13e-5` (tolerance `2e-4 + 2e-2 * max(|num|, |ana|)`).
  - **4-worker sharded OpenBLAS (`MbSize=1024`) vs scalar across all `148,745` params**: `maxErr = 8.20e-8` (tolerance `1e-3`).
  - **4-worker sharded OpenBLAS (`MbSize=1024`) vs central FD**: `maxErr = 1.17e-6`.
  - **Log-ratio clamp (`±5.5` shifts) & PPO clip boundary check**: `maxErr = 1.21e-6` (exact `0.0` policy weight/bias grads; exact `-EntCoef` log-std grads).
  - **Negative controls**: Corrupted grads at 5 representative actor/critic/logStd indices, omitted 4th worker in the sharded sum, and `NaN` / `+Inf` / `-Inf` gradients are all rejected.
- **Execution mode**: Runs on demand via `--grad-check` and in `tests/test_wave4_selfplay.nim` (leaving `--eval-only` and normal training outputs unchanged).

### Issue #32 — Solo Actor & Critic Preservation During Duel Initialization
- **Terminology correction**: Updated the `train_selfplay.nim` header comment to describe the initialization accurately as **function-preserving prefix-copy expansion (zero-isolated extra channels/units)** rather than Net2WiderNet neuron replication/splitting. (Note: `README.md` still mentions Net2WiderNet and can be updated in a docs pass.)
- **Preservation contract**: Because extra observation weights (`21..27`) into solo units (`0..47`) and extra hidden weights (`48..255`) into solo hidden/output units (`0..47`, action heads `0..1`, critic head) are zero-initialized, `act[0..1]` and `critic_val` are mathematically invariant to both the 7 extra duel channels and the random initialization of units `48..255`. The two new combat action heads (`act[2..3]`, aim lead & fire trigger) are randomly initialized and verified finite, not required to match solo.
- **Measured accuracy across 3 init seeds and 8 deterministic observations** (both zero and nonzero extra channels `obs[21..27]`):
  - Actor `act[0..1]` max error vs `actGreedy(solo, baseObs)`: **`0.0`** (tolerance `1e-5`).
  - Critic value max error vs `soloCriticScalar(solo, baseObs)`: **`4.77e-7`** (tolerance `1e-4`).
- **Negative controls**: Corrupting any of 5 isolation links (`AW1[0,21]`, `AW2[0,48]`, `AW3[0,48]`, `CW1[0,22]`, `CW3[48]`) fails the check; missing/incompatible solo checkpoint triggers explicit fallback (`AB3[0..1] = 0.55`, `loaded == false`).

### Issue #89 — Duel PPO2 Checkpoint Writes & Loader Round-Trip
- **Write error hardening**: [`savePpo2Weights`](file:///home/antigravity/gavmor/nimony-tank3d-rl/train_selfplay.nim#L622-L640) now checks `open`, both `writeBuffer` counts, `flushFile(f)`, and `failed(f)` before and after `f.close()`, logging an explicit `ERROR` and returning `false` on any failure. `runFullTrainCli` aborts with non-zero exit before reload/evaluation if saving or reloading fails.
  - Note on Nimony `std/syncio`: `writeBuffer` returns `size` even on OS write failure and records the error in `f.flags` (`ffError`), so calling `flushFile(f)` and checking `failed(f)` is essential to catch `ENOSPC` (`/dev/full`).
- **Verified round-trip & negative controls**:
  - Exact written size: `296,992 B` (`sizeof(Ppo2Header) = 16 B` + `ActorParams = 74,244 * 4 B`).
  - Reloaded metadata: `loaded=true, isDuel=true, obsDim=28, actDim=4, hid=256`.
  - Deterministic `actDuelGreedy` parity vs in-memory policy & BLAS across 16 observations: `maxDiff = 1.79e-7` (`< 1e-5`).
  - Unwritable directory (`build/no_such_dir_w4/duel.bin`) and `/dev/full` both return `false`.
  - Truncated file, bad magic, `hid=512`, and `obsDim=99` are all rejected cleanly by `loadPpoPolicy`.
  - Bundled `assets/ppo_weights_h256_duel.bin` loads cleanly at exact `296,992 B`.

---

## 2. Empirical Measure-First Findings (#72, #76, #83, #86, #90)

### Issue #72 & #76 — Paired-Seed Symmetry and Firing-Opponent Benchmarks (100 Paired Matches, 50 Terrain Seeds)

All 5 evaluations below ran on the **exact same 100 paired seeds** (`terrainSeed = (s shr 1) * 17 + 3`, `ego = s and 1`) with `assets/ppo_weights_h256_duel.bin` as ego:

| Opponent | Wins | Losses | Draws | P0 / P1 Wins | 18/18 Clears (Ego / Rv) | Avg Gates (Ego vs Rv) | Shots (Ego / Rv) | Near Impacts (<6.5m, Ego->Rv / Rv->Ego) | Self-Hits (<4.5m, Ego / Rv) | Pairs (1-1 / 2-0 / 0-0) | Finish / Timeout Wins | Same-Frame Finishes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Solo `Hid=48` (non-firing baseline)** | **74/100 (74%)** | 14 | 12 | 39 / 35 | **38% / 8%** | 10.87 vs 5.81 | 515 / 0 | 293 / 0 | 260 / 0 | 22 / 26 / 2 | 38 / 36 | 0 |
| **Duel `Hid=256` Self-Mirror (#72)** | **43/100 (43%)** | 43 | 14 | 11 / 32 | **7% / 7%** | 8.28 vs 8.28 | 490 / 490 | 234 / 234 | 214 / 214 | **43 / 0 / 7** | 7 / 36 | 0 |
| **Solo `Hid=48` + Scripted Aimed Fire (#76)** | **64/100 (64%)** | 21 | 15 | 42 / 22 | **12% / 2%** | 7.66 vs 3.42 | 994 / 3570 | 368 / **1552** | 447 / 1042 | 30 / 17 / 3 | 12 / 52 | 0 |
| **Scripted Bot + Scripted Aimed Fire (#76)** | **84/100 (84%)** | 5 | 11 | 44 / 40 | **11% / 0%** | 8.48 vs 1.77 | 925 / 2569 | 303 / **1376** | 398 / 649 | 14 / 35 / 1 | 11 / 73 | 0 |
| **Init `upd=0` Duel Policy (firing, #83)** | **73/100 (73%)** | 13 | 14 | 38 / 35 | **32% / 7%** | 10.53 vs 5.31 | 586 / 136 | 314 / 65 | 325 / 12 | 23 / 25 / 2 | 32 / 41 | 0 |

#### Key Conclusions for #72 (Symmetry):
1. **Strong inner-lane spawn bias exists in mirror play**: In `SYMMETRY_MIRROR_DUEL`, P1 (inner lane `(29.5, 12.8)`) wins **32** of 43 decided pairs (`74.4%`) vs P0's **11** (`25.6%`).
2. **Paired-seed swapping cancels lane bias exactly on decided pairs**: `pairs(1-1=43, 2-0=0, 0-0=7)`, `wins == losses == 43`, and `sameFrameFinishes == 0` across all 500 matches.
3. **Why mirror win% is 43% instead of 50.0%**: Seven terrain seeds end in exact timeout gate ties (`0-0 = 7` -> `14` draws). Because `evalHeadToHead` uses strict `>` (`w.gateIdx[ego] > w.gateIdx[1 - ego]`), draws score `0` for both sides instead of `0.5`. With half-point draws, mirror score is **exact 50.0%** (`(43 + 14 * 0.5) / 100`).
4. **Gate validity**: Because draws reduce win rate symmetrically (12 draws in the non-firing baseline), the existing `>=65%` strict win gate is *conservative* (harder to pass than a 50% baseline), not inflated. **Recommendation**: Keep the legacy strict gate as a compatibility check and report `draws` alongside `wins/losses` (or track `score = wins + 0.5 * draws` in future diagnostics).

#### Key Conclusions for #76 (Firing Opponent):
1. **Non-firing solo dramatically overstates clear robustness**: Under incoming HE fire from an otherwise identical solo `Hid=48` driver (`VS_SOLO_SCRIPTED_FIRE`), ego's win rate drops **10 percentage points (`74% -> 64%`, below the 65% gate)**, P1 wins drop `35 -> 22`, and **18/18 clear rate collapses from `38% -> 12%` (-26 pp, far below 30%)**. Against itself (`SYMMETRY_MIRROR_DUEL`), clears collapse to **`7%`**.
2. **Heavy mutual HE disruption & self-hits**: The scripted-firing solo fires 3,570 shells and lands 1,552 near-ego impacts (`<6.5m`), while ego itself inflicts 260 self-hits even against a non-firing opponent and 447 self-hits against a firing solo.
3. **Recommendation**: Keep `BASE_VS_SOLO_NOFIRE` (`>=65%` wins / `>=30%` clears) as a backward-compatible regression gate, and add `VS_SOLO_SCRIPTED_FIRE` as a tracked combat-robustness benchmark before promoting a firing opponent into training curriculum.

---

### Issue #86 — Nearest-Shell Observation Continuity & Missing Shell Velocity

Measured across 100 paired matches (`226,778` frames in mirror duel; `228,314` frames vs scripted-firing solo) plus controlled 0/1/2-shell synthetic worlds:

| Scenario | Total Frames | 0 Hostile Shells | 1 Hostile Shell | 2+ Hostile Shells | Appear (0->1) | Disappear (1->0) | Multi-Shell Switches | Max Delta Cont | Max Delta Appear / Disappear | Max Delta Switch | Mean / Max Shell Speed (m/s) | Blast-Near Frames (<6.5m) | Impacts Near Ego (<6.5m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mirror Duel (100 matches)** | 226,778 | 98.37% (223,084) | 1.63% (3,694) | **0.00% (0)** | 270 | 270 | **0** | 0.0599 | 1.000 / 1.000 | 0.000 | 33.86 / 38.64 | 957 | 234 |
| **Vs Firing Solo (100 matches)** | 228,314 | 91.29% (208,435) | 8.71% (19,879) | **0.00% (0)** | 2,497 | 2,490 | **0** | 0.0961 | 1.000 / 1.000 | 0.000 | 34.05 / 38.66 | 4,869 | 1,552 |

#### Key Conclusions for #86:
1. **Multi-shell nearest switching never occurs in live 2-tank matches (`0.00%` of 455,092 frames, `0` switches)**:
   - Even though a synthetic 2-shell test confirms `buildDuelObs` *does* jump by `> 0.5` (`0.725`) when 2 hostile shells exist on opposite sides, `fireCd = 42` frames (0.70 s) while actual shell flight time averages only **8.0–13.7 frames** (`0.13–0.23 s` at `~34 m/s`, pitch `0.04 rad`, gravity `14.5 m/s^2`). A single opponent tank's first shell always impacts well before its reload finishes.
2. **Real observation discontinuity is `(0, 0)` no-shell encoding, not multi-shell switching**:
   - Every shell spawn (`0 -> 1`) and despawn (`1 -> 0`) jumps by up to `1.0` (full normalized range) between `(0.0, 0.0)` and the shell's relative position — and `(0.0, 0.0)` is ambiguous with a shell directly on top of ego.
3. **Missing shell velocity has limited dodging value at 8–14 frame flight time**:
   - `86.7%` of hostile shells in mirror duel (`234 / 270`) and `62.2%` vs firing solo (`1,552 / 2,497`) detonate within `6.5 m` of ego within ~0.15–0.23 s, leaving very little lateral acceleration window for a tracked tank even with velocity features.
4. **Decision**: **Leave the 28-dim observation and PPO2 binary format unchanged.** Do not break `ppo_policy.nim` / `play.html` compatibility without stronger evidence. If observations are ever versioned to `PPO3`, replacing `(0,0)` sentinel ambiguity with a `hasHostileShell` mask (or `(1,1)` far sentinel) is higher value than multi-shell aggregation.

---

### Issue #83 — Opponent Diversity & Single Frozen Snapshot Schedule

Measured via deterministic rollout probes (`NumEnvs = 64`, `RolloutSteps = 128`, `BatchSize = 8,192`) on both `upd=0` init and the shipped `duelPol` (`upd=100..103`, turning `hasSelfOpp` from `false` to `true` at rollout `101`):

| Rollout | `hasSelfOpp` | `oppVer` | End-of-Rollout Envs (Solo / Self) | Sum Check | Step Exposure (Solo / Self) | Self-Play Step % |
|---|---:|---:|---:|---:|---:|---:|
| `init upd=0` | `false` | 0 | 64 / 0 | 64 == 64 | 8,192 / 0 | 0.0% |
| `init upd=1` | `true` | 50 | 52 / 12 | 64 == 64 | 7,787 / 405 | 4.9% |
| `duelPol r=0` | `false` | 0 | 64 / 0 | 64 == 64 | 8,192 / 0 | 0.0% |
| `duelPol r=1` | `true` | 50 | 60 / 4 | 64 == 64 | 7,981 / 211 | 2.6% |
| `duelPol r=2` | `true` | 50 | 52 / 12 | 64 == 64 | 7,395 / 797 | 9.7% |
| `duelPol r=3` | `true` | 50 | 47 / 17 | 64 == 64 | 6,257 / 1,935 | 23.6% |

#### Key Conclusions for #83:
1. **Verified schedule mechanics**: `oppPar` is a single mutable buffer overwritten only at `upd >= 50` evaluation checkpoints when `bestWinPct >= 60`; earlier checkpoints are never retained or resampled, and `oppPar` uses deterministic greedy mean actions (`oppW.mean`).
2. **Reset-lag + parity restriction severely limit self-play exposure**:
   - Because `vsSelf = hasSelfOpp and (e and 1) == 0` is only applied on episode reset, even 3 full rollouts (384 steps/env) after activation only `17/64` envs (`23.6%` of steps) face the firing self-play snapshot, and odd-indexed envs (`32/64`) are permanently locked to the non-firing solo policy.
3. **Checkpoint progression check**: The shipped `duelPol` beats `upd=0` (`73%` wins, `32%` clears, `avgGates 10.53 vs 5.31`), confirming real learning relative to initialization, though the `#76` firing-opponent collapse (`12%` clears) points directly to under-exposure to firing opponents during training.
4. **Recommendation**: Do not add a complex opponent-pool framework yet; as a targeted follow-up before retraining, evaluate (a) immediate or higher-ratio firing opponent assignment when `hasSelfOpp` activates and (b) a tiny fixed-size array of 3–4 frozen `DuelParams` snapshots + occasional scripted-firing solo episodes, benchmarked against both `BASE_VS_SOLO_NOFIRE` and `VS_SOLO_SCRIPTED_FIRE`.

---

### Issue #90 — Reward Components & Termination Causes

Exact per-rollout telemetry (`BatchSize = 8,192` steps per rollout; verified reconciliation error vs `buf.rew` = `1.25e-6`, exact `buf.done` count match):

| Rollout | Mean Scaled Rew | `prog` (raw) | `gate` (raw / cnt) | `rvGate` (raw / cnt) | `heHit` (raw / cnt) | `selfDmg` (raw / cnt) | `ownImp` | `belly` (raw / steps) | `flip` (raw / cnt) | `stall` (raw / cnt) | `win` / `loss` / `time` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `init upd=0` | +0.00747 | +2,571.8 | +2,015.0 (31) | -280.0 (56) | +12.1 (4) | **-1,170.0 (117)** | 192 | -88.2 (542) | 0 (0) | 0 (0) | 0 / 0 / 0 |
| `init upd=1` | +0.00357 | +1,578.7 | +2,665.0 (41) | -295.0 (59) | +64.1 (30) | **-410.0 (41)** | 187 | -790.6 (2,322) | 0 (0) | -1,350.0 (27) | 0 / 0 / 0 |
| `duelPol r=0..3` (32,768 steps sum) | +0.01473 | **+15,596.6** | **+15,860.0 (244)** | -730.0 (146) | **+221.6 (97)** | **-2,560.0 (256)** | 739 | -2,010.4 (6,062) | -450.0 (3) | -1,800.0 (36) | 0 / 0 / 0 |

#### Key Conclusions for #90:
1. **Self-damage dominates combat reward by 11.6x**: Across 32,768 rollout steps of the trained policy, `selfDmg = -2,560.0` (256 events, **34.6% of all 739 own HE impacts!**) overwhelms `heHit = +221.6` (97 events) by more than an order of magnitude. This matches the evaluation self-hit count (`260` self-hits vs `293` rival hits even against non-firing solo!).
2. **Racing progress dominates positive reward**: `prog + gate = +31,456.6` accounts for **99.3%** of all positive raw reward, whereas tactical HE hits (`+221.6`) account for only **0.7%**.
3. **Early terminations are overwhelmingly stalls (`36/39 = 92.3%`) vs flips (`3/39 = 7.7%`)** in 512-step rollout windows, while belly-drag occurs on `18.5%` of steps (`6,062 / 32,768`).
4. **Recommendation**: Keep reward weights unchanged in Wave 4. Open a focused follow-up tuning/ablation experiment (before the post-Wave-5B retrain) investigating why close-range firing causes 34.6% self-hits (e.g., firing while cresting hills/berms or within `dMe < 6m`) and whether minimum-safe-range firing or modest HE hit/self-damage rebalancing improves both `VS_SOLO_SCRIPTED_FIRE` clears (`12%`) and mirror clears (`7%`).

---

## 3. Retrain Recommendation

- **Do NOT overwrite `assets/ppo_weights_h256_duel.bin` now**: The bundled asset continues to pass the strict `--eval-only` acceptance gate (`74%` wins >= `65%`, `38%` clears >= `30%`, `avgGates=10.87 vs 5.81`) and cleanly beats `upd=0` (`73%` / `32%`).
- **Recommend a clean retrain AFTER Wave 5B (`#110`)**:
  1. The `#81` log-ratio clamp gradient bug is now fixed in `train_selfplay.nim`.
  2. The empirical diagnostics (`#76`, `#83`, `#90`) revealed concrete training-curriculum and combat-reward levers (12% clears vs firing solo, 34.6% self-damage rate, slow reset-lagged 50%-capped self-play ramp-up).
  3. Retraining once **after Wave 5B (`#110`)** avoids churning the checked-in binary asset twice and lets the retrain incorporate both the `#81` gradient fix and any finalized Wave 5B / curriculum adjustments, validated against both `--eval-only` (`BASE_VS_SOLO_NOFIRE`) and `--diag-report` (`VS_SOLO_SCRIPTED_FIRE` + `SYMMETRY_MIRROR_DUEL`).
