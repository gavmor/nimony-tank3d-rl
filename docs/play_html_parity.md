# Browser `play.html` Parity, Provenance & WebGL Diagnostics Report

Covers Issues **#34**, **#47**, **#57**, **#62**, and **#68** for the standalone offline browser client (`play.html`).

## 1. Execution Seam & Offline Invariants

- **Offline single-file invariant**: `play.html` contains zero external URLs (`http://`/`https://`), CDN links, or external `<script>`/`<link rel="stylesheet">` fetches. All neural-network weights, GLSL shaders, 3D meshes, and physics live inline.
- **Faithful JS test seam (`tests/test_play_html.mjs`)**: Uses Node.js 22 built-in `node:vm` to execute the **verbatim** inline `<script>` extracted from `play.html` against a lightweight mock DOM (`#gl`, `#minimap`, `#glStatusOverlay`, HUD elements) and a controllable mock WebGL1 context. No inference or physics formula is duplicated in the test harness, and `play.html` is never mutated by tests.
- **Nimony native reference (`tests/test_play_physics_ref.nim`)**: Compiles with strict Nimony (zero `lenientnils`, 5/5 FLMM) directly against `tank3d_core.nim`, `client_sim.nim`, and `ppo_policy.nim`.

---

## 2. Issue #34 — Duel H256 Q8 Payload & Browser Inference Parity

- **Authoritative source**: `assets/ppo_weights_h256_duel.bin` (`PPO2` magic `0x50504F32`, `obsDim=28`, `actDim=4`, `hid=256`, 74,244 float32 actor parameters).
- **Embedded target**: `play.html` constant `PPO_DUEL_Q8_B64` (74,268 raw bytes = 24 B float32 scales + 74,244 B int8 weights; 99,024 base64 characters).
- **Payload verification**: `python3 scripts/export_play_weights.py --check play.html` regenerates the Q8 payload non-mutatingly and confirms an **exact byte-for-byte match** (`0` differing bytes). A negative test mutating a single base64 character in a temporary copy fails with non-zero exit status and byte-offset diagnostics.
- **Browser JS inference verification**: The actual `decodePpoQ8` and `forwardPpoActor` (`actDuelGreedy`) functions from `play.html` are executed on the 32 deterministic LCG observations from `scripts/export_play_weights.py` covering all 4 outputs (`leftTrack`, `rightTrack`, `aimLeadDelta`, `fireTrigger`):

| Comparison | Measured Max Abs Error | Documented Tolerance | Notes |
| --- | --- | --- | --- |
| JS `actDuelGreedy` vs Python Q8 dequantized | `6.27e-8` | `1e-5` | Float32 weight storage + JS Float64 accumulators vs Python Float64 |
| JS `actDuelGreedy` vs Python original float32 | `0.010838` | `0.02` (exporter hard cap `0.05`) | Symmetric per-tensor int8 quantization (`round(x / sc_f32)`, clamp `[-127, 127]`) |
| Output coverage (all 4 channels) | `[-0.673, 0.987]`, `[-0.621, 0.973]`, `[-0.603, 0.591]`, `[-0.474, 0.461]` | Each channel spans `< -0.2` to `> 0.2` | `fireTrigger` crosses the `0.10` fire threshold in both directions |

- **Negative controls**: Perturbing a single decoded weight (`W3[0] += 0.5`, err `0.3721`) or swapping rows in `W1` (err `0.0891`) both fail the parity check.

---

## 3. Issue #47 — Solo H48 Provenance & Reproducible Export

### Provenance Investigation

Inspection of `train_ppo.nim` (`OffAW1..OffCB3`, `saveWeights`), `ppo_policy.nim` (`expectedParamCount`, `loadLegacyBody`, `forwardActorRaw`), and `assets/ppo_weights_h48.bin` establishes:

1. **Binary layout**: `assets/ppo_weights_h48.bin` is a legacy headerless float32 dump of `6,965` floats (`27,860` bytes), matching `ppo_policy.nim:expectedParamCount(48)`:
   - Actor tensors (first `3,506` floats): `AW1 [48×21 = 1,008]`, `AB1 [48]`, `AW2 [48×48 = 2,304]`, `AB2 [48]`, `AW3 [2×48 = 96]`, `AB3 [2]`
   - Actor `logStd`: `2` floats (ignored by greedy inference)
   - Critic tensors: `3,457` floats (ignored by browser actor)
2. **Exact reproduction**: Quantizing the 6 actor tensors from `assets/ppo_weights_h48.bin` using `scripts/export_play_weights.py:quantize_q8` (per-tensor float32 scale `max(|x|) / 127`, Python `round(x / sc_f32)` clamped to `[-127, 127]`) reproduces `play.html:PPO_ACTOR_Q8_B64` **bit-for-bit**:
   - Raw payload: `3,530` bytes (24 B scales + 3,506 B int8) / `4,708` base64 chars
   - Byte differences: `0 / 3,530`
   - Scale differences: `0.0` across all 6 tensors (`[0.006139, 0.000694, 0.005382, 0.000759, 0.001453, 0.005151]`)
3. **Authoritative source**: `assets/ppo_weights_h48.bin` is confirmed as the exact authoritative source for `PPO_ACTOR_Q8_B64` — no policy replacement was needed.

### Exporter & Parity Results

- `scripts/export_play_weights.py` now auto-detects both `PPO2` and legacy headerless solo binaries, validates IEEE-754 finiteness across all loaded floats (matching `ppo_policy.nim:validateFiniteWeights`), and supports:
  - Non-mutating check (single): `python3 scripts/export_play_weights.py --weights assets/ppo_weights_h48.bin --check play.html`
  - Non-mutating check (both): `python3 scripts/export_play_weights.py --check-all play.html`
  - Optional update: `python3 scripts/export_play_weights.py --weights assets/ppo_weights_h48.bin --patch play.html`
- **Browser JS inference (`PPO_SOLO` / `ppoAct`) on 32 deterministic 21-dim observations**:
  - JS vs Python Q8 max abs error: `5.77e-8` (tolerance `1e-5`)
  - JS vs Python float32 max abs error: `0.009165` (tolerance `0.02`, exporter hard cap `0.05`)
  - Negative controls: altered `PPO_ACTOR_Q8_B64` detected by `--check` and `--check-all`; `--patch` round-trip on a temporary copy reproduces `play.html` byte-for-byte; perturbed `W3` weight fails inference check (err `0.3296`).

---

## 4. Issue #57 — WebGL Shader Compile & Link Diagnostics

- `play.html:compileShader` checks `createShader`, `gl.getShaderParameter(s, gl.COMPILE_STATUS)`, and reads `gl.getShaderInfoLog(s)`, deleting the failed shader and throwing with the compiler log.
- `play.html:createShaderProgram` checks `createProgram`, `gl.getProgramParameter(p, gl.LINK_STATUS)`, and reads `gl.getProgramInfoLog(p)`, cleaning up shaders/program on error.
- `play.html:initWebGLResources` catches initialization failures (including `getContext('webgl') === null`), logs to `console.error`, surfaces the visible `#glStatusOverlay` alert banner with the full compiler/linker log in `#glStatusDetail`, leaves `glReady = false`, and does **not** start the `requestAnimationFrame` loop against a broken program.
- **Automated verification (`tests/test_play_html.mjs`)**: Verified 5 cases against the mock WebGL seam: valid shaders pass & draw; invalid vertex shader fails with compiler log & visible overlay (0 draws, 0 rAF); invalid fragment shader fails with compiler log & visible overlay; program link failure fails with program log & visible overlay; null WebGL context fails cleanly with visible overlay.
- **Manual DevTools verification**: In a browser, temporarily inject a syntax error into `VS` or `FS` (or run `initWebGLResources('invalid glsl', FS)` in the console) and observe `#glStatusOverlay` showing the GPU driver's GLSL info log and `console.error` output.

---

## 5. Issue #62 — WebGL Context Loss & Restoration

- `cv.addEventListener('webglcontextlost', ...)`: Calls `e.preventDefault()` (enabling restoration), sets `glContextLost = true` and `glReady = false`, cancels pending `rafId` via `cancelAnimationFrame`, logs a warning, and displays `#glStatusOverlay` explaining that 3D rendering is paused until recovery. `renderFrame()` and `loop()` exit immediately without issuing WebGL calls against the dead context.
- `cv.addEventListener('webglcontextrestored', ...)`: Clears `glContextLost`, rebuilds the shader program, attribute/uniform locations, all tank/gate/reticle/shell/particle buffers, and terrain `terrVbo`/`terrIbo` via `initWebGLResources(VS, FS)`, re-uploads the live deformed soil mesh (`grid.dirty = true; rebuildTerrainMesh(grid)`), hides `#glStatusOverlay`, resets timing accumulators, and resumes `requestAnimationFrame(loop)` cleanly without reloading the page.
- **Automated verification (`tests/test_play_html.mjs`)**: Dispatches synthetic `webglcontextlost` and `webglcontextrestored` events on `#gl`, asserting `defaultPrevented === true`, 0 GL calls while lost, full shader + 13-buffer rebuild on restore, overlay show/hide transitions, and resumed drawing.
- **Manual DevTools verification**: In a browser console on `play.html`, run:
  ```js
  const ext = gl.getExtension('WEBGL_lose_context');
  ext.loseContext();                      // overlay appears, rendering pauses
  setTimeout(() => ext.restoreContext(), 1500); // resources rebuild, race resumes
  ```

---

## 6. Issue #68 — Browser vs. Nimony Terrain Physics Parity

### Code Audit & Reconciliation

Line-by-line inspection of `play.html` against `tank3d_core.nim` and `client_sim.nim` at HEAD confirmed:
- `tank3d_core.nim` remains on the `carveMultiPassRut` / `applyBellyContact` / `stepWheelContact` baseline (PRs #18/#19 were not merged into `tank3d_core.nim`).
- `play.html:blastCrater` previously used `Math.round` and fixed `-4..4` bounds instead of `client_sim.nim`'s `int(wx + 0.5)` and `span = int(r * 1.3) + 1`. Reconciled `play.html:blastCrater` to `Math.floor(wx + 0.5)` and `span = Math.floor(R * 1.3) + 1`.

### Documented Intentional Browser-Only Differences

| Area | `play.html` | `tank3d_core.nim` / `client_sim.nim` | Rationale |
| --- | --- | --- | --- |
| Floating-point intermediates | JS `number` (IEEE-754 float64) over `Float32Array` soil grids | IEEE-754 `float32` (`-ffp-contract=off`) with `float64` `sqrt`/`sin`/`cos`/`exp` | Native JS number model; agrees within `~1e-5` across 60 ticks. (On an exact-integer flat-grid symmetry point like `(32.0, 24.0)`, exact zero cancellation between front/rear wheel slopes is ULP-sensitive; non-integer `(32.2, 24.3)` settles within `6.1e-6`.) |
| `domainRand=1` PRNG | Mulberry32 (`createRng`) | xorshift64* (`nextU64`) | Independent random-mud variety for browser play; standard circuit (`domainRand=0`) is identical. |
| Visual-only state | `grid.scorch`, `vfx` particles, `onMudSpray` | Omitted from physics core (`vfx.nim` is separate) | Purely cosmetic rendering state; no physics coupling. |
| Human arcade assists | Optional `boostMul > 1`, `braking`, `mouseSteer`, `yawAssist` | Fixed `boostMul = 1.0`, `braking = false` | Parity checks run with `boostMul = 1.0, braking = false`, matching AI and native sim. |
| Flip flag latching | `t.flipped = newUp.y < 0.25` (clears if tank self-rights) | Latches `t.flipped = true` until reset/unflip | Prevents stale "TANK FLIPPED" HUD banner if a human tank rocks back upright. |

### Measured Parity Results (`tests/test_play_physics_ref.nim` vs. `play.html`)

| Scenario | Description | Measured Max Abs Errors | Documented Tolerance |
| --- | --- | --- | --- |
| `flat_soil` | 30 ticks static settling on flat soft soil `(32.2, 24.3)` + 8 `sampleSoil` probes (incl. clamped borders) | `probe=1.26e-7`, `pos=6.12e-6`, `vel=2.67e-7` | `probe<=1e-5`, `pos<=1e-4`, `vel<=2e-4` |
| `repeated_rut_berm` | 40 passes `carveMultiPassRut` (east mud + firm track, berms, fallback dir, `maxDepth` clamp, thixotropy; all 3,072 cells) | `h=2.79e-9`, `rut=1.19e-7`, `soft=0.00`, `carved=1.98e-8` | `h/rut<=2e-5`, `soft<=1e-5` |
| `cratering` | 3 overlapping `blastCrater` impacts (bowl `maxD` cap + rim uplift; all 3,072 cells + 4 soil probes) | `h=9.54e-7`, `rut=8.34e-7`, `soft=2.38e-7`, `carved=2.87e-7` | `h/rut<=2e-5`, `soft<=1e-5` |
| `belly_contact` | Deep belly penetration (`y = h + 0.20`, `bellyDrag > 0.28`), step 1 & step 25 | `belly1=2.86e-8`, `pos25=8.05e-6`, `vel25=1.46e-6` | `belly<=1e-5`, `pos<=1e-4`, `vel<=2e-4` |
| `multi_step_drive` | 60 ticks 2-tank driving, turning, firing 2 HE shells, flight/impact/crater/shockwave, bumper collision, `buildObs(21)`, `buildDuelObs(28)`, all 3,072 cells | `pos=5.79e-6`, `vel=5.48e-6`, `h=1.12e-5`, `obs0=2.52e-6`, `duelObs1=1.08e-6` | `<= 2e-4` |

- **Negative controls (single-side JS mutations in isolated `vm` copy)**: All 4 deliberate drifts — `compaction_sinkage_rate` (`0.024 -> 0.030`), `crater_depth_scale` (`0.75 -> 0.95`), `crater_rim_height` (`0.24 -> 0.34`), and `belly_contact_lift` (`16000 -> 22000`) — fail the parity check.

---

## 7. Verification Commands

```bash
export PATH="/home/antigravity/nimony/bin:$PATH"

# Non-mutating Q8 payload checks (#34 Duel H256 & #47 Solo H48)
python3 scripts/export_play_weights.py --check-all play.html

# Full play.html automated verification (#34, #47, #57, #62, #68)
node tests/test_play_html.mjs

# FLMM maintainability gate
python3 scripts/check_flmm.py
```
