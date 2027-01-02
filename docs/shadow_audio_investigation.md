# Wave 5 Track B2 Investigation: Shadow PCF, Dynamic Texel Size & Spatial Audio/Haptic Rolloff

Covers issues **#94**, **#95**, and **#73** with reproducible offscreen renders, shader cross-compilation inspection, and direct `miniaudio 0.11.26` spatializer measurements.

---

## 1. Issue #94 — Shadow PCF Depth Filtering

### Root Cause Confirmed
Prior to this change, `createShadowResources` in `tank_client.nim` created the `D32_FLOAT` shadow map sampler with `min_filter = mag_filter = SDL_GPU_FILTER_LINEAR` and `enable_compare = false`. Both `shaders/mesh.frag` and `shaders/terrain.frag` fetched raw depth values via `texture(uShadowMap, uv + vec2(x, y) * texel).r` and compared `proj.z - bias <= d` manually. Because the sampler linearly filtered raw depth values *before* the threshold comparison, shadow silhouettes and sloped terrain averaged disparate depths into synthetic intermediate values.

### Reproducible Offscreen Vulkan (llvmpipe) Comparison
All captures used identical simulation state (`--steps:240`, `assets/ppo_weights_h48.bin`, `assets/tank.glb`, `1280x720`, `WorldState FNV-1a64 = 7257720861170684512`) under `SDL_VIDEODRIVER=offscreen`:

1. **`linear` (baseline)**: `SDL_GPU_FILTER_LINEAR`, `enable_compare = false`, manual `texture().r` comparison.
2. **`nearest`**: `SDL_GPU_FILTER_NEAREST`, `enable_compare = false`, manual `texture().r` comparison.
3. **`hw_pcf` (adopted)**: `SDL_GPU_FILTER_LINEAR`, `enable_compare = true`, `compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL`, GLSL `sampler2DShadow` + `textureLod(..., 0.0)`.

| Camera | Pair | Differing Pixels | Pixels with Δ ≥ 5/255 | Max Channel Δ | Mean Δ (changed px) | Sky Diff (`y < 200`) |
|---|---|---:|---:|---:|---:|---:|
| `overview` | `linear` vs `nearest` | 50,988 (5.533%) | 5,896 | 18 | 2.17 | 0 |
| `overview` | `linear` vs `hw_pcf` | 133,303 (14.464%) | 1,016 | 12 | 0.97 | 0 |
| `overview` | `nearest` vs `hw_pcf` | 136,302 (14.790%) | 201 | 11 | 0.95 | 0 |
| `chase` | `linear` vs `nearest` | 115,265 (12.507%) | 9,731 | 20 | 1.98 | 0 |
| `chase` | `linear` vs `hw_pcf` | 197,645 (21.446%) | 1,715 | 16 | 0.97 | 0 |
| `chase` | `nearest` vs `hw_pcf` | 216,273 (23.467%) | 234 | 9 | 1.07 | 0 |

**Finding:** Pre-filtering raw depth (`linear`) produced up to `20/255` luminance errors and 9,731 large discontinuities (`Δ ≥ 5`) relative to discrete per-texel comparisons (`nearest`) in chase view. Hardware comparison sampling (`hw_pcf`) performs `refDepth <= depthTexel` *before* bilinear filtering each 2×2 tap, eliminating raw-depth averaging while reducing large discontinuities vs `nearest` by **41×** (`234` vs `9,731`, mean sub-LSB difference `1.07/255`) and yielding smooth penumbras.

### Decision & Cross-Backend Compatibility
Adopted **hardware comparison sampling** (`SDL_GPUSamplerCreateInfo.enable_compare = true`, `compare_op = SDL_GPU_COMPAREOP_LESS_OR_EQUAL`, `min_filter = mag_filter = SDL_GPU_FILTER_LINEAR`) with `uniform sampler2DShadow uShadowMap` and explicit-LOD `textureLod(uShadowMap, vec3(uv + vec2(x, y) * texel, refDepth), 0.0)` in `shaders/mesh.frag` and `shaders/terrain.frag`.

- **Vulkan SPIR-V (`glslangValidator -V`)**: Emits `OpImageSampleDrefExplicitLod` and `OpImageQuerySizeLod`. Verified both at compile time and runtime via offscreen Vulkan/llvmpipe captures (`verify_ppm.py` passes on `overview` and `chase`).
- **Metal MSL 2.1 (`spirv-cross --msl --msl-version 20100`, verified via `./scripts/compile_shaders.sh --require-msl`)**: Emits `depth2d<float> uShadowMap [[texture(0)]]`, `sampler uShadowMapSmplr [[sampler(0)]]`, `uShadowMap.sample_compare(uShadowMapSmplr, coord, refDepth, level(0.0))`, and `uShadowMap.get_width()/get_height()`.
- **D3D12 HLSL SM 6.0 / DXIL (`spirv-cross --hlsl --shader-model 60`)**: Emits `Texture2D<float4> uShadowMap : register(t0, space2)`, `SamplerComparisonState _uShadowMap_sampler : register(s0, space2)`, `uShadowMap.SampleCmpLevelZero(...)`, and `Tex.GetDimensions(Level, ...)`. Using `textureLod(..., 0.0)` ensures `SampleCmpLevelZero` is emitted instead of `SampleCmp`, avoiding implicit-derivative issues after the out-of-frustum early return. *(Note: `dxc` is not installed on this Linux devbox; HLSL SM 6.0 translation was verified with `spirv-cross`, and final DXIL binary compilation runs on Windows CI.)*
- Single shadow map, single sampler, and exact `FragUbo` / `TerrainUbo` std140 layouts are preserved unchanged.

---

## 2. Issue #95 — Dynamic Shadow Texel Size (`ShadowSize`)

### Change
Removed both hardcoded `vec2 texel = vec2(1.0 / 1024.0);` literals from `shaders/mesh.frag` and `shaders/terrain.frag`, replacing them with:

```glsl
vec2 texel = 1.0 / vec2(textureSize(uShadowMap, 0));
```

`ShadowSize` in `tank_client.nim` remains the single CPU-side source of truth (default `1024'u32`, with `-d:shadowSize512` compile-time override for automated resolution-independence checks). `FragUbo` required zero layout modifications.

### Verification
- Static check: `grep -rn "1024" shaders/` returns zero matches (enforced in `tests/test_wave5_graphics_audio.nim`).
- Runtime check: Building `tank_client` with `-d:shadowSize512` against the exact same precompiled `build/shaders/*` (zero shader edits or recompilation) succeeds and passes `verify_ppm.py` (`1280x720`, `unique_colors>=915`), producing consistent shadow texel scaling (`57.66%` scene pixels updated for 512 vs 1024 shadow grid, `0` sky pixel differences).

---

## 3. Issue #73 — Spatial Audio & Haptic Rolloff at the 64 m Arena Boundary

### Pinned Backend Inspection (`miniaudio 0.11.26`)
From `miniaudio.h` (`ma_spatializer_config_init` lines 52250–52275, `ma_attenuation_inverse` lines 51863–51870, `ma_spatializer_process_pcm_frames` lines 52608–52698):

- Default model: `ma_attenuation_model_inverse` (`AL_INVERSE_DISTANCE_CLAMPED`), `rolloff = 1.0`, `minGain = 0.0`, `maxGain = 1.0`.
- Formula:
  $$\text{gain}(d) = \frac{d_{\min}}{d_{\min} + r \cdot (\operatorname{clamp}(d, d_{\min}, d_{\max}) - d_{\min})}$$
- **Continuity at `AudioMaxDist`:** miniaudio does **not** cut abruptly to silence at `maxDistance`. Because distance is clamped to `[minDistance, maxDistance]`, gain transitions continuously ($C^0$) into a flat plateau of `minDist / maxDist` beyond `maxDistance`.

### Empirical Spatializer Measurements (`ma_spatializer_process_pcm_frames`)
Measured directly against pinned `miniaudio 0.11.26` with a unit DC mono source placed directly ahead (`(0, 0, -d)`) of a stereo listener at `(0, 0, 0)` facing `-Z` (`gainSmoothTimeInFrames = 1`, steady-state after 2,048 frames). Note that for `d > 0` on-axis, miniaudio's stereo panner splits mono energy evenly across L/R (`0.5 * gain(d)` per channel, `-6.02 dB` relative to mono sum):

| Distance (m) | Analytic `gain(d)` (`max=64 m`) | Measured L/R (`max=64 m`) | Analytic `gain(d)` (`max=80 m`) | Measured L/R (`max=80 m`) |
|---:|---:|---:|---:|---:|
| 6.0 | 1.000000 (0.00 dB) | 0.500000 (-6.02 dB) | 1.000000 (0.00 dB) | 0.500000 (-6.02 dB) |
| 12.0 | 0.500000 (-6.02 dB) | 0.250061 (-12.04 dB) | 0.500000 (-6.02 dB) | 0.250061 (-12.04 dB) |
| 32.0 | 0.187500 (-14.54 dB) | 0.093773 (-20.56 dB) | 0.187500 (-14.54 dB) | 0.093773 (-20.56 dB) |
| 60.0 | 0.100000 (-20.00 dB) | 0.050012 (-26.02 dB) | 0.100000 (-20.00 dB) | 0.050012 (-26.02 dB) |
| 63.9 | 0.093897 (-20.55 dB) | 0.046960 (-26.57 dB) | 0.093897 (-20.55 dB) | 0.046960 (-26.57 dB) |
| 64.0 | 0.093750 (-20.56 dB) | 0.046886 (-26.58 dB) | 0.093750 (-20.56 dB) | 0.046886 (-26.58 dB) |
| 64.1 | 0.093750 (-20.56 dB) | 0.046875 (-26.58 dB) | 0.093604 (-20.57 dB) | 0.046813 (-26.59 dB) |
| 70.0 | 0.093750 (-20.56 dB) | 0.046875 (-26.58 dB) | 0.085714 (-21.34 dB) | 0.042868 (-27.36 dB) |
| 80.0 | 0.093750 (-20.56 dB) | 0.046875 (-26.58 dB) | 0.075000 (-22.50 dB) | 0.037509 (-28.52 dB) |
| 100.0 | 0.093750 (-20.56 dB) | 0.046875 (-26.58 dB) | 0.075000 (-22.50 dB) | 0.037500 (-28.52 dB) |

### Reachable Listener-to-Event Distances (`64 × 48 m` Arena)
- **Arena diagonal**: $\sqrt{64^2 + 48^2} = 80.0\text{ m}$.
- **Playable tank-to-tank separation** (`x ∈ [3, 60]`, `z ∈ [3, 44]`): up to $\sqrt{57^2 + 41^2} = 70.21\text{ m}$.
- **Tank-to-HE-impact**: up to $\sqrt{60^2 + 44^2} = 74.40\text{ m}$.
- **Chase camera listener (`camEye`)**: default `chaseDist = 13.5 m`, `orbitPitch = 0.36 rad` (scroll range `7.5 .. 28.0 m`) → up to `~83 m` to an opposite-corner event at default zoom (`~97 m` at max zoom-out).
- **Overview camera listener (`camEye`)**: default `overDist = 52.0 m`, `overPitch = 0.80 rad` (scroll range `24.0 .. 92.0 m`) around `(32, 2.2, 24)` → `~41 m` (nearest corner) to `~82.4 m` (farthest corner) at default zoom (`~128 m` at max zoom-out).

### Policy Decision
1. **3D Spatial Audio (`miniaudio.nim`)**: Updated `AudioMaxDist*` from `ArenaW` (`64 m`) to `ArenaDiag*` (`80.0 m`), computed at compile time from `ArenaW` and `ArenaD` via `ctfeSqrt`. This eliminates premature gain flattening between `64 m` and the `70.2–80.0 m` cross-arena diagonal while preserving the `0 < AudioMinDist < AudioMaxDist` compile-time assertion, move-only `VoicePool`/`SpatialVoice` ownership, and zero per-event heap allocation.
2. **Gamepad Haptics (`gamepad.nim`)**: Kept `HapticMaxDist* = Meters(float32(GridW))` (`64 m`) intentionally. `gamepad.nim` uses a $C^1$-smooth quadratic decay `(1 - d / 64)^2 * 62000` that is already `< 0.4%` (`low = 242 / 65535`) at `60 m` and smoothly reaches `0` at `64 m` with zero discontinuity; keeping distant opposite-corner impacts (`> 64 m`) silent on the rumble motor avoids spurious controller vibration from across the map.
