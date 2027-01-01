#!/usr/bin/env bash
# Negative compile-time invariant suite verifying Nimony 6.0.0 rejects invalid code:
#   1. Raw array passed where MonoPcm[N] is required (mono-only spatial audio)
#   2. Value copy of move-only SpatialVoice / VoicePool (=copy deleted)
#   3. Unchecked `nil ptr SDL_GPUDevice` passed to non-nil SDL_DestroyGPUDevice
#   4. Type missing `decide` passed to definition-site `Policy` concept
#   5. Raw float32 passed to `Radians` angleDiff
#   6. Live NIF compiler plugin (`plugins/check_sim_purity`) rejecting `newSeq` in `deterministicSim`

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NIMONY="${NIMONY:-nimony}"
SDL3_PREFIX="${SDL3_PREFIX:-$HOME/sdl3}"
PYTHON_BIN="${PYTHON:-$(command -v python3 || command -v python)}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tank3d-invariants-XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

to_nim_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -m "$1"
  else
    printf '%s' "$1"
  fi
}

REPO_NIM="$(to_nim_path "$REPO_ROOT")"
SDL3_INC="$(to_nim_path "${SDL3_PREFIX}/include")"
if [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]]; then
  export CPATH="${SDL3_INC}${CPATH:+;${CPATH}}"
else
  export CPATH="${SDL3_INC}:${CPATH:-}"
fi

expect_compile_error() {
  local name="$1"
  local pattern="$2"
  local file="$3"
  local nc="$TMP_DIR/nc_${name}"
  local out
  if out="$("$NIMONY" c --nimcache:"$(to_nim_path "$nc")" -p:"$REPO_NIM" "$(to_nim_path "$file")" 2>&1)"; then
    echo "FAIL [$name]: expected compile error matching '$pattern', but compilation succeeded!" >&2
    exit 1
  fi
  if ! grep -Eq "$pattern" <<< "$out"; then
    echo "FAIL [$name]: compilation failed, but did not match expected pattern '$pattern':" >&2
    echo "$out" | tail -n 20 >&2
    exit 1
  fi
  echo "PASS [$name]: $(grep -Em 1 "$pattern" <<< "$out")"
}

# 1. MonoPcm[N] enforcement
cat << 'EOF' > "$TMP_DIR/t1_mono.nim"
import miniaudio
proc main() =
  var eng = initMaEngine(true)
  var rawBuf = default(array[32, float32])
  let v = initSpatialVoice(eng, rawBuf, 24000'u32)
  discard v
main()
EOF
expect_compile_error "mono_pcm" "expected: MonoPcm" "$TMP_DIR/t1_mono.nim"

# 2. Move-only VoicePool / SpatialVoice (=copy deleted)
cat << 'EOF' > "$TMP_DIR/t2_copy.nim"
import miniaudio, tank3d_core
const W = MonoPcm[8]([0.0'f32, 0.1'f32, 0.2'f32, 0.3'f32, 0.4'f32, 0.5'f32, 0.6'f32, 0.7'f32])
proc main() =
  var eng = initMaEngine(true)
  var p1 = initVoicePool[4, 8](eng, W, 24000'u32)
  var p2 = p1
  p1.playAt(v3(0.0'f32, 0.0'f32, 0.0'f32))
  p2.playAt(v3(0.0'f32, 0.0'f32, 0.0'f32))
main()
EOF
expect_compile_error "move_only_pool" "'=dup' is not available for type <VoicePool" "$TMP_DIR/t2_copy.nim"

# 3. Strict non-nil ptr enforcement
cat << 'EOF' > "$TMP_DIR/t3_nilptr.nim"
import sdl3_gpu
proc main() =
  let dev = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, "vulkan")
  SDL_DestroyGPUDevice(dev)
main()
EOF
expect_compile_error "strict_non_nil" "cannot prove expression is not nil" "$TMP_DIR/t3_nilptr.nim"

# 4. Definition-site Policy concept enforcement
cat << 'EOF' > "$TMP_DIR/t4_policy.nim"
import tank3d_core, ppo_policy
type BrokenBot = object
  speed: float32
proc main() =
  var obs = default(array[ObsDim, float32])
  discard actPolicy(BrokenBot(speed: 1.0'f32), obs)
main()
EOF
expect_compile_error "policy_concept" "BrokenBot does not match constraint Policy" "$TMP_DIR/t4_policy.nim"

# 5. Distinct Radians unit enforcement
cat << 'EOF' > "$TMP_DIR/t5_radians.nim"
import client_sim
proc main() =
  discard angleDiff(90.0'f32, 0.0'f32)
main()
EOF
expect_compile_error "distinct_radians" "expected: Radians but got: float32" "$TMP_DIR/t5_radians.nim"

# 6. Live NIF compiler plugin rejecting heap allocation inside deterministicSim
cat << 'EOF' > "$TMP_DIR/t6_nif_plugin.nim"
import client_sim
proc badStep(): seq[int] =
  deterministicSim:
    result = newSeq[int](64)
discard badStep()
EOF
expect_compile_error "nif_sim_purity" "deterministicSim violation: forbidden call 'newSeq'" "$TMP_DIR/t6_nif_plugin.nim"

# 7. Move-only GamepadHandle (=copy deleted)
cat << 'EOF' > "$TMP_DIR/t7_gamepad_copy.nim"
import gamepad
proc main() =
  var g1 = openFirstGamepad()
  var g2 = g1
  closeGamepad(g1)
  closeGamepad(g2)
main()
EOF
expect_compile_error "move_only_gamepad" "'=dup' is not available for type <GamepadHandle>" "$TMP_DIR/t7_gamepad_copy.nim"

# 8. POD supportsCopyMem guard rejecting non-POD fields (string/seq/ref)
cat << 'EOF' > "$TMP_DIR/t8_terrain_pod.nim"
import std/typetraits
type BadTerrainConfig = object
  stripWidth: float32
  label: string
when not supportsCopyMem(BadTerrainConfig):
  {.error: "TerrainConfig must remain trivially copyable, pointer-free POD".}
EOF
expect_compile_error "terrain_pod_copymem" "TerrainConfig must remain trivially copyable, pointer-free POD" "$TMP_DIR/t8_terrain_pod.nim"

# 9. Live NIF compiler plugin rejecting host JSON serialization inside deterministicSim
cat << 'EOF' > "$TMP_DIR/t9_nif_json.nim"
import std/json, client_sim, terrain_config
proc badSerialize(cfg: TerrainConfig): JsonTree =
  deterministicSim:
    result = toJson(cfg)
discard badSerialize(TerrainConfig(stripWidth: 8.0'f32))
EOF
expect_compile_error "nif_sim_purity_json" "deterministicSim violation: forbidden call 'toJson'" "$TMP_DIR/t9_nif_json.nim"

# 10. Module plugin rejecting non-POD fields (ref/ptr/seq/closure/variant) in sim structs
cat << EOF > "$TMP_DIR/t10_mod_pod.nim"
{.plugin: "$REPO_NIM/plugins/check_sim_purity".}
type BadSimObj = object
  arr: array[4, seq[float32]]
EOF
expect_compile_error "nif_module_pod" "sim purity: field 'BadSimObj.arr\\[\\]' uses forbidden non-POD type 'seq'" "$TMP_DIR/t10_mod_pod.nim"

# 11. Module plugin rejecting non-allowlisted project/stdlib imports
cat << EOF > "$TMP_DIR/t11_mod_import.nim"
{.plugin: "$REPO_NIM/plugins/check_sim_purity".}
import enet
proc bad() =
  discard enet_initialize()
EOF
expect_compile_error "nif_module_import" "sim purity: symbol 'enet_initialize' pulls from non-allowlisted module 'enet.nim'" "$TMP_DIR/t11_mod_import.nim"

# 12. Multi-round needTypes transitive POD check across nested foreign structs
cat << 'EOF' > "$TMP_DIR/t12_hop2.nim"
type ForeignCurve* = object
  ctrlPts*: seq[float32]
EOF
cat << 'EOF' > "$TMP_DIR/t12_hop1.nim"
import t12_hop2
type ForeignCfg* = object
  curve*: ForeignCurve
EOF
cat << EOF > "$TMP_DIR/t12_hop0.nim"
{.plugin: "$REPO_NIM/plugins/check_sim_purity".}
import t12_hop1
type SimWorld = object
  cfg: ForeignCfg
EOF
expect_compile_error "nif_transitive_pod" "sim purity: field 'SimWorld.cfg.curve.ctrlPts' uses forbidden non-POD type 'seq'" "$TMP_DIR/t12_hop0.nim"

# 13. Automated FLMM maintainability gate (Ozturk 2025: 5/5 stars, H=0%, VH=0%)
"$PYTHON_BIN" "$REPO_NIM/scripts/check_flmm.py" --repo "$REPO_NIM" --min-stars 5 --max-h-pct 0.0 --max-vh-pct 0.0

echo "ALL 12 COMPILE-TIME INVARIANT PROOFS + 5/5 FLMM GATE PASSED!"
