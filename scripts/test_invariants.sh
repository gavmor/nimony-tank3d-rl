#!/usr/bin/env bash
# Compile-time invariant suite verifying Nimony 6.0.0 rejects invalid code (plus positive controls):
#   1. Raw array passed where MonoPcm[N] is required (mono-only spatial audio)
#   2. Value copy of move-only SpatialVoice / VoicePool (=copy deleted)
#   3. Unchecked `nil ptr SDL_GPUDevice` passed to non-nil SDL_DestroyGPUDevice
#   4. Type missing `decide` passed to definition-site `Policy` concept
#   5. Raw float32 passed to `Radians` angleDiff
#   6. Live NIF compiler plugin (`plugins/check_sim_purity`) across categories + valid control (#48):
#      - heap alloc/resize (`newSeq`, command-syntax `setLen`), RNG (`rand`), wall-clock (`getTime`),
#        stdout/IO (`echo` -> `write`), FFI/GPU (`SDL_AcquireGPUCommandBuffer`), plus valid block control
#   7. Definition-site `SimBackend` concept: missing req, mismatched signature, plus valid control (#58)
#   8. Move-only GamepadHandle (=copy deleted)
#   9. Automated FLMM maintainability gate (Ozturk 2025: 5/5 stars, H=0%, VH=0%)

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
  if out="$("$NIMONY" c --nimcache:"$(to_nim_path "$nc")" -p:"$REPO_NIM/src" -p:"$REPO_NIM" "$(to_nim_path "$file")" 2>&1)"; then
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

expect_compile_ok() {
  local name="$1"
  local file="$2"
  local nc="$TMP_DIR/nc_${name}"
  local bin="$TMP_DIR/bin_${name}"
  local out
  if ! out="$("$NIMONY" c --nimcache:"$(to_nim_path "$nc")" -p:"$REPO_NIM/src" -p:"$REPO_NIM" -o:"$(to_nim_path "$bin")" "$(to_nim_path "$file")" 2>&1)"; then
    echo "FAIL [$name]: expected clean compilation, but compilation failed:" >&2
    echo "$out" | tail -n 20 >&2
    exit 1
  fi
  echo "PASS [$name]: compiled cleanly (positive control)"
}

# 1. MonoPcm[N] enforcement
cat << 'EOF' > "$TMP_DIR/t1_mono.nim"
import game/client/miniaudio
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
import game/client/miniaudio, game/sim/tank3d_core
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
import engine/platform/sdl3_gpu
proc main() =
  let dev = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, "vulkan")
  SDL_DestroyGPUDevice(dev)
main()
EOF
expect_compile_error "strict_non_nil" "cannot prove expression is not nil" "$TMP_DIR/t3_nilptr.nim"

# 4. Definition-site Policy concept enforcement
cat << 'EOF' > "$TMP_DIR/t4_policy.nim"
import game/sim/tank3d_core, training/ppo_policy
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
import game/sim/client_sim
proc main() =
  discard angleDiff(90.0'f32, 0.0'f32)
main()
EOF
expect_compile_error "distinct_radians" "expected: Radians but got: float32" "$TMP_DIR/t5_radians.nim"

# 6a. Live NIF compiler plugin: heap allocation (`newSeq`)
cat << 'EOF' > "$TMP_DIR/t6a_nif_newseq.nim"
import game/sim/client_sim
proc badStep(): seq[int] =
  deterministicSim:
    result = newSeq[int](64)
discard badStep()
EOF
expect_compile_error "nif_sim_purity" "deterministicSim violation: forbidden call 'newSeq'" "$TMP_DIR/t6a_nif_newseq.nim"

# 6b. Live NIF compiler plugin: heap resizing via command-call syntax (`CmdX` `setLen`)
cat << 'EOF' > "$TMP_DIR/t6b_nif_setlen_cmd.nim"
import game/sim/client_sim
proc badResize(s: var seq[int]) =
  deterministicSim:
    setLen s, 4
var a: seq[int] = @[]
badResize(a)
EOF
expect_compile_error "nif_sim_purity_cmd" "deterministicSim violation: forbidden call 'setLen'" "$TMP_DIR/t6b_nif_setlen_cmd.nim"

# 6c. Live NIF compiler plugin: non-deterministic RNG (`std/random.rand`)
cat << 'EOF' > "$TMP_DIR/t6c_nif_rng.nim"
import std / random
import game/sim/client_sim
proc badRng(): int =
  deterministicSim:
    result = rand(10)
discard badRng()
EOF
expect_compile_error "nif_sim_purity_rng" "deterministicSim violation: forbidden call 'rand'" "$TMP_DIR/t6c_nif_rng.nim"

# 6d. Live NIF compiler plugin: wall-clock time (`std/times.getTime`)
cat << 'EOF' > "$TMP_DIR/t6d_nif_time.nim"
import std / times
import game/sim/client_sim
proc badClock(): Time =
  deterministicSim:
    result = getTime()
discard badClock()
EOF
expect_compile_error "nif_sim_purity_time" "deterministicSim violation: forbidden call 'getTime'" "$TMP_DIR/t6d_nif_time.nim"

# 6e. Live NIF compiler plugin: stdout/IO presentation (`std/syncio.echo` -> `CmdX` `write`)
cat << 'EOF' > "$TMP_DIR/t6e_nif_io.nim"
import std / syncio
import game/sim/client_sim
proc badIo() =
  deterministicSim:
    echo "impure"
badIo()
EOF
expect_compile_error "nif_sim_purity_io" "deterministicSim violation: forbidden call 'write'" "$TMP_DIR/t6e_nif_io.nim"

# 6f. Live NIF compiler plugin: FFI/GPU presentation (`SDL_AcquireGPUCommandBuffer`)
cat << 'EOF' > "$TMP_DIR/t6f_nif_gpu.nim"
import game/sim/client_sim, engine/platform/sdl3_gpu
proc badGpu(dev: ptr SDL_GPUDevice) =
  deterministicSim:
    discard SDL_AcquireGPUCommandBuffer(dev)
proc main() =
  let d = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV, false, "vulkan")
  if d != nil: badGpu(d)
main()
EOF
expect_compile_error "nif_sim_purity_gpu" "deterministicSim violation: forbidden call 'SDL_AcquireGPUCommandBuffer'" "$TMP_DIR/t6f_nif_gpu.nim"

# 6g. Live NIF compiler plugin positive control: valid deterministicSim block compiles cleanly
cat << 'EOF' > "$TMP_DIR/t6g_nif_valid.nim"
import game/sim/client_sim
proc goodStep(w: var ClientWorld; q: var AudioQueue): uint64 =
  deterministicSim:
    let inp = packInput(0.5'f32, 0.5'f32, Radians(0.0'f32), false, false, false)
    stepClientWorld(w, inp, inp, q, isResim = false)
    result = stateHash(w)
proc main() =
  var w = default(ClientWorld)
  var q = default(AudioQueue)
  initClientWorld(w, 0'i32)
  resetAudioQueue(q)
  discard goodStep(w, q)
main()
EOF
expect_compile_ok "nif_sim_purity_valid" "$TMP_DIR/t6g_nif_valid.nim"

# 7a. Definition-site SimBackend concept: missing requirement (`stateHash` omitted)
cat << 'EOF' > "$TMP_DIR/t7a_simbackend_missing.nim"
import game/sim/client_sim
type BrokenBackend = object
  frame: uint32
proc stepSim(b: var BrokenBackend; inp0, inp1: NetInput; q: var AudioQueue; isResim: bool) =
  b.frame += 1'u32
proc snapshotSim(dst: var BrokenBackend; src: BrokenBackend) =
  dst = src
proc currentFrame(b: BrokenBackend): SimFrame =
  SimFrame(b.frame)
proc main() =
  var cur = default(BrokenBackend)
  var prev = default(BrokenBackend)
  var q = default(AudioQueue)
  let inp = default(NetInput)
  advanceBackend(cur, prev, inp, inp, q)
main()
EOF
expect_compile_error "sim_backend_missing" "BrokenBackend does not match constraint SimBackend" "$TMP_DIR/t7a_simbackend_missing.nim"

# 7b. Definition-site SimBackend concept: mismatched signature (`stateHash` returns int)
cat << 'EOF' > "$TMP_DIR/t7b_simbackend_mismatch.nim"
import game/sim/client_sim
type MismatchBackend = object
  frame: uint32
proc stepSim(b: var MismatchBackend; inp0, inp1: NetInput; q: var AudioQueue; isResim: bool) =
  b.frame += 1'u32
proc snapshotSim(dst: var MismatchBackend; src: MismatchBackend) =
  dst = src
proc stateHash(b: MismatchBackend): int =
  int(b.frame)
proc currentFrame(b: MismatchBackend): SimFrame =
  SimFrame(b.frame)
proc main() =
  var cur = default(MismatchBackend)
  var prev = default(MismatchBackend)
  var q = default(AudioQueue)
  let inp = default(NetInput)
  advanceBackend(cur, prev, inp, inp, q)
main()
EOF
expect_compile_error "sim_backend_mismatch" "MismatchBackend does not match constraint SimBackend" "$TMP_DIR/t7b_simbackend_mismatch.nim"

# 7c. Definition-site SimBackend concept positive control (`ClientWorld`)
cat << 'EOF' > "$TMP_DIR/t7c_simbackend_valid.nim"
import game/sim/client_sim
proc main() =
  var cur = default(ClientWorld)
  var prev = default(ClientWorld)
  var q = default(AudioQueue)
  initClientWorld(cur, 0'i32)
  let inp = packInput(0.5'f32, 0.5'f32, Radians(0.0'f32), false, false, false)
  advanceBackend(cur, prev, inp, inp, q)
  discard stateHash(cur)
  discard currentFrame(cur)
main()
EOF
expect_compile_ok "sim_backend_valid" "$TMP_DIR/t7c_simbackend_valid.nim"

# 8. Move-only GamepadHandle (=copy deleted)
cat << 'EOF' > "$TMP_DIR/t8_gamepad_copy.nim"
import game/client/gamepad
proc main() =
  var g1 = openFirstGamepad()
  var g2 = g1
  closeGamepad(g1)
  closeGamepad(g2)
main()
EOF
expect_compile_error "move_only_gamepad" "'=dup' is not available for type <GamepadHandle>" "$TMP_DIR/t8_gamepad_copy.nim"

# 8b. staticContracts negative proof: out-of-bounds cellIdx rejected at compile time
cat << 'EOF' > "$TMP_DIR/t8b_static_contract_oob.nim"
{.feature: "staticContracts".}
import game/sim/tank3d_core
proc main() =
  discard cellIdx(GridW, 0)
main()
EOF
expect_compile_error "static_contracts_cellidx" "contract violated" "$TMP_DIR/t8b_static_contract_oob.nim"

# 8c. Compiler-enforced func (.noSideEffect) positive proof on leaf sim step
cat << 'EOF' > "$TMP_DIR/t8c_func_sim_purity.nim"
{.feature: "staticContracts".}
import game/sim/tank3d_core, game/sim/client_sim
func pureStepCheck(w: var ClientWorld; q: var AudioQueue) =
  let inp = packInput(0.5'f32, 0.5'f32, Radians(0.0'f32), true, false, false)
  stepClientWorld(w, inp, inp, q, false)
proc main() =
  var w = default(ClientWorld)
  var q = default(AudioQueue)
  initClientWorld(w, 0'i32)
  pureStepCheck(w, q)
main()
EOF
expect_compile_ok "func_sim_purity" "$TMP_DIR/t8c_func_sim_purity.nim"

# 9. One-way module architecture DAG enforcement (`src/engine/` & `src/game/sim/`)
"$PYTHON_BIN" - "$REPO_NIM" << 'PY'
import re
import sys
from pathlib import Path

repo = Path(sys.argv[1])
engine_files = sorted((repo / "src" / "engine").rglob("*.nim"))
sim_files = sorted((repo / "src" / "game" / "sim").rglob("*.nim"))
if not engine_files:
    sys.exit("FAIL [arch_dag]: zero .nim files found under src/engine/")
if not sim_files:
    sys.exit("FAIL [arch_dag]: zero .nim files found under src/game/sim/")

imp_re = re.compile(r'^\s*(import|from)\b(.+?)(?:#.*)?$')
violations = []

for path in engine_files:
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = imp_re.match(line)
        if m and re.search(r'\b(game|training)/', m.group(2)):
            violations.append(f"{path.relative_to(repo)}:{lineno}: forbidden upward import in src/engine/: {line.strip()}")

for path in sim_files:
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        m = imp_re.match(line)
        if m and re.search(r'\b(engine|game/client|training)/', m.group(2)):
            violations.append(f"{path.relative_to(repo)}:{lineno}: forbidden impure import in src/game/sim/: {line.strip()}")

if violations:
    for v in violations:
        print(f"FAIL [arch_dag]: {v}", file=sys.stderr)
    sys.exit(1)
print(f"PASS [arch_dag]: one-way import DAG verified ({len(engine_files)} engine modules, {len(sim_files)} leaf sim modules)")
PY

# 10. Automated FLMM maintainability gate (Ozturk 2025: 5/5 stars, H=0%, VH=0%)
"$PYTHON_BIN" "$REPO_NIM/scripts/check_flmm.py" --repo "$REPO_NIM" --min-stars 5 --max-h-pct 0.0 --max-vh-pct 0.0

echo "ALL 18 COMPILE-TIME INVARIANT PROOFS (15 NEGATIVE + 3 POSITIVE) + ARCH DAG + 5/5 FLMM GATE PASSED!"
