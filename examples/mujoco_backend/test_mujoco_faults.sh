#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XML_PATH="$SCRIPT_DIR/tank_terrain.xml"

if ! command -v nimony >/dev/null 2>&1; then
  if [[ -x "/home/antigravity/nimony/bin/nimony" ]]; then
    export PATH="/home/antigravity/nimony/bin:$PATH"
  else
    echo "ERROR: nimony compiler not found on PATH" >&2
    exit 1
  fi
fi

if [[ -z "${MUJOCO_ROOT:-}" ]]; then
  if [[ -f "$SCRIPT_DIR/mujoco-4.2.0/include/mujoco/mujoco.h" ]]; then
    MUJOCO_ROOT="$SCRIPT_DIR/mujoco-4.2.0"
  elif [[ -f "/home/antigravity/nimony-stress-tests/2_mujoco/mujoco-4.2.0/include/mujoco/mujoco.h" ]]; then
    MUJOCO_ROOT="/home/antigravity/nimony-stress-tests/2_mujoco/mujoco-4.2.0"
  else
    echo "ERROR: MuJoCo 4.2.0 SDK not found. Set MUJOCO_ROOT or unpack mujoco-4.2.0 in $SCRIPT_DIR" >&2
    exit 1
  fi
fi

if [[ ! -f "$MUJOCO_ROOT/include/mujoco/mujoco.h" ]]; then
  echo "ERROR: MUJOCO_ROOT=$MUJOCO_ROOT missing include/mujoco/mujoco.h" >&2
  exit 1
fi

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

BIN="$TMPDIR/bench_mujoco"
echo "[build] Compiling bench_mujoco.nim against MUJOCO_ROOT=$MUJOCO_ROOT"
nimony c --opt:speed --cpuPreset:x86-64-v3 \
  -d:mujocoRoot:"$MUJOCO_ROOT" \
  --nimcache:"$TMPDIR/nimcache" \
  -o:"$BIN" \
  "$SCRIPT_DIR/bench_mujoco.nim"

PASS_COUNT=0
FAIL_COUNT=0

expect_pass() {
  local name="$1"
  shift
  local out_file="$TMPDIR/out_${PASS_COUNT}_${FAIL_COUNT}.log"
  if "$@" >"$out_file" 2>&1; then
    echo "PASS [$name]: exited 0"
    PASS_COUNT=$((PASS_COUNT + 1))
  else
    local rc=$?
    echo "FAIL [$name]: expected exit 0, got $rc" >&2
    cat "$out_file" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
    return 1
  fi
  LAST_OUT="$out_file"
}

expect_fail() {
  local name="$1"
  shift
  local out_file="$TMPDIR/out_${PASS_COUNT}_${FAIL_COUNT}.log"
  if "$@" >"$out_file" 2>&1; then
    echo "FAIL [$name]: expected non-zero exit, got 0" >&2
    cat "$out_file" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
    return 1
  else
    local rc=$?
    echo "PASS [$name]: exited non-zero ($rc)"
    PASS_COUNT=$((PASS_COUNT + 1))
  fi
  LAST_OUT="$out_file"
}

assert_grep() {
  local label="$1"
  local pattern="$2"
  local file="$3"
  if ! grep -Fq "$pattern" "$file"; then
    echo "FAIL [$label]: missing expected output substring: $pattern" >&2
    cat "$file" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
    exit 1
  fi
}

assert_not_grep() {
  local label="$1"
  local pattern="$2"
  local file="$3"
  if grep -Fq "$pattern" "$file"; then
    echo "FAIL [$label]: unexpected output substring found: $pattern" >&2
    cat "$file" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
    exit 1
  fi
}

# 1. Full baseline verification + benchmark on checked-in scene (#27, #35, #46)
expect_pass "baseline-full" "$BIN" --xml:"$XML_PATH"
assert_grep "baseline-full" "active-contact constant-control, horizon=8 steps, tol=0.0" "$LAST_OUT"
assert_grep "baseline-full" "active-contact variable-control, horizon=24 steps, tol=0.0" "$LAST_OUT"
assert_grep "baseline-full" "mjSTATE_INTEGRATION + hf    : dqpos=0.0 dqvel=0.0 dinteg=0.0 dhfield=0.0 [PASS]" "$LAST_OUT"
assert_grep "baseline-full" "SUMMARY: rutting=PASS rollback=PASS parallel=PASS => OVERALL PASS" "$LAST_OUT"
cat "$LAST_OUT"

# 2. Scene XML load failure exits non-zero (#27)
expect_fail "missing-xml" "$BIN" --xml:"$TMPDIR/nonexistent_scene.xml"
assert_grep "missing-xml" "ERROR loading XML" "$LAST_OUT"

# 3. Missing chassis body rejected before indexing/stepping (#46)
BAD_CHASSIS_XML="$TMPDIR/bad_chassis.xml"
sed 's/name="chassis"/name="chassis_renamed"/' "$XML_PATH" > "$BAD_CHASSIS_XML"
expect_fail "missing-chassis-body" "$BIN" --xml:"$BAD_CHASSIS_XML"
assert_grep "missing-chassis-body" "required body 'chassis' not found" "$LAST_OUT"
assert_not_grep "missing-chassis-body" "Live Soil-Rutting Verification" "$LAST_OUT"

# 4. Missing wheel body rejected before indexing/stepping (#46)
BAD_WHEEL_XML="$TMPDIR/bad_wheel.xml"
sed 's/name="wheel_rl"/name="wheel_rl_missing"/' "$XML_PATH" > "$BAD_WHEEL_XML"
expect_fail "missing-wheel-body" "$BIN" --xml:"$BAD_WHEEL_XML"
assert_grep "missing-wheel-body" "required body 'wheel_rl' not found" "$LAST_OUT"
assert_not_grep "missing-wheel-body" "Live Soil-Rutting Verification" "$LAST_OUT"

# 5. Velocity-only rollback mismatch caught while qpos == 0.0 (#35 + #27)
expect_fail "fault-velocity-only" "$BIN" --xml:"$XML_PATH" --skip-bench --fault-vel
assert_grep "fault-velocity-only" "dqpos=0.0 dqvel=0.00099999" "$LAST_OUT"
assert_grep "fault-velocity-only" "SUMMARY: rutting=PASS rollback=FAIL parallel=PASS => OVERALL FAIL" "$LAST_OUT"

# 6. IEEE-754 NaN caught in both mjtNum state and float32 heightfield (#35 + #27)
expect_fail "fault-nan" "$BIN" --xml:"$XML_PATH" --skip-bench --fault-nan
assert_grep "fault-nan" "dqpos=NON-FINITE(1)" "$LAST_OUT"
assert_grep "fault-nan" "dhfield=NON-FINITE(1)" "$LAST_OUT"
assert_grep "fault-nan" "SUMMARY: rutting=PASS rollback=FAIL parallel=PASS => OVERALL FAIL" "$LAST_OUT"

# 7. Live soil-rutting invariant failure exits non-zero (#27)
expect_fail "fault-rutting" "$BIN" --xml:"$XML_PATH" --skip-bench --fault-rut
assert_grep "fault-rutting" "FAIL [rutting]:" "$LAST_OUT"
assert_grep "fault-rutting" "SUMMARY: rutting=FAIL rollback=PASS parallel=PASS => OVERALL FAIL" "$LAST_OUT"

# 8. Parallel integrity invariant failure exits non-zero (#27)
expect_fail "fault-parallel" "$BIN" --xml:"$XML_PATH" --skip-bench --fault-parallel
assert_grep "fault-parallel" "FAIL [parallel]:" "$LAST_OUT"
assert_grep "fault-parallel" "SUMMARY: rutting=PASS rollback=PASS parallel=FAIL => OVERALL FAIL" "$LAST_OUT"

echo ""
echo "ALL MUJOCO VERIFICATION & FAULT-INJECTION CHECKS PASSED ($PASS_COUNT passed, $FAIL_COUNT failed)"
