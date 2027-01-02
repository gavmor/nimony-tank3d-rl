#!/usr/bin/env bash
# Wave 6 Track A isolated verification suite for:
#   - Issue #24: SHA-256 digest verification of downloaded build & toolchain inputs
#   - Issue #105: Dependency completeness, version checks & offline reuse in scripts/build_deps.sh
#   - Issue #106: Early host prerequisite preflight diagnostics in scripts/check_prereqs.sh
#
# Uses temporary directories only (never mutates $HOME/sdl3 or $HOME/deps).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERIFY="$REPO_ROOT/scripts/verify_sha256.sh"
MANIFEST="$REPO_ROOT/scripts/trusted_digests.sha256"
PREREQS="$REPO_ROOT/scripts/check_prereqs.sh"
BUILD_DEPS="$REPO_ROOT/scripts/build_deps.sh"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/tank3d-wave6-deps.XXXXXX")"
trap 'rm -rf "$TMP_ROOT"' EXIT

UNAME_S="$(uname -s)"
case "$UNAME_S" in
  Darwin) SDL3_LIB_NAME="libSDL3.dylib" ;;
  MINGW*|MSYS*|CYGWIN*) SDL3_LIB_NAME="libSDL3.dll.a" ;;
  *) SDL3_LIB_NAME="libSDL3.so" ;;
esac

PASS_COUNT=0
FAIL_COUNT=0

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  echo "  [PASS] $1"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  echo "  [FAIL] $1" >&2
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if printf '%s' "$haystack" | grep -Fq -- "$needle"; then
    return 0
  fi
  echo "    expected substring: $needle" >&2
  echo "    actual output:" >&2
  printf '%s\n' "$haystack" | sed 's/^/      /' >&2
  fail "$label"
  return 1
}

assert_not_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if ! printf '%s' "$haystack" | grep -Fq -- "$needle"; then
    return 0
  fi
  echo "    unexpected substring: $needle" >&2
  echo "    actual output:" >&2
  printf '%s\n' "$haystack" | sed 's/^/      /' >&2
  fail "$label"
  return 1
}

# Build a restricted PATH directory containing symlinks to host tools EXCEPT those listed in "$@"
make_restricted_bin() {
  local dir="$1"
  shift
  local hide_list=" $* "
  mkdir -p "$dir"
  local tools=(
    sh bash env awk sed grep tr cat rm mv cp mkdir dirname basename uname nproc sysctl
    ls head tail wc touch chmod test
    sha256sum shasum openssl
    curl tar ar cmake ninja gcc g++ clang clang++ cc c++ pkg-config python3
    glslc glslangValidator
  )
  local t src
  for t in "${tools[@]}"; do
    case "$hide_list" in
      *" $t "*) continue ;;
    esac
    if src="$(command -v "$t" 2>/dev/null)"; then
      ln -sf "$src" "$dir/$t"
    fi
  done
}

# Populate a complete, pinned offline prefix in $1/{sdl3,deps}
make_complete_prefix() {
  local root="$1"
  local sdl="$root/sdl3"
  local deps="$root/deps"
  mkdir -p \
    "$sdl/lib" "$sdl/include/SDL3" \
    "$deps/imgui/src/backends" \
    "$deps/miniaudio" \
    "$deps/cgltf" \
    "$deps/include/enet" \
    "$deps/lib"

  printf 'fake-sdl3-lib\n' > "$sdl/lib/$SDL3_LIB_NAME"
  printf '/* SDL.h */\n' > "$sdl/include/SDL3/SDL.h"
  cat > "$sdl/include/SDL3/SDL_version.h" <<'EOF'
#define SDL_MAJOR_VERSION   3
#define SDL_MINOR_VERSION   4
#define SDL_MICRO_VERSION   22
EOF

  cat > "$deps/imgui/src/imgui.h" <<'EOF'
#define IMGUI_VERSION       "1.93.1"
#define IMGUI_VERSION_NUM   19310
EOF
  printf '// imgui.cpp\n' > "$deps/imgui/src/imgui.cpp"
  printf '// imgui_impl_sdl3.cpp\n' > "$deps/imgui/src/backends/imgui_impl_sdl3.cpp"
  printf '// imgui_impl_sdlgpu3.cpp\n' > "$deps/imgui/src/backends/imgui_impl_sdlgpu3.cpp"

  cat > "$deps/miniaudio/miniaudio.h" <<'EOF'
#define MA_VERSION_MAJOR    0
#define MA_VERSION_MINOR    11
#define MA_VERSION_REVISION 26
#define MA_VERSION_STRING   MA_XSTRINGIFY(MA_VERSION_MAJOR) "." MA_XSTRINGIFY(MA_VERSION_MINOR) "." MA_XSTRINGIFY(MA_VERSION_REVISION)
EOF

  cat > "$deps/cgltf/cgltf.h" <<'EOF'
/**
 * cgltf - a single-file glTF 2.0 parser written in C99.
 *
 * Version: 1.15
 */
EOF
  printf '1.15\n' > "$deps/cgltf/.pin-version"

  cat > "$deps/include/enet/enet.h" <<'EOF'
#define ENET_VERSION_MAJOR 1
#define ENET_VERSION_MINOR 3
#define ENET_VERSION_PATCH 18
EOF

  printf '!<arch>\n' > "$deps/lib/libimgui_sdl3.a"
  printf '!<arch>\n' > "$deps/lib/libminiaudio_tank.a"
  printf '!<arch>\n' > "$deps/lib/libgltf_tank.a"
  printf '!<arch>\n' > "$deps/lib/libenet.a"
}

# Create a stub curl that records invocations to $CURL_LOG and either fails (rc=99) or writes $STUB_CURL_PAYLOAD
make_stub_curl() {
  local dir="$1"
  mkdir -p "$dir"
  rm -f "$dir/curl"
  cat > "$dir/curl" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
out=""
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -*) shift ;;
    *)  url="$1"; shift ;;
  esac
done
if [ -n "${CURL_LOG:-}" ]; then
  printf '%s\n' "$url" >> "$CURL_LOG"
fi
if [ -n "${STUB_CURL_PAYLOAD:-}" ] && [ -n "$out" ]; then
  cp "$STUB_CURL_PAYLOAD" "$out"
  exit 0
fi
echo "STUB_CURL_BLOCKED: $url" >&2
exit 99
EOF
  chmod +x "$dir/curl"
}

echo "=== [1/3] Issue #24: Trusted SHA-256 Digest Verification ==="

# T24.1: All 8 pinned artifacts present in trusted_digests.sha256
EXPECTED_ARTIFACTS=(
  "SDL3-3.4.22.tar.gz"
  "imgui-v1.93.1.tar.gz"
  "miniaudio-0.11.26.h"
  "cgltf-v1.15.h"
  "enet-1.3.18.tar.gz"
  "nimony-6.0.0-a02d1c5c4-linux_amd64.tar.xz"
  "nimony-6.0.0-a02d1c5c4-macos_arm64.tar.xz"
  "nimony-6.0.0-a02d1c5c4-windows_amd64.zip"
)
all_ok=1
for art in "${EXPECTED_ARTIFACTS[@]}"; do
  if ! digest="$("$VERIFY" --lookup "$art" 2>&1)"; then
    echo "    missing/invalid digest for $art: $digest" >&2
    all_ok=0
  fi
done
if [ "$all_ok" -eq 1 ]; then
  pass "T24.1 all 8 dependency & Nimony digests present and well-formed in scripts/trusted_digests.sha256"
else
  fail "T24.1 manifest lookup failed"
fi

# T24.2: Matching file passes across every available hash backend (sha256sum, shasum, openssl)
T24_DIR="$TMP_ROOT/t24"
mkdir -p "$T24_DIR"
printf 'nimony-tank3d-rl-verified-fixture\n' > "$T24_DIR/fixture.bin"
FIXTURE_SHA="$(sha256sum "$T24_DIR/fixture.bin" 2>/dev/null | awk '{print $1}' || openssl dgst -sha256 "$T24_DIR/fixture.bin" | awk '{print $NF}')"
printf '%s  fixture.bin\n' "$FIXTURE_SHA" > "$T24_DIR/test.sha256"

backend_tested=0
backend_ok=1
for tool in sha256sum shasum openssl; do
  if command -v "$tool" >/dev/null 2>&1; then
    backend_tested=$((backend_tested + 1))
    if ! SHA256_TOOL="$tool" "$VERIFY" --manifest "$T24_DIR/test.sha256" fixture.bin "$T24_DIR/fixture.bin" >/dev/null; then
      echo "    backend $tool failed on matching file" >&2
      backend_ok=0
    fi
  fi
done
if [ "$backend_tested" -ge 1 ] && [ "$backend_ok" -eq 1 ]; then
  pass "T24.2 matching file verified across $backend_tested available SHA-256 backend(s)"
else
  fail "T24.2 matching file verification failed"
fi

# T24.3: Corrupted representative dependency input rejected and deleted with --rm-on-fail
printf 'CORRUPTED-SDL3-ARCHIVE\n' > "$T24_DIR/bad-sdl3.tar.gz"
set +e
OUT_BAD_DEP="$("$VERIFY" --rm-on-fail "SDL3-3.4.22.tar.gz" "$T24_DIR/bad-sdl3.tar.gz" 2>&1)"
RC_BAD_DEP=$?
set -e
if [ "$RC_BAD_DEP" -ne 0 ] && [ ! -e "$T24_DIR/bad-sdl3.tar.gz" ]; then
  assert_contains "$OUT_BAD_DEP" "SHA-256 digest mismatch" "T24.3 corrupted dependency mismatch message" && \
  assert_contains "$OUT_BAD_DEP" "60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427" "T24.3 expected SDL3 digest shown" && \
  pass "T24.3 corrupted SDL3-3.4.22.tar.gz rejected (rc=$RC_BAD_DEP) and untrusted file deleted"
else
  fail "T24.3 corrupted SDL3 archive was not rejected/deleted (rc=$RC_BAD_DEP)"
fi

# T24.4: Corrupted representative Nimony toolchain archives rejected before extraction
nim_ok=1
for nim_art in \
  "nimony-6.0.0-a02d1c5c4-linux_amd64.tar.xz" \
  "nimony-6.0.0-a02d1c5c4-macos_arm64.tar.xz" \
  "nimony-6.0.0-a02d1c5c4-windows_amd64.zip"; do
  bad_file="$T24_DIR/bad-$nim_art"
  printf 'CORRUPTED-NIMONY-TOOLCHAIN\n' > "$bad_file"
  set +e
  out_nim="$("$VERIFY" --rm-on-fail "$nim_art" "$bad_file" 2>&1)"
  rc_nim=$?
  set -e
  if [ "$rc_nim" -eq 0 ] || [ -e "$bad_file" ] || ! printf '%s' "$out_nim" | grep -Fq "SHA-256 digest mismatch"; then
    echo "    failed for $nim_art (rc=$rc_nim)" >&2
    nim_ok=0
  fi
done
if [ "$nim_ok" -eq 1 ]; then
  pass "T24.4 corrupted Nimony archives (linux_amd64, macos_arm64, windows_amd64) rejected and deleted before extraction"
else
  fail "T24.4 Nimony archive mismatch rejection failed"
fi

# T24.5: End-to-end build_deps.sh rejects tampered download before installing header
T24_E2E="$TMP_ROOT/t24_e2e"
make_complete_prefix "$T24_E2E"
rm -f "$T24_E2E/deps/miniaudio/miniaudio.h"
printf '/* TAMPERED MINIAUDIO */\n' > "$T24_E2E/tampered.h"
STUB_BIN="$TMP_ROOT/stub_curl_bin"
make_stub_curl "$STUB_BIN"
set +e
OUT_T24_E2E="$(
  PATH="$STUB_BIN:$PATH" \
  STUB_CURL_PAYLOAD="$T24_E2E/tampered.h" \
  SDL3_PREFIX="$T24_E2E/sdl3" \
  DEPS_DIR="$T24_E2E/deps" \
  WORK_DIR="$T24_E2E/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_T24_E2E=$?
set -e
if [ "$RC_T24_E2E" -ne 0 ] && [ ! -e "$T24_E2E/deps/miniaudio/miniaudio.h" ]; then
  assert_contains "$OUT_T24_E2E" "SHA-256 digest mismatch" "T24.5 e2e mismatch diagnostic" && \
  assert_contains "$OUT_T24_E2E" "miniaudio-0.11.26.h" "T24.5 e2e artifact named" && \
  pass "T24.5 build_deps.sh rejects tampered miniaudio-0.11.26.h before install/compile"
else
  fail "T24.5 build_deps.sh failed to reject tampered download (rc=$RC_T24_E2E)"
fi

echo "=== [2/3] Issue #105: Completeness, Version Checks & Offline Reuse ==="

# T105.1: Complete pinned offline prefix reuses with 0 curl invocations
T105_OK="$TMP_ROOT/t105_ok"
make_complete_prefix "$T105_OK"
CURL_LOG_OK="$T105_OK/curl.log"
: > "$CURL_LOG_OK"
set +e
OUT_105_OK="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_OK" \
  SDL3_PREFIX="$T105_OK/sdl3" \
  DEPS_DIR="$T105_OK/deps" \
  WORK_DIR="$T105_OK/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_OK=$?
set -e
CURL_CALLS_OK="$(wc -l < "$CURL_LOG_OK" | tr -d ' ')"
if [ "$RC_105_OK" -eq 0 ] && [ "$CURL_CALLS_OK" -eq 0 ]; then
  assert_contains "$OUT_105_OK" "SDL3 3.4.22 already present" "T105.1 SDL3 reused" && \
  assert_contains "$OUT_105_OK" "Dear ImGui v1.93.1" "T105.1 ImGui reused" && \
  assert_contains "$OUT_105_OK" "miniaudio 0.11.26" "T105.1 miniaudio reused" && \
  assert_contains "$OUT_105_OK" "cgltf v1.15" "T105.1 cgltf reused" && \
  pass "T105.1 complete pinned offline prefix reused cleanly with 0 curl invocations"
else
  echo "$OUT_105_OK" >&2
  fail "T105.1 offline reuse failed (rc=$RC_105_OK, curl_calls=$CURL_CALLS_OK)"
fi

# T105.2: SDL3 partial state A (header present, library absent) triggers rebuild
T105_A="$TMP_ROOT/t105_sdl_no_lib"
make_complete_prefix "$T105_A"
rm -f "$T105_A/sdl3/lib/$SDL3_LIB_NAME"
CURL_LOG_A="$T105_A/curl.log"
: > "$CURL_LOG_A"
set +e
OUT_105_A="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_A" \
  SDL3_PREFIX="$T105_A/sdl3" \
  DEPS_DIR="$T105_A/deps" \
  WORK_DIR="$T105_A/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_A=$?
set -e
if [ "$RC_105_A" -ne 0 ] && grep -Fq "SDL3-3.4.22.tar.gz" "$CURL_LOG_A"; then
  assert_not_contains "$OUT_105_A" "SDL3 3.4.22 already present" "T105.2 must not say already present" && \
  assert_contains "$OUT_105_A" "SDL3 3.4.22 incomplete/missing" "T105.2 diagnostic names SDL3" && \
  pass "T105.2 SDL3 partial state A (header only, no lib) triggers rebuild"
else
  fail "T105.2 SDL3 partial state A did not trigger rebuild (rc=$RC_105_A)"
fi

# T105.3: SDL3 partial state B (library present, SDL.h absent) triggers rebuild
T105_B="$TMP_ROOT/t105_sdl_no_hdr"
make_complete_prefix "$T105_B"
rm -f "$T105_B/sdl3/include/SDL3/SDL.h"
CURL_LOG_B="$T105_B/curl.log"
: > "$CURL_LOG_B"
set +e
OUT_105_B="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_B" \
  SDL3_PREFIX="$T105_B/sdl3" \
  DEPS_DIR="$T105_B/deps" \
  WORK_DIR="$T105_B/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_B=$?
set -e
if [ "$RC_105_B" -ne 0 ] && grep -Fq "SDL3-3.4.22.tar.gz" "$CURL_LOG_B"; then
  assert_not_contains "$OUT_105_B" "SDL3 3.4.22 already present" "T105.3 must not say already present" && \
  assert_contains "$OUT_105_B" "SDL3 3.4.22 incomplete/missing" "T105.3 diagnostic names SDL3" && \
  pass "T105.3 SDL3 partial state B (lib only, no header) triggers rebuild"
else
  fail "T105.3 SDL3 partial state B did not trigger rebuild (rc=$RC_105_B)"
fi

# T105.4: SDL3 wrong version (3.2.0 vs 3.4.22) triggers rebuild
T105_SDLV="$TMP_ROOT/t105_sdl_wrong_ver"
make_complete_prefix "$T105_SDLV"
cat > "$T105_SDLV/sdl3/include/SDL3/SDL_version.h" <<'EOF'
#define SDL_MAJOR_VERSION   3
#define SDL_MINOR_VERSION   2
#define SDL_MICRO_VERSION   0
EOF
CURL_LOG_SDLV="$T105_SDLV/curl.log"
: > "$CURL_LOG_SDLV"
set +e
OUT_105_SDLV="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_SDLV" \
  SDL3_PREFIX="$T105_SDLV/sdl3" \
  DEPS_DIR="$T105_SDLV/deps" \
  WORK_DIR="$T105_SDLV/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_SDLV=$?
set -e
if [ "$RC_105_SDLV" -ne 0 ] && grep -Fq "SDL3-3.4.22.tar.gz" "$CURL_LOG_SDLV"; then
  assert_contains "$OUT_105_SDLV" "SDL3 version mismatch" "T105.4 diagnostic names SDL3" && \
  assert_contains "$OUT_105_SDLV" "3.2.0" "T105.4 reports found version" && \
  assert_contains "$OUT_105_SDLV" "3.4.22" "T105.4 reports expected version" && \
  pass "T105.4 SDL3 wrong version (3.2.0 vs 3.4.22) detected and triggers rebuild"
else
  fail "T105.4 SDL3 wrong version not detected (rc=$RC_105_SDLV)"
fi

# T105.5: Wrong-version Dear ImGui (1.89.0 vs 1.93.1) detected
T105_IMGUI="$TMP_ROOT/t105_imgui_wrong"
make_complete_prefix "$T105_IMGUI"
printf '#define IMGUI_VERSION "1.89.0"\n' > "$T105_IMGUI/deps/imgui/src/imgui.h"
CURL_LOG_IMGUI="$T105_IMGUI/curl.log"
: > "$CURL_LOG_IMGUI"
set +e
OUT_105_IMGUI="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_IMGUI" \
  SDL3_PREFIX="$T105_IMGUI/sdl3" \
  DEPS_DIR="$T105_IMGUI/deps" \
  WORK_DIR="$T105_IMGUI/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_IMGUI=$?
set -e
if [ "$RC_105_IMGUI" -ne 0 ] && grep -Fq "v1.93.1.tar.gz" "$CURL_LOG_IMGUI"; then
  assert_contains "$OUT_105_IMGUI" "Dear ImGui version mismatch" "T105.5 diagnostic names ImGui" && \
  assert_contains "$OUT_105_IMGUI" "1.89.0" "T105.5 reports found ImGui version" && \
  assert_contains "$OUT_105_IMGUI" "1.93.1" "T105.5 reports expected ImGui version" && \
  pass "T105.5 wrong-version Dear ImGui (1.89.0 vs 1.93.1) detected and triggers re-fetch"
else
  fail "T105.5 wrong-version ImGui not detected (rc=$RC_105_IMGUI)"
fi

# T105.6: Wrong-version miniaudio (0.11.0 vs 0.11.26) detected
T105_MA="$TMP_ROOT/t105_ma_wrong"
make_complete_prefix "$T105_MA"
cat > "$T105_MA/deps/miniaudio/miniaudio.h" <<'EOF'
#define MA_VERSION_MAJOR    0
#define MA_VERSION_MINOR    11
#define MA_VERSION_REVISION 0
EOF
CURL_LOG_MA="$T105_MA/curl.log"
: > "$CURL_LOG_MA"
set +e
OUT_105_MA="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_MA" \
  SDL3_PREFIX="$T105_MA/sdl3" \
  DEPS_DIR="$T105_MA/deps" \
  WORK_DIR="$T105_MA/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_MA=$?
set -e
if [ "$RC_105_MA" -ne 0 ] && grep -Fq "0.11.26/miniaudio.h" "$CURL_LOG_MA"; then
  assert_contains "$OUT_105_MA" "miniaudio version mismatch" "T105.6 diagnostic names miniaudio" && \
  assert_contains "$OUT_105_MA" "0.11.0" "T105.6 reports found miniaudio version" && \
  assert_contains "$OUT_105_MA" "0.11.26" "T105.6 reports expected miniaudio version" && \
  pass "T105.6 wrong-version miniaudio (0.11.0 vs 0.11.26) detected and triggers re-fetch"
else
  fail "T105.6 wrong-version miniaudio not detected (rc=$RC_105_MA)"
fi

# T105.7: Unidentifiable cgltf (missing .pin-version and non-matching digest) detected
T105_CGLTF_U="$TMP_ROOT/t105_cgltf_unid"
make_complete_prefix "$T105_CGLTF_U"
rm -f "$T105_CGLTF_U/deps/cgltf/.pin-version"
printf '/* unidentifiable cgltf header without version */\n' > "$T105_CGLTF_U/deps/cgltf/cgltf.h"
CURL_LOG_CGU="$T105_CGLTF_U/curl.log"
: > "$CURL_LOG_CGU"
set +e
OUT_105_CGU="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_CGU" \
  SDL3_PREFIX="$T105_CGLTF_U/sdl3" \
  DEPS_DIR="$T105_CGLTF_U/deps" \
  WORK_DIR="$T105_CGLTF_U/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_CGU=$?
set -e
if [ "$RC_105_CGU" -ne 0 ] && grep -Fq "v1.15/cgltf.h" "$CURL_LOG_CGU"; then
  assert_contains "$OUT_105_CGU" "cgltf identity unverified" "T105.7 diagnostic names cgltf" && \
  assert_contains "$OUT_105_CGU" "1.15" "T105.7 reports expected cgltf version" && \
  pass "T105.7 unidentifiable cgltf (no .pin-version, unverified header) detected and triggers re-fetch"
else
  fail "T105.7 unidentifiable cgltf not detected (rc=$RC_105_CGU)"
fi

# T105.8: Wrong-version cgltf (.pin-version 1.13 vs 1.15) detected
T105_CGLTF_W="$TMP_ROOT/t105_cgltf_wrong"
make_complete_prefix "$T105_CGLTF_W"
printf '1.13\n' > "$T105_CGLTF_W/deps/cgltf/.pin-version"
printf '/* Version: 1.13 */\n' > "$T105_CGLTF_W/deps/cgltf/cgltf.h"
CURL_LOG_CGW="$T105_CGLTF_W/curl.log"
: > "$CURL_LOG_CGW"
set +e
OUT_105_CGW="$(
  PATH="$STUB_BIN:$PATH" \
  CURL_LOG="$CURL_LOG_CGW" \
  SDL3_PREFIX="$T105_CGLTF_W/sdl3" \
  DEPS_DIR="$T105_CGLTF_W/deps" \
  WORK_DIR="$T105_CGLTF_W/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_105_CGW=$?
set -e
if [ "$RC_105_CGW" -ne 0 ] && grep -Fq "v1.15/cgltf.h" "$CURL_LOG_CGW"; then
  assert_contains "$OUT_105_CGW" "cgltf version mismatch" "T105.8 diagnostic names cgltf" && \
  assert_contains "$OUT_105_CGW" "1.13" "T105.8 reports found cgltf version" && \
  assert_contains "$OUT_105_CGW" "1.15" "T105.8 reports expected cgltf version" && \
  pass "T105.8 wrong-version cgltf (1.13 vs 1.15) detected and triggers re-fetch"
else
  fail "T105.8 wrong-version cgltf not detected (rc=$RC_105_CGW)"
fi

echo "=== [3/3] Issue #106: Early Host Prerequisite Preflight Checks ==="

# T106.1: Missing cmake causes build_deps.sh to fail BEFORE mkdir or curl
BIN_NO_CMAKE="$TMP_ROOT/bin_no_cmake"
make_restricted_bin "$BIN_NO_CMAKE" cmake
make_stub_curl "$BIN_NO_CMAKE"
T106_EARLY="$TMP_ROOT/t106_early"
CURL_LOG_106="$TMP_ROOT/t106_curl.log"
: > "$CURL_LOG_106"
set +e
OUT_106_CMAKE="$(
  PATH="$BIN_NO_CMAKE" \
  CURL_LOG="$CURL_LOG_106" \
  SDL3_PREFIX="$T106_EARLY/sdl3" \
  DEPS_DIR="$T106_EARLY/deps" \
  WORK_DIR="$T106_EARLY/work" \
  "$BUILD_DEPS" 2>&1
)"
RC_106_CMAKE=$?
set -e
CURL_CALLS_106="$(wc -l < "$CURL_LOG_106" | tr -d ' ')"
if [ "$RC_106_CMAKE" -ne 0 ] && [ ! -e "$T106_EARLY" ] && [ "$CURL_CALLS_106" -eq 0 ]; then
  assert_contains "$OUT_106_CMAKE" "cmake" "T106.1 names missing cmake" && \
  assert_contains "$OUT_106_CMAKE" "does NOT install system" "T106.1 clarifies system packages not installed" && \
  pass "T106.1 missing cmake exits non-zero before creating directories or calling curl"
else
  fail "T106.1 early cmake preflight failed (rc=$RC_106_CMAKE, dir_exists=$([ -e "$T106_EARLY" ] && echo yes || echo no), curl=$CURL_CALLS_106)"
fi

# T106.2: Missing curl & ninja reported by check_prereqs.sh deps
BIN_NO_CURL_NINJA="$TMP_ROOT/bin_no_curl_ninja"
make_restricted_bin "$BIN_NO_CURL_NINJA" curl ninja
set +e
OUT_106_CN="$(PATH="$BIN_NO_CURL_NINJA" "$PREREQS" deps 2>&1)"
RC_106_CN=$?
set -e
if [ "$RC_106_CN" -ne 0 ]; then
  assert_contains "$OUT_106_CN" "curl" "T106.2 names curl" && \
  assert_contains "$OUT_106_CN" "ninja" "T106.2 names ninja" && \
  pass "T106.2 missing curl and ninja reported with install hint"
else
  fail "T106.2 check_prereqs deps did not fail when curl/ninja missing"
fi

# T106.3: Missing glslc & glslangValidator reported by check_prereqs.sh shaders
BIN_NO_SHADERS="$TMP_ROOT/bin_no_shaders"
make_restricted_bin "$BIN_NO_SHADERS" glslc glslangValidator
set +e
OUT_106_SH="$(PATH="$BIN_NO_SHADERS" "$PREREQS" shaders 2>&1)"
RC_106_SH=$?
set -e
if [ "$RC_106_SH" -ne 0 ]; then
  assert_contains "$OUT_106_SH" "glslangValidator" "T106.3 names glslangValidator" && \
  assert_contains "$OUT_106_SH" "glslc" "T106.3 names glslc" && \
  pass "T106.3 missing shader compiler reported with OS install hint"
else
  fail "T106.3 check_prereqs shaders did not fail"
fi

# T106.4: Missing ENet dev files reported by check_prereqs.sh enet
EMPTY_DIR="$TMP_ROOT/empty"
mkdir -p "$EMPTY_DIR"
set +e
OUT_106_ENET="$(
  PREREQ_NO_DEFAULT_PATHS=1 \
  PKG_CONFIG_LIBDIR="$EMPTY_DIR" \
  CPATH="$EMPTY_DIR" \
  LIBRARY_PATH="$EMPTY_DIR" \
  DEPS_DIR="$EMPTY_DIR" \
  DEPS_LIB="$EMPTY_DIR" \
  "$PREREQS" enet 2>&1
)"
RC_106_ENET=$?
set -e
if [ "$RC_106_ENET" -ne 0 ]; then
  assert_contains "$OUT_106_ENET" "ENet" "T106.4 names ENet" && \
  assert_contains "$OUT_106_ENET" "enet/enet.h" "T106.4 names enet/enet.h" && \
  pass "T106.4 missing ENet header/library reported with OS install hint"
else
  fail "T106.4 check_prereqs enet did not fail"
fi

# T106.5: Missing OpenBLAS reported by check_prereqs.sh openblas
set +e
OUT_106_BLAS="$(
  PREREQ_NO_DEFAULT_PATHS=1 \
  PKG_CONFIG_LIBDIR="$EMPTY_DIR" \
  LIBRARY_PATH="$EMPTY_DIR" \
  OPENBLAS_PREFIX="$EMPTY_DIR" \
  "$PREREQS" openblas 2>&1
)"
RC_106_BLAS=$?
set -e
if [ "$RC_106_BLAS" -ne 0 ]; then
  assert_contains "$OUT_106_BLAS" "OpenBLAS" "T106.5 names OpenBLAS" && \
  assert_contains "$OUT_106_BLAS" "ppo-native" "T106.5 notes ppo-native works without OpenBLAS" && \
  pass "T106.5 missing OpenBLAS reported with OS install hint and ppo-native note"
else
  fail "T106.5 check_prereqs openblas did not fail"
fi

# T106.6: Missing python3 reported by check_prereqs.sh python
BIN_NO_PY="$TMP_ROOT/bin_no_py"
make_restricted_bin "$BIN_NO_PY" python3
set +e
OUT_106_PY="$(PATH="$BIN_NO_PY" "$PREREQS" python 2>&1)"
RC_106_PY=$?
set -e
if [ "$RC_106_PY" -ne 0 ]; then
  assert_contains "$OUT_106_PY" "python3" "T106.6 names python3" && \
  pass "T106.6 missing python3 reported with OS install hint"
else
  fail "T106.6 check_prereqs python did not fail"
fi

# T106.7: Per-OS install hints match ci-release.yml for Ubuntu/Debian, macOS Homebrew, and MSYS2 UCRT64
set +e
HINT_LINUX="$(CHECK_PREREQS_OS=Linux PATH="$BIN_NO_SHADERS" "$PREREQS" shaders 2>&1)"
HINT_MACOS="$(CHECK_PREREQS_OS=Darwin PATH="$BIN_NO_SHADERS" "$PREREQS" shaders 2>&1)"
HINT_MSYS2="$(CHECK_PREREQS_OS=MINGW64_NT-10.0 PATH="$BIN_NO_SHADERS" "$PREREQS" shaders 2>&1)"
set -e
assert_contains "$HINT_LINUX" "apt-get install -y glslang-tools" "T106.7 Linux apt hint" && \
assert_contains "$HINT_MACOS" "brew install glslang spirv-cross" "T106.7 macOS brew hint" && \
assert_contains "$HINT_MSYS2" "pacman -S --needed mingw-w64-ucrt-x86_64-glslang" "T106.7 MSYS2 pacman hint" && \
pass "T106.7 per-OS install hints verified for Ubuntu/Debian (apt-get), macOS (brew), and MSYS2 UCRT64 (pacman)"

# T106.8: Positive host check passes with installed CI packages
if "$PREREQS" deps shaders enet openblas python; then
  pass "T106.8 host preflight passes for deps, shaders, enet, openblas, and python"
else
  fail "T106.8 host preflight failed unexpectedly"
fi

echo "=== Summary: $PASS_COUNT passed, $FAIL_COUNT failed ==="
[ "$FAIL_COUNT" -eq 0 ]
