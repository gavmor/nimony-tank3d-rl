#!/usr/bin/env bash
# Wave 6 Track B regression suite for #108 (portable Makefile/artifacts) and
# #109 (aligned Makefile dependency discovery with scripts/build_deps.sh).
# Runs isolated `make -n` checks using temp $HOME and fake pkg-config shims
# (never mutates the user's real $HOME/sdl3 or $HOME/deps), verifies Python
# platform library selection in tank3d_env.py, and executes live Linux builds
# (`make lib test-vec-env client`).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PASS_COUNT=0
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tank3d-wave6-mk-XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  echo "PASS [$PASS_COUNT]: $1"
}

fail() {
  echo "FAIL: $1" >&2
  exit 1
}

assert_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if ! grep -Fq -- "$needle" <<< "$haystack"; then
    echo "--- Expected substring not found ($label) ---" >&2
    echo "Needle: $needle" >&2
    echo "Output:" >&2
    echo "$haystack" >&2
    exit 1
  fi
}

assert_not_contains() {
  local haystack="$1"
  local needle="$2"
  local label="$3"
  if grep -Fq -- "$needle" <<< "$haystack"; then
    echo "--- Unexpected substring found ($label) ---" >&2
    echo "Forbidden: $needle" >&2
    echo "Output:" >&2
    echo "$haystack" >&2
    exit 1
  fi
}

# Create isolated temp fixtures:
#   - fake_home_with_sdl3/sdl3/include/SDL3/SDL.h (simulates `make deps` output)
#   - fake_home_empty (no local $HOME/sdl3)
#   - fake_bin_pkg/pkg-config (returns /fake/sys-sdl3 for `sdl3`)
#   - fake_bin_nopkg/pkg-config (always exits 1, simulating absent sdl3.pc)
HOME_WITH_SDL3="$TMP_DIR/home_with_sdl3"
HOME_EMPTY="$TMP_DIR/home_empty"
BIN_PKG="$TMP_DIR/bin_pkg"
BIN_NOPKG="$TMP_DIR/bin_nopkg"

mkdir -p "$HOME_WITH_SDL3/sdl3/include/SDL3" "$HOME_EMPTY" "$BIN_PKG" "$BIN_NOPKG"
touch "$HOME_WITH_SDL3/sdl3/include/SDL3/SDL.h"

cat << 'EOF' > "$BIN_PKG/pkg-config"
#!/usr/bin/env bash
if [ "${1:-}" = "--exists" ] && [ "${2:-}" = "sdl3" ]; then
  exit 0
fi
if [ "${1:-}" = "--variable=prefix" ] && [ "${2:-}" = "sdl3" ]; then
  printf '%s\n' "/fake/sys-sdl3"
  exit 0
fi
exit 1
EOF
chmod +x "$BIN_PKG/pkg-config"

cat << 'EOF' > "$BIN_NOPKG/pkg-config"
#!/usr/bin/env bash
exit 1
EOF
chmod +x "$BIN_NOPKG/pkg-config"

# ---------------------------------------------------------------------------
# 1. (#109) SDL3_PREFIX discovery precedence
# ---------------------------------------------------------------------------

# 1a. Local $HOME/sdl3 beats system pkg-config sdl3
OUT="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_WITH_SDL3" PATH="$BIN_PKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 client)"
assert_contains "$OUT" "CPATH=\"$HOME_WITH_SDL3/sdl3/include:$HOME_WITH_SDL3/deps/include" "1a CPATH prefers HOME/sdl3"
assert_contains "$OUT" "LIBRARY_PATH=\"$HOME_WITH_SDL3/sdl3/lib:$HOME_WITH_SDL3/deps/lib" "1a LIBRARY_PATH prefers HOME/sdl3"
assert_contains "$OUT" "LD_RUN_PATH=\"$HOME_WITH_SDL3/sdl3/lib\"" "1a LD_RUN_PATH prefers HOME/sdl3"
assert_not_contains "$OUT" "/fake/sys-sdl3" "1a must not select pkg-config over HOME/sdl3"
pass "#109: \$HOME/sdl3 beats system pkg-config sdl3"

# 1b. Explicit SDL3_PREFIX (env and CLI) beats both $HOME/sdl3 and pkg-config
OUT_ENV="$(env -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_WITH_SDL3" SDL3_PREFIX=/custom/sdl3 PATH="$BIN_PKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 client)"
assert_contains "$OUT_ENV" "CPATH=\"/custom/sdl3/include:$HOME_WITH_SDL3/deps/include" "1b env SDL3_PREFIX CPATH"
assert_contains "$OUT_ENV" "LIBRARY_PATH=\"/custom/sdl3/lib:$HOME_WITH_SDL3/deps/lib" "1b env SDL3_PREFIX LIBRARY_PATH"
assert_contains "$OUT_ENV" "LD_RUN_PATH=\"/custom/sdl3/lib\"" "1b env SDL3_PREFIX LD_RUN_PATH"
assert_not_contains "$OUT_ENV" "$HOME_WITH_SDL3/sdl3" "1b env override excludes HOME/sdl3"
assert_not_contains "$OUT_ENV" "/fake/sys-sdl3" "1b env override excludes pkg-config"

OUT_CLI="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_WITH_SDL3" PATH="$BIN_PKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 SDL3_PREFIX=/cli/sdl3 client)"
assert_contains "$OUT_CLI" "CPATH=\"/cli/sdl3/include:$HOME_WITH_SDL3/deps/include" "1b CLI SDL3_PREFIX CPATH"
assert_not_contains "$OUT_CLI" "$HOME_WITH_SDL3/sdl3" "1b CLI override excludes HOME/sdl3"
pass "#109: explicit SDL3_PREFIX (env & CLI) beats \$HOME/sdl3 and pkg-config"

# 1c. Without $HOME/sdl3, falls back to pkg-config sdl3
OUT="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" PATH="$BIN_PKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 client)"
assert_contains "$OUT" "CPATH=\"/fake/sys-sdl3/include:$HOME_EMPTY/deps/include" "1c pkg-config fallback CPATH"
assert_contains "$OUT" "LIBRARY_PATH=\"/fake/sys-sdl3/lib:$HOME_EMPTY/deps/lib" "1c pkg-config fallback LIBRARY_PATH"
pass "#109: pkg-config sdl3 used as fallback when \$HOME/sdl3 is absent"

# 1d. Without $HOME/sdl3 or pkg-config, uses per-OS platform fallbacks
OUT_LIN="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 client)"
assert_contains "$OUT_LIN" "CPATH=\"/usr/include:$HOME_EMPTY/deps/include" "1d Linux fallback /usr"
assert_not_contains "$OUT_LIN" "LD_RUN_PATH=" "1d Linux /usr fallback omits LD_RUN_PATH"

OUT_WIN="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=MINGW64_NT-10.0 UNAME_M=x86_64 client)"
assert_contains "$OUT_WIN" "CPATH=\"/ucrt64/include;$HOME_EMPTY/deps/include" "1d MSYS2 fallback /ucrt64"
assert_contains "$OUT_WIN" "LIBRARY_PATH=\"/ucrt64/lib;$HOME_EMPTY/deps/lib" "1d MSYS2 fallback lib"
assert_not_contains "$OUT_WIN" "LD_RUN_PATH=" "1d Windows omits LD_RUN_PATH"

OUT_MAC="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=Darwin UNAME_M=arm64 BREW_PREFIX=/opt/homebrew client)"
assert_contains "$OUT_MAC" "CPATH=\"/opt/homebrew/include:$HOME_EMPTY/deps/include" "1d macOS fallback BREW_PREFIX"
pass "#109: per-OS platform fallbacks (/usr, /ucrt64, BREW_PREFIX) verified"

# 1e. `make deps` prefix alignment (never installs into /usr or pkg-config prefix by default)
OUT_DEPS_LIN="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" PATH="$BIN_PKG:$PATH" \
  make -n UNAME_S=Linux deps)"
assert_contains "$OUT_DEPS_LIN" "SDL3_PREFIX=\"$HOME_EMPTY/sdl3\" DEPS_DIR=\"$HOME_EMPTY/deps\" ./scripts/build_deps.sh" "1e default Linux make deps"

OUT_DEPS_WIN="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=MINGW64_NT-10.0 deps)"
assert_contains "$OUT_DEPS_WIN" "SDL3_PREFIX=\"/ucrt64\" DEPS_DIR=\"$HOME_EMPTY/deps\" ./scripts/build_deps.sh" "1e default Windows make deps"

OUT_DEPS_CUSTOM="$(env -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" SDL3_PREFIX=/tmp/custom_sdl3 DEPS_DIR=/tmp/custom_deps \
  make -n UNAME_S=Linux deps)"
assert_contains "$OUT_DEPS_CUSTOM" "SDL3_PREFIX=\"/tmp/custom_sdl3\" DEPS_DIR=\"/tmp/custom_deps\" ./scripts/build_deps.sh" "1e explicit custom make deps"
pass "#109: make deps agrees with build_deps.sh defaults & forwards explicit SDL3_PREFIX/DEPS_DIR"

# ---------------------------------------------------------------------------
# 2. (#109) DEPS_DIR -> DEPS_INC (CPATH) & DEPS_LIB (LIBRARY_PATH) propagation
# ---------------------------------------------------------------------------

OUT_CUSTOM="$(env -u SDL3_PREFIX -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_WITH_SDL3" DEPS_DIR=/tmp/custom_deps PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 client-full rollback wan-test test-cgltf)"
assert_contains "$OUT_CUSTOM" "CPATH=\"$HOME_WITH_SDL3/sdl3/include:/tmp/custom_deps/include" "2a DEPS_DIR/include in CPATH"
assert_contains "$OUT_CUSTOM" "LIBRARY_PATH=\"$HOME_WITH_SDL3/sdl3/lib:/tmp/custom_deps/lib" "2a DEPS_DIR/lib in LIBRARY_PATH"
assert_contains "$OUT_CUSTOM" "/tmp/custom_deps/lib/libgltf_tank.a" "2a test-cgltf uses DEPS_LIB"
assert_contains "$OUT_CUSTOM" "-I\"/tmp/custom_deps/cgltf\"" "2a test-cgltf uses DEPS_DIR/cgltf"
pass "#109: DEPS_DIR=/tmp/custom_deps propagates both include and lib without setting DEPS_LIB"

OUT_EXP_LIB="$(env -u SDL3_PREFIX -u DEPS_INC \
  HOME="$HOME_WITH_SDL3" DEPS_DIR=/tmp/custom_deps DEPS_LIB=/tmp/explicit_lib PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 client-full)"
assert_contains "$OUT_EXP_LIB" "CPATH=\"$HOME_WITH_SDL3/sdl3/include:/tmp/custom_deps/include" "2b explicit DEPS_LIB preserves DEPS_INC"
assert_contains "$OUT_EXP_LIB" "LIBRARY_PATH=\"$HOME_WITH_SDL3/sdl3/lib:/tmp/explicit_lib" "2b explicit DEPS_LIB override wins"
pass "#109: explicit DEPS_LIB override remains supported alongside DEPS_DIR"

OUT_WIN_DEPS="$(env -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" SDL3_PREFIX=/ucrt64 DEPS_DIR=/c/deps PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=MINGW64_NT-10.0 UNAME_M=x86_64 client-full rollback)"
assert_contains "$OUT_WIN_DEPS" "CPATH=\"/ucrt64/include;/c/deps/include" "2c Windows CPATH includes DEPS_DIR/include for ENet"
assert_contains "$OUT_WIN_DEPS" "LIBRARY_PATH=\"/ucrt64/lib;/c/deps/lib" "2c Windows LIBRARY_PATH includes DEPS_DIR/lib"
pass "#109: MSYS2 CLIENT_ENV includes DEPS_DIR/include (ENet) & DEPS_DIR/lib with ';' separator"

# ---------------------------------------------------------------------------
# 3. (#108) Cross-OS artifact naming & recipes (Windows / macOS / Linux)
# ---------------------------------------------------------------------------

OUT_WIN_ALL="$(env -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_EMPTY" SDL3_PREFIX=/ucrt64 DEPS_DIR=/c/deps PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=MINGW64_NT-10.0 UNAME_M=x86_64 \
  rollback wan-test client client-hud client-audio client-full test-cross-os-hash lib release-pkg)"
assert_contains "$OUT_WIN_ALL" "-o:build/enet_rollback.exe tests/enet_rollback.nim" "3a rollback .exe output"
assert_contains "$OUT_WIN_ALL" "./build/enet_rollback.exe" "3a rollback .exe run"
assert_contains "$OUT_WIN_ALL" "-o:build/wan_test.exe tests/wan_test.nim" "3a wan-test .exe output"
assert_contains "$OUT_WIN_ALL" "./build/wan_test.exe" "3a wan-test .exe run"
assert_contains "$OUT_WIN_ALL" "-o:build/tank_client.exe src/game/client/tank_client.nim" "3a client .exe"
assert_contains "$OUT_WIN_ALL" "-d:hud -o:build/tank_client_hud.exe src/game/client/tank_client.nim" "3a client-hud .exe"
assert_contains "$OUT_WIN_ALL" "-d:audio -o:build/tank_client_audio.exe src/game/client/tank_client.nim" "3a client-audio .exe"
assert_contains "$OUT_WIN_ALL" "-d:hud -d:audio -o:build/tank_client_full.exe src/game/client/tank_client.nim" "3a client-full .exe"
assert_contains "$OUT_WIN_ALL" "-o:build/test_cross_os_hash.exe tests/test_cross_os_hash.nim" "3a test-cross-os-hash .exe"
assert_contains "$OUT_WIN_ALL" "./build/test_cross_os_hash.exe" "3a test-cross-os-hash .exe run"
assert_contains "$OUT_WIN_ALL" "build/libtank3d_env.dll" "3a Windows lib .dll"
assert_contains "$OUT_WIN_ALL" "tank3d_vec_env.dll" "3a Windows nimcache dll lookup"
assert_contains "$OUT_WIN_ALL" "Windows Kits/10/bin" "3a Windows shaders auto-probes dxc.exe"
assert_contains "$OUT_WIN_ALL" "./scripts/package_release_win.sh" "3a Windows release-pkg script"
assert_contains "$OUT_WIN_ALL" "--opt:speed --cpuPreset:x86-64-v3" "3a deterministic x86-64-v3 flags preserved"
pass "#108: MINGW64_NT-10.0 emits .exe/.dll artifacts, dxc probe, and Windows release-pkg"

OUT_MAC_ALL="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_WITH_SDL3" PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=Darwin UNAME_M=arm64 BREW_PREFIX=/opt/homebrew \
  client rollback lib test-vec-env release-pkg)"
assert_contains "$OUT_MAC_ALL" "-o:build/tank_client src/game/client/tank_client.nim" "3b macOS extensionless client"
assert_contains "$OUT_MAC_ALL" "-o:build/enet_rollback tests/enet_rollback.nim" "3b macOS extensionless rollback"
assert_contains "$OUT_MAC_ALL" "build/libtank3d_env.dylib" "3b macOS lib .dylib"
assert_contains "$OUT_MAC_ALL" "libtank3d_vec_env.dylib" "3b macOS nimcache dylib lookup"
assert_contains "$OUT_MAC_ALL" "-Wl,-rpath,@loader_path" "3b macOS @loader_path rpath"
assert_contains "$OUT_MAC_ALL" "./scripts/package_release_macos.sh" "3b macOS release-pkg script"
assert_not_contains "$OUT_MAC_ALL" "--cpuPreset:x86-64-v3" "3b arm64 omits x86-64-v3"
assert_not_contains "$OUT_MAC_ALL" ".exe" "3b macOS emits no .exe"
pass "#108: Darwin arm64 emits extensionless binaries, .dylib, @loader_path, and macOS release-pkg"

OUT_LIN_ALL="$(env -u SDL3_PREFIX -u DEPS_DIR -u DEPS_INC -u DEPS_LIB \
  HOME="$HOME_WITH_SDL3" PATH="$BIN_NOPKG:$PATH" \
  make -n UNAME_S=Linux UNAME_M=x86_64 \
  client client-full rollback lib test-vec-env release-pkg)"
assert_contains "$OUT_LIN_ALL" "-o:build/tank_client src/game/client/tank_client.nim" "3c Linux extensionless client"
assert_contains "$OUT_LIN_ALL" "-o:build/tank_client_full src/game/client/tank_client.nim" "3c Linux extensionless client-full"
assert_contains "$OUT_LIN_ALL" "-o:build/enet_rollback tests/enet_rollback.nim" "3c Linux extensionless rollback"
assert_contains "$OUT_LIN_ALL" "build/libtank3d_env.so" "3c Linux lib .so"
assert_contains "$OUT_LIN_ALL" "-Wl,-rpath,'\$ORIGIN'" "3c Linux \$ORIGIN rpath"
assert_contains "$OUT_LIN_ALL" "./scripts/package_release.sh" "3c Linux release-pkg script"
assert_contains "$OUT_LIN_ALL" "--opt:speed --cpuPreset:x86-64-v3" "3c Linux x86-64-v3 flags preserved"
assert_not_contains "$OUT_LIN_ALL" ".exe" "3c Linux emits no .exe"
pass "#108: Linux x86_64 preserves extensionless binaries, .so, \$ORIGIN rpath, and deterministic flags"

# ---------------------------------------------------------------------------
# 4. (#108) tank3d_env.py platform library selection
# ---------------------------------------------------------------------------

PYTHONPATH="src/training/vec_env" python3 - << 'PY'
import tank3d_env

assert tank3d_env._default_lib_name("linux") == "libtank3d_env.so"
assert tank3d_env._default_lib_name("darwin") == "libtank3d_env.dylib"
assert tank3d_env._default_lib_name("win32") == "libtank3d_env.dll"
assert tank3d_env._default_lib_name("msys") == "libtank3d_env.dll"
assert tank3d_env._default_lib_name("cygwin") == "libtank3d_env.dll"
PY
pass "#108: tank3d_env._default_lib_name maps linux/darwin/windows to .so/.dylib/.dll"

# ---------------------------------------------------------------------------
# 5. Live Linux build & ABI verification (`make lib test-vec-env client`)
# ---------------------------------------------------------------------------

if [ "${SKIP_LIVE_BUILD:-0}" != "1" ] && [ "$(uname -s)" = "Linux" ]; then
  make lib test-vec-env client
  test -s build/libtank3d_env.so || fail "build/libtank3d_env.so missing after live make lib"
  test -x build/tank_client || fail "build/tank_client missing after live make client"
  pass "Live Linux build verified: make lib test-vec-env client"
fi

echo "=== ALL $PASS_COUNT WAVE 6 MAKEFILE PORTABILITY & DISCOVERY TESTS PASSED ==="
