#!/usr/bin/env bash
# Packages a portable Linux x86_64 release tarball bundling libSDL3.so.0 and
# libenet.so.7 under lib/ with `$ORIGIN/lib` RPATH, then extracts the tarball
# into a fresh temp directory to verify:
#   - #23: All 5 required non-empty Vulkan SPIR-V shaders exist inside the archive
#   - #37: RPATH ($ORIGIN/lib), ldd resolution against documented system-lib policy,
#          and extracted execution smoke tests under clean LD_LIBRARY_PATH
#   - #69: x86_64 CPU ISA baseline (<= x86-64-v3, 0 FMA, 0 AVX-512) + bundle README.txt
#   - #97: Offscreen Vulkan smoke render PPM content validation

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINS=(tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback)
REQUIRED_SHADERS=(terrain.vert terrain.frag mesh.vert mesh.frag shadow.frag)
EXPECTED_CPU_BASELINE="${EXPECTED_CPU_BASELINE:-x86-64-v3}"

verify_extracted_bundle() {
  local extracted="$1"
  local tmp_work="$2"
  local real_extracted
  real_extracted="$(readlink -f "$extracted")"

  echo "=== Verifying extracted Linux x86_64 bundle: $real_extracted ==="

  # 1. Verify internal SHA-256 manifest
  (cd "$real_extracted" && sha256sum -c --quiet SHA256SUMS.txt)
  echo "SHA256SUMS.txt: OK"

  # 2. (#23) Verify all 5 required non-empty SPIR-V shader artifacts inside extracted archive
  local s
  for s in "${REQUIRED_SHADERS[@]}"; do
    if [ ! -s "$real_extracted/build/shaders/${s}.spv" ]; then
      echo "ERROR (#23): missing or empty SPIR-V shader in extracted archive: build/shaders/${s}.spv" >&2
      return 1
    fi
  done
  echo "Shaders (#23): OK (5/5 non-empty SPIR-V .spv files)"

  # 3. (#37) Verify RPATH on executables and bundled shared libraries
  if ! command -v patchelf >/dev/null 2>&1; then
    echo "ERROR (#37): patchelf is required to verify RPATH" >&2
    return 1
  fi

  local bin rpath
  for bin in "${BINS[@]}"; do
    rpath="$(patchelf --print-rpath "$real_extracted/$bin")"
    if [ "$rpath" != '$ORIGIN/lib' ]; then
      echo "ERROR (#37): $bin has RPATH '$rpath' (expected '\$ORIGIN/lib')" >&2
      return 1
    fi
  done

  local so
  for so in "$real_extracted/libtank3d_env.so" "$real_extracted/lib/"*.so*; do
    [ -e "$so" ] || continue
    rpath="$(patchelf --print-rpath "$so")"
    if [ -n "$rpath" ] && [ "$rpath" != '$ORIGIN' ]; then
      echo "ERROR (#37): shared library $(basename "$so") has unexpected RPATH '$rpath'" >&2
      return 1
    fi
  done
  echo "RPATH (#37): OK (all 5 executables set to \$ORIGIN/lib; no builder RPATH leaks)"

  # 4. (#37) Verify ldd dependency closure with empty LD_LIBRARY_PATH against documented system-lib policy
  # Documented Linux system-library allowlist:
  #   - Kernel/loader: linux-vdso.so*, ld-linux-x86-64.so*
  #   - Core glibc / GCC C & C++ runtime: libc.so.6, libm.so.6, libdl.so.2,
  #     libpthread.so.0, librt.so.1, libgcc_s.so.1, libstdc++.so.6
  # All non-system libraries (libSDL3.so*, libenet.so* if dynamically linked, etc.)
  # MUST resolve inside "$real_extracted/lib/".
  local targets=()
  for bin in "${BINS[@]}"; do
    targets+=("$real_extracted/$bin")
  done
  targets+=("$real_extracted/libtank3d_env.so")
  for so in "$real_extracted/lib/"*.so*; do
    [ -e "$so" ] || continue
    targets+=("$so")
  done

  local target line soname resolved real_res
  for target in "${targets[@]}"; do
    local ldd_out
    if ! ldd_out="$(env -u LD_LIBRARY_PATH ldd "$target" 2>&1)"; then
      echo "ERROR (#37): ldd failed on $target:" >&2
      echo "$ldd_out" >&2
      return 1
    fi
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      case "$line" in
        *"not found"*)
          echo "ERROR (#37): unresolved dependency in $(basename "$target"): $line" >&2
          return 1
          ;;
        *"=>"*)
          soname="$(printf '%s\n' "$line" | awk '{print $1}')"
          resolved="$(printf '%s\n' "$line" | awk '{print $3}')"
          if [ -z "$resolved" ] || [ ! -e "$resolved" ]; then
            echo "ERROR (#37): missing resolved target for $soname in $(basename "$target"): $line" >&2
            return 1
          fi
          real_res="$(readlink -f "$resolved")"
          case "$soname" in
            libSDL3.so*|libenet.so*)
              case "$real_res" in
                "$real_extracted/lib/"*) ;;
                *)
                  echo "ERROR (#37): $(basename "$target") resolved $soname to '$real_res' instead of '$real_extracted/lib/'" >&2
                  return 1
                  ;;
              esac
              ;;
            libc.so.6|libm.so.6|libdl.so.2|libpthread.so.0|librt.so.1|libgcc_s.so.1|libstdc++.so.6)
              case "$real_res" in
                /lib/*|/lib64/*|/usr/lib/*|/usr/lib64/*) ;;
                *)
                  echo "ERROR (#37): system library $soname in $(basename "$target") resolved to non-system path '$real_res'" >&2
                  return 1
                  ;;
              esac
              ;;
            *)
              # Any other dependency must be bundled inside extracted/lib/
              case "$real_res" in
                "$real_extracted/lib/"*) ;;
                *)
                  echo "ERROR (#37): non-allowlisted dependency $soname in $(basename "$target") resolved outside bundle: '$real_res'" >&2
                  return 1
                  ;;
              esac
              ;;
          esac
          ;;
        *"linux-vdso.so"*|*"/ld-linux-x86-64.so"*)
          ;;
        *"statically linked"*)
          ;;
        *)
          echo "ERROR (#37): unexpected ldd output line for $(basename "$target"): $line" >&2
          return 1
          ;;
      esac
    done <<< "$ldd_out"
  done
  echo "Runtime ldd policy (#37): OK (bundled libs resolve from extracted/lib/, system libs from /lib*)"

  # 5. (#69) Verify x86_64 CPU ISA baseline via objdump disassembly
  if command -v objdump >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    local app_bins=()
    for bin in "${BINS[@]}"; do
      app_bins+=("$real_extracted/$bin")
    done
    app_bins+=("$real_extracted/libtank3d_env.so")
    python3 "$REPO_ROOT/scripts/check_cpu_baseline.py" \
      --max-level "$EXPECTED_CPU_BASELINE" --forbid-fma "${app_bins[@]}"

    local bundled_libs=()
    for so in "$real_extracted/lib/"*.so*; do
      [ -e "$so" ] || continue
      bundled_libs+=("$so")
    done
    if [ "${#bundled_libs[@]}" -gt 0 ]; then
      python3 "$REPO_ROOT/scripts/check_cpu_baseline.py" \
        --max-level "$EXPECTED_CPU_BASELINE" "${bundled_libs[@]}"
    fi
  else
    echo "ERROR (#69): objdump and python3 are required to verify x86_64 CPU baseline" >&2
    return 1
  fi

  # 6. (#37 + #97) Extracted-bundle execution smoke tests with empty LD_LIBRARY_PATH
  (
    cd "$real_extracted"
    env -u LD_LIBRARY_PATH ./enet_rollback
    env -u LD_LIBRARY_PATH ./tank_client_full --headless --max-frames:10
    env -u LD_LIBRARY_PATH SDL_VIDEODRIVER=offscreen ./tank_client_full \
      --cam:overview --headless-shot:"$tmp_work/pkg_smoke.ppm" --steps:60
    rm -f imgui.ini
  )
  python3 "$REPO_ROOT/scripts/verify_ppm.py" "$tmp_work/pkg_smoke.ppm" --width 1280 --height 720
  echo "Extracted smoke tests (#37 + #97): OK"
}

# Support standalone verification of an already-extracted directory (for automated negative tests)
if [ "${1:-}" = "--verify-dir" ]; then
  if [ -z "${2:-}" ] || [ ! -d "$2" ]; then
    echo "Usage: $0 --verify-dir <extracted_bundle_dir>" >&2
    exit 2
  fi
  VERIFY_TMP="$(mktemp -d)"
  trap 'rm -rf "$VERIFY_TMP"' EXIT
  verify_extracted_bundle "$2" "$VERIFY_TMP"
  exit 0
fi

VERSION="${1:-dev}"
SDL3_PREFIX="${SDL3_PREFIX:-$HOME/sdl3}"
DIST_DIR="$REPO_ROOT/build/dist"
PKG_NAME="nimony-tank3d-rl-${VERSION}-linux-x86_64"
STAGE="$DIST_DIR/$PKG_NAME"

# (#37) patchelf is mandatory for portable Linux release bundles
if ! command -v patchelf >/dev/null 2>&1; then
  echo "ERROR: patchelf is required to build a portable Linux release package with \$ORIGIN/lib RPATH" >&2
  exit 1
fi

rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/assets" "$STAGE/build/shaders"

# Binaries & libraries
for bin in "${BINS[@]}"; do
  if [ ! -x "$REPO_ROOT/build/$bin" ]; then
    echo "ERROR: missing compiled binary: $REPO_ROOT/build/$bin" >&2
    exit 1
  fi
  cp "$REPO_ROOT/build/$bin" "$STAGE/$bin"
  chmod +x "$STAGE/$bin"
done
if [ ! -s "$REPO_ROOT/build/libtank3d_env.so" ]; then
  echo "ERROR: missing compiled library: $REPO_ROOT/build/libtank3d_env.so" >&2
  exit 1
fi
cp "$REPO_ROOT/build/libtank3d_env.so" "$STAGE/libtank3d_env.so"

# Runtime assets, required SPIR-V shaders (#23), standalone browser racer & docs
cp "$REPO_ROOT/assets/"*.bin "$STAGE/assets/"
if [ -f "$REPO_ROOT/assets/tank.glb" ]; then
  cp "$REPO_ROOT/assets/tank.glb" "$STAGE/assets/"
fi
for s in "${REQUIRED_SHADERS[@]}"; do
  spv="$REPO_ROOT/build/shaders/${s}.spv"
  if [ ! -s "$spv" ]; then
    echo "ERROR (#23): required SPIR-V shader missing or empty: $spv (run ./scripts/compile_shaders.sh)" >&2
    exit 1
  fi
  cp "$spv" "$STAGE/build/shaders/${s}.spv"
done
cp "$REPO_ROOT/play.html" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$STAGE/"

# Bundle libSDL3.so.0 (required) and libenet.so.* (when dynamically linked)
if [ ! -e "$SDL3_PREFIX/lib/libSDL3.so.0" ]; then
  echo "ERROR: libSDL3.so.0 not found under SDL3_PREFIX=$SDL3_PREFIX/lib" >&2
  exit 1
fi
SDL3_SO="$(readlink -f "$SDL3_PREFIX/lib/libSDL3.so.0")"
cp "$SDL3_SO" "$STAGE/lib/libSDL3.so.0"

NEEDS_ENET=0
if command -v readelf >/dev/null 2>&1; then
  if readelf -d "$REPO_ROOT/build/tank_client" | grep -q 'Shared library: \[libenet\.so'; then
    NEEDS_ENET=1
  fi
elif ldd "$REPO_ROOT/build/tank_client" | grep -q 'libenet\.so'; then
  NEEDS_ENET=1
fi

if [ "$NEEDS_ENET" = "1" ]; then
  ENET_SO="$(ldd "$REPO_ROOT/build/tank_client" | awk '/libenet\.so/ {print $3; exit}')"
  if [ -z "$ENET_SO" ] || [ ! -f "$ENET_SO" ]; then
    echo "ERROR: tank_client dynamically links libenet, but libenet.so could not be resolved" >&2
    exit 1
  fi
  cp "$(readlink -f "$ENET_SO")" "$STAGE/lib/$(basename "$ENET_SO")"
fi

# Rewrite RPATH to $ORIGIN/lib so binaries never reference CI/builder paths
for bin in "${BINS[@]}"; do
  patchelf --set-rpath '$ORIGIN/lib' "$STAGE/$bin"
done

# (#69) Generate concise bundle README.txt documenting CPU baseline & runtime prerequisites
cat << EOF > "$STAGE/README.txt"
nimony-tank3d-rl ${VERSION} (Linux x86_64 Vulkan)
==================================================

Quick Start:
  ./tank_client_full              # Full 3D Vulkan client (Dear ImGui HUD + audio)
  ./tank_client_full --headless   # Deterministic headless simulation
  play.html                       # Standalone 3D WebGL browser racer (no install)

Minimum CPU / ISA Requirement (x86_64):
  - Required CPU baseline: ${EXPECTED_CPU_BASELINE} (AVX2, BMI1, BMI2, LZCNT, MOVBE;
    Intel Haswell 2013+ / AMD Excavator 2015+ or newer x86_64 CPU).
  - Compiled with Nimony --cpuPreset:${EXPECTED_CPU_BASELINE} and -ffp-contract=off
    for bit-exact IEEE-754 physics (0 FMA instructions, 0 AVX-512 instructions).
  - This requirement comes from the shipped Nimony executables and libtank3d_env.so;
    bundled libSDL3.so.0 uses runtime CPU dispatch for AVX2 blitters and libenet.so.7
    is baseline x86-64-v1.
  - To build from source for older x86_64 CPUs without AVX2/BMI2, run:
      make C_PRESET="" lib rollback client client-hud client-audio client-full

Runtime Dependencies & System Prerequisites:
  - Bundled under lib/ (resolved via \$ORIGIN/lib RPATH): libSDL3.so.0 (+ libenet.so.7).
  - System requirements: 64-bit Linux with Vulkan 1.1+ driver (Wayland or X11)
    and standard glibc / libm / libgcc_s / libstdc++ runtime libraries.
  - Verify bundle integrity: sha256sum -c SHA256SUMS.txt
EOF

# Generate SHA256SUMS inside package
(
  cd "$STAGE"
  sha256sum tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback \
    libtank3d_env.so play.html README.txt assets/* build/shaders/*.spv lib/* > SHA256SUMS.txt
)

TARBALL="$DIST_DIR/${PKG_NAME}.tar.gz"
tar -C "$DIST_DIR" -czf "$TARBALL" "$PKG_NAME"
rm -rf "$STAGE"
(cd "$DIST_DIR" && sha256sum "$(basename "$TARBALL")" > "${PKG_NAME}.tar.gz.sha256")

# Extract tarball into a fresh temporary directory and verify end-to-end
VERIFY_DIR="$(mktemp -d)"
trap 'rm -rf "$VERIFY_DIR"' EXIT
tar -xzf "$TARBALL" -C "$VERIFY_DIR"
verify_extracted_bundle "$VERIFY_DIR/$PKG_NAME" "$VERIFY_DIR"

# Build & self-verify standalone single-file clickable Linux x86_64 ELF binary
SINGLE_BIN="$DIST_DIR/${PKG_NAME}"
"$REPO_ROOT/scripts/build_linux_singlefile.sh" "$VERIFY_DIR/$PKG_NAME" "$SINGLE_BIN"
(cd "$DIST_DIR" && sha256sum "$(basename "$SINGLE_BIN")" > "${PKG_NAME}.sha256")

ls -lh "$TARBALL" "$DIST_DIR/${PKG_NAME}.tar.gz.sha256" "$SINGLE_BIN" "$DIST_DIR/${PKG_NAME}.sha256"
