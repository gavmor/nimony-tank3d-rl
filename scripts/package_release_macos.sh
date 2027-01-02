#!/usr/bin/env bash
# Packages a portable macOS arm64 (Apple Silicon Metal) release tarball bundling
# libSDL3*.dylib and libenet*.dylib under lib/ with @executable_path/lib install
# names and ad-hoc code signing, then extracts the tarball to a fresh temp dir
# to verify:
#   - #23: All 5 non-empty SPIR-V (.spv) AND 5 non-empty Metal (.msl) shaders in archive
#   - #37: otool -L & LC_RPATH policy (no /opt/homebrew, /usr/local, or /Users/ leaks),
#          codesign --verify --strict, and extracted headless smoke tests
# Bash 3.2 compatible (macOS default /bin/bash).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINS=(tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback)
REQUIRED_SHADERS=(terrain.vert terrain.frag mesh.vert mesh.frag shadow.frag)

realpath_py() {
  python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
}

check_macho_deps() {
  local target="$1"
  local extracted_lib_dir="$2"
  local target_base
  target_base="$(basename "$target")"

  # Check otool -L against documented macOS system-library policy:
  #   Allowed system prefixes: /usr/lib/, /System/Library/
  #   Allowed bundled prefixes: @executable_path/lib/<file>, @loader_path/<file> (must exist in lib/)
  local dep dep_name
  while IFS= read -r dep; do
    [ -z "$dep" ] && continue
    case "$dep" in
      /usr/lib/*|/System/Library/*)
        ;;
      @executable_path/lib/*)
        dep_name="${dep#@executable_path/lib/}"
        if [ ! -f "$extracted_lib_dir/$dep_name" ]; then
          echo "ERROR (#37): $target_base references missing bundled dylib: $dep" >&2
          return 1
        fi
        ;;
      @loader_path/*)
        dep_name="${dep#@loader_path/}"
        if [ ! -f "$extracted_lib_dir/$dep_name" ]; then
          echo "ERROR (#37): $target_base references missing loader-relative dylib: $dep" >&2
          return 1
        fi
        ;;
      /opt/homebrew/*|/usr/local/*|/Users/*|*)
        echo "ERROR (#37): $target_base links disallowed or builder-path dependency: $dep" >&2
        return 1
        ;;
    esac
  done < <(otool -L "$target" | tail -n +2 | awk '{print $1}')

  # Reject any leaked builder LC_RPATH entries
  local rpath
  while IFS= read -r rpath; do
    [ -z "$rpath" ] && continue
    case "$rpath" in
      @executable_path/lib|@loader_path|@loader_path/lib)
        ;;
      *)
        echo "ERROR (#37): $target_base has disallowed LC_RPATH entry: $rpath" >&2
        return 1
        ;;
    esac
  done < <(otool -l "$target" | awk '/cmd LC_RPATH/{f=1; next} f && $1=="path"{print $2; f=0}')
}

verify_extracted_bundle() {
  local extracted="$1"
  local real_extracted
  real_extracted="$(realpath_py "$extracted")"

  echo "=== Verifying extracted macOS arm64 bundle: $real_extracted ==="

  # 1. Verify internal SHA-256 manifest
  (cd "$real_extracted" && shasum -a 256 -c SHA256SUMS.txt >/dev/null)
  echo "SHA256SUMS.txt: OK"

  # 2. (#23) Verify all 5 non-empty SPIR-V AND all 5 non-empty MSL shaders inside extracted archive
  local s
  for s in "${REQUIRED_SHADERS[@]}"; do
    if [ ! -s "$real_extracted/build/shaders/${s}.spv" ]; then
      echo "ERROR (#23): missing or empty SPIR-V shader in extracted archive: build/shaders/${s}.spv" >&2
      return 1
    fi
    if [ ! -s "$real_extracted/build/shaders/${s}.msl" ]; then
      echo "ERROR (#23): missing or empty Metal MSL shader in extracted archive: build/shaders/${s}.msl" >&2
      return 1
    fi
  done
  echo "Shaders (#23): OK (5/5 non-empty .spv + 5/5 non-empty .msl files)"

  # 3. (#37) Verify otool -L, LC_RPATH, and ad-hoc signatures on all binaries and bundled dylibs
  local bin dylib
  for bin in "${BINS[@]}"; do
    check_macho_deps "$real_extracted/$bin" "$real_extracted/lib"
    codesign --verify --strict --verbose=2 "$real_extracted/$bin"
  done
  for dylib in "$real_extracted/lib/"*.dylib; do
    [ -e "$dylib" ] || continue
    check_macho_deps "$dylib" "$real_extracted/lib"
    codesign --verify --strict --verbose=2 "$dylib"
  done
  echo "otool -L / LC_RPATH / codesign (#37): OK (zero /opt/homebrew or /Users/ leaks; all signatures valid)"

  # 4. (#37) Extracted headless smoke tests with clean DYLD_* environment
  (
    cd "$real_extracted"
    env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH ./enet_rollback
    env -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH ./tank_client_full --headless --max-frames:10
  )
  echo "Extracted smoke tests (#37): OK"
}

if [ "${1:-}" = "--verify-dir" ]; then
  if [ -z "${2:-}" ] || [ ! -d "$2" ]; then
    echo "Usage: $0 --verify-dir <extracted_bundle_dir>" >&2
    exit 2
  fi
  verify_extracted_bundle "$2"
  exit 0
fi

VERSION="${1:-dev}"
SDL3_PREFIX="${SDL3_PREFIX:-$HOME/sdl3}"
DIST_DIR="$REPO_ROOT/build/dist"
PKG_NAME="nimony-tank3d-rl-${VERSION}-macos-arm64"
STAGE="$DIST_DIR/$PKG_NAME"

rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/assets" "$STAGE/build/shaders"

for bin in "${BINS[@]}"; do
  if [ ! -x "$REPO_ROOT/build/$bin" ]; then
    echo "ERROR: missing compiled binary: $REPO_ROOT/build/$bin" >&2
    exit 1
  fi
  cp "$REPO_ROOT/build/$bin" "$STAGE/$bin"
  chmod +x "$STAGE/$bin"
done

cp "$REPO_ROOT/assets/"*.bin "$STAGE/assets/"
if [ -f "$REPO_ROOT/assets/tank.glb" ]; then
  cp "$REPO_ROOT/assets/tank.glb" "$STAGE/assets/"
fi

# (#23) Strictly require all 5 non-empty SPIR-V AND Metal MSL shaders
for s in "${REQUIRED_SHADERS[@]}"; do
  spv="$REPO_ROOT/build/shaders/${s}.spv"
  msl="$REPO_ROOT/build/shaders/${s}.msl"
  if [ ! -s "$spv" ]; then
    echo "ERROR (#23): required SPIR-V shader missing or empty: $spv (run REQUIRE_MSL=1 ./scripts/compile_shaders.sh)" >&2
    exit 1
  fi
  if [ ! -s "$msl" ]; then
    echo "ERROR (#23): required Metal MSL shader missing or empty: $msl (install spirv-cross and run REQUIRE_MSL=1 ./scripts/compile_shaders.sh)" >&2
    exit 1
  fi
  cp "$spv" "$STAGE/build/shaders/${s}.spv"
  cp "$msl" "$STAGE/build/shaders/${s}.msl"
done

cp "$REPO_ROOT/play.html" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$STAGE/"

# Bundle libSDL3 (required) + libenet dylib (when dynamically linked) and rewrite install names
SDL3_DYLIB="$(ls "$SDL3_PREFIX/lib"/libSDL3*.dylib 2>/dev/null | head -n 1 || true)"
if [ -z "$SDL3_DYLIB" ] || [ ! -e "$SDL3_DYLIB" ]; then
  echo "ERROR: libSDL3*.dylib not found under SDL3_PREFIX=$SDL3_PREFIX/lib" >&2
  exit 1
fi
SDL3_REAL="$(realpath_py "$SDL3_DYLIB")"
SDL3_ID="$(otool -D "$SDL3_REAL" | tail -n 1 | xargs)"
SDL3_BASE="$(basename "$SDL3_ID")"
cp "$SDL3_REAL" "$STAGE/lib/$SDL3_BASE"
chmod 755 "$STAGE/lib/$SDL3_BASE"
install_name_tool -id "@executable_path/lib/$SDL3_BASE" "$STAGE/lib/$SDL3_BASE"
codesign --force --sign - "$STAGE/lib/$SDL3_BASE"

ENET_DEP="$(otool -L "$REPO_ROOT/build/tank_client" | awk '/libenet/ {print $1; exit}')"
ENET_BASE=""
if [ -n "$ENET_DEP" ]; then
  if [ ! -e "$ENET_DEP" ]; then
    echo "ERROR: tank_client links $ENET_DEP but file does not exist" >&2
    exit 1
  fi
  ENET_REAL="$(realpath_py "$ENET_DEP")"
  ENET_BASE="$(basename "$ENET_DEP")"
  cp "$ENET_REAL" "$STAGE/lib/$ENET_BASE"
  chmod 755 "$STAGE/lib/$ENET_BASE"
  install_name_tool -id "@executable_path/lib/$ENET_BASE" "$STAGE/lib/$ENET_BASE"
  codesign --force --sign - "$STAGE/lib/$ENET_BASE"
fi

for bin in "${BINS[@]}"; do
  SDL_OLD="$(otool -L "$STAGE/$bin" | awk '/libSDL3/ {print $1; exit}')"
  if [ -n "$SDL_OLD" ]; then
    install_name_tool -change "$SDL_OLD" "@executable_path/lib/$SDL3_BASE" "$STAGE/$bin"
  fi
  if [ -n "$ENET_DEP" ] && [ -n "$ENET_BASE" ]; then
    ENET_OLD="$(otool -L "$STAGE/$bin" | awk '/libenet/ {print $1; exit}')"
    if [ -n "$ENET_OLD" ]; then
      install_name_tool -change "$ENET_OLD" "@executable_path/lib/$ENET_BASE" "$STAGE/$bin"
    fi
  fi
  # Strip any builder LC_RPATH entries (e.g. /Users/runner/sdl3/lib or /opt/homebrew/lib)
  while IFS= read -r old_rpath; do
    [ -z "$old_rpath" ] && continue
    case "$old_rpath" in
      @executable_path/lib|@loader_path|@loader_path/lib) ;;
      *) install_name_tool -delete_rpath "$old_rpath" "$STAGE/$bin" 2>/dev/null || true ;;
    esac
  done < <(otool -l "$STAGE/$bin" | awk '/cmd LC_RPATH/{f=1; next} f && $1=="path"{print $2; f=0}')
  codesign --force --sign - "$STAGE/$bin"
done

cat << EOF > "$STAGE/README.txt"
nimony-tank3d-rl ${VERSION} (macOS arm64 Apple Silicon Metal)
=============================================================

Quick Start:
  ./tank_client_full              # Full 3D Metal client (Dear ImGui HUD + audio)
  ./tank_client_full --headless   # Deterministic headless simulation
  play.html                       # Standalone 3D WebGL browser racer (no install)

Platform & Runtime Notes:
  - Architecture: Apple Silicon (arm64) with Metal MSL + SPIR-V shaders.
  - Bundled under lib/ via @executable_path/lib: ${SDL3_BASE}${ENET_BASE:+ + $ENET_BASE}.
  - Binaries and dylibs are ad-hoc code signed; if Gatekeeper blocks first launch
    from Downloads, run: xattr -dr com.apple.quarantine .
  - Verify bundle integrity: shasum -a 256 -c SHA256SUMS.txt
EOF

(
  cd "$STAGE"
  shasum -a 256 tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback \
    play.html README.txt assets/* build/shaders/* lib/* > SHA256SUMS.txt
)

TARBALL="$DIST_DIR/${PKG_NAME}.tar.gz"
tar -C "$DIST_DIR" -czf "$TARBALL" "$PKG_NAME"
(cd "$DIST_DIR" && shasum -a 256 "$(basename "$TARBALL")" > "${PKG_NAME}.tar.gz.sha256")

VERIFY_DIR="$(mktemp -d)"
trap 'rm -rf "$VERIFY_DIR"' EXIT
tar -xzf "$TARBALL" -C "$VERIFY_DIR"
verify_extracted_bundle "$VERIFY_DIR/$PKG_NAME"

ls -lh "$TARBALL" "$DIST_DIR/${PKG_NAME}.tar.gz.sha256"
