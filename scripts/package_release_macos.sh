#!/usr/bin/env bash
# Packages a portable macOS arm64 (Apple Silicon Metal) release tarball bundling
# libSDL3.0.dylib and libenet*.dylib under lib/ with @executable_path/lib RPATH
# and ad-hoc code signing.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-dev}"
SDL3_PREFIX="${SDL3_PREFIX:-$HOME/sdl3}"
DIST_DIR="$REPO_ROOT/build/dist"
PKG_NAME="nimony-tank3d-rl-${VERSION}-macos-arm64"
STAGE="$DIST_DIR/$PKG_NAME"

rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/assets" "$STAGE/build/shaders"

BINS=(tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback)
for bin in "${BINS[@]}"; do
  cp "$REPO_ROOT/build/$bin" "$STAGE/$bin"
  chmod +x "$STAGE/$bin"
done

cp "$REPO_ROOT/assets/"*.bin "$STAGE/assets/"
if [ -f "$REPO_ROOT/assets/tank.glb" ]; then
  cp "$REPO_ROOT/assets/tank.glb" "$STAGE/assets/"
fi
cp "$REPO_ROOT/build/shaders/"*.spv "$STAGE/build/shaders/"
if ls "$REPO_ROOT/build/shaders/"*.msl >/dev/null 2>&1; then
  cp "$REPO_ROOT/build/shaders/"*.msl "$STAGE/build/shaders/"
fi
cp "$REPO_ROOT/play.html" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$STAGE/"

# Bundle libSDL3 + libenet dylibs and rewrite install names to @rpath
SDL3_DYLIB="$(ls "$SDL3_PREFIX/lib"/libSDL3*.dylib | head -n 1)"
SDL3_REAL="$(python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$SDL3_DYLIB")"
SDL3_ID="$(otool -D "$SDL3_REAL" | tail -n 1 | xargs)"
SDL3_BASE="$(basename "$SDL3_ID")"
cp "$SDL3_REAL" "$STAGE/lib/$SDL3_BASE"
chmod 755 "$STAGE/lib/$SDL3_BASE"
install_name_tool -id "@rpath/$SDL3_BASE" "$STAGE/lib/$SDL3_BASE"
codesign --force --sign - "$STAGE/lib/$SDL3_BASE"

ENET_DEP="$(otool -L "$REPO_ROOT/build/tank_client" | awk '/libenet/ {print $1; exit}')"
ENET_BASE=""
if [ -n "$ENET_DEP" ] && [ -f "$ENET_DEP" ]; then
  ENET_REAL="$(python3 -c "import os,sys; print(os.path.realpath(sys.argv[1]))" "$ENET_DEP")"
  ENET_BASE="$(basename "$ENET_DEP")"
  cp "$ENET_REAL" "$STAGE/lib/$ENET_BASE"
  chmod 755 "$STAGE/lib/$ENET_BASE"
  install_name_tool -id "@rpath/$ENET_BASE" "$STAGE/lib/$ENET_BASE"
  codesign --force --sign - "$STAGE/lib/$ENET_BASE"
fi

for bin in "${BINS[@]}"; do
  install_name_tool -add_rpath "@executable_path/lib" "$STAGE/$bin" 2>/dev/null || true
  SDL_OLD="$(otool -L "$STAGE/$bin" | awk '/libSDL3/ {print $1; exit}')"
  if [ -n "$SDL_OLD" ]; then
    install_name_tool -change "$SDL_OLD" "@rpath/$SDL3_BASE" "$STAGE/$bin"
  fi
  if [ -n "$ENET_DEP" ] && [ -n "$ENET_BASE" ]; then
    ENET_OLD="$(otool -L "$STAGE/$bin" | awk '/libenet/ {print $1; exit}')"
    if [ -n "$ENET_OLD" ]; then
      install_name_tool -change "$ENET_OLD" "@rpath/$ENET_BASE" "$STAGE/$bin"
    fi
  fi
  codesign --force --sign - "$STAGE/$bin"
done

(
  cd "$STAGE"
  shasum -a 256 tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback \
    play.html assets/* build/shaders/* lib/* > SHA256SUMS.txt
)

TARBALL="$DIST_DIR/${PKG_NAME}.tar.gz"
tar -C "$DIST_DIR" -czf "$TARBALL" "$PKG_NAME"
(cd "$DIST_DIR" && shasum -a 256 "$(basename "$TARBALL")" > "${PKG_NAME}.tar.gz.sha256")

echo "=== Verifying macOS arm64 portable bundle ==="
otool -L "$STAGE/tank_client_full" | grep -E "SDL3|enet" || true
"$STAGE/enet_rollback"
ls -lh "$TARBALL" "$DIST_DIR/${PKG_NAME}.tar.gz.sha256"
