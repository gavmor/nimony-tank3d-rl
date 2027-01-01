#!/usr/bin/env bash
# Packages a portable Linux x86_64 release tarball bundling libSDL3.so.0 and
# libenet.so.7 under lib/ with `$ORIGIN/lib` RPATH so extracted binaries run
# directly on any modern Linux desktop with Vulkan (Wayland or X11).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-dev}"
SDL3_PREFIX="${SDL3_PREFIX:-$HOME/sdl3}"
DIST_DIR="$REPO_ROOT/build/dist"
PKG_NAME="nimony-tank3d-rl-${VERSION}-linux-x86_64"
STAGE="$DIST_DIR/$PKG_NAME"

rm -rf "$STAGE"
mkdir -p "$STAGE/lib" "$STAGE/assets" "$STAGE/build/shaders"

# Binaries & libraries
for bin in tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback; do
  cp "$REPO_ROOT/build/$bin" "$STAGE/$bin"
  chmod +x "$STAGE/$bin"
done
cp "$REPO_ROOT/build/libtank3d_env.so" "$STAGE/libtank3d_env.so"

# Runtime assets, SPIR-V shaders, standalone browser racer & docs
cp "$REPO_ROOT/assets/ppo_weights_h48.bin" "$STAGE/assets/"
if [ -f "$REPO_ROOT/assets/tank.glb" ]; then
  cp "$REPO_ROOT/assets/tank.glb" "$STAGE/assets/"
fi
cp "$REPO_ROOT/build/shaders/"*.spv "$STAGE/build/shaders/"
cp "$REPO_ROOT/play.html" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$STAGE/"

# Bundle libSDL3.so.0 + libenet.so.7 so users need zero manual C/C++ dep builds
SDL3_SO="$(readlink -f "$SDL3_PREFIX/lib/libSDL3.so.0")"
cp "$SDL3_SO" "$STAGE/lib/libSDL3.so.0"

ENET_SO="$(ldd "$REPO_ROOT/build/tank_client" | awk '/libenet\.so/ {print $3; exit}')"
if [ -n "$ENET_SO" ] && [ -f "$ENET_SO" ]; then
  cp "$(readlink -f "$ENET_SO")" "$STAGE/lib/$(basename "$ENET_SO")"
fi

# Rewrite RPATH to $ORIGIN/lib so binaries never reference CI/builder paths
if command -v patchelf >/dev/null 2>&1; then
  for bin in tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback; do
    patchelf --set-rpath '$ORIGIN/lib' "$STAGE/$bin"
  done
else
  echo "WARNING: patchelf not found; install patchelf for portable \$ORIGIN/lib RPATH" >&2
fi

# Generate SHA256SUMS inside package
(
  cd "$STAGE"
  sha256sum tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback \
    libtank3d_env.so play.html assets/* build/shaders/*.spv lib/* > SHA256SUMS.txt
)

TARBALL="$DIST_DIR/${PKG_NAME}.tar.gz"
tar -C "$DIST_DIR" -czf "$TARBALL" "$PKG_NAME"
(cd "$DIST_DIR" && sha256sum "$(basename "$TARBALL")" > "${PKG_NAME}.tar.gz.sha256")

# Smoke-test extracted package with empty LD_LIBRARY_PATH to prove portability
echo "=== Smoke-testing portable release package ==="
(
  cd "$STAGE"
  ldd ./tank_client_full | grep -E "libSDL3|libenet"
  env -u LD_LIBRARY_PATH SDL_VIDEODRIVER=offscreen ./tank_client_full \
    --cam:overview --headless-shot:/tmp/pkg_smoke.ppm --steps:60
  rm -f /tmp/pkg_smoke.ppm imgui.ini
)

ls -lh "$TARBALL" "$DIST_DIR/${PKG_NAME}.tar.gz.sha256"
