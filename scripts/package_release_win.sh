#!/usr/bin/env bash
# Packages a portable Windows x86_64 release .zip bundling SDL3.dll, libenet*.dll,
# and MinGW runtime DLLs next to the .exe binaries.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-dev}"
MINGW_BIN="${MINGW_BIN:-/ucrt64/bin}"
DIST_DIR="$REPO_ROOT/build/dist"
PKG_NAME="nimony-tank3d-rl-${VERSION}-windows-x86_64"
STAGE="$DIST_DIR/$PKG_NAME"

rm -rf "$STAGE"
mkdir -p "$STAGE/assets" "$STAGE/build/shaders"

BINS=(tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback)
for bin in "${BINS[@]}"; do
  if [ -f "$REPO_ROOT/build/${bin}.exe" ]; then
    cp "$REPO_ROOT/build/${bin}.exe" "$STAGE/${bin}.exe"
  else
    cp "$REPO_ROOT/build/$bin" "$STAGE/${bin}.exe"
  fi
done

cp "$REPO_ROOT/assets/"*.bin "$STAGE/assets/"
if [ -f "$REPO_ROOT/assets/tank.glb" ]; then
  cp "$REPO_ROOT/assets/tank.glb" "$STAGE/assets/"
fi
cp "$REPO_ROOT/build/shaders/"*.spv "$STAGE/build/shaders/"
if ls "$REPO_ROOT/build/shaders/"*.dxil >/dev/null 2>&1; then
  cp "$REPO_ROOT/build/shaders/"*.dxil "$STAGE/build/shaders/"
fi
cp "$REPO_ROOT/play.html" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$STAGE/"

# Bundle runtime DLLs next to executables
for pat in "SDL3.dll" "libSDL3*.dll" "libenet*.dll" "libgcc_s_seh-1.dll" "libstdc++-6.dll" "libwinpthread-1.dll"; do
  for dll in "$MINGW_BIN"/$pat; do
    if [ -f "$dll" ]; then
      cp "$dll" "$STAGE/"
    fi
  done
done

(
  cd "$STAGE"
  sha256sum *.exe *.dll play.html assets/* build/shaders/* > SHA256SUMS.txt
)

ZIP_PATH="$DIST_DIR/${PKG_NAME}.zip"
PYTHON_BIN="$(command -v python3 || command -v python)"
DIST_PY="$(cygpath -m "$DIST_DIR" 2>/dev/null || printf '%s' "$DIST_DIR")"
ZIP_PY="$(cygpath -m "$ZIP_PATH" 2>/dev/null || printf '%s' "$ZIP_PATH")"
"$PYTHON_BIN" -c "
import os, sys, zipfile
dist_dir, pkg_name, out_zip = sys.argv[1], sys.argv[2], sys.argv[3]
root = os.path.join(dist_dir, pkg_name)
with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            arc = os.path.relpath(full, dist_dir)
            zf.write(full, arc)
" "$DIST_PY" "$PKG_NAME" "$ZIP_PY"

(cd "$DIST_DIR" && sha256sum "$(basename "$ZIP_PATH")" > "${PKG_NAME}.zip.sha256")

echo "=== Verifying Windows x86_64 portable bundle ==="
"$STAGE/enet_rollback.exe"
ls -lh "$ZIP_PATH" "$DIST_DIR/${PKG_NAME}.zip.sha256"
