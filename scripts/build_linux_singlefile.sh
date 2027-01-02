#!/usr/bin/env bash
# Builds and self-verifies a single-file clickable Linux x86_64 ELF executable
# (zero FUSE / zero tar / zero libz / libc.so.6 only on the stub) from a verified
# Linux release bundle directory produced by scripts/package_release.sh.
#
# Usage:
#   scripts/build_linux_singlefile.sh <extracted_bundle_dir> <output_executable_path>

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <extracted_bundle_dir> <output_executable_path>" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE_DIR="$(readlink -f "$1")"
OUT_BIN="$2"
CC="${CC:-cc}"

if [ ! -d "$BUNDLE_DIR" ] || [ ! -x "$BUNDLE_DIR/tank_client_full" ]; then
  echo "ERROR: bundle directory missing tank_client_full: $BUNDLE_DIR" >&2
  exit 1
fi

WORK_TMP="$(mktemp -d)"
trap 'rm -rf "$WORK_TMP"' EXIT

# 1. Compile the libc-only ELF launcher stub (x86-64-v1 baseline, zero extra libs)
STUB_BIN="$WORK_TMP/selfbundle_stub"
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -march=x86-64 \
  "$REPO_ROOT/third_party/selfbundle_stub.c" -o "$STUB_BIN"
if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "$STUB_BIN" 2>/dev/null || true
fi

# 2. Stage a stripped minimal runtime tree (tank_client_full + lib/ + assets/ + build/shaders/)
STAGE="$WORK_TMP/stage"
mkdir -p "$STAGE/lib" "$STAGE/assets" "$STAGE/build/shaders"
cp "$BUNDLE_DIR/tank_client_full" "$STAGE/tank_client_full"
chmod 0755 "$STAGE/tank_client_full"
for so in "$BUNDLE_DIR/lib/"*.so*; do
  [ -e "$so" ] || continue
  cp "$so" "$STAGE/lib/$(basename "$so")"
  chmod 0755 "$STAGE/lib/$(basename "$so")"
done
cp "$BUNDLE_DIR/assets/"* "$STAGE/assets/"
cp "$BUNDLE_DIR/build/shaders/"*.spv "$STAGE/build/shaders/"

if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "$STAGE/tank_client_full" "$STAGE/lib/"*.so* 2>/dev/null || true
fi

# 3. Pack flat archive + 32-byte NT3DBDL1 trailer with FNV-1a64 integrity hash
mkdir -p "$(dirname "$OUT_BIN")"
python3 - "$STUB_BIN" "$STAGE" "$OUT_BIN" <<'PY'
import os
import stat
import struct
import sys
from pathlib import Path

stub_path = Path(sys.argv[1])
stage_dir = Path(sys.argv[2])
out_path = Path(sys.argv[3])

entries = []
for p in sorted(stage_dir.rglob("*")):
    if p.is_file():
        rel = p.relative_to(stage_dir).as_posix()
        mode = stat.S_IMODE(p.stat().st_mode)
        mode = 0o755 if (mode & 0o111) else 0o644
        data = p.read_bytes()
        entries.append((rel, mode, data))

payload_parts = [struct.pack("<I", len(entries))]
for rel, mode, data in entries:
    rel_b = rel.encode("utf-8")
    payload_parts.append(struct.pack("<IIQ", len(rel_b), mode, len(data)))
    payload_parts.append(rel_b)
    payload_parts.append(data)
payload = b"".join(payload_parts)

h = 14695981039346656037
mask = (1 << 64) - 1
for b in payload:
    h = ((h ^ b) * 1099511628211) & mask

stub = stub_path.read_bytes()
trailer = b"NT3DBDL1" + struct.pack("<QQQ", len(stub), len(payload), h)
out_path.write_bytes(stub + payload + trailer)
os.chmod(out_path, 0o755)
print(f"Packed single-file Linux ELF: {out_path} ({len(stub) + len(payload) + len(trailer)} B, {len(entries)} files, fnv64={h:016x})")
PY

# 4. Self-verify in an isolated directory (simulating ~/Downloads/<single-binary>)
ISO_DL="$WORK_TMP/isolated_downloads"
ISO_CWD="$WORK_TMP/isolated_cwd"
ISO_CACHE="$WORK_TMP/isolated_cache"
mkdir -p "$ISO_DL" "$ISO_CWD" "$ISO_CACHE"
ISO_BIN="$ISO_DL/$(basename "$OUT_BIN")"
cp "$OUT_BIN" "$ISO_BIN"
chmod 0755 "$ISO_BIN"

echo "=== Verifying standalone single-file Linux binary in isolated Downloads dir ==="
LDD_OUT="$(env -u LD_LIBRARY_PATH ldd "$ISO_BIN")"
echo "$LDD_OUT"
if printf '%s\n' "$LDD_OUT" | grep -Eq 'libSDL3|libenet|libfuse|libz|not found'; then
  echo "ERROR: single-file launcher stub has forbidden external shared library dependency!" >&2
  exit 1
fi

INFO_COLD="$(env -u LD_LIBRARY_PATH XDG_CACHE_HOME="$ISO_CACHE" "$ISO_BIN" --bundle-info)"
echo "Cold info: $INFO_COLD"
printf '%s\n' "$INFO_COLD" | grep -q 'cached=false'

# First launch (cold extract) from isolated CWD outside repo
HEADLESS_OUT="$(cd "$ISO_CWD" && env -u LD_LIBRARY_PATH XDG_CACHE_HOME="$ISO_CACHE" "$ISO_BIN" --headless --max-frames:30 2>&1)"
echo "$HEADLESS_OUT"
printf '%s\n' "$HEADLESS_OUT" | grep -q 'Loaded PPO policy:'
printf '%s\n' "$HEADLESS_OUT" | grep -q 'frame=30'
printf '%s\n' "$HEADLESS_OUT" | grep -q 'FNV1a64=[0-9]'

INFO_WARM="$(env -u LD_LIBRARY_PATH XDG_CACHE_HOME="$ISO_CACHE" "$ISO_BIN" --bundle-info)"
echo "Warm info: $INFO_WARM"
printf '%s\n' "$INFO_WARM" | grep -q 'cached=true'

# Second launch (warm cache): offscreen Vulkan capture using bundled duel weights + glTF, writing relative shot into ISO_CWD
(
  cd "$ISO_CWD"
  env -u LD_LIBRARY_PATH XDG_CACHE_HOME="$ISO_CACHE" SDL_VIDEODRIVER=offscreen \
    "$ISO_BIN" --weights:assets/ppo_weights_h256_duel.bin --cam:overview \
    --headless-shot:isolated_shot.ppm --steps:60 --require-gltf
)
python3 "$REPO_ROOT/scripts/verify_ppm.py" "$ISO_CWD/isolated_shot.ppm" --width 1280 --height 720

# Negative control: flip 1 byte in embedded payload and confirm fail-closed integrity rejection
BAD_BIN="$WORK_TMP/corrupted_bundle"
BAD_CACHE="$WORK_TMP/corrupted_cache"
mkdir -p "$BAD_CACHE"
python3 - "$OUT_BIN" "$BAD_BIN" <<'PY'
import os, sys
from pathlib import Path
data = bytearray(Path(sys.argv[1]).read_bytes())
data[len(data) - 64] ^= 0xFF
Path(sys.argv[2]).write_bytes(data)
os.chmod(sys.argv[2], 0o755)
PY
if env -u LD_LIBRARY_PATH XDG_CACHE_HOME="$BAD_CACHE" "$BAD_BIN" --headless --max-frames:5 >/dev/null 2>&1; then
  echo "ERROR: corrupted single-file bundle unexpectedly succeeded!" >&2
  exit 1
fi
echo "Single-file Linux binary self-verification: ALL CHECKS PASSED (cold/warm/isolated CWD/Vulkan+glTF/corruption guard)"
