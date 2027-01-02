#!/usr/bin/env bash
# Packages a portable Windows x86_64 release .zip bundling SDL3.dll, libenet*.dll
# (when dynamically linked), and MinGW runtime DLLs next to the .exe binaries,
# then extracts the .zip into a fresh temp directory to verify:
#   - #23: All 5 non-empty SPIR-V (.spv) AND 5 non-empty DX12 (.dxil) shaders in archive
#   - #37: Recursive PE DLL import closure via objdump -p (or ldd fallback) against a
#          documented Windows system-DLL allowlist + isolated-PATH execution smoke tests
#   - #69: x86_64 CPU ISA baseline (<= x86-64-v3, 0 FMA, 0 AVX-512) + bundle README.txt

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINS=(tank_client tank_client_hud tank_client_audio tank_client_full enet_rollback)
REQUIRED_SHADERS=(terrain.vert terrain.frag mesh.vert mesh.frag shadow.frag)
EXPECTED_CPU_BASELINE="${EXPECTED_CPU_BASELINE:-x86-64-v3}"
PYTHON_BIN="$(command -v python3 || command -v python)"

to_py_path() {
  cygpath -m "$1" 2>/dev/null || printf '%s' "$1"
}

verify_extracted_bundle() {
  local extracted="$1"
  local extracted_py
  extracted_py="$(to_py_path "$extracted")"

  echo "=== Verifying extracted Windows x86_64 bundle: $extracted ==="

  # 1. Verify internal SHA-256 manifest
  (cd "$extracted" && sha256sum -c --quiet SHA256SUMS.txt)
  echo "SHA256SUMS.txt: OK"

  # 2. (#23) Verify all 5 non-empty SPIR-V AND all 5 non-empty DXIL shaders inside extracted archive
  local s
  for s in "${REQUIRED_SHADERS[@]}"; do
    if [ ! -s "$extracted/build/shaders/${s}.spv" ]; then
      echo "ERROR (#23): missing or empty SPIR-V shader in extracted archive: build/shaders/${s}.spv" >&2
      return 1
    fi
    if [ ! -s "$extracted/build/shaders/${s}.dxil" ]; then
      echo "ERROR (#23): missing or empty DXIL shader in extracted archive: build/shaders/${s}.dxil" >&2
      return 1
    fi
  done
  echo "Shaders (#23): OK (5/5 non-empty .spv + 5/5 non-empty .dxil files)"

  # 3. (#37) Verify recursive PE DLL import closure via objdump -p (handles static or dynamic ENet)
  local objdump_bin
  objdump_bin="$(command -v objdump || true)"
  if [ -z "$objdump_bin" ]; then
    echo "ERROR (#37): objdump is required to inspect Windows PE DLL imports" >&2
    return 1
  fi

  "$PYTHON_BIN" - "$extracted_py" "$objdump_bin" "${BINS[@]}" <<'PYEOF'
import os
import re
import subprocess
import sys

root = sys.argv[1]
objdump = sys.argv[2]
bins = [f"{b}.exe" for b in sys.argv[3:]]

# Documented Windows 10/11 OS system DLL allowlist (case-insensitive)
SYSTEM_DLLS = {
    "advapi32.dll", "avrt.dll", "bcrypt.dll", "bcryptprimitives.dll",
    "cfgmgr32.dll", "comctl32.dll", "comdlg32.dll", "crypt32.dll",
    "d3d11.dll", "d3d12.dll", "dbghelp.dll", "dwmapi.dll", "dxgi.dll",
    "gdi32.dll", "hid.dll", "imm32.dll", "iphlpapi.dll", "kernel32.dll",
    "kernelbase.dll", "mmdevapi.dll", "msvcp_win.dll", "msvcrt.dll",
    "netapi32.dll", "ntdll.dll", "ole32.dll", "oleaut32.dll", "opengl32.dll",
    "powrprof.dll", "propsys.dll", "psapi.dll", "rpcrt4.dll", "secur32.dll",
    "setupapi.dll", "shcore.dll", "shell32.dll", "shlwapi.dll", "ucrtbase.dll",
    "user32.dll", "userenv.dll", "uxtheme.dll", "version.dll", "winmm.dll",
    "winspool.drv", "wintrust.dll", "ws2_32.dll", "wsock32.dll",
    "xinput1_4.dll", "xinput9_1_0.dll",
}

def is_system_dll(name_lower: str) -> bool:
    if name_lower in SYSTEM_DLLS:
        return True
    if name_lower.startswith(("api-ms-win-", "ext-ms-win-")):
        return True
    return False

bundled_map = {}
for fn in os.listdir(root):
    full = os.path.join(root, fn)
    if os.path.isfile(full):
        bundled_map[fn.lower()] = full

queue = []
for b in bins:
    full = os.path.join(root, b)
    if not os.path.isfile(full):
        print(f"ERROR (#37): missing executable in extracted bundle: {b}", file=sys.stderr)
        sys.exit(1)
    queue.append((b, full))

visited = set()
missing = []
bundled_used = set()
dll_re = re.compile(r"^\s*DLL Name:\s+(\S+)\s*$")

while queue:
    label, path = queue.pop(0)
    key = label.lower()
    if key in visited:
        continue
    visited.add(key)

    proc = subprocess.run([objdump, "-p", path], capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        print(f"ERROR (#37): objdump -p failed on {label}: {proc.stderr.strip()}", file=sys.stderr)
        sys.exit(1)

    for line in proc.stdout.splitlines():
        m = dll_re.match(line)
        if not m:
            continue
        dll = m.group(1)
        dll_low = dll.lower()
        if is_system_dll(dll_low):
            continue
        if dll_low in bundled_map:
            bundled_used.add(os.path.basename(bundled_map[dll_low]))
            if dll_low not in visited:
                queue.append((os.path.basename(bundled_map[dll_low]), bundled_map[dll_low]))
        else:
            missing.append((label, dll))

if missing:
    for importer, dll in missing:
        print(f"ERROR (#37): {importer} requires non-system DLL '{dll}' not bundled in archive", file=sys.stderr)
    sys.exit(1)

print(
    f"PE DLL import policy (#37): OK (checked {len(visited)} PE binaries; "
    f"bundled non-system DLLs verified: {sorted(bundled_used)})"
)
PYEOF

  # 4. (#69) Verify x86_64 CPU ISA baseline on extracted .exe binaries
  local exe_list=()
  local bin
  for bin in "${BINS[@]}"; do
    exe_list+=("$(to_py_path "$extracted/${bin}.exe")")
  done
  "$PYTHON_BIN" "$(to_py_path "$REPO_ROOT/scripts/check_cpu_baseline.py")" \
    --max-level "$EXPECTED_CPU_BASELINE" --forbid-fma --objdump "$objdump_bin" "${exe_list[@]}"

  # 5. (#37) Run extracted executables with isolated Windows system-only PATH (no /ucrt64/bin!)
  (
    cd "$extracted"
    env PATH="/c/Windows/System32:/c/Windows" ./enet_rollback.exe
    env PATH="/c/Windows/System32:/c/Windows" ./tank_client_full.exe --headless --max-frames:10
  )
  echo "Extracted smoke tests (#37, isolated Windows System32 PATH): OK"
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
MINGW_BIN="${MINGW_BIN:-/ucrt64/bin}"
DIST_DIR="$REPO_ROOT/build/dist"
PKG_NAME="nimony-tank3d-rl-${VERSION}-windows-x86_64"
STAGE="$DIST_DIR/$PKG_NAME"

rm -rf "$STAGE"
mkdir -p "$STAGE/assets" "$STAGE/build/shaders"

for bin in "${BINS[@]}"; do
  if [ -f "$REPO_ROOT/build/${bin}.exe" ]; then
    cp "$REPO_ROOT/build/${bin}.exe" "$STAGE/${bin}.exe"
  elif [ -f "$REPO_ROOT/build/$bin" ]; then
    cp "$REPO_ROOT/build/$bin" "$STAGE/${bin}.exe"
  else
    echo "ERROR: missing compiled binary: $REPO_ROOT/build/${bin}.exe" >&2
    exit 1
  fi
done

cp "$REPO_ROOT/assets/"*.bin "$STAGE/assets/"
if [ -f "$REPO_ROOT/assets/tank.glb" ]; then
  cp "$REPO_ROOT/assets/tank.glb" "$STAGE/assets/"
fi

# (#23) Strictly require all 5 non-empty SPIR-V AND Direct3D 12 DXIL shaders
for s in "${REQUIRED_SHADERS[@]}"; do
  spv="$REPO_ROOT/build/shaders/${s}.spv"
  dxil="$REPO_ROOT/build/shaders/${s}.dxil"
  if [ ! -s "$spv" ]; then
    echo "ERROR (#23): required SPIR-V shader missing or empty: $spv (run REQUIRE_DXIL=1 ./scripts/compile_shaders.sh)" >&2
    exit 1
  fi
  if [ ! -s "$dxil" ]; then
    echo "ERROR (#23): required DXIL shader missing or empty: $dxil (set DXC=/path/to/dxc.exe and run REQUIRE_DXIL=1 ./scripts/compile_shaders.sh)" >&2
    exit 1
  fi
  cp "$spv" "$STAGE/build/shaders/${s}.spv"
  cp "$dxil" "$STAGE/build/shaders/${s}.dxil"
done

cp "$REPO_ROOT/play.html" "$REPO_ROOT/README.md" "$REPO_ROOT/LICENSE" "$STAGE/"

# Bundle runtime DLLs next to executables + transitive non-system DLLs from MINGW_BIN (e.g. libiconv-2.dll for SDL3.dll)
for pat in "SDL3.dll" "libSDL3*.dll" "libenet*.dll" "libgcc_s_seh-1.dll" "libstdc++-6.dll" "libwinpthread-1.dll"; do
  for dll in "$MINGW_BIN"/$pat; do
    if [ -f "$dll" ]; then
      cp "$dll" "$STAGE/"
    fi
  done
done
if command -v objdump >/dev/null 2>&1; then
  added=1
  while [ "$added" -eq 1 ]; do
    added=0
    for pe in "$STAGE"/*.exe "$STAGE"/*.dll; do
      [ -f "$pe" ] || continue
      while IFS= read -r dep; do
        [ -n "$dep" ] || continue
        if [ ! -f "$STAGE/$dep" ] && [ -f "$MINGW_BIN/$dep" ]; then
          cp "$MINGW_BIN/$dep" "$STAGE/$dep"
          added=1
        fi
      done < <(objdump -p "$pe" 2>/dev/null | sed -n 's/^[[:space:]]*DLL Name:[[:space:]]*//p' | tr -d '\r')
    done
  done
fi

# (#69) Generate concise bundle README.txt documenting CPU baseline & runtime prerequisites
cat << EOF > "$STAGE/README.txt"
nimony-tank3d-rl ${VERSION} (Windows x86_64 Vulkan / Direct3D 12)
==================================================================

Quick Start:
  tank_client_full.exe              # Full 3D Vulkan/DX12 client (Dear ImGui HUD + audio)
  tank_client_full.exe --headless   # Deterministic headless simulation
  play.html                         # Standalone 3D WebGL browser racer (no install)

Minimum CPU / ISA Requirement (x86_64):
  - Required CPU baseline: ${EXPECTED_CPU_BASELINE} (AVX2, BMI1, BMI2, LZCNT, MOVBE;
    Intel Haswell 2013+ / AMD Excavator 2015+ or newer x86_64 CPU).
  - Compiled with Nimony --cpuPreset:${EXPECTED_CPU_BASELINE} and -ffp-contract=off
    for bit-exact IEEE-754 physics (0 FMA instructions, 0 AVX-512 instructions).
  - This requirement comes from the shipped Nimony executables; bundled SDL3.dll
    uses runtime CPU dispatch for AVX2 blitters.
  - To build from source for older x86_64 CPUs without AVX2/BMI2, omit
    --cpuPreset:x86-64-v3 (or set C_PRESET="") when compiling.

Runtime Dependencies & System Prerequisites:
  - Bundled beside the .exe files: SDL3.dll and MinGW UCRT64 runtime DLLs
    (ENet is statically linked or bundled if dynamically linked).
  - System requirements: 64-bit Windows 10/11 with Direct3D 12 or Vulkan 1.1+ GPU driver.
  - Verify bundle integrity: sha256sum -c SHA256SUMS.txt
EOF

(
  cd "$STAGE"
  sha256sum *.exe *.dll play.html README.txt assets/* build/shaders/* > SHA256SUMS.txt
)

ZIP_PATH="$DIST_DIR/${PKG_NAME}.zip"
DIST_PY="$(to_py_path "$DIST_DIR")"
ZIP_PY="$(to_py_path "$ZIP_PATH")"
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

# Extract .zip into a fresh temporary directory and verify end-to-end
VERIFY_DIR="$(mktemp -d)"
trap 'rm -rf "$VERIFY_DIR"' EXIT
VERIFY_PY="$(to_py_path "$VERIFY_DIR")"
"$PYTHON_BIN" -c "
import sys, zipfile
with zipfile.ZipFile(sys.argv[1], 'r') as zf:
    zf.extractall(sys.argv[2])
" "$ZIP_PY" "$VERIFY_PY"

verify_extracted_bundle "$VERIFY_DIR/$PKG_NAME"
ls -lh "$ZIP_PATH" "$DIST_DIR/${PKG_NAME}.zip.sha256"
