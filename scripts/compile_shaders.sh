#!/usr/bin/env bash
# Compiles all GLSL 450 shaders to Vulkan SPIR-V (*.spv), plus:
#   - Apple Metal Shading Language (*.msl) via `spirv-cross` (required on macOS CI or with --require-msl / REQUIRE_MSL=1)
#   - Direct3D 12 DXIL (*.dxil) via `spirv-cross` + `dxc` (required on Windows CI or with --require-dxil / REQUIRE_DXIL=1)
# Bash 3.2 compatible (macOS default /bin/bash).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${SHADER_OUT_DIR:-$REPO_ROOT/build/shaders}"
mkdir -p "$OUT_DIR"

HOST_OS="$(uname -s)"
REQ_MSL="${REQUIRE_MSL:-}"
REQ_DXIL="${REQUIRE_DXIL:-}"

for arg in "$@"; do
  case "$arg" in
    --require-msl)  REQ_MSL=1 ;;
    --require-dxil) REQ_DXIL=1 ;;
    --help|-h)
      echo "Usage: $0 [--require-msl] [--require-dxil]"
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

# Auto-require platform-advertised shader formats in CI / release builds
if [ -z "$REQ_MSL" ]; then
  if [ "${CI:-}" = "true" ] || [ "${RELEASE_BUILD:-0}" = "1" ]; then
    case "$HOST_OS" in
      Darwin) REQ_MSL=1 ;;
      *)      REQ_MSL=0 ;;
    esac
  else
    REQ_MSL=0
  fi
fi

if [ -z "$REQ_DXIL" ]; then
  if [ "${CI:-}" = "true" ] || [ "${RELEASE_BUILD:-0}" = "1" ]; then
    case "$HOST_OS" in
      MINGW*|MSYS*|CYGWIN*) REQ_DXIL=1 ;;
      *)                    REQ_DXIL=0 ;;
    esac
  else
    REQ_DXIL=0
  fi
fi

# Resolve required and optional shader compilers upfront
SPV_COMPILER=""
if command -v glslc >/dev/null 2>&1; then
  SPV_COMPILER="glslc"
elif command -v glslangValidator >/dev/null 2>&1; then
  SPV_COMPILER="glslangValidator"
else
  echo "Error: install glslc (shaderc) or glslangValidator (glslang-tools) to compile SPIR-V shaders" >&2
  exit 1
fi

HAS_SPIRV_CROSS=0
if command -v spirv-cross >/dev/null 2>&1; then
  HAS_SPIRV_CROSS=1
fi

DXC_BIN="${DXC:-$(command -v dxc 2>/dev/null || command -v dxc.exe 2>/dev/null || true)}"
HAS_DXC=0
if [ -n "$DXC_BIN" ] && { [ -x "$DXC_BIN" ] || command -v "$DXC_BIN" >/dev/null 2>&1; }; then
  HAS_DXC=1
fi

if [ "$REQ_MSL" = "1" ] && [ "$HAS_SPIRV_CROSS" != "1" ]; then
  echo "Error: MSL shaders are required (REQUIRE_MSL=1) but spirv-cross was not found on PATH" >&2
  exit 1
fi

if [ "$REQ_DXIL" = "1" ]; then
  if [ "$HAS_SPIRV_CROSS" != "1" ]; then
    echo "Error: DXIL shaders are required (REQUIRE_DXIL=1) but spirv-cross was not found on PATH" >&2
    exit 1
  fi
  if [ "$HAS_DXC" != "1" ]; then
    echo "Error: DXIL shaders are required (REQUIRE_DXIL=1) but dxc was not found (set DXC=/path/to/dxc.exe)" >&2
    exit 1
  fi
fi

SHADERS=(terrain.vert terrain.frag mesh.vert mesh.frag shadow.frag)

# Remove stale outputs before compiling so old files cannot satisfy completeness checks
for s in "${SHADERS[@]}"; do
  rm -f "$OUT_DIR/$s.spv" "$OUT_DIR/$s.msl" "$OUT_DIR/$s.dxil" "$OUT_DIR/$s.hlsl"
done

for s in "${SHADERS[@]}"; do
  src="$REPO_ROOT/shaders/$s"
  if [ ! -f "$src" ]; then
    echo "Error: missing GLSL shader source: $src" >&2
    exit 1
  fi

  spv="$OUT_DIR/$s.spv"
  if [ "$SPV_COMPILER" = "glslc" ]; then
    glslc "$src" -o "$spv"
  else
    glslangValidator -V "$src" -o "$spv"
  fi

  if [ ! -s "$spv" ]; then
    echo "Error: failed to generate non-empty SPIR-V shader: $spv" >&2
    exit 1
  fi

  if [ "$HAS_SPIRV_CROSS" = "1" ]; then
    msl="$OUT_DIR/$s.msl"
    spirv-cross --msl --msl-version 20100 "$spv" --output "$msl"
    if [ ! -s "$msl" ]; then
      echo "Error: failed to generate non-empty MSL shader: $msl" >&2
      exit 1
    fi
  fi

  if [ "$HAS_SPIRV_CROSS" = "1" ] && [ "$HAS_DXC" = "1" ]; then
    hlsl="$OUT_DIR/$s.hlsl"
    dxil="$OUT_DIR/$s.dxil"
    spirv-cross --hlsl --shader-model 60 "$spv" --output "$hlsl"
    case "$s" in
      *.vert) "$DXC_BIN" -T vs_6_0 -E main "$hlsl" -Fo "$dxil" ;;
      *)      "$DXC_BIN" -T ps_6_0 -E main "$hlsl" -Fo "$dxil" ;;
    esac
    rm -f "$hlsl"
    if [ ! -s "$dxil" ]; then
      echo "Error: failed to generate non-empty DXIL shader: $dxil" >&2
      exit 1
    fi
  fi
done

# Final strict artifact completeness check across all 5 shaders
for s in "${SHADERS[@]}"; do
  if [ ! -s "$OUT_DIR/$s.spv" ]; then
    echo "Error: required SPIR-V shader missing or empty: $OUT_DIR/$s.spv" >&2
    exit 1
  fi
  if [ "$REQ_MSL" = "1" ] && [ ! -s "$OUT_DIR/$s.msl" ]; then
    echo "Error: required MSL shader missing or empty: $OUT_DIR/$s.msl" >&2
    exit 1
  fi
  if [ "$REQ_DXIL" = "1" ] && [ ! -s "$OUT_DIR/$s.dxil" ]; then
    echo "Error: required DXIL shader missing or empty: $OUT_DIR/$s.dxil" >&2
    exit 1
  fi
done

ls -lh "$OUT_DIR"
