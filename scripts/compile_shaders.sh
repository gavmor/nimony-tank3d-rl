#!/usr/bin/env bash
# Compiles all GLSL 450 shaders to Vulkan SPIR-V (*.spv), plus optional:
#   - Apple Metal Shading Language (*.msl) when `spirv-cross` is on PATH
#   - Direct3D 12 DXIL (*.dxil) when `spirv-cross` and `dxc` are on PATH

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$REPO_ROOT/build/shaders"
mkdir -p "$OUT_DIR"

SHADERS=(terrain.vert terrain.frag mesh.vert mesh.frag shadow.frag)

for s in "${SHADERS[@]}"; do
  src="$REPO_ROOT/shaders/$s"
  spv="$OUT_DIR/$s.spv"
  if command -v glslc >/dev/null 2>&1; then
    glslc "$src" -o "$spv"
  elif command -v glslangValidator >/dev/null 2>&1; then
    glslangValidator -V "$src" -o "$spv"
  else
    echo "Error: install glslc (shaderc) or glslangValidator (glslang-tools) to compile SPIR-V shaders" >&2
    exit 1
  fi

  if command -v spirv-cross >/dev/null 2>&1; then
    spirv-cross --msl --msl-version 20100 "$spv" --output "$OUT_DIR/$s.msl"
  fi

  DXC_BIN="${DXC:-$(command -v dxc 2>/dev/null || command -v dxc.exe 2>/dev/null || true)}"
  if command -v spirv-cross >/dev/null 2>&1 && [ -n "$DXC_BIN" ]; then
    hlsl="$OUT_DIR/$s.hlsl"
    spirv-cross --hlsl --shader-model 60 "$spv" --output "$hlsl"
    if [[ "$s" == *.vert ]]; then
      "$DXC_BIN" -T vs_6_0 -E main "$hlsl" -Fo "$OUT_DIR/$s.dxil"
    else
      "$DXC_BIN" -T ps_6_0 -E main "$hlsl" -Fo "$OUT_DIR/$s.dxil"
    fi
    rm -f "$hlsl"
  fi
done

ls -lh "$OUT_DIR"
