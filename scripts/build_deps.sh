#!/usr/bin/env bash
# Builds pinned native client dependencies into $SDL3_PREFIX and $DEPS_DIR:
#   - SDL 3.4.22 (Linux Wayland/X11/Vulkan, macOS Metal, or preinstalled MSYS2 SDL3 on Windows)
#   - Dear ImGui v1.93.1 + ImPlot v1.1 + imgui_impl_sdl3 + imgui_impl_sdlgpu3 -> libimgui_sdl3.a
#   - miniaudio 0.11.26 + third_party/miniaudio_shim.c                        -> libminiaudio_tank.a
#   - cgltf v1.15 + third_party/cgltf_shim.c                                  -> libgltf_tank.a

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNAME_S="$(uname -s)"
SDL3_VER="3.4.22"
IMGUI_VER="1.93.1"
IMPLOT_VER="1.1"
MINIAUDIO_VER="0.11.26"
CGLTF_VER="1.15"

if [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; then
  SDL3_PREFIX="${SDL3_PREFIX:-/ucrt64}"
  if command -v cygpath >/dev/null 2>&1; then
    REPO_ROOT="$(cygpath -m "$REPO_ROOT")"
    SDL3_PREFIX="$(cygpath -m "$SDL3_PREFIX")"
    DEPS_DIR="$(cygpath -m "${DEPS_DIR:-$HOME/deps}")"
    WORK_DIR="$(cygpath -m "${WORK_DIR:-/tmp/tank3d-deps-build}")"
  fi
else
  SDL3_PREFIX="${SDL3_PREFIX:-$HOME/sdl3}"
fi
DEPS_DIR="${DEPS_DIR:-$HOME/deps}"
DEPS_LIB="$DEPS_DIR/lib"
WORK_DIR="${WORK_DIR:-/tmp/tank3d-deps-build}"

if [ "$UNAME_S" = "Darwin" ]; then
  NPROC="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  CC_BIN="${CC:-clang}"
  CXX_BIN="${CXX:-clang++}"
  SDL3_LIB_CHECK="$SDL3_PREFIX/lib/libSDL3.dylib"
  TAR_FLAG=""
elif [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; then
  NPROC="$(nproc 2>/dev/null || echo 4)"
  CC_BIN="${CC:-gcc}"
  CXX_BIN="${CXX:-g++}"
  SDL3_LIB_CHECK="$SDL3_PREFIX/lib/libSDL3.dll.a"
  TAR_FLAG="--force-local"
else
  NPROC="$(nproc 2>/dev/null || echo 4)"
  CC_BIN="${CC:-gcc}"
  CXX_BIN="${CXX:-g++}"
  SDL3_LIB_CHECK="$SDL3_PREFIX/lib/libSDL3.so"
  TAR_FLAG=""
fi

mkdir -p "$SDL3_PREFIX" "$DEPS_DIR/imgui" "$DEPS_DIR/implot" "$DEPS_DIR/miniaudio" "$DEPS_DIR/cgltf" "$DEPS_DIR/include" "$DEPS_LIB" "$WORK_DIR"

# 1. Build SDL 3.4.22 if not already installed in $SDL3_PREFIX
if [ ! -f "$SDL3_LIB_CHECK" ] && [ ! -f "$SDL3_PREFIX/include/SDL3/SDL.h" ]; then
  echo "=== Building SDL $SDL3_VER ($UNAME_S) -> $SDL3_PREFIX ==="
  curl -fsSL "https://github.com/libsdl-org/SDL/releases/download/release-${SDL3_VER}/SDL3-${SDL3_VER}.tar.gz" \
    -o "$WORK_DIR/SDL3.tar.gz"
  rm -rf "$WORK_DIR/SDL3-${SDL3_VER}" "$WORK_DIR/sdl3-build"
  tar $TAR_FLAG -xzf "$WORK_DIR/SDL3.tar.gz" -C "$WORK_DIR"
  CMAKE_EXTRA=()
  if [ "$UNAME_S" = "Darwin" ]; then
    CMAKE_EXTRA+=(-DSDL_METAL=ON -DSDL_GPU=ON -DSDL_OFFSCREEN=ON -DSDL_AUDIO=OFF)
  elif [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; then
    CMAKE_EXTRA+=(-DSDL_VULKAN=ON -DSDL_DIRECTX=ON -DSDL_GPU=ON -DSDL_AUDIO=OFF)
  else
    CMAKE_EXTRA+=(-DSDL_VULKAN=ON -DSDL_GPU=ON -DSDL_WAYLAND=ON -DSDL_X11=ON -DSDL_OFFSCREEN=ON -DSDL_AUDIO=OFF)
  fi
  cmake -S "$WORK_DIR/SDL3-${SDL3_VER}" -B "$WORK_DIR/sdl3-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$SDL3_PREFIX" \
    -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF \
    "${CMAKE_EXTRA[@]}"
  cmake --build "$WORK_DIR/sdl3-build" -j "$NPROC"
  cmake --install "$WORK_DIR/sdl3-build"
else
  echo "=== SDL3 already present at $SDL3_PREFIX ==="
fi

# 2. Fetch Dear ImGui v1.93.1 + ImPlot v1.1 & compile static libimgui_sdl3.a
if [ ! -f "$DEPS_DIR/imgui/src/imgui.h" ]; then
  echo "=== Fetching Dear ImGui v$IMGUI_VER ==="
  curl -fsSL "https://github.com/ocornut/imgui/archive/refs/tags/v${IMGUI_VER}.tar.gz" \
    -o "$WORK_DIR/imgui.tar.gz"
  rm -rf "$WORK_DIR/imgui-${IMGUI_VER}" "$DEPS_DIR/imgui/src"
  tar $TAR_FLAG -xzf "$WORK_DIR/imgui.tar.gz" -C "$WORK_DIR"
  mv "$WORK_DIR/imgui-${IMGUI_VER}" "$DEPS_DIR/imgui/src"
fi

if [ ! -f "$DEPS_DIR/implot/src/implot.h" ]; then
  echo "=== Fetching ImPlot v$IMPLOT_VER ==="
  curl -fsSL "https://github.com/epezent/implot/archive/refs/tags/v${IMPLOT_VER}.tar.gz" \
    -o "$WORK_DIR/implot.tar.gz"
  rm -rf "$WORK_DIR/implot-${IMPLOT_VER}" "$DEPS_DIR/implot/src"
  tar $TAR_FLAG -xzf "$WORK_DIR/implot.tar.gz" -C "$WORK_DIR"
  mv "$WORK_DIR/implot-${IMPLOT_VER}" "$DEPS_DIR/implot/src"
fi

echo "=== Building libimgui_sdl3.a (Dear ImGui + ImPlot) -> $DEPS_LIB ==="
IMGUI_SRC="$DEPS_DIR/imgui/src"
IMPLOT_SRC="$DEPS_DIR/implot/src"
CXXFLAGS="-O2 -std=c++17 -I$IMGUI_SRC -I$IMGUI_SRC/backends -I$IMPLOT_SRC -I$SDL3_PREFIX/include"
compile_if_missing() {
  local src="$1"
  local obj="$2"
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
    "$CXX_BIN" $CXXFLAGS -c "$src" -o "$obj"
  fi
}
compile_if_missing "$IMGUI_SRC/imgui.cpp" "$WORK_DIR/imgui.o"
compile_if_missing "$IMGUI_SRC/imgui_draw.cpp" "$WORK_DIR/imgui_draw.o"
compile_if_missing "$IMGUI_SRC/imgui_tables.cpp" "$WORK_DIR/imgui_tables.o"
compile_if_missing "$IMGUI_SRC/imgui_widgets.cpp" "$WORK_DIR/imgui_widgets.o"
compile_if_missing "$IMGUI_SRC/backends/imgui_impl_sdl3.cpp" "$WORK_DIR/imgui_impl_sdl3.o"
compile_if_missing "$IMGUI_SRC/backends/imgui_impl_sdlgpu3.cpp" "$WORK_DIR/imgui_impl_sdlgpu3.o"
compile_if_missing "$IMPLOT_SRC/implot.cpp" "$WORK_DIR/implot.o"
compile_if_missing "$IMPLOT_SRC/implot_items.cpp" "$WORK_DIR/implot_items.o"
"$CXX_BIN" $CXXFLAGS -c "$REPO_ROOT/third_party/cimgui_sdl3.cpp" -o "$WORK_DIR/cimgui_sdl3.o"
ar rcs "$DEPS_LIB/libimgui_sdl3.a" \
  "$WORK_DIR/imgui.o" "$WORK_DIR/imgui_draw.o" "$WORK_DIR/imgui_tables.o" \
  "$WORK_DIR/imgui_widgets.o" "$WORK_DIR/imgui_impl_sdl3.o" \
  "$WORK_DIR/imgui_impl_sdlgpu3.o" "$WORK_DIR/implot.o" "$WORK_DIR/implot_items.o" \
  "$WORK_DIR/cimgui_sdl3.o"

# 3. Fetch miniaudio 0.11.26 & compile static libminiaudio_tank.a
if [ ! -f "$DEPS_DIR/miniaudio/miniaudio.h" ]; then
  echo "=== Fetching miniaudio $MINIAUDIO_VER ==="
  curl -fsSL "https://raw.githubusercontent.com/mackron/miniaudio/${MINIAUDIO_VER}/miniaudio.h" \
    -o "$DEPS_DIR/miniaudio/miniaudio.h"
fi

echo "=== Building libminiaudio_tank.a -> $DEPS_LIB ==="
"$CC_BIN" -O2 -I"$DEPS_DIR/miniaudio" -c "$REPO_ROOT/third_party/miniaudio_shim.c" -o "$WORK_DIR/miniaudio_shim.o"
ar rcs "$DEPS_LIB/libminiaudio_tank.a" "$WORK_DIR/miniaudio_shim.o"

# 4. Fetch cgltf 1.15 & compile static libgltf_tank.a
if [ ! -f "$DEPS_DIR/cgltf/cgltf.h" ]; then
  echo "=== Fetching cgltf v$CGLTF_VER ==="
  curl -fsSL "https://raw.githubusercontent.com/jkuhlmann/cgltf/v${CGLTF_VER}/cgltf.h" \
    -o "$DEPS_DIR/cgltf/cgltf.h"
fi

echo "=== Building libgltf_tank.a -> $DEPS_LIB ==="
"$CC_BIN" -O2 -I"$DEPS_DIR/cgltf" -c "$REPO_ROOT/third_party/cgltf_shim.c" -o "$WORK_DIR/cgltf_shim.o"
ar rcs "$DEPS_LIB/libgltf_tank.a" "$WORK_DIR/cgltf_shim.o"

# 5. On Windows (MSYS2), compile ENet v1.3.18 directly into static libenet.a
if [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; then
  ENET_VER="1.3.18"
  if [ ! -f "$DEPS_LIB/libenet.a" ] || [ ! -f "$DEPS_DIR/include/enet/enet.h" ]; then
    echo "=== Building static ENet v$ENET_VER -> $DEPS_LIB/libenet.a ==="
    curl -fsSL "https://github.com/lsalzman/enet/archive/refs/tags/v${ENET_VER}.tar.gz" \
      -o "$WORK_DIR/enet.tar.gz"
    rm -rf "$WORK_DIR/enet-${ENET_VER}" "$WORK_DIR/enet-obj"
    tar $TAR_FLAG -xzf "$WORK_DIR/enet.tar.gz" -C "$WORK_DIR"
    mkdir -p "$WORK_DIR/enet-obj" "$DEPS_DIR/include"
    cp -r "$WORK_DIR/enet-${ENET_VER}/include/enet" "$DEPS_DIR/include/"
    ENET_OBJS=()
    for src in callbacks.c compress.c host.c list.c packet.c peer.c protocol.c win32.c; do
      obj="$WORK_DIR/enet-obj/${src%.c}.o"
      "$CC_BIN" -O2 -I"$WORK_DIR/enet-${ENET_VER}/include" -c "$WORK_DIR/enet-${ENET_VER}/$src" -o "$obj"
      ENET_OBJS+=("$obj")
    done
    ar rcs "$DEPS_LIB/libenet.a" "${ENET_OBJS[@]}"
  fi
fi

ls -lh "$DEPS_LIB/libimgui_sdl3.a" "$DEPS_LIB/libminiaudio_tank.a" "$DEPS_LIB/libgltf_tank.a"
echo "=== Dependencies ready ($UNAME_S) ==="
