#!/usr/bin/env bash
# Builds pinned native client dependencies into $SDL3_PREFIX and $DEPS_DIR:
#   - SDL 3.4.22 (Linux Wayland/X11/Vulkan, macOS Metal, or preinstalled MSYS2 SDL3 on Windows)
#   - Dear ImGui v1.93.1 + imgui_impl_sdl3 + imgui_impl_sdlgpu3 -> libimgui_sdl3.a
#   - miniaudio 0.11.26 + third_party/miniaudio_shim.c         -> libminiaudio_tank.a
#   - cgltf v1.15 + third_party/cgltf_shim.c                   -> libgltf_tank.a
#   - ENet v1.3.18 (Windows MSYS2 only)                        -> libenet.a
#
# Supply-chain integrity (#24): every direct download is verified against
# scripts/trusted_digests.sha256 via scripts/verify_sha256.sh before extraction,
# copy, or compilation.
# Completeness & version checks (#105): partial or wrong-version prefixes trigger
# rebuild; a complete pinned prefix reuses offline with zero network requests.
# Early host preflight (#106): checks required host tools before creating
# directories or initiating downloads.
# Note on cgltf: upstream cgltf.h defines no C preprocessor version macro (only a
# docblock comment), so identity is verified via a .pin-version marker alongside
# the header comment, or by matching the pinned SHA-256 digest of cgltf-v1.15.h.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNAME_S="$(uname -s)"
SDL3_VER="3.4.22"
IMGUI_VER="1.93.1"
MINIAUDIO_VER="0.11.26"
CGLTF_VER="1.15"
ENET_VER="1.3.18"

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

VERIFY_SHA256="$REPO_ROOT/scripts/verify_sha256.sh"
CHECK_PREREQS="$REPO_ROOT/scripts/check_prereqs.sh"

# Issue #106: fail early before creating directories or initiating downloads.
SDL3_PREFIX="$SDL3_PREFIX" DEPS_DIR="$DEPS_DIR" "$CHECK_PREREQS" deps

if [ "$UNAME_S" = "Darwin" ]; then
  NPROC="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  CC_BIN="${CC:-$(command -v clang >/dev/null 2>&1 && echo clang || echo cc)}"
  CXX_BIN="${CXX:-$(command -v clang++ >/dev/null 2>&1 && echo clang++ || echo c++)}"
  SDL3_LIB_CHECK="$SDL3_PREFIX/lib/libSDL3.dylib"
  TAR_FLAG=""
elif [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; then
  NPROC="$(nproc 2>/dev/null || echo 4)"
  CC_BIN="${CC:-$(command -v gcc >/dev/null 2>&1 && echo gcc || { command -v clang >/dev/null 2>&1 && echo clang || echo cc; })}"
  CXX_BIN="${CXX:-$(command -v g++ >/dev/null 2>&1 && echo g++ || { command -v clang++ >/dev/null 2>&1 && echo clang++ || echo c++; })}"
  SDL3_LIB_CHECK="$SDL3_PREFIX/lib/libSDL3.dll.a"
  TAR_FLAG="--force-local"
else
  NPROC="$(nproc 2>/dev/null || echo 4)"
  CC_BIN="${CC:-$(command -v gcc >/dev/null 2>&1 && echo gcc || { command -v clang >/dev/null 2>&1 && echo clang || echo cc; })}"
  CXX_BIN="${CXX:-$(command -v g++ >/dev/null 2>&1 && echo g++ || { command -v clang++ >/dev/null 2>&1 && echo clang++ || echo c++; })}"
  SDL3_LIB_CHECK="$SDL3_PREFIX/lib/libSDL3.so"
  TAR_FLAG=""
fi

# Issue #24: download to a temporary file and verify SHA-256 before extraction/copy.
download_and_verify() {
  local artifact="$1"
  local url="$2"
  local dest="$3"
  local tmp="${dest}.download.$$"
  rm -f "$tmp"
  curl -fsSL "$url" -o "$tmp"
  if ! "$VERIFY_SHA256" --rm-on-fail "$artifact" "$tmp"; then
    rm -f "$tmp"
    echo "ERROR: refusing to use unverified download for $artifact ($url)" >&2
    exit 1
  fi
  mv -f "$tmp" "$dest"
}

detect_sdl3_version() {
  local hdr="$1"
  [ -f "$hdr" ] || return 1
  awk '
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+SDL_MAJOR_VERSION[[:space:]]+[0-9]+/ { maj = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+SDL_MINOR_VERSION[[:space:]]+[0-9]+/ { min = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+SDL_MICRO_VERSION[[:space:]]+[0-9]+/ { mic = $3 }
    END {
      if (maj != "" && min != "" && mic != "") {
        printf "%s.%s.%s\n", maj, min, mic
      }
    }
  ' "$hdr"
}

detect_imgui_version() {
  local hdr="$1"
  [ -f "$hdr" ] || return 1
  awk '
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+IMGUI_VERSION[[:space:]]+"/ {
      if (match($0, /"[^"]+"/)) {
        print substr($0, RSTART + 1, RLENGTH - 2)
        exit
      }
    }
  ' "$hdr"
}

detect_miniaudio_version() {
  local hdr="$1"
  [ -f "$hdr" ] || return 1
  awk '
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+MA_VERSION_MAJOR[[:space:]]+[0-9]+/ { maj = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+MA_VERSION_MINOR[[:space:]]+[0-9]+/ { min = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+MA_VERSION_REVISION[[:space:]]+[0-9]+/ { rev = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+MA_VERSION_STRING[[:space:]]+"/ {
      if (match($0, /"[^"]+"/)) {
        lit = substr($0, RSTART + 1, RLENGTH - 2)
      }
    }
    END {
      if (maj != "" && min != "" && rev != "") {
        printf "%s.%s.%s\n", maj, min, rev
      } else if (lit != "") {
        print lit
      }
    }
  ' "$hdr"
}

detect_cgltf_comment_version() {
  local hdr="$1"
  [ -f "$hdr" ] || return 1
  awk '
    NR <= 30 && /Version:[[:space:]]*[0-9]+(\.[0-9]+)+/ {
      if (match($0, /[0-9]+(\.[0-9]+)+/)) {
        print substr($0, RSTART, RLENGTH)
        exit
      }
    }
  ' "$hdr"
}

detect_enet_version() {
  local hdr="$1"
  [ -f "$hdr" ] || return 1
  awk '
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+ENET_VERSION_MAJOR[[:space:]]+[0-9]+/ { maj = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+ENET_VERSION_MINOR[[:space:]]+[0-9]+/ { min = $3 }
    /^[[:space:]]*#[[:space:]]*define[[:space:]]+ENET_VERSION_PATCH[[:space:]]+[0-9]+/ { pat = $3 }
    END {
      if (maj != "" && min != "" && pat != "") {
        printf "%s.%s.%s\n", maj, min, pat
      }
    }
  ' "$hdr"
}

mkdir -p "$SDL3_PREFIX" "$DEPS_DIR/imgui" "$DEPS_DIR/miniaudio" "$DEPS_DIR/cgltf" "$DEPS_DIR/include" "$DEPS_LIB" "$WORK_DIR"

# 1. Build SDL 3.4.22 if missing, incomplete, or version-mismatched in $SDL3_PREFIX
SDL3_NEED_BUILD=0
if [ ! -f "$SDL3_LIB_CHECK" ] || [ ! -f "$SDL3_PREFIX/include/SDL3/SDL.h" ] || [ ! -f "$SDL3_PREFIX/include/SDL3/SDL_version.h" ]; then
  SDL3_MISSING=""
  [ -f "$SDL3_LIB_CHECK" ] || SDL3_MISSING="${SDL3_MISSING:+$SDL3_MISSING, }library ($SDL3_LIB_CHECK)"
  [ -f "$SDL3_PREFIX/include/SDL3/SDL.h" ] || SDL3_MISSING="${SDL3_MISSING:+$SDL3_MISSING, }header ($SDL3_PREFIX/include/SDL3/SDL.h)"
  [ -f "$SDL3_PREFIX/include/SDL3/SDL_version.h" ] || SDL3_MISSING="${SDL3_MISSING:+$SDL3_MISSING, }version header ($SDL3_PREFIX/include/SDL3/SDL_version.h)"
  echo "=== SDL3 $SDL3_VER incomplete/missing at $SDL3_PREFIX (missing: $SDL3_MISSING) — building ==="
  SDL3_NEED_BUILD=1
else
  SDL3_FOUND_VER="$(detect_sdl3_version "$SDL3_PREFIX/include/SDL3/SDL_version.h" || true)"
  if [ "$SDL3_FOUND_VER" = "$SDL3_VER" ]; then
    echo "=== SDL3 $SDL3_VER already present at $SDL3_PREFIX ==="
  elif { [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; } && [[ "$SDL3_PREFIX" == */ucrt64 ]] && [[ "$SDL3_FOUND_VER" == 3.* ]]; then
    echo "=== Preinstalled MSYS2 SDL3 $SDL3_FOUND_VER present at $SDL3_PREFIX (system package; pinned source version is $SDL3_VER) ==="
  else
    echo "=== SDL3 version mismatch at $SDL3_PREFIX: found '${SDL3_FOUND_VER:-unknown}', expected '$SDL3_VER' — rebuilding ==="
    SDL3_NEED_BUILD=1
  fi
fi

if [ "$SDL3_NEED_BUILD" -eq 1 ]; then
  echo "=== Building SDL $SDL3_VER ($UNAME_S) -> $SDL3_PREFIX ==="
  download_and_verify "SDL3-${SDL3_VER}.tar.gz" \
    "https://github.com/libsdl-org/SDL/releases/download/release-${SDL3_VER}/SDL3-${SDL3_VER}.tar.gz" \
    "$WORK_DIR/SDL3-${SDL3_VER}.tar.gz"
  rm -rf "$WORK_DIR/SDL3-${SDL3_VER}" "$WORK_DIR/sdl3-build"
  tar $TAR_FLAG -xzf "$WORK_DIR/SDL3-${SDL3_VER}.tar.gz" -C "$WORK_DIR"
  rm -f "$WORK_DIR/SDL3-${SDL3_VER}.tar.gz"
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
fi

# 2. Fetch Dear ImGui v1.93.1 & compile static libimgui_sdl3.a
IMGUI_SRC="$DEPS_DIR/imgui/src"
IMGUI_NEED_FETCH=0
IMGUI_NEED_BUILD=0
if [ ! -f "$IMGUI_SRC/imgui.h" ] || [ ! -f "$IMGUI_SRC/imgui.cpp" ] || \
   [ ! -f "$IMGUI_SRC/backends/imgui_impl_sdl3.cpp" ] || \
   [ ! -f "$IMGUI_SRC/backends/imgui_impl_sdlgpu3.cpp" ]; then
  echo "=== Dear ImGui v$IMGUI_VER source missing/incomplete at $IMGUI_SRC — fetching ==="
  IMGUI_NEED_FETCH=1
else
  IMGUI_FOUND_VER="$(detect_imgui_version "$IMGUI_SRC/imgui.h" || true)"
  if [ "$IMGUI_FOUND_VER" != "$IMGUI_VER" ]; then
    echo "=== Dear ImGui version mismatch at $IMGUI_SRC: found '${IMGUI_FOUND_VER:-unknown}', expected '$IMGUI_VER' — re-fetching ==="
    IMGUI_NEED_FETCH=1
  fi
fi

if [ "$IMGUI_NEED_FETCH" -eq 1 ]; then
  echo "=== Fetching Dear ImGui v$IMGUI_VER ==="
  download_and_verify "imgui-v${IMGUI_VER}.tar.gz" \
    "https://github.com/ocornut/imgui/archive/refs/tags/v${IMGUI_VER}.tar.gz" \
    "$WORK_DIR/imgui-v${IMGUI_VER}.tar.gz"
  rm -rf "$WORK_DIR/imgui-${IMGUI_VER}" "$IMGUI_SRC"
  tar $TAR_FLAG -xzf "$WORK_DIR/imgui-v${IMGUI_VER}.tar.gz" -C "$WORK_DIR"
  rm -f "$WORK_DIR/imgui-v${IMGUI_VER}.tar.gz"
  mv "$WORK_DIR/imgui-${IMGUI_VER}" "$IMGUI_SRC"
  IMGUI_NEED_BUILD=1
fi

if [ "$IMGUI_NEED_BUILD" -eq 1 ] || [ ! -f "$DEPS_LIB/libimgui_sdl3.a" ] || \
   [ "$REPO_ROOT/third_party/cimgui_sdl3.cpp" -nt "$DEPS_LIB/libimgui_sdl3.a" ]; then
  echo "=== Building libimgui_sdl3.a -> $DEPS_LIB ==="
  CXXFLAGS="-O2 -std=c++17 -I$IMGUI_SRC -I$IMGUI_SRC/backends -I$SDL3_PREFIX/include"
  "$CXX_BIN" $CXXFLAGS -c "$IMGUI_SRC/imgui.cpp" -o "$WORK_DIR/imgui.o"
  "$CXX_BIN" $CXXFLAGS -c "$IMGUI_SRC/imgui_draw.cpp" -o "$WORK_DIR/imgui_draw.o"
  "$CXX_BIN" $CXXFLAGS -c "$IMGUI_SRC/imgui_tables.cpp" -o "$WORK_DIR/imgui_tables.o"
  "$CXX_BIN" $CXXFLAGS -c "$IMGUI_SRC/imgui_widgets.cpp" -o "$WORK_DIR/imgui_widgets.o"
  "$CXX_BIN" $CXXFLAGS -c "$IMGUI_SRC/backends/imgui_impl_sdl3.cpp" -o "$WORK_DIR/imgui_impl_sdl3.o"
  "$CXX_BIN" $CXXFLAGS -c "$IMGUI_SRC/backends/imgui_impl_sdlgpu3.cpp" -o "$WORK_DIR/imgui_impl_sdlgpu3.o"
  "$CXX_BIN" $CXXFLAGS -c "$REPO_ROOT/third_party/cimgui_sdl3.cpp" -o "$WORK_DIR/cimgui_sdl3.o"
  ar rcs "$DEPS_LIB/libimgui_sdl3.a" \
    "$WORK_DIR/imgui.o" "$WORK_DIR/imgui_draw.o" "$WORK_DIR/imgui_tables.o" \
    "$WORK_DIR/imgui_widgets.o" "$WORK_DIR/imgui_impl_sdl3.o" \
    "$WORK_DIR/imgui_impl_sdlgpu3.o" "$WORK_DIR/cimgui_sdl3.o"
else
  echo "=== Dear ImGui v$IMGUI_VER (libimgui_sdl3.a) already present at $DEPS_DIR ==="
fi

# 3. Fetch miniaudio 0.11.26 & compile static libminiaudio_tank.a
MINIAUDIO_HDR="$DEPS_DIR/miniaudio/miniaudio.h"
MINIAUDIO_NEED_FETCH=0
MINIAUDIO_NEED_BUILD=0
if [ ! -f "$MINIAUDIO_HDR" ]; then
  echo "=== miniaudio $MINIAUDIO_VER header missing at $MINIAUDIO_HDR — fetching ==="
  MINIAUDIO_NEED_FETCH=1
else
  MINIAUDIO_FOUND_VER="$(detect_miniaudio_version "$MINIAUDIO_HDR" || true)"
  if [ "$MINIAUDIO_FOUND_VER" != "$MINIAUDIO_VER" ]; then
    echo "=== miniaudio version mismatch at $MINIAUDIO_HDR: found '${MINIAUDIO_FOUND_VER:-unknown}', expected '$MINIAUDIO_VER' — re-fetching ==="
    MINIAUDIO_NEED_FETCH=1
  fi
fi

if [ "$MINIAUDIO_NEED_FETCH" -eq 1 ]; then
  echo "=== Fetching miniaudio $MINIAUDIO_VER ==="
  download_and_verify "miniaudio-${MINIAUDIO_VER}.h" \
    "https://raw.githubusercontent.com/mackron/miniaudio/${MINIAUDIO_VER}/miniaudio.h" \
    "$MINIAUDIO_HDR"
  MINIAUDIO_NEED_BUILD=1
fi

if [ "$MINIAUDIO_NEED_BUILD" -eq 1 ] || [ ! -f "$DEPS_LIB/libminiaudio_tank.a" ] || \
   [ "$REPO_ROOT/third_party/miniaudio_shim.c" -nt "$DEPS_LIB/libminiaudio_tank.a" ]; then
  echo "=== Building libminiaudio_tank.a -> $DEPS_LIB ==="
  "$CC_BIN" -O2 -I"$DEPS_DIR/miniaudio" -c "$REPO_ROOT/third_party/miniaudio_shim.c" -o "$WORK_DIR/miniaudio_shim.o"
  ar rcs "$DEPS_LIB/libminiaudio_tank.a" "$WORK_DIR/miniaudio_shim.o"
else
  echo "=== miniaudio $MINIAUDIO_VER (libminiaudio_tank.a) already present at $DEPS_DIR ==="
fi

# 4. Fetch cgltf 1.15 & compile static libgltf_tank.a
# Note: cgltf.h has no C preprocessor version macro (only a top docblock comment),
# so we require a matching .pin-version marker (+ matching header comment) or an
# exact SHA-256 match against the pinned cgltf-v1.15.h digest; otherwise re-fetch.
CGLTF_HDR="$DEPS_DIR/cgltf/cgltf.h"
CGLTF_PIN="$DEPS_DIR/cgltf/.pin-version"
CGLTF_NEED_FETCH=0
CGLTF_NEED_BUILD=0
if [ ! -f "$CGLTF_HDR" ]; then
  echo "=== cgltf v$CGLTF_VER header missing at $CGLTF_HDR — fetching ==="
  CGLTF_NEED_FETCH=1
else
  CGLTF_HDR_VER="$(detect_cgltf_comment_version "$CGLTF_HDR" || true)"
  if [ -f "$CGLTF_PIN" ]; then
    CGLTF_PIN_VER="$(tr -d ' \t\r\n' < "$CGLTF_PIN")"
    if [ "$CGLTF_PIN_VER" != "$CGLTF_VER" ] || [ "$CGLTF_HDR_VER" != "$CGLTF_VER" ]; then
      echo "=== cgltf version mismatch at $DEPS_DIR/cgltf: found pin='${CGLTF_PIN_VER:-empty}' header='${CGLTF_HDR_VER:-unknown}', expected '$CGLTF_VER' — re-fetching ==="
      CGLTF_NEED_FETCH=1
    fi
  else
    if "$VERIFY_SHA256" "cgltf-v${CGLTF_VER}.h" "$CGLTF_HDR" >/dev/null 2>&1; then
      printf '%s\n' "$CGLTF_VER" > "$CGLTF_PIN"
    else
      echo "=== cgltf identity unverified at $CGLTF_HDR: missing .pin-version and digest mismatch (header='${CGLTF_HDR_VER:-unknown}', expected '$CGLTF_VER'; cgltf.h lacks a C version macro) — re-fetching ==="
      CGLTF_NEED_FETCH=1
    fi
  fi
fi

if [ "$CGLTF_NEED_FETCH" -eq 1 ]; then
  echo "=== Fetching cgltf v$CGLTF_VER ==="
  download_and_verify "cgltf-v${CGLTF_VER}.h" \
    "https://raw.githubusercontent.com/jkuhlmann/cgltf/v${CGLTF_VER}/cgltf.h" \
    "$CGLTF_HDR"
  printf '%s\n' "$CGLTF_VER" > "$CGLTF_PIN"
  CGLTF_NEED_BUILD=1
fi

if [ "$CGLTF_NEED_BUILD" -eq 1 ] || [ ! -f "$DEPS_LIB/libgltf_tank.a" ] || \
   [ "$REPO_ROOT/third_party/cgltf_shim.c" -nt "$DEPS_LIB/libgltf_tank.a" ]; then
  echo "=== Building libgltf_tank.a -> $DEPS_LIB ==="
  "$CC_BIN" -O2 -I"$DEPS_DIR/cgltf" -c "$REPO_ROOT/third_party/cgltf_shim.c" -o "$WORK_DIR/cgltf_shim.o"
  ar rcs "$DEPS_LIB/libgltf_tank.a" "$WORK_DIR/cgltf_shim.o"
else
  echo "=== cgltf v$CGLTF_VER (libgltf_tank.a) already present at $DEPS_DIR ==="
fi

# 5. On Windows (MSYS2), compile ENet v1.3.18 directly into static libenet.a
if [[ "$UNAME_S" == MINGW* || "$UNAME_S" == MSYS* ]]; then
  ENET_NEED_BUILD=0
  if [ ! -f "$DEPS_LIB/libenet.a" ] || [ ! -f "$DEPS_DIR/include/enet/enet.h" ]; then
    echo "=== ENet v$ENET_VER incomplete/missing at $DEPS_DIR — building ==="
    ENET_NEED_BUILD=1
  else
    ENET_FOUND_VER="$(detect_enet_version "$DEPS_DIR/include/enet/enet.h" || true)"
    if [ "$ENET_FOUND_VER" != "$ENET_VER" ]; then
      echo "=== ENet version mismatch at $DEPS_DIR/include/enet/enet.h: found '${ENET_FOUND_VER:-unknown}', expected '$ENET_VER' — rebuilding ==="
      ENET_NEED_BUILD=1
    fi
  fi

  if [ "$ENET_NEED_BUILD" -eq 1 ]; then
    echo "=== Building static ENet v$ENET_VER -> $DEPS_LIB/libenet.a ==="
    download_and_verify "enet-${ENET_VER}.tar.gz" \
      "https://github.com/lsalzman/enet/archive/refs/tags/v${ENET_VER}.tar.gz" \
      "$WORK_DIR/enet-${ENET_VER}.tar.gz"
    rm -rf "$WORK_DIR/enet-${ENET_VER}" "$WORK_DIR/enet-obj"
    tar $TAR_FLAG -xzf "$WORK_DIR/enet-${ENET_VER}.tar.gz" -C "$WORK_DIR"
    rm -f "$WORK_DIR/enet-${ENET_VER}.tar.gz"
    mkdir -p "$WORK_DIR/enet-obj" "$DEPS_DIR/include"
    rm -rf "$DEPS_DIR/include/enet"
    cp -r "$WORK_DIR/enet-${ENET_VER}/include/enet" "$DEPS_DIR/include/"
    ENET_OBJS=()
    for src in callbacks.c compress.c host.c list.c packet.c peer.c protocol.c win32.c; do
      obj="$WORK_DIR/enet-obj/${src%.c}.o"
      "$CC_BIN" -O2 -I"$WORK_DIR/enet-${ENET_VER}/include" -c "$WORK_DIR/enet-${ENET_VER}/$src" -o "$obj"
      ENET_OBJS+=("$obj")
    done
    ar rcs "$DEPS_LIB/libenet.a" "${ENET_OBJS[@]}"
  else
    echo "=== ENet v$ENET_VER (libenet.a) already present at $DEPS_DIR ==="
  fi
fi

ls -lh "$DEPS_LIB/libimgui_sdl3.a" "$DEPS_LIB/libminiaudio_tank.a" "$DEPS_LIB/libgltf_tank.a"
echo "=== Dependencies ready ($UNAME_S) ==="
