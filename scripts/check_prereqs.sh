#!/usr/bin/env sh
# Target-specific host prerequisite preflight checks (Issue #106).
# Usage: scripts/check_prereqs.sh <mode> [<mode> ...]
# Modes: deps | shaders | enet | openblas | python

set -eu

HOST_OS="${CHECK_PREREQS_OS:-$(uname -s)}"
NO_DEFAULTS="${PREREQ_NO_DEFAULT_PATHS:-0}"

usage() {
  cat >&2 <<'EOF'
Usage: scripts/check_prereqs.sh <mode> [<mode> ...]
Modes:
  deps      Verify host tools required by scripts/build_deps.sh before downloading
  shaders   Verify glslc or glslangValidator for SPIR-V shader compilation
  enet      Verify ENet development header (enet/enet.h) and link library (-lenet)
  openblas  Verify OpenBLAS link library (-lopenblas) for -d:useBlas PPO targets
  python    Verify python3 (or $PYTHON) for tests, benchmarks, and FLMM checks
EOF
}

os_family() {
  case "$HOST_OS" in
    Darwin) echo "macos" ;;
    MINGW*|MSYS*|CYGWIN*) echo "msys2" ;;
    Linux) echo "linux" ;;
    *) echo "unknown" ;;
  esac
}

print_install_hint() {
  _mode="$1"
  _fam="$(os_family)"
  case "$_mode" in
    deps)
      case "$_fam" in
        linux)
          cat >&2 <<'EOF'
Install hint (Ubuntu/Debian):
  sudo apt-get update && sudo apt-get install -y \
    build-essential cmake ninja-build curl tar pkg-config \
    libvulkan-dev libx11-dev libxext-dev libxrandr-dev libxcursor-dev \
    libxi-dev libxfixes-dev libxss-dev libxtst-dev \
    libwayland-dev libxkbcommon-dev libdecor-0-dev libegl-dev
Note: `make deps` only builds SDL3, Dear ImGui, miniaudio, and cgltf from source;
it does NOT install system packages (such as libenet-dev, libopenblas-dev, or glslang-tools).
EOF
          ;;
        macos)
          cat >&2 <<'EOF'
Install hint (macOS Homebrew):
  xcode-select --install
  brew install cmake ninja
Note: `make deps` only builds SDL3, Dear ImGui, miniaudio, and cgltf from source;
it does NOT install system Homebrew packages (such as enet, glslang, spirv-cross, or openblas).
EOF
          ;;
        msys2)
          cat >&2 <<'EOF'
Install hint (Windows MSYS2 UCRT64):
  pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-sdl3 curl tar
  # If building SDL3 from source instead of using MSYS2 SDL3, also install:
  pacman -S --needed mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
Note: `make deps` builds Dear ImGui, miniaudio, cgltf, and static ENet on MSYS2;
it does NOT install system MSYS2 packages (such as gcc, sdl3, glslang, spirv-cross, or python).
EOF
          ;;
        *)
          cat >&2 <<'EOF'
Install hints:
  Ubuntu/Debian: sudo apt-get install -y build-essential cmake ninja-build curl tar pkg-config
  macOS:         xcode-select --install && brew install cmake ninja
  Windows MSYS2: pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-sdl3 curl tar
Note: `make deps` does NOT install system packages (libenet-dev, libopenblas-dev, glslang-tools).
EOF
          ;;
      esac
      ;;
    shaders)
      case "$_fam" in
        linux)
          cat >&2 <<'EOF'
Install hint (Ubuntu/Debian):
  sudo apt-get update && sudo apt-get install -y glslang-tools
  (or install glslc from shaderc / Vulkan SDK)
EOF
          ;;
        macos)
          cat >&2 <<'EOF'
Install hint (macOS Homebrew):
  brew install glslang spirv-cross
EOF
          ;;
        msys2)
          cat >&2 <<'EOF'
Install hint (Windows MSYS2 UCRT64):
  pacman -S --needed mingw-w64-ucrt-x86_64-glslang mingw-w64-ucrt-x86_64-spirv-cross
EOF
          ;;
        *)
          cat >&2 <<'EOF'
Install hints:
  Ubuntu/Debian: sudo apt-get install -y glslang-tools
  macOS:         brew install glslang spirv-cross
  Windows MSYS2: pacman -S --needed mingw-w64-ucrt-x86_64-glslang mingw-w64-ucrt-x86_64-spirv-cross
EOF
          ;;
      esac
      ;;
    enet)
      case "$_fam" in
        linux)
          cat >&2 <<'EOF'
Install hint (Ubuntu/Debian):
  sudo apt-get update && sudo apt-get install -y libenet-dev pkg-config
Note: `make deps` does NOT install system ENet on Linux.
EOF
          ;;
        macos)
          cat >&2 <<'EOF'
Install hint (macOS Homebrew):
  brew install enet
Note: `make deps` does NOT install system ENet on macOS.
EOF
          ;;
        msys2)
          cat >&2 <<'EOF'
Install hint (Windows MSYS2 UCRT64):
  Run `SDL3_PREFIX=/ucrt64 ./scripts/build_deps.sh` to build static libenet.a into $DEPS_DIR/lib
  and install enet/enet.h into $DEPS_DIR/include (then set CPATH and LIBRARY_PATH).
EOF
          ;;
        *)
          cat >&2 <<'EOF'
Install hints:
  Ubuntu/Debian: sudo apt-get install -y libenet-dev pkg-config
  macOS:         brew install enet
  Windows MSYS2: SDL3_PREFIX=/ucrt64 ./scripts/build_deps.sh
EOF
          ;;
      esac
      ;;
    openblas)
      case "$_fam" in
        linux)
          cat >&2 <<'EOF'
Install hint (Ubuntu/Debian):
  sudo apt-get update && sudo apt-get install -y libopenblas-dev pkg-config
Note: OpenBLAS is only required for `-d:useBlas` targets (`make ppo-blas`, `make ppo-bench`);
`make ppo-native` and `make client` do not require OpenBLAS.
EOF
          ;;
        macos)
          cat >&2 <<'EOF'
Install hint (macOS Homebrew):
  brew install openblas
Note: OpenBLAS is only required for `-d:useBlas` targets; `make ppo-native` does not require it.
EOF
          ;;
        msys2)
          cat >&2 <<'EOF'
Install hint (Windows MSYS2 UCRT64):
  pacman -S --needed mingw-w64-ucrt-x86_64-openblas
Note: OpenBLAS is only required for `-d:useBlas` targets; `make ppo-native` does not require it.
EOF
          ;;
        *)
          cat >&2 <<'EOF'
Install hints:
  Ubuntu/Debian: sudo apt-get install -y libopenblas-dev pkg-config
  macOS:         brew install openblas
  Windows MSYS2: pacman -S --needed mingw-w64-ucrt-x86_64-openblas
EOF
          ;;
      esac
      ;;
    python)
      case "$_fam" in
        linux)
          cat >&2 <<'EOF'
Install hint (Ubuntu/Debian):
  sudo apt-get update && sudo apt-get install -y python3
EOF
          ;;
        macos)
          cat >&2 <<'EOF'
Install hint (macOS Homebrew):
  brew install python3
EOF
          ;;
        msys2)
          cat >&2 <<'EOF'
Install hint (Windows MSYS2 UCRT64):
  pacman -S --needed mingw-w64-ucrt-x86_64-python
EOF
          ;;
        *)
          cat >&2 <<'EOF'
Install hints:
  Ubuntu/Debian: sudo apt-get install -y python3
  macOS:         brew install python3
  Windows MSYS2: pacman -S --needed mingw-w64-ucrt-x86_64-python
EOF
          ;;
      esac
      ;;
  esac
}

dir_has_lib() {
  _dir="$1"
  _base="$2"
  [ -d "$_dir" ] || return 1
  if [ -f "$_dir/lib${_base}.so" ] || [ -f "$_dir/lib${_base}.dylib" ] || \
     [ -f "$_dir/lib${_base}.a" ] || [ -f "$_dir/lib${_base}.dll.a" ]; then
    return 0
  fi
  return 1
}

split_path_search_file() {
  _path_list="$1"
  _rel="$2"
  [ -n "$_path_list" ] || return 1
  _old_ifs="$IFS"
  if [ "$(os_family)" = "msys2" ]; then
    IFS=';'
  else
    IFS=':'
  fi
  for _d in $_path_list; do
    if [ -n "$_d" ] && [ -f "$_d/$_rel" ]; then
      IFS="$_old_ifs"
      return 0
    fi
  done
  IFS="$_old_ifs"
  return 1
}

split_path_search_lib() {
  _path_list="$1"
  _base="$2"
  [ -n "$_path_list" ] || return 1
  _old_ifs="$IFS"
  if [ "$(os_family)" = "msys2" ]; then
    IFS=';'
  else
    IFS=':'
  fi
  for _d in $_path_list; do
    if [ -n "$_d" ] && dir_has_lib "$_d" "$_base"; then
      IFS="$_old_ifs"
      return 0
    fi
  done
  IFS="$_old_ifs"
  return 1
}

check_deps() {
  _fam="$(os_family)"
  _missing=""

  for _cmd in curl tar ar; do
    if ! command -v "$_cmd" >/dev/null 2>&1; then
      _missing="${_missing:+$_missing }$_cmd"
    fi
  done

  # On MSYS2 UCRT64, cmake/ninja are only required if SDL3 is not preinstalled in $SDL3_PREFIX
  _need_sdl_build_tools=1
  if [ "$_fam" = "msys2" ]; then
    _sdl_pfx="${SDL3_PREFIX:-/ucrt64}"
    if [ -f "$_sdl_pfx/lib/libSDL3.dll.a" ] && [ -f "$_sdl_pfx/include/SDL3/SDL.h" ]; then
      _need_sdl_build_tools=0
    fi
  fi

  if [ "$_need_sdl_build_tools" -eq 1 ]; then
    for _cmd in cmake ninja; do
      if ! command -v "$_cmd" >/dev/null 2>&1; then
        _missing="${_missing:+$_missing }$_cmd"
      fi
    done
  fi

  if [ -n "${CC:-}" ]; then
    if ! command -v "$CC" >/dev/null 2>&1; then
      _missing="${_missing:+$_missing }C-compiler($CC)"
    fi
  else
    if ! command -v gcc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1 && ! command -v cc >/dev/null 2>&1; then
      _missing="${_missing:+$_missing }C-compiler(gcc/clang/cc)"
    fi
  fi

  if [ -n "${CXX:-}" ]; then
    if ! command -v "$CXX" >/dev/null 2>&1; then
      _missing="${_missing:+$_missing }C++-compiler($CXX)"
    fi
  else
    if ! command -v g++ >/dev/null 2>&1 && ! command -v clang++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
      _missing="${_missing:+$_missing }C++-compiler(g++/clang++/c++)"
    fi
  fi

  if [ -n "$_missing" ]; then
    echo "ERROR: missing required host build tool(s) for 'deps': $_missing" >&2
    print_install_hint deps
    return 1
  fi
  return 0
}

check_shaders() {
  if command -v glslc >/dev/null 2>&1 || command -v glslangValidator >/dev/null 2>&1; then
    return 0
  fi
  echo "ERROR: missing shader compiler prerequisite: neither 'glslc' nor 'glslangValidator' was found on PATH." >&2
  print_install_hint shaders
  return 1
}

check_enet() {
  _has_hdr=0
  _has_lib=0
  _deps_dir="${DEPS_DIR:-$HOME/deps}"
  _deps_lib="${DEPS_LIB:-$_deps_dir/lib}"

  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libenet 2>/dev/null; then
    _has_lib=1
    _pc_inc="$(pkg-config --variable=includedir libenet 2>/dev/null || true)"
    if [ -n "$_pc_inc" ] && [ -f "$_pc_inc/enet/enet.h" ]; then
      _has_hdr=1
    fi
  fi

  if [ "$_has_hdr" -eq 0 ]; then
    if split_path_search_file "${CPATH:-}" "enet/enet.h"; then
      _has_hdr=1
    elif [ -f "$_deps_dir/include/enet/enet.h" ]; then
      _has_hdr=1
    elif [ "$NO_DEFAULTS" != "1" ]; then
      for _inc in "${BREW_PREFIX:-/opt/homebrew}/include" /usr/include /usr/local/include /ucrt64/include; do
        if [ -f "$_inc/enet/enet.h" ]; then
          _has_hdr=1
          break
        fi
      done
    fi
  fi

  if [ "$_has_lib" -eq 0 ]; then
    if split_path_search_lib "${LIBRARY_PATH:-}" "enet"; then
      _has_lib=1
    elif dir_has_lib "$_deps_lib" "enet"; then
      _has_lib=1
    elif [ "$NO_DEFAULTS" != "1" ]; then
      for _libd in "${BREW_PREFIX:-/opt/homebrew}/lib" /usr/lib /usr/lib64 /usr/local/lib /ucrt64/lib /usr/lib/*-linux-gnu; do
        if dir_has_lib "$_libd" "enet"; then
          _has_lib=1
          break
        fi
      done
    fi
  fi

  if [ "$_has_hdr" -eq 1 ] && [ "$_has_lib" -eq 1 ]; then
    return 0
  fi

  _missing=""
  [ "$_has_hdr" -eq 1 ] || _missing="${_missing:+$_missing }header(enet/enet.h)"
  [ "$_has_lib" -eq 1 ] || _missing="${_missing:+$_missing }library(-lenet)"
  echo "ERROR: missing ENet development prerequisite(s): $_missing" >&2
  if ! command -v pkg-config >/dev/null 2>&1; then
    echo "  (note: pkg-config not on PATH; checked CPATH, LIBRARY_PATH, DEPS_DIR, and standard system directories)" >&2
  fi
  print_install_hint enet
  return 1
}

check_openblas() {
  _has_lib=0

  if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists openblas 2>/dev/null; then
    _has_lib=1
  fi

  if [ "$_has_lib" -eq 0 ]; then
    if split_path_search_lib "${LIBRARY_PATH:-}" "openblas"; then
      _has_lib=1
    elif [ -n "${OPENBLAS_PREFIX:-}" ] && dir_has_lib "$OPENBLAS_PREFIX/lib" "openblas"; then
      _has_lib=1
    elif [ "$NO_DEFAULTS" != "1" ]; then
      for _libd in \
        "${BREW_PREFIX:-/opt/homebrew}/opt/openblas/lib" \
        "${BREW_PREFIX:-/opt/homebrew}/lib" \
        /usr/local/opt/openblas/lib \
        /usr/local/lib \
        /usr/lib /usr/lib64 /ucrt64/lib \
        /usr/lib/*-linux-gnu \
        /usr/lib/*-linux-gnu/openblas*; do
        if dir_has_lib "$_libd" "openblas"; then
          _has_lib=1
          break
        fi
      done
    fi
  fi

  if [ "$_has_lib" -eq 1 ]; then
    return 0
  fi

  echo "ERROR: missing OpenBLAS development prerequisite: library (-lopenblas) not found." >&2
  if ! command -v pkg-config >/dev/null 2>&1; then
    echo "  (note: pkg-config not on PATH; checked LIBRARY_PATH and standard system directories)" >&2
  fi
  print_install_hint openblas
  return 1
}

check_python() {
  _py="${PYTHON:-python3}"
  if command -v "$_py" >/dev/null 2>&1; then
    return 0
  fi
  echo "ERROR: missing Python prerequisite: '$_py' was not found on PATH." >&2
  print_install_hint python
  return 1
}

if [ $# -eq 0 ]; then
  usage
  exit 2
fi

FAILED=0
for mode in "$@"; do
  case "$mode" in
    deps)     check_deps || FAILED=1 ;;
    shaders)  check_shaders || FAILED=1 ;;
    enet)     check_enet || FAILED=1 ;;
    openblas) check_openblas || FAILED=1 ;;
    python)   check_python || FAILED=1 ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown check_prereqs mode: '$mode'" >&2
      usage
      exit 2
      ;;
  esac
done

exit "$FAILED"
