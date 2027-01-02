NIMONY ?= nimony
PYTHON ?= python3
CC ?= cc
UNAME_S ?= $(shell uname -s)
UNAME_M ?= $(shell uname -m)

IS_WINDOWS := $(if $(filter MINGW% MSYS% CYGWIN% Windows_NT,$(UNAME_S)),1,0)
IS_DARWIN  := $(if $(filter Darwin,$(UNAME_S)),1,0)
IS_LINUX   := $(if $(filter Linux,$(UNAME_S)),1,0)

ifeq ($(IS_WINDOWS),1)
EXE_EXT := .exe
LIB_EXT := .dll
PATH_SEP := ;
NIM_LIB_NAME := tank3d_vec_env.dll
VEC_ENV_RPATH :=
NET_HOST_WAIT := 0.5
else ifeq ($(IS_DARWIN),1)
EXE_EXT :=
LIB_EXT := .dylib
PATH_SEP := :
NIM_LIB_NAME := libtank3d_vec_env.dylib
VEC_ENV_RPATH := -Wl,-rpath,@loader_path
NET_HOST_WAIT := 0.25
else
EXE_EXT :=
LIB_EXT := .so
PATH_SEP := :
NIM_LIB_NAME := libtank3d_vec_env.so
VEC_ENV_RPATH := -Wl,-rpath,'$$ORIGIN'
NET_HOST_WAIT := 0.25
endif
SHARED_LIB_OUT := build/libtank3d_env$(LIB_EXT)

# Safe on the C backend because tank3d_core.nim sets {.passC: "-ffp-contract=off".}.
# Do NOT pass --cpuPreset:x86-64-v3 to `nimony n` (see issue #1) or on arm64 hosts.
ifeq ($(UNAME_M),x86_64)
C_PRESET ?= --cpuPreset:x86-64-v3
else
C_PRESET ?=
endif

# Homebrew prefix (macOS only; empty on Linux/Windows unless overridden)
ifeq ($(IS_DARWIN),1)
BREW_PREFIX ?= $(shell if [ -d "/opt/homebrew" ]; then echo "/opt/homebrew"; elif [ -d "/usr/local" ]; then echo "/usr/local"; fi)
else
BREW_PREFIX ?=
endif

# Dependency prefix layout aligned with scripts/build_deps.sh (#109).
# Overriding DEPS_DIR automatically propagates both DEPS_INC and DEPS_LIB;
# explicit DEPS_INC or DEPS_LIB overrides continue to take precedence.
DEPS_DIR ?= $(HOME)/deps
DEPS_INC ?= $(DEPS_DIR)/include
DEPS_LIB ?= $(DEPS_DIR)/lib

# SDL3_PREFIX discovery precedence (aligned with scripts/build_deps.sh, #109):
#   1. Explicit SDL3_PREFIX (CLI or environment override)
#   2. Pinned local prefix $(HOME)/sdl3 (when $(HOME)/sdl3/include/SDL3/SDL.h exists)
#   3. System pkg-config fallback (pkg-config --variable=prefix sdl3)
#   4. Platform fallback (/ucrt64 on MSYS2/MINGW, $(BREW_PREFIX) on macOS, /usr on Linux)
ifeq ($(IS_WINDOWS),1)
SDL3_FALLBACK := /ucrt64
else ifeq ($(IS_DARWIN),1)
SDL3_FALLBACK := $(BREW_PREFIX)
else
SDL3_FALLBACK := /usr
endif

ifeq ($(origin SDL3_PREFIX),undefined)
SDL3_PREFIX_EXPLICIT := 0
SDL3_PREFIX := $(shell \
  if [ -f "$(HOME)/sdl3/include/SDL3/SDL.h" ]; then \
    printf '%s' "$(HOME)/sdl3"; \
  elif pkg-config --exists sdl3 2>/dev/null; then \
    pkg-config --variable=prefix sdl3; \
  else \
    printf '%s' "$(SDL3_FALLBACK)"; \
  fi)
else
SDL3_PREFIX_EXPLICIT := 1
endif

# Prefix passed into `make deps` (scripts/build_deps.sh): use explicit override when
# provided, otherwise match build_deps.sh defaults (/ucrt64 on MSYS2, $(HOME)/sdl3 on Unix)
# so `make deps` never attempts to install into a system fallback prefix like /usr.
ifeq ($(SDL3_PREFIX_EXPLICIT),1)
DEPS_SDL3_PREFIX := $(SDL3_PREFIX)
else ifeq ($(IS_WINDOWS),1)
DEPS_SDL3_PREFIX := /ucrt64
else
DEPS_SDL3_PREFIX := $(HOME)/sdl3
endif

ifeq ($(IS_WINDOWS),1)
TO_NATIVE_PATH = $(if $(1),$(shell cygpath -m "$(1)" 2>/dev/null || printf '%s' "$(1)"))
else
TO_NATIVE_PATH = $(1)
endif

SDL3_PREFIX_NATIVE := $(call TO_NATIVE_PATH,$(SDL3_PREFIX))
DEPS_DIR_NATIVE    := $(call TO_NATIVE_PATH,$(DEPS_DIR))
DEPS_INC_NATIVE    := $(call TO_NATIVE_PATH,$(DEPS_INC))
DEPS_LIB_NATIVE    := $(call TO_NATIVE_PATH,$(DEPS_LIB))
CURDIR_NATIVE      := $(call TO_NATIVE_PATH,$(CURDIR))

NIM_PATHS := -p:src -p:.
CLIENT_BIN ?= ./build/tank_client$(EXE_EXT)
CLIENT_FULL_BIN ?= ./build/tank_client_full$(EXE_EXT)

.PHONY: all lib bench test-ctypes-env es ppo-native ppo-blas ppo-blas-256 ppo-bench ppo-selfplay ppo-native-n ppo-torch rollback wan-test shaders client client-hud client-audio client-full client-shot client-net-test client-net-test-full client-net-auth-test client-wan-test test-vec-env test-sdl3-abi test-cgltf test-wave1-client test-wave1 test-audio-dedup test-wave2-net test-wave2-replay test-wave2-events test-wave2 test-gltf-nodes test-cross-os-hash test-wave4-ppo test-ppo-loader test-train-ppo-py test-wave4-selfplay test-wave4-ars test-wave4 soil-sweep test-play-html test-wave5-physics test-wave5-graphics-audio test-wave5 test-wave6-deps test-wave6-makefile test-wave6 check-flmm deps test-invariants release-pkg release-video play clean

all: lib

lib:
	@mkdir -p build
	$(NIMONY) c --app:lib --opt:speed $(C_PRESET) $(NIM_PATHS) src/training/vec_env/tank3d_vec_env.nim
	@LIB_SRC=$$(find nimcache -name '$(NIM_LIB_NAME)' -o -name 'libtank3d_vec_env$(LIB_EXT)' | head -n 1); \
	  test -n "$$LIB_SRC" || (echo "Error: $(NIM_LIB_NAME) not found in nimcache/" >&2; exit 1); \
	  cp "$$LIB_SRC" "$(SHARED_LIB_OUT)"
	@ls -lh "$(SHARED_LIB_OUT)"

bench: lib
	$(PYTHON) src/training/vec_env/tank3d_env.py

test-ctypes-env: lib
	@printf '%s\n' \
	  'import ctypes, math' \
	  'from tank3d_env import Tank3DVecEnv' \
	  'n, steps = 8, 1300' \
	  'e1 = Tank3DVecEnv(num_envs=n, seed=42, domain_rand=True, backend="ctypes")' \
	  'e2 = Tank3DVecEnv(num_envs=n, seed=42, domain_rand=True, backend="ctypes")' \
	  'try:' \
	  '    assert e1.obs_dim == int(e1.lib.tank3d_obs_dim()) > 0' \
	  '    assert e1.act_dim == int(e1.lib.tank3d_act_dim()) == 2' \
	  '    assert e1.info_dim == int(e1.lib.tank3d_info_dim()) == 4' \
	  '    assert len(e1.obs_buf) == n * e1.obs_dim and len(e1.rew_buf) == n' \
	  '    assert len(e1.done_buf) == n and len(e1.info_buf) == n * e1.info_dim' \
	  '    addrs = (ctypes.addressof(e1.obs_buf), ctypes.addressof(e1.rew_buf), ctypes.addressof(e1.done_buf), ctypes.addressof(e1.info_buf))' \
	  '    o1_init = e1.reset(); o2_init = e2.reset()' \
	  '    assert o1_init is e1.obs_buf and ctypes.addressof(o1_init) == addrs[0]' \
	  '    assert bytes(o1_init) == bytes(o2_init) and all(math.isfinite(o1_init[k]) for k in range(len(o1_init)))' \
	  '    init_bytes = bytes(o1_init)' \
	  '    acts = (ctypes.c_float * (n * e1.act_dim))(*([0.85, 0.60] * n))' \
	  '    resets = 0' \
	  '    for _ in range(steps):' \
	  '        o1, r1, d1, i1 = e1.step(acts); o2, r2, d2, i2 = e2.step(acts)' \
	  '        assert (ctypes.addressof(o1), ctypes.addressof(r1), ctypes.addressof(d1), ctypes.addressof(i1)) == addrs' \
	  '        assert bytes(o1) == bytes(o2) and bytes(r1) == bytes(r2) and bytes(d1) == bytes(d2) and bytes(i1) == bytes(i2)' \
	  '        assert all(math.isfinite(o1[k]) for k in range(len(o1)))' \
	  '        assert all(math.isfinite(r1[k]) for k in range(n))' \
	  '        assert all(math.isfinite(i1[k]) for k in range(len(i1)))' \
	  '        resets += sum(d1[k] for k in range(n))' \
	  '    assert bytes(e1.obs_buf) != init_bytes and resets >= n' \
	  '    print(f"CTYPES VEC-ENV PARITY VERIFIED: 2x{n} envs x {steps} steps, {resets} auto-resets, in-place buffers & finite outputs OK")' \
	  'finally:' \
	  '    e1.close(); e2.close()' \
	  | PYTHONPATH="src/training/vec_env$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -

es:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -r src/training/tank3d_multilap.nim

ppo-native:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -r src/training/train_ppo.nim

ppo-blas:
	@./scripts/check_prereqs.sh openblas
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -d:useBlas -d:blasParChunks -r src/training/train_ppo.nim

ppo-blas-256:
	@./scripts/check_prereqs.sh openblas
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -d:useBlas -d:blasParChunks -d:hid256 -r src/training/train_ppo.nim

ppo-bench:
	@./scripts/check_prereqs.sh openblas
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -d:useBlas -d:blasParChunks -d:bench -r src/training/train_ppo.nim

ppo-selfplay:
	@./scripts/check_prereqs.sh openblas
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -o:build/train_selfplay$(EXE_EXT) src/training/train_selfplay.nim
	OPENBLAS_NUM_THREADS=1 ./build/train_selfplay$(EXE_EXT)

ppo-native-n:
	@mkdir -p build
	$(NIMONY) n --opt:speed $(NIM_PATHS) -r src/training/train_ppo.nim

ppo-torch: lib
	$(PYTHON) src/training/vec_env/train_ppo.py --num-envs 64 --total-steps 2000000

BREW_EXTRA := $(filter-out $(SDL3_PREFIX_NATIVE),$(BREW_PREFIX))
CLIENT_INC_LIST := $(if $(SDL3_PREFIX_NATIVE),$(SDL3_PREFIX_NATIVE)/include)$(if $(DEPS_INC_NATIVE),$(if $(SDL3_PREFIX_NATIVE),$(PATH_SEP))$(DEPS_INC_NATIVE))$(if $(BREW_EXTRA),$(if $(or $(SDL3_PREFIX_NATIVE),$(DEPS_INC_NATIVE)),$(PATH_SEP))$(BREW_EXTRA)/include)
CLIENT_LIB_LIST := $(if $(SDL3_PREFIX_NATIVE),$(SDL3_PREFIX_NATIVE)/lib)$(if $(DEPS_LIB_NATIVE),$(if $(SDL3_PREFIX_NATIVE),$(PATH_SEP))$(DEPS_LIB_NATIVE))$(if $(BREW_EXTRA),$(if $(or $(SDL3_PREFIX_NATIVE),$(DEPS_LIB_NATIVE)),$(PATH_SEP))$(BREW_EXTRA)/lib)

CLIENT_ENV = CPATH="$(CLIENT_INC_LIST)$(if $(CLIENT_INC_LIST),$${CPATH:+$(PATH_SEP)$$CPATH},$$CPATH)" \
             LIBRARY_PATH="$(CLIENT_LIB_LIST)$(if $(CLIENT_LIB_LIST),$${LIBRARY_PATH:+$(PATH_SEP)$$LIBRARY_PATH},$$LIBRARY_PATH)"$(if $(filter 0,$(IS_WINDOWS)),$(if $(filter-out /usr,$(SDL3_PREFIX)), \
             LD_RUN_PATH="$(SDL3_PREFIX)/lib"))

rollback:
	@$(CLIENT_ENV) ./scripts/check_prereqs.sh enet
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -o:build/enet_rollback$(EXE_EXT) tests/enet_rollback.nim
	./build/enet_rollback$(EXE_EXT)

wan-test:
	@$(CLIENT_ENV) ./scripts/check_prereqs.sh enet
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -o:build/wan_test$(EXE_EXT) tests/wan_test.nim
	./build/wan_test$(EXE_EXT)

shaders:
	@./scripts/check_prereqs.sh shaders
ifeq ($(IS_WINDOWS),1)
	@DXC_BIN="$${DXC:-$$(command -v dxc 2>/dev/null || command -v dxc.exe 2>/dev/null || find '/c/Program Files (x86)/Windows Kits/10/bin' -path '*/x64/dxc.exe' 2>/dev/null | sort -V | tail -n 1 || true)}"; \
	  DXC="$$DXC_BIN" ./scripts/compile_shaders.sh
else
	./scripts/compile_shaders.sh
endif

client: shaders
	@$(CLIENT_ENV) ./scripts/check_prereqs.sh enet
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -o:build/tank_client$(EXE_EXT) src/game/client/tank_client.nim
	@ls -lh build/tank_client$(EXE_EXT)

client-hud: shaders
	@$(CLIENT_ENV) ./scripts/check_prereqs.sh enet
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -d:hud -o:build/tank_client_hud$(EXE_EXT) src/game/client/tank_client.nim
	@ls -lh build/tank_client_hud$(EXE_EXT)

client-audio: shaders
	@$(CLIENT_ENV) ./scripts/check_prereqs.sh enet
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -d:audio -o:build/tank_client_audio$(EXE_EXT) src/game/client/tank_client.nim
	@ls -lh build/tank_client_audio$(EXE_EXT)

client-full: shaders
	@$(CLIENT_ENV) ./scripts/check_prereqs.sh enet
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -d:hud -d:audio -o:build/tank_client_full$(EXE_EXT) src/game/client/tank_client.nim
	@ls -lh build/tank_client_full$(EXE_EXT)

client-shot: client
	SDL_VIDEODRIVER=offscreen $(CLIENT_BIN) --cam:overview --headless-shot:build/vulkan_overview.ppm --steps:300

client-net-test: client
	rm -f build/host.log build/join.log; \
	  $(CLIENT_BIN) --host 17425 --max-frames:240 > build/host.log 2>&1 & \
	  PID_H=$$!; sleep $(NET_HOST_WAIT); \
	  $(CLIENT_BIN) --join 127.0.0.1 17425 --max-frames:240 > build/join.log 2>&1 & \
	  PID_J=$$!; \
	  RC_H=0; wait $$PID_H || RC_H=$$?; \
	  RC_J=0; wait $$PID_J || RC_J=$$?; \
	  echo "--- HOST (rc=$$RC_H) ---"; cat build/host.log; \
	  echo "--- JOIN (rc=$$RC_J) ---"; cat build/join.log; \
	  test "$$RC_H" -eq 0 && test "$$RC_J" -eq 0 && \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/host.log | tr -d '\r') && \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/join.log | tr -d '\r') && \
	  test -n "$$H1" && test "$$H1" = "$$H2" && echo "2-PEER BIT-EXACT VERIFIED: $$H1"

client-net-test-full: client-full
	rm -f build/host_full.log build/join_full.log; \
	  $(CLIENT_FULL_BIN) --host 17426 --max-frames:240 > build/host_full.log 2>&1 & \
	  PID_H=$$!; sleep $(NET_HOST_WAIT); \
	  $(CLIENT_FULL_BIN) --join 127.0.0.1 17426 --max-frames:240 > build/join_full.log 2>&1 & \
	  PID_J=$$!; \
	  RC_H=0; wait $$PID_H || RC_H=$$?; \
	  RC_J=0; wait $$PID_J || RC_J=$$?; \
	  echo "--- HOST (rc=$$RC_H) ---"; cat build/host_full.log; \
	  echo "--- JOIN (rc=$$RC_J) ---"; cat build/join_full.log; \
	  test "$$RC_H" -eq 0 && test "$$RC_J" -eq 0 && \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/host_full.log | tr -d '\r') && \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/join_full.log | tr -d '\r') && \
	  test -n "$$H1" && test "$$H1" = "$$H2" && \
	  grep -q 'audio(cannons=1,impacts=1)' build/host_full.log && \
	  grep -q 'audio(cannons=1,impacts=1)' build/join_full.log && \
	  echo "2-PEER FULL BIT-EXACT + AUDIO DEDUP VERIFIED: $$H1"

client-net-auth-test: client
	rm -f build/auth_host.log build/auth_bad.log build/auth_good.log; \
	  $(CLIENT_BIN) --host 17427 --room:secret42 --max-frames:60 > build/auth_host.log 2>&1 & \
	  PID_H=$$!; sleep $(NET_HOST_WAIT); \
	  RC_BAD=0; $(CLIENT_BIN) --join 127.0.0.1 17427 --room:wrongcode --max-frames:60 > build/auth_bad.log 2>&1 || RC_BAD=$$?; \
	  sleep 0.15; \
	  $(CLIENT_BIN) --join 127.0.0.1 17427 --room:secret42 --max-frames:60 > build/auth_good.log 2>&1 & \
	  PID_G=$$!; \
	  RC_H=0; wait $$PID_H || RC_H=$$?; \
	  RC_G=0; wait $$PID_G || RC_G=$$?; \
	  echo "--- AUTH BAD (rc=$$RC_BAD) ---"; cat build/auth_bad.log; \
	  echo "--- AUTH HOST (rc=$$RC_H) ---"; cat build/auth_host.log; \
	  echo "--- AUTH GOOD (rc=$$RC_G) ---"; cat build/auth_good.log; \
	  test "$$RC_BAD" -eq 0 && test "$$RC_H" -eq 0 && test "$$RC_G" -eq 0 && \
	  grep -q "Invalid room code or protocol mismatch" build/auth_bad.log && \
	  grep -q "frame=0" build/auth_bad.log && \
	  grep -q "rejected peer" build/auth_host.log && \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/auth_host.log | tr -d '\r') && \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/auth_good.log | tr -d '\r') && \
	  test -n "$$H1" && test "$$H1" = "$$H2" && \
	  echo "ENET ROOM-TOKEN AUTH VERIFIED (bad rejected, valid matched: $$H1)"

client-wan-test: client wan-test
	rm -f build/ci_match.rep build/wan_host.log build/wan_join.log build/wan_rep.log; \
	  $(CLIENT_BIN) --host 17428 --input-delay:1 --record-rep:build/ci_match.rep --max-frames:240 > build/wan_host.log 2>&1 & \
	  PID_H=$$!; sleep $(NET_HOST_WAIT); \
	  $(CLIENT_BIN) --join 127.0.0.1 17428 --input-delay:1 --max-frames:240 > build/wan_join.log 2>&1 & \
	  PID_J=$$!; \
	  RC_H=0; wait $$PID_H || RC_H=$$?; \
	  RC_J=0; wait $$PID_J || RC_J=$$?; \
	  RC_R=0; $(CLIENT_BIN) --play-rep:build/ci_match.rep --headless > build/wan_rep.log 2>&1 || RC_R=$$?; \
	  echo "--- WAN HOST (rc=$$RC_H) ---"; cat build/wan_host.log; \
	  echo "--- WAN JOIN (rc=$$RC_J) ---"; cat build/wan_join.log; \
	  echo "--- WAN REPLAY (rc=$$RC_R) ---"; cat build/wan_rep.log; \
	  test "$$RC_H" -eq 0 && test "$$RC_J" -eq 0 && test "$$RC_R" -eq 0 && \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/wan_host.log | tr -d '\r') && \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/wan_join.log | tr -d '\r') && \
	  H3=$$(grep -o 'FNV1a64=[0-9]*' build/wan_rep.log | tr -d '\r') && \
	  test -n "$$H1" && test "$$H1" = "$$H2" && test "$$H1" = "$$H3" && \
	  echo "WAN INPUT-DELAY + DETERMINISTIC .REP REPLAY VERIFIED: $$H1"

test-vec-env: lib
	@mkdir -p build
	$(CC) -std=c11 -Wall -Wextra -Werror -Isrc/training/vec_env tests/test_vec_env_c.c -Lbuild $(VEC_ENV_RPATH) -ltank3d_env -lm -o build/test_vec_env_c$(EXE_EXT)
	./build/test_vec_env_c$(EXE_EXT)
	$(PYTHON) tests/test_vec_env_abi.py

test-sdl3-abi:
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra -I"$(SDL3_PREFIX_NATIVE)/include" -c tests/test_sdl3_abi_helper.c -o build/test_sdl3_abi_helper.o
	$(CLIENT_ENV) $(NIMONY) c --nimcache:build/nc_sdl3_abi $(NIM_PATHS) --passL:"$(CURDIR_NATIVE)/build/test_sdl3_abi_helper.o" -o:build/test_sdl3_abi$(EXE_EXT) tests/test_sdl3_abi.nim
	./build/test_sdl3_abi$(EXE_EXT)

test-cgltf:
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra tests/test_cgltf_malformed.c "$(DEPS_LIB_NATIVE)/libgltf_tank.a" -o build/test_cgltf_malformed$(EXE_EXT)
	./build/test_cgltf_malformed$(EXE_EXT)
	$(CC) -O2 -Wall -Wextra -DTANK_GLTF_TEST_HOOKS -I"$(DEPS_DIR_NATIVE)/cgltf" tests/test_cgltf_malformed.c third_party/cgltf_shim.c -o build/test_cgltf_malformed_hooks$(EXE_EXT)
	./build/test_cgltf_malformed_hooks$(EXE_EXT)

test-wave1-client: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -d:audio $(NIM_PATHS) -o:build/test_wave1_client$(EXE_EXT) tests/test_wave1_client.nim
	./build/test_wave1_client$(EXE_EXT)
	@rm -f build/ci_gpu_fail.ppm
	! SDL_VIDEODRIVER=offscreen SDL_GPU_DRIVER=nonexistent $(CLIENT_BIN) --headless-shot:build/ci_gpu_fail.ppm --steps:5
	test ! -e build/ci_gpu_fail.ppm

test-wave1: test-vec-env test-sdl3-abi test-cgltf test-wave1-client

test-audio-dedup:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_audio_dedup -d:audio $(NIM_PATHS) -o:build/test_audio_dedup$(EXE_EXT) tests/test_audio_dedup.nim
	./build/test_audio_dedup$(EXE_EXT)

test-wave2-net:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave2_net $(NIM_PATHS) -o:build/test_wave2_net$(EXE_EXT) tests/test_wave2_net.nim
	./build/test_wave2_net$(EXE_EXT)

test-wave2-replay: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave2_replay $(NIM_PATHS) -o:build/test_wave2_replay$(EXE_EXT) tests/test_wave2_replay.nim
	./build/test_wave2_replay$(EXE_EXT)

test-wave2-events:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave2_events -d:audio $(NIM_PATHS) -o:build/test_wave2_events$(EXE_EXT) tests/test_wave2_events.nim
	./build/test_wave2_events$(EXE_EXT)

test-wave2: test-audio-dedup test-wave2-net test-wave2-replay test-wave2-events

test-gltf-nodes: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_gltf_nodes $(NIM_PATHS) -o:build/test_gltf_nodes$(EXE_EXT) tests/test_gltf_nodes.nim
	./build/test_gltf_nodes$(EXE_EXT)

test-cross-os-hash:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_cross_os_hash $(NIM_PATHS) -o:build/test_cross_os_hash$(EXE_EXT) tests/test_cross_os_hash.nim
	./build/test_cross_os_hash$(EXE_EXT)

test-wave4-ppo:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ppo_sc $(NIM_PATHS) -o:build/test_wave4_ppo_sc$(EXE_EXT) tests/test_wave4_ppo.nim
	./build/test_wave4_ppo_sc$(EXE_EXT)
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ppo_blas -d:useBlas -d:blasParChunks $(NIM_PATHS) -o:build/test_wave4_ppo_blas$(EXE_EXT) tests/test_wave4_ppo.nim
	OPENBLAS_NUM_THREADS=1 ./build/test_wave4_ppo_blas$(EXE_EXT)
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ppo_blas256 -d:useBlas -d:blasParChunks -d:hid256 $(NIM_PATHS) -o:build/test_wave4_ppo_blas256$(EXE_EXT) tests/test_wave4_ppo.nim
	OPENBLAS_NUM_THREADS=1 ./build/test_wave4_ppo_blas256$(EXE_EXT)

test-ppo-loader:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_ppo_policy_loader $(NIM_PATHS) -o:build/test_ppo_policy_loader$(EXE_EXT) tests/test_ppo_policy_loader.nim
	./build/test_ppo_policy_loader$(EXE_EXT)

test-train-ppo-py:
	$(PYTHON) tests/test_train_ppo_py.py

test-wave4-selfplay:
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) $(NIM_PATHS) -o:build/train_selfplay$(EXE_EXT) src/training/train_selfplay.nim
	OPENBLAS_NUM_THREADS=1 ./build/train_selfplay$(EXE_EXT) --eval-only
	OPENBLAS_NUM_THREADS=1 ./build/train_selfplay$(EXE_EXT) --grad-check
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_selfplay $(NIM_PATHS) -o:build/test_wave4_selfplay$(EXE_EXT) tests/test_wave4_selfplay.nim
	OPENBLAS_NUM_THREADS=1 ./build/test_wave4_selfplay$(EXE_EXT)

test-wave4-ars:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ars $(NIM_PATHS) -o:build/test_wave4_ars$(EXE_EXT) tests/test_wave4_ars.nim
	./build/test_wave4_ars$(EXE_EXT)

test-wave4: test-wave4-ppo test-ppo-loader test-train-ppo-py test-wave4-selfplay test-wave4-ars

soil-sweep:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_soil_sweep $(NIM_PATHS) -o:build/soil_sweep$(EXE_EXT) src/training/soil_sweep.nim
	./build/soil_sweep$(EXE_EXT)

test-play-html:
	$(PYTHON) scripts/export_play_weights.py --check-all play.html
	node tests/test_play_html.mjs

test-wave5-physics:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave5_physics $(NIM_PATHS) -o:build/test_wave5_physics$(EXE_EXT) tests/test_wave5_physics.nim
	./build/test_wave5_physics$(EXE_EXT)

test-wave5-graphics-audio: shaders client client-full
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave5_gfx_audio -d:audio $(NIM_PATHS) -o:build/test_wave5_graphics_audio$(EXE_EXT) tests/test_wave5_graphics_audio.nim
	./build/test_wave5_graphics_audio$(EXE_EXT)

test-wave5: test-play-html test-wave5-physics test-wave5-graphics-audio

test-wave6-deps:
	bash tests/test_wave6_deps.sh

test-wave6-makefile:
	bash tests/test_wave6_makefile.sh

test-wave6: test-wave6-deps test-wave6-makefile

check-flmm:
	@PYTHON="$(PYTHON)" ./scripts/check_prereqs.sh python
	$(PYTHON) scripts/check_flmm.py --min-stars 5 --max-h-pct 0.0 --max-vh-pct 0.0

deps:
	SDL3_PREFIX="$(DEPS_SDL3_PREFIX)" DEPS_DIR="$(DEPS_DIR)" ./scripts/build_deps.sh

test-invariants:
	@PYTHON="$(PYTHON)" ./scripts/check_prereqs.sh python
	NIMONY="$(NIMONY)" SDL3_PREFIX="$(SDL3_PREFIX)" ./scripts/test_invariants.sh

ifeq ($(IS_WINDOWS),1)
release-pkg: rollback client client-hud client-audio client-full
	MINGW_BIN="$${MINGW_BIN:-$(SDL3_PREFIX)/bin}" ./scripts/package_release_win.sh "$(VERSION)"
else ifeq ($(IS_DARWIN),1)
release-pkg: rollback client client-hud client-audio client-full
	SDL3_PREFIX="$(SDL3_PREFIX)" ./scripts/package_release_macos.sh "$(VERSION)"
else
release-pkg: lib rollback client client-hud client-audio client-full
	SDL3_PREFIX="$(SDL3_PREFIX)" ./scripts/package_release.sh "$(VERSION)"
endif

release-video: client-full
	./scripts/render_duel_video.sh build/dist/duel-ppo-race.mp4

play:
	@echo "Open http://localhost:8080/play.html (or open play.html directly in any browser)"
	$(PYTHON) -m http.server 8080

clean:
	rm -rf build nimcache __pycache__

