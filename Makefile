NIMONY ?= nimony
PYTHON ?= python3
CC ?= cc
UNAME_M := $(shell uname -m)
# Safe on the C backend because tank3d_core.nim sets {.passC: "-ffp-contract=off".}.
# Do NOT pass --cpuPreset:x86-64-v3 to `nimony n` (see issue #1) or on arm64 hosts.
ifeq ($(UNAME_M),x86_64)
C_PRESET ?= --cpuPreset:x86-64-v3
else
C_PRESET ?=
endif
# Optional custom prefixes (leave empty when libs are installed system-wide)
SDL3_PREFIX ?= $(shell if pkg-config --exists sdl3 2>/dev/null; then pkg-config --variable=prefix sdl3; elif [ -d "$$HOME/sdl3" ]; then echo "$$HOME/sdl3"; fi)
DEPS_LIB ?= $(shell if [ -d "$$HOME/deps/lib" ]; then echo "$$HOME/deps/lib"; fi)
BREW_PREFIX ?= $(shell if [ -d "/opt/homebrew" ]; then echo "/opt/homebrew"; fi)

.PHONY: all lib bench es ppo-native ppo-blas ppo-blas-256 ppo-bench ppo-selfplay ppo-native-n ppo-torch rollback shaders client client-hud client-audio client-full client-shot client-net-test client-net-test-full client-net-auth-test client-wan-test test-vec-env test-sdl3-abi test-cgltf test-wave1-client test-wave1 test-audio-dedup test-wave2-net test-wave2-replay test-wave2-events test-wave2 check-flmm deps test-invariants release-pkg release-video play clean

all: lib

lib:
	@mkdir -p build
	$(NIMONY) c --app:lib --opt:speed $(C_PRESET) tank3d_vec_env.nim
	@SO=$$(find nimcache -name 'libtank3d_vec_env.so' | head -n 1); \
	  test -n "$$SO" || (echo "Error: libtank3d_vec_env.so not found in nimcache/" >&2; exit 1); \
	  cp "$$SO" build/libtank3d_env.so
	@ls -lh build/libtank3d_env.so

bench: lib
	$(PYTHON) tank3d_env.py

es:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) -r tank3d_multilap.nim

ppo-native:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) -r train_ppo.nim

ppo-blas:
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) -d:useBlas -d:blasParChunks -r train_ppo.nim

ppo-blas-256:
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) -d:useBlas -d:blasParChunks -d:hid256 -r train_ppo.nim

ppo-bench:
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) -d:useBlas -d:blasParChunks -d:bench -r train_ppo.nim

ppo-selfplay:
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) -o:build/train_selfplay train_selfplay.nim
	OPENBLAS_NUM_THREADS=1 ./build/train_selfplay

ppo-native-n:
	@mkdir -p build
	$(NIMONY) n --opt:speed -r train_ppo.nim

ppo-torch: lib
	$(PYTHON) train_ppo.py --num-envs 64 --total-steps 2000000

rollback:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -o:build/enet_rollback enet_rollback.nim
	./build/enet_rollback

shaders:
	./scripts/compile_shaders.sh

CLIENT_ENV = CPATH="$(if $(SDL3_PREFIX),$(SDL3_PREFIX)/include:)$(if $(BREW_PREFIX),$(BREW_PREFIX)/include:)$$CPATH" \
             LIBRARY_PATH="$(if $(SDL3_PREFIX),$(SDL3_PREFIX)/lib:)$(if $(DEPS_LIB),$(DEPS_LIB):)$(if $(BREW_PREFIX),$(BREW_PREFIX)/lib:)$$LIBRARY_PATH" \
             LD_RUN_PATH="$(SDL3_PREFIX)/lib"

client: shaders
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -o:build/tank_client tank_client.nim
	@ls -lh build/tank_client

client-hud: shaders
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -d:hud -o:build/tank_client_hud tank_client.nim
	@ls -lh build/tank_client_hud

client-audio: shaders
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -d:audio -o:build/tank_client_audio tank_client.nim
	@ls -lh build/tank_client_audio

client-full: shaders
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -d:hud -d:audio -o:build/tank_client_full tank_client.nim
	@ls -lh build/tank_client_full

client-shot: client
	SDL_VIDEODRIVER=offscreen ./build/tank_client --cam:overview --headless-shot:build/vulkan_overview.ppm --steps:300

client-net-test: client
	./build/tank_client --host 17425 --max-frames:240 > build/host.log 2>&1 & \
	  PID_H=$$!; sleep 0.25; \
	  ./build/tank_client --join 127.0.0.1 17425 --max-frames:240 > build/join.log 2>&1 & \
	  PID_J=$$!; wait $$PID_H; wait $$PID_J; \
	  echo "--- HOST ---"; cat build/host.log; \
	  echo "--- JOIN ---"; cat build/join.log; \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/host.log); \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/join.log); \
	  test -n "$$H1" && test "$$H1" = "$$H2" && echo "2-PEER BIT-EXACT VERIFIED: $$H1"

client-net-test-full: client-full
	./build/tank_client_full --host 17426 --max-frames:240 > build/host_full.log 2>&1 & \
	  PID_H=$$!; sleep 0.25; \
	  ./build/tank_client_full --join 127.0.0.1 17426 --max-frames:240 > build/join_full.log 2>&1 & \
	  PID_J=$$!; wait $$PID_H; wait $$PID_J; \
	  echo "--- HOST ---"; cat build/host_full.log; \
	  echo "--- JOIN ---"; cat build/join_full.log; \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/host_full.log); \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/join_full.log); \
	  test -n "$$H1" && test "$$H1" = "$$H2" && \
	  grep -q 'audio(cannons=1,impacts=1)' build/host_full.log && \
	  grep -q 'audio(cannons=1,impacts=1)' build/join_full.log && \
	  echo "2-PEER FULL BIT-EXACT + AUDIO DEDUP VERIFIED: $$H1"

client-net-auth-test: client
	./build/tank_client --host 17427 --room:secret42 --max-frames:60 > build/auth_host.log 2>&1 & \
	  PID_H=$$!; sleep 0.25; \
	  ./build/tank_client --join 127.0.0.1 17427 --room:wrongcode --max-frames:60 > build/auth_bad.log 2>&1 || true; \
	  sleep 0.15; \
	  ./build/tank_client --join 127.0.0.1 17427 --room:secret42 --max-frames:60 > build/auth_good.log 2>&1 & \
	  PID_G=$$!; wait $$PID_H; wait $$PID_G; \
	  echo "--- AUTH BAD ---"; cat build/auth_bad.log; \
	  echo "--- AUTH HOST ---"; cat build/auth_host.log; \
	  echo "--- AUTH GOOD ---"; cat build/auth_good.log; \
	  grep -q "Invalid room code or protocol mismatch" build/auth_bad.log && \
	  grep -q "frame=0" build/auth_bad.log && \
	  grep -q "rejected peer" build/auth_host.log && \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/auth_host.log); \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/auth_good.log); \
	  test -n "$$H1" && test "$$H1" = "$$H2" && \
	  echo "ENET ROOM-TOKEN AUTH VERIFIED (bad rejected, valid matched: $$H1)"

client-wan-test: client
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) -o:build/wan_test wan_test.nim
	./build/wan_test
	./build/tank_client --host 17428 --input-delay:1 --record-rep:build/ci_match.rep --max-frames:240 > build/wan_host.log 2>&1 & \
	  PID_H=$$!; sleep 0.25; \
	  ./build/tank_client --join 127.0.0.1 17428 --input-delay:1 --max-frames:240 > build/wan_join.log 2>&1 & \
	  PID_J=$$!; wait $$PID_H; wait $$PID_J; \
	  ./build/tank_client --play-rep:build/ci_match.rep --headless > build/wan_rep.log 2>&1; \
	  cat build/wan_host.log; cat build/wan_rep.log; \
	  H1=$$(grep -o 'FNV1a64=[0-9]*' build/wan_host.log); \
	  H2=$$(grep -o 'FNV1a64=[0-9]*' build/wan_join.log); \
	  H3=$$(grep -o 'FNV1a64=[0-9]*' build/wan_rep.log); \
	  test -n "$$H1" && test "$$H1" = "$$H2" && test "$$H1" = "$$H3" && \
	  echo "WAN INPUT-DELAY + DETERMINISTIC .REP REPLAY VERIFIED: $$H1"

test-vec-env: lib
	@mkdir -p build
	$(CC) -std=c11 -Wall -Wextra -Werror -I. tests/test_vec_env_c.c -Lbuild -Wl,-rpath,'$$ORIGIN' -ltank3d_env -lm -o build/test_vec_env_c
	./build/test_vec_env_c
	$(PYTHON) tests/test_vec_env_abi.py

test-sdl3-abi:
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra -I$(SDL3_PREFIX)/include -c tests/test_sdl3_abi_helper.c -o build/test_sdl3_abi_helper.o
	$(CLIENT_ENV) $(NIMONY) c --nimcache:build/nc_sdl3_abi -p:. --passL:"$(CURDIR)/build/test_sdl3_abi_helper.o" -o:build/test_sdl3_abi tests/test_sdl3_abi.nim
	./build/test_sdl3_abi

test-cgltf:
	@mkdir -p build
	$(CC) -O2 -Wall -Wextra tests/test_cgltf_malformed.c "$(DEPS_LIB)/libgltf_tank.a" -o build/test_cgltf_malformed
	./build/test_cgltf_malformed
	$(CC) -O2 -Wall -Wextra -DTANK_GLTF_TEST_HOOKS -I"$(HOME)/deps/cgltf" tests/test_cgltf_malformed.c third_party/cgltf_shim.c -o build/test_cgltf_malformed_hooks
	./build/test_cgltf_malformed_hooks

test-wave1-client: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -d:audio -p:. -o:build/test_wave1_client tests/test_wave1_client.nim
	./build/test_wave1_client
	@rm -f build/ci_gpu_fail.ppm
	! SDL_VIDEODRIVER=offscreen SDL_GPU_DRIVER=nonexistent ./build/tank_client --headless-shot:build/ci_gpu_fail.ppm --steps:5
	test ! -e build/ci_gpu_fail.ppm

test-wave1: test-vec-env test-sdl3-abi test-cgltf test-wave1-client

test-audio-dedup:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_audio_dedup -d:audio -p:. -o:build/test_audio_dedup tests/test_audio_dedup.nim
	./build/test_audio_dedup

test-wave2-net:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave2_net -p:. -o:build/test_wave2_net tests/test_wave2_net.nim
	./build/test_wave2_net

test-wave2-replay: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave2_replay -p:. -o:build/test_wave2_replay tests/test_wave2_replay.nim
	./build/test_wave2_replay

test-wave2-events:
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave2_events -d:audio -p:. -o:build/test_wave2_events tests/test_wave2_events.nim
	./build/test_wave2_events

test-wave2: test-audio-dedup test-wave2-net test-wave2-replay test-wave2-events

check-flmm:
	$(PYTHON) scripts/check_flmm.py --min-stars 5 --max-h-pct 0.0 --max-vh-pct 0.0

deps:
	./scripts/build_deps.sh

test-invariants:
	NIMONY="$(NIMONY)" SDL3_PREFIX="$(SDL3_PREFIX)" ./scripts/test_invariants.sh

release-pkg: lib rollback client client-hud client-audio client-full
	SDL3_PREFIX="$(SDL3_PREFIX)" ./scripts/package_release.sh "$(VERSION)"

release-video: client-full
	./scripts/render_duel_video.sh build/dist/duel-ppo-race.mp4

play:
	@echo "Open http://localhost:8080/play.html (or open play.html directly in any browser)"
	$(PYTHON) -m http.server 8080

clean:
	rm -rf build nimcache __pycache__

