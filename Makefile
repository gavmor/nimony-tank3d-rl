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

CLIENT_BIN ?= ./build/tank_client
CLIENT_FULL_BIN ?= ./build/tank_client_full

.PHONY: all lib bench test-ctypes-env es ppo-native ppo-blas ppo-blas-256 ppo-bench ppo-selfplay ppo-native-n ppo-torch rollback shaders client client-hud client-audio client-full client-shot client-net-test client-net-test-full client-net-auth-test client-wan-test test-vec-env test-sdl3-abi test-cgltf test-wave1-client test-wave1 test-audio-dedup test-wave2-net test-wave2-replay test-wave2-events test-wave2 test-gltf-nodes test-cross-os-hash test-wave4-ppo test-ppo-loader test-train-ppo-py test-wave4-selfplay test-wave4-ars test-wave4 check-flmm deps test-invariants release-pkg release-video play clean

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
	  | $(PYTHON) -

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
	rm -f build/host.log build/join.log; \
	  $(CLIENT_BIN) --host 17425 --max-frames:240 > build/host.log 2>&1 & \
	  PID_H=$$!; sleep 0.25; \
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
	  PID_H=$$!; sleep 0.25; \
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
	  PID_H=$$!; sleep 0.25; \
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

client-wan-test: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) -o:build/wan_test wan_test.nim
	./build/wan_test
	rm -f build/ci_match.rep build/wan_host.log build/wan_join.log build/wan_rep.log; \
	  $(CLIENT_BIN) --host 17428 --input-delay:1 --record-rep:build/ci_match.rep --max-frames:240 > build/wan_host.log 2>&1 & \
	  PID_H=$$!; sleep 0.25; \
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

test-gltf-nodes: client
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_gltf_nodes -p:. -o:build/test_gltf_nodes tests/test_gltf_nodes.nim
	./build/test_gltf_nodes

test-cross-os-hash:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_cross_os_hash -p:. -o:build/test_cross_os_hash tests/test_cross_os_hash.nim
	./build/test_cross_os_hash

test-wave4-ppo:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ppo_sc -p:. -o:build/test_wave4_ppo_sc tests/test_wave4_ppo.nim
	./build/test_wave4_ppo_sc
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ppo_blas -d:useBlas -d:blasParChunks -p:. -o:build/test_wave4_ppo_blas tests/test_wave4_ppo.nim
	OPENBLAS_NUM_THREADS=1 ./build/test_wave4_ppo_blas
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ppo_blas256 -d:useBlas -d:blasParChunks -d:hid256 -p:. -o:build/test_wave4_ppo_blas256 tests/test_wave4_ppo.nim
	OPENBLAS_NUM_THREADS=1 ./build/test_wave4_ppo_blas256

test-ppo-loader:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_ppo_policy_loader -p:. -o:build/test_ppo_policy_loader tests/test_ppo_policy_loader.nim
	./build/test_ppo_policy_loader

test-train-ppo-py:
	$(PYTHON) tests/test_train_ppo_py.py

test-wave4-selfplay:
	@mkdir -p build
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) -o:build/train_selfplay train_selfplay.nim
	OPENBLAS_NUM_THREADS=1 ./build/train_selfplay --eval-only
	OPENBLAS_NUM_THREADS=1 ./build/train_selfplay --grad-check
	OPENBLAS_NUM_THREADS=1 $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_selfplay -p:. -o:build/test_wave4_selfplay tests/test_wave4_selfplay.nim
	OPENBLAS_NUM_THREADS=1 ./build/test_wave4_selfplay

test-wave4-ars:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave4_ars -p:. -o:build/test_wave4_ars tests/test_wave4_ars.nim
	./build/test_wave4_ars

test-wave4: test-wave4-ppo test-ppo-loader test-train-ppo-py test-wave4-selfplay test-wave4-ars

soil-sweep:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_soil_sweep -p:. -o:build/soil_sweep soil_sweep.nim
	./build/soil_sweep

test-play-html:
	$(PYTHON) scripts/export_play_weights.py --check-all play.html
	node tests/test_play_html.mjs

test-wave5-physics:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave5_physics -p:. -o:build/test_wave5_physics tests/test_wave5_physics.nim
	./build/test_wave5_physics

test-wave5-graphics-audio: shaders client client-full
	@mkdir -p build
	$(CLIENT_ENV) $(NIMONY) c --opt:speed $(C_PRESET) --nimcache:build/nc_wave5_gfx_audio -d:audio -p:. -o:build/test_wave5_graphics_audio tests/test_wave5_graphics_audio.nim
	./build/test_wave5_graphics_audio

test-wave5: test-play-html test-wave5-physics test-wave5-graphics-audio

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

