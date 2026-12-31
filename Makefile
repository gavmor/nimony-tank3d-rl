NIMONY ?= nimony
PYTHON ?= python3
# Safe on the C backend because tank3d_core.nim sets {.passC: "-ffp-contract=off".}.
# Do NOT pass --cpuPreset:x86-64-v3 to `nimony n` (see issue #1).
C_PRESET ?= --cpuPreset:x86-64-v3

.PHONY: all lib bench es ppo-native ppo-blas ppo-blas-256 ppo-bench ppo-native-n ppo-torch rollback play clean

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

ppo-native-n:
	@mkdir -p build
	$(NIMONY) n --opt:speed -r train_ppo.nim

ppo-torch: lib
	$(PYTHON) train_ppo.py --num-envs 64 --total-steps 2000000

rollback:
	@mkdir -p build
	$(NIMONY) c --opt:speed $(C_PRESET) -o:build/enet_rollback enet_rollback.nim
	./build/enet_rollback

play:
	@echo "Open http://localhost:8080/play.html (or open play.html directly in any browser)"
	$(PYTHON) -m http.server 8080

clean:
	rm -rf build nimcache __pycache__
