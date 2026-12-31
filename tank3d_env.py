"""Zero-copy Python ctypes wrapper for Nimony 6.0.0 libtank3d_env.so.

Works with PyTorch tensors (zero-copy via data_ptr()), NumPy arrays, or stdlib ctypes.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Any

_NIM_INITIALIZED = False


def _load_lib(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    global _NIM_INITIALIZED
    if lib_path is None:
        lib_path = Path(__file__).resolve().parent / "build" / "libtank3d_env.so"
    lib = ctypes.CDLL(str(lib_path))

    lib.NimMain.argtypes = []
    lib.NimMain.restype = None
    if not _NIM_INITIALIZED:
        lib.NimMain()
        _NIM_INITIALIZED = True

    lib.tank3d_obs_dim.argtypes = []
    lib.tank3d_obs_dim.restype = ctypes.c_int32

    lib.tank3d_act_dim.argtypes = []
    lib.tank3d_act_dim.restype = ctypes.c_int32

    lib.tank3d_info_dim.argtypes = []
    lib.tank3d_info_dim.restype = ctypes.c_int32

    lib.tank3d_create.argtypes = [ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32]
    lib.tank3d_create.restype = ctypes.c_void_p

    lib.tank3d_destroy.argtypes = [ctypes.c_void_p]
    lib.tank3d_destroy.restype = None

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.tank3d_reset_all.argtypes = [ctypes.c_void_p, c_f32_p]
    lib.tank3d_reset_all.restype = None

    lib.tank3d_step.argtypes = [
        ctypes.c_void_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_u8_p,
        c_f32_p,
    ]
    lib.tank3d_step.restype = None
    return lib


class Tank3DVecEnv:
    """Vectorized 3D 6-DOF tracked tank + multi-lap deformable soil environment.

    All N environments step concurrently inside Nimony via `std/parfor` (`||<`).
    Terminated/truncated episodes auto-reset in place; terminal stats are written to
    `info[i] = [episode_return, gates_cleared, max_rut_m, finished_flag]`.
    """

    def __init__(
        self,
        num_envs: int = 64,
        seed: int = 42,
        domain_rand: bool = True,
        backend: str = "auto",
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self.lib = _load_lib(lib_path)
        self.num_envs = int(num_envs)
        self.obs_dim = int(self.lib.tank3d_obs_dim())
        self.act_dim = int(self.lib.tank3d_act_dim())
        self.info_dim = int(self.lib.tank3d_info_dim())
        self._handle = self.lib.tank3d_create(
            self.num_envs, int(seed), 1 if domain_rand else 0
        )
        if not self._handle:
            raise RuntimeError("tank3d_create returned NULL")

        # Select buffer backend: torch (zero-copy CPU tensor) > numpy > ctypes
        if backend == "auto":
            try:
                import torch  # noqa: F401
                backend = "torch"
            except ImportError:
                try:
                    import numpy  # noqa: F401
                    backend = "numpy"
                except ImportError:
                    backend = "ctypes"
        self.backend = backend

        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)

        if backend == "torch":
            import torch

            self._torch = torch
            self.obs_buf = torch.empty((self.num_envs, self.obs_dim), dtype=torch.float32)
            self.rew_buf = torch.empty((self.num_envs,), dtype=torch.float32)
            self.done_buf = torch.empty((self.num_envs,), dtype=torch.uint8)
            self.info_buf = torch.empty((self.num_envs, self.info_dim), dtype=torch.float32)
            self._obs_ptr = ctypes.cast(self.obs_buf.data_ptr(), c_f32_p)
            self._rew_ptr = ctypes.cast(self.rew_buf.data_ptr(), c_f32_p)
            self._done_ptr = ctypes.cast(self.done_buf.data_ptr(), c_u8_p)
            self._info_ptr = ctypes.cast(self.info_buf.data_ptr(), c_f32_p)
        elif backend == "numpy":
            import numpy as np

            self._np = np
            self.obs_buf = np.empty((self.num_envs, self.obs_dim), dtype=np.float32)
            self.rew_buf = np.empty((self.num_envs,), dtype=np.float32)
            self.done_buf = np.empty((self.num_envs,), dtype=np.uint8)
            self.info_buf = np.empty((self.num_envs, self.info_dim), dtype=np.float32)
            self._obs_ptr = self.obs_buf.ctypes.data_as(c_f32_p)
            self._rew_ptr = self.rew_buf.ctypes.data_as(c_f32_p)
            self._done_ptr = self.done_buf.ctypes.data_as(c_u8_p)
            self._info_ptr = self.info_buf.ctypes.data_as(c_f32_p)
        else:
            self.obs_buf = (ctypes.c_float * (self.num_envs * self.obs_dim))()
            self.rew_buf = (ctypes.c_float * self.num_envs)()
            self.done_buf = (ctypes.c_uint8 * self.num_envs)()
            self.info_buf = (ctypes.c_float * (self.num_envs * self.info_dim))()
            self._obs_ptr = self.obs_buf
            self._rew_ptr = self.rew_buf
            self._done_ptr = self.done_buf
            self._info_ptr = self.info_buf

    def reset(self) -> Any:
        self.lib.tank3d_reset_all(self._handle, self._obs_ptr)
        return self.obs_buf

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any]:
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        if self.backend == "torch":
            a = actions
            if a.device.type != "cpu" or a.dtype != self._torch.float32 or not a.is_contiguous():
                a = a.detach().to(device="cpu", dtype=self._torch.float32).contiguous()
            act_ptr = ctypes.cast(a.data_ptr(), c_f32_p)
        elif self.backend == "numpy":
            a = self._np.ascontiguousarray(actions, dtype=self._np.float32)
            act_ptr = a.ctypes.data_as(c_f32_p)
        else:
            act_ptr = actions

        self.lib.tank3d_step(
            self._handle,
            act_ptr,
            self._obs_ptr,
            self._rew_ptr,
            self._done_ptr,
            self._info_ptr,
        )
        return self.obs_buf, self.rew_buf, self.done_buf, self.info_buf

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.tank3d_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


if __name__ == "__main__":
    import math
    import time

    num_envs, steps = 64, 1600
    env = Tank3DVecEnv(num_envs=num_envs, seed=42, domain_rand=True, backend="ctypes")
    env.reset()
    acts = (ctypes.c_float * (num_envs * 2))(*([0.85, 0.60] * num_envs))
    t0 = time.perf_counter()
    resets = 0
    for _ in range(steps):
        o, r, d, info = env.step(acts)
        resets += sum(d[i] for i in range(num_envs))
    dt = time.perf_counter() - t0
    assert all(math.isfinite(o[k]) for k in range(num_envs * env.obs_dim))
    print(
        f"{num_envs} envs x {steps} steps = {num_envs * steps:,} 3D steps in "
        f"{dt * 1000:.1f} ms ({int(num_envs * steps / dt):,} env-steps/sec, {resets} auto-resets)"
    )
    env.close()

