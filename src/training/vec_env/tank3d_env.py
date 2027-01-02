"""Zero-copy Python ctypes wrapper for Nimony 6.0.0 libtank3d_env (.so/.dylib/.dll).

Works with PyTorch tensors (zero-copy via data_ptr()), NumPy arrays, or stdlib ctypes.
"""

from __future__ import annotations

import ctypes
import operator
import os
import sys
from pathlib import Path
from typing import Any

_NIM_INITIALIZED = False
_INT32_MAX = (1 << 31) - 1
_VALID_BACKENDS = ("auto", "torch", "numpy", "ctypes")


def _default_lib_name(platform: str | None = None) -> str:
    plat = sys.platform if platform is None else platform
    if plat == "darwin":
        return "libtank3d_env.dylib"
    if plat in ("win32", "cygwin", "msys"):
        return "libtank3d_env.dll"
    return "libtank3d_env.so"


def _validate_num_envs(num_envs: int) -> int:
    if isinstance(num_envs, bool):
        raise TypeError("num_envs must be an int, not bool")
    try:
        n = operator.index(num_envs)
    except TypeError as exc:
        raise TypeError(f"num_envs must be an integer, got {type(num_envs).__name__}") from exc
    if n < 1 or n > _INT32_MAX:
        raise ValueError(f"num_envs must be in 1..{_INT32_MAX}, got {n}")
    return n


def _load_lib(lib_path: str | os.PathLike[str] | None = None) -> ctypes.CDLL:
    global _NIM_INITIALIZED
    if lib_path is None:
        lib_path = Path(__file__).resolve().parents[3] / "build" / _default_lib_name()
    lib = ctypes.CDLL(str(lib_path))

    # Nimony 6.0.0 requires NimMain() once on the calling OS thread before any
    # allocating entry point (tank3d_create / tank3d_reset_all / tank3d_step).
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

    lib.tank3d_step_ex.argtypes = [
        ctypes.c_void_p,
        c_f32_p,
        c_f32_p,
        c_f32_p,
        c_u8_p,
        c_f32_p,
        c_u8_p,
        c_f32_p,
    ]
    lib.tank3d_step_ex.restype = None
    return lib


class Tank3DVecEnv:
    """Vectorized 3D 6-DOF tracked tank + multi-lap deformable soil environment.

    All N environments step concurrently inside Nimony via ``std/parfor`` (``||<``).
    Terminated/truncated episodes auto-reset in place; terminal stats are written to
    ``info[i] = [episode_return, gates_cleared, max_rut_m, finished_flag]``.

    Lifecycle and safety contract (matching ``tank3d_vec_env.h``):
      - **Runtime init**: ``_load_lib()`` invokes ``NimMain()`` once on the calling
        OS thread before native allocation.
      - **Environment count**: ``num_envs`` must be an integer in ``1..2147483647``
        (positive ``int32``) and is validated before native creation.
      - **Call order & buffers**: Construction allocates uninitialized output buffers
        and seeds slots without initializing terrain/tank state. ``reset()`` MUST be
        called before ``step()``; calling ``step()`` first raises ``RuntimeError``.
        ``obs_buf`` is valid after ``reset()``/``step()``; ``rew_buf``, ``done_buf``,
        and ``info_buf`` are valid after ``step()``.
      - **Close & reuse**: ``close()`` is idempotent. Calling ``reset()`` or
        ``step()`` on a closed environment raises ``RuntimeError``.
      - **Allocation failure**: If native allocation fails, ``tank3d_create``
        returns ``NULL`` and ``__init__`` raises ``RuntimeError``.
      - **Concurrency**: Not thread-safe across foreign Python/OS threads. Neither
        same-handle nor distinct-handle concurrent calls from multiple threads are
        supported because Nimony's allocator region is thread-local to the
        ``NimMain()`` thread. Use sequential calls on that thread; multi-core
        parallelism runs internally via ``||<``.
      - **Action shapes & ctypes policy**:
        - ``torch`` / ``numpy``: accepts shape ``(num_envs, act_dim)`` or flat
          ``(num_envs * act_dim,)``. Contiguous CPU ``float32`` inputs use the
          zero-copy path; ``float64`` or non-contiguous inputs convert cleanly.
          Undersized, oversized, or other shapes raise ``ValueError``.
        - ``ctypes``: requires a sized ``ctypes.c_float`` array of length
          ``num_envs * act_dim`` (1D) or shape ``(num_envs, act_dim)`` (2D).
          Wrong lengths raise ``ValueError``; unsized raw pointers and wrong
          types raise ``TypeError`` (use ``env.lib.tank3d_step(...)`` directly
          if managing raw pointer lifetimes and sizes yourself).
      - **Action domain & non-finite values**: Expected actions are finite
        ``float32`` throttles in ``[-1.0, 1.0]``. Handled uniformly at the C ABI
        boundary (``tank3d_step``) with zero extra Python scan or heap allocation:
        ``NaN`` is sanitized to ``0.0`` (neutral throttle), ``±Inf`` and finite
        values outside ``[-1.0, 1.0]`` clamp to ``[-1.0, 1.0]``, and finite values
        in ``[-1.0, 1.0]`` pass through bitwise unchanged.
    """

    def __init__(
        self,
        num_envs: int = 64,
        seed: int = 42,
        domain_rand: bool = True,
        backend: str = "auto",
        lib_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._handle: int | None = None
        self._is_reset: bool = False
        self.num_envs = _validate_num_envs(num_envs)

        if backend not in _VALID_BACKENDS:
            raise ValueError(f"unsupported backend {backend!r}; expected one of {_VALID_BACKENDS}")

        # Resolve backend & optional dependency before native creation so errors never leak handles.
        if backend == "auto":
            try:
                import torch as _torch_mod
                backend = "torch"
                _backend_mod: Any = _torch_mod
            except ImportError:
                try:
                    import numpy as _np_mod
                    backend = "numpy"
                    _backend_mod = _np_mod
                except ImportError:
                    backend = "ctypes"
                    _backend_mod = None
        elif backend == "torch":
            import torch as _torch_mod
            _backend_mod = _torch_mod
        elif backend == "numpy":
            import numpy as _np_mod
            _backend_mod = _np_mod
        else:
            _backend_mod = None

        self.backend = backend
        self.lib = _load_lib(lib_path)
        self.obs_dim = int(self.lib.tank3d_obs_dim())
        self.act_dim = int(self.lib.tank3d_act_dim())
        self.info_dim = int(self.lib.tank3d_info_dim())
        self._expected_act_len = self.num_envs * self.act_dim
        self._act_shape_2d = (self.num_envs, self.act_dim)
        self._act_shape_1d = (self._expected_act_len,)

        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        self._c_f32_p = c_f32_p

        self._handle = self.lib.tank3d_create(
            self.num_envs, int(seed), 1 if domain_rand else 0
        )
        if not self._handle:
            self._handle = None
            raise RuntimeError("tank3d_create returned NULL (native allocation failed)")

        try:
            if backend == "torch":
                self._torch = _backend_mod
                self.obs_buf = self._torch.empty((self.num_envs, self.obs_dim), dtype=self._torch.float32)
                self.rew_buf = self._torch.empty((self.num_envs,), dtype=self._torch.float32)
                self.done_buf = self._torch.empty((self.num_envs,), dtype=self._torch.uint8)
                self.info_buf = self._torch.empty((self.num_envs, self.info_dim), dtype=self._torch.float32)
                self.trunc_buf = self._torch.empty((self.num_envs,), dtype=self._torch.uint8)
                self.final_obs_buf = self._torch.empty((self.num_envs, self.obs_dim), dtype=self._torch.float32)
                self._obs_ptr = ctypes.cast(self.obs_buf.data_ptr(), c_f32_p)
                self._rew_ptr = ctypes.cast(self.rew_buf.data_ptr(), c_f32_p)
                self._done_ptr = ctypes.cast(self.done_buf.data_ptr(), c_u8_p)
                self._info_ptr = ctypes.cast(self.info_buf.data_ptr(), c_f32_p)
                self._trunc_ptr = ctypes.cast(self.trunc_buf.data_ptr(), c_u8_p)
                self._final_obs_ptr = ctypes.cast(self.final_obs_buf.data_ptr(), c_f32_p)
            elif backend == "numpy":
                self._np = _backend_mod
                self.obs_buf = self._np.empty((self.num_envs, self.obs_dim), dtype=self._np.float32)
                self.rew_buf = self._np.empty((self.num_envs,), dtype=self._np.float32)
                self.done_buf = self._np.empty((self.num_envs,), dtype=self._np.uint8)
                self.info_buf = self._np.empty((self.num_envs, self.info_dim), dtype=self._np.float32)
                self.trunc_buf = self._np.empty((self.num_envs,), dtype=self._np.uint8)
                self.final_obs_buf = self._np.empty((self.num_envs, self.obs_dim), dtype=self._np.float32)
                self._obs_ptr = self.obs_buf.ctypes.data_as(c_f32_p)
                self._rew_ptr = self.rew_buf.ctypes.data_as(c_f32_p)
                self._done_ptr = self.done_buf.ctypes.data_as(c_u8_p)
                self._info_ptr = self.info_buf.ctypes.data_as(c_f32_p)
                self._trunc_ptr = self.trunc_buf.ctypes.data_as(c_u8_p)
                self._final_obs_ptr = self.final_obs_buf.ctypes.data_as(c_f32_p)
            else:
                self.obs_buf = (ctypes.c_float * (self.num_envs * self.obs_dim))()
                self.rew_buf = (ctypes.c_float * self.num_envs)()
                self.done_buf = (ctypes.c_uint8 * self.num_envs)()
                self.info_buf = (ctypes.c_float * (self.num_envs * self.info_dim))()
                self.trunc_buf = (ctypes.c_uint8 * self.num_envs)()
                self.final_obs_buf = (ctypes.c_float * (self.num_envs * self.obs_dim))()
                self._obs_ptr = self.obs_buf
                self._rew_ptr = self.rew_buf
                self._done_ptr = self.done_buf
                self._info_ptr = self.info_buf
                self._trunc_ptr = self.trunc_buf
                self._final_obs_ptr = self.final_obs_buf
        except Exception:
            self.close()
            raise

    def reset(self) -> Any:
        if self._handle is None:
            raise RuntimeError("Tank3DVecEnv is closed")
        self.lib.tank3d_reset_all(self._handle, self._obs_ptr)
        self._is_reset = True
        return self.obs_buf

    def _prepare_action_ptr(self, actions: Any) -> tuple[Any, Any]:
        """Validate action shape/type and return (keepalive_ref, c_float_ptr)."""
        if self.backend == "torch":
            if not isinstance(actions, self._torch.Tensor):
                raise TypeError(f"expected torch.Tensor for torch backend, got {type(actions).__name__}")
            a = actions
            if a.shape != self._act_shape_2d and a.shape != self._act_shape_1d:
                raise ValueError(
                    f"actions shape must be {self._act_shape_2d} or {self._act_shape_1d}, got {tuple(a.shape)}"
                )
            if a.device.type != "cpu" or a.dtype != self._torch.float32 or not a.is_contiguous():
                a = a.detach().to(device="cpu", dtype=self._torch.float32).contiguous()
            return a, ctypes.cast(a.data_ptr(), self._c_f32_p)

        if self.backend == "numpy":
            np = self._np
            a = actions if isinstance(actions, np.ndarray) else np.asarray(actions, dtype=np.float32)
            if a.shape != self._act_shape_2d and a.shape != self._act_shape_1d:
                raise ValueError(
                    f"actions shape must be {self._act_shape_2d} or {self._act_shape_1d}, got {a.shape}"
                )
            if a.dtype != np.float32 or not a.flags.c_contiguous:
                a = np.ascontiguousarray(a, dtype=np.float32)
            return a, a.ctypes.data_as(self._c_f32_p)

        if isinstance(actions, ctypes.Array):
            elem_t = actions._type_
            if elem_t is ctypes.c_float:
                if len(actions) != self._expected_act_len:
                    raise ValueError(
                        f"ctypes action array length must be {self._expected_act_len}, got {len(actions)}"
                    )
                return actions, actions
            if isinstance(elem_t, type) and issubclass(elem_t, ctypes.Array) and elem_t._type_ is ctypes.c_float:
                if len(actions) != self.num_envs or elem_t._length_ != self.act_dim:
                    raise ValueError(
                        f"2D ctypes action array shape must be {self._act_shape_2d}, "
                        f"got ({len(actions)}, {elem_t._length_})"
                    )
                return actions, ctypes.cast(actions, self._c_f32_p)
            raise TypeError(
                f"ctypes action array element type must be c_float, got {elem_t.__name__}"
            )

        raise TypeError(
            f"ctypes backend requires a sized ctypes.c_float array of length {self._expected_act_len} "
            f"or shape {self._act_shape_2d}; unsized pointers ({type(actions).__name__}) are rejected "
            "by Tank3DVecEnv.step() (call env.lib.tank3d_step directly for caller-managed raw pointers)"
        )

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any]:
        if self._handle is None:
            raise RuntimeError("Tank3DVecEnv is closed")
        if not self._is_reset:
            raise RuntimeError("Tank3DVecEnv.reset() must be called before step()")
        _keepalive, act_ptr = self._prepare_action_ptr(actions)
        self.lib.tank3d_step(
            self._handle,
            act_ptr,
            self._obs_ptr,
            self._rew_ptr,
            self._done_ptr,
            self._info_ptr,
        )
        return self.obs_buf, self.rew_buf, self.done_buf, self.info_buf

    def step_ex(self, actions: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Step all environments and expose external time-limit truncation & pre-reset final_obs (#28)."""
        if self._handle is None:
            raise RuntimeError("Tank3DVecEnv is closed")
        if not self._is_reset:
            raise RuntimeError("Tank3DVecEnv.reset() must be called before step_ex()")
        _keepalive, act_ptr = self._prepare_action_ptr(actions)
        self.lib.tank3d_step_ex(
            self._handle,
            act_ptr,
            self._obs_ptr,
            self._rew_ptr,
            self._done_ptr,
            self._info_ptr,
            self._trunc_ptr,
            self._final_obs_ptr,
        )
        return (
            self.obs_buf,
            self.rew_buf,
            self.done_buf,
            self.info_buf,
            self.trunc_buf,
            self.final_obs_buf,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.tank3d_destroy(self._handle)
            self._handle = None
        self._is_reset = False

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

