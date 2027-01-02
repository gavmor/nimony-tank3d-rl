#!/usr/bin/env python3
"""Regression tests for Tank3DVecEnv Python wrapper and C ABI boundary.

Covers:
  - #21: num_envs validation (0, -1, > INT32_MAX, bool/non-int) before native
         creation; action shape/length/type checks across ctypes, NumPy, and
         Torch (when installed) plus stubbed NumPy/Torch validation coverage;
         zero-copy fast path and float64 / non-contiguous conversions;
         documented rejection of unsized raw ctypes pointers.
  - #70: reset-before-step rejection, closed-handle reset()/step() errors,
         idempotent close(), allocation-failure NULL handling, sequential
         multi-handle correctness, and empirical foreign-thread characterization.
  - #74: NaN / +Inf / -Inf / extreme finite action behavior through both the
         Python wrapper and raw ctypes calls, plus bitwise parity with the
         pre-change finite baseline.
  - #91: NULL handle / NULL buffer guards via raw ctypes calls.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VEC_ENV_DIR = REPO_ROOT / "src" / "training" / "vec_env"
if str(VEC_ENV_DIR) not in sys.path:
    sys.path.insert(0, str(VEC_ENV_DIR))

import tank3d_env  # noqa: E402
from tank3d_env import Tank3DVecEnv  # noqa: E402

try:
    import numpy as _np
except ImportError:
    _np = None

try:
    import torch as _torch
except ImportError:
    _torch = None


class TestIssue21CountsAndActionSizes(unittest.TestCase):
    """#21: Validate num_envs before native creation and action capacities before step."""

    def test_invalid_num_envs_rejected_before_native_create(self) -> None:
        create_called = False
        orig_load = tank3d_env._load_lib

        def spy_load(lib_path: Any = None) -> Any:
            nonlocal create_called
            create_called = True
            return orig_load(lib_path)

        tank3d_env._load_lib = spy_load
        try:
            for bad_val in (0, -1, -100, (1 << 31), (1 << 63)):
                with self.subTest(num_envs=bad_val):
                    with self.assertRaises(ValueError):
                        Tank3DVecEnv(num_envs=bad_val, backend="ctypes")
                    self.assertFalse(create_called, "native lib loaded for invalid num_envs")

            for bad_type in (True, False, 1.5, "4", None):
                with self.subTest(num_envs=bad_type):
                    with self.assertRaises(TypeError):
                        Tank3DVecEnv(num_envs=bad_type, backend="ctypes")  # type: ignore[arg-type]
                    self.assertFalse(create_called, "native lib loaded for non-int num_envs")

            with self.assertRaises(ValueError):
                Tank3DVecEnv(num_envs=4, backend="invalid_backend")
            self.assertFalse(create_called, "native lib loaded for invalid backend")
        finally:
            tank3d_env._load_lib = orig_load

    def test_valid_positive_num_envs_initializes_and_steps(self) -> None:
        for n in (1, 4):
            env = Tank3DVecEnv(num_envs=n, seed=42, domain_rand=False, backend="ctypes")
            try:
                obs = env.reset()
                self.assertEqual(len(obs), n * env.obs_dim)
                self.assertTrue(all(math.isfinite(obs[k]) for k in range(len(obs))))
                acts = (ctypes.c_float * (n * env.act_dim))(*([0.5, 0.25] * n))
                o, r, d, info = env.step(acts)
                self.assertEqual(len(o), n * env.obs_dim)
                self.assertEqual(len(r), n)
                self.assertEqual(len(d), n)
                self.assertEqual(len(info), n * env.info_dim)
                self.assertTrue(all(math.isfinite(o[k]) for k in range(len(o))))
                self.assertTrue(all(math.isfinite(r[i]) for i in range(n)))
            finally:
                env.close()

    def test_ctypes_action_validation_and_2d_parity(self) -> None:
        n = 4
        env = Tank3DVecEnv(num_envs=n, seed=99, domain_rand=False, backend="ctypes")
        ref = Tank3DVecEnv(num_envs=n, seed=99, domain_rand=False, backend="ctypes")
        try:
            env.reset()
            ref.reset()

            # Undersized and oversized 1D c_float arrays rejected before native step
            for bad_len in (0, 1, n * 2 - 1, n * 2 + 1, n * 4):
                bad_arr = (ctypes.c_float * bad_len)()
                with self.assertRaises(ValueError):
                    env.step(bad_arr)

            # Wrong-shape 2D c_float arrays rejected
            bad_2d_rows = ((ctypes.c_float * 2) * (n - 1))()
            bad_2d_cols = ((ctypes.c_float * 3) * n)()
            with self.assertRaises(ValueError):
                env.step(bad_2d_rows)
            with self.assertRaises(ValueError):
                env.step(bad_2d_cols)

            # Wrong element types rejected
            with self.assertRaises(TypeError):
                env.step((ctypes.c_double * (n * 2))())
            with self.assertRaises(TypeError):
                env.step((ctypes.c_int32 * (n * 2))())

            # Unsized raw pointers rejected without dereferencing
            valid_1d = (ctypes.c_float * (n * 2))(0.5, -0.2, 0.3, 0.7, -0.8, 0.1, 0.9, 0.9)
            unsized_ptr = ctypes.cast(valid_1d, ctypes.POINTER(ctypes.c_float))
            null_ptr = ctypes.POINTER(ctypes.c_float)()
            void_ptr = ctypes.c_void_p(0)
            for bad_ptr in (unsized_ptr, null_ptr, void_ptr, None, 0, [0.0] * (n * 2)):
                with self.assertRaises(TypeError):
                    env.step(bad_ptr)

            # Rejected calls must NOT have mutated environment state: valid 2D step matches ref 1D bitwise
            valid_2d = ((ctypes.c_float * 2) * n)()
            for i in range(n):
                valid_2d[i][0] = valid_1d[i * 2]
                valid_2d[i][1] = valid_1d[i * 2 + 1]

            o1, r1, d1, i1 = env.step(valid_2d)
            o2, r2, d2, i2 = ref.step(valid_1d)
            self.assertEqual(bytes(o1), bytes(o2))
            self.assertEqual(bytes(r1), bytes(r2))
            self.assertEqual(bytes(d1), bytes(d2))
            self.assertEqual(bytes(i1), bytes(i2))
        finally:
            env.close()
            ref.close()

    @unittest.skipIf(_np is None, "numpy not installed")
    def test_numpy_action_shapes_zero_copy_and_conversions(self) -> None:
        np = _np
        assert np is not None
        n = 4
        env = Tank3DVecEnv(num_envs=n, seed=55, domain_rand=False, backend="numpy")
        ref = Tank3DVecEnv(num_envs=n, seed=55, domain_rand=False, backend="numpy")
        try:
            env.reset()
            ref.reset()

            # Undersized, oversized, wrong rank, transposed rejected
            for bad_shape in ((n - 1, 2), (n + 1, 2), (n * 2 - 1,), (n * 2 + 1,), (2, n), (n, 2, 1), (0, 2)):
                with self.assertRaises(ValueError):
                    env.step(np.zeros(bad_shape, dtype=np.float32))

            base = np.array([[0.8, 0.4], [-0.3, 0.6], [0.0, 0.5], [1.0, -0.5]], dtype=np.float32)
            self.assertTrue(base.flags.c_contiguous)
            # Zero-copy fast path keeps exact same ndarray object
            keep, ptr = env._prepare_action_ptr(base)
            self.assertIs(keep, base)
            self.assertEqual(ctypes.addressof(ptr.contents), base.ctypes.data)

            # 2D float32 vs flat 1D float32 vs float64 vs non-contiguous Fortran-order parity
            variants = [
                base.reshape(-1),
                base.astype(np.float64),
                np.asfortranarray(base),
                np.concatenate([base, base], axis=1)[:, :2],  # non-contiguous slice
            ]
            o_ref, r_ref, d_ref, i_ref = ref.step(base)
            ref_bytes = (o_ref.tobytes(), r_ref.tobytes(), d_ref.tobytes(), i_ref.tobytes())
            for v in variants:
                e_v = Tank3DVecEnv(num_envs=n, seed=55, domain_rand=False, backend="numpy")
                try:
                    e_v.reset()
                    o, r, d, info = e_v.step(v)
                    self.assertEqual((o.tobytes(), r.tobytes(), d.tobytes(), info.tobytes()), ref_bytes)
                finally:
                    e_v.close()
        finally:
            env.close()
            ref.close()

    @unittest.skipIf(_torch is None, "torch not installed")
    def test_torch_action_shapes_zero_copy_and_conversions(self) -> None:
        torch = _torch
        assert torch is not None
        n = 4
        env = Tank3DVecEnv(num_envs=n, seed=55, domain_rand=False, backend="torch")
        ref = Tank3DVecEnv(num_envs=n, seed=55, domain_rand=False, backend="torch")
        try:
            env.reset()
            ref.reset()

            for bad_shape in ((n - 1, 2), (n + 1, 2), (n * 2 - 1,), (n * 2 + 1,), (2, n), (n, 2, 1), (0, 2)):
                with self.assertRaises(ValueError):
                    env.step(torch.zeros(bad_shape, dtype=torch.float32))
            with self.assertRaises(TypeError):
                env.step([[0.0, 0.0]] * n)

            base = torch.tensor([[0.8, 0.4], [-0.3, 0.6], [0.0, 0.5], [1.0, -0.5]], dtype=torch.float32)
            keep, ptr = env._prepare_action_ptr(base)
            self.assertIs(keep, base)
            self.assertEqual(ctypes.addressof(ptr.contents), base.data_ptr())

            o_ref, r_ref, d_ref, i_ref = ref.step(base)
            variants = [
                base.reshape(-1),
                base.to(torch.float64),
                base.t().contiguous().t(),  # non-contiguous view
            ]
            for v in variants:
                e_v = Tank3DVecEnv(num_envs=n, seed=55, domain_rand=False, backend="torch")
                try:
                    e_v.reset()
                    o, r, d, info = e_v.step(v)
                    self.assertTrue(torch.equal(o, o_ref))
                    self.assertTrue(torch.equal(r, r_ref))
                    self.assertTrue(torch.equal(d, d_ref))
                    self.assertTrue(torch.equal(info, i_ref))
                finally:
                    e_v.close()
        finally:
            env.close()
            ref.close()

    def test_stubbed_torch_and_numpy_prepare_action_ptr_logic(self) -> None:
        """Exercises torch/numpy validation & zero-copy branching even without optional deps."""
        # Stubbed torch branch
        class _FakeDevice:
            def __init__(self, typ: str) -> None:
                self.type = typ

        class _FakeTensor:
            def __init__(
                self,
                vals: list[float],
                shape: tuple[int, ...],
                dtype: str = "f32",
                contiguous: bool = True,
                device: str = "cpu",
            ) -> None:
                self._buf = (ctypes.c_float * len(vals))(*vals)
                self.shape = shape
                self.dtype = dtype
                self._contig = contiguous
                self.device = _FakeDevice(device)
                self.converted = False

            def is_contiguous(self) -> bool:
                return self._contig

            def data_ptr(self) -> int:
                return ctypes.addressof(self._buf)

            def detach(self) -> _FakeTensor:
                return self

            def to(self, device: str, dtype: str) -> _FakeTensor:
                out = _FakeTensor(list(self._buf), self.shape, dtype=dtype, contiguous=self._contig, device=device)
                out.converted = True
                return out

            def contiguous(self) -> _FakeTensor:
                out = _FakeTensor(list(self._buf), self.shape, dtype=self.dtype, contiguous=True, device=self.device.type)
                out.converted = True
                return out

        class _FakeTorch:
            Tensor = _FakeTensor
            float32 = "f32"

        env = Tank3DVecEnv(num_envs=3, seed=1, domain_rand=False, backend="ctypes")
        try:
            env.backend = "torch"
            env._torch = _FakeTorch

            good2d = _FakeTensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (3, 2))
            keep, _ptr = env._prepare_action_ptr(good2d)
            self.assertIs(keep, good2d)  # zero-copy!

            good1d = _FakeTensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (6,))
            keep1d, _ = env._prepare_action_ptr(good1d)
            self.assertIs(keep1d, good1d)

            f64 = _FakeTensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (3, 2), dtype="f64")
            keep64, _ = env._prepare_action_ptr(f64)
            self.assertTrue(keep64.converted)

            noncontig = _FakeTensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (3, 2), contiguous=False)
            keep_nc, _ = env._prepare_action_ptr(noncontig)
            self.assertTrue(keep_nc.converted)

            for bad_shape in ((2, 2), (4, 2), (5,), (7,), (2, 3), (3, 2, 1)):
                with self.assertRaises(ValueError):
                    env._prepare_action_ptr(_FakeTensor([0.0], bad_shape))
            with self.assertRaises(TypeError):
                env._prepare_action_ptr([0.0] * 6)

            # Stubbed numpy branch
            class _FakeFlags:
                def __init__(self, c_contig: bool) -> None:
                    self.c_contiguous = c_contig

            class _FakeCtypes:
                def __init__(self, buf: Any) -> None:
                    self._buf = buf

                def data_as(self, ptr_t: Any) -> Any:
                    return ctypes.cast(self._buf, ptr_t)

            class _FakeNdarray:
                def __init__(
                    self,
                    vals: list[float],
                    shape: tuple[int, ...],
                    dtype: str = "f32",
                    c_contig: bool = True,
                ) -> None:
                    self._buf = (ctypes.c_float * len(vals))(*vals)
                    self.shape = shape
                    self.dtype = dtype
                    self.flags = _FakeFlags(c_contig)
                    self.ctypes = _FakeCtypes(self._buf)
                    self.converted = False

            class _FakeNumpy:
                ndarray = _FakeNdarray
                float32 = "f32"

                @staticmethod
                def asarray(obj: Any, dtype: str = "f32") -> _FakeNdarray:
                    if isinstance(obj, list) and obj and isinstance(obj[0], list):
                        flat = [x for row in obj for x in row]
                        return _FakeNdarray(flat, (len(obj), len(obj[0])), dtype=dtype, c_contig=True)
                    return _FakeNdarray(list(obj), (len(obj),), dtype=dtype, c_contig=True)

                @staticmethod
                def ascontiguousarray(arr: _FakeNdarray, dtype: str = "f32") -> _FakeNdarray:
                    out = _FakeNdarray(list(arr._buf), arr.shape, dtype=dtype, c_contig=True)
                    out.converted = True
                    return out

            env.backend = "numpy"
            env._np = _FakeNumpy

            np_good2d = _FakeNdarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (3, 2))
            k_np, _ = env._prepare_action_ptr(np_good2d)
            self.assertIs(k_np, np_good2d)  # zero-copy!

            np_good1d = _FakeNdarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (6,))
            k_np1d, _ = env._prepare_action_ptr(np_good1d)
            self.assertIs(k_np1d, np_good1d)

            np_f64 = _FakeNdarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (3, 2), dtype="f64")
            k_np64, _ = env._prepare_action_ptr(np_f64)
            self.assertTrue(k_np64.converted)

            np_nc = _FakeNdarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (3, 2), c_contig=False)
            k_npnc, _ = env._prepare_action_ptr(np_nc)
            self.assertTrue(k_npnc.converted)

            for bad_shape in ((2, 2), (4, 2), (5,), (7,), (2, 3), (3, 2, 1)):
                with self.assertRaises(ValueError):
                    env._prepare_action_ptr(_FakeNdarray([0.0], bad_shape))
        finally:
            env.backend = "ctypes"
            env.close()


class TestIssue70LifecycleAndConcurrency(unittest.TestCase):
    """#70: Reset-before-step, closed-handle, allocation failure, and concurrency contract."""

    def _run_lifecycle_for_backend(self, backend: str) -> None:
        n = 4
        env = Tank3DVecEnv(num_envs=n, seed=42, domain_rand=True, backend=backend)
        try:
            if backend == "torch":
                acts: Any = _torch.full((n, 2), 0.5, dtype=_torch.float32)  # type: ignore[union-attr]
            elif backend == "numpy":
                acts = _np.full((n, 2), 0.5, dtype=_np.float32)  # type: ignore[union-attr]
            else:
                acts = (ctypes.c_float * (n * 2))(*([0.5, 0.5] * n))

            # Pre-reset step MUST raise RuntimeError
            with self.assertRaisesRegex(RuntimeError, "reset"):
                env.step(acts)

            # After reset, obs are finite and stepping succeeds
            obs = env.reset()
            if backend == "ctypes":
                self.assertTrue(all(math.isfinite(obs[k]) for k in range(n * env.obs_dim)))
            elif backend == "numpy":
                self.assertTrue(bool(_np.isfinite(obs).all()))  # type: ignore[union-attr]
            else:
                self.assertTrue(bool(_torch.isfinite(obs).all()))  # type: ignore[union-attr]

            env.step(acts)

            # Close is idempotent; reset() and step() after close() raise RuntimeError
            env.close()
            env.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                env.reset()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                env.step(acts)
        finally:
            env.close()

    def test_lifecycle_ctypes(self) -> None:
        self._run_lifecycle_for_backend("ctypes")

    @unittest.skipIf(_np is None, "numpy not installed")
    def test_lifecycle_numpy(self) -> None:
        self._run_lifecycle_for_backend("numpy")

    @unittest.skipIf(_torch is None, "torch not installed")
    def test_lifecycle_torch(self) -> None:
        self._run_lifecycle_for_backend("torch")

    def test_allocation_failure_null_handle_raises_runtime_error(self) -> None:
        orig_load = tank3d_env._load_lib

        class _NullCreateLib:
            def __init__(self, real: Any) -> None:
                self._real = real

            def tank3d_obs_dim(self) -> int:
                return int(self._real.tank3d_obs_dim())

            def tank3d_act_dim(self) -> int:
                return int(self._real.tank3d_act_dim())

            def tank3d_info_dim(self) -> int:
                return int(self._real.tank3d_info_dim())

            def tank3d_create(self, n: int, seed: int, dr: int) -> Any:
                return None

            def tank3d_destroy(self, h: Any) -> None:
                pass

        tank3d_env._load_lib = lambda lp=None: _NullCreateLib(orig_load(lp))
        try:
            with self.assertRaisesRegex(RuntimeError, "NULL"):
                Tank3DVecEnv(num_envs=4, backend="ctypes")
        finally:
            tank3d_env._load_lib = orig_load

    def test_sequential_two_handles_same_thread_supported(self) -> None:
        e1 = Tank3DVecEnv(num_envs=4, seed=101, domain_rand=True, backend="ctypes")
        e2 = Tank3DVecEnv(num_envs=4, seed=202, domain_rand=True, backend="ctypes")
        b1 = Tank3DVecEnv(num_envs=4, seed=101, domain_rand=True, backend="ctypes")
        b2 = Tank3DVecEnv(num_envs=4, seed=202, domain_rand=True, backend="ctypes")
        try:
            a1 = (ctypes.c_float * 8)(*([0.7, 0.5] * 4))
            a2 = (ctypes.c_float * 8)(*([-0.3, 0.8] * 4))
            e1.reset()
            e2.reset()
            b1.reset()
            b2.reset()
            for _ in range(25):
                e1.step(a1)
                e2.step(a2)
                b1.step(a1)
                b2.step(a2)
            self.assertEqual(bytes(e1.obs_buf), bytes(b1.obs_buf))
            self.assertEqual(bytes(e2.obs_buf), bytes(b2.obs_buf))
        finally:
            e1.close()
            e2.close()
            b1.close()
            b2.close()

    def test_cross_thread_distinct_handles_documented_unsupported(self) -> None:
        """Characterizes two-thread distinct-handle stepping in an isolated subprocess.

        Nimony's thread-local allocator is initialized only on the OS thread that
        calls NimMain(); foreign OS threads fault when calling allocating entry
        points. This probe confirms our documented single-thread contract.
        """
        probe = (
            "import ctypes, threading\n"
            "from tank3d_env import Tank3DVecEnv\n"
            "e1 = Tank3DVecEnv(num_envs=4, seed=101, domain_rand=False, backend='ctypes')\n"
            "e2 = Tank3DVecEnv(num_envs=4, seed=202, domain_rand=False, backend='ctypes')\n"
            "e1.reset(); e2.reset()\n"
            "a = (ctypes.c_float * 8)(*([0.5, 0.5] * 4))\n"
            "t1 = threading.Thread(target=lambda: [e1.step(a) for _ in range(20)])\n"
            "t2 = threading.Thread(target=lambda: [e2.step(a) for _ in range(20)])\n"
            "t1.start(); t2.start(); t1.join(); t2.join()\n"
            "e1.close(); e2.close()\n"
        )
        env_vars = dict(os.environ)
        env_vars["PYTHONPATH"] = str(VEC_ENV_DIR)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            env=env_vars,
            capture_output=True,
            text=True,
            timeout=15,
        )
        # Confirmed empirically: foreign threads crash with SIGSEGV (rc < 0 on Linux).
        self.assertNotEqual(
            proc.returncode,
            0,
            "unexpectedly succeeded on foreign OS threads; re-verify concurrency docs",
        )


class TestIssue74And91NonFiniteAndNullGuards(unittest.TestCase):
    """#74 non-finite actions (wrapper + raw ctypes) and #91 null guards via ctypes."""

    def test_non_finite_actions_wrapper_and_raw_ctypes(self) -> None:
        n = 6
        nf_vals = [
            float("nan"), 0.5,     # slot 0: NaN -> 0.0
            float("-nan"), float("nan"),  # slot 1: both NaN -> (0.0, 0.0)
            float("inf"), -0.25,   # slot 2: +Inf -> +1.0
            float("-inf"), 0.25,   # slot 3: -Inf -> -1.0
            1e30, -1e30,           # slot 4: extreme finite -> (+1.0, -1.0)
            0.85, 0.60,            # slot 5: unaffected normal slot
        ]
        ref_vals = [
            0.0, 0.5,
            0.0, 0.0,
            1.0, -0.25,
            -1.0, 0.25,
            1.0, -1.0,
            0.85, 0.60,
        ]

        # 1. Python wrapper (ctypes backend)
        e_nf = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="ctypes")
        e_ref = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="ctypes")
        try:
            e_nf.reset()
            e_ref.reset()
            acts_nf = (ctypes.c_float * (n * 2))(*nf_vals)
            acts_ref = (ctypes.c_float * (n * 2))(*ref_vals)
            for _ in range(15):
                o1, r1, d1, i1 = e_nf.step(acts_nf)
                o2, r2, d2, i2 = e_ref.step(acts_ref)
                self.assertTrue(all(math.isfinite(o1[k]) for k in range(len(o1))))
                self.assertTrue(all(math.isfinite(r1[i]) for i in range(n)))
                self.assertEqual(bytes(o1), bytes(o2))
                self.assertEqual(bytes(r1), bytes(r2))
                self.assertEqual(bytes(d1), bytes(d2))
                self.assertEqual(bytes(i1), bytes(i2))
        finally:
            e_nf.close()
            e_ref.close()

        # 2. Raw ctypes call directly against lib.tank3d_step
        e_raw = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="ctypes")
        e_raw_ref = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="ctypes")
        try:
            e_raw.reset()
            e_raw_ref.reset()
            acts_nf = (ctypes.c_float * (n * 2))(*nf_vals)
            acts_ref = (ctypes.c_float * (n * 2))(*ref_vals)
            for _ in range(10):
                e_raw.lib.tank3d_step(
                    e_raw._handle, acts_nf, e_raw._obs_ptr, e_raw._rew_ptr, e_raw._done_ptr, e_raw._info_ptr
                )
                e_raw_ref.lib.tank3d_step(
                    e_raw_ref._handle, acts_ref, e_raw_ref._obs_ptr, e_raw_ref._rew_ptr, e_raw_ref._done_ptr, e_raw_ref._info_ptr
                )
                self.assertEqual(bytes(e_raw.obs_buf), bytes(e_raw_ref.obs_buf))
                self.assertEqual(bytes(e_raw.rew_buf), bytes(e_raw_ref.rew_buf))
                self.assertEqual(bytes(e_raw.done_buf), bytes(e_raw_ref.done_buf))
                self.assertEqual(bytes(e_raw.info_buf), bytes(e_raw_ref.info_buf))
        finally:
            e_raw.close()
            e_raw_ref.close()

        # 3. NumPy / Torch backends if installed
        if _np is not None:
            en1 = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="numpy")
            en2 = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="numpy")
            try:
                en1.reset()
                en2.reset()
                a1 = _np.array(nf_vals, dtype=_np.float32).reshape(n, 2)
                a2 = _np.array(ref_vals, dtype=_np.float32).reshape(n, 2)
                o1, r1, d1, i1 = en1.step(a1)
                o2, r2, d2, i2 = en2.step(a2)
                self.assertEqual(o1.tobytes(), o2.tobytes())
                self.assertEqual(r1.tobytes(), r2.tobytes())
                self.assertEqual(d1.tobytes(), d2.tobytes())
                self.assertEqual(i1.tobytes(), i2.tobytes())
            finally:
                en1.close()
                en2.close()

        if _torch is not None:
            et1 = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="torch")
            et2 = Tank3DVecEnv(num_envs=n, seed=777, domain_rand=False, backend="torch")
            try:
                et1.reset()
                et2.reset()
                a1 = _torch.tensor(nf_vals, dtype=_torch.float32).reshape(n, 2)
                a2 = _torch.tensor(ref_vals, dtype=_torch.float32).reshape(n, 2)
                o1, r1, d1, i1 = et1.step(a1)
                o2, r2, d2, i2 = et2.step(a2)
                self.assertTrue(_torch.equal(o1, o2))
                self.assertTrue(_torch.equal(r1, r2))
                self.assertTrue(_torch.equal(d1, d2))
                self.assertTrue(_torch.equal(i1, i2))
            finally:
                et1.close()
                et2.close()

    def test_finite_baseline_bit_exact_regression(self) -> None:
        expected = {
            False: "5786d11eca3ab11f5ad761a1c3281bc114c575d219a95dd63319d0c63bf08ee1",
            True: "8fb2ea413ebabd30c6c5eedf2085241ed73434913d16b965c1ebc17706aec4f2",
        }
        acts = (ctypes.c_float * 16)(
            0.85, 0.60,
            -0.50, 0.90,
            0.0, 0.0,
            1.0, -1.0,
            1e30, -1e30,
            0.25, -0.75,
            -0.0, 0.0,
            0.42, 0.42,
        )
        for domain_rand, exp_hex in expected.items():
            env = Tank3DVecEnv(num_envs=8, seed=42, domain_rand=domain_rand, backend="ctypes")
            try:
                obs = env.reset()
                h = hashlib.sha256()
                h.update(bytes(obs))
                for _ in range(50):
                    o, r, d, info = env.step(acts)
                    h.update(bytes(o))
                    h.update(bytes(r))
                    h.update(bytes(d))
                    h.update(bytes(info))
                self.assertEqual(h.hexdigest(), exp_hex)
            finally:
                env.close()

    def test_raw_ctypes_null_buffer_guards(self) -> None:
        n = 4
        e_null = Tank3DVecEnv(num_envs=n, seed=321, domain_rand=True, backend="ctypes")
        e_ref = Tank3DVecEnv(num_envs=n, seed=321, domain_rand=True, backend="ctypes")
        try:
            e_null.reset()
            e_ref.reset()
            acts = (ctypes.c_float * (n * 2))(*([0.6, 0.4] * n))
            lib = e_null.lib

            lib.tank3d_reset_all(None, e_null._obs_ptr)
            lib.tank3d_reset_all(e_null._handle, None)

            lib.tank3d_step(None, acts, e_null._obs_ptr, e_null._rew_ptr, e_null._done_ptr, e_null._info_ptr)
            lib.tank3d_step(e_null._handle, None, e_null._obs_ptr, e_null._rew_ptr, e_null._done_ptr, e_null._info_ptr)
            lib.tank3d_step(e_null._handle, acts, None, e_null._rew_ptr, e_null._done_ptr, e_null._info_ptr)
            lib.tank3d_step(e_null._handle, acts, e_null._obs_ptr, None, e_null._done_ptr, e_null._info_ptr)
            lib.tank3d_step(e_null._handle, acts, e_null._obs_ptr, e_null._rew_ptr, None, e_null._info_ptr)
            lib.tank3d_step(e_null._handle, acts, e_null._obs_ptr, e_null._rew_ptr, e_null._done_ptr, None)

            o1, r1, d1, i1 = e_null.step(acts)
            o2, r2, d2, i2 = e_ref.step(acts)
            self.assertEqual(bytes(o1), bytes(o2))
            self.assertEqual(bytes(r1), bytes(r2))
            self.assertEqual(bytes(d1), bytes(d2))
            self.assertEqual(bytes(i1), bytes(i2))
        finally:
            e_null.close()
            e_ref.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
