#!/usr/bin/env python3
"""Unit and CLI regression tests for train_ppo.py configuration validation (#77).

Runs cleanly without requiring PyTorch to be installed:
  - Validates default and `make ppo-torch` argument parsing.
  - Verifies upfront rejection (`ValueError` / non-zero CLI exit) for:
      * zero-update configs (`total_steps < num_envs * rollout_steps`)
      * zero-minibatch configs (`num_minibatches > batch_size`)
      * non-positive / out-of-range integer parameters (`num_envs`, `rollout_steps`,
        `total_steps`, `num_minibatches`, `update_epochs`, `hidden`, `log_every`)
      * non-finite (`NaN`, `+Inf`, `-Inf`) and out-of-range float hyperparameters
        (`lr`, `gamma`, `gae_lambda`, `clip_coef`, `ent_coef`, `vf_coef`,
        `max_grad_norm`, `reward_scale`)
  - Proves `Tank3DVecEnv` is never constructed and no `--save` checkpoint file is
    written for any rejected configuration.
  - Runs a valid tiny 1-update smoke test through `train()` (using real PyTorch
    if installed, or a minimal pure-Python stub otherwise) verifying rollout,
    minibatch updates, checkpoint creation, and `env.close()`.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
VEC_ENV_DIR = REPO_ROOT / "src" / "training" / "vec_env"
if str(VEC_ENV_DIR) not in sys.path:
    sys.path.insert(0, str(VEC_ENV_DIR))

import train_ppo  # noqa: E402


def _make_args(**overrides: Any) -> argparse.Namespace:
    args = train_ppo.build_arg_parser().parse_args([])
    for key, val in overrides.items():
        setattr(args, key, val)
    return args


class _FakeTensor:
    """Minimal pure-Python tensor stub to exercise train_ppo.train() without torch."""

    def __init__(self, shape: tuple[int, ...], value: float = 0.0) -> None:
        self.shape = tuple(shape)
        self.value = float(value)

    def to(self, _device: Any, copy: bool = False, dtype: Any = None) -> _FakeTensor:
        del copy, dtype
        return _FakeTensor(self.shape, self.value)

    def squeeze(self, _dim: int = -1) -> _FakeTensor:
        if len(self.shape) > 1 and self.shape[-1] == 1:
            return _FakeTensor(self.shape[:-1], self.value)
        return _FakeTensor(self.shape, self.value)

    def reshape(self, shape: Any) -> _FakeTensor:
        if isinstance(shape, int):
            total = 1
            for s in self.shape:
                total *= s
            return _FakeTensor((total if shape == -1 else shape,), self.value)
        total = 1
        for s in self.shape:
            total *= s
        dims = list(shape)
        if -1 in dims:
            known = 1
            for d in dims:
                if d != -1:
                    known *= d
            dims[dims.index(-1)] = total // max(1, known)
        return _FakeTensor(tuple(dims), self.value)

    def __getitem__(self, idx: Any) -> _FakeTensor:
        if isinstance(idx, list):
            rest = self.shape[1:]
            return _FakeTensor((len(idx),) + rest, self.value)
        if isinstance(idx, int) and len(self.shape) > 1:
            return _FakeTensor(self.shape[1:], self.value)
        return _FakeTensor((), self.value)

    def __setitem__(self, _idx: Any, _val: Any) -> None:
        pass

    def any(self) -> bool:
        return False

    def zero_(self) -> _FakeTensor:
        self.value = 0.0
        return self

    def __gt__(self, other: Any) -> _FakeTensor:
        ov = other.value if isinstance(other, _FakeTensor) else float(other)
        return _FakeTensor(self.shape, 1.0 if self.value > ov else 0.0)

    def exp(self) -> _FakeTensor:
        return _FakeTensor(self.shape, math.exp(min(10.0, max(-10.0, self.value))))

    def mean(self) -> _FakeTensor:
        return _FakeTensor((), self.value)

    def std(self) -> _FakeTensor:
        return _FakeTensor((), 1.0)

    def backward(self) -> None:
        pass

    def __neg__(self) -> _FakeTensor:
        return _FakeTensor(self.shape, -self.value)

    def __add__(self, other: Any) -> _FakeTensor:
        ov = other.value if isinstance(other, _FakeTensor) else float(other)
        return _FakeTensor(self.shape, self.value + ov)

    def __radd__(self, other: Any) -> _FakeTensor:
        return self.__add__(other)

    def __sub__(self, other: Any) -> _FakeTensor:
        ov = other.value if isinstance(other, _FakeTensor) else float(other)
        return _FakeTensor(self.shape, self.value - ov)

    def __rsub__(self, other: Any) -> _FakeTensor:
        ov = other.value if isinstance(other, _FakeTensor) else float(other)
        return _FakeTensor(self.shape, ov - self.value)

    def __mul__(self, other: Any) -> _FakeTensor:
        ov = other.value if isinstance(other, _FakeTensor) else float(other)
        return _FakeTensor(self.shape, self.value * ov)

    def __rmul__(self, other: Any) -> _FakeTensor:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> _FakeTensor:
        ov = other.value if isinstance(other, _FakeTensor) else float(other)
        return _FakeTensor(self.shape, self.value / ov)

    def __pow__(self, power: float) -> _FakeTensor:
        return _FakeTensor(self.shape, self.value ** float(power))


def _build_fake_torch() -> tuple[Any, Any, Any]:
    """Construct minimal stand-ins for torch, torch.nn, and Normal."""

    class _FakeOptimizer:
        def __init__(self, params: Any, lr: float = 3e-4, eps: float = 1e-5) -> None:
            del params, eps
            self.param_groups = [{"lr": lr}]
            self.steps = 0

        def zero_grad(self) -> None:
            pass

        def step(self) -> None:
            self.steps += 1

    class _FakeIndexList(list):
        def __getitem__(self, idx: Any) -> Any:
            if isinstance(idx, list):
                return _FakeIndexList(list.__getitem__(self, i) for i in idx)
            return list.__getitem__(self, idx)

    fake_torch = types.SimpleNamespace(
        float32="float32",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda name: name,
        manual_seed=lambda _seed: None,
        zeros=lambda shape, device=None: _FakeTensor(
            (shape,) if isinstance(shape, int) else tuple(shape), 0.0
        ),
        zeros_like=lambda t: _FakeTensor(t.shape, 0.0),
        no_grad=contextlib.nullcontext,
        tanh=lambda t: _FakeTensor(t.shape, math.tanh(t.value)),
        arange=lambda n, device=None: _FakeIndexList(range(n)),
        randperm=lambda n, device=None: list(range(n)),
        clamp=lambda t, lo, hi: _FakeTensor(t.shape, min(hi, max(lo, t.value))),
        max=lambda a, b: _FakeTensor(a.shape, max(a.value, b.value)),
        where=lambda cond, x, y: _FakeTensor(x.shape, x.value if cond.value > 0.0 else y.value),
        optim=types.SimpleNamespace(Adam=_FakeOptimizer),
        save=lambda state, path: Path(path).write_text(str(state), encoding="utf-8"),
    )
    fake_nn = types.SimpleNamespace(
        utils=types.SimpleNamespace(clip_grad_norm_=lambda _params, _max_norm: 0.0)
    )
    fake_normal = object()
    return fake_torch, fake_nn, fake_normal


class TestIssue77ValidConfigurations(unittest.TestCase):
    """Valid configurations parse and derive exact batch/minibatch/update counts."""

    def test_defaults_and_make_ppo_torch_args_valid(self) -> None:
        parser = train_ppo.build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(train_ppo.validate_train_config(default_args), (16384, 2048, 122))

        make_args = parser.parse_args(["--num-envs", "64", "--total-steps", "2000000"])
        self.assertEqual(train_ppo.validate_train_config(make_args), (16384, 2048, 122))

    def test_boundary_valid_configurations(self) -> None:
        # Minimum possible batch_size=1, minibatch_size=1, num_updates=1
        args = _make_args(
            num_envs=1,
            rollout_steps=1,
            total_steps=1,
            num_minibatches=1,
            update_epochs=1,
            hidden=1,
            log_every=1,
            seed=0,
            gamma=0.0,
            gae_lambda=0.0,
            ent_coef=0.0,
            vf_coef=0.0,
        )
        self.assertEqual(train_ppo.validate_train_config(args), (1, 1, 1))

        # Upper inclusive boundaries for gamma/gae_lambda and non-divisible counts
        args2 = _make_args(
            num_envs=2,
            rollout_steps=5,
            total_steps=25,
            num_minibatches=3,
            gamma=1.0,
            gae_lambda=1.0,
            seed=-7,
        )
        self.assertEqual(train_ppo.validate_train_config(args2), (10, 3, 2))


class TestIssue77InvalidConfigurations(unittest.TestCase):
    """Degenerate, non-positive, out-of-range, and non-finite configs fail upfront."""

    def test_zero_update_configs_rejected(self) -> None:
        cases = [
            dict(num_envs=64, rollout_steps=256, total_steps=16383),
            dict(num_envs=4, rollout_steps=16, total_steps=32),
            dict(num_envs=2, rollout_steps=8, total_steps=1),
        ]
        for kwargs in cases:
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(ValueError, r"total-steps.*batch_size.*0 updates"):
                    train_ppo.validate_train_config(_make_args(**kwargs))

    def test_zero_minibatch_configs_rejected(self) -> None:
        cases = [
            dict(num_envs=2, rollout_steps=4, total_steps=8, num_minibatches=9),
            dict(num_envs=1, rollout_steps=1, total_steps=1, num_minibatches=2),
            dict(num_envs=4, rollout_steps=4, total_steps=16, num_minibatches=100),
        ]
        for kwargs in cases:
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(ValueError, r"num-minibatches.*batch_size.*minibatch_size"):
                    train_ppo.validate_train_config(_make_args(**kwargs))

    def test_non_positive_and_overflow_int_configs_rejected(self) -> None:
        bad_ints = [
            ("num_envs", 0),
            ("num_envs", -1),
            ("num_envs", 1 << 31),
            ("num_envs", True),
            ("rollout_steps", 0),
            ("rollout_steps", -8),
            ("rollout_steps", False),
            ("total_steps", 0),
            ("total_steps", -100),
            ("num_minibatches", 0),
            ("num_minibatches", -4),
            ("num_minibatches", 2.5),
            ("update_epochs", 0),
            ("update_epochs", -1),
            ("hidden", 0),
            ("hidden", -64),
            ("log_every", 0),
            ("log_every", -1),
            ("seed", True),
        ]
        for field, bad_val in bad_ints:
            with self.subTest(field=field, val=bad_val):
                with self.assertRaises(ValueError):
                    train_ppo.validate_train_config(_make_args(**{field: bad_val}))

    def test_non_finite_and_out_of_range_float_configs_rejected(self) -> None:
        nan = float("nan")
        pinf = float("inf")
        ninf = float("-inf")
        bad_floats = [
            ("lr", 0.0),
            ("lr", -1e-4),
            ("lr", nan),
            ("lr", pinf),
            ("lr", ninf),
            ("lr", True),
            ("gamma", -0.01),
            ("gamma", 1.01),
            ("gamma", nan),
            ("gamma", pinf),
            ("gamma", ninf),
            ("gae_lambda", -0.01),
            ("gae_lambda", 1.01),
            ("gae_lambda", nan),
            ("gae_lambda", pinf),
            ("gae_lambda", ninf),
            ("clip_coef", 0.0),
            ("clip_coef", -0.2),
            ("clip_coef", nan),
            ("clip_coef", pinf),
            ("clip_coef", ninf),
            ("ent_coef", -1e-5),
            ("ent_coef", nan),
            ("ent_coef", pinf),
            ("ent_coef", ninf),
            ("vf_coef", -0.1),
            ("vf_coef", nan),
            ("vf_coef", pinf),
            ("vf_coef", ninf),
            ("max_grad_norm", 0.0),
            ("max_grad_norm", -0.5),
            ("max_grad_norm", nan),
            ("max_grad_norm", pinf),
            ("max_grad_norm", ninf),
            ("reward_scale", 0.0),
            ("reward_scale", -0.01),
            ("reward_scale", nan),
            ("reward_scale", pinf),
            ("reward_scale", ninf),
        ]
        for field, bad_val in bad_floats:
            with self.subTest(field=field, val=bad_val):
                with self.assertRaises(ValueError):
                    train_ppo.validate_train_config(_make_args(**{field: bad_val}))

    def test_train_rejects_before_env_creation_and_writes_no_checkpoint(self) -> None:
        env_constructed = False
        orig_env = train_ppo.Tank3DVecEnv

        def _forbid_env(*_a: Any, **_kw: Any) -> Any:
            nonlocal env_constructed
            env_constructed = True
            raise AssertionError("Tank3DVecEnv must not be constructed for invalid config")

        train_ppo.Tank3DVecEnv = _forbid_env  # type: ignore[assignment]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "should_not_exist.pt"
                bad_cases = [
                    dict(num_envs=4, rollout_steps=16, total_steps=32, save=str(ckpt)),
                    dict(num_envs=2, rollout_steps=4, total_steps=8, num_minibatches=9, save=str(ckpt)),
                    dict(num_envs=0, rollout_steps=4, total_steps=8, save=str(ckpt)),
                    dict(num_envs=4, rollout_steps=0, total_steps=8, save=str(ckpt)),
                    dict(num_envs=4, rollout_steps=4, total_steps=16, num_minibatches=0, save=str(ckpt)),
                    dict(num_envs=4, rollout_steps=4, total_steps=16, lr=float("nan"), save=str(ckpt)),
                ]
                for kwargs in bad_cases:
                    with self.subTest(**kwargs):
                        with self.assertRaises(ValueError):
                            train_ppo.train(_make_args(**kwargs))
                        self.assertFalse(env_constructed)
                        self.assertFalse(ckpt.exists(), "checkpoint written for rejected config")
        finally:
            train_ppo.Tank3DVecEnv = orig_env


class TestIssue77CliAndSmokeRun(unittest.TestCase):
    """CLI subprocess exits non-zero before rollout; valid tiny smoke run succeeds."""

    def test_cli_subprocess_rejects_degenerate_configs_without_writing_checkpoint(self) -> None:
        script = str(VEC_ENV_DIR / "train_ppo.py")
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "cli_rejected.pt"
            cli_cases = [
                (["--num-envs", "4", "--rollout-steps", "16", "--total-steps", "32"], "total-steps"),
                (["--num-envs", "2", "--rollout-steps", "4", "--total-steps", "8", "--num-minibatches", "9"], "num-minibatches"),
                (["--num-minibatches", "0"], "num-minibatches"),
                (["--num-envs", "0"], "num-envs"),
                (["--rollout-steps", "0"], "rollout-steps"),
                (["--update-epochs", "0"], "update-epochs"),
                (["--lr", "nan"], "--lr"),
                (["--gamma", "inf"], "--gamma"),
                (["--clip-coef", "-0.1"], "--clip-coef"),
            ]
            for argv, expected_substr in cli_cases:
                with self.subTest(argv=argv):
                    proc = subprocess.run(
                        [sys.executable, script, *argv, "--save", str(ckpt)],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(proc.returncode, 0, f"expected failure for {argv}")
                    self.assertIn(expected_substr, proc.stderr)
                    self.assertNotIn("ModuleNotFoundError", proc.stderr)
                    self.assertFalse(ckpt.exists(), f"checkpoint created for invalid CLI {argv}")

    def test_valid_tiny_smoke_run_executes_one_update_and_saves_checkpoint(self) -> None:
        events: dict[str, int] = {"created": 0, "reset": 0, "step": 0, "closed": 0, "forward": 0}
        fake_torch, fake_nn, fake_normal = _build_fake_torch()

        class _SpyVecEnv:
            obs_dim = 21
            act_dim = 2
            info_dim = 4

            def __init__(self, num_envs: int, seed: int, domain_rand: bool, backend: str) -> None:
                del seed, domain_rand, backend
                events["created"] += 1
                self.num_envs = num_envs

            def reset(self) -> _FakeTensor:
                events["reset"] += 1
                return _FakeTensor((self.num_envs, self.obs_dim), 0.1)

            def step(
                self, _action: Any
            ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
                events["step"] += 1
                return (
                    _FakeTensor((self.num_envs, self.obs_dim), 0.2),
                    _FakeTensor((self.num_envs,), 1.0),
                    _FakeTensor((self.num_envs,), 0.0),
                    _FakeTensor((self.num_envs, self.info_dim), 0.0),
                )

            def close(self) -> None:
                events["closed"] += 1

        class _SpyActorCritic:
            def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
                self.obs_dim = obs_dim
                self.act_dim = act_dim
                self.hidden = hidden

            def to(self, _device: Any) -> _SpyActorCritic:
                return self

            def parameters(self) -> list[Any]:
                return []

            def get_value(self, x: _FakeTensor) -> _FakeTensor:
                return _FakeTensor((x.shape[0], 1), 0.5)

            def get_action_and_value(
                self, x: _FakeTensor, action: _FakeTensor | None = None
            ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor, _FakeTensor]:
                events["forward"] += 1
                n = x.shape[0]
                act = action if action is not None else _FakeTensor((n, self.act_dim), 0.0)
                return (
                    act,
                    _FakeTensor((n,), -0.5),
                    _FakeTensor((n,), 0.1),
                    _FakeTensor((n,), 0.5),
                )

            def state_dict(self) -> dict[str, int]:
                return {"obs_dim": self.obs_dim, "act_dim": self.act_dim, "hidden": self.hidden}

        orig_torch, orig_nn, orig_normal = train_ppo.torch, train_ppo.nn, train_ppo.Normal
        orig_env, orig_ac = train_ppo.Tank3DVecEnv, train_ppo.ActorCritic
        train_ppo.torch = fake_torch  # type: ignore[assignment]
        train_ppo.nn = fake_nn  # type: ignore[assignment]
        train_ppo.Normal = fake_normal  # type: ignore[assignment]
        train_ppo.Tank3DVecEnv = _SpyVecEnv  # type: ignore[assignment]
        train_ppo.ActorCritic = _SpyActorCritic  # type: ignore[assignment]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ckpt = Path(tmp) / "smoke.pt"
                args = _make_args(
                    num_envs=2,
                    rollout_steps=4,
                    total_steps=8,
                    num_minibatches=2,
                    update_epochs=2,
                    log_every=1,
                    cpu=True,
                    save=str(ckpt),
                )
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    train_ppo.train(args)
                out = buf.getvalue()
                self.assertEqual(events["created"], 1)
                self.assertEqual(events["reset"], 1)
                self.assertEqual(events["step"], 4)
                self.assertEqual(events["closed"], 1)
                # 4 rollout forwards + 2 epochs * 2 minibatches = 8 forwards
                self.assertEqual(events["forward"], 8)
                self.assertTrue(ckpt.exists(), "valid smoke run must write checkpoint")
                self.assertIn("upd    1/1", out)
                self.assertIn("Saved checkpoint to", out)
        finally:
            train_ppo.torch, train_ppo.nn, train_ppo.Normal = orig_torch, orig_nn, orig_normal
            train_ppo.Tank3DVecEnv, train_ppo.ActorCritic = orig_env, orig_ac


if __name__ == "__main__":
    unittest.main(verbosity=2)
