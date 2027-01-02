"""CleanRL-style PyTorch PPO trainer for Nimony's vectorized 3D deformable-soil tank.

Zero-copy CPU tensor stepping against build/libtank3d_env.so (`nimony c --app:lib`).

Usage:
    python3 train_ppo.py --num-envs 64 --total-steps 2000000
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

try:
    import torch
    import torch.nn as nn
    from torch.distributions.normal import Normal
except ModuleNotFoundError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    Normal = None  # type: ignore[assignment]

from tank3d_env import Tank3DVecEnv

_INT32_MAX = (1 << 31) - 1
_ModuleBase: type[Any] = nn.Module if nn is not None else object


def _require_int(
    flag: str,
    value: object,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{flag} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{flag} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{flag} must be <= {max_value}, got {value}")
    return value


def _require_finite_float(
    flag: str,
    value: object,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{flag} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{flag} must be finite, got {fval!r}")
    if min_value is not None:
        if (min_inclusive and fval < min_value) or (not min_inclusive and fval <= min_value):
            op = ">=" if min_inclusive else ">"
            raise ValueError(f"{flag} must be {op} {min_value}, got {fval}")
    if max_value is not None:
        if (max_inclusive and fval > max_value) or (not max_inclusive and fval >= max_value):
            op = "<=" if max_inclusive else "<"
            raise ValueError(f"{flag} must be {op} {max_value}, got {fval}")
    return fval


def validate_train_config(args: argparse.Namespace) -> tuple[int, int, int]:
    """Validate CLI/training hyperparameters before env creation or rollout.

    Returns ``(batch_size, minibatch_size, num_updates)`` guaranteed to satisfy
    ``batch_size >= 1``, ``minibatch_size >= 1``, and ``num_updates >= 1``.
    Raises ``ValueError`` with a descriptive diagnostic on any degenerate,
    non-positive, out-of-range, or non-finite configuration (#77).
    """
    num_envs = _require_int("--num-envs", args.num_envs, min_value=1, max_value=_INT32_MAX)
    rollout_steps = _require_int("--rollout-steps", args.rollout_steps, min_value=1)
    total_steps = _require_int("--total-steps", args.total_steps, min_value=1)
    _require_int("--hidden", args.hidden, min_value=1)
    _require_int("--update-epochs", args.update_epochs, min_value=1)
    num_minibatches = _require_int("--num-minibatches", args.num_minibatches, min_value=1)
    _require_int("--log-every", args.log_every, min_value=1)
    _require_int("--seed", args.seed)

    _require_finite_float("--lr", args.lr, min_value=0.0, min_inclusive=False)
    _require_finite_float("--gamma", args.gamma, min_value=0.0, max_value=1.0)
    _require_finite_float("--gae-lambda", args.gae_lambda, min_value=0.0, max_value=1.0)
    _require_finite_float("--clip-coef", args.clip_coef, min_value=0.0, min_inclusive=False)
    _require_finite_float("--ent-coef", args.ent_coef, min_value=0.0)
    _require_finite_float("--vf-coef", args.vf_coef, min_value=0.0)
    _require_finite_float("--max-grad-norm", args.max_grad_norm, min_value=0.0, min_inclusive=False)
    _require_finite_float("--reward-scale", args.reward_scale, min_value=0.0, min_inclusive=False)

    batch_size = num_envs * rollout_steps
    if total_steps < batch_size:
        raise ValueError(
            f"--total-steps ({total_steps}) must be >= batch_size ({batch_size} = "
            f"--num-envs {num_envs} * --rollout-steps {rollout_steps}) so num_updates >= 1 "
            f"(would perform 0 updates)"
        )
    if num_minibatches > batch_size:
        raise ValueError(
            f"--num-minibatches ({num_minibatches}) must be <= batch_size ({batch_size} = "
            f"--num-envs {num_envs} * --rollout-steps {rollout_steps}) so minibatch_size >= 1 "
            f"(would produce minibatch_size=0)"
        )

    minibatch_size = batch_size // num_minibatches
    num_updates = total_steps // batch_size
    return batch_size, minibatch_size, num_updates


def _layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(_ModuleBase):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        if torch is None or nn is None or Normal is None:
            raise ModuleNotFoundError("PyTorch ('torch') is required to instantiate ActorCritic")
        super().__init__()
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.4))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        std = self.actor_logstd.exp().expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, self.critic(x).squeeze(-1)


def train(args: argparse.Namespace) -> None:
    batch_size, minibatch_size, num_updates = validate_train_config(args)
    if torch is None or nn is None or Normal is None:
        raise ModuleNotFoundError(
            "PyTorch ('torch') is required to run train_ppo.py; install torch first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)

    env = Tank3DVecEnv(
        num_envs=args.num_envs,
        seed=args.seed,
        domain_rand=args.domain_rand,
        backend="torch",
    )
    agent = ActorCritic(env.obs_dim, env.act_dim, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    num_steps = args.rollout_steps

    obs_buf = torch.zeros((num_steps, args.num_envs, env.obs_dim), device=device)
    act_buf = torch.zeros((num_steps, args.num_envs, env.act_dim), device=device)
    logp_buf = torch.zeros((num_steps, args.num_envs), device=device)
    rew_buf = torch.zeros((num_steps, args.num_envs), device=device)
    done_buf = torch.zeros((num_steps, args.num_envs), device=device)
    trunc_buf = torch.zeros((num_steps, args.num_envs), device=device)
    trunc_val_buf = torch.zeros((num_steps, args.num_envs), device=device)
    val_buf = torch.zeros((num_steps, args.num_envs), device=device)

    next_obs = env.reset().to(device, copy=True)
    next_done = torch.zeros(args.num_envs, device=device)

    t0 = time.perf_counter()
    global_step = 0
    recent_returns: list[float] = []
    recent_gates: list[float] = []
    recent_ruts: list[float] = []
    recent_fin: list[float] = []

    for update in range(1, num_updates + 1):
        # Linear LR annealing
        frac = 1.0 - (update - 1.0) / max(1, num_updates)
        optimizer.param_groups[0]["lr"] = frac * args.lr

        for step in range(num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logp, _, value = agent.get_action_and_value(next_obs)
                val_buf[step] = value
            act_buf[step] = action
            logp_buf[step] = logp

            # Squash actions to [-1, 1] for track throttles
            env_action = torch.tanh(action)
            if hasattr(env, "step_ex"):
                o_cpu, r_cpu, d_cpu, info_cpu, tr_cpu, fobs_cpu = env.step_ex(env_action)
            else:
                o_cpu, r_cpu, d_cpu, info_cpu = env.step(env_action)
                tr_cpu = None
                fobs_cpu = None

            rew_buf[step] = r_cpu.to(device) * args.reward_scale
            next_obs = o_cpu.to(device, copy=True)
            next_done = d_cpu.to(device, dtype=torch.float32)
            trunc_buf[step].zero_()
            trunc_val_buf[step].zero_()
            if tr_cpu is not None and tr_cpu.any():
                trunc_buf[step] = tr_cpu.to(device, dtype=torch.float32)
                t_idx = torch.nonzero(tr_cpu, as_tuple=False).squeeze(-1)
                with torch.no_grad():
                    tv = agent.get_value(fobs_cpu[t_idx].to(device)).squeeze(-1)
                trunc_val_buf[step, t_idx] = tv

            if d_cpu.any():
                done_idx = torch.nonzero(d_cpu, as_tuple=False).squeeze(-1)
                for idx in done_idx.tolist():
                    recent_returns.append(float(info_cpu[idx, 0]))
                    recent_gates.append(float(info_cpu[idx, 1]))
                    recent_ruts.append(float(info_cpu[idx, 2]))
                    recent_fin.append(float(info_cpu[idx, 3]))

        # Generalized Advantage Estimation (GAE) with Pardo et al. (2018) time-limit bootstrap (#28)
        with torch.no_grad():
            next_val = agent.get_value(next_obs).squeeze(-1)
            advantages = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(args.num_envs, device=device)
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    non_term = 1.0 - next_done
                    next_values = next_val
                else:
                    non_term = 1.0 - done_buf[t + 1]
                    next_values = val_buf[t + 1]
                boot_val = torch.where(trunc_buf[t] > 0.5, trunc_val_buf[t], next_values * non_term)
                delta = rew_buf[t] + args.gamma * boot_val - val_buf[t]
                last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
                advantages[t] = last_gae
            returns = advantages + val_buf

        b_obs = obs_buf.reshape((-1, env.obs_dim))
        b_act = act_buf.reshape((-1, env.act_dim))
        b_logp = logp_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        # PPO clipped surrogate updates
        inds = torch.arange(batch_size, device=device)
        for _ in range(args.update_epochs):
            perm = inds[torch.randperm(batch_size, device=device)]
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start : start + minibatch_size]
                _, new_logp, entropy, new_val = agent.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = (new_logp - b_logp[mb]).exp()

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()

                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        if update == 1 or update % args.log_every == 0 or update == num_updates:
            sps = int(global_step / max(1e-6, time.perf_counter() - t0))
            if recent_returns:
                n_ep = len(recent_returns)
                print(
                    f"upd {update:4d}/{num_updates} | step {global_step:8d} | sps {sps:7d} | "
                    f"epRet {sum(recent_returns)/n_ep:7.1f} | gates {sum(recent_gates)/n_ep:4.1f}/18 | "
                    f"maxRut {sum(recent_ruts)/n_ep:.2f}m | fin {100.0*sum(recent_fin)/n_ep:4.1f}% ({n_ep} eps)"
                )
                recent_returns.clear()
                recent_gates.clear()
                recent_ruts.clear()
                recent_fin.clear()
            else:
                print(f"upd {update:4d}/{num_updates} | step {global_step:8d} | sps {sps:7d}")

    if args.save:
        torch.save(agent.state_dict(), args.save)
        print(f"Saved checkpoint to {args.save}")
    env.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=2_000_000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--reward-scale", type=float, default=0.01)
    p.add_argument("--domain-rand", action="store_true", default=True)
    p.add_argument("--no-domain-rand", dest="domain_rand", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save", type=str, default="build/ppo_tank3d.pt")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_arg_parser()
    args = p.parse_args(argv)
    try:
        validate_train_config(args)
    except ValueError as exc:
        p.error(str(exc))
    train(args)


if __name__ == "__main__":
    main()
