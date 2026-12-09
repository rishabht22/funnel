"""Clipped PPO for flat observations and continuous controls."""

import csv
import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from funnel.training.environments import VectorEnv


@dataclass(frozen=True)
class PPOConfig:
    total_steps: int = 8_000_000
    num_envs: int = 8
    rollout_steps: int = 64
    minibatch_size: int = 256
    update_epochs: int = 4
    hidden_size: int = 256
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    max_grad_norm: float = 0.5
    checkpoint_interval: int = 65_536
    success_window: int = 32

    def __post_init__(self) -> None:
        counts = (
            self.total_steps,
            self.num_envs,
            self.rollout_steps,
            self.minibatch_size,
            self.update_epochs,
            self.hidden_size,
            self.checkpoint_interval,
            self.success_window,
        )
        if any(not isinstance(value, int) or value < 1 for value in counts):
            raise ValueError(
                "Step, batch, layer, update, and window sizes must be positive integers."
            )
        if self.learning_rate <= 0 or not 0 < self.clip_ratio < 1:
            raise ValueError(
                "PPO requires a positive learning rate and a clip ratio between 0 and 1."
            )
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Gamma and GAE lambda must be between 0 and 1.")
        if self.total_steps % self.num_envs:
            raise ValueError("The step budget must be a multiple of the number of environments.")


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, action_size: int, hidden: int):
        super().__init__()
        self.actor = self._network(obs_size, hidden, action_size, 0.01)
        self.critic = self._network(obs_size, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.zeros(action_size))

    @staticmethod
    def _network(input_size: int, hidden: int, output_size: int, output_gain: float) -> nn.Module:
        layers = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, output_size),
        )
        for layer, gain in zip(
            (layers[0], layers[2], layers[4]), (2**0.5, 2**0.5, output_gain), strict=True
        ):
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
        return layers

    def distribution(self, obs: Tensor) -> Normal:
        return Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: Tensor) -> Tensor:
        return self.critic(obs).squeeze(-1)


@dataclass
class Rollout:
    observations: list[Tensor]
    actions: list[Tensor]
    log_probs: list[Tensor]
    rewards: list[Tensor]
    values: list[Tensor]
    next_values: list[Tensor]
    terminated: list[Tensor]
    ended: list[Tensor]


def _update(
    model: ActorCritic, optimizer: torch.optim.Optimizer, cfg: PPOConfig, data: Rollout
) -> None:
    advantages = (
        torch.stack(data.rewards)
        + cfg.gamma * torch.stack(data.next_values) * (~torch.stack(data.terminated))
        - torch.stack(data.values)
    )
    continuation = ~torch.stack(data.ended)
    for step in range(len(data.rewards) - 2, -1, -1):
        advantages[step] += cfg.gamma * cfg.gae_lambda * continuation[step] * advantages[step + 1]

    returns = (advantages + torch.stack(data.values)).flatten()
    advantages = advantages.flatten()
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    observations = torch.cat(data.observations)
    actions = torch.cat(data.actions)
    old_log_probs = torch.cat(data.log_probs)
    for _ in range(cfg.update_epochs):
        perm = torch.randperm(len(returns), device=returns.device)
        for indices in perm.split(cfg.minibatch_size):
            batch = observations[indices]
            dist = model.distribution(batch)
            ratio = (dist.log_prob(actions[indices]).sum(-1) - old_log_probs[indices]).exp()
            clipped = ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
            policy_loss = -torch.minimum(ratio * advantages[indices], clipped * advantages[indices])
            value_loss = 0.5 * (model.value(batch) - returns[indices]).square()
            entropy = dist.entropy().sum(-1)
            loss = (
                policy_loss + cfg.value_weight * value_loss - cfg.entropy_weight * entropy
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()


def _checkpoint(
    directory: Path,
    steps: int,
    seed: int,
    cfg: PPOConfig,
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
) -> Path:
    name = f"ppo-{steps:09}.pt"
    path = directory / name
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "env_steps": steps,
            "seed": seed,
            "config": asdict(cfg),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        tmp,
    )
    tmp.replace(path)
    with path.open("rb") as stream:
        digest = (
            hashlib.file_digest(stream, "sha256")
            if hasattr(hashlib, "file_digest")
            else (hashlib.sha256(stream.read()))
        )
    path.with_suffix(".sha256").write_text(f"{digest.hexdigest()}  {name}\n", encoding="ascii")
    return path


def train(
    env: VectorEnv,
    cfg: PPOConfig,
    *,
    seed: int,
    device: str,
    output: Path,
    checkpoints: Path,
    started_at: float,
    max_seconds: float | None = None,
    stop_success: float | None = None,
) -> dict:
    """Train through one vector API and publish a success curve and hashed checkpoints."""
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(1)
    model = ActorCritic(env.observation_shape[0], env.action_space.shape[0], cfg.hidden_size).to(
        device
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    obs = torch.as_tensor(env.reset(seed), dtype=torch.float32, device=device)
    episode_success = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    recent: deque[bool] = deque(maxlen=cfg.success_window)
    steps = episodes = successes = 0
    next_checkpoint = cfg.checkpoint_interval
    checkpoints.mkdir(parents=True, exist_ok=True)
    reason = "step_budget"
    fields = (
        "env_steps",
        "wall_seconds",
        "episodes",
        "successes",
        "window_episodes",
        "success_rate",
    )

    with (output / "curve.csv").open("w", encoding="utf-8", newline="") as stream:
        curve = csv.writer(stream)
        curve.writerow(fields)
        while steps < cfg.total_steps:
            if max_seconds is not None and monotonic() - started_at >= max_seconds:
                reason = "wall_time_cap"
                break
            data = Rollout([], [], [], [], [], [], [], [])
            size = min(cfg.rollout_steps, (cfg.total_steps - steps) // env.num_envs)
            with torch.no_grad():
                for _ in range(size):
                    dist = model.distribution(obs)
                    actions = dist.sample()
                    result = env.step(actions.cpu().numpy())
                    terminated = torch.as_tensor(result.terminated, device=device)
                    ended = terminated | torch.as_tensor(result.truncated, device=device)
                    data.observations.append(obs)
                    data.actions.append(actions)
                    data.log_probs.append(dist.log_prob(actions).sum(-1))
                    data.rewards.append(
                        torch.as_tensor(result.rewards, dtype=torch.float32, device=device)
                    )
                    data.values.append(model.value(obs))
                    data.next_values.append(
                        model.value(
                            torch.as_tensor(
                                result.bootstrap_observations, dtype=torch.float32, device=device
                            )
                        )
                    )
                    data.terminated.append(terminated)
                    data.ended.append(ended)
                    obs = torch.as_tensor(result.observations, dtype=torch.float32, device=device)
                    episode_success |= torch.as_tensor(result.success, device=device)
                    completed = episode_success[ended].tolist()
                    episodes += len(completed)
                    successes += sum(completed)
                    recent.extend(completed)
                    episode_success[ended] = False
                    steps += env.num_envs
                    if max_seconds is not None and monotonic() - started_at >= max_seconds:
                        break

            _update(model, optimizer, cfg, data)
            rate = sum(recent) / len(recent) if recent else None
            curve.writerow(
                (steps, monotonic() - started_at, episodes, successes, len(recent), rate)
            )
            stream.flush()
            if steps >= next_checkpoint:
                _checkpoint(checkpoints, steps, seed, cfg, model, optimizer)
                next_checkpoint = (steps // cfg.checkpoint_interval + 1) * cfg.checkpoint_interval
            if (
                stop_success is not None
                and len(recent) == cfg.success_window
                and rate >= stop_success
            ):
                reason = "success_threshold"
                break

    checkpoint = _checkpoint(checkpoints, steps, seed, cfg, model, optimizer)
    seconds = monotonic() - started_at
    summary = {
        "env_steps": steps,
        "wall_seconds": seconds,
        "env_steps_per_second": steps / seconds,
        "episodes": episodes,
        "successes": successes,
        "window_episodes": len(recent),
        "success_rate": sum(recent) / len(recent) if recent else None,
        "stop_reason": reason,
        "checkpoint": str(checkpoint),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
