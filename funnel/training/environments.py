"""Batched state and control for base simulator tasks."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box
from gymnasium.vector import AsyncVectorEnv, AutoresetMode, SyncVectorEnv
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class BatchStep:
    observations: FloatArray
    bootstrap_observations: FloatArray
    rewards: FloatArray
    terminated: BoolArray
    truncated: BoolArray
    success: BoolArray


def _numpy(value: Any) -> NDArray[Any]:
    return np.asarray(value.detach().cpu() if isinstance(value, torch.Tensor) else value)


class VectorEnv:
    """Normalize actions and expose the true successor for time-limit bootstrapping."""

    def __init__(self, env: gym.vector.VectorEnv):
        self.env = env
        self.num_envs = env.num_envs
        self.observation_shape = env.single_observation_space.shape
        self.action_space = env.single_action_space
        if len(self.observation_shape) != 1 or not isinstance(self.action_space, Box):
            raise ValueError("PPO expects flat state observations and a continuous action space.")

    def reset(self, seed: int) -> FloatArray:
        observations, _ = self.env.reset(seed=seed)
        return _numpy(observations).astype(np.float32, copy=False)

    def step(self, actions: FloatArray) -> BatchStep:
        fractions = (np.clip(actions, -1, 1) + 1) * 0.5
        actions = self.action_space.low + fractions * (
            self.action_space.high - self.action_space.low
        )
        obs, reward, termination, truncation, info = self.env.step(actions)
        observations = _numpy(obs).astype(np.float32, copy=False)
        terminated = _numpy(termination).astype(bool, copy=False)
        truncated = _numpy(truncation).astype(bool, copy=False)
        ended = terminated | truncated
        bootstrap = observations.copy()
        success = _numpy(info.get("success", np.zeros(self.num_envs, dtype=bool))).astype(bool)
        if ended.any():
            if "final_obs" in info:
                bootstrap[ended] = np.stack(info["final_obs"][ended])
            else:
                bootstrap[ended] = _numpy(info["final_observation"])[ended]
            success[ended] = _numpy(info["final_info"]["success"])[ended]
        return BatchStep(observations, bootstrap, _numpy(reward), terminated, truncated, success)

    def close(self) -> None:
        self.env.close()


def _maniskill_cpu(task: str, episode_steps: int | None, full_length: bool) -> gym.Env:
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper

    from funnel.training.maniskill_headless import HeadlessReset, headless_visuals

    with headless_visuals():
        raw = gym.make(
            task,
            obs_mode="state",
            render_mode=None,
            sim_backend="cpu",
            render_backend="none",
            reward_mode="normalized_dense",
            max_episode_steps=episode_steps,
        )
    return CPUGymWrapper(HeadlessReset(raw), ignore_terminations=full_length)


class _RobosuiteGym(gym.Env):
    def __init__(self, raw: Any):
        self.raw = raw
        low, high = raw.action_spec
        self.action_space = Box(low=low.astype(np.float32), high=high.astype(np.float32))
        shape = self._state(raw.observation_spec()).shape
        self.observation_space = Box(-np.inf, np.inf, shape=shape, dtype=np.float32)

    @staticmethod
    def _state(obs: Mapping[str, Any]) -> FloatArray:
        return np.concatenate([v for k, v in obs.items() if k.endswith("-state")]).astype(
            np.float32
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        super().reset(seed=seed)
        return self._state(self.raw.reset()), {}

    def step(self, action: FloatArray) -> tuple:
        obs, reward, timeout, info = self.raw.step(action)
        success = bool(self.raw._check_success())
        return self._state(obs), reward, False, timeout, {**info, "success": success}

    def close(self) -> None:
        self.raw.close()


def _robosuite_cpu(
    task: str,
    seed: int,
    episode_steps: int | None,
    task_factory: str | None,
) -> gym.Env:
    import robosuite

    kwargs = dict(
        seed=seed,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
        reward_shaping=True,
        hard_reset=False,
    )
    if episode_steps is not None:
        kwargs["horizon"] = episode_steps
    if task_factory is None:
        robots = ["Panda", "Panda"] if task == "TwoArmPegInHole" else "Panda"
        raw = robosuite.make(task, robots=robots, **kwargs)
    else:
        module, _, name = task_factory.partition(":")
        raw = getattr(import_module(module), name)(**kwargs)
    return _RobosuiteGym(raw)


def make_vec_env(
    sim: str,
    task: str,
    num_envs: int,
    seed: int,
    design: tuple[float, ...] | None = None,
    *,
    backend: str = "cpu",
    episode_steps: int | None = None,
    task_factory: str | None = None,
    full_length: bool = False,
) -> VectorEnv:
    """Build a batch of base tasks. T-002 can plug its fixture factory into this entry point."""
    if design is not None:
        raise NotImplementedError("Parameterized fixture environments will plug in here in T-002.")
    if num_envs < 1:
        raise ValueError("At least one environment is required.")
    if sim == "maniskill" and backend == "gpu":
        import mani_skill.envs  # noqa: F401
        from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

        raw = gym.make(
            task,
            num_envs=num_envs,
            obs_mode="state",
            render_mode=None,
            sim_backend="gpu",
            render_backend="gpu",
            reward_mode="normalized_dense",
            max_episode_steps=episode_steps,
        )
        return VectorEnv(ManiSkillVectorEnv(raw, ignore_terminations=full_length))
    if backend != "cpu":
        raise ValueError(f"Unsupported backend {backend!r} for {sim!r}.")
    if sim == "maniskill":
        factories = [partial(_maniskill_cpu, task, episode_steps, full_length)] * num_envs
    elif sim == "robosuite":
        factories = [
            partial(_robosuite_cpu, task, seed + i, episode_steps, task_factory)
            for i in range(num_envs)
        ]
    else:
        raise ValueError(f"Unknown simulator {sim!r}.")
    if num_envs == 1:
        return VectorEnv(SyncVectorEnv(factories, autoreset_mode=AutoresetMode.SAME_STEP))
    return VectorEnv(
        AsyncVectorEnv(factories, context="spawn", autoreset_mode=AutoresetMode.SAME_STEP)
    )
