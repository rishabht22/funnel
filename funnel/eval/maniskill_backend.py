"""ManiSkill3 base-task backend for the harness, through funnel.training.make_vec_env.

Designs are not supported until T-002: the base task has design dimension 0, and any
non-empty design raises NotImplementedError.

Paired seeds on ManiSkill: reset seeds come from (base_seed, episode id). ManiSkill draws an
episode's initial poses from one torch generator per batch, seeded by the batch's first seed
(measured in the CC spike, cc-20261209-funnel6-determinism-gpu-maniskill-003/005). So outcomes
are reproducible only for the same batch layout: same batch size and the same episode ids in
the same order. The harness keeps the layout fixed by running one batch per design with the
same ids. T-002 should set initial states from per-episode seeds instead.

Rendering is forced off (render_backend="none"). SAPIEN's Vulkan renderer ignores
CUDA_VISIBLE_DEVICES and would open a context on another GPU. Callers should also export
CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<one idle GPU> and VK_ICD_FILENAMES pointing
at no driver before importing torch.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from funnel.eval.interfaces import ActionMode, Array, EpisodeOutcomes, Policy
from funnel.eval.seeds import PairedNoise, episode_seed


@contextmanager
def state_only_make():
    """Patch gymnasium.make so every env is built without a renderer."""
    import gymnasium as gym

    from funnel.training.maniskill_headless import headless_visuals

    original = gym.make

    def make(*args: Any, **kwargs: Any) -> Any:
        kwargs["render_backend"] = "none"
        kwargs["render_mode"] = None
        return original(*args, **kwargs)

    gym.make = make
    try:
        with headless_visuals():
            yield
    finally:
        gym.make = original


@dataclass
class ManiSkillBaseBackend:
    task: str = "PegInsertionSide-v1"
    episode_steps: int = 100
    name: str = "maniskill-base"
    design_dim: int = 0
    _envs: dict[int, Any] = field(default_factory=dict, repr=False)

    def _env(self, num_envs: int):
        if num_envs not in self._envs:
            from funnel.training.environments import make_vec_env

            with state_only_make():
                self._envs[num_envs] = make_vec_env(
                    "maniskill",
                    self.task,
                    num_envs,
                    seed=0,
                    design=None,
                    backend="gpu",
                    episode_steps=self.episode_steps,
                    full_length=True,
                )
        return self._envs[num_envs]

    def run(
        self,
        policy: Policy,
        designs: Array,
        episode_ids: NDArray[np.int64],
        *,
        base_seed: int,
        action_mode: ActionMode,
    ) -> EpisodeOutcomes:
        designs = np.asarray(designs, dtype=float)
        ids = np.asarray(episode_ids, dtype=np.int64)
        if designs.ndim == 2 and designs.shape[1] > 0:
            raise NotImplementedError(
                "ManiSkill designs need the T-002 fixture environment; only the base task "
                "(design dimension 0) is available."
            )
        env = self._env(len(ids))
        seeds = [episode_seed(base_seed, int(k), "reset") for k in ids]
        with state_only_make():
            obs = env.reset(seeds)  # ManiSkill accepts one seed per environment
        noise = PairedNoise(base_seed, ids)
        once = np.zeros(len(ids), dtype=bool)
        result = None
        for t in range(self.episode_steps):
            actions = policy.act(obs, noise.at_step(t), deterministic=action_mode == "mean")
            result = env.step(np.asarray(actions, dtype=np.float32))
            once |= result.success
            obs = result.observations
        if result is None or not (result.terminated | result.truncated).all():
            raise RuntimeError("Episodes did not all end at the time limit.")
        return EpisodeOutcomes(ids, once, result.success.copy())

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()
