"""Small interfaces shared by the evaluation harness, the toy system and SSEO.

A backend runs one batch of episodes: episode i uses design row i and episode id k_i. Every
random draw inside episode i (reset state, action noise) depends only on (base_seed, k_i),
never on the design or on the episode's position in the batch (common random numbers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from funnel.eval.seeds import PairedNoise

Array = NDArray[np.float64]
SuccessMode = Literal["once", "at_end"]
ActionMode = Literal["mean", "sampled"]


@dataclass(frozen=True)
class EpisodeOutcomes:
    """Per-episode results of one batch, aligned with the batch's episode ids."""

    episode_ids: NDArray[np.int64]
    success_once: NDArray[np.bool_]
    success_at_end: NDArray[np.bool_]

    def success(self, mode: SuccessMode) -> NDArray[np.bool_]:
        return self.success_once if mode == "once" else self.success_at_end


class Policy(Protocol):
    """A frozen policy. `rng` gives per-episode random numbers (see PairedNoise)."""

    policy_id: str

    def act(self, obs: Array, rng: PairedNoise, *, deterministic: bool) -> Array: ...


class Backend(Protocol):
    """Builds environments for a batch of design vectors and runs full episodes."""

    name: str
    design_dim: int

    def run(
        self,
        policy: Policy,
        designs: Array,
        episode_ids: NDArray[np.int64],
        *,
        base_seed: int,
        action_mode: ActionMode,
    ) -> EpisodeOutcomes: ...
