"""Paired-seed evaluation (PLAN §10.7).

Every design compared for a policy is evaluated on the same episode ids 0..m-1 under the same
base seed, so episode k sees the same reset state and action noise at every design (common
random numbers). A different base seed gives fresh, independent episodes (final evaluation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from funnel.eval.interfaces import ActionMode, Array, Backend, EpisodeOutcomes, Policy, SuccessMode


@dataclass(frozen=True)
class EvalSettings:
    """How success is counted and how actions are chosen (see the Proposed decision on T-004)."""

    success_mode: SuccessMode = "once"
    action_mode: ActionMode = "sampled"
    episodes: int = 256  # per (policy, design) during optimization
    final_episodes: int = 1000  # fresh seeds at final evaluation
    batch_size: int = 4096  # backend batch size (episodes per call)

    def __post_init__(self) -> None:
        if self.success_mode not in ("once", "at_end"):
            raise ValueError(f"Unknown success mode {self.success_mode!r}.")
        if self.action_mode not in ("mean", "sampled"):
            raise ValueError(f"Unknown action mode {self.action_mode!r}.")
        if min(self.episodes, self.final_episodes, self.batch_size) < 1:
            raise ValueError("Episode counts and batch size must be positive.")


class EpisodeCounter:
    """Counts every simulated episode (SSEO's budget and T-022's matching rely on it)."""

    def __init__(self) -> None:
        self.episodes = 0

    def add(self, n: int) -> None:
        self.episodes += int(n)


def run_designs_both(
    backend: Backend,
    policy: Policy,
    designs: Array,
    episodes: int,
    base_seed: int,
    settings: EvalSettings,
    counter: EpisodeCounter | None = None,
    first_id: int = 0,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Success-once and success-at-end matrices (n_designs x episodes) from the same rollouts.
    Row j, column k: design j, episode id first_id+k.

    Each design gets its own backend calls with the same episode ids in the same order and the
    same chunking, so a simulator whose start states depend on the batch layout (ManiSkill) still
    gives every design the same start state for episode k.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    ids = np.arange(first_id, first_id + episodes, dtype=np.int64)
    once = np.empty((len(designs), episodes), dtype=bool)
    at_end = np.empty_like(once)
    for j, design in enumerate(designs):
        for start in range(0, episodes, settings.batch_size):
            chunk = ids[start : start + settings.batch_size]
            res: EpisodeOutcomes = backend.run(
                policy,
                np.repeat(design[None, :], len(chunk), axis=0),
                chunk,
                base_seed=base_seed,
                action_mode=settings.action_mode,
            )
            if not np.array_equal(res.episode_ids, chunk):
                raise RuntimeError("Backend returned outcomes for different episode ids.")
            once[j, start : start + len(chunk)] = res.success_once
            at_end[j, start : start + len(chunk)] = res.success_at_end
    if counter is not None:
        counter.add(once.size)
    return once, at_end


def run_designs(
    backend: Backend,
    policy: Policy,
    designs: Array,
    episodes: int,
    base_seed: int,
    settings: EvalSettings,
    counter: EpisodeCounter | None = None,
    first_id: int = 0,
) -> NDArray[np.bool_]:
    """Success matrix (n_designs x episodes) under settings.success_mode."""
    once, at_end = run_designs_both(
        backend, policy, designs, episodes, base_seed, settings, counter, first_id
    )
    return once if settings.success_mode == "once" else at_end


def success_rate(
    backend: Backend,
    policy: Policy,
    design: Array,
    episodes: int,
    base_seed: int,
    settings: EvalSettings,
    counter: EpisodeCounter | None = None,
) -> float:
    return float(
        run_designs(backend, policy, design, episodes, base_seed, settings, counter).mean()
    )


@dataclass(frozen=True)
class FiniteDifference:
    directional: Array  # (K,) paired central differences along each direction
    gradient: Array  # (d,) least-squares gradient estimate (min-norm if K < d)
    episodes: int  # simulated episodes used


def paired_finite_difference(
    backend: Backend,
    policy: Policy,
    design: Array,
    directions: Array,
    step: float,
    episodes: int,
    base_seed: int,
    settings: EvalSettings,
    counter: EpisodeCounter | None = None,
    transform=None,
) -> FiniteDifference:
    """Central differences (J(e + h u) - J(e - h u)) / 2h with the same episode ids at both
    designs. `transform` maps a raw design to the evaluated one (e.g. box projection)."""
    design = np.asarray(design, dtype=float)
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    plus, minus = design + step * directions, design - step * directions
    if transform is not None:
        plus = np.array([transform(p) for p in plus])
        minus = np.array([transform(m) for m in minus])
    both = np.vstack([plus, minus])
    wins = run_designs(backend, policy, both, episodes, base_seed, settings, counter)
    k = len(directions)
    rates = wins.mean(axis=1)
    spans = np.linalg.norm(plus - minus, axis=1)
    spans[spans == 0] = np.inf
    unit = (plus - minus) / np.where(np.isinf(spans), 1.0, spans)[:, None]
    directional = (rates[:k] - rates[k:]) / spans
    gradient = np.linalg.lstsq(unit, directional, rcond=None)[0]
    return FiniteDifference(directional, gradient, int(wins.size))
