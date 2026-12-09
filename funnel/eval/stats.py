"""Statistics for PLAN §10.7: Wilson intervals per (policy, design) and a paired bootstrap over
policies for population numbers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Z95 = 1.959963984540054
NEGATIVE_TRANSFER = 0.05  # a policy made worse by more than 5 pp


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def wilson(successes: int, n: int, z: float = Z95) -> Interval:
    """Wilson score interval for a binomial proportion."""
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Need 0 <= successes <= n and n > 0.")
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half))


def worst_decile_mean(delta: NDArray[np.float64]) -> float:
    """Mean of the worst ceil(10%) of per-policy improvements (CVaR at 0.1; the minimum when
    there are 10 or fewer policies)."""
    k = max(1, math.ceil(0.1 * len(delta)))
    return float(np.sort(delta)[:k].mean())


def population_metrics(delta: NDArray[np.float64]) -> dict[str, float]:
    return {
        "mean_delta": float(delta.mean()),
        "worst_decile_delta": worst_decile_mean(delta),
        "fraction_improved": float((delta > 0).mean()),
        "negative_transfer_rate": float((delta < -NEGATIVE_TRANSFER).mean()),
    }


@dataclass(frozen=True)
class PopulationComparison:
    n_policies: int
    metrics: dict[str, Interval]


def paired_bootstrap(
    base: NDArray[np.float64],
    new: NDArray[np.float64],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> PopulationComparison:
    """Per-policy success rates at e0 (`base`) and at e (`new`), paired by policy. Policies are
    resampled with replacement and each keeps its own (base, new) pair."""
    base, new = np.asarray(base, dtype=float), np.asarray(new, dtype=float)
    if base.shape != new.shape or base.ndim != 1 or len(base) < 1:
        raise ValueError("base and new must be equal-length 1-D arrays of per-policy rates.")
    delta = new - base
    point = population_metrics(delta)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    draws = {k: np.empty(n_boot) for k in point}
    for b in range(n_boot):
        for k, v in population_metrics(delta[idx[b]]).items():
            draws[k][b] = v
    alpha = (1 - level) / 2
    return PopulationComparison(
        len(delta),
        {
            k: Interval(point[k], *map(float, np.quantile(draws[k], [alpha, 1 - alpha])))
            for k in point
        },
    )
