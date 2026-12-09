"""Shared-Sensitivity Environment Optimization (SSEO, PLAN §9).

Each iteration:
1. Sensitivity: paired central differences along K random unit directions (drawn per policy)
   for every design policy (the same episode ids at e + h u and e - h u), then a least-squares
   gradient g_i.
2. Shared structure: SVD of G = [g_1; ...; g_n], keep the top-r right singular vectors (r by
   explained energy), and compute the conflict score kappa (funnel.analysis.sensitivity).
3. Direction: d* = argmax_{d in span(V_r), ||d|| <= 1} softmin_tau(G d), where
   softmin_tau(x) = -tau log mean_i exp(-x_i / tau).
4. Confidence-gated step: try step sizes along d*, evaluate each candidate against the current
   design with paired rollouts, and accept the largest step whose lower confidence bound on the
   worst-decile per-policy improvement is > 0 (Bonferroni over policies and candidate steps).
   Every design is projected onto the feasible set.
5. Adaptive allocation: finite-difference episodes per policy are proportional to its Bernoulli
   standard deviation at the current design (more episodes where the outcome is noisier). The
   rates come from the last step test, so allocation costs no extra episodes; the first
   iteration is uniform.
Every simulated episode is counted. The optimizer never starts an evaluation that would exceed
the rollout budget R, so episodes_used <= R and it is exact.

Ablation switches (PLAN §9): use_subspace, objective ("softmin" | "mean"), paired,
confidence_gate, allocation ("adaptive" | "uniform").
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import norm

from funnel.analysis.sensitivity import choose_rank, conflict_score
from funnel.eval.harness import EpisodeCounter, EvalSettings, run_designs
from funnel.eval.interfaces import Array, Backend, Policy

Projector = Callable[[Array], Array]


@dataclass(frozen=True)
class SSEOConfig:
    budget_episodes: int = 200_000  # rollout budget R
    n_directions: int = 6  # K
    fd_step: float = 0.1  # h, in design units
    fd_episodes: int = 256  # mean finite-difference episodes per policy and design point
    min_fd_episodes: int = 64
    energy: float = 0.9  # explained-energy threshold for r
    max_rank: int | None = None
    temperature: float = 0.05  # softmin temperature (success-rate units)
    trust_radius: float = 0.4  # largest step, in design units
    step_fractions: tuple[float, ...] = (1.0, 0.5, 0.25)
    eval_episodes: int = 256  # paired episodes per policy for each step test
    confidence: float = 0.95  # one-sided, Bonferroni over policies and candidate steps
    worst_fraction: float = 0.1  # worst decile
    max_iterations: int = 50
    seed: int = 0
    # ablation switches
    use_subspace: bool = True
    objective: str = "softmin"  # or "mean"
    paired: bool = True
    confidence_gate: bool = True
    allocation: str = "adaptive"  # or "uniform"

    def __post_init__(self) -> None:
        if self.objective not in ("softmin", "mean"):
            raise ValueError("objective must be 'softmin' or 'mean'.")
        if self.allocation not in ("adaptive", "uniform"):
            raise ValueError("allocation must be 'adaptive' or 'uniform'.")
        if min(self.budget_episodes, self.n_directions, self.fd_episodes, self.eval_episodes) < 1:
            raise ValueError("Budgets, directions and episode counts must be positive.")
        if not 0 < self.energy <= 1 or not 0 < self.confidence < 1:
            raise ValueError("energy must be in (0, 1] and confidence in (0, 1).")

    @staticmethod
    def from_yaml(path: Path, **overrides) -> SSEOConfig:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["sseo"]
        cfg.update(overrides)
        if "step_fractions" in cfg:
            cfg["step_fractions"] = tuple(cfg["step_fractions"])
        return SSEOConfig(**cfg)


@dataclass
class IterationLog:
    iteration: int
    design: list[float]
    G: list[list[float]]
    rank: int
    kappa: float
    direction: list[float]
    accepted_step: float  # 0.0 when every step was rejected
    candidate_lcb: list[float]
    candidate_worst: list[float]
    candidate_mean: list[float]
    episodes_used: int
    fd_episodes_per_policy: list[int]


@dataclass
class SSEOResult:
    design: Array
    history: list[IterationLog] = field(default_factory=list)
    episodes_used: int = 0
    stop_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "design": np.asarray(self.design).tolist(),
            "episodes_used": self.episodes_used,
            "stop_reason": self.stop_reason,
            "history": [asdict(h) for h in self.history],
        }


class BudgetExhausted(Exception):
    pass


def softmin(x: Array, tau: float) -> float:
    x = np.asarray(x, dtype=float)
    z = -x / tau
    return float(-tau * (np.logaddexp.reduce(z) - math.log(len(x))))


def best_direction(G: Array, basis: Array, objective: str, tau: float) -> Array:
    """Unit direction in span(basis) maximizing softmin_tau(G d) (concave) or mean(G d)."""
    A = G @ basis  # n x k
    if objective == "mean":
        c = A.mean(axis=0)
    else:
        k = A.shape[1]
        start = A.mean(axis=0)
        start = start / np.linalg.norm(start) if np.linalg.norm(start) > 0 else np.ones(k) / k
        res = minimize(
            lambda c: -softmin(A @ c, tau),
            start,
            constraints=[{"type": "ineq", "fun": lambda c: 1.0 - c @ c}],
            method="SLSQP",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        c = res.x
    nrm = np.linalg.norm(c)
    return basis @ (c / nrm) if nrm > 1e-12 else np.zeros(basis.shape[0])


def _worst_mean(x: Array, fraction: float) -> float:
    k = max(1, math.ceil(fraction * len(x)))
    return float(np.sort(x)[:k].mean())


class SSEO:
    def __init__(
        self,
        backend: Backend,
        policies: Sequence[Policy],
        e0: Array,
        project: Projector,
        config: SSEOConfig,
        settings: EvalSettings,
    ):
        self.backend, self.policies, self.project = backend, list(policies), project
        self.e0 = np.asarray(e0, dtype=float)
        self.cfg, self.settings = config, settings
        self.counter = EpisodeCounter()
        self._seeds = np.random.SeedSequence(config.seed)

    # ------------------------------------------------------------------ budget and seeds
    @property
    def episodes_used(self) -> int:
        return self.counter.episodes

    def _reserve(self, n: int) -> None:
        if self.counter.episodes + n > self.cfg.budget_episodes:
            raise BudgetExhausted

    def _seed(self) -> int:
        return int(self._seeds.spawn(1)[0].generate_state(1)[0])

    def _rates(self, policy: Policy, designs: Array, m: int) -> NDArray[np.bool_]:
        """Outcomes (n_designs x m). Paired: one base seed; unpaired: a seed per design."""
        designs = np.atleast_2d(designs)
        self._reserve(len(designs) * m)
        if self.cfg.paired:
            seed = self._seed()
            return run_designs(self.backend, policy, designs, m, seed, self.settings, self.counter)
        return np.vstack(
            [
                run_designs(self.backend, policy, d, m, self._seed(), self.settings, self.counter)
                for d in designs
            ]
        )

    # ------------------------------------------------------------------ steps 1, 2, 5
    def _allocation(self, p_hat: Array | None) -> list[int]:
        n, m = len(self.policies), self.cfg.fd_episodes
        if self.cfg.allocation == "uniform" or p_hat is None:
            return [m] * n
        w = np.maximum(np.sqrt(p_hat * (1 - p_hat)), 0.05)
        alloc = np.maximum(self.cfg.min_fd_episodes, np.floor(n * m * w / w.sum())).astype(int)
        return alloc.tolist()

    def _sensitivities(self, e: Array, alloc: list[int], rng: np.random.Generator) -> Array:
        """Each policy gets its own K random unit directions; with K >= d the least-squares fit
        is the full finite-difference gradient, with K < d it is the gradient's projection on
        that policy's directions (the pooled G still spans the shared subspace)."""
        d, h, k = len(e), self.cfg.fd_step, self.cfg.n_directions
        G = np.zeros((len(self.policies), d))
        for i, policy in enumerate(self.policies):
            dirs = rng.normal(size=(k, d))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            plus = np.array([self.project(e + h * u) for u in dirs])
            minus = np.array([self.project(e - h * u) for u in dirs])
            span = plus - minus
            length = np.linalg.norm(span, axis=1)
            ok = length > 1e-12
            if not ok.any():
                continue
            wins = self._rates(policy, np.vstack([plus, minus]), alloc[i]).mean(axis=1)
            deriv = (wins[:k] - wins[k:])[ok] / length[ok]
            G[i] = np.linalg.lstsq(span[ok] / length[ok, None], deriv, rcond=None)[0]
        return G

    # ------------------------------------------------------------------ step 4
    def _step_test(self, e: Array, direction: Array):
        cfg = self.cfg
        cands = [self.project(e + f * cfg.trust_radius * direction) for f in cfg.step_fractions]
        m = cfg.eval_episodes
        n = len(self.policies)
        # One-sided, Bonferroni over policies and candidate steps. If every per-policy bound
        # holds, the worst-decile mean of the true gains is >= the worst-decile mean of the
        # bounds (order statistics are monotone), so a false accept has chance <= 1 - confidence
        # per iteration.
        z = norm.ppf(1 - (1 - cfg.confidence) / (n * len(cands)))
        deltas, lcbs = np.zeros((len(cands), n)), np.zeros((len(cands), n))
        rates = np.zeros((len(cands) + 1, n))  # row 0: current design
        for i, policy in enumerate(self.policies):
            wins = self._rates(policy, np.vstack([e, *cands]), m).astype(float)
            rates[:, i] = wins.mean(axis=1)
            diff = wins[1:] - wins[0]  # (n_cand, m): per-episode paired differences
            deltas[:, i] = diff.mean(axis=1)
            if cfg.paired:
                se = diff.std(axis=1, ddof=1) / math.sqrt(m)
            else:
                p0, p1 = wins[0].mean(), wins[1:].mean(axis=1)
                se = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / m)
            lcbs[:, i] = deltas[:, i] - z * se
        worst = np.array([_worst_mean(dl, cfg.worst_fraction) for dl in deltas])
        lcb = np.array([_worst_mean(lc, cfg.worst_fraction) for lc in lcbs])
        score = lcb if cfg.confidence_gate else worst
        accepted = [j for j in range(len(cands)) if score[j] > 0]
        best = max(accepted, key=lambda j: cfg.step_fractions[j]) if accepted else None
        return cands, best, lcb, worst, deltas.mean(axis=1), rates

    # ------------------------------------------------------------------ main loop
    def run(self) -> SSEOResult:
        cfg = self.cfg
        e = self.project(self.e0)
        result = SSEOResult(e.copy())
        rng = np.random.default_rng(self._seed())
        p_hat = None
        for it in range(cfg.max_iterations):
            try:
                alloc = self._allocation(p_hat)
                G = self._sensitivities(e, alloc, rng)
                if cfg.use_subspace and np.any(G):
                    r = choose_rank(G, cfg.energy)
                    r = min(r, cfg.max_rank) if cfg.max_rank else r
                    basis = np.linalg.svd(G, full_matrices=False)[2][:r].T
                else:
                    r, basis = len(e), np.eye(len(e))
                kappa = conflict_score(G, basis=basis).kappa if np.any(G) else 0.0
                direction = best_direction(G, basis, cfg.objective, cfg.temperature)
                accepted, lcb, worst, mean = 0.0, [], [], []
                if np.any(direction):
                    cands, best, lcb, worst, mean, rates = self._step_test(e, direction)
                    row = 0 if best is None else best + 1
                    p_hat = rates[row]  # per-policy rates at the next design, no extra episodes
                    if best is not None:
                        e = cands[best]
                        accepted = cfg.step_fractions[best] * cfg.trust_radius
                result.history.append(
                    IterationLog(
                        it,
                        e.tolist(),
                        G.tolist(),
                        int(r),
                        float(kappa),
                        direction.tolist(),
                        float(accepted),
                        [float(x) for x in lcb],
                        [float(x) for x in worst],
                        [float(x) for x in mean],
                        self.episodes_used,
                        list(alloc),
                    )
                )
            except BudgetExhausted:
                result.stop_reason = "budget"
                break
        else:
            result.stop_reason = "max_iterations"
        result.design, result.episodes_used = e, self.episodes_used
        return result
