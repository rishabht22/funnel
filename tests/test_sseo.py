"""SSEO on the toy system (PLAN §9, §10.8)."""

from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest

from funnel.eval.harness import EvalSettings, run_designs
from funnel.eval.interfaces import EpisodeOutcomes
from funnel.optim.sseo import SSEO, SSEOConfig, best_direction, softmin
from funnel.toy.pointmass import PolicyFamily, ToyBackend, ToyConfig, cost, project

SETTINGS = EvalSettings(action_mode="sampled")


def _sseo(cfg: ToyConfig, n: int, budget: float | None = None, backend=None, **kw) -> SSEO:
    policies = PolicyFamily(cfg).sample(n, seed=21)
    e0 = np.zeros(cfg.d)
    proj = partial(project, cfg=cfg, e0=e0, budget=budget)
    return SSEO(backend or ToyBackend(cfg), policies, e0, proj, SSEOConfig(**kw), SETTINGS)


@dataclass
class CountingBackend:
    inner: object
    calls: int = 0
    episodes: int = 0

    @property
    def name(self) -> str:
        return "counting"

    @property
    def design_dim(self) -> int:
        return self.inner.design_dim

    def run(self, policy, designs, episode_ids, *, base_seed, action_mode):
        self.calls += 1
        self.episodes += len(episode_ids)
        return self.inner.run(
            policy, designs, episode_ids, base_seed=base_seed, action_mode=action_mode
        )


@dataclass
class PureNoiseBackend:
    """Success ~ Bernoulli(0.5) whatever the design; noise differs between designs."""

    d: int
    name: str = "noise"

    @property
    def design_dim(self) -> int:
        return self.d

    def run(self, policy, designs, episode_ids, *, base_seed, action_mode):
        key = [base_seed, int(np.abs(designs).sum() * 1e6) % 2**31, len(episode_ids)]
        wins = np.random.default_rng(key).random(len(episode_ids)) < 0.5
        return EpisodeOutcomes(np.asarray(episode_ids), wins, wins.copy())


def test_softmin_limits() -> None:
    x = np.array([0.1, 0.5, 0.9])
    assert softmin(x, 1e-4) == pytest.approx(0.1, abs=1e-3)
    assert softmin(x, 1e4) == pytest.approx(x.mean(), abs=1e-3)


def test_softmin_direction_protects_the_worst_policy() -> None:
    G = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-0.5, 1.0]])
    d_mean = best_direction(G, np.eye(2), "mean", 0.05)
    d_soft = best_direction(G, np.eye(2), "softmin", 0.05)
    assert (G @ d_soft).min() > (G @ d_mean).min()
    assert np.linalg.norm(d_soft) == pytest.approx(1.0, abs=1e-6)


def test_recovers_the_planted_subspace() -> None:
    cfg = ToyConfig(d=5, r=2)
    res = _sseo(
        cfg, n=16, fd_episodes=3000, n_directions=10, energy=0.99, max_iterations=1,
        budget_episodes=10**8,
    ).run()  # fmt: skip
    log = res.history[0]
    G, U = np.array(log.G), PolicyFamily(cfg).basis
    assert log.rank == 2
    assert ((G - G @ U @ U.T) ** 2).sum() < 0.01 * (G**2).sum()
    top = np.linalg.svd(G, full_matrices=False)[2][:2].T
    cosines = np.linalg.svd(top.T @ U, compute_uv=False)
    assert np.degrees(np.arccos(np.clip(cosines.min(), -1, 1))) < 5.0


@pytest.mark.parametrize(("conflict", "sign"), [(0.0, 1), (0.5, -1)])
def test_kappa_sign_matches_the_planted_conflict(conflict: float, sign: int) -> None:
    cfg = ToyConfig(d=5, r=2, conflict=conflict)
    res = _sseo(cfg, n=16, fd_episodes=2000, max_iterations=1, budget_episodes=10**7).run()
    assert np.sign(res.history[0].kappa) == sign


def test_confidence_gate_rejects_pure_noise() -> None:
    """One policy (no worst-decile protection): the gate must do the rejecting."""
    accepted = {}
    for gate in (True, False):
        accepted[gate] = 0
        for seed in range(5):
            res = _sseo(
                ToyConfig(), n=1, backend=PureNoiseBackend(d=5), max_iterations=6,
                budget_episodes=10**7, confidence_gate=gate, seed=seed,
            ).run()  # fmt: skip
            assert len(res.history) == 6
            accepted[gate] += sum(h.accepted_step > 0 for h in res.history)
    assert accepted[True] <= 2  # <= 5% per iteration expected; 30 iterations
    assert accepted[False] >= 10


def test_designs_stay_in_the_box_and_the_budget() -> None:
    cfg = ToyConfig(d=5, r=2, box=0.3)
    res = _sseo(cfg, n=6, budget=0.4, max_iterations=4, trust_radius=1.0).run()
    for e in [h.design for h in res.history] + [res.design.tolist()]:
        assert np.all(np.abs(e) <= cfg.box + 1e-12)
        assert cost(np.array(e), np.zeros(cfg.d)) <= 0.4 + 1e-12


def test_episode_count_is_exact_and_within_budget() -> None:
    cfg = ToyConfig()
    backend = CountingBackend(ToyBackend(cfg))
    res = _sseo(cfg, n=5, backend=backend, budget_episodes=120_000, max_iterations=50).run()
    assert res.episodes_used == backend.episodes
    assert res.episodes_used <= 120_000
    assert res.stop_reason == "budget"
    assert res.history[-1].episodes_used <= res.episodes_used


def test_deterministic_given_a_seed() -> None:
    cfg = ToyConfig()
    a = _sseo(cfg, n=4, max_iterations=3, seed=5).run().to_dict()
    b = _sseo(cfg, n=4, max_iterations=3, seed=5).run().to_dict()
    c = _sseo(cfg, n=4, max_iterations=3, seed=6).run().to_dict()
    assert a == b
    assert a != c


@pytest.mark.parametrize(
    "switch",
    [
        {"use_subspace": False},
        {"objective": "mean"},
        {"paired": False},
        {"confidence_gate": False},
        {"allocation": "uniform"},
    ],
)
def test_ablation_switches_run(switch: dict) -> None:
    res = _sseo(ToyConfig(), n=4, max_iterations=2, **switch).run()
    assert len(res.history) == 2


def test_held_out_improvement_on_an_easy_instance() -> None:
    cfg = ToyConfig(d=5, r=2, conflict=0.0)
    res = _sseo(cfg, n=8, max_iterations=6, budget_episodes=10**7).run()
    held_out = PolicyFamily(cfg).sample(8, seed=999)
    both = np.vstack([np.zeros(cfg.d), res.design])
    delta = [np.diff(run_designs(ToyBackend(cfg), p, both, 2000, 77, SETTINGS).mean(axis=1))[0]
             for p in held_out]  # fmt: skip
    assert np.mean(delta) > 0.05
    assert min(delta) > -0.05
