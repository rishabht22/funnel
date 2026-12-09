"""Theory-check toy system: determinism, paired seeds, planted rank, conflict, integrity."""

import numpy as np
import pytest

from funnel.analysis.sensitivity import choose_rank, conflict_score, svd_energy
from funnel.eval.harness import EvalSettings, paired_finite_difference, run_designs
from funnel.eval.seeds import PairedNoise
from funnel.toy.pointmass import (
    PolicyFamily,
    RandomPolicy,
    ToyBackend,
    ToyConfig,
    ZeroPolicy,
    default_design,
    exact_success,
    project,
)

SETTINGS = EvalSettings(action_mode="sampled", success_mode="once")


def _sensitivity_matrix(cfg: ToyConfig, n: int, episodes: int, step: float = 0.1) -> np.ndarray:
    backend = ToyBackend(cfg)
    policies = PolicyFamily(cfg).sample(n, seed=11)
    e0 = default_design(cfg)
    rows = [
        paired_finite_difference(
            backend, p, e0, np.eye(cfg.d), step, episodes, base_seed=3, settings=SETTINGS
        ).gradient
        for p in policies
    ]
    return np.array(rows)


def test_same_seeds_same_outcomes() -> None:
    cfg = ToyConfig()
    backend = ToyBackend(cfg)
    policy = PolicyFamily(cfg).sample(1, seed=1)[0]
    designs = np.random.default_rng(0).uniform(-0.3, 0.3, size=(3, cfg.d))
    assert 0.05 < run_designs(backend, policy, designs, 500, 9, SETTINGS).mean() < 0.95
    a = run_designs(backend, policy, designs, 500, base_seed=9, settings=SETTINGS)
    b = run_designs(backend, policy, designs, 500, base_seed=9, settings=SETTINGS)
    c = run_designs(backend, policy, designs, 500, base_seed=10, settings=SETTINGS)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_noise_depends_only_on_base_seed_and_episode_id() -> None:
    ids = np.array([0, 5, 4097, 12])
    a = PairedNoise(7, ids).normal("reset", 3)
    b = PairedNoise(7, np.array([12, 4097, 0, 5])).normal("reset", 3)  # other batch order
    c = PairedNoise(7, np.array([5])).normal("reset", 3)  # other batch size
    np.testing.assert_array_equal(a[[3, 2, 0, 1]], b)
    np.testing.assert_array_equal(a[1], c[0])


def test_arrival_errors_do_not_depend_on_the_design() -> None:
    cfg = ToyConfig()
    policy = PolicyFamily(cfg).sample(1, seed=2)[0]
    rng = PairedNoise(4, np.arange(100))
    obs = rng.normal("reset", cfg.r)
    eps1 = policy.act(obs, rng, deterministic=False)
    eps2 = policy.act(
        rng.normal("reset", cfg.r), PairedNoise(4, np.arange(100)), deterministic=False
    )
    np.testing.assert_array_equal(eps1, eps2)


def test_identical_designs_give_identical_outcomes() -> None:
    cfg = ToyConfig()
    backend = ToyBackend(cfg)
    policy = PolicyFamily(cfg).sample(1, seed=3)[0]
    e = np.full(cfg.d, 0.2)
    wins = run_designs(backend, policy, np.vstack([e, e, e]), 1000, base_seed=1, settings=SETTINGS)
    assert np.array_equal(wins[0], wins[1]) and np.array_equal(wins[1], wins[2])


def test_differences_orthogonal_to_the_error_subspace_are_exactly_zero() -> None:
    cfg = ToyConfig(d=5, r=2)
    family = PolicyFamily(cfg)
    q, _ = np.linalg.qr(np.hstack([family.basis, np.random.default_rng(0).normal(size=(5, 3))]))
    v = q[:, 2]  # orthogonal to span(U)
    backend = ToyBackend(cfg)
    for policy in family.sample(5, seed=4):
        wins = run_designs(
            backend, policy, np.vstack([0.3 * v, -0.3 * v]), 2000, base_seed=2, settings=SETTINGS
        )
        assert np.array_equal(wins[0], wins[1])


@pytest.mark.parametrize("r", [1, 2, 3])
def test_finite_difference_sensitivity_matrix_has_the_planted_rank(r: int) -> None:
    cfg = ToyConfig(d=5, r=r)
    G = _sensitivity_matrix(cfg, n=24, episodes=4000)
    assert choose_rank(G, 0.95) == r
    top = svd_energy(G).right_vectors[:r].T
    cosines = np.linalg.svd(top.T @ PolicyFamily(cfg).basis, compute_uv=False)
    assert np.degrees(np.arccos(np.clip(cosines.min(), -1, 1))) < 10.0  # principal angle


def test_conflict_knob_flips_kappa() -> None:
    kappas = []
    for conflict in (0.0, 0.5):
        cfg = ToyConfig(d=5, r=2, conflict=conflict)
        G = _sensitivity_matrix(cfg, n=16, episodes=3000)
        basis = svd_energy(G).right_vectors[: choose_rank(G, 0.95)].T
        kappas.append(conflict_score(G, basis=basis).kappa)
    assert kappas[0] > 0 > kappas[1]


def test_zero_and_random_policies_almost_never_succeed() -> None:
    cfg = ToyConfig()
    backend = ToyBackend(cfg)
    designs = np.vstack([default_design(cfg), np.full(cfg.d, cfg.box), np.full(cfg.d, -cfg.box)])
    for policy in (ZeroPolicy(cfg.d), RandomPolicy(cfg.d, cfg.random_policy_range)):
        wins = run_designs(backend, policy, designs, 5000, base_seed=5, settings=SETTINGS)
        assert wins.mean(axis=1).max() < 0.02


def test_default_design_leaves_room_to_improve() -> None:
    cfg = ToyConfig(d=5, r=2, conflict=0.0)
    family = PolicyFamily(cfg)
    policies = family.sample(12, seed=6)
    backend = ToyBackend(cfg)
    toward_bias = project(family.basis[:, 0] * cfg.bias_magnitude, cfg)
    designs = np.vstack([default_design(cfg), toward_bias])
    rates = np.array(
        [run_designs(backend, p, designs, 2000, 8, SETTINGS).mean(axis=1) for p in policies]
    )
    assert 0.2 <= rates[:, 0].mean() <= 0.8
    assert rates[:, 1].mean() - rates[:, 0].mean() > 0.10


def test_projection_respects_box_and_budget() -> None:
    cfg = ToyConfig()
    e = project(np.full(cfg.d, 10.0), cfg, budget=1.0)
    assert np.all(np.abs(e) <= cfg.box + 1e-12)
    assert np.linalg.norm(e) <= 1.0 + 1e-12


@pytest.mark.parametrize("mode", ["sampled", "mean"])
def test_exact_success_matches_monte_carlo(mode: str) -> None:
    cfg = ToyConfig(d=5, r=2)
    backend = ToyBackend(cfg)
    policy = PolicyFamily(cfg).sample(1, seed=12)[0]
    rng = np.random.default_rng(1)
    designs = np.vstack([np.zeros(cfg.d), rng.uniform(-0.6, 0.6, size=(4, cfg.d))])
    settings = EvalSettings(action_mode=mode, success_mode="once")
    m = 100_000
    mc = run_designs(backend, policy, designs, m, base_seed=4, settings=settings).mean(axis=1)
    exact = exact_success(policy, designs, cfg, mode)
    se = np.sqrt(np.maximum(exact * (1 - exact), 1e-4) / m)
    assert np.all(np.abs(mc - exact) < 5 * se)
