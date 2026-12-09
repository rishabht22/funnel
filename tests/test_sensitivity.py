"""Sensitivity-matrix tools on hand-built matrices with known answers."""

import numpy as np
import pytest

from funnel.analysis.sensitivity import choose_rank, conflict_score, pairwise_cosine, svd_energy


def test_identical_rows_have_cosine_one() -> None:
    G = np.tile([0.3, -1.2, 2.0, 0.5], (5, 1))
    res = pairwise_cosine(G)
    np.testing.assert_allclose(res.matrix, np.ones((5, 5)), atol=1e-12)
    assert res.mean_off_diagonal == pytest.approx(1.0)


def test_cosine_of_orthogonal_and_opposite_rows() -> None:
    G = np.array([[1.0, 0.0], [0.0, 2.0], [-3.0, 0.0]])
    res = pairwise_cosine(G)
    assert res.matrix[0, 1] == pytest.approx(0.0)
    assert res.matrix[0, 2] == pytest.approx(-1.0)
    assert res.mean_off_diagonal == pytest.approx((0.0 - 1.0 + 0.0) / 3)


def test_zero_row_gives_nan_entries_and_is_skipped_in_the_mean() -> None:
    res = pairwise_cosine(np.array([[1.0, 0.0], [2.0, 0.0], [0.0, 0.0]]))
    assert np.isnan(res.matrix[2, 0])
    assert res.mean_off_diagonal == pytest.approx(1.0)


@pytest.mark.parametrize("r", [1, 2, 3])
def test_rank_r_construction_has_full_energy_at_r(r: int) -> None:
    rng = np.random.default_rng(r)
    G = rng.normal(size=(12, r)) @ rng.normal(size=(r, 6))
    energy = svd_energy(G).energy
    assert energy[r - 1] == pytest.approx(1.0, abs=1e-12)
    if r > 1:
        assert energy[r - 2] < 1.0 - 1e-6
    assert choose_rank(G, 0.999999) == r


def test_choose_rank_threshold() -> None:
    G = np.diag([3.0, 2.0, 1.0])  # energies 9/14, 13/14, 1
    assert choose_rank(G, 0.6) == 1
    assert choose_rank(G, 0.9) == 2
    assert choose_rank(G, 13 / 14) == 2
    assert choose_rank(G, 0.95) == 3
    with pytest.raises(ValueError):
        choose_rank(G, 0.0)


def test_two_opposite_rows_conflict() -> None:
    g = np.array([1.0, 2.0, 0.0])
    res = conflict_score(np.vstack([g, -g]))
    assert res.kappa == pytest.approx(-np.linalg.norm(g))
    assert res.kappa < 0
    assert res.case == "conflict"


def test_shared_positive_direction_gives_known_kappa() -> None:
    # conv{(1, 1), (1, -1)} has min-norm point (1, 0): kappa = 1 along e1.
    G = np.array([[1.0, 1.0], [1.0, -1.0]])
    res = conflict_score(G)
    assert res.kappa == pytest.approx(1.0, abs=1e-7)
    np.testing.assert_allclose(res.direction, [1.0, 0.0], atol=1e-6)
    assert res.case == "common_ascent"


def test_basis_restriction_changes_kappa() -> None:
    G = np.array([[1.0, 1.0], [1.0, -1.0]])
    assert conflict_score(G, basis=np.array([[1.0], [0.0]])).kappa == pytest.approx(1.0)
    restricted = conflict_score(G, basis=np.array([[0.0], [1.0]]))
    assert restricted.kappa == pytest.approx(-1.0)
    np.testing.assert_allclose(np.abs(restricted.direction), [0.0, 1.0])


def test_three_unit_vectors_at_120_degrees() -> None:
    angles = np.deg2rad([90.0, 210.0, 330.0])
    G = np.column_stack([np.cos(angles), np.sin(angles)])
    res = conflict_score(G)
    assert res.kappa == pytest.approx(-0.5, abs=1e-9)  # minus the inradius of the triangle


def test_opposite_rows_with_full_space_basis_give_zero() -> None:
    G = np.array([[1.0, 0.0], [-1.0, 0.0]])
    res = conflict_score(G, basis=np.eye(2))
    assert res.kappa == pytest.approx(0.0, abs=1e-12)
    assert res.case == "orthogonal"


def test_scaling_and_direction_consistency() -> None:
    G = np.array([[2.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.5, 1.0, 2.0]])
    a, b = conflict_score(G), conflict_score(3.0 * G)
    assert b.kappa == pytest.approx(3.0 * a.kappa, rel=1e-6)
    assert np.linalg.norm(a.direction) == pytest.approx(1.0)
    assert (G @ a.direction).min() == pytest.approx(a.kappa)


@pytest.mark.parametrize("seed", range(8))
def test_matches_brute_force_in_two_dimensions(seed: int) -> None:
    rng = np.random.default_rng(seed)
    G = rng.normal(size=(int(rng.integers(2, 7)), 2)) + rng.normal(size=2) * rng.uniform(0, 2)

    def worst(theta: np.ndarray) -> np.ndarray:
        return (G @ np.vstack([np.cos(theta), np.sin(theta)])).min(axis=0)

    coarse = np.linspace(0, 2 * np.pi, 100_001)
    best = coarse[np.argmax(worst(coarse))]
    step = coarse[1] - coarse[0]
    brute = worst(np.linspace(best - 2 * step, best + 2 * step, 100_001)).max()
    res = conflict_score(G, basis=np.eye(2))
    assert res.kappa == pytest.approx(brute, abs=1e-8)
    assert res.kappa >= brute - 1e-10


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        pairwise_cosine(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        svd_energy(np.zeros((3, 3)))
    with pytest.raises(ValueError):
        conflict_score(np.array([[np.nan, 1.0]]))
