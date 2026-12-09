"""Wilson intervals and the paired bootstrap over policies."""

import numpy as np
import pytest

from funnel.eval.stats import paired_bootstrap, population_metrics, wilson, worst_decile_mean


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [  # Wilson closed form: (k + z^2/2 +- z sqrt(k(n-k)/n + z^2/4)) / (n + z^2)
        (0, 10, 0.0, 0.277533),  # upper = z^2 / (n + z^2)
        (10, 10, 0.722467, 1.0),
        (5, 10, 0.236594, 0.763406),
        (0, 256, 0.0, 0.014784),
        (128, 256, 0.439206, 0.560794),
    ],
)
def test_wilson_known_values(k: int, n: int, low: float, high: float) -> None:
    ci = wilson(k, n)
    assert ci.estimate == pytest.approx(k / n)
    assert ci.low == pytest.approx(low, abs=2e-6)
    assert ci.high == pytest.approx(high, abs=2e-6)


def test_wilson_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        wilson(3, 2)
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_population_metrics_by_hand() -> None:
    delta = np.array([0.10, 0.20, -0.10, 0.0, 0.30, -0.02, 0.05, 0.15, 0.25, 0.12, 0.08])
    m = population_metrics(delta)
    assert m["mean_delta"] == pytest.approx(delta.mean())
    assert m["fraction_improved"] == pytest.approx(8 / 11)
    assert m["negative_transfer_rate"] == pytest.approx(1 / 11)
    assert worst_decile_mean(delta) == pytest.approx((-0.10 - 0.02) / 2)  # ceil(1.1) = 2


def test_bootstrap_is_reproducible_given_a_seed() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(0.2, 0.6, 12)
    new = base + rng.normal(0.05, 0.05, 12)
    a = paired_bootstrap(base, new, n_boot=2000, seed=7)
    b = paired_bootstrap(base, new, n_boot=2000, seed=7)
    c = paired_bootstrap(base, new, n_boot=2000, seed=8)
    assert a == b
    assert a.metrics["mean_delta"] != c.metrics["mean_delta"]
    for iv in a.metrics.values():
        assert iv.low <= iv.estimate <= iv.high


def test_bootstrap_is_paired_by_policy() -> None:
    base = np.linspace(0.1, 0.9, 9)
    res = paired_bootstrap(base, base + 0.03, n_boot=500, seed=1)
    iv = res.metrics["mean_delta"]
    assert iv.low == pytest.approx(0.03) and iv.high == pytest.approx(0.03)
