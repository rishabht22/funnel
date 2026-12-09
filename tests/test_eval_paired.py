"""Paired seeds on the toy backend: identical designs match, paired differences beat unpaired."""

import numpy as np
import pytest

from funnel.eval.evaluate import evaluate_and_register, evaluate_population, load_settings
from funnel.eval.harness import EvalSettings, run_designs
from funnel.eval.maniskill_backend import ManiSkillBaseBackend
from funnel.toy.pointmass import PolicyFamily, ToyBackend, ToyConfig

SETTINGS = EvalSettings(action_mode="sampled", episodes=256)


def test_identical_designs_give_identical_outcomes() -> None:
    cfg = ToyConfig()
    backend, policy = ToyBackend(cfg), PolicyFamily(cfg).sample(1, seed=0)[0]
    e = np.full(cfg.d, 0.1)
    wins = run_designs(backend, policy, np.vstack([e, e]), 2000, 5, SETTINGS)
    assert np.array_equal(wins[0], wins[1])


def test_paired_differences_have_lower_variance_than_unpaired() -> None:
    cfg = ToyConfig()
    backend, policy = ToyBackend(cfg), PolicyFamily(cfg).sample(1, seed=1)[0]
    e0, e1 = np.zeros(cfg.d), np.full(cfg.d, 0.08)
    paired, unpaired = [], []
    for rep in range(200):
        both = run_designs(backend, policy, np.vstack([e0, e1]), 256, rep, SETTINGS).mean(axis=1)
        other = run_designs(backend, policy, e1, 256, 10_000 + rep, SETTINGS).mean()
        paired.append(both[1] - both[0])
        unpaired.append(other - both[0])
    assert np.var(paired) < 0.5 * np.var(unpaired)
    assert np.mean(paired) == pytest.approx(np.mean(unpaired), abs=0.02)


def test_population_summary_and_registration(tmp_path) -> None:
    cfg = ToyConfig()
    backend = ToyBackend(cfg)
    policies = PolicyFamily(cfg).sample(4, seed=2)
    designs = {"e0": np.zeros(cfg.d), "e1": np.full(cfg.d, 0.1)}
    registry = tmp_path / "registry.csv"
    run_id, summary = evaluate_and_register(
        backend, policies, designs, SETTINGS, 3, task="toy", method="toy-eval",
        config_path=tmp_path / "cfg.yaml", written_by="CC", launched_by="R",
        output_root=tmp_path, registry=registry, baseline="e0", n_boot=200,
    )  # fmt: skip
    assert run_id.startswith("cc-") and summary["episodes_used"] == 4 * 2 * 256
    assert (tmp_path / run_id / "summary.json").exists()
    assert len(summary["policies"][0]["designs"]["e0"]["outcomes"]) == 256
    other = summary["policies"][0]["designs"]["e0"]["other_mode"]
    assert other["mode"] == "at_end" and len(other["outcomes"]) == 256
    rows = registry.read_text().splitlines()
    assert ",CC,R,running," in rows[1] and ",CC,R,done," in rows[2]
    again = evaluate_population(backend, policies, designs, SETTINGS, 3, baseline="e0", n_boot=200)
    assert again["population"] == summary["population"]


def test_default_config_loads() -> None:
    s = load_settings()
    assert (s.success_mode, s.action_mode, s.episodes, s.final_episodes) == (
        "once", "mean", 256, 1000,
    )  # fmt: skip


def test_maniskill_backend_refuses_designs_until_t002() -> None:
    backend = ManiSkillBaseBackend()
    with pytest.raises(NotImplementedError):
        backend.run(None, np.zeros((4, 6)), np.arange(4), base_seed=0, action_mode="mean")
