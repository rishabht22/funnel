"""Evaluate a policy population at several designs and record the run (PLAN §10.7)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from funnel.eval.harness import EpisodeCounter, EvalSettings, run_designs_both
from funnel.eval.interfaces import Array, Backend, Policy
from funnel.eval.registry import REPO_ROOT, registered
from funnel.eval.stats import paired_bootstrap, wilson

EVAL_RESULTS = REPO_ROOT / "results" / "eval"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "eval" / "default.yaml"


def load_settings(path: Path = DEFAULT_CONFIG) -> EvalSettings:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return EvalSettings(**cfg.get("settings", {}))


def evaluate_population(
    backend: Backend,
    policies: Sequence[Policy],
    designs: Mapping[str, Array],
    settings: EvalSettings,
    base_seed: int,
    *,
    episodes: int | None = None,
    baseline: str | None = None,
    n_boot: int = 10_000,
    boot_seed: int = 0,
) -> dict:
    """Every policy is run at every design on the same episode ids 0..m-1 (paired seeds)."""
    m = episodes or settings.episodes
    names = list(designs)
    matrix = np.array([np.asarray(designs[k], dtype=float) for k in names])
    counter = EpisodeCounter()
    per_policy, rates = [], np.zeros((len(policies), len(names)))
    for i, policy in enumerate(policies):
        once, at_end = run_designs_both(backend, policy, matrix, m, base_seed, settings, counter)
        wins, other = (once, at_end) if settings.success_mode == "once" else (at_end, once)
        rows = {}
        for j, name in enumerate(names):
            ci = wilson(int(wins[j].sum()), m)
            ci_other = wilson(int(other[j].sum()), m)
            rates[i, j] = ci.estimate
            rows[name] = {
                "successes": int(wins[j].sum()),
                "episodes": m,
                "rate": ci.estimate,
                "wilson95": [ci.low, ci.high],
                "outcomes": wins[j].astype(int).tolist(),
                "other_mode": {
                    "mode": "at_end" if settings.success_mode == "once" else "once",
                    "rate": ci_other.estimate,
                    "wilson95": [ci_other.low, ci_other.high],
                    "outcomes": other[j].astype(int).tolist(),
                },
            }
        per_policy.append(
            {
                "policy_id": policy.policy_id,
                "dev_only": bool(getattr(policy, "dev_only", False)),
                "designs": rows,
            }
        )
    summary: dict = {
        "backend": backend.name,
        "base_seed": base_seed,
        "settings": asdict(settings),
        "episode_ids": [0, m - 1],
        "designs": {k: np.asarray(v, dtype=float).tolist() for k, v in designs.items()},
        "episodes_used": counter.episodes,
        "dev_only": any(p["dev_only"] for p in per_policy),
        "policies": per_policy,
    }
    if baseline is not None:
        b = names.index(baseline)
        summary["population"] = {}
        for j, name in enumerate(names):
            if j == b:
                continue
            comp = paired_bootstrap(rates[:, b], rates[:, j], n_boot=n_boot, seed=boot_seed)
            summary["population"][name] = {
                "vs": baseline,
                "n_policies": comp.n_policies,
                **{k: [v.estimate, v.low, v.high] for k, v in comp.metrics.items()},
            }
    return summary


def evaluate_and_register(
    backend: Backend,
    policies: Sequence[Policy],
    designs: Mapping[str, Array],
    settings: EvalSettings,
    base_seed: int,
    *,
    task: str,
    method: str,
    config_path: Path,
    written_by: str,
    launched_by: str,
    notes: str = "",
    output_root: Path = EVAL_RESULTS,
    registry: Path | None = None,
    **kwargs,
) -> tuple[str, dict]:
    """Register the run, evaluate, write summary.json (per-episode outcomes included)."""
    dev = any(getattr(p, "dev_only", False) for p in policies)
    tag = "DEV-ONLY (spike checkpoints; never counts)" if dev else ""
    extra = {} if registry is None else {"registry": registry}
    with registered(
        task=task,
        method=method,
        config_path=config_path,
        seeds=[base_seed],
        output_root=output_root,
        written_by=written_by,
        launched_by=launched_by,
        notes="; ".join(x for x in (notes, tag) if x),
        **extra,
    ) as run:
        summary = evaluate_population(backend, policies, designs, settings, base_seed, **kwargs)
        summary["run_id"] = run.run_id
        (run.output / "summary.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
        run.notes.append(f"episodes_used={summary['episodes_used']}")
    return run.run_id, summary
