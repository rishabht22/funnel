"""DEV-ONLY harness smoke run on the ManiSkill base task (spike checkpoints; never counts).

Evaluates one spike checkpoint plus the zero-action and uniform-random policies at the default
design with paired seeds, and records the run. Run it twice with the same --base-seed to check
that per-episode outcomes repeat.

    python -m scripts.eval.dev_smoke_maniskill --gpu N --checkpoint PATH --format cx-ppo
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def isolate(gpu: int) -> None:
    """One GPU only; no renderer anywhere (must run before torch is imported)."""
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(gpu),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        VK_ICD_FILENAMES="/nonexistent.json",
        VK_DRIVER_FILES="/nonexistent.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--format", choices=("cx-ppo", "ref-ppo"), required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--base-seed", type=int, default=2026)
    parser.add_argument("--config", type=Path, default=Path("configs/eval/default.yaml"))
    parser.add_argument("--action-mode", choices=("mean", "sampled"), default=None)
    args = parser.parse_args()
    isolate(args.gpu)

    from dataclasses import replace

    import numpy as np

    from funnel.eval.evaluate import evaluate_and_register, load_settings
    from funnel.eval.maniskill_backend import ManiSkillBaseBackend
    from funnel.eval.policies import UniformRandomPolicy, ZeroActionPolicy, load_dev_checkpoint

    settings = load_settings(args.config)
    if args.action_mode is not None:
        settings = replace(settings, action_mode=args.action_mode)
    backend = ManiSkillBaseBackend()
    policies = [
        load_dev_checkpoint(args.checkpoint, args.format, device="cuda"),
        ZeroActionPolicy(8),
        UniformRandomPolicy(8),
    ]
    try:
        run_id, summary = evaluate_and_register(
            backend,
            policies,
            {"e0": np.zeros(0)},
            settings,
            args.base_seed,
            episodes=args.episodes,
            task="t1",
            method="dev-smoke-maniskill",
            config_path=args.config,
            written_by="CC",
            launched_by="CC",
            notes=f"PegInsertionSide-v1 base task; gpu; render off; {args.episodes} episodes; "
            f"{settings.action_mode} actions; checkpoint {args.checkpoint}",
        )
    finally:
        backend.close()
    for p in summary["policies"]:
        d = p["designs"]["e0"]
        print(run_id, p["policy_id"], d["successes"], d["episodes"], d["wilson95"])


if __name__ == "__main__":
    main()
