"""Train one PPO policy on a base simulator task."""

import argparse
import json
import signal
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic
from types import FrameType

import yaml

from funnel.training.environments import make_vec_env
from funnel.training.ppo import PPOConfig, train
from funnel.training.registry import SPIKE_CHECKPOINTS, SPIKE_RESULTS, registered_run


def _handle_termination(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt(f"Received signal {signum}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, choices=("maniskill", "robosuite"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", type=Path, default=SPIKE_RESULTS, help="parent output directory")
    parser.add_argument("--checkpoint-root", type=Path, default=SPIKE_CHECKPOINTS)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--stop-success", type=float)
    parser.add_argument("--task-factory", help="optional robosuite factory as module:function")
    parser.add_argument("--launched-by", default="CX")
    args = parser.parse_args()
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")
    if args.stop_success is not None and not 0 < args.stop_success <= 1:
        parser.error("--stop-success must be between 0 and 1")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    task = config["task"][args.sim]
    if args.sim == "robosuite" and task == "PegInsertionSide" and not args.task_factory:
        parser.error("Robosuite has no built-in single-arm T1 task. Supply --task-factory.")
    if args.task_factory and args.sim != "robosuite":
        parser.error("--task-factory is for robosuite")
    settings = PPOConfig(**config["ppo"])
    settings = replace(
        settings,
        num_envs=args.num_envs if args.num_envs is not None else settings.num_envs,
        total_steps=args.total_steps if args.total_steps is not None else settings.total_steps,
    )
    signal.signal(signal.SIGTERM, _handle_termination)
    with registered_run(
        task="t1",
        method=f"ppo-{args.sim}",
        config_path=args.config,
        seeds=[args.seed],
        output_root=args.out,
        launched_by=args.launched_by,
        notes=f"{task}; {args.backend}; {settings.num_envs} environments; default design",
    ) as run:
        print(f"{run.run_id} {run.output}", flush=True)
        resolved = {**vars(args), "task": task, "ppo": asdict(settings)}
        (run.output / "config.json").write_text(
            json.dumps(resolved, indent=2, default=str) + "\n", encoding="utf-8"
        )
        started = monotonic()
        env = make_vec_env(
            args.sim,
            task,
            settings.num_envs,
            args.seed,
            backend=args.backend,
            task_factory=args.task_factory,
        )
        try:
            summary = train(
                env,
                settings,
                seed=args.seed,
                device=args.device,
                output=run.output,
                checkpoints=args.checkpoint_root / run.run_id,
                started_at=started,
                max_seconds=args.max_seconds,
                stop_success=args.stop_success,
            )
        finally:
            env.close()
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
