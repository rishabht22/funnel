"""Time full-length uniform-random episodes on a base peg insertion task."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from funnel.training.environments import make_vec_env
from funnel.training.registry import SPIKE_RESULTS, registered_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", choices=("maniskill", "robosuite"), required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-factory", help="robosuite task factory as module:function")
    parser.add_argument("--out", type=Path, default=SPIKE_RESULTS)
    parser.add_argument("--launched-by", default="CX")
    args = parser.parse_args()
    if args.num_envs < 1 or args.episodes < 1 or args.episodes % args.num_envs:
        parser.error("episodes must be a positive multiple of num-envs")
    if args.sim == "robosuite" and not args.task_factory:
        parser.error("robosuite has no built-in single-arm T1 task. Supply --task-factory.")
    task = "PegInsertionSide-v1" if args.sim == "maniskill" else "PegInsertionSide"
    launch = monotonic()
    with registered_run(
        task="t1",
        method=f"random-{args.sim}",
        config_path=Path(__file__),
        seeds=[args.seed],
        output_root=args.out,
        launched_by=args.launched_by,
        notes=f"{task}; {args.backend}; {args.num_envs} environments; default design",
    ) as run:
        print(f"{run.run_id} {run.output}", flush=True)
        (run.output / "config.json").write_text(
            json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8"
        )
        env = make_vec_env(
            args.sim,
            task,
            args.num_envs,
            args.seed,
            backend=args.backend,
            episode_steps=100,
            task_factory=args.task_factory,
            full_length=True,
        )
        try:
            env.reset(args.seed)
            rng = np.random.default_rng(args.seed)
            action_shape = (args.num_envs, *env.action_space.shape)
            episodes = steps = successes = 0
            episode_success = np.zeros(args.num_envs, dtype=bool)
            start = monotonic()
            while episodes < args.episodes:
                actions = rng.uniform(-1, 1, action_shape).astype(np.float32)
                result = env.step(actions)
                steps += args.num_envs
                ended = result.terminated | result.truncated
                episode_success |= result.success
                episodes += int(ended.sum())
                successes += int(episode_success[ended].sum())
                episode_success[ended] = False
            elapsed = monotonic() - start
            if episodes != args.episodes or steps != episodes * 100:
                raise RuntimeError("The benchmark did not run the requested full-length episodes.")
        finally:
            env.close()
        summary = {
            "backend": args.backend,
            "num_envs": args.num_envs,
            "episodes": episodes,
            "successes": successes,
            "env_steps": steps,
            "rollout_wall_seconds": elapsed,
            "total_wall_seconds": monotonic() - launch,
            "env_steps_per_second": steps / elapsed,
        }
        (run.output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
