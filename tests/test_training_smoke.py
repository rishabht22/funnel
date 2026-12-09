"""Exercise one PPO update and reload a hashed checkpoint on each simulator."""

import hashlib
from pathlib import Path
from time import monotonic

import pytest


@pytest.mark.parametrize(
    ("sim", "package", "task"),
    [("maniskill", "mani_skill", "PegInsertionSide-v1"), ("robosuite", "robosuite", "Lift")],
)
def test_training_smoke(sim: str, package: str, task: str, tmp_path: Path) -> None:
    pytest.importorskip(package)
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from funnel.training.environments import make_vec_env
    from funnel.training.ppo import ActorCritic, PPOConfig, train
    from funnel.training.registry import registered_run

    cfg = PPOConfig(
        total_steps=8,
        num_envs=1,
        rollout_steps=8,
        minibatch_size=4,
        update_epochs=1,
        hidden_size=16,
        checkpoint_interval=8,
    )
    with registered_run(
        task="smoke",
        method=f"smoke-{sim}",
        config_path=Path(__file__),
        seeds=[7],
        output_root=tmp_path,
        registry=tmp_path / "registry.csv",
    ) as run:
        env = make_vec_env(sim, task, 1, 7, episode_steps=4)
        try:
            result = train(
                env,
                cfg,
                seed=7,
                device="cpu",
                output=run.output,
                checkpoints=run.output / "ckpts",
                started_at=monotonic(),
            )
            checkpoint = Path(result["checkpoint"])
            expected = checkpoint.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == expected
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
            restored = ActorCritic(
                env.observation_shape[0], env.action_space.shape[0], cfg.hidden_size
            )
            restored.load_state_dict(weights["model"])
            assert result["env_steps"] == weights["env_steps"] == 8
            assert result["episodes"] == 2
        finally:
            env.close()

    registry = (tmp_path / "registry.csv").read_text(encoding="utf-8")
    assert ",running," in registry
    assert ",done," in registry
