"""Load frozen policies for evaluation.

- Registered policies: IDs come only from funnel.splits.load_split (the test split is sealed),
  then from experiments/policies.csv, with a SHA-256 check of every checkpoint.
- DEV-ONLY policies: spike checkpoints under checkpoints/spike/. This loader never reads
  experiments/policies.csv, and anything it loads is marked dev_only. Its numbers never count.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from funnel.eval.seeds import PairedNoise
from funnel.splits import load_split

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICIES_CSV = REPO_ROOT / "experiments" / "policies.csv"
DEV_ROOT = REPO_ROOT / "checkpoints" / "spike"
DevFormat = Literal["cx-ppo", "ref-ppo"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class PolicyRecord:
    policy_id: str
    task: str
    algorithm: str
    checkpoint_path: str
    sha256: str
    split: str


def registered_policy_records(
    task: str, split: str, policies_csv: Path | None = None
) -> list[PolicyRecord]:
    """Rows of experiments/policies.csv for a development split (design or validation)."""
    ids = load_split(task, split)  # raises for "test" before any file is opened
    if not ids:
        return []
    with (policies_csv or POLICIES_CSV).open(encoding="utf-8", newline="") as fh:
        rows = {r["policy_id"]: r for r in csv.DictReader(fh)}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise KeyError(f"Policies {missing} are in the {split} split but not in policies.csv.")
    records = []
    for i in ids:
        r = rows[i]
        if r["split"] != split or r["task"] != task:
            raise ValueError(f"Policy {i} is registered as {r['task']}/{r['split']}.")
        records.append(
            PolicyRecord(i, r["task"], r["algorithm"], r["checkpoint_path"], r["sha256"], split)
        )
    return records


@dataclass
class GaussianPolicy:
    """A frozen Gaussian policy (PPO/SAC style): mean network plus log-std."""

    policy_id: str
    mean_fn: Callable[[Any], Any]
    log_std: Any
    dev_only: bool = False
    kind: str = "gaussian"

    def act(self, obs: Any, rng: PairedNoise, *, deterministic: bool) -> np.ndarray:
        import torch

        with torch.no_grad():
            x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.log_std.device)
            mean = self.mean_fn(x)
            if not deterministic:
                noise = torch.as_tensor(rng.normal("action", mean.shape[1]), device=mean.device)
                mean = mean + self.log_std.exp() * noise.to(mean.dtype)
            return mean.clamp(-1.0, 1.0).cpu().numpy()


def _check_sidecar(path: Path) -> str:
    digest = sha256_file(path)
    for sidecar in (path.with_suffix(".sha256"), path.with_name(path.name + ".sha256")):
        if sidecar.exists():
            expected = sidecar.read_text(encoding="ascii").split()[0]
            if expected != digest:
                raise ValueError(f"SHA-256 mismatch for {path}.")
            return digest
    raise FileNotFoundError(f"No SHA-256 sidecar for {path}.")


def _torch_builder(path: Path, fmt: DevFormat, device: str) -> tuple[Callable, Any]:
    import torch
    from torch import nn

    blob = torch.load(path, map_location=device, weights_only=True)
    if fmt == "cx-ppo":
        from funnel.training.ppo import ActorCritic

        sd = blob["model"]
        hidden, obs = sd["actor.0.weight"].shape
        model = ActorCritic(obs, sd["log_std"].shape[0], hidden).to(device)
        model.load_state_dict(sd)
        model.eval()
        return model.actor, model.log_std.detach()
    if fmt == "ref-ppo":
        sd = blob
        obs, act = sd["actor_mean.0.weight"].shape[1], sd["actor_mean.6.weight"].shape[0]
        actor = nn.Sequential(
            nn.Linear(obs, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, act),
        ).to(device)  # fmt: skip
        actor.load_state_dict({k[len("actor_mean.") :]: v for k, v in sd.items()
                               if k.startswith("actor_mean.")})  # fmt: skip
        actor.eval()
        return actor, sd["actor_logstd"].reshape(-1).detach()
    raise ValueError(f"Unknown dev checkpoint format {fmt!r}.")


def load_dev_checkpoint(
    path: Path,
    fmt: DevFormat,
    *,
    device: str = "cpu",
    builder: Callable[[Path, DevFormat, str], tuple[Callable, Any]] | None = None,
) -> GaussianPolicy:
    """DEV-ONLY: load a spike checkpoint (never a registered policy). Results are dev-only."""
    path = Path(path).resolve()
    if not path.is_relative_to(DEV_ROOT.resolve()):
        raise PermissionError(f"Dev-only loading is limited to {DEV_ROOT}.")
    _check_sidecar(path)
    mean_fn, log_std = (builder or _torch_builder)(path, fmt, device)
    rel = path.relative_to(REPO_ROOT)
    return GaussianPolicy(f"dev:{rel}", mean_fn, log_std, dev_only=True)


@dataclass(frozen=True)
class ZeroActionPolicy:
    action_dim: int
    policy_id: str = "zero-action"
    dev_only: bool = False

    def act(self, obs: Any, rng: PairedNoise, *, deterministic: bool) -> np.ndarray:
        return np.zeros((len(rng), self.action_dim), dtype=np.float32)


@dataclass(frozen=True)
class UniformRandomPolicy:
    action_dim: int
    policy_id: str = "uniform-random"
    dev_only: bool = False

    def act(self, obs: Any, rng: PairedNoise, *, deterministic: bool) -> np.ndarray:
        return rng.uniform("random_action", self.action_dim, -1.0, 1.0).astype(np.float32)
