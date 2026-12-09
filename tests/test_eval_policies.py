"""The harness refuses the sealed test split; the dev-only loader never reads policies.csv."""

import builtins
import hashlib
from pathlib import Path

import pytest

import funnel.eval.policies as pol


def test_registered_loader_refuses_the_test_split(monkeypatch) -> None:
    opened: list[str] = []
    real_open = builtins.open
    monkeypatch.setattr(
        builtins, "open", lambda f, *a, **k: opened.append(str(f)) or real_open(f, *a, **k)
    )
    with pytest.raises(ValueError, match="sealed"):
        pol.registered_policy_records("t1", "test")
    assert not any("policies.csv" in f or "splits" in f for f in opened)


def test_registered_loader_on_empty_splits_reads_nothing() -> None:
    assert pol.registered_policy_records("t1", "design") == []
    assert pol.registered_policy_records("t1", "validation") == []


def _fake_checkpoint(root: Path) -> Path:
    path = root / "spike" / "cc" / "run" / "ckpt.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    path.with_name(path.name + ".sha256").write_text(f"{digest}  ckpt.pt\n")
    return path


def test_dev_loader_never_touches_policies_csv(monkeypatch, tmp_path) -> None:
    ckpt = _fake_checkpoint(tmp_path)
    monkeypatch.setattr(pol, "DEV_ROOT", tmp_path / "spike")
    monkeypatch.setattr(pol, "REPO_ROOT", tmp_path)
    trap = tmp_path / "policies.csv"
    monkeypatch.setattr(pol, "POLICIES_CSV", trap)
    seen: list[str] = []
    real_open, real_path_open = builtins.open, Path.open
    monkeypatch.setattr(
        builtins, "open", lambda f, *a, **k: seen.append(str(f)) or real_open(f, *a, **k)
    )
    monkeypatch.setattr(
        Path, "open", lambda self, *a, **k: seen.append(str(self)) or real_path_open(self, *a, **k)
    )
    policy = pol.load_dev_checkpoint(ckpt, "ref-ppo", builder=lambda p, f, d: (None, None))
    assert policy.dev_only and policy.policy_id.startswith("dev:")
    assert not any("policies.csv" in s for s in seen)


def test_dev_loader_refuses_paths_outside_the_spike_area(monkeypatch, tmp_path) -> None:
    ckpt = _fake_checkpoint(tmp_path)
    monkeypatch.setattr(pol, "DEV_ROOT", tmp_path / "elsewhere")
    with pytest.raises(PermissionError):
        pol.load_dev_checkpoint(ckpt, "ref-ppo", builder=lambda p, f, d: (None, None))


def test_dev_loader_checks_the_hash(monkeypatch, tmp_path) -> None:
    ckpt = _fake_checkpoint(tmp_path)
    ckpt.write_bytes(b"tampered")
    monkeypatch.setattr(pol, "DEV_ROOT", tmp_path / "spike")
    with pytest.raises(ValueError, match="SHA-256"):
        pol.load_dev_checkpoint(ckpt, "ref-ppo", builder=lambda p, f, d: (None, None))
