"""Load policy IDs for environment design and validation."""

from pathlib import Path

import yaml

_SPLITS_DIR = Path(__file__).resolve().parents[1] / "configs" / "splits"


def load_split(task: str, name: str) -> list[str]:
    """Return the policy IDs for a development split."""
    if name == "test":
        raise ValueError("The test split is sealed. Use scripts/eval/final_eval.py --unseal.")
    if name not in {"design", "validation"}:
        raise ValueError(f"Unknown policy split {name!r}.")
    return _read_split_ids(task, name)


def _read_split_ids(task: str, name: str) -> list[str]:
    if not task or Path(task).name != task:
        raise ValueError(f"Invalid task ID {task!r}.")

    path = _SPLITS_DIR / f"{task}.yaml"
    with path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict) or name not in config:
        raise ValueError(f"Missing {name!r} split in {path.name}.")
    ids = config[name]
    if not isinstance(ids, list) or any(not isinstance(policy_id, str) for policy_id in ids):
        raise ValueError(f"The {name!r} split in {path.name} must be a list of policy IDs.")
    return ids
