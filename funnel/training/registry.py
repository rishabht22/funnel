"""Append experiment lifecycle records before and after each run."""

import csv
import fcntl
import re
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / "experiments" / "registry.csv"
SPIKE_RESULTS = REPO_ROOT / "results" / "spike" / "cx"
SPIKE_CHECKPOINTS = REPO_ROOT / "checkpoints" / "spike" / "cx"

_FIELDS = (
    "run_id",
    "date",
    "task",
    "method",
    "config_path",
    "git_hash",
    "seeds",
    "written_by",
    "launched_by",
    "status",
    "output_path",
    "notes",
)


@dataclass(frozen=True)
class Run:
    run_id: str
    output: Path


def _git_revision() -> str:
    revision = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    return revision.decode().strip() + ("+dirty" if dirty else "")


def _record_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


@contextmanager
def registered_run(
    *,
    task: str,
    method: str,
    config_path: Path,
    seeds: Sequence[int],
    output_root: Path = SPIKE_RESULTS,
    registry: Path = REGISTRY,
    launched_by: str = "CX",
    notes: str = "",
) -> Iterator[Run]:
    """Allocate a unique run directory and append its lifecycle rows."""
    slug = re.sub(r"[^a-z0-9]+", "-", method.lower()).strip("-")
    if not slug:
        raise ValueError("The run method needs an alphanumeric name.")
    today = date.today()
    prefix = f"cx-{today:%Y%m%d}-{slug}-"
    revision = _git_revision()
    output_root = output_root.resolve()

    with registry.open("a+", newline="", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        reader = csv.DictReader(log)
        indices = [
            int(row["run_id"].removeprefix(prefix))
            for row in reader
            if row["run_id"].startswith(prefix) and row["run_id"][len(prefix) :].isdigit()
        ]
        run_id = f"{prefix}{max(indices, default=0) + 1:03}"
        output = output_root / run_id
        writer = csv.DictWriter(log, _FIELDS, lineterminator="\n")
        if reader.fieldnames is None:
            writer.writeheader()
        elif tuple(reader.fieldnames) != _FIELDS:
            raise ValueError(f"Unexpected registry columns in {registry}.")
        row = {
            "run_id": run_id,
            "date": today.isoformat(),
            "task": task,
            "method": method,
            "config_path": _record_path(config_path),
            "git_hash": revision,
            "seeds": ";".join(map(str, seeds)),
            "written_by": "CX",
            "launched_by": launched_by,
            "status": "running",
            "output_path": _record_path(output),
            "notes": notes,
        }
        writer.writerow(row)

    try:
        output.mkdir(parents=True, exist_ok=False)
        yield Run(run_id, output)
    except BaseException as exc:
        row["status"] = "killed" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        row["notes"] = f"{notes} | {type(exc).__name__}: {exc}".strip(" |")
        raise
    else:
        row["status"] = "done"
    finally:
        with registry.open("a", newline="", encoding="utf-8") as log:
            fcntl.flock(log, fcntl.LOCK_EX)
            csv.DictWriter(log, _FIELDS, lineterminator="\n").writerow(row)
