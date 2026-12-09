"""Append run rows to experiments/registry.csv for harness, toy and optimizer runs.

The run-ID prefix follows the author (`cc-`, `cx-` or `r-`). Rows are appended under an
exclusive `flock`, one row per status change (running, then done/failed/killed). This writer
duplicates part of funnel.training.registry; review finding 4 asks to merge the two later.
"""

from __future__ import annotations

import csv
import fcntl
import re
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / "experiments" / "registry.csv"
FIELDS = (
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
PREFIX = {"CC": "cc", "CX": "cx", "R": "r"}


def git_revision(root: Path = REPO_ROOT) -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True)
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return rev.strip() + ("+dirty" if dirty.strip() else "")


def _rel(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


def _append(registry: Path, row: dict[str, str]) -> None:
    with registry.open("a", newline="", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        csv.DictWriter(log, FIELDS, lineterminator="\n").writerow(row)


@dataclass
class RegisteredRun:
    run_id: str
    output: Path
    row: dict[str, str]
    registry: Path
    notes: list[str] = field(default_factory=list)

    def finish(self, status: str, note: str = "") -> None:
        if status not in {"done", "failed", "killed"}:
            raise ValueError(f"Unknown final status {status!r}.")
        notes = " | ".join(x for x in (self.row["notes"], *self.notes, note) if x)
        _append(self.registry, dict(self.row, status=status, notes=notes))


def start_run(
    *,
    task: str,
    method: str,
    config_path: Path,
    seeds: Sequence[int],
    output_root: Path,
    written_by: str,
    launched_by: str,
    notes: str = "",
    registry: Path = REGISTRY,
    today: date | None = None,
) -> RegisteredRun:
    """Allocate `<prefix>-YYYYMMDD-<slug>-NNN` under a lock and append the `running` row."""
    if written_by not in PREFIX or launched_by not in PREFIX:
        raise ValueError("written_by and launched_by must be one of CC, CX, R.")
    slug = re.sub(r"[^a-z0-9]+", "-", method.lower()).strip("-")
    if not slug:
        raise ValueError("The method needs an alphanumeric name.")
    today = today or date.today()
    prefix = f"{PREFIX[written_by]}-{today:%Y%m%d}-{slug}-"
    revision = git_revision()
    with registry.open("a+", newline="", encoding="utf-8") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        log.seek(0)
        reader = csv.DictReader(log)
        if reader.fieldnames is not None and tuple(reader.fieldnames) != FIELDS:
            raise ValueError(f"Unexpected registry columns in {registry}.")
        used = [
            int(r["run_id"][len(prefix) :])
            for r in reader
            if r["run_id"].startswith(prefix) and r["run_id"][len(prefix) :].isdigit()
        ]
        run_id = f"{prefix}{max(used, default=0) + 1:03}"
        output = output_root.resolve() / run_id
        row = {
            "run_id": run_id,
            "date": today.isoformat(),
            "task": task,
            "method": method,
            "config_path": _rel(config_path),
            "git_hash": revision,
            "seeds": ";".join(map(str, seeds)),
            "written_by": written_by,
            "launched_by": launched_by,
            "status": "running",
            "output_path": _rel(output),
            "notes": notes,
        }
        writer = csv.DictWriter(log, FIELDS, lineterminator="\n")
        if reader.fieldnames is None:
            writer.writeheader()
        writer.writerow(row)
    output.mkdir(parents=True, exist_ok=False)
    return RegisteredRun(run_id, output, row, registry)


@contextmanager
def registered(**kwargs) -> Iterator[RegisteredRun]:
    """`done` on success, `failed` on errors, `killed` on interrupts."""
    run = start_run(**kwargs)
    try:
        yield run
    except (KeyboardInterrupt, SystemExit) as exc:
        run.finish("killed", f"{type(exc).__name__}: {exc}")
        raise
    except BaseException as exc:
        run.finish("failed", f"{type(exc).__name__}: {exc}"[:300])
        raise
    else:
        run.finish("done")
