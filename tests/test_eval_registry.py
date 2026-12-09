"""The harness registry writer: cc- IDs, author arguments, one row per status change."""

import csv
from datetime import date

import pytest

from funnel.eval.registry import FIELDS, registered, start_run


def _rows(path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def test_ids_prefix_and_lifecycle(tmp_path) -> None:
    reg = tmp_path / "registry.csv"
    reg.write_text(",".join(FIELDS) + "\n")
    kw = dict(task="toy", method="toy check", config_path=tmp_path / "c.yaml", seeds=[1, 2],
              output_root=tmp_path, registry=reg, today=date(2026, 12, 9))  # fmt: skip
    with registered(written_by="CC", launched_by="CC", **kw) as run:
        assert run.run_id == "cc-20261209-toy-check-001"
    run2 = start_run(written_by="CX", launched_by="R", **kw)
    run3 = start_run(written_by="CC", launched_by="R", **kw)
    assert run2.run_id == "cx-20261209-toy-check-001"
    assert run3.run_id == "cc-20261209-toy-check-002"
    run3.finish("killed", "test")
    rows = _rows(reg)
    assert [r["status"] for r in rows] == ["running", "done", "running", "running", "killed"]
    assert rows[2]["written_by"] == "CX" and rows[2]["launched_by"] == "R"
    assert rows[0]["seeds"] == "1;2"


def test_failure_is_recorded(tmp_path) -> None:
    reg = tmp_path / "registry.csv"
    with pytest.raises(RuntimeError):
        with registered(
            task="toy",
            method="x",
            config_path=tmp_path,
            seeds=[],
            output_root=tmp_path,
            written_by="CC",
            launched_by="CC",
            registry=reg,
        ):
            raise RuntimeError("boom")
    assert [r["status"] for r in _rows(reg)] == ["running", "failed"]


def test_unknown_author_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError):
        start_run(task="t", method="m", config_path=tmp_path, seeds=[], output_root=tmp_path,
                  written_by="X", launched_by="CC", registry=tmp_path / "r.csv")  # fmt: skip
