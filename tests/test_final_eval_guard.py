"""Check that only an accepted unseal decision authorizes final evaluation."""

import subprocess
import sys
from pathlib import Path

import pytest

from funnel.splits import load_split

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "eval" / "final_eval.py"
_UNSEAL_HEADING = "### D-999 — Unseal test set for final evaluation"


def _run_guard(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_with_decisions(tmp_path: Path, text: str) -> subprocess.CompletedProcess[str]:
    decisions = tmp_path / "DECISIONS.md"
    decisions.write_text(text, encoding="utf-8")
    return _run_guard("--unseal", "--decisions-file", str(decisions))


def test_final_eval_requires_unseal_flag() -> None:
    result = _run_guard()
    assert result.returncode == 1
    assert "requires --unseal" in result.stderr


def test_current_decisions_keep_test_set_sealed() -> None:
    result = _run_guard("--unseal")
    assert result.returncode == 1
    assert "No Accepted 'Unseal test set' decision" in result.stderr


@pytest.mark.parametrize("status", ["Proposed", "Superseded by D-008", "Accepted pending"])
def test_unseal_requires_exact_accepted_status(tmp_path: Path, status: str) -> None:
    result = _run_with_decisions(tmp_path, f"{_UNSEAL_HEADING}\n- Status: {status}\n")
    assert result.returncode == 1
    assert "No Accepted 'Unseal test set' decision" in result.stderr


@pytest.mark.parametrize("status_line", ["- Status: Accepted", "- **Status:** **Accepted**"])
def test_accepted_unseal_passes_guard(tmp_path: Path, status_line: str) -> None:
    heading = _UNSEAL_HEADING.replace("Unseal test set", "UNSEAL TEST SET")
    result = _run_with_decisions(tmp_path, f"{heading}\n{status_line}\n")
    assert result.returncode == 2
    assert "Test set unsealed by D-999" in result.stdout
    assert "evaluation harness not implemented yet (T-004)" in result.stderr


def test_unseal_mention_in_accepted_decision_body_is_refused(tmp_path: Path) -> None:
    text = '### D-998 — Sealed test set\n- Status: Accepted\n- Decision: "Unseal test set" later.\n'
    result = _run_with_decisions(tmp_path, text)
    assert result.returncode == 1
    assert "No Accepted 'Unseal test set' decision" in result.stderr


def test_unseal_heading_cannot_take_status_from_another_decision(tmp_path: Path) -> None:
    text = f"{_UNSEAL_HEADING}\n\n### D-998 — Unrelated decision\n- Status: Accepted\n"
    result = _run_with_decisions(tmp_path, text)
    assert result.returncode == 1
    assert "No Accepted 'Unseal test set' decision" in result.stderr


def test_heading_inside_fenced_example_is_refused(tmp_path: Path) -> None:
    text = f"```markdown\n{_UNSEAL_HEADING}\n- Status: Accepted\n```\n"
    result = _run_with_decisions(tmp_path, text)
    assert result.returncode == 1
    assert "No Accepted 'Unseal test set' decision" in result.stderr


@pytest.mark.parametrize("name", ["design", "validation"])
def test_development_split_loads_template(name: str) -> None:
    assert load_split("t1", name) == []


def test_load_split_refuses_test_before_opening_config() -> None:
    with pytest.raises(ValueError, match="test split is sealed"):
        load_split("missing-task", "test")
