"""Guard access to the sealed policy split for final evaluation."""

import argparse
import re
import sys
from pathlib import Path

_DECISIONS_FILE = Path(__file__).resolve().parents[2] / "docs" / "DECISIONS.md"
_FENCED_BLOCK = re.compile(
    r"^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[ \t]*(?:\n|\Z)|\Z)",
    re.MULTILINE | re.DOTALL,
)
_SECTION_START = re.compile(r"^ {0,3}(?=#{1,6}[ \t])", re.MULTILINE)
_UNSEAL_HEADING = re.compile(r"### D-[0-9]{3} — Unseal test set\b.*", re.IGNORECASE)
_STATUS_LINE = re.compile(r"^(?:- )?Status:[ \t]*(.*)$", re.MULTILINE)


def _require_unseal(unseal: bool, decisions_file: Path) -> str:
    if not unseal:
        raise PermissionError("The test set is sealed. Final evaluation requires --unseal.")

    decisions = _FENCED_BLOCK.sub("", decisions_file.read_text(encoding="utf-8"))
    for section in reversed(_SECTION_START.split(decisions)):
        heading, _, body = section.partition("\n")
        if _UNSEAL_HEADING.fullmatch(heading):
            statuses = _STATUS_LINE.findall(body.replace("**", ""))
            if [status.strip() for status in statuses] == ["Accepted"]:
                return heading.removeprefix("### ")

    raise PermissionError(f"No Accepted 'Unseal test set' decision in {decisions_file}.")


def load_unsealed_test_split(
    task: str, *, unseal: bool, decisions_file: Path = _DECISIONS_FILE
) -> list[str]:
    """Read test policy IDs only after the final-evaluation guard passes."""
    _require_unseal(unseal, decisions_file)

    from funnel.splits import _read_split_ids

    return _read_split_ids(task, "test")


def main() -> int:
    """Check the final-evaluation authorization and report harness availability."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unseal", action="store_true", help="request final test-set access")
    parser.add_argument(
        "--decisions-file", type=Path, default=_DECISIONS_FILE, help="path to the decisions log"
    )
    args = parser.parse_args()

    try:
        decision = _require_unseal(args.unseal, args.decisions_file)
    except (OSError, UnicodeError) as error:
        print(f"Final evaluation refused: {error}", file=sys.stderr)
        return 1

    print(f"Test set unsealed by {decision}", flush=True)
    print("evaluation harness not implemented yet (T-004)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
