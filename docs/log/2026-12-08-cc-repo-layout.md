# 2026-12-08 · cc · Repo layout cleanup

**Task(s):** T-000
**Decisions recorded this session:** D-010, D-011

## What I did
- Start-of-session ritual: read AGENTS.md, STATUS, DECISIONS (D-001–D-009), TASKS. No earlier session logs; the repo has no commits yet.
- The starter files were in `funnel-starter/` (AGENTS.md sat directly in it) with a copy in `funnel-starter.zip` (`funnel/` inside). Checked the zip against the folder: identical apart from `.DS_Store`.
- Moved everything from `funnel-starter/` to the repo root, hidden files and empty folders included. The root had no README.md, .gitignore or LICENSE, so nothing needed merging.
- Deleted `funnel-starter/` and `funnel-starter.zip`.
- Checked the layout against PLAN §14 and added empty folders with `.gitkeep`: `configs/{tasks,policies,optimizers,splits}`, `scripts/{train,eval,cluster}`, `tests`, `paper`, `funnel`.
- Recorded D-010 (Python setup goes to Codex), added T-009, set T-000 to done, updated STATUS.

## Files changed
- all starter files — moved from `funnel-starter/` to the root, contents unchanged
- `configs/*/.gitkeep`, `scripts/*/.gitkeep`, `tests/.gitkeep`, `paper/.gitkeep`, `funnel/.gitkeep` — new, empty
- `docs/DECISIONS.md` — added D-010
- `docs/TASKS.md` — T-000 done; new T-009
- `docs/STATUS.md` — last-updated line, current state, next-up list
- `docs/log/2026-12-08-cc-repo-layout.md` — this log

## Results (only with run IDs)
- none

## Problems / surprises
- Not yet in place from PLAN §14 (all code, left for later tasks): `pyproject.toml` (T-009), `funnel/` subpackages, `scripts/eval/final_eval.py` (T-006).
- Kickoff docs are dated 2026-12-09; this session ran on 2026-12-08.

## Open questions for Rishabh
- None new. The two in STATUS (cluster scheduler and GPU limits; author list and lab sign-off) still stand.

## Handoff (if someone else continues)
- State: layout matches PLAN §14 for everything that isn't code. Committed and pushed to `main` on Rishabh's instruction (D-011).
- Reproduce: `find . -path ./.git -prune -o -print | sort`
- Next step: Codex does T-009 (`pyproject.toml`, package stub). When `funnel/` gets real files, delete `funnel/.gitkeep`.
- Watch out for: `.DS_Store` at the root is gitignored; leave it.

## Suggested commit message
Set up repo layout with plan, collaboration docs and empty project folders
