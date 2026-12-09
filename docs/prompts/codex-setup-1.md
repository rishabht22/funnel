You are Codex, working in the FUNNEL repo (repo root = current directory). This session sets up the Python project (T-009) and the sealed-test-set guard (T-006). It is interactive: stop at every **⏸ Approval** point and wait for Rishabh's answer before going on.

## Standing rules (apply to every step)

- Follow every rule in `AGENTS.md`, in particular:
  - **No git writes.** Never commit, push, merge, rebase, tag or branch. Read-only git only.
  - **No AI attribution** anywhere in code, comments, README, configs or the suggested commit message. Agents are named only in `AGENTS.md`, `CLAUDE.md` and `docs/`.
  - **No cluster use.** Never submit cluster jobs or touch ICON Lab machines.
  - **Sealed test set** (D-008): never load or evaluate test-split policies.
  - **Decisions:** if Rishabh decides anything in this chat, append it to `docs/DECISIONS.md` first (next free ID, "Decided by: Rishabh (via Codex)"), then update TASKS/STATUS, then continue.
  - **Ownership:** don't edit files under Claude Code's `in_progress` tasks.
- **ICON Lab instructions win** over generic choices in `docs/PLAN.md`. If they conflict, follow ICON Lab and note the conflict in your session log.
- **No heavy dependencies in this session.** That means simulators (ManiSkill3, robosuite, MuJoCo, SAPIEN), PyTorch, JAX and CUDA builds. Only light dependencies (numpy, pyyaml, pytest, ruff and the like) are allowed without asking.
- Keep code simple and typed. Python 3.10+.

## Step 0 — Start-of-session ritual
1. Do AGENTS.md Rule 1 in full: read `AGENTS.md`, `docs/STATUS.md`, `docs/DECISIONS.md` (all Accepted entries, D-001 onward), `docs/TASKS.md`, the 3 newest files in `docs/log/`, and `docs/PLAN.md` §10.5, §13 and §14. Run `git status` and `git log --oneline -15`.
2. Look for ICON Lab instructions: `docs/iconlab*.md`, or any decision that mentions ICON Lab.
3. Claim the work in `docs/TASKS.md`: set T-009 and T-006 to `in_progress`, Owner `CX`, and list the files you expect to touch.
4. Reply in ≤ 5 lines: what changed, which tasks, which files, any conflicts.
5. If no ICON Lab instructions exist, ask Rishabh for them: environment setup (modules, conda/uv/pip policy, Python version), paths and storage, scheduler, quotas, etiquette. If he pastes them, **ask before saving them in the repo**, because the repo is public (D-004). If he approves, save them as `docs/iconlab.md` with any hostnames, usernames or internal paths he wants hidden left out. Otherwise keep them outside git.

**Done when:** the reply is sent and the tasks are claimed.
**⏸ Approval:** wait for Rishabh's answer on ICON Lab before Step 1. If he says "not yet", continue with a local-only setup and list the open point in your log.

## Step 1 — Dependency approach
Choose **uv** or **pip + venv**. Explain the choice in ≤ 5 lines, taking into account:
- any ICON Lab environment rules (these override your preference)
- that the T-001 spike will need ManiSkill3 and robosuite in **separate environments**
- reproducibility (lock file or pinned versions)

**Done when:** Rishabh has the choice and the reason.
**⏸ Approval:** wait for "ok" before creating any environment. Record his answer as a decision in `docs/DECISIONS.md` (Rule 3).

## Step 2 — Python project skeleton (T-009)
1. `pyproject.toml`:
   - project name `funnel`, `requires-python = ">=3.10"`
   - setuptools (or hatchling) build, src-less layout with the package in `funnel/`
   - minimal runtime dependencies only (numpy and pyyaml at most)
   - a `dev` extra with pytest and ruff
   - **no** simulator or torch extras yet (that comes in the next session)
2. Ruff config in `pyproject.toml`: target py310, line length 100, rules `E, F, I, UP, B`.
3. Pytest config in `pyproject.toml`: `testpaths = ["tests"]`.
4. Package skeleton per PLAN §14. Every file is empty except a one-line module docstring:
   - `funnel/__init__.py` (also `__version__ = "0.0.0"`)
   - Claude Code's areas (docstring only, nothing else): `funnel/envs/__init__.py`, `funnel/fixtures/__init__.py`, `funnel/eval/__init__.py`, `funnel/optim/__init__.py`, `funnel/optim/sseo.py`, `funnel/analysis/__init__.py`, `funnel/toy/__init__.py`
   - your areas (also docstring only for now): `funnel/training/__init__.py`, `funnel/optim/baselines/__init__.py`
   - delete `funnel/.gitkeep`
5. `tests/test_import.py`: imports `funnel` and every subpackage above.
6. Add `.venv*/` to `.gitignore` and keep the existing lines. If the chosen tool makes a lock file (such as `uv.lock`), keep it tracked, not ignored.
7. Create the environment the approved way, install `-e ".[dev]"`, and run `ruff check .`, `ruff format --check .` and `pytest -q`.

**Done when:** `ruff check .` is clean, `pytest -q` passes, and the docstring-only modules contain no logic.

## Step 3 — Splits and the sealed-test guard (T-006)
1. `configs/splits/README.md`: the format, plus the split sizes from PLAN §10.5 (design 12, validation 4, test 8 sealed, LOAO).
2. `configs/splits/t1.yaml` as a template:
   - keys `design`, `validation`, `test`, each an empty list of policy IDs (no policies exist yet)
   - a `loao` block (design: PPO+SAC+BC; test: Diffusion Policy)
   - `t2.yaml` and `t3.yaml` are not needed yet
3. A small split loader (for example `funnel/splits.py`) whose `load_split(task, name)` **raises** for `name == "test"`. Only `final_eval.py` may read the test split, through a separate, clearly named function.
4. `scripts/eval/final_eval.py`:
   - It refuses to run (non-zero exit, clear message) unless `--unseal` is passed **and** `docs/DECISIONS.md` contains a decision whose **heading** matches `### D-### — Unseal test set…` (case-insensitive) **and** whose own `Status:` line is exactly `Accepted`. Strip `**` markers; `Proposed`, `Superseded…` and anything else counts as not accepted.
   - ⚠ Match the heading, not the body. D-008 (Accepted) *mentions* "Unseal test set" in its body text, so a plain text search would wrongly pass today.
   - Take the decisions file path as an argument (default `docs/DECISIONS.md`) so tests can use temporary files.
   - If the guard passes, print which decision unsealed the set, then exit with "evaluation harness not implemented yet (T-004)". **No evaluation code.**
5. `tests/test_final_eval_guard.py` must cover:
   - no `--unseal` → refused
   - `--unseal` with the **real current** `docs/DECISIONS.md` → refused (this guards the D-008 trap)
   - an Unseal heading with Status `Proposed` → refused
   - an Unseal heading with Status `Superseded by D-0XX` → refused
   - an Unseal heading with Status `Accepted` → passes the guard
   - the unseal phrase only in the body of an Accepted decision → refused
   - `load_split(..., "test")` raises

**Done when:** all of the above tests pass, `ruff` is clean, and running `python scripts/eval/final_eval.py --unseal` in this repo today exits non-zero.

## Step 4 — End-of-session ritual (AGENTS.md Rule 2)
1. Write the session log at `docs/log/YYYY-MM-DD-cx-setup-1.md` using the template in `docs/log/README.md`. It must include:
   - the dependency choice and why
   - ICON Lab status (received / not yet / conflicts with PLAN.md)
   - the exact commands to recreate the environment and run the tests
2. `docs/TASKS.md`: set T-009 and T-006 to `review` (reviewer CC) and list the files touched.
3. `docs/STATUS.md`: update "Last updated" and "Where things stand".
4. List open questions for Rishabh in the log and in your final reply.
5. End your reply with a summary of ≤ 8 lines and a plain one-line suggested commit message (no trailers, no tool names).

Then stop. Don't start T-001, T-003 or anything else.
