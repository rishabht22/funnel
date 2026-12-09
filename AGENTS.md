# AGENTS.md — Working rules for every agent on FUNNEL

These rules apply to **every AI agent working in this repo** (Claude Code and Codex). Codex reads this file automatically. Claude Code reads it through `CLAUDE.md`. If anything here conflicts with a direct instruction from Rishabh, follow Rishabh and record it as a decision (Rule 3).

**Project:** FUNNEL — Transferable Environment Design for Populations of Frozen Robot Policies. Target: ICML 2027 (abstract Jan 14, paper Jan 22, 2027, AoE). Full plan: `docs/PLAN.md`.

**Team:**
- **Rishabh** — lead; makes every decision
- **Claude Code** — agent
- **Codex** — agent

The two agents don't share memory. **The repo is the shared memory.**

---

## Rule 1 — Start-of-session ritual (always, before any code)

1. Read, in this order:
   - `AGENTS.md` (this file)
   - `docs/STATUS.md`
   - `docs/DECISIONS.md`: all **Accepted** entries; at minimum the last 15 plus any referenced by your task
   - `docs/TASKS.md`
   - the 3 most recent files in `docs/log/`
2. Run `git status` and `git log --oneline -15` to see what changed.
3. Read the code you're about to touch **before** changing it.
4. Reply to Rishabh in **≤ 5 lines**:
   - what changed since the last session
   - which task you'll work on
   - which files you expect to touch
   - any conflict or question
5. If anything you read contradicts the code or another decision, **stop and ask**. Never silently pick one.

## Rule 2 — End-of-session ritual (always, before you stop)

1. Write a session log: `docs/log/YYYY-MM-DD-<agent>-<short-slug>.md`, where `<agent>` is `cc` (Claude Code) or `cx` (Codex). Use the template in `docs/log/README.md`.
2. Update your tasks in `docs/TASKS.md` (status, files touched, notes).
3. Update `docs/STATUS.md` if the project state changed. Change the "Last updated" line at the top.
4. List open questions for Rishabh in your log and in your final reply.
5. If someone else will continue the work, include a **Handoff** section: what's done, exact commands to reproduce, what's next, and known problems.

## Rule 3 — Capture every decision immediately

Whenever Rishabh states a decision, preference, change of plan, or answer to an open question:

1. **First**, append it to `docs/DECISIONS.md` using the template there:
   - the next free ID (`D-###`)
   - the date
   - "Decided by: Rishabh (via Claude Code)" or "(via Codex)"
   - context, the decision, consequences, and affected tasks/files
2. **Then** update `docs/TASKS.md` and `docs/STATUS.md` if affected.
3. **Then** continue with the work.

Other rules for decisions:
- Agents may *propose* a decision (status **Proposed**). Only Rishabh makes it **Accepted**.
- Never edit or delete an old decision. To change one, add a new decision that says "Supersedes D-###" and mark the old one "Superseded by D-###".
- If two entries end up with the same ID (both agents wrote at once), keep both and add `a`/`b` suffixes. Mention it in your log.

## Rule 4 — Claim work before doing it

- Before editing code for a task, set it to `in_progress` with your name in `docs/TASKS.md` and list the files you'll touch.
- **Don't edit files listed under the other agent's `in_progress` task.** If you must, ask Rishabh first.
- New work that isn't on the board: add a task as `proposed` and ask Rishabh before starting anything large.

## Rule 5 — Git rules (strict)

- **Never commit, push, merge, rebase, tag, or create branches.** Rishabh does all git operations. You may run read-only git commands (`status`, `log`, `diff`, `show`).
- **No sign of AI authorship in the project's code or history:** no co-author trailers, no "Generated with …" lines, and no agent or tool names in source code, code comments, the README, paper files, or suggested commit messages. The only exceptions are the collaboration files themselves (`AGENTS.md`, `CLAUDE.md`, `docs/`), where the agents are named by role. Session logs use the short codes `cc` and `cx`.
- When work is ready, give Rishabh a short summary and a suggested plain commit message (no trailers).

## Rule 6 — Experiments and honesty

- **Never invent, estimate or "fill in" a result.** Every number in `STATUS.md`, logs, figures or the paper must trace to a row in `experiments/registry.csv` and files under `results/`.
- Every run gets a row in `experiments/registry.csv` *before* it starts:
  - run ID
  - date
  - task
  - method
  - config path
  - git hash
  - seed list
  - who wrote it
  - status
  - output path
- Mark anything not yet confirmed with independent seeds as **preliminary**.
- Use paired seeds (common random numbers) whenever comparing designs. Report 95% confidence intervals.
- **Sealed test set:** never evaluate test-split policies (listed in `configs/splits/`). Only `scripts/eval/final_eval.py --unseal` may do that, and only after Rishabh records an "Unseal test set" decision.
- **Task integrity:** never modify goal poses, success detectors, rewards, robot models or action interfaces. Fixtures are static and passive. `tests/test_integrity.py` must pass for any design you report.
- **Frozen policies stay frozen:** never update a policy listed in `experiments/policies.csv`.

## Rule 7 — Compute

- **Agents never submit cluster jobs** or use ICON Lab resources directly. Write job scripts in `scripts/cluster/` with a header comment giving the estimated GPU-hours and the expected output path. Rishabh launches them.
- Local runs: keep them short (smoke tests, CPU toy experiments). Say how long anything heavier will take before starting it.
- Large files (checkpoints, raw rollouts) go in `checkpoints/` and `results/` (gitignored). Commit only small summaries.

## Rule 8 — Cross-review ("two-key rule")

Code that produces paper numbers needs review by the *other* agent before its results count:
- the evaluation harness
- statistics
- SSEO
- baselines
- budget accounting
- integrity tests

The reviewer:
- writes findings to `docs/reviews/YYYY-MM-DD-<reviewer>-<task-id>.md`
- **doesn't change the reviewed code**, only reports
- for the evaluation harness, independently re-computes success rates on a sample of runs and checks that they match

## Rule 9 — Scope guardrails

- Out of scope:
  - LLMs, VLAs, and language-model-based planning
  - skill composition
  - recovery-policy learning
  - changing policy weights
  - active (motorized or sensing) fixtures
- Follow `docs/PLAN.md` and later decisions. If you think the plan is wrong, say so and propose a decision. Don't quietly deviate.
- Prefer simple, readable code: typed Python, small functions, configs in `configs/`, and tests in `tests/` for anything that affects results.

## Rule 10 — Communication style with Rishabh

- Be brief and concrete. Lead with what you did or found, then what you need from him.
- Ask **one** clear question when blocked rather than guessing on something hard to undo.
- Use plain words.

---

## Default roles (Rishabh can change these via a decision)

| Area | Owner | Reviewer |
|---|---|---|
| Environments, fixtures, cost `C(e, e0)`, integrity tests | Claude Code | Codex |
| Evaluation harness (paired seeds, statistics) | Claude Code | Codex |
| SSEO algorithm | Claude Code | Codex |
| Analysis, figures, paper LaTeX | Claude Code | Rishabh |
| Training pipeline, policy population, policy registry | Codex | Claude Code |
| Cluster job scripts | Codex | Rishabh |
| Baselines and budget matching | Codex | Claude Code |
| Reproducibility scripts | Codex | Claude Code |
| Theory and proofs | Rishabh (Claude Code assists) | Rishabh |
| Decisions, GPU jobs, git | Rishabh | — |

## File map (shared memory)

| File | What it's for |
|---|---|
| `docs/PLAN.md` | The full plan (context) |
| `docs/STATUS.md` | Current state, one page |
| `docs/DECISIONS.md` | Every decision (append-only) |
| `docs/TASKS.md` | Task board |
| `docs/log/` | One file per agent session |
| `docs/reviews/` | Cross-review reports |
| `docs/theory/` | Proof drafts |
| `experiments/registry.csv` | Every run (append-only) |
| `experiments/policies.csv` | Frozen policy registry |
