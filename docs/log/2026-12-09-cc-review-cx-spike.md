# 2026-12-09 · cc · Review of Codex's setup and spike; server spike prompts

**Task(s):** review of T-009, T-006, T-003 (groundwork) and T-001 (CX half); prompts for the CC half of T-001
**Decisions recorded this session:** D-023, D-024

## What I did
- Did the start-of-session ritual. Read STATUS, DECISIONS (D-001 to D-022), TASKS, the recent logs and PLAN §10–13. The Mac `main` is 2 commits ahead of `origin/main` (`d24ced4`, `e439b65`).
- Reviewed Codex's code by hand and ran the checks that work without simulators:
  - `pytest -q`: 23 passed, 2 skipped
  - `ruff check .` and `ruff format --check .`: clean
  - `bash -n` on the cluster scripts: clean
- Wrote the review: T-009 and T-006 pass; T-003 groundwork passes with fixes; the T-001 CX numbers are accepted as preliminary (not recomputed, because the raw outputs are only on the lab checkout).
- Wrote a two-part prompt for Claude Code on the ICON Lab server:
  - `cc-spike-1.md` (long). Part A: spot-check Codex's numbers, test PPO feasibility with ManiSkill's reference PPO, build the full 6-parameter funnel with a heterogeneous GPU batch, integrity and determinism probes, run a robosuite pass, write the D-007 comparison. Part B (doesn't depend on D-007): sensitivity tools (T-013), toy system and theory checks (T-034), evaluation harness (T-004), SSEO (T-020), novelty check (T-031). It stops at D-007; T-002, T-005, T-007, T-012, T-024, the theory drafts and the paper need a later session.
  - `cc-spike-2-goal.md`: the `/goal` stop condition
- Recorded D-023 after Rishabh's instruction: the server session may use ICON Lab GPUs under the lab rules. Rishabh then removed all time and GPU-hour caps and allowed at most 2 idle GPUs at once (D-024, supersedes D-023). The prompt carries those rules without hostnames, names or channel names (D-013).

## Files changed
- `docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`: new review
- `docs/prompts/cc-spike-1.md`, `docs/prompts/cc-spike-2-goal.md`: new prompts
- `docs/DECISIONS.md`: D-023, D-024
- `docs/TASKS.md`: T-009 and T-006 set to done; review notes on T-001 and T-003
- `docs/STATUS.md`: review outcome, prompts, PPO risk as an open question
- `docs/iconlab.md`: added the storage check and the `~/nas` tip
- `docs/log/2026-12-09-cc-review-cx-spike.md`: this log

## Results (only with run IDs)
- No runs. The review cites Codex's runs only.

## Problems / surprises
- **PPO learned nothing on T1.** It recorded 0 successes in every capped run, including 3.2M GPU steps (`cx-20261209-ppo-maniskill-002`). G1 needs checkpoints at 20–70% success by Dec 15. Likely contributors:
  - the initial action std is 1.0 on [-1, 1] actions
  - gamma 0.99 is untuned
  - GPU→CPU copies on every step slow the GPU path
- Spike fixtures and the robosuite T1 task exist only in the gitignored `scratch/` on the lab machine.
- The registry writer labels every run `cx-` and `CX`.
- Checking Claude Code 2.1.339 showed that `/goal` exists ("Set a goal Claude checks before stopping").

## Open questions for Rishabh
- Sync before running the prompts: push the Mac commits, then pull on the server. The server prompt blocks if `e439b65`, the review file or D-024 is missing.
- The lab guide asks for a notice in the server channel before using several GPUs. Please post it before the server session starts, since D-024 allows 2 at once.
- If PPO can't reach 20% within a reasonable budget, G1 needs a plan B. The server prompt asks CC to list the options, not pick one.

## Handoff
- State: the review is written. The server prompts are ready but have not been run.
- Next step: Rishabh syncs the server checkout and sends `cc-spike-1.md`, then `cc-spike-2-goal.md`, to Claude Code there. Codex addresses review findings 2, 4 and 5 (and finding 1 after the server spike).
- Watch out for: the server session must not edit `funnel/training/` or other files under Codex's T-003.

## Suggested commit message
Review setup, spike and PPO groundwork; add server spike prompts
