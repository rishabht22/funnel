# STATUS

**Last updated:** 2026-12-09 by Claude Code (review of Codex's setup, spike and PPO groundwork; server spike prompts)
**Phase:** Week 1 — Setup and minimal viable experiment (MVE)
**Next gate:** G1 on 2026-12-15 (is there a paper?) — see `docs/PLAN.md` §11
**Days to abstract deadline (Jan 14):** 36 · **Days to paper deadline (Jan 22):** 44

## Where things stand
- Repo layout and collaboration files are in place (T-000 done).
- The original setup prompts are in `docs/prompts/`.
- The Python package skeleton (T-009, D-015) and the T1 split template with the final-evaluation guard (T-006) passed CC review and are done. The test set is sealed (D-008).
- CC reviewed the T-003 PPO groundwork: pass with fixes (`docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`). The CX spike numbers are accepted as preliminary; recomputing them needs the lab checkout.
- Prompts for the CC server session are in `docs/prompts/cc-spike-1.md` and `cc-spike-2-goal.md`. Part A is the CC half of the spike plus a PPO feasibility test. Part B is T-013, T-034, T-004, T-020 and T-031, which don't depend on D-007. The session stops at D-007.
- Rishabh authorized CPU and GPU use in the current workspace for the simulator spike and PPO groundwork (D-018).
- The CX half of T-001 and the T-003 groundwork are complete. Both simulator environments passed a PPO smoke test with checkpoint reload. The full policy population awaits D-007, T-002, and Rishabh's job launches.
- Simulator not chosen yet (D-007 pending: ManiSkill3 vs robosuite/MuJoCo spike).

## In review
- (none; T-003 fixes listed in the CC review)

## Next up (this week)
1. T-001 CC half of the simulator spike, then Rishabh decides D-007
2. T-002 T1 peg insertion env with parameterized funnel and T-005 integrity tests (CC)
3. T-003 PPO training and cluster scripts for 8 PPO policies on T1 (CX)
4. T-004 Paired-seed evaluation harness (CC)
5. T-007 MVE: sensitivity vectors + transfer test (CC), then Gate G1 (Rishabh)

## Key results so far
- Preliminary fixture contact and rebuild checks passed in both engines (`cx-20261209-geometry-maniskill-002`, `cx-20261209-geometry-robosuite-001`). ManiSkill also held two measured fixture widths in one GPU batch (`cx-20261209-parallel-designs-maniskill-001`).
- The capped PPO runs did not reach 30% success (`cx-20261209-ppo-robosuite-001`, `cx-20261209-ppo-maniskill-001`, `cx-20261209-ppo-maniskill-002`). The session log records the timings, curve locations, and reproducibility commands.

## Open questions for Rishabh
- PPO reached 0% on T1 in every capped run. G1 needs policies at 20–70%. The CC server spike tests ManiSkill's reference PPO to see whether the task or our PPO is the problem.
- The ICON Lab guide describes GPU sharing. Which scheduler and Python version should FUNNEL use on the server, and is there a per-user GPU limit?
- Should the registry keep a new row for each status change beyond this spike?
- Author list and lab sign-off for using ICON Lab GPUs (must be final by Jan 14).

## Blockers
- (none)
