# STATUS

**Last updated:** 2026-12-09 by Claude Code (server session: CC half of the spike, PPO feasibility, harness, SSEO, toy theory checks, novelty check)
**Phase:** Week 1 — Setup and minimal viable experiment (MVE)
**Next gate:** G1 on 2026-12-15 (is there a paper?) — see `docs/PLAN.md` §11
**Days to abstract deadline (Jan 14):** 36 · **Days to paper deadline (Jan 22):** 44

## Where things stand
- Repo layout and collaboration files are in place (T-000 done).
- The original setup prompts are in `docs/prompts/`.
- The Python package skeleton (T-009, D-015) and the T1 split template with the final-evaluation guard (T-006) passed CC review and are done. The test set is sealed (D-008).
- CC reviewed the T-003 PPO groundwork: pass with fixes (`docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`). The CX spike numbers are accepted as preliminary and were recomputed on the server: all match (`cc-20261209-spotcheck-cx-001`, `docs/reviews/2026-12-09-cc-T-001-spot-check.md`).
- Prompts for the CC server session are in `docs/prompts/cc-spike-1.md` and `cc-spike-2-goal.md`. Part A is the CC half of the spike plus a PPO feasibility test. Part B is T-013, T-034, T-004, T-020 and T-031, which don't depend on D-007. The session stops at D-007.
- Rishabh authorized CPU and GPU use in the current workspace for the simulator spike and PPO groundwork (D-018).
- The CX half of T-001 and the T-003 groundwork are complete. Both simulator environments passed a PPO smoke test with checkpoint reload. The full policy population awaits D-007, T-002, and Rishabh's job launches.
- Simulator not chosen yet (D-007 pending: ManiSkill3 vs robosuite/MuJoCo spike).
- The CC server session finished both halves of T-001: a 6-parameter funnel in both simulators, integrity, determinism, timing, and the PPO feasibility test. The comparison table, the D-007 facts and CC's recommendation are in `docs/log/2026-12-09-cc-server.md`. Waiting on D-007.
- The simulator-independent method code is written and in review: sensitivity tools (T-013), the paired-seed harness (T-004), SSEO (T-020), the toy system (T-034), and the novelty check (T-031).
- GPU incident: for about 4 minutes, two early CC runs also opened render contexts on another user's GPU (GPU 1), so CC was on 3 GPUs at once and on an occupied one. Both were killed. D-025 records the rule, and D-028 proposes the fix for all ManiSkill runs.

## In review
- T-004 evaluation harness (CX; CX must recompute success rates from `summary.json` outcomes)
- T-013 sensitivity tools (CX)
- T-020 SSEO (CX)
- T-034 toy system and theory checks (R)
- T-031 novelty check (R)
- T-003 fixes listed in the CC review, plus finding 4 of the spot-check review (render contexts on other GPUs)

## Next up (this week)
1. Rishabh decides D-007 (and the Proposed D-026 to D-028)
2. T-002 T1 peg insertion env with parameterized funnel and T-005 integrity tests (CC); port the spike's `design6.py`/`funnel6.py`
3. T-003 PPO training and cluster scripts for 8 PPO policies on T1 (CX), with the state-only fix (D-028) and the Step 2 PPO result in mind
4. Reviews: T-004, T-013, T-020 (CX); T-031, T-034 (R)
5. T-007 MVE: sensitivity vectors + transfer test (CC), then Gate G1 (Rishabh)

## Key results so far
All preliminary.
- 6-parameter funnel, both simulators: exact geometry; fixture contact only; contact-free at the goal pose; zero and random policies 0/256 at corners, centre and base (`cc-20261209-funnel6-cpu-maniskill-002`, `cc-20261209-funnel6-gpu-batch-maniskill-002`, `cc-20261209-funnel6-integrity-maniskill-001`, `cc-20261209-funnel6-geometry-robosuite-001`, `cc-20261209-funnel6-integrity-robosuite-001`).
- ManiSkill GPU: 256 full episodes over 8 mixed designs in 6.87 s (`cc-20261209-funnel6-timing-gpu-maniskill-001`). Bitwise reproducible only for the same batch layout (`cc-20261209-funnel6-determinism-gpu-maniskill-003/-004/-005`). robosuite: reproducible per episode seed (`cc-20261209-funnel6-determinism-robosuite-001/-002`).
- PPO feasibility: PENDING (`cc-20261209-ref-ppo-maniskill-003`, `cc-20261209-our-ppo-maniskill-002`).
- Toy theory checks: T1 held for the mean gap (slope −0.74 [−1.00, −0.49]; the worst-decile gap is confounded by estimator mismatch), T2 did not hold as stated (no subspace speed-up), T3 did not hold as stated (positive κ̂ from 16 design policies missed minorities) (`cc-20261209-theory-t1-001`, `-t2-001`, `-t3-001`).
- Preliminary fixture contact and rebuild checks passed in both engines (`cx-20261209-geometry-maniskill-002`, `cx-20261209-geometry-robosuite-001`). ManiSkill also held two measured fixture widths in one GPU batch (`cx-20261209-parallel-designs-maniskill-001`).
- The capped PPO runs did not reach 30% success (`cx-20261209-ppo-robosuite-001`, `cx-20261209-ppo-maniskill-001`, `cx-20261209-ppo-maniskill-002`). The session log records the timings, curve locations, and reproducibility commands.

## Open questions for Rishabh
- PPO reached 0% on T1 in every capped run. G1 needs policies at 20–70%. The CC server spike tests ManiSkill's reference PPO to see whether the task or our PPO is the problem.
- The ICON Lab guide describes GPU sharing. Which scheduler and Python version should FUNNEL use on the server, and is there a per-user GPU limit?
- Should the registry keep a new row for each status change beyond this spike?
- Author list and lab sign-off for using ICON Lab GPUs (must be final by Jan 14).

## Blockers
- (none)
