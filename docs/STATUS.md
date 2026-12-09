# STATUS

**Last updated:** 2026-12-09 by Codex (CX spike and PPO groundwork started)
**Phase:** Week 1 — Setup and minimal viable experiment (MVE)
**Next gate:** G1 on 2026-12-15 (is there a paper?) — see `docs/PLAN.md` §11
**Days to abstract deadline (Jan 14):** 36 · **Days to paper deadline (Jan 22):** 44

## Where things stand
- Repo layout and collaboration files are in place (T-000 done).
- The Python package skeleton and pinned development environment are ready for review (T-009, D-015).
- The T1 split template and final-evaluation guard are ready for review (T-006). The test set is sealed (D-008).
- Rishabh authorized CPU and GPU use in the current workspace for the simulator spike and PPO groundwork (D-018).
- The CX half of the simulator spike and PPO groundwork are in progress while Setup 1 remains in review (D-019).
- Simulator not chosen yet (D-007 pending: ManiSkill3 vs robosuite/MuJoCo spike).

## In review
- T-009 Python project setup and T-006 sealed-test guard (CC review).

## Next up (this week)
1. T-001 Simulator spike (CC and CX, same checklist), then Rishabh decides D-007
2. T-002 T1 peg insertion env with parameterized funnel and T-005 integrity tests (CC)
3. T-003 PPO training and cluster scripts for 8 PPO policies on T1 (CX)
4. T-004 Paired-seed evaluation harness (CC)
5. T-007 MVE: sensitivity vectors + transfer test (CC), then Gate G1 (Rishabh)

## Key results so far
- (none — every result added here must reference a run ID in `experiments/registry.csv`)

## Open questions for Rishabh
- The ICON Lab guide describes GPU sharing. Which scheduler and Python version should FUNNEL use on the server, and is there a per-user GPU limit?
- Should the registry keep a new row for each status change beyond this spike?
- Author list and lab sign-off for using ICON Lab GPUs (must be final by Jan 14).

## Blockers
- (none)
