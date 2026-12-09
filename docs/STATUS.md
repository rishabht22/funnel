# STATUS

**Last updated:** 2026-12-09 by Claude Code (Codex setup prompts written)
**Phase:** Week 1 — Setup and minimal viable experiment (MVE)
**Next gate:** G1 on 2026-12-15 (is there a paper?) — see `docs/PLAN.md` §11
**Days to abstract deadline (Jan 14):** 36 · **Days to paper deadline (Jan 22):** 44

## Where things stand
- Repo created with plan and collaboration files (T-000 done). Folder layout per PLAN §14 in place; empty folders hold `.gitkeep`. No code yet.
- Python setup (`pyproject.toml`, package stub) is T-009 for Codex (D-010).
- Codex setup prompts ready: `docs/prompts/codex-setup-1.md` (T-009, T-006) and `docs/prompts/codex-setup-2.md` (T-001 CX half, T-003 groundwork; run after setup 1 is reviewed and committed).
- Simulator not chosen yet (D-007 pending: ManiSkill3 vs robosuite/MuJoCo spike).

## In progress
- (none yet)

## Next up (this week)
1. T-009 Python project setup (CX)
2. T-001 Simulator spike (CC and CX, same checklist), then Rishabh decides D-007
3. T-002 T1 peg insertion env with parameterized funnel + integrity tests (CC)
4. T-003 PPO training + cluster scripts; 8 PPO policies on T1 (CX)
5. T-004 Paired-seed evaluation harness (CC)
6. T-005 MVE: sensitivity vectors + transfer test (CC), then Gate G1 (Rishabh)

## Key results so far
- (none — every result added here must reference a run ID in `experiments/registry.csv`)

## Open questions for Rishabh
- Which cluster scheduler does the ICON Lab use (SLURM or other), and what are the per-user GPU limits?
- Author list and lab sign-off for using ICON Lab GPUs (must be final by Jan 14).
- ICON Lab instructions (scheduler, paths, storage, quotas, env rules) are not in the repo yet; Codex needs them before any cluster script is final.

## Blockers
- (none)
