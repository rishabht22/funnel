# TASKS — task board

**Rules:**
- Claim a task (set Status to `in_progress` and put your name in Owner) before editing code for it.
- Don't edit files listed under the other agent's `in_progress` task.
- New work goes in as `proposed`. Rishabh approves.

**Status values:** `todo` · `in_progress` · `review` (waiting for two-key review) · `blocked` · `done` · `proposed` · `dropped`
**Owners:** `R` = Rishabh · `CC` = Claude Code · `CX` = Codex
**Week:** see `docs/PLAN.md` §12

| ID | Week | Task | Owner | Reviewer | Status | Files | Notes |
|---|---|---|---|---|---|---|---|
| T-000 | 1 | Create repo, add plan + collaboration files, `.gitignore`, `pyproject.toml` skeleton | R | — | done | all docs, `.gitignore`, `.gitkeep` folders | Repo flattened to root by CC on 2026-12-08. `pyproject.toml` moved to T-009 (D-010) |
| T-009 | 1 | Python project setup: `pyproject.toml` skeleton, `funnel/` package stub | CX | CC | done | `pyproject.toml`, `constraints-dev.txt`, `.gitignore`, `funnel/` package stubs and `.gitkeep`, `tests/test_import.py`, `docs/iconlab.md` | D-010, D-013–D-015. CC review passed 2026-12-09 (`docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`). |
| T-001 | 1 | Simulator spike: ManiSkill3 vs robosuite. Same checklist for both: add a parameterized funnel, rebuild the scene per design, time 256 parallel episodes, time PPO to 30–70% on peg insertion. Write results to `docs/log/` | CC + CX | R | in_progress | `pyproject.toml`, `constraints-dev.txt`, `scratch/spike_cx_*`, `scripts/train/benchmark_random.py`, `experiments/registry.csv`, `docs/log/2026-12-09-cx-setup-2.md` | CX half done, waiting on CC half and D-007. Results and run IDs are in the session log. CC review 2026-12-09: CX numbers accepted as preliminary, recompute pending on the server. CC half in progress (server), 2026-12-09: `scratch/spike_cc_*`, `results/spike/cc/`, `checkpoints/spike/cc/`. |
| T-002 | 1 | T1 peg-insertion env with parameterized funnel (5–6 params), cost `C(e,e0)`, parameter box | CC | CX | todo | `funnel/envs/`, `funnel/fixtures/`, `configs/tasks/t1.yaml` | after D-007 |
| T-003 | 1 | PPO training script + cluster job scripts; train 8 PPO policies on T1; select checkpoints at 20–70% success; register in `experiments/policies.csv` | CX | CC | in_progress | `funnel/training/`, `scripts/train/train_ppo.py`, `configs/policies/ppo_t1.yaml`, `scripts/cluster/`, `tests/test_training_smoke.py`, `experiments/registry.csv`, `docs/log/2026-12-09-cx-setup-2.md` | Shared PPO and job templates verified. Eight-policy training awaits D-007, T-002, and R launching jobs. CC review 2026-12-09: pass with fixes (findings 1, 2, 4, 5 in `docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`). |
| T-004 | 1 | Paired-seed evaluation harness (CRN), Wilson CIs, bootstrap over policies, registry logging | CC | CX | review | `funnel/eval/`, `configs/eval/`, `tests/test_eval_*.py`, `scripts/eval/dev_smoke_maniskill.py`, `experiments/registry.csv` | Two-key review by CX: CX must independently recompute success rates on a sample of runs from their `summary.json` per-episode outcomes (Rule 8), e.g. cc-20261209-dev-smoke-maniskill-005/-006 and cc-20261209-theory-t3-001. Defaults proposed in D-026. The registry writer in `funnel/eval/registry.py` duplicates part of Codex's writer; merge them later (review finding 4). The ManiSkill backend supports only the base task until T-002. Smoke runs cc-20261209-dev-smoke-maniskill-005/-006 (sampled actions, 3/256) gave identical per-episode outcomes; -001 to -004 were all 0/256, so their match is trivial (see `docs/log/2026-12-09-cc-server.md`). |
| T-005 | 1 | Integrity tests: zero-action and random policy < 2% success; goal/success/robot untouched; fixtures static; no goal overlap | CC | CX | todo | `tests/test_integrity.py` | |
| T-006 | 1 | Splits config: design / validation / test (sealed) + `final_eval.py --unseal` guard | CX | CC | done | `configs/splits/README.md`, `configs/splits/t1.yaml`, `funnel/splits.py`, `scripts/eval/final_eval.py`, `tests/test_final_eval_guard.py` | D-008. CC review passed 2026-12-09 (one nit: the unseal heading must use an em dash). Evaluation awaits T-004. |
| T-007 | 1 | MVE: sensitivity vectors for 8 PPO policies; CMA-ES funnel on 5; test on 3; report per PLAN §11 | CC | R | todo | `funnel/analysis/`, `results/mve/` | feeds Gate G1 |
| T-008 | 1 | **Gate G1 decision** | R | — | todo | `docs/DECISIONS.md` | Dec 15 |
| T-010 | 2 | SAC training on T1 (8 seeds) | CX | CC | todo | `funnel/training/` | |
| T-011 | 2 | Demos + BC (4) + Diffusion Policy (4) on T1 | CX | CC | todo | `funnel/training/` | demo source recorded as a decision |
| T-012 | 2 | T2 pushing env with guide rails + friction patch; integrity tests | CC | CX | todo | `funnel/envs/`, `configs/tasks/t2.yaml` | |
| T-013 | 2 | Sensitivity-matrix tools: SVD energy, pairwise cosine, conflict score κ̂ | CC | CX | review | `funnel/analysis/sensitivity.py`, `tests/test_sensitivity.py`, `pyproject.toml` (scipy), `constraints-dev.txt` | κ̂ definition proposed in D-027 (unit sphere in a subspace; negative inside the hull). CC server session 2026-12-09. |
| T-014 | 2 | Theory drafts: T1 (generalization across policies) and T4 (budget split) | R (+CC) | R | todo | `docs/theory/` | |
| T-015 | 2 | **Gate G2 decision** | R | — | todo | `docs/DECISIONS.md` | Dec 21 |
| T-020 | 3 | SSEO implementation + unit tests | CC | CX | review | `funnel/optim/sseo.py`, `configs/optimizers/sseo.yaml`, `tests/test_sseo.py` | Ablation switches for T-041 are in the config. Exact episode count (`episodes_used`); never exceeds the budget. Known limitation from T2 (cc-20261209-theory-t2-001): with K < d directions per policy, the chosen rank is inflated (3–4 for planted r=1) and the subspace gave no measurable speed-up. See the log. No `funnel/optim/budget.py` (T-022 owns budgets). |
| T-021 | 3 | Baselines: random, coordinate descent, CMA-ES, BO, worst-case, MGDA, per-policy | CX | CC | todo | `funnel/optim/baselines/` | |
| T-022 | 3 | Budget-matching harness (total simulator episodes per method) | CX | CC | todo | `funnel/optim/budget.py` | two-key review required |
| T-023 | 3 | T2 policy population (24) | CX | CC | todo | `scripts/train/` | |
| T-024 | 3 | T3 placing env with cradle + integrity tests | CC | CX | todo | `funnel/envs/`, `configs/tasks/t3.yaml` | can be cut (PLAN §18) |
| T-025 | 3 | Theory draft: T2 (rank-r result) | R (+CC) | R | todo | `docs/theory/` | |
| T-030 | 4 | All authors' OpenReview profiles; author list + lab approval for GPU use | R | — | todo | — | by Dec 31 |
| T-031 | 4 | Full-text novelty check: StageCraft, ReSET, Env. Parameter Gradient Theorem + citation search | CC | R | review | `docs/reviews/2026-12-09-cc-T-031.md` | §5.2 claim holds. Proposed PLAN §5.1/§5.3/§16.3 edits are in the review (not applied). Experiment sections were partly read from summaries; check numbers against the PDFs before citing. |
| T-032 | 4 | T3 policy population (24) | CX | CC | todo | `scripts/train/` | |
| T-033 | 4 | Main experiments: all methods × tasks × 5 optimizer seeds (design + validation only) | CX | CC | todo | `results/main/` | |
| T-034 | 4 | Theory-check toy system (PLAN §10.8) | CC | R | review | `funnel/toy/pointmass.py`, `tests/test_toy.py`, `configs/toy/theory_checks.yaml`, `results/toy/` | Theory-check runs cc-20261209-theory-t1-001, -t2-001, -t3-001 (preliminary). T1 held for the mean gap; T2 and T3 did not hold as stated (no subspace speed-up; positive κ̂ missed minorities); see the log. Drivers are in `scratch/spike_cc_toy/` (gitignored). |
| T-035 | 4 | Theory draft: T3 (conflict limit) | R (+CC) | R | todo | `docs/theory/` | |
| T-036 | 4 | **Gate G3 decision**, then "Unseal test set" decision + final eval incl. LOAO | R | — | todo | `docs/DECISIONS.md`, `results/final/` | ~Jan 5 |
| T-040 | 5 | Figures and tables pipeline from `results/` only | CC | CX | todo | `funnel/analysis/plots/`, `paper/figures/` | |
| T-041 | 5 | Ablations (no subspace, mean vs softmin, unpaired, no gate, uniform allocation) | CX | CC | todo | `results/ablations/` | |
| T-042 | 5 | Fine-tuning reference baseline (cost comparison) | CX | CC | todo | `results/finetune/` | |
| T-043 | 5 | Paper draft in ICML 2027 style; intro + theory (R), rest (CC) | R + CC | R | todo | `paper/` | full draft by Jan 11 |
| T-044 | 5 | Abstract final + abstract submission (title, authors, contribution type, reciprocal reviewer) | R | — | todo | — | Jan 14 |
| T-050 | 6 | Appendix proofs, limitations, impact statement, AI disclosure | R + CC | R | todo | `paper/` | |
| T-051 | 6 | Reproduce headline numbers from a clean checkout; anonymized code mirror | CX | CC | todo | `scripts/repro/` | |
| T-052 | 6 | Final anonymization + compliance check (PLAN §17); submit by Jan 21 | R | — | todo | `paper/` | |
