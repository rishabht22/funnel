# DECISIONS — append-only log

Every decision Rishabh makes goes here, **immediately**, no matter which tool he said it in. Agents read this at the start of every session. Never edit or delete old entries. To change a decision, add a new one that supersedes it.

**Statuses:** `Accepted` (Rishabh decided) · `Proposed` (an agent suggests; needs Rishabh) · `Superseded by D-###`

## Template

```
### D-### — <short title>
- Date: YYYY-MM-DD
- Status: Accepted | Proposed | Superseded by D-###
- Decided by: Rishabh (via Claude Code | via Codex | directly)
- Context: why this came up (1–3 lines)
- Decision: what was decided (be specific)
- Consequences: what changes as a result
- Affects: task IDs / files
```

---

### D-001 — Project and title
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: Choosing a research project for an ICML 2027 main-conference submission.
- Decision: The project is **FUNNEL: Transferable Environment Design for Populations of Frozen Robot Policies**. The acronym expansion (Fixtures that Narrow the Noisy Errors of Learned policies) goes in the abstract, not the title. Repo name `funnel` (lowercase).
- Consequences: All work follows `docs/PLAN.md`.
- Affects: everything

### D-002 — Target venue and contribution type
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: ICML 2027 Call for Papers.
- Decision: Submit to ICML 2027 main track, contribution type **General**. Abstract Jan 14, 2027; paper Jan 22, 2027 (11:59 PM AoE). Internal target: submit by Jan 21.
- Consequences: Timeline in `docs/PLAN.md` §12.
- Affects: timeline, paper/

### D-003 — Scope exclusions
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: Avoid overlap with other ongoing work and keep the project focused.
- Decision: No LLMs, no VLAs, no language-model-based planning, no skill composition, no recovery-policy learning. Policies are never modified. Fixtures are passive.
- Consequences: Policy population uses PPO, SAC, behaviour cloning and Diffusion Policy only.
- Affects: all tasks

### D-004 — Repo is public
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: ICML allows public preprints and code, but forbids advertising the work as an ICML submission during review.
- Decision: Keep the repo public. Never mention ICML or "submission" in public-facing repo text (README, issues). For review, link an anonymized mirror, never this repo.
- Consequences: README stays neutral. The paper links only an anonymized mirror.
- Affects: README.md, paper/

### D-005 — Agent collaboration protocol
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: Rishabh works with both Claude Code and Codex. They need shared context.
- Decision: Follow `AGENTS.md`. The repo is the shared memory (STATUS, DECISIONS, TASKS, per-session logs). Default roles per the AGENTS.md table. Two-key cross-review for anything that produces paper numbers.
- Consequences: Every session starts and ends with the rituals in AGENTS.md Rules 1–2.
- Affects: all sessions

### D-006 — Git and authorship
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: Rishabh handles all version control himself.
- Decision: Agents never commit, push, merge, rebase or branch. No co-author trailers, "Generated with" lines, or AI/tool names anywhere in the repo or commit messages.
- Consequences: Agents end work with a summary and a plain suggested commit message.
- Affects: all sessions

### D-007 — Simulator choice
- Date: 2026-12-09
- Status: **Proposed** (to be decided after spike T-001)
- Decided by: pending Rishabh
- Context: ManiSkill3 (GPU-parallel, fast PPO, built-in baselines) vs robosuite/MuJoCo (easier geometry edits, CPU-bound).
- Decision: Leaning ManiSkill3, unless the spike shows that adding parameterized fixtures or rebuilding scenes per design is too painful or slow.
- Consequences: Determines `funnel/envs/` and the training stack.
- Affects: T-001, T-002, T-003

### D-008 — Sealed test set
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: The main claim is transfer to unseen policies, so test policies must stay unseen during development.
- Decision: Test-split policies are only evaluated by `scripts/eval/final_eval.py --unseal`, after a recorded "Unseal test set" decision (planned right after Gate G3, around Jan 5).
- Consequences: Development uses only design and validation policies.
- Affects: configs/splits/, scripts/eval/

### D-009 — Compute rules
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (directly)
- Context: Training runs on ICON Lab GPUs.
- Decision: Agents write job scripts (with estimated GPU-hours). Only Rishabh launches cluster jobs. Follow lab GPU rules and acknowledge lab compute in the paper.
- Consequences: Job scripts live in `scripts/cluster/`.
- Affects: T-003 and all training tasks

### D-010 — Python project setup goes to Codex
- Date: 2026-12-08
- Status: Accepted
- Decided by: Rishabh (via Claude Code)
- Context: T-000 listed a `pyproject.toml` skeleton. While flattening the repo, Rishabh said no code or Python files yet; Codex does the setup next.
- Decision: T-000 is done without `pyproject.toml`. The Python setup (`pyproject.toml`, `funnel/` package stub) is a new task T-009, owned by Codex.
- Consequences: Repo has the folder layout from PLAN §14 (empty folders hold `.gitkeep`) but no Python files until T-009.
- Affects: T-000, T-009, `pyproject.toml`, `funnel/`

### D-011 — One-time exception: Claude Code makes the initial commit and push
- Date: 2026-12-08
- Status: Accepted
- Decided by: Rishabh (via Claude Code)
- Context: After the repo layout cleanup (T-000), Rishabh asked Claude Code to commit and push. AGENTS.md Rule 5 and D-006 say agents never commit or push.
- Decision: One-time exception for the initial commit only. Claude Code commits the current tree to `main` and pushes it to `origin`, with a plain message and no trailers. Rule 5 and D-006 still apply to all later work.
- Consequences: The first commit on `main` is made by Claude Code on Rishabh's instruction.
- Affects: AGENTS.md Rule 5, D-006
