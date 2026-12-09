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

### D-012 — ICON Lab guide supplied for setup
- Date: 2026-12-09
- Status: Superseded by D-014
- Decided by: Rishabh (via Codex)
- Context: T-009 and T-006 needed ICON Lab guidance before choosing a dependency approach.
- Decision: Use the supplied ICON Lab guide for lab-specific constraints. Follow the guide if it conflicts with the generic project plan. Run this setup locally.
- Consequences: Publishing any of the guide in the public repo requires separate approval.
- Affects: T-009, T-006, future lab setup

### D-013 — Publish a redacted ICON Lab setup summary
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: The ICON Lab guide was supplied privately and the FUNNEL repo is public.
- Decision: Save a short summary in `docs/iconlab.md` covering environment setup, storage, GPU sharing, and lab etiquette. Omit hostnames, IP addresses, usernames, contacts, channel names, and internal paths.
- Consequences: The full guide stays private. The summary provides the lab constraints relevant to future runs.
- Affects: `docs/iconlab.md`, T-009, future lab setup

### D-014 — Use the ICON Lab checkout for this setup
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: The current FUNNEL checkout is on the ICON Lab server. The original session instructions barred use of lab machines.
- Decision: Supersedes D-012. Work only in the existing ICON Lab checkout for T-009 and T-006. Follow the lab guide where it conflicts with the generic project plan.
- Consequences: Repo setup and lightweight checks use the approved workspace. Cluster jobs, GPU use, and shared system changes remain outside this session. D-013 governs publication of the lab guide.
- Affects: T-009, T-006

### D-015 — Use pip and venv for the Python setup
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: The ICON Lab checkout has the supplied Python tooling, and the simulator spike will need separate environments.
- Decision: Use `pip` and `venv` with a repo-local `.venv` and tracked dependency pins. Install the approved lightweight packages in that environment.
- Consequences: FUNNEL can be installed in editable mode without changing shared software. The simulator spike will use separate environments.
- Affects: T-009, `pyproject.toml`, `.gitignore`, development dependency pins

### D-016 — One-time local commit for the project setup
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: T-009 and T-006 are ready for review. Rishabh asked for a commit using the suggested message.
- Decision: Authorize one local commit of the setup changes with the message `Add project skeleton and sealed test guard`.
- Consequences: AGENTS.md Rule 5 and D-006 continue to apply to all other git writes.
- Affects: T-009, T-006, D-006

### D-017 — One-time push of the project setup commit
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: Rishabh requested a push after the setup commit authorized in D-016.
- Decision: Push the existing setup commit `a95a74a` to `origin/main`.
- Consequences: The authorization covers that push. AGENTS.md Rule 5 and D-006 govern other git writes.
- Affects: T-009, T-006, D-006, D-016

### D-018 — CPU and GPU use for the simulator spike
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: The current FUNNEL workspace is on ICON Lab hardware and the simulator goal requires bounded training runs.
- Decision: Use the available CPUs or GPUs in the current workspace when needed for the simulator spike and PPO groundwork.
- Consequences: The goal's review gate, run caps, and registry requirements still apply. Follow lab GPU-sharing rules. Rishabh still submits any cluster jobs.
- Affects: T-001, T-003, D-009

### D-019 — Proceed with the spike during Setup 1 review
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: The Setup 1 files are committed and the tests pass. T-009 and T-006 are still awaiting recorded review.
- Decision: Proceed with T-001 and the T-003 groundwork while Setup 1 remains in review. This overrides the prerequisite in the spike objective and the review-gate clause of D-018 for this work.
- Consequences: The pending review stays on the task board. Existing rules on task integrity, sealed policies, registered runs, run limits, and cluster submissions still apply.
- Affects: T-001, T-003, T-009, T-006, D-018

### D-020 — Commit milestones and push once at the end
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: Rishabh requested commits at major checkpoints in the simulator spike and PPO groundwork.
- Decision: Commit verified milestones of T-001 and T-003 on the current branch. Push these commits once, at the end of the work or before the active usage limit ends the session.
- Consequences: This exception applies to the current spike and training groundwork. Keep unrelated changes out of milestone commits. The remaining git rules in D-006 still apply.
- Affects: T-001, T-003, D-006

### D-021 — Commit and push the remaining orientation log
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: Rishabh requested a commit and push after the simulator spike reached `origin/main`. The earlier orientation log was still local.
- Decision: Commit the orientation log and this authorization, then push the documentation commit to `origin/main`.
- Consequences: D-006 governs other git writes.
- Affects: `docs/log/2026-12-09-cx-repo-orientation.md`, D-006

### D-022 - Pull GitHub main and reconcile local changes
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Codex)
- Context: Local `main` and GitHub `main` have diverged.
- Decision: Pull GitHub `main`, resolve merge conflicts, and preserve the local changes. Push only if needed to finish the sync.
- Consequences: This authorizes the Git operations needed for this sync. D-006 still applies to other work.
- Affects: `main`, `docs/STATUS.md`, D-006

### D-023 — The CC server spike may use ICON Lab GPUs under the lab rules
- Date: 2026-12-09
- Status: Superseded by D-024
- Decided by: Rishabh (via Claude Code)
- Context: Claude Code will run its half of the simulator spike (T-001) and the PPO feasibility check in the ICON Lab checkout. D-018 covers spike GPU use in that workspace. Rishabh restated the lab's server rules for this session.
- Decision: The Claude Code server session may run directly on ICON Lab GPUs (no scheduler). It follows the lab guide summarized in `docs/iconlab.md`:
  - check `nvtop` or `nvidia-smi` first and use only idle GPUs
  - export `CUDA_VISIBLE_DEVICES` and `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing GPU libraries
  - use **one GPU at a time** (more than one needs advance notice in the lab's server channel, which only Rishabh can post)
  - close its own background processes and terminal multiplexer sessions when done
  - keep large files on the NAS overflow folder (via a `~/nas` symlink if present) and the home directory under 200 GB
  - no Docker, no system-wide or shared-dependency changes, and no software installs that need the lab administrator
  - the caps in `docs/prompts/cc-spike-1.md` apply
- Consequences: GPU items in the CC spike can be measured instead of marked "not measured". Hostnames, usernames, contacts and channel names stay out of the repo (D-013).
- Affects: T-001, T-003, D-009, D-013, D-018, `docs/prompts/cc-spike-1.md`

### D-024 — No run caps for the CC server spike; at most 2 idle GPUs
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Claude Code)
- Context: Supersedes D-023. The draft server prompt capped the session at 30 minutes per run, 3 GPU-hours and about 5 hours of wall clock, with one GPU at a time. Rishabh changed this.
- Decision: The Claude Code server session has **no wall-clock or GPU-hour caps**. Its only GPU limits:
  - it uses **at most 2 GPUs at the same time**
  - it uses a GPU only if nobody else is using it (no other user's process and utilization near 0% in `nvtop` or `nvidia-smi`)

  All other lab rules from D-023 still apply:
  - export `CUDA_VISIBLE_DEVICES` and `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing GPU libraries
  - clean up its own processes and terminal sessions
  - keep large files on the NAS and the home directory under 200 GB
  - no Docker, no system-wide changes, and no installs that need the lab administrator

  The lab guide asks for a notice in the server channel when someone uses several GPUs; Rishabh posts it.
- Consequences: Runs end on their own completion criteria in `docs/prompts/cc-spike-1.md`, not on time caps. The session still reports GPU-hours used. Hostnames, usernames, contacts and channel names stay out of the repo (D-013).
- Affects: T-001, T-003, D-018, D-023, `docs/prompts/cc-spike-1.md`, `docs/prompts/cc-spike-2-goal.md`

### D-025 — A render context on a GPU counts as using that GPU
- Date: 2026-12-09
- Status: Accepted
- Decided by: Rishabh (via Claude Code)
- Context: In the CC server session, both of CC's first ManiSkill PPO processes (cc-20261209-ref-ppo-maniskill-001 and cc-20261209-our-ppo-maniskill-001) opened small SAPIEN Vulkan render contexts on a GPU another user was using, besides their own GPUs. SAPIEN's renderer ignores `CUDA_VISIBLE_DEVICES`. Rishabh flagged it and restated that agents run only on idle GPUs that nobody else is using.
- Decision: Agents run only on idle GPUs that nobody else is using. Any context an agent's process opens on a GPU counts as using that GPU, whether compute ("C") or graphics ("G") in `nvidia-smi`.
- Consequences:
  - The two runs above were killed within minutes and marked `killed` (not results).
  - CC's implementation, not part of Rishabh's decision: for ManiSkill/SAPIEN, state-only runs with rendering off (`render_backend="none"`), Vulkan blocked unless rendering is needed, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, a check of the full `nvidia-smi` process table (C and G rows) after start-up, and a guard that kills the process if it ever appears on another GPU. Proposed for all ManiSkill runs in D-028.
  - Codex's GPU paths that use `render_backend="gpu"` need the same fix before more lab runs (see the T-001 spot-check review).
- Affects: D-024, T-001, T-003, `scratch/spike_cc_maniskill/gpu_guard.py`, `funnel/eval/maniskill_backend.py`, `funnel/training/environments.py` (Codex)

### D-026 — Evaluation harness defaults (success mode, action mode, episode counts)
- Date: 2026-12-09
- Status: Proposed
- Decided by: pending Rishabh
- Context: Review finding 6 (`docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`) asked the harness to fix how success is counted and how actions are chosen. T-004 implements both options behind `configs/eval/default.yaml`.
- Decision (CC recommendation):
  - **Primary metric: success once** (success at any step of a full-length episode). Success at end is computed from the same rollouts and stored next to it in every `summary.json`, and reported as a secondary metric. Reason: it counts whether the insertion happened, ManiSkill's own PPO baseline reports it (next to success at end), and a fixture should not be credited or blamed for what the policy does after succeeding.
  - **Actions: mean (deterministic) for Gaussian policies (PPO, SAC); seeded sampled actions for policies that are stochastic by design (Diffusion Policy, with its denoising noise drawn from the paired per-episode streams).** Reason: deterministic evaluation is standard for PPO and SAC and removes action noise from comparisons. Sampling is part of what a diffusion policy is.
  - 256 paired episodes per (policy, design) during optimization; 1000 fresh-seed episodes at final evaluation (PLAN §10.7). Wilson 95% intervals per (policy, design); 95% paired bootstrap over policies (10,000 resamples) for mean Δ, worst-decile Δ, fraction improved, and negative-transfer rate (worse by more than 5 points).
  - ManiSkill paired seeds: every design runs in its own backend calls with the same episode ids in the same order, because ManiSkill's start states depend on the batch layout.
- Consequences: Final numbers use these settings unless a later decision changes them. The action mode is recorded per run.
- Affects: T-004, T-005, T-022, T-041, `configs/eval/default.yaml`, `funnel/eval/`

### D-027 — Definition of the conflict score κ̂
- Date: 2026-12-09
- Status: Proposed
- Decided by: pending Rishabh
- Context: PLAN §8 (T3) and §9 define κ as a max over unit directions of the min over policies of g·d. With ‖d‖ ≤ 1 instead of ‖d‖ = 1, κ could never go below 0, so it could not measure how strong a conflict is. The units of the design parameters also change κ's size.
- Decision (CC recommendation):
  - κ̂ = max over unit vectors d in a subspace S of min_i g_i·d. S is the subspace SSEO uses (span of V_r), or the row space of G for analysis.
  - Cases: κ̂ > 0 when 0 is outside the convex hull of the g_i (computed as the minimum-norm point, MGDA). κ̂ < 0 when 0 is inside the hull, as minus the distance from 0 to the hull boundary. κ̂ = 0 when 0 is on the boundary, or when the rows don't span S.
  - Compute κ̂ in normalized design coordinates (each parameter scaled to [0, 1] over its box). The sign does not depend on this scaling; the size does.
- Consequences: `funnel/analysis/sensitivity.py` implements this (T-013). Figures and the paper report κ̂ with its subspace and coordinates stated.
- Affects: T-013, T-020, T3 proof drafts, PLAN §8–9 wording

### D-028 — ManiSkill runs: state-only rendering and explicit per-episode start states
- Date: 2026-12-09
- Status: Proposed
- Decided by: pending Rishabh
- Context: The CC spike measured two ManiSkill behaviours that matter for paired seeds and for D-025:
  - SAPIEN opens Vulkan contexts on GPUs outside `CUDA_VISIBLE_DEVICES` unless rendering is off.
  - Initial poses are drawn from one torch generator per batch, seeded by the batch's first seed (cc-20261209-funnel6-determinism-gpu-maniskill-003 vs -005), so the same episode seed gives a different start state in a different batch layout.
- Decision (CC recommendation):
  - All lab ManiSkill training and evaluation runs use `render_backend="none"` and state observations.
  - T-002's environment sets each episode's initial state explicitly from that episode's seed (per-env generators), so outcomes don't depend on batch layout.
  - Until then, the harness keeps the layout fixed (D-026).
- Consequences: Codex updates `make_vec_env` and the training scripts to state-only (T-003). CC builds per-episode start states into the T-002 environment.
- Affects: T-002, T-003, T-004, `funnel/training/environments.py` (Codex), `funnel/envs/`
