# 2026-12-09 · cc · Codex setup prompts

**Task(s):** none claimed (prep for T-009, T-006, T-001 CX half, T-003)
**Decisions recorded this session:** none

## What I did
- Start-of-session ritual: AGENTS.md, STATUS, DECISIONS (D-001 to D-011), TASKS, the one earlier log, `git status`, `git log` (1 commit). Read PLAN.md in full.
- Wrote two prompts for Codex:
  - `docs/prompts/codex-setup-1.md`: interactive. Python skeleton (T-009) and the splits and sealed-test guard (T-006). Stops for approval on the ICON Lab instructions and the dependency tool.
  - `docs/prompts/codex-setup-2.md`: starts with `/goal`. Codex half of the T-001 spike, then T-003 groundwork (PPO entry point and cluster job template). Stop conditions mark the goal blocked.
- Checked the local Codex CLI (0.172.0). `/goal <objective>` sets a long-running goal, and the goal ends as complete or blocked (pause only at the user's request). Prompt 2 uses "mark the goal blocked" as its stop and ask path.

## Files changed
- `docs/prompts/codex-setup-1.md` — new
- `docs/prompts/codex-setup-2.md` — new
- `docs/STATUS.md` — notes that the prompts are ready
- `docs/log/2026-12-09-cc-codex-setup-prompts.md` — this log

## Problems / surprises
- **No ICON Lab instructions** in the repo or chat yet. Both prompts tell Codex to look for `docs/iconlab.md` and ask for the instructions before anything touches the cluster, so I found no ICON Lab vs PLAN.md conflicts to flag.
- **Public repo (D-004):** ICON Lab notes may contain hostnames or internal paths. Prompt 1 asks before saving them to `docs/iconlab.md`.
- **No GPU on this Mac.** If Codex runs here, ManiSkill3's GPU simulation is unavailable, so the 256-episode and PPO timings can only be measured on CPU or later on a GPU node. Prompt 2 marks those "not measured" and has Codex write a GPU spike job script for Rishabh to launch.
- **The D-008 trap for the unseal guard:** D-008 (Accepted) contains the words "Unseal test set" in its body, so a plain text search would unseal today. Prompt 1 requires matching the decision heading and includes a test against the real DECISIONS.md.
- **robosuite has no single-arm peg insertion task built in.** Prompt 2 caps building one at 1.5 h.
- **PPO time to target** will almost certainly exceed the 15-minute stop rule. Prompt 2 uses a hard 14-minute capped run, reports the measured curve and throughput, and forbids extrapolation.

## Open questions for Rishabh
- ICON Lab instructions (scheduler, paths, storage, quotas, environment rules): please add them, or paste them to Codex in setup 1.
- Registry status updates: `experiments/registry.csv` is append-only, but runs change status. Prompt 2 appends a new row per status change (same run_id). OK, or should the status field be editable?
- Will Codex run on this Mac or on a Linux/GPU box? This decides what the spike can measure locally.

## Suggested commit message
Add setup prompts for the Python skeleton, test-set guard and simulator spike
