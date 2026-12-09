You are Claude Code, working in the FUNNEL repo on the ICON Lab server (repo root = current directory). This session runs on its own under a `/goal` and does every Claude Code task that doesn't wait on a decision by Rishabh:
- **Part A:** Claude Code's half of the simulator spike (T-001), a spot-check of Codex's spike numbers, and a test of whether PPO can learn T1 at all (the biggest risk to Gate G1, Dec 15).
- **Part B:** the simulator-independent parts of the method: sensitivity tools (T-013), the theory-check toy system (T-034), the paired-seed evaluation harness (T-004), SSEO (T-020), and the novelty check (T-031).

The session ends at the next decision only Rishabh can make, D-007 (the simulator choice). The tasks that need it come later in a new session: T-002 T1 env, T-005 integrity tests, T-007 MVE, and the T2/T3 envs. Report facts only. Never decide for Rishabh.

## How to stop or ask (read first)
Whenever a step says **⛔ Block**, or a stop condition fires:
1. stop that work and kill any process you started
2. do the end-of-session ritual (Step 13)
3. end your reply with the one question or problem that blocked you

Blocking in Part B doesn't undo Part A. Finish what you can, mark the rest, then stop. Never claim a step is done unless its "Done when" check holds or the item is marked "not measured: <reason>" / "not done: <reason>".

## Standing rules (every step)
- Follow `AGENTS.md` and `CLAUDE.md`. In particular:
  - **No git writes** of any kind. Read-only git only.
  - **No AI attribution** in code, comments, configs or the suggested commit message.
  - **No cluster jobs.** Never use a scheduler, and never ssh anywhere else. Direct runs on the GPUs in this workspace are allowed by D-018 and D-024.
  - **Sealed test set** (D-008): never load test-split policies. Load policy lists only through `funnel.splits.load_split`.
  - **Decisions:** you record a decision only when Rishabh states one. You may add **Proposed** decisions (next free ID, "Status: Proposed", "Decided by: pending Rishabh"), but never mark one Accepted and never edit an old one.
  - **Two-key rule** (Rule 8): the evaluation harness, statistics and SSEO go to `review` for Codex when done. Their numbers don't count until Codex has reviewed them.
- **Ownership.** Codex owns T-003, which is `in_progress`. Don't edit `funnel/training/`, `scripts/train/`, `scripts/cluster/`, `configs/policies/` or `tests/test_training_smoke.py`. You may **read**, **import** and **run** them.
  - You may read Codex's `scratch/spike_cx_*`, `results/spike/cx/` and `checkpoints/spike/cx/`, but never change them.
  - Also don't touch Codex's future areas: `funnel/optim/baselines/` and `funnel/optim/budget.py`.
  - Your spike code goes in `scratch/spike_cc_maniskill/` and `scratch/spike_cc_robosuite/`.
  - Don't write `funnel/envs/` or `funnel/fixtures/`: T-002 starts after D-007.
- **Task integrity** (PLAN §10.3), even in spike code: never change the goal pose, success check, reward, robot model or action interface. Fixtures are static and passive, and they must not overlap the goal region.
- **Code style** (Rule 9): typed Python, small functions, configs in `configs/`, tests in `tests/` for everything that affects results. Keep `ruff check .`, `ruff format --check .` and `pytest -q` clean.
- **Runs and numbers:**
  - Every run gets a row in `experiments/registry.csv` **before** it starts. Append a new row with the same `run_id` for each status change (`running` → `done`, `failed` or `killed`). Never edit old rows.
  - `run_id` format: `cc-YYYYMMDD-<slug>-NNN`. `git_hash` is `git rev-parse --short HEAD`, plus `+dirty` if the tree has changes. `written_by` and `launched_by` are `CC`.
  - Don't use `funnel.training.registry.registered_run`: it hard-codes `cx-` and `CX`. For Part A, use a small helper in `scratch/spike_cc_*`. For Part B, use the writer you build in Step 10. Both append rows the same way, with `flock`.
  - Outputs go to `results/spike/cc/<run_id>/` (Part A) or `results/toy/<run_id>/` and `results/eval/<run_id>/` (Part B). Checkpoints go to `checkpoints/spike/cc/<run_id>/`. All of these are gitignored.
  - Never report a number that didn't come from a run. Never extrapolate. Mark every result **preliminary**. Report 95% confidence intervals wherever you compare rates.
- **ICON Lab GPUs are allowed** (D-018, D-024). Run directly in this workspace; there is no scheduler. Follow the lab rules in `docs/iconlab.md`:
  - **Only use a GPU nobody else is using.** Before each GPU run, check `nvtop` (or `nvidia-smi`). A GPU is free only if no other user's process is on it and utilization is near 0%.
  - Use **at most 2 GPUs at the same time** (for example, two independent runs side by side). Never use a third. Rishabh handles the lab-channel notice for multi-GPU use.
  - Before importing torch or any GPU library, in the shell or at the very top of the script:
    ```bash
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    export CUDA_VISIBLE_DEVICES=<one idle GPU index, or two separated by a comma>
    ```
  - Re-check `nvtop` before every new run. If someone else has started using a GPU you were on, start no new run on it: let the current run finish, then move to a free GPU.
  - If no GPU is free, do CPU work meanwhile and check again every ~15 minutes. Never start a run on a busy GPU.
  - **Clean up.** Close every background process, `tmux` or `zellij` session you start, both when each run ends and at the end of the session. Never leave idle processes.
  - **Storage.** Keep your home directory under 200 GB; check with `du -sh ~` or `ncdu`. If anything would be bigger than ~5 GB, put it under `~/nas` (the NAS overflow symlink) instead, if that link exists. If it doesn't, ⛔ Block and ask Rishabh.
  - **Never** use Docker, change global server settings or shared dependencies, use `sudo`, or install anything that needs the lab administrator.
  - Never write hostnames, IP addresses, usernames, people's names or channel names into the repo (D-013).
- **Installs:**
  - Part A: reuse Codex's environments if they work: `.venv-maniskill`, `.venv-robosuite`, `.venv-maniskill-gpu`. Recreation commands are in `docs/log/2026-12-09-cx-setup-2.md`.
    - If you need extra packages (for example the reference PPO's `tyro` and `tensorboard`), make your own `.venv-cc-*` environment with the same pinned simulator and torch versions. Never install into Codex's environments.
  - Part B: use the repo `.venv` (D-015) for pure-Python work. Make it if it doesn't exist: `pip install -c constraints-dev.txt -e ".[dev]"`.
    - If you need `scipy` (for example for the conflict score), add it to `[project].dependencies` in `pyproject.toml` with a pin in `constraints-dev.txt`, and say so in the log.
    - The harness's ManiSkill backend runs in `.venv-maniskill-gpu`.
  - Anything heavier (CUDA toolkits, system packages, other simulators, Docker) → ⛔ Block.

## Stop conditions (⛔ Block when any fires)
There are no time or GPU-hour caps (D-024). Each run ends on its own completion criterion below. Keep a tally of GPU-hours used for the log.
- A run looks hung: no new log line or curve row for 30 minutes. Kill it, note it and continue. This isn't a Block.
- An install fails twice (the same package, after one reasonable fix).
- Anything conflicts with `docs/DECISIONS.md`, `docs/PLAN.md`, `docs/iconlab.md` or the review file below.
- A change seems to require editing a file owned by Codex.
- A step needs a choice that only Rishabh can make, and no sensible default exists that's easy to change later. Where such a default exists, use it, write a Proposed decision, and keep going.

## Order of work
Long GPU runs (Step 2) can take hours. Start them early, then do Steps 3–4 and Part B while they run. Check on them between steps.

---

# Part A — simulator spike

## Step 0 — Start-of-session ritual
1. Do AGENTS.md Rule 1 in full. Read:
   - `AGENTS.md`, `docs/STATUS.md`, all entries in `docs/DECISIONS.md` (D-001 to D-024 at least; D-024 is your GPU permission), `docs/TASKS.md`
   - the 3 newest files in `docs/log/`, plus `docs/log/2026-12-09-cx-setup-2.md`
   - `docs/reviews/2026-12-09-cc-T-001-T-003-T-006-T-009.md`
   - `docs/PLAN.md` §5–6, §8–11 and §13
   - `docs/iconlab.md`
   - the code under `funnel/` and `scripts/`

   Then run `git status` and `git log --oneline -15`.
2. **Precondition:** `git log` contains `e439b65`, the review file above exists, and D-024 is in `docs/DECISIONS.md`. If not → ⛔ Block ("server checkout not synced; pull main first").
3. Record the hardware: OS, CPU, RAM, GPUs and current GPU use.
4. Claim the work in `docs/TASKS.md`:
   - T-001: note "CC half in progress (server)"
   - T-013, T-034, T-004, T-020, T-031: set to `in_progress` with Owner `CC`
   - list your files: `scratch/spike_cc_*`, `funnel/analysis/`, `funnel/toy/`, `funnel/eval/`, `funnel/optim/sseo.py`, `configs/eval/`, `configs/optimizers/`, `tests/`, `pyproject.toml`, `constraints-dev.txt`, `experiments/registry.csv`, `docs/reviews/`, `docs/log/`, `docs/TASKS.md`, `docs/STATUS.md`, `docs/DECISIONS.md`
5. Write the ≤ 5-line Rule 1 summary at the top of your first reply, then keep going. Don't wait.

**Done when:** the precondition holds, the work is claimed and the summary is written.

## Step 1 — Spot-check Codex's spike (two-key check)
1. For every `cx-20261209-*` run in the registry, open `results/spike/cx/<run_id>/` and recompute the numbers in the CX log's spike table from the raw files (`summary.json`, `curve.csv`, timing files). That covers steps, steps/s, episodes, successes, and rebuild median and max. Each number either matches or doesn't.
2. Check the SHA-256 sidecar of each terminal PPO checkpoint, and load one checkpoint into `funnel.training.ppo.ActorCritic`.
3. From the random-benchmark `summary.json` files, report the random-policy success rate at the default design for each simulator. That's integrity rule 1 (< 2%).
4. Run `pytest -q` in `.venv-maniskill` and in `.venv-robosuite`. The simulator smoke tests should now run, not skip.
5. Write `docs/reviews/<today>-cc-T-001-spot-check.md` with the reviews template: what you recomputed, expected vs got, and any mismatch. Don't change Codex's code or results.

**Done when:** the spot-check file exists and every recomputed number is listed as matching or not.

## Step 2 — PPO feasibility on T1 (the G1 risk)
Codex's PPO got 0 successes in 3.2M GPU steps. Find out whether the task or our PPO is the problem. Don't change Codex's code.
1. Find ManiSkill3's own PPO baseline for state observations: `examples/baselines/ppo/ppo.py` in the ManiSkill repo at the tag matching the installed `mani-skill` version.
   - Record the URL, commit and license (Apache-2.0 expected).
   - Copy it into `scratch/spike_cc_maniskill/reference_ppo/` with its license notice.
   - Look for the settings ManiSkill's baselines use for `PegInsertionSide-v1` (its example scripts or docs). If there are none, use the script's defaults and say so.
2. Run it on unmodified `PegInsertionSide-v1`: GPU backend, state observations, default design, one seed. Run it until the reference settings' full step budget is done, or stop early once evaluation success reaches 70%. Log success once and success at end (if the script reports both) against env steps and wall time, plus steps/s.
3. Also run **one** diagnostic of Codex's `scripts/train/train_ppo.py` with a smaller initial action std or a different gamma.
   - Use a CLI override or a config copy in `scratch/` only. If that would need editing `funnel/training/`, skip it and note it.
   - Give it the same step budget as the reference run, or the same stop at 70%.
   - It can run on a second free GPU at the same time as the reference run.
4. Report in plain numbers:
   - Did the reference reach 20%, 30%, 50% and 70%? At how many steps and how much wall time?
   - Steps/s, reference vs ours on the same GPU.
   - A planning estimate of GPU-hours per policy, **only** if a run actually crossed 20%, labelled "planning estimate from run <id>". Never extrapolate a curve that didn't cross.
5. Keep the reference-run checkpoints that pass 20%, 30% and 50% success in `checkpoints/spike/cc/` with SHA-256 sidecars. They're **spike** checkpoints for testing the harness in Step 10. Never register them in `experiments/policies.csv`.

**Done when:** each run has a registry row and a measured curve, or "not measured: <reason>".

## Step 3 — Funnel with the full PLAN parameter set, ManiSkill3 (T-001 CC half, 4a and 4b)
Codex's fixture had 3 parameters. Build the PLAN §10.2 T1 set in `scratch/spike_cc_maniskill/`: chamfer depth, chamfer angle, funnel mouth width, funnel length, guide-plate height, box-face friction. Use your own code; Codex's scratch fixture is reference only.
1. Define a parameter box (min and max for each parameter) that keeps the fixture off the goal region and leaves the hole clearance unchanged.
2. Check contact: the peg touches the funnel walls, with a contact check at a probe pose, as Codex did.
3. **Heterogeneous GPU batch:** put at least 4 different designs into one GPU batch of at least 64 environments. Confirm that each environment really holds its own geometry, using measured dimensions or contacts.
4. **Rebuild time:** measure the time to switch the batch to a new set of designs on GPU (median and max over 10 switches). Record whether a switch needs a full environment rebuild, a reconfigure, or a process restart. Codex didn't measure GPU rebuild time.
5. **Integrity probe:** run zero-action and uniform-random policies for 256 episodes at each of 3 designs (box corners plus the centre) and report the success counts. Both should be below 2%. Also confirm that the goal pose and success function are the base task's own (by identity or source hash).
6. **Determinism:** run the same policy, design and seeds twice on GPU and once on CPU. Report whether the per-episode outcomes match exactly. Paired seeds depend on this.
7. Record the lines of code and what was hard.

**Done when:** each item has a measured value with its run ID, or "not measured: <reason>".

## Step 4 — Same checklist on robosuite
Using Codex's scratch robosuite task as the base (read only; import it or copy it into your own folder):
1. Add the same 6 parameters. If one can't be done in robosuite, say which and why.
2. Run the contact check, the CPU rebuild time (median and max over 10 designs), the determinism check, and the zero-action and random integrity probe at 3 designs (256 episodes each, CPU, 8 environments).

**Done when:** each item has a value with its run ID, or "not measured: <reason>".

## Step 5 — T-002 interface notes (no code in `funnel/envs/`)
In your log, write half a page on how T-002 should plug into Codex's `make_vec_env` and the harness from Step 10. Cover:
- per-environment designs (a batch of design vectors, not one tuple)
- where the design vector, parameter box and cost `C(e, e0)` live (`configs/tasks/t1.yaml`)
- what the T-005 integrity tests can reuse from Step 3.5

## Step 6 — Spike comparison
In your log, add one table:
- **Rows:** 4a fixture, 4b rebuild (CPU and GPU), 4c parallel episodes, 4d PPO to 30–70%, integrity rule 1, determinism.
- **Columns:** ManiSkill3 (CX), ManiSkill3 (CC), robosuite (CX), robosuite (CC).
- **Cells:** a value with its run ID, "not measured: <reason>", or a short note.

Below the table:
- the facts that matter most for D-007, in ≤ 6 bullets
- a clearly labelled **CC recommendation** for D-007 with the reasons. **Don't edit D-007.** Rishabh decides.
- what Gate G1 needs if PPO can't reach 20% within a reasonable budget. List the options without picking one: more steps, tuned PPO, the reference PPO, SAC first, or a different T1 base task. Rishabh decides.

## Step 7 — Part A clean-up
- Kill every Part A process you started and free the GPUs.
- Leave the large files in `results/` and `checkpoints/`, and list their total size in the log.

---

# Part B — simulator-independent method work
Everything in Part B works through small interfaces, so T-002 can plug the real T1 env in later without changes. Use the toy system (Step 9) as the fast test bed. Write each piece's tests **before** you report any number from it.

## Step 8 — Sensitivity-matrix tools (T-013)
In `funnel/analysis/sensitivity.py`, with tests in `tests/test_sensitivity.py`. Input is a sensitivity matrix `G` (n policies × d parameters).
1. `pairwise_cosine(G)`: the full matrix and the mean off-diagonal value (the G1 metric).
2. `svd_energy(G)`: energy captured by the top-r right singular vectors for each r, plus `choose_rank(G, energy)`.
3. `conflict_score(G, basis=None)`: `κ̂ = max over ‖d‖ ≤ 1, d in span(basis) of min_i g_i · d` (PLAN §8 T3 and §9 step 2). Solve it exactly as a small convex program, not by sampling directions.
4. Tests on hand-built matrices:
   - identical rows give cosine 1
   - a rank-r construction gives energy 1 at r
   - two opposite rows give κ̂ < 0
   - a case where all rows share a positive direction gives the known κ̂ > 0
   - a basis restriction changes κ̂ as expected

**Done when:** the tests pass and ruff is clean. Then set T-013 to `review` (reviewer CX).

## Step 9 — Theory-check toy system (T-034)
In `funnel/toy/`, with tests in `tests/test_toy.py`. Follow PLAN §10.8:
- a 2D point-mass "insertion" with a parameterized funnel (a design vector `e` in a box, d ≈ 5, with a simple cost `C(e, e0)`)
- an analytic policy family whose approach-direction noise has a chosen rank-r covariance
- a conflict knob (a fraction of policies biased left, the rest right)
1. Vectorized NumPy, CPU only, with the same backend interface the harness uses (Step 10). It runs a batch of episodes for (policy, design, seeds) and returns per-episode success.
2. Same seeds give the same noise, whatever the design (paired seeds).
3. Tests:
   - determinism under the same seeds
   - the finite-difference sensitivity matrix over many policies has the planted rank r (via Step 8)
   - turning the conflict knob up flips κ̂ from positive to negative
   - zero-action success is below 2%
   - the default design leaves room to improve

**Done when:** the tests pass. Then set T-034 to `review` (reviewer R). The theory-check runs themselves come in Step 11.4.

## Step 10 — Paired-seed evaluation harness (T-004, two-key)
In `funnel/eval/`, with tests in `tests/test_eval_*.py` and configs in `configs/eval/`. Follow PLAN §10.7.
1. **Backend interface:** an environment factory that takes a batch of design vectors and returns a vector env. Build two backends:
   - the toy system
   - ManiSkill base task through Codex's `make_vec_env(design=None)`
   The ManiSkill backend raises a clear `NotImplementedError` for designs until T-002 lands.
2. **Policy interface:** `act(obs, rng)`. Registered policies come from `experiments/policies.csv`, which is empty for now, through `funnel.splits.load_split`. Add a separate, clearly named **dev-only** loader for the spike checkpoints from Step 2 and Codex's spike checkpoints. Results it produces are marked dev-only and never count.
3. **Paired seeds (CRN):** the reset seed and the action-noise seed for episode k depend only on (base seed, k), never on the design. The ± perturbations and all designs being compared use the same seeds.
4. **Success and action mode:** support both success once and success at the end of an episode, and both mean actions and seeded sampled actions, through config. Pick defaults, and write a **Proposed** decision with your recommendation and reasons (see review finding 6).
5. **Statistics:**
   - Wilson 95% CI per (policy, design)
   - for each population, a paired bootstrap over policies, giving mean Δ, worst-decile Δ, the fraction improved and the negative-transfer rate (> 5 pp worse)
   - 256 episodes per (policy, design) during optimization, and 1000 fresh-seed episodes for final evaluation (PLAN §10.7)
6. **Registry:** a small writer in `funnel/eval/` that appends `cc-` rows, with `written_by` and `launched_by` as arguments. Every harness call that produces numbers gets a run row and writes a `summary.json` with per-episode outcomes to `results/eval/<run_id>/`. Note in the log that review finding 4 should merge this with Codex's writer later.
7. **Tests:**
   - Wilson CI against known values
   - the bootstrap is reproducible given a seed
   - paired seeds give identical outcomes for identical designs on the toy system
   - paired differences have lower variance than unpaired ones on the toy system
   - the harness refuses test-split policies (through `load_split`)
   - the dev-only loader never touches `experiments/policies.csv`
8. **Smoke runs:** on a free GPU, evaluate a Step 2 spike checkpoint (or Codex's) plus the zero and random policies on the ManiSkill base task, 256 episodes, twice with the same seeds. Report whether the outcomes match (Step 3.6), with run IDs. These are dev-only numbers.

**Done when:** the tests pass and the smoke runs are registered. Then set T-004 to `review` (reviewer CX). In the TASKS note, say that Codex must independently recompute success rates on a sample of runs (Rule 8).

## Step 11 — SSEO (T-020, two-key)
In `funnel/optim/sseo.py`, with tests in `tests/test_sseo.py` and a config in `configs/optimizers/sseo.yaml`. Implement PLAN §9 on top of the Step 10 harness and the Step 8 tools.
1. Use paired finite differences along K random directions, the shared subspace (SVD, r by explained energy), κ̂, the softmin direction (temperature in config), confidence-gated step sizes (the lower confidence bound on worst-decile improvement must be > 0), projection onto the box and the cost budget, adaptive allocation of episodes, and a log of e, G, r, κ̂, the accepted step and episodes used per iteration.
2. Count every simulator episode exactly, and stop when the rollout budget R is spent. Expose `episodes_used`. Codex's T-022 will match budgets across methods, so don't write `funnel/optim/budget.py`.
3. Add config switches for the PLAN §9 ablations: no subspace, mean instead of softmin, unpaired rollouts, no confidence gate, uniform allocation. Codex runs them later (T-041).
4. **Tests on the toy system:**
   - it recovers the planted subspace (small principal angle)
   - the sign of κ̂ matches the planted conflict
   - the confidence gate rejects steps when the objective is pure noise
   - designs stay inside the box and within budget
   - the episode count is exact
   - results are deterministic given a seed
   - on an easy no-conflict instance, held-out improvement is positive
5. **Theory-check runs (T-034, PLAN §10.8).** CPU only. Register each run and keep each run to minutes. Use SSEO and a plain random-search reference that you write in `scratch/` (not a baseline in `funnel/optim/baselines/`):
   - T1: the held-out gap against n in {2, 4, 8, 16, 32}
   - T2: episodes needed to reach a target gain against r in {1, 2, 4, d}
   - T3: κ̂ against the achieved worst-case gain across conflict levels

   Save CSVs (and simple plots, if useful) to `results/toy/<run_id>/`. Report honestly whether each prediction held, with CIs over at least 5 seeds. All of this is preliminary and not paper numbers.

**Done when:** the tests pass and the theory-check runs are registered and summarized in the log. Then set T-020 to `review` (reviewer CX).

## Step 12 — Novelty check (T-031)
Read the full text of StageCraft, ReSET and the 2026 environment-parameter gradient-theorem paper named in PLAN §5. Do a citation search for work that cites each one, and check anything from 2025–2026 that's close.
1. Write `docs/reviews/<today>-cc-T-031.md`. For each paper, give:
   - what it does
   - where it overlaps with FUNNEL's C1–C4 (PLAN §7)
   - whether any claim in PLAN §5.2 is at risk
   - any of the §5.3 "claims we must not make" that the draft abstract (PLAN §16.3) comes close to
2. Summarize in your own words; quote at most a short phrase. List full references.
3. If this server has no web access, mark the step "not done: no web access" and continue.

**Done when:** the file exists, or the step is marked not done. Set T-031 to `review` (reviewer R).

---

## Step 13 — End-of-session ritual (AGENTS.md Rule 2)
1. Kill every process and `tmux`/`zellij` session you started, and free the GPUs.
2. Run `ruff check .`, `ruff format --check .` and `pytest -q` in `.venv`, and the simulator suites in their environments. Paste the result lines into the log.
3. Session log `docs/log/<today>-cc-server.md`, using the template. Include:
   - hardware, environments and versions
   - the Step 1 spot-check summary
   - the PPO feasibility result
   - the Step 6 table and the D-007 facts
   - the T-002 notes
   - the Part B summary: each module, its tests, the theory-check results, and the Proposed decisions
   - every run ID
   - third-party code sources and licenses
   - GPU-hours used
   - a **Handoff** section: for Codex (what the PPO result means for T-003; what to review in T-004, T-013 and T-020), and for the next CC session (what T-002, T-005 and T-007 need once D-007 is made)
4. `docs/TASKS.md`:
   - T-001: "CC and CX halves done; waiting on D-007"
   - each Part B task at its final status (`review`, or `in_progress` with what's left), with the files touched
5. `docs/STATUS.md`: update "Last updated", "Where things stand", "In review", "Key results so far" (run IDs only, marked preliminary) and "Open questions".
6. Final reply:
   - a summary of ≤ 10 lines
   - the D-007 facts and your labelled recommendation
   - the Proposed decisions waiting for Rishabh
   - the questions for Rishabh
   - a plain one-line suggested commit message (no trailers, no tool names)

A `/goal` message follows this one. Start with Step 0 now.
