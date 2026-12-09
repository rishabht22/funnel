/goal You are Codex, working in the FUNNEL repo (repo root = current directory). Goal: do Codex's half of the simulator spike (T-001) and the groundwork for PPO training (T-003), working on your own until done or until a stop condition below fires. Report facts only. You do **not** decide D-007 (the simulator choice); Rishabh does.

## How to stop or ask (read first)
This goal runs without Rishabh watching. Whenever a step below says **⛔ Block**, or a stop condition fires:
1. stop that work (kill any running process)
2. do the end-of-session ritual (Step 9)
3. mark the goal **blocked**, with the question or problem as the reason
4. end your reply with that question

Never mark the goal complete unless every acceptance criterion below is met or explicitly marked "not measured" with a reason.

## Standing rules (every step)
- Follow every rule in `AGENTS.md`:
  - **No git writes** (no commit, push, merge, rebase, tag, branch).
  - **No AI attribution** in code, comments, configs, README or the commit message.
  - **No cluster use:** never submit jobs, never ssh to ICON Lab machines. Write scripts only.
  - **Sealed test set** (D-008): never load test-split policies; use only `funnel/splits.py`'s normal loader.
  - **Decisions** go to `docs/DECISIONS.md` first. You record a decision only if Rishabh states one; you never accept one yourself.
  - **Ownership:** don't edit files under Claude Code's `in_progress` tasks. In particular, `funnel/envs/` and `funnel/fixtures/` belong to Claude Code (T-002); `scratch/spike_cc_*` is Claude Code's spike.
- **ICON Lab instructions win** over generic choices in `docs/PLAN.md`. If they conflict, follow ICON Lab and record the conflict in your log.
- **Task integrity** (PLAN §10.3): never change goal poses, success checks, rewards, robot models or action interfaces, even in spike code.
- **Runs and numbers:**
  - Every run gets a row in `experiments/registry.csv` **before** it starts.
  - `run_id` format: `cx-YYYYMMDD-<slug>-NNN`. `git_hash`: `git rev-parse --short HEAD`, plus `+dirty` if the tree has changes. `written_by` and `launched_by` are `CX` for local runs.
  - The registry is append-only. For a status change (`running` → `done`, `failed` or `killed`), **append a new row** with the same `run_id`; never edit old rows.
  - Never report a number that didn't come from a run. Never extrapolate a time or success rate. If something wasn't measured, write "not measured" and why.
  - Outputs go to `results/spike/cx/<run_id>/` and checkpoints to `checkpoints/spike/cx/` (both gitignored).
- **Installs:** ManiSkill3, robosuite and their own dependencies (PyTorch, MuJoCo, SAPIEN, gymnasium) are approved for this goal. Anything else heavy (CUDA toolkits, Isaac, system packages, other simulators) → ⛔ Block. If the sandbox needs network approval for an install, request it through the normal approval prompt. Never turn the sandbox off yourself.

## Stop conditions (⛔ Block when any fires)
- A single run would take more than ~15 minutes of wall clock, or is still running at 15 minutes. Exception: the capped run in Step 7, which has a hard 14-minute timeout by design.
- An install fails twice (same package, after one reasonable fix attempt).
- Anything conflicts with `docs/DECISIONS.md` or the ICON Lab instructions.
- A step needs a GPU this machine doesn't have, and the step can't be marked "not measured" without blocking the rest.
- The total time spent on the spike (Steps 4 and 7 together) passes ~4 hours of wall clock. PLAN.md budgets half a day.

## Step 0 — Start-of-session ritual
1. Do AGENTS.md Rule 1 in full: read `AGENTS.md`, `docs/STATUS.md`, all Accepted entries in `docs/DECISIONS.md`, `docs/TASKS.md`, the 3 newest `docs/log/` files (including the `cx-setup-1` log), `docs/PLAN.md` §10 and §13, and `docs/iconlab.md` if it exists. Run `git status` and `git log --oneline -15`.
2. Write the ≤ 5-line Rule 1 summary at the top of your first reply, then keep going (don't wait).
3. **Precondition:** the setup from the previous Codex session (T-009 and T-006) has been reviewed and committed by Rishabh. Check that `git log` contains `pyproject.toml` and `scripts/eval/final_eval.py`, and that `pytest -q` passes. If not → ⛔ Block ("Setup 1 not committed or not passing").

**Done when:** the precondition holds and the summary is written.

## Step 1 — ICON Lab check and claiming the work
1. Find the ICON Lab instructions: `docs/iconlab.md`, or a decision about the ICON Lab, scheduler or environment. Note what is known: scheduler, partitions, paths, storage, quotas, environment rules.
2. If they don't exist, continue **local-only**. The cluster script in Step 6 gets TODOs, and your final reply must ask Rishabh for the instructions before anything touches the cluster.
3. Update `docs/TASKS.md`:
   - T-001: Owner `CC + CX`, note "CX half in progress"
   - T-003: `in_progress`, Owner `CX`, note "groundwork only: entry point + job template; 8-policy training not started"
   - list the files you will touch: `pyproject.toml`, `.gitignore`, `scratch/spike_cx_*`, `funnel/training/`, `scripts/train/`, `configs/policies/`, `scripts/cluster/`, `tests/`, `experiments/registry.csv`

**Done when:** the ICON Lab status is noted and the tasks are claimed.

## Step 2 — Hardware check
Record the OS, CPU, RAM and GPU (`nvidia-smi` if present). If there is no NVIDIA GPU (for example on macOS), ManiSkill3's GPU simulation is unavailable here. Use its CPU backend where possible, and mark the GPU timings "not measured: no GPU here; job script ready".

**Done when:** the hardware is recorded in your notes for the log.

## Step 3 — Two separate environments
1. Use the dependency approach recorded after setup 1, and follow the ICON Lab rules if any.
2. Add optional extras `maniskill` and `robosuite` to `pyproject.toml`. Install them into **separate** environments (for example `.venv-maniskill` and `.venv-robosuite`, both gitignored), each with `-e ".[dev,<extra>]"`.
3. Pick one Python version that both simulators support, and check this against their package metadata.

**Done when:**
- `import mani_skill` and `import robosuite` each work in their own environment
- the exact versions (Python, simulator, torch, mujoco/sapien) are recorded
- `pytest -q` still passes in both environments

## Step 4 — Spike checklist, run the same way on both simulators (T-001, CX half)
Put spike code in `scratch/spike_cx_maniskill/` and `scratch/spike_cx_robosuite/`. `scratch/` is gitignored, so anything worth keeping is described in the log. For each simulator:

**4a. Parameterized funnel feasibility.**
- Base task:
  - ManiSkill3: `PegInsertionSide-v1` (check the exact name in the installed version).
  - robosuite: it has no single-arm peg insertion task built in. Build the smallest one you can, with a peg, a box with a hole and the same success idea, in ≤ 1.5 hours. If you can't, report what's missing.
- Add a static, passive funnel/chamfer around the hole controlled by ≥ 3 parameters (mouth width, length, wall angle).
- The goal pose and the success check must stay untouched.

Record:
- whether it worked
- the lines of code
- what was hard
- whether the funnel collides correctly with the peg (one rendered frame or a contact check)

**4b. Scene rebuild per design.** Measure the time to switch to a new design vector: the median and max over ≥ 10 random designs. Also record:
- whether switching needs a full environment rebuild or a process restart
- whether parallel environments can each hold a **different** design at the same time

**4c. 256 parallel episodes.** Measure the wall time for 256 full-length episodes of a uniform-random policy at the default design. Record the backend (GPU or CPU), the number of parallel environments and the hardware.

**Done when:** each item above has, for each simulator, either a measured value with its run ID or "not measured" with the reason.

## Step 5 — PPO training entry point (T-003 groundwork)
1. Put a thin, simulator-neutral environment adapter in `funnel/training/`, for example `make_vec_env(sim, task, num_envs, seed, design=None)`, with one batch API that both simulators sit behind.
   - It uses the **base simulator task** for now.
   - Leave a clearly marked hook where Claude Code's T1 funnel environment (T-002, `funnel/envs/`) will plug in. Don't implement that environment yourself.
2. Write **one** PPO implementation that trains through the adapter. Adapting an existing open-source PPO (such as ManiSkill3's baseline) is fine. Keep its license notice, and note the source and license in your log.
3. `configs/policies/ppo_t1.yaml`: hyperparameters, total steps, and checkpoint interval.
4. `scripts/train/train_ppo.py --sim {maniskill,robosuite} --config … --seed … --out …`. Each run must:
   - append its registry row before starting
   - save checkpoints with a sha256
   - log success rate against env steps and wall time to `results/`
   - **not** touch `experiments/policies.csv` (nothing is frozen yet)
5. `tests/test_training_smoke.py`: a tiny run for each installed simulator, skipped with `pytest.importorskip` when that simulator is missing, < 2 minutes total.

**Done when:**
- the smoke test passes in each simulator's environment (or one simulator is documented as not working, with the reason)
- one checkpoint is saved and loads back
- `ruff check .` is clean

## Step 6 — Cluster job template (T-003 groundwork)
1. Write `scripts/cluster/train_ppo_t1.sh`, which runs `scripts/train/train_ppo.py` for a seed list. Its header comment gives:
   - estimated GPU-hours (write `TODO: fill from Step 7 throughput` until Step 7 has measured it)
   - the expected output path
   - which config it uses
2. If the ICON Lab instructions are known, follow them exactly: scheduler directives, partition and account, module loads and environment activation, storage paths, quota and etiquette limits.
3. If they're unknown, write a scheduler-neutral script with a `TODO(Rishabh): ICON Lab scheduler / partition / account / paths / quota / env setup` block. **Don't guess** SLURM or other directives.
4. If Step 4 left GPU timings "not measured", add `scripts/cluster/spike_maniskill_gpu.sh`, which reproduces checks 4c and 7 on a GPU node, with the same header rules.
5. Never submit these scripts and never run them on a cluster.

**Done when:** the scripts exist, pass `bash -n`, and have complete headers, with TODOs only where ICON Lab information is missing.

## Step 7 — PPO time to 30–70% success (spike checklist item 4d)
1. For each simulator, run `train_ppo.py` on peg insertion at the default design with a **hard 14-minute wall-clock timeout** (register the run first).
2. Record:
   - success rate against wall time and env steps
   - measured throughput (env steps per second)
   - whether success reached 30% within the cap
3. If it didn't, record "not reached in 14 min on <hardware>". **Don't extrapolate.** Point to the Step 6 job script for a full run that Rishabh can launch.
4. A full run that would exceed 15 minutes is a stop condition: don't start it.
5. Fill the GPU-hours line in the Step 6 headers using the measured throughput. Show the arithmetic and label it "planning estimate from run <id>".

**Done when:** each simulator has a measured curve with its run ID, or "not measured" with the reason.

## Step 8 — Spike report (facts only)
In your session log, add a table with one row per checklist item (4a, 4b, 4c, 4d) and one column per simulator. Each cell holds a value with its run ID, "not measured: <reason>", or a short qualitative note. Under it, list problems, workarounds and install notes.
- **No recommendation** for D-007, and don't edit D-007.
- Leave `scratch/spike_cc_*` and Claude Code's results alone.

**Done when:** every cell is filled.

## Step 9 — End-of-session ritual (AGENTS.md Rule 2)
1. Write the session log at `docs/log/YYYY-MM-DD-cx-setup-2.md` (template in `docs/log/README.md`). It must include:
   - the hardware
   - the environment recreation commands
   - the spike table
   - every run ID
   - the ICON Lab status and any conflicts with PLAN.md
   - third-party code sources and licenses
   - a Handoff section for Claude Code (adapter API and where T-002 plugs in)
2. `docs/TASKS.md`:
   - T-001: note "CX half done, waiting on CC half and D-007"
   - T-003: stays `in_progress`, with a note on what's done and that 8-policy training waits on D-007, T-002 and Rishabh launching jobs
   - list the files touched
3. `docs/STATUS.md`: update "Last updated", "Where things stand" and "Open questions".
4. Open questions for Rishabh go in the log and your final reply. Always include the ICON Lab instructions if still missing, and whether the registry convention (a new row per status change) is OK.
5. Final reply:
   - a summary of ≤ 10 lines
   - the questions
   - a plain one-line suggested commit message (no trailers, no tool names)
6. Mark the goal complete only if Steps 0–9 meet their acceptance criteria. Otherwise mark it blocked with the reason.
