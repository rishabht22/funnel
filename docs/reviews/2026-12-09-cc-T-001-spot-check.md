# Review of T-001 (CX half), spot-check by cc on 2026-12-09

**Verdict:** pass. Every recomputed number matches the CX log table. All checkpoint hashes match.
**Files reviewed:** `results/spike/cx/*/summary.json`, `results/spike/cx/*/curve.csv`, `checkpoints/spike/cx/*/*.pt` and `*.sha256`, `docs/log/2026-12-09-cx-setup-2.md` (spike table, planning estimate), `experiments/registry.csv` (`cx-20261209-*` rows).
**Recompute run:** `cc-20261209-spotcheck-cx-001` (script `scratch/spike_cc_maniskill/spot_check_cx.py`, output `results/spike/cc/cc-20261209-spotcheck-cx-001/summary.json`). Read-only on Codex's files.

## Checks performed
- [x] Logic matches docs/PLAN.md and DECISIONS.md
- [ ] Paired seeds used where designs are compared: not applicable (no design comparison in the CX spike)
- [x] No test-split policy evaluated (sealed test set)
- [x] Integrity rules respected (base tasks unchanged; fixtures are scratch code)
- [ ] Budget accounting correct: not applicable
- [x] Independent recomputation from raw files: every number below

## Recomputed numbers (expected = CX log, got = recomputed from raw files)

| Run | Quantity | Expected (CX log) | Got | Match |
|---|---|---|---|---|
| `cx-20261209-geometry-maniskill-002` | CPU rebuild median / max over 10 | 0.191 s / 0.264 s | 0.19094 s / 0.26413 s (10 values) | yes |
| same | contact probe: base / fixture / second | no base contact; contact with panels | 0 points / 35 points (max impulse 57.24) / 44 points (60.98) | yes |
| `cx-20261209-geometry-robosuite-001` | CPU rebuild median / max over 10 | 0.190 s / 0.398 s | 0.18990 s / 0.39824 s (10 values) | yes |
| same | contact probe: base / fixture / second | no base contact; contact with panels | 0 / 4 / 4 contact pairs (`funnel_2`–`peg_g0`) | yes |
| `cx-20261209-parallel-designs-maniskill-001` | GPU batch mouth half-widths | 0.034064 m, 0.037983 m | 0.0340640 m, 0.0379832 m (2 envs) | yes |
| `cx-20261209-random-maniskill-001` | CPU, 8 envs: episodes, rollout wall | 256 episodes, 64.61 s | 256, 64.612 s (25,600 steps, 396.2 steps/s) | yes |
| `cx-20261209-random-maniskill-002` | GPU, 256 envs: episodes, rollout wall | 256 episodes, 7.21 s | 256, 7.207 s (3,552 steps/s; 18.82 s incl. startup) | yes |
| `cx-20261209-random-robosuite-001` | CPU, 8 envs: episodes, rollout wall | 256 episodes, 33.89 s | 256, 33.895 s (755.3 steps/s) | yes |
| `cx-20261209-ppo-maniskill-001` | steps, steps/s, episodes, successes, wall | 341,624; 421.73; 3,416; 0; 810.05 s | 341,624; 421.73; 3,416; 0; 810.05 s. Curve final row agrees; max window success 0.0 over 668 rows | yes |
| `cx-20261209-ppo-maniskill-002` | steps, steps/s, episodes, successes, wall | 3,224,320; 3,977.97; 32,000; 0; 810.54 s | 3,224,320; 3,977.97; 32,000; 0; 810.54 s. Curve final row agrees; max window success 0.0 over 197 rows | yes |
| `cx-20261209-ppo-robosuite-001` | steps, steps/s, episodes, successes, wall | 372,648; 460.03; 3,720; 0; 810.06 s | 372,648; 460.03; 3,720; 0; 810.06 s. Curve final row agrees; max window success 0.0 over 728 rows | yes |
| planning estimate | GPU-hours per 8M-step seed | 0.559 | 0.5586 | yes |
| planning estimate | capped GPU spike GPU-hours | 0.230 | 0.2304 | yes |

### Integrity rule 1 at the default design (random policy, from the benchmark `summary.json`)
- ManiSkill3, CPU: 0 / 256 successes (0.0%; Wilson 95% CI [0, 1.5%]) — `cx-20261209-random-maniskill-001`
- ManiSkill3, GPU: 0 / 256 (0.0%; [0, 1.5%]) — `cx-20261209-random-maniskill-002`
- robosuite scratch task, CPU: 0 / 256 (0.0%; [0, 1.5%]) — `cx-20261209-random-robosuite-001`

All three are below the 2% rule. Note: the upper CI bound at 256 episodes (1.5%) is only just under 2%, so T-005 should use at least 256 episodes per design and preferably more.

### Checkpoints
- SHA-256 sidecars: every `.pt` matches its sidecar. `cx-20261209-ppo-maniskill-001`: 6 of 6 (terminal `ppo-000341624.pt`). `cx-20261209-ppo-maniskill-002`: 50 of 50 (terminal `ppo-003224320.pt`). `cx-20261209-ppo-robosuite-001`: 6 of 6 (terminal `ppo-000372648.pt`).
- Load test: `checkpoints/spike/cx/cx-20261209-ppo-maniskill-002/ppo-003224320.pt` loads into `funnel.training.ppo.ActorCritic(43, 8, 256)` with `load_state_dict` (strict) and gives a finite forward pass. Stored `env_steps` = 3,224,320. The learned `log_std` went from 0 to between −1.10 and −0.31 per dimension.

### Simulator test suites (`pytest -q`, `CUDA_VISIBLE_DEVICES=''`)
- `.venv-maniskill`: 24 passed, 1 skipped (the robosuite smoke test; robosuite is not installed there). The ManiSkill smoke test now runs.
- `.venv-robosuite`: 24 passed, 1 skipped (the ManiSkill smoke test). The robosuite smoke test now runs.

## Findings
1. nit — `results/spike/cx/cx-20261209-geometry-maniskill-001/` is empty. The registry marks the run `failed` (AssertionError), so this is consistent. No number in the CX log depends on it.
2. nit — the CX log table gives rebuild numbers rounded to 3 decimals. The raw values round to the same digits.
3. note — the 32-episode training window is what PPO success means in these runs (finding 6 of the earlier review still applies). Zero successes across all 39,136 completed training episodes in the three runs is a fact about stochastic training episodes. No deterministic evaluation was run.
4. **should-fix (lab GPU rule, D-024/D-025)** — SAPIEN opens Vulkan render contexts on GPUs outside `CUDA_VISIBLE_DEVICES` whenever rendering is on. CC measured this on the server: CC's own first PPO runs had about 6 MiB "G" contexts on another user's GPU next to their own compute GPU. They were killed, and D-025 records the rule. Codex's GPU paths have rendering on:
   - `make_vec_env(..., backend="gpu")` in `funnel/training/environments.py` builds with `render_backend="gpu"`; `scripts/train/train_ppo.py` and the job templates in `scripts/cluster/` use it
   - `scratch/spike_cx_maniskill/checklist.py --gpu-designs`

   So Codex's earlier GPU runs (cx-20261209-ppo-maniskill-002, cx-20261209-random-maniskill-002, cx-20261209-parallel-designs-maniskill-001) probably opened render contexts on other GPUs of their machine too. I can't verify this after the fact. Fix: build state-only with `render_backend="none"` (CC's `funnel/eval/maniskill_backend.py` shows one way, with Codex's `headless_visuals()`). Also export `CUDA_DEVICE_ORDER=PCI_BUS_ID` and set `VK_ICD_FILENAMES` to a missing file so any renderer use fails loudly, and check the full `nvidia-smi` process table (C and G rows) after start-up. Proposed as D-028. Not fixed by CC (Codex owns T-003).

## Recommendation
- The CX spike numbers stand as preliminary, now independently recomputed from the raw files.
- No change to Codex's numbers is needed. Finding 4 needs a code change in T-003 before more lab GPU runs.
