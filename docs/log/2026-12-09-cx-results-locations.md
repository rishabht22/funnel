# 2026-12-09 · cx · Where to find results

**Task(s):** Locate existing FUNNEL results  
**Decisions recorded this session:** None

## What I did

- Checked the project plan, task board, decisions, session logs, registries, and output directories. Compared this checkout with GitHub `main` at `bd046bb`.
- Confirmed that GitHub has the simulator spike report and run registry. The policy registry has no entries. The task board still lists the minimal viable experiment, main experiments, and final evaluation as pending.

## Files changed

- `docs/log/2026-12-09-cx-results-locations.md` records where to find the results.

## Results (only with run IDs)

- The [simulator spike report](https://github.com/rishabht22/funnel/blob/bd046bb23ab2de8bed74dc4abd3d6fe4920e70b1/docs/log/2026-12-09-cx-setup-2.md#L24) records preliminary fixture geometry checks, random rollout timings, and capped PPO training runs. The [run registry](https://github.com/rishabht22/funnel/blob/bd046bb23ab2de8bed74dc4abd3d6fe4920e70b1/experiments/registry.csv) gives each run's output path.

## Problems / surprises

- This checkout predates the spike. The report points to `results/spike/cx/<run_id>/` and `checkpoints/spike/cx/<run_id>/` in the lab checkout. Git ignores both root directories, and neither exists in this checkout. I verified the committed report and registry without accessing the lab files.

## Open questions for Rishabh

- None from this check.

## Suggested commit message

Record where to find simulator spike results
