# Policy splits

Each task has a YAML file named after the task ID, such as `t1.yaml`. The
`design`, `validation`, and `test` keys contain lists of policy IDs from
`experiments/policies.csv`. The T1 lists start empty because there are no
registered policies yet.

| Split | Planned size per task | Use |
|---|---:|---|
| `design` | 12 (4 PPO, 4 SAC, 2 BC, 2 Diffusion Policy) | Choose the fixture |
| `validation` | 4 | Choose optimizer hyperparameters |
| `test` | 8 | Sealed final transfer evaluation |

The `loao` block lists **algorithms** for leave-one-algorithm-out evaluation.
Use PPO, SAC, and BC for design and hold out all four Diffusion Policy policies
for final evaluation.

Use `funnel.splits.load_split` for design and validation. The test split is
available only through `scripts/eval/final_eval.py` after both `--unseal` and an
accepted **Unseal test set** decision in `docs/DECISIONS.md`.
