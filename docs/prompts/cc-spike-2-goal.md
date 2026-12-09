/goal Finish Parts A and B (Steps 0–13) of the instructions in docs/prompts/cc-spike-1.md in this repo. Stop when either every step meets its "Done when" check, with items marked "not measured: <reason>" or "not done: <reason>" where needed, or a ⛔ Block condition fired and you stopped. In both cases, before stopping:
- the spot-check review, the session log, and the TASKS.md and STATUS.md updates are written
- every reported number has a `cc-` run ID in `experiments/registry.csv`, with a final status row for each
- `ruff check .` and `pytest -q` pass, and finished Part B tasks are in `review`
- no process, `tmux` or `zellij` session, or GPU that you started is still running, you never used more than 2 GPUs at once, and you never started a run on a GPU someone else was using (D-024)
- you made no git write, edited no file owned by Codex, and loaded no test-split policy
- your final reply has the summary, the D-007 comparison with a labelled recommendation, the Proposed decisions, the questions, and a plain commit message
