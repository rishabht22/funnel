# Cross-reviews (two-key rule)

Code that produces paper numbers must be reviewed by the *other* agent before its results count (AGENTS.md Rule 8). The reviewer reports here and does **not** change the reviewed code.

File name: `YYYY-MM-DD-<reviewer>-<task-id>.md`

## Template

```markdown
# Review of T-0XX by <cc|cx> on <date>

**Verdict:** pass | pass with fixes | fail
**Files reviewed:** …

## Checks performed
- [ ] Logic matches docs/PLAN.md and DECISIONS.md
- [ ] Paired seeds used where designs are compared
- [ ] No test-split policy evaluated (sealed test set)
- [ ] Integrity rules respected
- [ ] Budget accounting correct (if relevant)
- [ ] Independent recomputation (eval harness): <sample, expected vs got>

## Findings
1. <severity: blocking | should-fix | nit> — file:line — what's wrong and why

## Recommendation
- …
```
