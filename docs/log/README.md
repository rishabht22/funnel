# Session logs

One file per agent session: `YYYY-MM-DD-<agent>-<short-slug>.md`. `<agent>` is `cc` (Claude Code), `cx` (Codex) or `r` (Rishabh's own notes).
Separate files mean the two agents never edit the same log. Agents read the 3 most recent logs at the start of every session.

## Template

```markdown
# <date> · <agent> · <short title>

**Task(s):** T-0XX
**Decisions recorded this session:** D-0XX (or "none")

## What I did
- …

## Files changed
- path — one line on what changed

## Results (only with run IDs)
- run <id>: <metric> = <value> [95% CI] — preliminary/confirmed

## Problems / surprises
- …

## Open questions for Rishabh
- …

## Handoff (if someone else continues)
- State: …
- Reproduce: `exact command(s)`
- Next step: …
- Watch out for: …

## Suggested commit message
<plain one-line message, no trailers>
```
