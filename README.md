# FUNNEL

**Transferable Environment Design for Populations of Frozen Robot Policies**

*Fix the world, not the robot.*

Learned robot policies get retrained often. The physical setups they run in don't. FUNNEL (**F**ixtures that **N**arrow the **N**oisy **E**rrors of **L**earned policies) designs simple passive fixtures (funnels, guide rails, chamfers, cradles) from a set of frozen policies, so that the fixtures also improve policies that were never used in the design.

## Status
Early-stage research code. Interfaces will change.

## Layout
- `funnel/`: package (environments, fixtures, training, evaluation, optimization, analysis)
- `configs/`: task, policy, optimizer and split configs
- `scripts/`: training, evaluation and job scripts
- `experiments/`: run and policy registries
- `docs/`: project plan, status, decisions and notes

## Setup
Instructions coming once the simulator stack is fixed.
