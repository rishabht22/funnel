# FUNNEL — Project Plan

**FUNNEL: Transferable Environment Design for Populations of Frozen Robot Policies**
*(FUNNEL = Fixtures that Narrow the Noisy Errors of Learned policies)*

> Tagline: **Fix the world, not the robot.**

This is the master plan for the project. It explains the project from scratch (why it exists, what the idea is, what has been done before, and what is new) and then lays out exactly how it will be built, tested, written up and submitted. It also defines how the three collaborators (Rishabh, Claude Code, and Codex) work together.

- **Humans:** read top to bottom once, then use Sections 11–13 week by week.
- **Agents (Claude Code, Codex):** this file is *context*. The binding working rules are in `/AGENTS.md`. Current state lives in `docs/STATUS.md`, decisions in `docs/DECISIONS.md`, and work items in `docs/TASKS.md`. If this plan and `docs/DECISIONS.md` ever disagree, **DECISIONS.md wins** (it is newer).

---

## Table of contents

1. Project at a glance
2. Motivation: why this project should exist
3. Background and key ideas
4. The core insight, research questions, and hypotheses
5. Related work and what is actually new
6. Formal problem setup
7. Contributions
8. Theory plan
9. Method: Shared-Sensitivity Environment Optimization (SSEO)
10. Experimental design
11. Minimal viable experiment and go/no-go gates
12. Timeline (Dec 9, 2026 → Jan 22, 2027)
13. Compute plan
14. Repository structure
15. How Rishabh, Claude Code, and Codex collaborate
16. Paper plan
17. ICML 2027 compliance checklist
18. Risks and fallbacks
19. Non-goals
20. Glossary

---

## 1. Project at a glance

| | |
|---|---|
| **Title** | FUNNEL: Transferable Environment Design for Populations of Frozen Robot Policies |
| **One line** | Design simple physical fixtures (funnels, guide rails, chamfers, cradles) using a set of frozen robot policies, so the fixtures also improve *new* policies that were never used in the design. |
| **Target venue** | ICML 2027 (main conference), contribution type **General** |
| **Key dates** | OpenReview profiles by **Dec 31, 2026** · Abstract **Jan 14, 2027** · Full paper **Jan 22, 2027** (11:59 PM AoE) |
| **Areas** | Reinforcement learning, optimization, theory of ML (robotics is the testbed) |
| **Compute** | ICON Lab GPUs (1–2 at a time) + parallel CPU simulation |
| **Simulation** | ManiSkill3 (primary, GPU-parallel) or robosuite/MuJoCo (fallback). Final choice: decision D-007 |
| **Team** | Rishabh (lead), Claude Code (agent), Codex (agent) |
| **Repo** | `funnel` (public) |

---

## 2. Motivation: why this project should exist

### 2.1 The everyday problem

When a learned robot policy does badly at a task, the standard answer is to fix the policy: collect more data, train longer, fine-tune, or change the model. The physical world around the robot is treated as fixed.

Real deployments look different:

- **Policies change constantly. Hardware doesn't.** A team retrains or swaps its policy every few weeks. A fixture bolted to the work table stays for years.
- **Training is expensive.** New demonstrations, new RL runs, and new validation cost far more than a 3D-printed guide.
- **One physical change pays off forever.** A funnel around a hole helps every future insertion.
- **Industry already does this by hand.** Factory engineers design fixtures, jigs and guides around robots all the time, but for hand-programmed motions with predictable errors, not for learned policies whose errors are random and hard to predict.

### 2.2 The gap

If you design a fixture for *one* learned policy, it can end up exploiting that one policy's quirks. When the policy is retrained, the fixture may stop helping or even hurt. Since policies get retrained much more often than fixtures get rebuilt, the useful question is:

> **Can we design a physical environment that helps a whole *family* of policies — including future policies that do not exist yet?**

Nobody has studied this question for learned robot policies (see Section 5).

### 2.3 Why this is a machine learning question, not just a robotics one

Think of trained policies as *data points* drawn from a distribution (whatever a training pipeline produces across seeds, algorithms and datasets). We observe a finite sample of them, choose one environment design, and want it to work on new draws from the same distribution. That is a **generalization problem across agents**, with the environment design playing the role of the hypothesis. It has the same shape as classical learning theory, which gives us theorems, sample-complexity questions, and a clean train/test protocol (design policies vs held-out policies).

### 2.4 Why now

- GPU-parallel simulators (ManiSkill3, MJX, Isaac) make it cheap to train *populations* of policies and evaluate thousands of episodes per design.
- "Improve the environment instead of the model" is starting to be explored for other kinds of agents (2026), but the physical version is harder and open: physics is stochastic and contact-rich, design spaces are continuous, and changes cost real money.

---

## 3. Background and key ideas

- **Frozen policy.** A trained controller whose weights we never change. We can run it and observe its behaviour.
- **Environment parameters `e`.** Numbers describing the physical setup we are allowed to change: fixture geometry and placement, surface friction, guide positions, bin shape.
- **Passive fixture.** A physical structure with no motors or sensors (funnel, chamfer, rail, cradle). It can only shape how contact plays out.
- **Policy population.** Many policies trained for the same task, varying by random seed and by algorithm (PPO, SAC, behaviour cloning, Diffusion Policy).
- **Transfer.** A design chosen using some policies (the *design set*) improves policies it never saw (the *held-out set*).
- **Task integrity.** The fixture must not solve the task by itself or change what counts as success (Section 10.3).
- **Sensitivity.** How much a policy's success rate changes when an environment parameter changes slightly (the gradient of success with respect to `e`).

---

## 4. The core insight, research questions, and hypotheses

### 4.1 The core insight

> **A fixture is a filter on policy errors.**

A funnel absorbs any sideways error smaller than its mouth. A guide rail corrects a push that is slightly off-angle. A fixture doesn't need to know *which* policy is running. It only needs to absorb the *kinds* of errors that policies make.

Policies trained for the same task tend to fail in similar ways, because the task's physics creates the same hard moments for all of them (initial contact, alignment, release). If that is true, these shared failure patterns can be designed for once, and the design should transfer.

### 4.2 Research questions

- **RQ1 (shared structure).** Do independently trained policies respond to environment changes in similar ways? Is that shared response low-dimensional?
- **RQ2 (transfer).** Does a design built from a few policies improve held-out policies, including policies trained by a *different algorithm*?
- **RQ3 (efficiency).** Can we exploit shared structure to find good designs with far fewer rollouts than generic black-box optimization?
- **RQ4 (limits).** When is it impossible for any single environment change to help all policies, and can we detect that in advance?

### 4.3 Hypotheses (each one can be shown false)

- **H1.** Sensitivity vectors of independently trained policies are positively aligned. The design-set sensitivity matrix has most of its energy in a few directions.
  *False if* alignment is near zero or energy is spread evenly.
- **H2.** Designs built from the design set improve held-out policies on average, with a low rate of negative transfer.
  *False if* held-out gains are near zero or often negative.
- **H3.** SSEO reaches a given held-out improvement with clearly fewer rollouts than random search, CMA-ES and Bayesian optimization at equal budget.
  *False if* generic optimizers match it.
- **H4.** A measurable conflict score computed on the design set predicts when no design can help all held-out policies.
  *False if* the score doesn't correlate with achievable worst-case improvement.

---

## 5. Related work and what is actually new

### 5.1 Closest work

| Work | What it does | Why it is different from FUNNEL |
|---|---|---|
| **StageCraft** (2026) — arxiv.org/abs/2603.20659 | Removes distracting objects before a pretrained VLA runs, using VLM reasoning | Removes objects rather than designing new structures. Targets one policy; no transfer across policies |
| **ReSET** (2025) — arxiv.org/abs/2509.18043 | Learns to rearrange the starting scene from human demonstrations | Changes only the initial state, not the physics during the task. Needs human demos |
| **Environment Parameter Gradient Theorem** (2026) — arxiv.org/abs/2607.12590 | Gradient of RL performance with respect to environment parameters; co-designs environment and policy | The policy is trained jointly (not frozen); no question of transfer to unseen policies |
| **Jointly Learning Environments and Control Policies** (JAIR 2022) — arxiv.org/abs/2006.01738 | Projected stochastic gradient ascent over environment and policy together | Same as above |
| **Environment optimization for multi-agent navigation** (2022–2023) — arxiv.org/abs/2209.11279, arxiv.org/abs/2305.11260 | Optimizes obstacle layouts for navigation | Navigation agents/planners; not a population of frozen learned manipulation policies |
| **Warehouse layout design** (IJCAI 2023) — arxiv.org/abs/2305.06436 | Optimizes warehouse layouts for robot fleets | Built around classical planners, not learned policies |
| **Learning to Scaffold** (ICRA 2020) — arxiv.org/abs/1911.00969 | Places fixtures to help a robot *learn* a skill | Helps training, not deployed frozen policies; no transfer study |
| **Environment design with one agent** (IJCAI 2009) — ijcai.org/proceedings/2009/330 | General framework for changing an environment to influence a fixed agent | Conceptual ancestor; single agent; not physical or learned policies |
| **Automatic Environment Shaping** (ICML 2024 position) — auto-env-shaping.github.io | Argues training environments should be designed automatically | About *training* environments; we design *deployment* environments for frozen policies |
| **Robot/environment/tool co-design** (ICRA 2021; tool design 2023) | Co-optimizes hardware with motions/policies | The behaviour changes with the design; no frozen-policy transfer |
| **Robust / multi-objective / causal Bayesian optimization** (NeurIPS 2020, ICML 2022/2023, AISTATS 2020) | General tools for robust, multi-objective, or intervention optimization | Generic; they don't use policy rollouts' structure or study transfer across agents. Used as baselines |

### 5.2 What is new (the defensible claim)

> We study **transferable environment design**: using a finite sample of frozen policies to design a physical environment that improves *unseen* policies from the same training distribution. We give generalization theory for design across agents, an algorithm that exploits shared sensitivity structure, and a characterization of when transfer is impossible.

### 5.3 Claims we must NOT make

- "First to optimize the environment instead of the robot."
- "First method to improve frozen policies by changing the environment."
- "First mathematical framework for environment optimization."
- "First to use passive structures / fixtures for manipulation."
- "First to add cost constraints to environment optimization."

All of these conflict with the work above. Before submission, do one more full-text pass over StageCraft, ReSET, and the 2026 gradient-theorem paper, plus a citation search on all three (task T-031).

---

## 6. Formal problem setup

- Task MDP family `M(e)`, with environment parameters `e ∈ E ⊂ R^d` (a box of physically feasible designs).
- Policy distribution `P` over controllers, produced by training pipelines (algorithm, seed, data).
- Success of policy `π` in environment `e`: `J(π, e) ∈ [0, 1]` (success probability).
- Default environment `e0`. Improvement: `Δ(π, e) = J(π, e) − J(π, e0)`.
- Intervention cost `C(e, e0)` with budget `B`.

**Population objective (what we really want):**
`F(e) = E_{π∼P}[ Δ(π, e) ]`, or a robust version `F_α(e) = CVaR_α over π∼P of Δ(π, e)` (focus on the worst-off α-fraction of policies).

**What we can compute:** design policies `π_1, …, π_n ∼ P`, each evaluated with `m` episodes, giving the empirical objective `F̂(e)`.

**Constraints:**
1. `C(e, e0) ≤ B`
2. Task integrity: `J(π_null, e) ≤ ε_null` for a null policy (zero action) and a random policy. Success detector, goal and robot interface unchanged.

**Evaluation:** choose `ê` using only design policies, then report `F(ê)` estimated on **held-out** policies.

---

## 7. Contributions

- **C1. Problem.** Transferable environment design for populations of frozen policies, with explicit task-integrity constraints and a train/held-out protocol over policies.
- **C2. Theory.** (Section 8)
  - T1: generalization bound for design across policies
  - T2: shared low-rank sensitivity makes design cheaper (depends on rank r, not dimension d)
  - T3: a conflict-based limit on what any single design can achieve
  - T4: how to split a budget between more policies and more episodes per policy
- **C3. Algorithm.** SSEO: paired-rollout sensitivity estimation, shared-subspace extraction, worst-case-focused updates, adaptive rollout allocation (Section 9).
- **C4. Experiments.** Three contact-rich manipulation tasks, populations of 24 frozen policies across 4 algorithms, held-out and leave-one-algorithm-out transfer, budget-matched baselines, and a controlled system to verify the theory (Section 10).

---

## 8. Theory plan

All results below are **targets**. None is proven yet. Proofs go in `docs/theory/` while being developed and in the paper appendix at the end. Owner: Rishabh, with Claude Code assisting on drafts and checking. Every assumption must be listed explicitly in the paper.

### T1 — Generalization across policies (main theorem)
- **Statement (informal).** With `n` design policies drawn i.i.d. from `P` and `m` episodes each, uniformly over the design class `E`:
  `sup_e |F̂(e) − F(e)| ≲ sqrt( complexity(E) / n ) + sqrt( complexity(E) / (n·m) )` with high probability.
- **Meaning.** The transfer gap shrinks mainly with the number of *policies*. More episodes per policy only remove the second term.
- **Assumptions.**
  - Policies are i.i.d. from `P`.
  - `J(π, ·)` is L-Lipschitz in `e` (plausible because averaging over random initial states smooths contact discontinuities; this needs to be stated and checked empirically).
  - `E` is a bounded box in `R^d`.
- **Tools.** Covering numbers / uniform convergence, two-level sampling (policies, then episodes), bounded differences.
- **Risk.** Low. Standard tools, new setting.

### T2 — Shared structure reduces the cost
- **Statement (informal).** If the sensitivities `g_π(e) = ∇_e J(π, e)` lie (approximately) in a common r-dimensional subspace for all `π ∼ P`:
  - the subspace can be estimated from about `r log r` policies (matrix concentration);
  - optimizing within it gives a bound like T1 with `d` replaced by `r`.
- **Meaning.** Formalizes the "shared error fingerprint" idea and explains why SSEO should beat generic search.
- **Risk.** Medium. The approximate-subspace version needs care (perturbation bounds, e.g. Davis–Kahan).

### T3 — Limits of a single design
- **Statement (informal).** Define the conflict score `κ = max over unit directions d of ( min over policies π of g_π · d )`.
  - If `κ < 0`, no small design change improves every policy.
  - The population version bounds the best achievable worst-case (CVaR) improvement within radius ρ.
- **Honesty note.** The single-point, first-order version is classical (Pareto stationarity / Gordan's theorem). The contribution must be the *population* version: estimating `κ` from design policies and bounding held-out worst-case improvement. Don't present the classical part as new.
- **Risk.** Medium-high. If it doesn't close, present T3 as an empirical diagnostic plus the classical statement, clearly cited.

### T4 — Budget split (supporting lemma)
- **Statement.** With cost `c_train` per new policy and `c_ep` per episode, and between-policy and within-policy variances `σ_b², σ_w²`, the variance of `F̂` is minimized by `m* ≈ sqrt( σ_w² · c_train / (σ_b² · c_ep) )` episodes per policy.
- **Note.** This is classical two-stage sampling (cite it as such). It gives a practical rule for the experiments.

### Theory-check experiment
A small controlled system (e.g. a 2D point-mass "insertion" with known noise structure) where the rank of the sensitivity matrix and the conflict level can be set by hand. Use it to check T1–T3 predictions directly (Section 10.8).

---

## 9. Method: Shared-Sensitivity Environment Optimization (SSEO)

**Inputs:** design policies `π_1..π_n`, start design `e0`, feasible box `E`, budget `B`, rollout budget `R`.

```
e ← e0
repeat until rollout budget R is spent:
  1. Sensitivity (paired rollouts):
     for each design policy i:
        estimate g_i ≈ ∇_e J(π_i, e) with paired finite differences
        along K random directions, using the SAME episode seeds
        (initial states, noise) at e+δu and e−δu (common random numbers)
  2. Shared structure:
     stack G = [g_1; ...; g_n]  (n × d)
     SVD → keep top-r right singular vectors V_r (r chosen by explained energy)
     conflict score κ̂ = max_{||d||=1, d∈span(V_r)} min_i g_i·d   (small LP/QP)
  3. Direction:
     d* = argmax over d in span(V_r), ||d|| ≤ 1 of softmin_i (g_i · d)
     (focus on worst-off policies; temperature controls average ↔ worst-case)
  4. Step with a statistical test:
     try step sizes η along d*; evaluate with paired rollouts;
     accept the largest η whose lower confidence bound on the
     worst-decile improvement is > 0; project onto E and the cost budget
  5. Adaptive allocation:
     give more episodes to policies with high variance or small margin
     (T4 rule for the policies-vs-episodes trade-off)
  6. Log: e, g matrix, r, κ̂, accepted step, rollouts used
return e
```

**Why each piece exists:**
- **Paired rollouts.** Using the same seeds across designs makes differences much less noisy than independent runs.
- **Shared subspace.** Ignores directions that only help one policy's quirks. This is the main transfer mechanism.
- **Softmin / CVaR.** Prevents designs that help the average while hurting some policies.
- **Confidence-gated steps.** Avoids accepting changes that only look good by chance.

**Ablations** (each piece removed in turn):
- no subspace (full-dimensional)
- mean instead of softmin
- independent instead of paired rollouts
- no confidence gate
- uniform instead of adaptive allocation

---

## 10. Experimental design

### 10.1 Simulator
- **Primary: ManiSkill3.**
  - GPU-parallel, so it can train many PPO policies and evaluate hundreds of episodes per design in parallel.
  - Comes with PPO/SAC/BC/Diffusion Policy baselines and demonstrations for several tasks.
- **Fallback: robosuite / MuJoCo on CPU.** Simpler to customize geometry, but slower training.
- **Decision D-007 (pending)** is made after a half-day spike that tests both:
  - adding a parameterized fixture
  - rebuilding the scene for a new design
  - parallel evaluation speed
  - training speed for PPO

### 10.2 Tasks and fixture parameters (Franka Panda, state observations)

| Task | Base task (ManiSkill3 name, verify) | Fixture | Parameters (≈5–10 each) |
|---|---|---|---|
| **T1 Peg insertion** (flagship) | `PegInsertionSide-v1` | Funnel/chamfer around the hole | chamfer depth, chamfer angle, funnel mouth width, funnel length, guide-plate height, box-face friction |
| **T2 Pushing** | `PushCube-v1` (or `PushT-v1`) | Two guide rails + friction patch | rail x/y offsets, rail angles, rail lengths, patch friction |
| **T3 Placing** | `PlaceSphere-v1` or a custom bin-place task | Cradle / bin with sloped walls | wall slope, rim lip height, floor curvature, entry chamfer |

The **hole clearance, goal location and success test stay fixed**: they define the task.

### 10.3 Task-integrity rules (enforced by automated tests)
1. A zero-action policy and a uniform-random policy must succeed in **< 2%** of episodes in every evaluated design.
2. The goal pose, success detector, reward code, robot model and action interface are never modified.
3. Fixtures are static and passive: no joints, no actuation, no teleporting objects.
4. Fixtures may not overlap the goal region.
5. Every design stays inside the feasible box `E` and the cost budget `B`.

`tests/test_integrity.py` must pass for every design reported in the paper.

### 10.4 Policy population (per task)
- **24 frozen policies:**
  - 8 PPO (different seeds)
  - 8 SAC (different seeds)
  - 4 behaviour cloning
  - 4 Diffusion Policy
- **BC and Diffusion Policy data:** ManiSkill3 demonstrations where available, or rollouts from held-aside RL policies (not used anywhere else).
- **Checkpoint rule.** Pick checkpoints whose default-environment success is **between 20% and 70%**, so there is room to improve and real failures to fix. Record the selection rule and each checkpoint's baseline success in `experiments/policies.csv`.
- **Freeze everything.** Save weights plus a hash. No policy is ever updated after selection.

### 10.5 Splits and the sealed test set
- **Design set:** 12 policies (4 PPO, 4 SAC, 2 BC, 2 DP)
- **Validation set:** 4 policies (for choosing hyperparameters such as r and temperature)
- **Test set (sealed):** 8 policies
- **Leave-one-algorithm-out (LOAO):** design on PPO+SAC+BC only, test on all 4 Diffusion Policy policies.
- **Sealed-test rule.** Test-set policies are listed in `configs/splits/` and may only be evaluated by `scripts/eval/final_eval.py --unseal`. That script runs only after Rishabh records an "unseal" decision in `docs/DECISIONS.md`. Agents must never evaluate test policies during development.

### 10.6 Baselines (all matched on total simulator episodes)
- Default environment `e0`
- Random search
- Coordinate descent
- CMA-ES
- Bayesian optimization (GP + expected improvement)
- Average-return optimization (SSEO without subspace and softmin)
- Worst-case optimization (min over design policies, via CMA-ES)
- Multi-objective gradient (MGDA-style min-norm direction)
- Per-policy design (optimize for each design policy separately, then test on held-out)
- **Policy fine-tuning (cost reference):** fine-tune each held-out policy in `e0`, reporting compute, data and success. This shows when changing the world beats changing the policy, and when it doesn't.

### 10.7 Metrics and statistics
- **Primary.** Held-out mean improvement `Δ` (percentage points), held-out worst-decile `Δ`, fraction of held-out policies improved, negative-transfer rate (policies made worse by > 5 pp).
- **Efficiency.** Held-out `Δ` versus simulator episodes used.
- **Structure.** Mean pairwise cosine of sensitivity vectors; energy captured by the top-r singular vectors; `κ̂`.
- **Cost.** `C(e, e0)` of the final design.
- **Statistics.**
  - Episodes per (policy, design): 256 during optimization (paired seeds), 1000 with fresh seeds at final evaluation.
  - Confidence intervals: Wilson per policy; bootstrap over policies for population numbers.
  - Optimizer seeds: 5 per method.
  - Report 95% confidence intervals everywhere and never claim a win inside overlapping intervals.

### 10.8 Theory-check experiment
2D point-mass "insertion" with a parameterized funnel, where the policy family is defined analytically:
- noise on the approach direction drawn from a chosen low-rank covariance
- controllable conflict (some policies biased left, some right)

Use it to check:
- **T1:** transfer gap versus n
- **T2:** sample cost versus r
- **T3:** κ predicts the failure of worst-case improvement

Runs on CPU in minutes.

### 10.9 Additional analyses
- Visualize the learned fixtures (they should look like sensible engineering).
- Show which failure modes each design removes (failure categories from trajectories).
- Sensitivity heatmaps per policy and algorithm.
- Effect of n (number of design policies) on held-out gain, compared with the T1 prediction.

---

## 11. Minimal viable experiment and go/no-go gates

### MVE (target: by Dec 15)
1. T1 with a parameterized funnel (5 parameters).
2. Train 8 PPO policies; select checkpoints at 20–70% success.
3. Measure the sensitivity vector of each policy at `e0` (paired finite differences).
4. Tune the funnel on 5 policies (simple CMA-ES is fine here); test on the other 3.
5. Run the integrity tests.

### Gate G1 (Dec 15): is there a paper?

| Result | Decision |
|---|---|
| Mean pairwise sensitivity cosine ≥ 0.4 **and** held-out gain ≥ +10 pp with no held-out policy worse by > 5 pp **and** integrity passes | **GO.** Full plan as written. |
| Aligned sensitivities but weak transfer (+3 to +10 pp) | **GO with caution.** Check checkpoint selection and parameter ranges; re-test by Dec 18. |
| Sensitivities unaligned (cosine < 0.2) or transfer ≤ 0 | **PIVOT.** Paper becomes "When can the environment substitute for the policy?" T3 leads; characterize limits empirically. Record as a decision. |

### Gate G2 (Dec 21)
The sensitivity matrix over 12+ design policies across ≥ 2 algorithms has top-3 energy ≥ 70% on T1. If not, the paper keeps T1/T3 and drops the T2 claim.

### Gate G3 (Jan 5)
SSEO beats the best generic baseline on held-out `Δ` at equal budget on ≥ 2 of 3 tasks. If not, reframe SSEO as "competitive and transferable", and the paper leans on theory and transfer findings.

---

## 12. Timeline (Dec 9, 2026 → Jan 22, 2027)

Owners: **R** = Rishabh, **CC** = Claude Code, **CX** = Codex. Task IDs refer to `docs/TASKS.md`.

### Week 1 — Dec 9–15: Setup and MVE
- R: create repo; add these files; set up ICON Lab GPU access; check the ICML CFP update (announced by Dec 15).
- CC + CX: simulator spike (D-007), half a day each on the same checklist, then compare.
- CC: T1 environment with parameterized funnel; integrity tests; evaluation harness with paired seeds.
- CX: PPO training script plus cluster job scripts; train 8 PPO policies on T1; checkpoint selection.
- CC: MVE analysis (sensitivity vectors, transfer test).
- **R: Gate G1 (Dec 15).**

### Week 2 — Dec 16–22: Population and structure
- CX: SAC on T1; demos; BC and Diffusion Policy on T1; policy registry.
- CC: T2 environment and integrity tests; sensitivity-matrix analysis tools (SVD, cosine, κ̂).
- R + CC: T1 and T4 proof drafts in `docs/theory/`.
- **R: Gate G2 (Dec 21).**

### Week 3 — Dec 23–29: Algorithm and baselines (holiday-light week)
- CC: SSEO implementation plus unit tests.
- CX: baselines (random, coordinate descent, CMA-ES, BO, worst-case, MGDA, per-policy); budget-matching harness.
- CX: T2 policy population; T3 environment if time allows.
- R + CC: T2 proof.
- Cross-review: CX reviews SSEO; CC reviews the baselines and the budget accounting.

### Week 4 — Dec 30 – Jan 5: Full experiments
- **R: all authors' OpenReview profiles by Dec 31.** Settle the author list and confirm lab approval and acknowledgement for GPU use.
- CX: T3 population; run all methods × tasks × 5 optimizer seeds (design and validation only).
- CC: theory-check experiment (Section 10.8); figures pipeline.
- R + CC: T3 proof attempt.
- **R: Gate G3 (Jan 5).** Then record the unseal decision and run the final test-set evaluation (incl. LOAO).

### Week 5 — Jan 6–12: Analysis and full draft
- CC: all figures and tables from results; ablations; paper draft in `paper/`.
- CX: ablation runs; fine-tuning reference baseline; reproducibility scripts.
- R: write the intro and theory sections; full draft by **Jan 11**; final abstract by **Jan 12**.
- An internal read by someone in the lab (R arranges).

### Jan 13–14: Abstract submission
- Title, abstract, final author list (it can't change after this, except order), contribution type **General**, reciprocal reviewer.

### Jan 15–22: Polish and submit
- Appendix proofs complete; limitations; impact statement; AI disclosure statement.
- Anonymization check (no names, no links to the public repo; use an anonymized code mirror).
- Reproduce headline numbers from a clean checkout.
- **Submit by Jan 21** (one-day buffer before Jan 22, 11:59 PM AoE).

---

## 13. Compute plan

- **Hardware.** ICON Lab GPUs (assume 1–2 at a time) plus CPU cores for MuJoCo fallback and the theory-check runs.
- **Estimates (replace after Week 1 timing).**
  - Training: 24 policies × 3 tasks × ~1–3 GPU-hours ≈ 70–220 GPU-hours
  - Design optimization and evaluation: ~50–150 GPU-hours
  - **Total: roughly 150–400 GPU-hours.** If that is too much, cut T3 or reduce populations to 16 per task.
- **Job rules.**
  - Agents write job scripts in `scripts/cluster/` with estimated GPU-hours in a header comment.
  - **Only Rishabh submits jobs.** Agents never submit cluster jobs or use lab resources directly.
  - Every run writes its config, git hash, seed list and output path to `experiments/registry.csv`.
- **Storage.** Checkpoints and raw results live outside git (`checkpoints/`, `results/` are gitignored). Small summaries (CSV/JSON) are committed.
- **Lab etiquette.** Follow ICON Lab's GPU rules. Acknowledge lab compute in the paper.

---

## 14. Repository structure

```
funnel/
├── AGENTS.md                 # binding rules for ALL agents (Codex reads this natively)
├── CLAUDE.md                 # imports AGENTS.md for Claude Code (+ Claude-specific notes)
├── README.md                 # public overview (no "ICML submission" wording)
├── pyproject.toml
├── configs/
│   ├── tasks/                # T1/T2/T3 env + fixture parameter ranges
│   ├── policies/             # training configs per algorithm
│   ├── optimizers/           # SSEO + baselines
│   └── splits/               # design / validation / test (sealed) policy lists
├── funnel/                   # python package
│   ├── envs/                 # task wrappers
│   ├── fixtures/             # parameterized fixture geometry + cost C(e, e0)
│   ├── training/             # PPO, SAC, BC, Diffusion Policy wrappers
│   ├── eval/                 # paired-seed evaluation, statistics
│   ├── optim/                # sseo.py, baselines/
│   ├── analysis/             # sensitivity, SVD, conflict score, plots
│   └── toy/                  # theory-check point-mass system
├── scripts/
│   ├── train/  eval/  cluster/
│   └── eval/final_eval.py    # the ONLY way to evaluate sealed test policies
├── experiments/
│   ├── registry.csv          # append-only log of every run
│   └── policies.csv          # frozen policy registry (hash, algo, seed, baseline success)
├── tests/                    # incl. test_integrity.py
├── paper/                    # LaTeX (ICML 2027 style files)
├── docs/
│   ├── PLAN.md               # this file
│   ├── STATUS.md             # current state (always up to date)
│   ├── DECISIONS.md          # every decision Rishabh makes (append-only)
│   ├── TASKS.md              # task board with owners
│   ├── log/                  # one file per agent session
│   ├── reviews/              # cross-review notes
│   └── theory/               # proof drafts
├── checkpoints/   (gitignored)
└── results/       (gitignored)
```

---

## 15. How Rishabh, Claude Code, and Codex collaborate

The full, binding rules are in `/AGENTS.md`. This section explains the design.

### 15.1 The problem being solved
Two agents work in the same repo but don't share memory. Rishabh might make a decision while talking to Claude Code, and Codex would never hear about it. The fix: **the repo itself is the shared memory.** Anything that matters is written to a small set of files that both agents must read at the start of every session and update at the end.

### 15.2 Shared-memory files

| File | Purpose | Who writes | Rule |
|---|---|---|---|
| `AGENTS.md` | Working rules for all agents | Rishabh (agents propose edits) | Codex reads it automatically; `CLAUDE.md` imports it for Claude Code |
| `docs/PLAN.md` | The plan (this file) | Rishabh | Changes only via a recorded decision |
| `docs/DECISIONS.md` | Every decision Rishabh makes | Whichever agent he told | **Append-only.** Written *immediately*, before any code |
| `docs/STATUS.md` | Current state of the project in one page | Any agent at session end | Always reflects reality; "last updated by/at" at top |
| `docs/TASKS.md` | Task board: ID, owner, status, files touched | Any agent | Claim a task before starting it |
| `docs/log/*.md` | One file per agent session | The agent that ran the session | Separate files, so the two agents never edit the same log |
| `docs/reviews/*.md` | Cross-review notes | The reviewing agent | One file per review |
| `experiments/registry.csv` | Every run ever launched | Whoever writes or launches it | Append-only; every number in the paper traces to a row |

### 15.3 How a decision made in one tool reaches the other
1. Rishabh tells Claude Code (or Codex) something like "use ManiSkill3" or "drop T3."
2. That agent **immediately** appends an entry to `docs/DECISIONS.md` (ID, date, what was decided, why, consequences, which files/tasks it affects), then updates `docs/TASKS.md` and `docs/STATUS.md` if needed.
3. The next time either agent starts a session, it reads `DECISIONS.md` (start-of-session ritual) and works from the latest decisions.
4. If an agent notices a conflict between a decision and the code or plan, it stops and asks Rishabh. It never silently picks one.

### 15.4 Default division of labour (a starting point; Rishabh can reassign)
- **Rishabh:** all decisions; theory proofs; launching GPU jobs; reviewing and committing; writing intro and theory; final say on everything.
- **Claude Code:** environments and fixtures; integrity tests; evaluation harness and statistics; SSEO; analysis and figures; paper LaTeX; proof drafting help.
- **Codex:** training pipeline and the policy population; cluster job scripts; baselines; budget matching; reproducibility scripts.
- **Cross-review ("two-key rule").** Anything that produces paper numbers (evaluation harness, statistics, SSEO, baselines, budget accounting) is reviewed by the *other* agent before its results count. For the evaluation harness, the reviewer independently re-computes success rates on a sample of runs and checks that they match.

### 15.5 Avoiding collisions
- **Claim before you start.** An agent marks a task `in_progress` with its name in `docs/TASKS.md` before editing code for it.
- **File ownership by task.** The files a task touches are listed in the task. Don't edit files listed under the other agent's `in_progress` task.
- **Separate logs.** Session logs are separate files, so they never conflict.
- **Optional git worktrees** for heavy parallel work (e.g. `../funnel-cc` and `../funnel-cx` on their own branches). Rishabh merges.

### 15.6 Git and authorship
- **Agents never commit, push, merge, or rebase.** Rishabh does all git operations.
- **No sign of AI authorship in code or history:** no co-author trailers, no "generated with" lines, no tool names in source code, the README, paper files or commit messages. The collaboration files (`AGENTS.md`, `CLAUDE.md`, `docs/`) are the only place the agents are named.
- AI use is disclosed in the paper's AI Disclosure Statement as ICML requires. That's separate from the repo.

### 15.7 Prompt templates for Rishabh
- **Start a session:**
  "Start-of-session ritual per AGENTS.md, then work on T-0XX."
- **Record a decision:**
  "Decision: … Record it in DECISIONS.md now, update TASKS/STATUS, then continue."
- **Hand off to the other agent:**
  "Write a handoff in your session log for [Codex/Claude Code]: what's done, exact commands to reproduce, what's next, open questions."
- **Ask for a cross-review:**
  "Review T-0XX per the two-key rule. Write findings to docs/reviews/. Don't change the code, only report."
- **Sync check (when switching tools):**
  "Read STATUS, DECISIONS (last 10), TASKS, and the latest logs. Tell me in 5 lines what changed since your last session and what you'll do next."

---

## 16. Paper plan

### 16.1 Outline (8 pages)

| Section | Pages | Content |
|---|---|---|
| 1. Introduction | 1.0 | Policies change, environments persist; the transfer question; Figure 1; contributions |
| 2. Problem setup | 0.75 | Section 6 formalism; integrity constraints; the train/held-out protocol over policies |
| 3. Theory | 1.75 | T1, T2, T3 (+ T4 as a remark); assumptions; proof sketches (full proofs in the appendix) |
| 4. Method | 1.0 | SSEO with pseudocode |
| 5. Experiments | 2.75 | Setup; RQ1–RQ4 results; ablations; theory-check |
| 6. Related work | 0.5 | Section 5 condensed |
| 7. Limitations and conclusion | 0.25 | Simulation only; i.i.d. policy assumption; passive fixtures only |
| Impact statement | — | Separate section, not counted |
| AI disclosure statement | — | Not counted |
| Appendix | unlimited | Proofs; environment details; all hyperparameters; extra results; integrity-test results |

### 16.2 Figures
1. **Concept figure:** the same funnel catches the errors of many different policies; a per-policy design overfits.
2. **Shared structure:** the sensitivity matrix (policies × parameters) and singular-value spectrum (RQ1).
3. **Transfer:** held-out improvement per policy, design versus held-out versus LOAO (RQ2).
4. **Efficiency:** held-out `Δ` versus episodes, SSEO versus baselines (RQ3).
5. **Limits:** κ̂ versus achievable worst-case improvement (RQ4), plus the theory-check curves.
6. **Learned fixtures:** renders of the final designs.

### 16.3 Draft abstract (numbers in brackets are placeholders until results exist)
> Learned robot policies are retrained frequently, while the physical environments they operate in are not. We study **transferable environment design**: given a finite sample of frozen policies drawn from a training distribution, find a physical modification that improves *new* policies from that distribution. We introduce FUNNEL (Fixtures that Narrow the Noisy Errors of Learned policies). Treating policies as data, we prove generalization bounds for environment design across agents that depend on the rank of policies' shared environmental sensitivity rather than the number of design parameters, and we characterize when conflicting policy behaviours make transfer impossible. Our algorithm, Shared-Sensitivity Environment Optimization, estimates shared beneficial directions from paired rollouts and optimizes worst-case policy improvement. On three contact-rich manipulation tasks, environments designed from [N] policies improve held-out policies, including those trained by unseen algorithms, by [X] percentage points, using [Y]× fewer rollouts than standard black-box optimization.

---

## 17. ICML 2027 compliance checklist
(From the official Call for Papers. **Re-check the page after Dec 15**, when process updates are due.)

- [ ] OpenReview profiles for all authors (suggested by Dec 31, 2026)
- [ ] Abstract by Jan 14, 2027, 11:59 PM AoE; full paper by Jan 22, 2027, 11:59 PM AoE (no extensions)
- [ ] Author list final at the abstract deadline (only reordering allowed after)
- [ ] Contribution type: **General**
- [ ] Reciprocal reviewer designated for the submission
- [ ] Official ICML 2027 style files; main paper ≤ 8 pages (references, impact statement and appendices unlimited)
- [ ] Impact statement in its own section after the main text, before references
- [ ] AI Disclosure Statement for substantive generative-AI use (ideation and coding assistance likely count; routine editing is exempt)
- [ ] Fully anonymized: no names, no lab name, no link to the public repo; use an anonymized code mirror
- [ ] Never describe the work as an ICML submission in public (README, talks, social media) during review
- [ ] Claims supported by reproducible experiments and sound theory, positioned against prior work (the review criteria)
- [ ] Abstract and Figure 1 make the ML contribution obvious (to pass the new first-stage area-chair screen)

---

## 18. Risks and fallbacks

| Risk | Sign | Fallback |
|---|---|---|
| No shared structure across policies | G1/G2 fail | Pivot to the limits paper (T3 + empirical characterization of when the environment can or cannot substitute for the policy) |
| Policies train too slowly | Week-1 timing | Use easier tasks (PushCube first), state observations only, fewer policies (16 per task) |
| Fixture solves the task by itself | Integrity test fails | Tighten the parameter box; integrity check inside the optimizer as a hard constraint |
| Customizing geometry in ManiSkill3 is painful | Spike result | robosuite/MuJoCo on CPU (D-007) |
| GPU access limited | Queue times | Reduce population sizes; drop T3; run the toy and MuJoCo work on CPU |
| A very close paper appears | Literature monitoring (T-031) | Reposition around transfer + theory; cite and compare directly |
| Theory doesn't close | By Jan 5 | Keep T1 + T4 (low risk); present T2/T3 as conjectures with strong empirical support |
| Deadline pressure | Gate G3 slips | Cut T3; cut LOAO to one direction; keep the core held-out transfer result |
| "Simulation only" criticism | Reviews | State it as a limitation; optional real 3D-printed funnel demo later (not needed for submission) |

---

## 19. Non-goals
- No LLMs or VLAs, and no language-model-based planning, anywhere in the method or experiments.
- No skill composition and no recovery-policy learning (these overlap with other ongoing work).
- No changes to policy weights, rewards, success detectors, or the robot.
- No real-robot experiments required for the submission.
- No active fixtures (motors, sensors).

---

## 20. Glossary
- **AoE:** Anywhere on Earth (UTC−12), the deadline time zone.
- **CRN / paired rollouts:** evaluating two designs with the same random seeds so their difference is less noisy.
- **CVaR_α:** average over the worst α-fraction of outcomes.
- **Design / validation / test set:** splits of the *policy* population, not of data.
- **κ (conflict score):** best achievable worst-case directional improvement; negative means no small change helps everyone.
- **LOAO:** leave-one-algorithm-out transfer test.
- **Sensitivity `g_π`:** gradient of a policy's success rate with respect to environment parameters.
- **SSEO:** Shared-Sensitivity Environment Optimization (our algorithm).
- **pp:** percentage points of success rate.
