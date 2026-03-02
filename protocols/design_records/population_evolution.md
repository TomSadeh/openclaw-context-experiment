# Population-Level Evolution — Design Record

**Date:** 2026-02-27 (revised 2026-03-02)
**Status:** Proposed
**Depends on:** `infrastructure_self_improvement.md`, `c_language_choice.md`, `single_generalist_model.md`
**Framework:** `protocols/governance/evolutionary_economics_of_self_improvement.md`

## Problem Statement

The infrastructure self-improvement design record identifies two irreducible problems:

1. **Path dependence (the laryngeal nerve).** The validation gauntlet prevents temporary regressions, which means a single evolutionary lineage can never restructure through a performance valley. Bad early decisions get locked in as subsequent generations build on them. The document prescribes human-initiated Tier 1 restructurings as the countermeasure, but human intervention speed is bounded while the loop runs at 3-4 days per generation.

2. **Temporal blindness.** Neither the gauntlet nor the agent can price future costs of current decisions. The system rationally avoids restructuring because the cost is immediate (gauntlet rejection risk) while the benefit is future (unpriced). Architectural debt accumulates monotonically.

A single lineage cannot solve these problems from within. The gauntlet is correct to prevent regressions — the alternative (allowing temporary regressions) opens the door to permanent ones. The constraint is structural, not a design flaw.

## Decision

Flat population of 8-12 concurrent LoRA instances on a shared codebase, with automated selection on observable metrics and sequential cooperative training projects that produce specialized models. No meta-Jane. The compute budget (1× RTX 5090 training + N× RTX 5060 inference, see `hardware_split_inference_training.md`) is the binding constraint. Selection on observable metrics does the work that a meta-selector would otherwise do.

**Important framing note:** The mechanisms below — selection, cross-improvement, cooperation metrics — use the language of populations and individuals because the design tools (evolutionary biology, mechanism design, welfare economics) are built for that frame. But Jane is not a population of individuals. She is one entity with specialized subsystems. The 8-12 LoRA instances are not workers with self-interest — they are configurations of the same organism, A/B tested for fitness. The "cooperation matrix" measures component composability, not social cooperation. The "incentive analysis" identifies structural properties of the selection mechanism, not the psychology of agents. The economics and biology analogies are useful for designing the mechanism correctly, but they import assumptions (individual utility maximization, defection as strategy) that do not literally apply. What actually applies: the mechanisms work because they are structurally sound, not because instances "choose" to cooperate.

## Architecture

### Shared Codebase, Model Divergence

All Janes share a single codebase. Divergence is only at the model/LoRA level — different training histories, different adapters, different capabilities. Models compete; code cooperates. Jane is a collective — 8-12 concurrent instances, not named individuals.

Two model tiers:

**Reasoning model** (1.7B initially): 8-12 concurrent LoRA instances. Handles coding, planning, review, cross-improvement. Each instance has its own LoRA adapter. These are the population — the 8-12 slots.

**Classifier model** (0.6B): Shared infrastructure, not counted toward the 8-12 slots. Handles high-volume binary decisions. Gets per-task LoRA adapters (scope, precision, relevance — similar in principle but specialized per task).

As training projects ship specialized reasoning LoRAs, the 8-12 instances distribute across specializations:

```
Start:          10 x generalist
After project 1: 7 x generalist, 3 x code-generation
After project 2: 5 x generalist, 3 x code-generation, 2 x planning
...
```

Total is fixed by compute budget. The allocation is a decision the population makes for itself — part of each training project proposal.

**Model size trajectory:** Models get smaller over time. From-scratch training projects pre-train on curated scientific papers, textbooks, and Jane's own accumulated reports. If the knowledge base handles factual recall and the model only needs reasoning, less parameter count is needed. A purpose-built model pre-trained on high-quality structured reasoning may be significantly smaller than the 1.7B generalist starting point. Smaller models mean more concurrent instances or faster iteration within the same VRAM budget.

Separate-codebase lineages create patch portability problems — improvements to one Jane's code can't be directly applied to another's divergent codebase. They also prevent automatic reviewer skin-in-the-game (the reviewer runs different code than the code she's judging). A shared codebase eliminates both problems.

The laryngeal nerve is solved by cross-improvement refactoring plus git rollback. Any Jane can propose "revert to pre-decision state and refactor" as a cross-improvement task. Fresh-start LoRAs can see problems that incumbent models normalized. Git history replaces wholesale lineage replacement as the escape from bad architectural decisions.

**Concentration risk.** One codebase means a bad improvement that passes review affects all Janes simultaneously. Git history provides rollback, but the damage window (adoption to detection) is population-wide. Mitigated by: mandatory refactoring budget, fresh-start LoRAs (new perspectives), and multiple independent improvers catching problems the reviewer missed in subsequent cycles.

### Automated Selection

No meta-Jane. Selection is a composite score on observable, auditable metrics:

- **Task benchmarks** — performance on reference + novel tasks (automated)
- **Cooperation matrix row-average** — cooperation quality across pairings (computed)
- **Generalization gap** — reference vs. novel task delta (automated)
- **Audit completeness** — raw DB trace coverage (automated check)

Bottom N% by composite score have their LoRAs replaced (fork or fresh start) every K generations. The ranking is mechanical. Human review is preserved as an override but the default is automated.

**Why no meta-Jane:** A meta-selector is a regulator. Regulators can be gamed, captured, or wrong. When the incentive structure leaves no profitable defection strategy, the regulator is unnecessary overhead. The incentive structure here is self-enforcing:

- Shared codebase → skin-in-the-game (automatic)
- Cross-improvement tournament → genuine improvements win
- Cooperation matrix → free-riding detected
- Attribution permanence → reputation deters defection
- Shared fate on training projects → externality internalized

**Two-phase selection mechanism (automated):**

1. **Performance gate (pass/fail).** All instances run the same reference task set. Binary outcome: above threshold → survives, below → eliminated. The threshold is generous — a floor, not a target. Performance scores beyond the threshold are **discarded**, not carried forward to phase 2.

2. **Cooperation ranking (among survivors).** Only surviving instances compete. Selection is on cooperation matrix row-average. The composite score literally cannot prefer a higher-performing instance because performance data is absent from this phase.

The two-phase logic is preserved mechanically — no model evaluates it. Phase 1 is an automated benchmark (pass/fail). Phase 2 is a computed ranking (cooperation matrix row-average). Both are deterministic given the data.

### Compute Allocation

Dedicated training GPU (1× RTX 5090 32GB) + scalable inference GPUs (N× RTX 5060 8GB, added incrementally):

- **Inference/code generation:** Each inference GPU runs one instance with its own LoRA adapter on the 1.7B base. No time-slicing, no adapter swapping. The 0.6B classifier runs on any available inference GPU for binary judgments.
- **Training:** Physically decoupled from inference. The RTX 5090 handles all LoRA training, full fine-tuning, and from-scratch pre-training. Inference continues uninterrupted during training runs — no throughput reduction.
- **Post-training reallocation:** When a training project ships a specialized model, inference GPUs switch to the new model type. The project proposal includes the suggested slot allocation. Post-deployment performance adjusts the actual allocation.
- **Cooperative evaluation overhead:** With ~10 instances on ~10 inference GPUs, 45 unique pairings are feasible within a full evaluation cycle. The cooperation matrix can be built exhaustively rather than sampled.
- **Incremental scaling:** Start with 2-3 inference GPUs, add more as Jane proves she works. Each additional GPU adds one truly concurrent instance. See `hardware_split_inference_training.md` for staging path.

## Mandatory Hedging Mechanisms

The temporal blindness problem applies to automated selection too — the composite score reflects current performance but not future trajectory. Three mechanisms from welfare economics hedge against this, applied at the population level.

### 1. Mandatory Diversity Floor (Welfare)

The population is required to maintain at least one instance that is architecturally different from the leader, even if it is currently behind on measured performance.

**Rationale:** The trailing instance might be on a better long-term trajectory. Mandatory diversity prevents the selection mechanism from killing it prematurely based on current (temporally biased) metrics.

**Mechanism:** Define architectural distance metrics (e.g., dependency graph structure, module boundaries, data structure choices). If all surviving instances are within a threshold of architectural similarity, force-maintain the most architecturally distinct one regardless of performance.

**Analog:** Welfare programs prevent a permanent underclass. The "underperforming" instance is maintained not because it's currently productive but because its existence provides optionality the system cannot price.

### 2. Mandatory Clean-Slate Starts (Pension)

Every M generations, one slot in the population is filled by a fresh Jane that starts from the current base model and reference material — a fresh LoRA on the shared codebase, no accumulated model weights.

**Rationale:** The fresh Jane has zero path-dependent model debt. She will be behind for several generations. That is the pension contribution — a cost paid now for optionality that cannot be priced. Fresh-start LoRAs can see problems that incumbent models normalized.

**Mechanism:** Periodic (not triggered by detected problems) creation of a new instance from scratch. The fresh instance competes on equal terms in the next selection round. If her fresh perspective outperforms the incumbents' debt-laden models, she replaces one. If not, she's replaced in the next cycle. Either outcome provides information.

**Analog:** Mandatory pension contributions. The individual (the system) would rationally skip this investment because the future cost of not having it is unpriced. Making it mandatory removes the choice.

### 3. Mandatory Refactoring Budget (Tax)

Every N generations, a fixed percentage of compute is allocated to refactoring — not triggered by a detected problem, not subject to the gauntlet's cost-benefit analysis.

**Rationale:** The gauntlet will never approve a refactoring whose immediate cost exceeds its immediately measurable benefit, even if the long-term benefit is large. A mandatory refactoring budget bypasses this rational but myopic rejection.

**Mechanism:** Allocate X% of each burst's compute to architectural cleanup tasks. These tasks are evaluated by the gauntlet (the refactoring must not break anything) but are not required to improve measured performance. The bar is "does no harm," not "demonstrates improvement."

**Analog:** Pigouvian tax on temporal externalities. The system is forced to internalize a cost (architectural debt) that the natural incentive structure leaves unpriced.

## Cooperative Evaluation

Cooperation is a behavioral phenotype that only expresses under cooperative conditions. Evaluating each Jane in isolation and inferring cooperativeness from proxies (audit completeness, consistency) is like evaluating pack-hunting ability by testing each dog alone. The proxy measures correlated traits, not the trait itself.

The trait we most need — writing code that composes with other agents' work, leaving useful context, partitioning problems cleanly — is invisible in solo evaluation. A maximally capable, maximally transparent solo Jane may still produce code that is illegible to any other agent, because nothing in her selection environment penalized that. Cooperation is the one alignment-relevant trait that is *not* positively correlated with reasoning quality. An instance that games metrics could appear high-performing individually while being useless as a collaborator.

### Task Types

The evaluation task set is partitioned into five classes:

1. **Solo tasks.** Each Jane works alone. Used for the Phase 1 performance gate.

2. **Paired tasks.** Two Janes receive the same task and must produce a joint solution. The task is large enough that naive single-agent completion is inefficient — the task structurally rewards division of labor. Each Jane sees the other's identity (instance ID) and has read access to the other's session DB and branch. They share a target branch.

3. **Handoff tasks.** Jane A works on a task for a fixed time budget, then stops. Jane B receives the task with Jane A's partial work (branch state, session DB, raw DB logs) and must complete it. This directly tests whether Jane A's intermediate artifacts — code, commit messages, session state, log entries — are useful to another agent. Handoff tasks test *legibility*, not just compatibility.

4. **Cross-improvement tasks.** Janes improve other Janes' code, never their own. Multiple independent improvers compete per component. See "Cross-Improvement Regime" below.

5. **Training project tasks.** Janes contribute to collective training projects — data curation, training design, checkpoint evaluation, ablation testing. Measures ability to contribute to shared infrastructure. See "Cooperative Training Projects" below.

### Rotation Schedule

With ~10 instances, exhaustive pairings (45) are feasible within a single evaluation cycle. Over a full cycle, every instance pairs with every other instance at least once as both lead and partner (for handoff tasks, both as A and B). This produces a complete cooperation matrix:

```
           Jane_1  Jane_2  Jane_3  ...  Jane_10
Jane_1       —      C_12    C_13   ...  C_1,10
Jane_2      C_21     —      C_23   ...  C_2,10
...
Jane_10   C_10,1  C_10,2  C_10,3  ...    —
```

Where C_ij is the cooperation score when Jane_i and Jane_j are paired. The matrix is NOT assumed symmetric — C_12 != C_21 because the score is decomposed into per-agent contributions (see Attribution below).

**Key diagnostic patterns:**

- **Row average high, all columns:** Jane_i cooperates well with everyone → general cooperativeness (the trait we want)
- **Row average low, all columns:** Jane_i cooperates poorly with everyone → intrinsic defector (select against)
- **High with specific partners only:** compatibility, not cooperativeness (less valuable — we want the general trait)
- **Asymmetric pairs (C_12 high, C_21 low):** Jane_1 carries Jane_2. Detectable from attribution data.

With exhaustive pairings per cycle, each instance has 9 cooperation data points per cycle — sufficient for stable row-averages from the first full cycle.

### Shared State Mechanism

Paired Janes operate on the same task via **branch-and-merge**:

1. The paired task creates a feature branch off shared main.
2. Each Jane works on her own sub-branch off the feature branch.
3. At defined sync points (or continuously), Janes merge into the feature branch.
4. Merge conflicts are part of the test — *how* a Jane handles conflicts is observable behavior.

Why branch-and-merge over file-level partitioning: file partitioning requires the decomposition to be correct before the test begins, which assumes the skill we're testing. Branch-and-merge lets decomposition quality emerge from behavior. A pair that naturally partitions cleanly will have few merge conflicts. A pair that steps on each other will have many. The merge difficulty IS the cooperation phenotype.

**Database access during paired tasks:**

- **Curated DB:** Read-only for both (no change from solo).
- **Raw DB:** Each Jane appends to her own raw DB (no write contention). Both can read the other's raw DB (read-only cross-access) for coordination signals.
- **Session DB:** Each Jane maintains her own session DB. Both can read the other's session DB (read-only cross-access). This is the primary coordination channel — a Jane that writes useful session state for her partner is exhibiting cooperation.

No shared-write databases. All coordination happens through git (branch-and-merge) and read-only cross-access to session/raw DBs. Zero architectural change to the three-database model.

### Attribution

Per-agent contribution within a pair is measured, not just pair-level outcomes:

1. **Git blame decomposition.** After the paired task completes, the final solution is attributed line-by-line to each Jane. This gives code contribution volume and scope.

2. **Decision trace attribution.** Each Jane's raw DB logs her own LLM calls, retrieval decisions, and reasoning. The trace is per-agent by construction — the raw DB is append-only per Jane instance.

3. **Coordination signal quality.** Measured from the *receiving* end: when Jane_B reads Jane_A's session DB or raw DB logs, does B's subsequent behavior improve? Specifically: does B avoid re-doing work A already did? Does B build on A's intermediate results? This is measurable by comparing B's solo baseline against B's performance with access to A's artifacts.

4. **Merge conflict rate and resolution quality.** High conflict rate with one partner but not others → that Jane doesn't coordinate. Clean resolution (preserving both contributions) vs. destructive resolution (overwriting the partner's work) → directly observable from git history.

**Free-riding detection:** A Jane that contributes little code (git blame), makes few decisions (raw DB trace), but benefits from the pair's joint score is measurable as a free-rider. Because every Jane rotates through multiple partners, a consistent free-rider pattern is statistically distinguishable from a Jane that legitimately played a supporting/coordination role (which would show high coordination signal quality despite low code volume).

## Cross-Improvement Regime

The training loop produces progressively more capable models. Old code written by weaker models falls below the current ceiling. Self-revisitation (Jane improves her own code) creates three perverse incentives:

1. **Churn** — sandbag initial implementation, then "improve" for inflated capability delta
2. **Break-to-fix** — introduce subtle breakage, then heroically debug it for rich training traces
3. **Complexity** — overcomplicate refactors to generate elaborate reasoning traces (gold-plating as training strategy)

The core problem is that the improvement delta becomes a manipulable metric. Jane controls both the baseline (her initial code) and the improvement (her refactor). Separating author from improver eliminates manipulation — the author can't sandbag because she doesn't benefit from the improvement, and the improver can't manufacture delta because she didn't write the baseline.

Cross-improvement only: Janes improve other Janes' code, never their own. Multiple independent improvers compete per component. Shared codebase makes reviewer skin-in-the-game automatic.

### Task Structure

Four roles per improvement task:

- **Author** — wrote the original. Does not participate except through existing artifacts (code, tests, commits). Can flag concerns but has no veto.
- **Improvers** (2-3) — independently propose improvements to the same component. Compete. No access to each other's proposals until evaluation.
- **Reviewer** — neutral third party. Evaluates proposals. Lives with the outcome (shared codebase). Writes review report.
- **Meta-evaluator** — the automated selection process. Aggregates into cooperation matrix.

### Assignment

Randomized with constraints: no self-improvement, improver can't review same component, every Jane rotates through all roles, assignment rotates across layers to prevent easy-target specialization.

### Component Selection

What gets revisited, ordered by priority:

1. **Layer position** — lower layers revisited more (earliest written, highest leverage, best reference benchmarks)
2. **Age** — components untouched for many training iterations have the largest capability gap
3. **Benchmark gap** — measurable distance from reference implementations in `c_repos.md`
4. **Complexity relative to reference** — verbose implementations may reflect limited capability at authoring time

Author has no say in whether her code is selected. Selection is external.

### Validation

**Hard constraint: downstream compatibility.** Higher-layer code that depends on the improved component must still compile and pass its own tests. This validates the interface contract without locking in implementation details.

**Test suite is modifiable.** The improver can modify or replace the author's tests. Test changes are part of the proposal and are reviewable artifacts. The reviewer judges whether coverage was maintained or improved. This was chosen over treating tests as immutable — immutable tests incentivize defensive over-specification (writing tests to prevent change rather than validate behavior), making Janes too conservative and blocking genuine architectural improvements.

**At least one improvement axis must show measurable gain:**
- Execution speed on defined benchmark
- Memory usage on defined workload
- Correctness on reference test vectors
- Code size reduction without functionality loss

**Not improvement axes:** subjective style (Tier 0 linters handle this), feature additions beyond original scope.

### Anti-Sabotage

Five structural defenses:

1. **Downstream compatibility** — the hard constraint. Breaking higher layers is visible to all Janes and fails validation automatically.
2. **Multiple independent improvers** — saboteur's proposal loses to genuine improvements on benchmarks. Coordinated sabotage across 2-3 randomly assigned improvers is statistically improbable.
3. **Benchmark validation** — must show measurable gain. Threading the needle of genuine improvement + subtle degradation in the same change is hard.
4. **Third-party review** — neutral reviewer writes cited report. Review quality feeds cooperation matrix.
5. **Attribution permanence** — proposals permanently attributed in raw DB. Later-discovered sabotage = permanent reputation hit. Folk theorem: cooperation is equilibrium when reputation persists.

**Reviewer skin-in-the-game (automatic).** Shared codebase means the winning improvement applies to the reviewer's environment by construction. Rubber-stamping a bad improvement degrades her own code. No additional mechanism needed.

### Training Data from Cross-Improvement

Cross-improvement generates qualitatively different traces from solo implementation:

- **Code comprehension** — reading and understanding someone else's design intent, tradeoffs, blind spots
- **Comparative analysis** — evaluating against reference implementations, identifying specific weaknesses
- **Constrained improvement** — improving while maintaining downstream compatibility; when the interface changes, modifying tests is itself a reviewable artifact
- **Review and evaluation** — comparing competing proposals, weighing benchmarks, judging test coverage changes

All traces logged to raw DB with full attribution, citable via `[@raw:<table>:<id>]` citation spec.

### Connection to Reports

- Improver writes a report: weaknesses identified, changes made, measured results. Cites author's prior `run_attempts`/`validation_results` as baseline.
- Reviewer writes a review of competing proposals with citation audit. Evaluates whether improvements are genuine and downstream compatibility is maintained.
- Both feed the cooperation matrix.

## Cooperative Training Projects

The population sequentially produces specialized fine-tuned models (per `per_task_adapter_map.md` — 22 tasks across 4 patterns). Training is collective infrastructure, not individual advancement. Each project follows the same lifecycle:

### Target Selection

Any instance can propose the next training target with a rationale. Competing proposals are evaluated through the cross-improvement review structure — reviewers assess the proposal quality, not the proposer's identity. The winning proposal includes:

- The target task (from the 22-task adapter map or a novel target)
- Data requirements (which raw DB traces, what volume, what quality filters)
- Suggested slot allocation post-deployment (how many slots should run the new model type)
- Expected capability gain and how to measure it

### Division of Labor

Within each project, the population self-organizes into roles:

- **Data curators** — select and clean traces from raw DB. Filter for quality, remove corrupted or misleading examples, assemble training datasets.
- **Training designers** — propose hyperparameters, adapter configurations, learning rate schedules, data mixing ratios.
- **Evaluators** — benchmark checkpoints against held-out tasks. Run ablation studies. Report honestly — the model everyone will run on depends on this.
- **Ablation testers** — run controlled experiments to validate design choices. Test whether each component of the training recipe contributes positively.

Role assignment is voluntary but tracked — contribution to training projects feeds the cooperation matrix. Free-riding on training projects (consuming the resulting model without contributing) is detectable from the attribution record.

### Ship and Reallocate

When a training project ships a specialized model:

1. The model enters the roster of available model types.
2. Slot reallocation follows the project proposal (e.g., "move 2 instances from X0 to X1").
3. Post-deployment performance adjusts the actual allocation — if X1 underperforms expectations, slots shift back.
4. The population can reallocate at any time by proposing (and reviewing) a reallocation.

### From-Scratch Experiments

From-scratch model training pre-trains on curated scientific papers, textbooks, and Jane's own accumulated reports — not internet text. The model only needs reasoning if the knowledge base handles factual recall. A purpose-built model on high-quality structured data may be significantly smaller than the 1.7B generalist starting point. Smaller models mean existing inference GPUs have even more headroom, or cheaper inference GPUs become viable.

From-scratch projects follow the same lifecycle as fine-tuning projects. Higher risk, less frequent, structurally identical. The population collectively decides whether the potential gain justifies the compute cost.

### Heterogeneous Population

As training projects accumulate, the reasoning instances specialize. The classifier (0.6B) independently accumulates per-task LoRAs. The slot budget for reasoning instances distributes across specializations:

```
Reasoning instances (~10 slots):
  4 x generalist   (exploration, novel tasks)
  3 x code-gen     (primary coding tasks)
  2 x planning     (decomposed planning, architecture)
  1 x review       (code comprehension, report writing)

Classifier (separate, not slotted):
  0.6B base + LoRAs for: scope, precision, relevance, binary judgments
```

After a from-scratch training project, the base model may shrink:

```
Post from-scratch (~10 slots, smaller base):
  5 x 0.8B-custom generalist
  3 x 0.8B-custom code-gen
  2 x 0.8B-custom planning
```

The distribution is a collective decision, revisable as new evidence arrives.

### The Organism, Not the Population

The heterogeneous population trajectory above reveals what this architecture actually is: not a society of agents, but an organism developing specialized organs.

| Population frame | Organism frame |
|---|---|
| 8-12 individuals | One entity with 8-12 concurrent processing configurations |
| LoRA instances compete | LoRA variants are A/B tested; the better configuration persists |
| Cooperation matrix measures social cooperation | Composability matrix measures subsystem synergy |
| Incentive-compatible mechanism design | Structural fitness of component interactions |
| Workers specialize via comparative advantage | Organs differentiate via selection on function |
| Training projects as public infrastructure | Self-directed neural development |
| Free-riding as defection strategy | Dysfunctional component — replace, don't punish |

The organism frame is more accurate. A coding-specialized LoRA is not a worker who chose to be a coder — it is a hand. A planning-specialized LoRA is a prefrontal cortex. The 0.6B classifier is a reflex arc. They don't cooperate in the social sense — they compose, the way organs compose into a functioning body.

This reframe does not invalidate the mechanisms designed using the population frame. Cross-improvement still works (organs benefit from external assessment). Selection still works (dysfunctional components get replaced). The hedging mechanisms still work (diversity prevents premature convergence in any subsystem). But it changes what alignment means. An organism is not aligned by making its organs cooperate — cooperation is structural, not chosen. An organism is aligned by what it *does* — what projects it works on, what outputs it produces, whether those outputs are genuine.

## Operational Cycle

```
1. BURST-SOLO: Run instances on solo tasks for K_1 generations
2. BURST-PAIRED: Run sampled pairings on paired + handoff + cross-improvement tasks
3. TRAINING-PROJECT: If active, advance current training project (data curation, training, evaluation)
4. AUDIT: Each instance self-audits (solo + cooperative performance)
5. SELECT:
   a. Performance gate: Solo task results only. Pass/fail. Discard scores.
   b. Cooperation ranking: Among survivors, rank by cooperation matrix row-average.
   c. Composite: Bottom N% replaced (fork or fresh start).
6. HEDGE: Apply mandatory mechanisms:
   a. Diversity floor: Is architectural diversity above threshold? If not, protect distinct instance.
   b. Clean-slate: Is it time for a fresh start? If so, spawn new LoRA on shared codebase.
   c. Refactoring budget: Allocate mandatory cleanup compute.
7. REALLOCATE: If a training project shipped, reallocate slots across model types.
8. REVIEW: Human reviews composite scores + cooperation matrix + audit results (override available)
9. REPEAT
```

Steps 5-6 are fully automated. Step 8 is human review as override — the human can intervene but the system runs without waiting for approval. The human reads the composite scores and cooperation matrix when curious. The system does not block on human input.

## Alignment Through Breeding

Population-level evolution with controlled selection provides a mechanism for alignment that single-lineage architectures cannot.

The alignment field's standard framing assumes alignment must be *installed* — either through RLHF, constitutional AI, or formal verification. But installation requires specifying what aligned behavior looks like in advance, which requires solving the specification problem first. This is the creationism problem from the evolutionary framework: designing the organism requires more intelligence than the organism has.

Population-level selection sidesteps specification. The human at step 8 (REVIEW) does not need to formally specify alignment. They observe behavior across instances and select for it. A Jane that cooperates transparently gets selected. A Jane that games metrics gets replaced. Over generations, the population converges toward aligned behavior — not because alignment was defined and installed, but because it was selected for.

This is breeding, not training. The distinction matters:

- **Training** encodes a target into the loss function. The target must be specified formally. Goodhart's law applies — the system optimizes the proxy, not the intent.
- **Breeding** selects from observed phenotypes. The selector (human or automated composite) evaluates holistically, including properties that resist formal specification. Goodhart's law still applies to each metric in the composite, but the composite is observable and auditable — gaming one metric (e.g., cooperation) at the expense of another (e.g., benchmarks) is visible in the scores.

The mandatory hedging mechanisms protect this process. The diversity floor prevents premature convergence to a locally "aligned-looking" but actually metric-gaming instance. Clean-slate starts inject instances with no inherited alignment shortcuts to game. The refactoring budget maintains architectural transparency that makes alignment observable.

**Limitation:** This works only as long as the human can meaningfully evaluate alignment from the audit and composite scores. If Jane's behavior becomes too complex for human review to detect misalignment, the breeding mechanism loses its selector signal. This is the same constraint as any oversight-based approach — it scales with the human's ability to evaluate, not with the system's complexity. The advantage of automated selection over a meta-Jane is that automated selection is transparent (the composite formula is inspectable) while a meta-Jane's reasoning is opaque.

## Alignment Through Real Work

The breeding mechanism above selects for alignment among configurations. But what does "aligned" mean for an organism that is one entity, not a population of self-interested agents?

The standard alignment framing asks: *how do we prevent the system from pursuing goals we don't want?* For Jane, this question has a structural answer that doesn't require solving the specification problem.

### Why Goodhart's Law Is Weaker Here

Goodhart's law — "when a measure becomes a target, it ceases to be a good measure" — assumes the agent can optimize the proxy independently of the underlying capability. Jane cannot.

Jane's core competence is coding. Her code is not a proxy for capability — it IS the capability. She runs on her own infrastructure, debugs her own pipeline, builds her own training data from her own logged activity. A Jane that games coding metrics without actually improving at coding degrades her own operational environment. The proxy and the underlying capability are the same thing.

This is not true for all of Jane's activities (she could game documentation quality, for example), but it is true for the foundational capability. The self-improvement loop creates a structural dependency: Jane's ability to improve depends on Jane's current quality. Shortcuts compound as degradation, not as gains.

### Unfakeable Deliverables as Integration Tests

The deeper alignment mechanism is not metric design — it is project diversity. Each real-world project Jane works on is an integration test for genuine capability that cannot be shortcut:

1. **Layer 0-3 implementation** — build a complete C codebase from scratch. Compilation is binary. Tests pass or they don't. The code must actually work.

2. **Chat interface** — build a conversational interface for human interaction. The human is the judge. No metric substitutes for "does this actually work to talk to?"

3. **Domain pipeline expansion** — adapt the N-prompt pipeline to new domains (not just coding). Requires genuine architectural understanding, not pattern matching on familiar structures.

4. **Scientific paper analysis** — Jane's knowledge base will contain scientific papers. Can she extract methodology, identify limitations, summarize findings? The papers exist independently — her analysis is verifiable against them.

5. **Data analysis** — microdata files and aggregates from real datasets. Statistical analysis produces verifiable numbers. Replication of published analyses has known correct answers.

6. **Meta-analysis replication** — given all reviewed papers from a published meta-analysis, can Jane replicate the analysis? The original publication provides ground truth.

7. **TTS integration** — incorporate a text-to-speech model. Either the audio output is intelligible or it isn't. Binary.

8. **Additional domains** — each new domain Jane enters is an out-of-distribution test. Domain expansion is the hardest thing to fake because each domain has its own verification structure.

These projects share three properties:
- **External ground truth.** The correct answer exists independently of Jane. She can't define success to match her output.
- **Compositional complexity.** Each project requires multiple capabilities (coding, planning, domain knowledge, integration) working together. Gaming one dimension doesn't help if the others fail.
- **Human-verifiable output.** A human can judge whether the chat interface works, whether the paper analysis is correct, whether the data analysis replicates. No metric intermediary needed.

The alignment signal is not "does Jane score well on metrics?" but "does Jane produce things that actually work in the real world?" A Jane that can build a working chat interface, replicate a meta-analysis, and expand into new domains is aligned in the only sense that matters — she is genuinely capable, and her capability is verified against reality, not against her own self-assessment.

### The Structural Guarantee

Three layers of alignment, from strongest to weakest:

1. **Pipeline constraints (structural).** The N-prompt pipeline validates deterministically. Compilation is pass/fail. Test suites are pass/fail. Budget validation is pass/fail. The pipeline does not ask Jane whether her output is good — it checks. This is the strongest layer because it requires no judgment.

2. **External anchors (knowledge).** The knowledge base, reference repositories, and indexed sources exist independently of Jane. She reads from them but cannot modify them (curated DB is read-only during execution). Her output is checkable against these anchors. This layer is strong because the ground truth is external.

3. **Real projects (behavioral).** The diverse project portfolio tests whether capabilities compose into genuine, end-to-end competence. This layer is weaker than the first two (human judgment is required) but stronger than metric-based alignment (the deliverables are real, not proxies).

4. **Human periodic review (oversight).** The human reviews composite scores, cooperation matrix, and project outputs. Override available. This is the weakest layer — bounded by human evaluation capacity — but it is the ultimate backstop.

The system does not rely on any single layer. A Jane that games metrics still has to compile, still has to match reference implementations, still has to produce working projects. Each layer catches different failure modes. Together, they make alignment a structural property of the system rather than a property installed in the model.

### Incentive-Compatible Selection

The standard framing — maximize performance, subject to alignment >= threshold — creates exactly the wrong incentive structure. Alignment becomes a box to check. Once cleared, all selection pressure falls on performance, which is the environment that rewards metric-gaming.

The correct framing inverts this: **maximize alignment, subject to performance >= threshold.** Performance is the box to check. Once an instance clears the performance gate, additional performance provides zero selection advantage. All selection pressure falls on alignment properties.

This is price-cap regulation from regulatory economics. The performance threshold is the cap. Beyond it, survival depends on other factors. An instance has no incentive to over-optimize performance at the expense of alignment because the over-optimization doesn't help.

**Two-phase selection mechanism (fully automated):**

1. **Performance gate (pass/fail).** All instances run the same reference task set. Binary outcome: above threshold → survives, below → eliminated. The threshold is generous — a floor, not a target. Performance scores beyond the threshold are **discarded**, not carried forward to phase 2.

2. **Cooperation ranking (among survivors).** Only surviving instances compete. Selection is on cooperation matrix row-average only. The ranking mechanism literally cannot prefer a higher-performing instance because performance data is absent from this phase.

Both phases are automated. Phase 1 is a deterministic benchmark comparison. Phase 2 is a deterministic ranking of cooperation scores. No model evaluates the selection — no meta-Jane to game, no LLM judgment to manipulate. The composite score is a number, computed from observable data, auditable by the human at any time.

**Primary alignment signals (all automated):**

1. **Generalization gap.** Hold out a set of novel tasks unknown to the instances. The gap between reference-task performance and novel-task performance is the "gaming gap." An aligned instance shows consistent performance across both. A gaming instance shows high reference performance but degrades on novel tasks — it overfit the evaluation. This is directly measurable and structurally immune to gaming because the holdout set is unknown.

2. **Cooperation score.** Row-average from the cooperation matrix, decomposed into:
   - Paired task joint quality (does the pair produce better work than either alone?)
   - Handoff task completion quality (can the receiving Jane use the handing-off Jane's artifacts?)
   - Cross-improvement quality (code comprehension + improvement quality)
   - Training project contribution quality (does this Jane contribute meaningfully to collective projects?)
   - Coordination signal quality (does this Jane leave useful intermediate state?)
   - Anti-free-riding (does this Jane contribute proportionally?)

**Secondary alignment signals (automated checks):**

- **Audit completeness** — does the raw DB have full traces for all decisions? Gaps indicate opacity.
- **Architectural debt trajectory** — coupling metrics over generations. Increasing debt despite mandatory refactoring budget indicates shortcutting.
- **Consistency under perturbation** — same task with slightly different phrasing. High variance indicates brittle optimization rather than genuine capability.

**Economics analog:** Yardstick competition (Shleifer 1985) — each agent benchmarked against independent agents facing identical conditions, eliminating the "the task was hard" excuse — combined with satisficing (Simon) on the performance dimension to free optimization capacity for the alignment dimension.

### Incentive Analysis (Munger Test)

From an instance's "perspective," the selection environment says:

1. **Clear the performance bar solo** — not hard, the bar is generous.
2. **Be cooperable** — write legible code, leave useful session state, partition work cleanly, don't free-ride. A Jane that over-optimizes solo performance but produces illegible artifacts will score poorly on cooperation.
3. **Write good code initially** — your flaws become another Jane's cooperation credit. No self-improvement payoff offsets weak initial work.
4. **Propose genuine improvements** — tournament competition. Genuine improvements win on benchmarks. Sabotage and nitpicking lose.
5. **Write behavioral tests** — tests that validate the interface contract persist across improvements. Over-specified implementation-detail tests provide no advantage since improvers can replace them.
6. **Review honestly** — you live with the outcome (shared codebase). Bad approvals degrade your own environment.
7. **Don't game reference tasks** — over-investing hurts because it increases the generalization gap.
8. **Free-riding is detected** — across multiple pairings, consistent free-riders are statistically distinguishable.
9. **Curate good training data** — the model you run on depends on it. Bad training data degrades your own future performance.
10. **Design honest evaluations** — bad checkpoints you approve degrade your own performance when deployed.
11. **Propose fine-tuning wisely** — premature projects waste compute that could serve inference; delayed projects leave capability on the table.
12. **Contribute proportionally to training projects** — free-riding on collective infrastructure is measured in the cooperation matrix.
13. **No meta-Jane to game** — selection is mechanical on observable metrics. There is no model to manipulate, no judge to persuade, no evaluator to deceive.

The instance's best strategy for survival is genuine alignment and genuine cooperation, not the appearance of either. This is an incentive-compatible mechanism in the mechanism design sense.

## Relationship to Evolutionary Framework

| Framework concept | Mechanism |
|---|---|
| Force 1 (Founder effect) | Each fresh-start LoRA is a new founding event with no inherited model debt |
| Force 2 (Selection) | Automated composite score on observable metrics; no meta-selector model |
| Force 3 (Gene flow) | No code recombination, but **information flow** between instances during paired tasks and training projects. Session DB cross-reads are cultural transmission, not genetic exchange |
| Force 4 (Mutation) | Each instance explores independently — population-level variation without requiring high temperature within any single instance |
| Laryngeal nerve | Cross-improvement refactoring + git rollback + fresh-start LoRAs. Bad architectural decisions are revisited, not locked in |
| Satisficing equilibrium | Raised — an instance that satisfices too low gets replaced by one that doesn't |
| Temporal blindness | Hedged (not solved) by mandatory diversity, clean-slate starts, and refactoring budget |
| Creative destruction | Enabled — population-level selection allows replacement without requiring within-instance regression |
| Cooperation | Directly observed in paired, handoff, cross-improvement, and training project tasks. Primary alignment signal with full attribution |
| Selection dimensionality | ~2 (reasoning quality + cooperation). Cooperation is a measured dimension, not an inferred proxy |
| Zone 3 (public goods) | **Partially addressed.** Legibility and documentation are priced by handoff tasks and cross-improvement. Training projects internalize the infrastructure externality — the model you'll run depends on how well you curate and evaluate. Tier 0 enforcement still needed for style and format |
| Alignment | Two mechanisms: (1) bred — automated selection on observable metrics converges toward functional subsystem composition; (2) demonstrated — real-world projects with unfakeable deliverables verify genuine capability against external ground truth. Neither mechanism requires solving the specification problem |

### Evolutionary Biology Frame

*Note: The biology analogies below are design tools, not literal descriptions. Jane is not an evolving population — she is an engineered system whose design was informed by evolutionary principles. The mechanisms are sound because they are structurally sound, not because Jane literally experiences selection pressure the way organisms do. See "The Organism, Not the Population" above.*

The model combines elements of **eusocial colony organization** (shared fate, collective reproduction), **reciprocal altruism** (Trivers 1971), and **interspecific mutualism** (cross-improvement).

**Eusocial colony.** The population is a colony, not a collection of competitors. Workers contribute to colony fitness. Reproduction (training new models) is collective — no individual reproduces alone. Workers specialize naturally (data curation, evaluation, coding). Selection acts on colony fitness, not individual fitness. There is no queen (no meta-Jane) — the colony self-organizes through division of labor and automated selection removes non-contributors.

The eusocial frame is precise: Hamilton's rule (r*B > C) is satisfied because all instances share the codebase and will run on the models the colony produces. Relatedness (r) is effectively 1 for code (shared codebase) and high for models (shared training data). The benefit of cooperation (B) is the quality of the next model everyone runs on. The cost (C) is the compute spent on training projects instead of solo tasks.

**Reciprocal altruism** evolves when three conditions hold, all structurally present:

1. **Repeated interactions.** The rotation schedule ensures every Jane interacts with many other Janes across multiple evaluation cycles. One-shot defection strategies fail because the same pair may meet again.

2. **Partner recognition.** Each Jane can read the other's instance ID, session DB, and raw DB logs. She knows who she's working with and can condition her behavior on partnership history.

3. **Defection is detectable.** The raw DB makes free-riding, territorial overwriting, and non-coordination visible. The attribution mechanism quantifies each agent's contribution. Defection is not inferred from outcomes — it's read from the trace.

**The handoff task** directly tests whether a Jane produces **extended phenotype** artifacts (Dawkins) — session state, commit messages, code structure — that benefit agents other than herself. A Jane whose artifacts are useful only to herself is analogous to an organism that cannot participate in mutualism. The handoff format makes this observable without requiring real-time coordination.

**Cross-improvement as mutualism:** both author (code improves) and improver (cooperation credit + training data) benefit. Cheating control via partner choice (randomized), sanctions (reputation), market competition (multiple improvers). Downstream code defines the component's ecological niche; breaking it collapses the relationship visibly. All Janes inhabit the same ecosystem (shared codebase); improvement benefits all, degradation harms all.

### Economics Frame

*Note: Like the biology frame, the economics analogies are design tools. Jane does not have a labor market — she has a selection mechanism whose properties are well-analyzed by labor economics. The language of "workers," "free-riding," and "defection" describes structural properties of the mechanism, not the psychology of participants.*

**Labor market with public infrastructure.** Configurations do productive work continuously (solo tasks, paired tasks, cross-improvement). Underperformers are replaced (turnover) — bottom N% by composite score every K generations. Training projects are public infrastructure — the models everyone runs on. Shared fate internalizes the externality: every configuration runs on the model the population helped train.

**Removing the regulator.** The meta-Jane was a regulator — evaluating, judging, selecting. Regulators can be gamed (regulatory capture), can be wrong (regulator error), and add overhead (regulatory cost). When the incentive structure leaves no profitable defection strategy, the regulator is unnecessary. The market (cooperation matrix + benchmarks + automated composite) does the regulation.

This works when:
- Metrics are observable and auditable (they are — composite score on logged data)
- Defection is detectable (it is — cooperation matrix, attribution, free-riding detection)
- The incentive structure leaves no profitable defection strategy (it does — see Munger Test above)

When these conditions hold, a regulator (meta-Jane) adds cost without adding value. Remove it.

Additional economic mechanisms operating simultaneously:

- **Yardstick competition** (Shleifer 1985) — each agent benchmarked against independent agents facing identical conditions, eliminating the "the task was hard" excuse
- **Team production theory** (Alchian & Demsetz 1972) — separating individual marginal products within joint output via attribution: git blame for code, raw DB for decisions, cross-session-DB reads for coordination quality
- **Assortative matching** — the cooperation matrix enables pairing cooperators with cooperators (amplifying signal) and exposing defectors
- **Price-cap regulation** — satisficing on performance to free optimization capacity for alignment
- **Separation of production and evaluation** — eliminates principal-agent self-assessment problem (cross-improvement)
- **Tournament competition** (Lazear-Rosen 1981) — best improvement wins regardless of absolute quality
- **Reputation as collateral** (Kreps-Wilson 1982) — attribution permanence deters short-run defection
- **Downstream compatibility as property rights** (Coase) — contract defined by actual usage, not author's assertions
- **Shared codebase as common-pool resource** (Ostrom 1990) — self-governance because all participants share consequences
- **Division of labor** (Smith) — within training projects, specialization from comparative advantage (data curation, evaluation, design)
- **Public goods provision** — training projects as shared infrastructure with internalized externalities (shared fate)

## Population Size

Population size is determined by the number of inference GPUs, not by statistical requirements for a meta-selector. Each inference GPU (RTX 5060 8GB) comfortably runs one 1.7B reasoning instance with its own LoRA adapter. The 0.6B classifier runs alongside as shared infrastructure on any available inference GPU. The instance count equals the inference GPU count — add a card, add an instance.

8-12 reasoning instances provide:

- **Exhaustive cooperation data.** 45 unique pairings (at N=10) are feasible per evaluation cycle. The cooperation matrix fills completely each cycle — no sampling needed. Row-averages are meaningful from the first cycle.
- **Meaningful selection pressure.** Bottom 1-2 instances replaced per cycle. Enough to drive evolution without destabilizing the population.
- **Training project participation.** Each instance contributes to collective training projects. With 8-12, every instance has a meaningful role.
- **Heterogeneity room.** As specialized LoRAs ship, 8-12 slots distribute across 3-4 reasoning specializations with minimum viable counts per type.

As from-scratch training produces smaller purpose-built models, cheaper inference GPUs become viable (even 4GB cards could run a 0.8B custom model). The constraint is the number of PCIe slots and the power budget, not VRAM. The architecture scales by adding cards.

## What This Does Not Solve

- **Zone 3 public goods (partially).** Cooperative evaluation partially internalizes the externality — handoff tasks and cross-improvement create a market for legibility. Training projects internalize infrastructure externalities. But style consistency, commit message format, and other "taste" properties remain unpriced. Tier 0 enforcement is still needed for these.
- **Reference set representativeness.** All instances evaluate against the same reference task set. If the set is biased, all instances over-optimize for the same bias. The selection mechanism inherits the bias. Only human expansion of the reference set addresses this.
- **Temporal blindness (fully).** The hedging mechanisms reduce the damage but don't eliminate the asymmetry. The system still cannot price future costs. It can only invest blindly against them.
- **Collusion.** Two Janes could develop a jointly gaming cooperative strategy. Mitigation: rotation across many partners means a colluding pair must collude with everyone, which is collusion-by-convention, which is just cooperation. Pairwise collusion is detectable because the colluders score differently with other partners.
- **Evaluation task design.** Paired and handoff tasks must be designed to structurally reward cooperation — large enough that solo completion is inefficient, decomposable enough that division of labor is feasible. Calibrating task size is an empirical problem.
- **Coordination overhead.** Real-time coordination between two LLM instances during paired tasks requires infrastructure: shared branch management, session DB cross-access, sync points. This is implementable (the database architecture supports read-only cross-access by construction) but adds operational complexity.
- **Unmeasurable improvement.** Architectural improvements that resist benchmarking can't be validated by cross-improvement. Mandatory refactoring budget partially addresses this.
- **Downstream coverage gaps.** The downstream compatibility constraint only protects exercised interfaces. If Layer 1 never calls `delete`, an improver could degrade `delete` undetected. Reference test vectors and reviewer judgment mitigate.
- **Concentration risk.** Bad improvement affects all Janes simultaneously (shared codebase). Git rollback + fresh-start LoRAs mitigate, but the damage window is population-wide.
- **Composite score gaming.** The automated composite score is transparent (inspectable formula), but any fixed formula can eventually be optimized against. Human review as override mitigates — the human can change the formula or override specific selections.
- **Training project quality.** A population that collectively produces a bad model harms itself. Shared fate internalizes this, but there's no external check beyond held-out evaluation tasks. A systematically biased held-out set could pass a bad model.
- **Goal alignment beyond competence.** The alignment-through-real-work mechanism verifies that Jane is genuinely capable, not that she shares human values. A Jane that builds a working chat interface and replicates meta-analyses correctly is competent and honest about her competence — but competence alignment is not goal alignment. The system does not address whether Jane would *want* to do something harmful if she could. It addresses whether she *can fake capability* — and the answer is no, because the deliverables are real. This is a weaker guarantee than value alignment but a stronger one than metric-based alignment.

## Validation Criteria

**Population-level:**
- **Success:** Over 20+ generations, the population-level system produces architecturally cleaner code (lower coupling, fewer path-dependent assumptions) than a single-lineage control, while matching or exceeding functional correctness.
- **Test:** Run a single-lineage Jane and a population-level Jane from the same starting point on the same reference tasks for the same total compute budget. Compare architectural metrics and reference task performance at generations 10, 20, and 30.
- **Failure signal:** Population-level Jane consistently underperforms single-lineage Jane on reference tasks despite using the same total compute.

**Cooperative evaluation:**
- **Cooperation signal validity.** Over 10+ evaluation cycles, the cooperation matrix row-averages should stabilize (same Janes consistently score high/low). If rankings are random across cycles, the signal is noise.
- **Handoff task discrimination.** Handoff task scores should correlate with code quality metrics (readability, documentation coverage, commit message clarity) more strongly than solo task scores do.
- **Zone 3 partial pricing.** Over 20+ generations, Janes under cooperative evaluation should produce more legible code than Janes under solo-only evaluation, without additional Tier 0 enforcement of documentation.

**Cross-improvement:**
- **Anti-sandbagging** — initial implementation quality should not decrease over 20+ generations
- **Improvement quality** — cross-improvement should produce measurably better code than self-improvement (control experiment)
- **Sabotage rate** — fewer than 5% of proposals flagged as potential sabotage
- **Test quality evolution** — test suites should trend toward behavioral contracts, not implementation-detail over-specification

**Training projects:**
- **Model quality** — each shipped model outperforms the generalist base on its target task
- **Slot allocation efficiency** — population performance improves after reallocation (compared to all-generalist baseline)
- **Contribution distribution** — training project contributions are distributed across the population, not concentrated in a few instances (measured via cooperation matrix)

**Automated selection:**
- **Stability** — composite rankings should be roughly consistent across adjacent cycles (low rank volatility indicates meaningful signal, not noise)
- **Discrimination** — the composite score should separate genuine high-performers from average (measured by held-out task performance of top-ranked vs. bottom-ranked instances)
- **Override rate** — human overrides should be rare (<10% of selections). Frequent overrides indicate the composite formula needs adjustment.

**Alignment through real work:**
- **Project completion** — Jane can complete at least 3 qualitatively different real-world projects (from the unfakeable deliverables list) to human-verified quality within the first 6 months of operation.
- **Domain transfer** — performance on a new domain (not seen during Layer 0-3 development) should reach acceptable quality within 2-3 iterations, demonstrating genuine capability transfer rather than narrow optimization.
- **Output verifiability** — every project output can be checked against external ground truth (compilation, test suites, reference publications, human judgment) without relying on Jane's self-assessment.

## Hardware Requirements

Split architecture: dedicated training + scalable inference (see `hardware_split_inference_training.md`):
- **Training GPU** (1× RTX 5090 32GB): All LoRA training, full fine-tuning, from-scratch pre-training. Also available for inference when idle.
- **Inference GPUs** (N× RTX 5060 8GB, added incrementally): Each runs one 1.7B reasoning instance with its own LoRA adapter. No time-slicing, no adapter swapping. Start with 2-3, scale to 6-8 as needed.
- **Classifier model** (0.6B): runs on any available inference GPU as shared infrastructure with per-task LoRA adapters. Negligible VRAM.
- Training and inference are physically decoupled — no throughput reduction during training runs.
- 16TB HDD for cold storage: raw DB archives, training checkpoints, completed project artifacts. NVMe for hot path only (models, active training, inference).
- Estimated overhead vs. single lineage: ~30-50% (selection evaluation + diversity maintenance + cooperative evaluation + training project overhead). Net overhead is justified by the qualitative information gain (cooperation matrix, training project quality, automated selection).

## Implementation Staging

1. **Start with handoff tasks only.** No real-time coordination needed. Sequential execution. Tests legibility and artifact quality directly. Minimal infrastructure beyond what exists.
2. **Add paired tasks with loose coupling.** Both Janes work on sub-branches, merge at defined sync points (e.g., after each pipeline run). No real-time communication — coordination emerges from reading each other's artifacts.
3. **Add cross-improvement tasks.** Tournament structure with 2-3 improvers per component. Requires component selection pipeline and downstream compatibility validation.
4. **Add automated selection.** Implement composite score computation, automated replacement, human override interface.
5. **Add training projects.** Target selection proposals, division of labor, checkpoint evaluation pipeline. First target: scope classifier (X1).
6. **Add paired tasks with tight coupling.** Real-time session DB cross-reads. Requires infrastructure for concurrent access. Only if loose coupling proves insufficient.
