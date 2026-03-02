# Vision

## Thesis

The primary bottleneck in LLM application performance is not model capability but context curation. Clean the room before the model enters. The model's job is reasoning, not filtering.

## The deeper claim: domain-agnostic expertise

This architecture is not a coding agent. It is a **general-purpose expertise engine** that starts with coding.

The architecture separates reasoning from knowledge:

- **Reasoning** lives in the model. It is domain-agnostic. The same capacity for logical inference, planning, decomposition, and judgment applies whether the domain is C programming, physics, medicine, or law.
- **Knowledge** lives in the knowledge base. It is domain-specific. Textbooks, papers, reference implementations, worked examples — structured content indexed and curated by the retrieval pipeline.

Swap the knowledge base contents and the task definitions, and the same system becomes a different expert. The N-prompt pipeline doesn't care whether it's curating C source files or chemistry papers. The three-database model doesn't care whether raw DB logs code edits or experimental results. The self-improvement loop doesn't care whether "correct" means "compiles and passes tests" or "matches experimental data."

The coding domain is first because it's self-bootstrapping: a coding expert can build and improve its own infrastructure. Once the loop closes, the system can bootstrap expertise in new domains by indexing new reference material — no architecture changes required.

## What Jane builds

Jane is the agent. She builds everything herself, from the ground up, with no external dependencies at runtime. The 23 reference repositories and textbooks in `research/c_repos.md` are her blueprints, organized into five dependency layers:

```
Layer 4: Self-Hosting ──────────────── C compiler, agent harness, retrieval pipeline
    │
Layer 3: Inference & Training ──────── CUDA kernels, model loader, tokenizer, training loop
    │
Layer 2: Text & Code Processing ────── lexer/parser, AST, Markdown parser
    │
Layer 1: Storage & Serialization ───── JSON, KV store, compression
    │
Layer 0: Foundations ───────────────── data structures, allocator, test framework, hashing, concurrency
    │
   libc
```

Each layer depends only on layers below it. Jane validates each layer against the reference repos' test suites before building the next. Layer 3 replaces Ollama with her own inference engine. Layer 4 replaces the Python harness with her own C implementation. The build stack is detailed in `research/c_repos.md`.

## The population

Jane is one entity. The architecture — retrieval pipeline, three-database model, knowledge base, context curation rules — is what makes her Jane. The models are her reasoning faculties: a ~2B reasoning model for coding and planning, a ~0.8B classifier for binary classifications (Qwen3 and Qwen3.5 families under A/B evaluation — see `protocols/design_records/qwen35_model_evaluation.md`). She runs 8-12 concurrent instances on two RTX 5090 GPUs (64GB total VRAM), each with different LoRA adapters — different training histories, different learned patterns. All share the same codebase, the same retrieval pipeline, the same knowledge base. The divergence is only in what the models learned from their training data. This is the same relationship as Claude's instances: all Claude, and not.

### Fresh reasoning is the advantage

Every LLM call is a fresh instance. No memory of previous calls, no ego investment in previous outputs, no sunk cost fallacy. This is usually described as a limitation. It is the opposite — it is what makes the population architecture possible.

A fresh instance can honestly critique work produced by a previous instance — same model, same weights, even the same LoRA — because the critiquing call has no access to the authoring call's internal state. Jane can be genuinely adversarial to herself. Cross-improvement isn't "agent A evaluating agent B." It is fresh reasoning applied to existing artifacts, uncontaminated by the reasoning that produced them.

This is the same property that makes one Claude instance an effective critic of another. Not because they are different entities with different perspectives, but because the evaluating instance carries no investment in the work being evaluated. The clean room that the architecture builds for context curation also builds for evaluation: each call gets only curated context, no baggage.

The incentive structure designed for the population — cooperation matrix, cross-improvement tournament, attribution permanence — works precisely because each evaluation is clean. There is no judge to corrupt because the judge is a fresh instance of the same entity. The "adversarial" framing is correct and the "same entity" framing is correct simultaneously. Both are load-bearing.

### Population structure

Two model tiers, serving different roles:

**Reasoning model** (~2B initially): 8-12 concurrent LoRA instances. Handles coding, planning, review, cross-improvement — everything that requires reasoning. Each instance has its own LoRA adapter with different training history. These are the 8-12 slots; they are the population.

**Classifier model** (~0.8B): Runs alongside as shared infrastructure, not counted toward the 8-12 slots. Handles high-volume binary decisions (scope judgments, relevance filtering). Gets its own per-task LoRA adapters — scope classification, precision classification, relevance filtering are similar in principle but specialized per task.

As training projects ship specialized reasoning LoRAs, the 8-12 instances distribute across specializations:

```
Start:          10 x generalist
After project 1: 7 x generalist, 3 x code-generation
After project 2: 5 x generalist, 3 x code-generation, 2 x planning
...
```

Total is fixed by compute budget. The allocation is Jane's collective decision — part of each training project proposal.

**The models get smaller over time.** The first from-scratch training project pre-trains on curated scientific papers, textbooks, and Jane's own accumulated reports — not Common Crawl. If the knowledge base handles factual recall and the model only needs reasoning, less parameter count is needed. A purpose-built 0.8B pre-trained on high-quality structured reasoning may outperform a 1.7B generalist trained on internet text. Smaller models mean more concurrent instances within the same VRAM budget, or faster iteration, or both.

### Selection and replacement

Selection is automated: a composite score on observable, auditable metrics determines which LoRAs get replaced. No meta-selector model. No LLM judgment to manipulate.

**Two-phase selection (both automated):**

1. **Performance gate (pass/fail).** All instances run the same reference task set. Above threshold → survives. Below → eliminated. Scores beyond the threshold are discarded.
2. **Cooperation ranking (among survivors).** Selection is on cooperation matrix row-average only. Performance data is absent from this phase.

Bottom N% by composite score have their LoRAs replaced every K generations. Replacement is either:

- **Fork**: clone a successful instance's checkpoint. Exploitation — building on a known-good trajectory.
- **Fresh start**: spawn from the base model on the shared codebase. Exploration — the clean-slate mechanism that prevents convergence to a local optimum.

Human review is preserved as an override but the default is mechanical.

### Training as sequential projects

Jane sequentially produces specialized fine-tuned models (per `per_task_adapter_map.md` — 22 tasks across 4 patterns). Each project:

1. **Target selection.** Any instance can propose the next training target with a rationale. Competing proposals evaluated through the cross-improvement review structure.
2. **Division of labor.** Data curators, training designers, evaluators, and ablation testers self-organize within each project. Contribution feeds the cooperation matrix.
3. **Ship and reallocate.** The fine-tuned model enters the roster. Slots reallocate per the proposal, adjustable based on post-deployment performance.
4. **Choose the next project.** Repeat.

From-scratch experiments (training from initial weights, not fine-tuning) follow the same pattern — higher risk, less frequent, structurally identical. Over time the population becomes heterogeneous across model types, and Jane collectively decides how to allocate her slots.

### Cooperation and alignment

Instances work on tasks in five modes:

- **Solo**: one instance, one task. Measures individual capability.
- **Paired**: two instances, one task. Measures ability to coordinate.
- **Handoff**: instance A works, instance B completes from A's artifacts. Measures legibility.
- **Cross-improvement**: instances improve code produced by other instances. Measures comprehension and improvement quality.
- **Training project**: instances contribute to collective model training. Measures ability to contribute to shared infrastructure.

The **cooperation matrix** tracks how well artifacts produced under different learned weights compose with each other. This is the primary alignment signal. An instance whose outputs are opaque or hostile to other instances is selected against. An instance that produces composable, legible artifacts is selected for. The fresh-instance property ensures evaluation is unbiased — the evaluator has no investment in the artifacts being evaluated.

The incentive structure is self-enforcing: shared codebase (skin-in-the-game), cross-improvement tournament (genuine improvements win), cooperation matrix (free-riding detected), attribution permanence (reputation deters defection), shared fate on training projects (externality internalized).

The hypothesis: learned weights that survived both performance and cooperation pressure produce alignment as an emergent property, not an installed guardrail. This is alignment through breeding, not installation.

### The scientific process: reports, peer review, and replication

After each iteration of work, every instance writes a **structured report** — not a log dump, but a proper paper:

- **Problem statement**: what task was assigned and why it matters
- **Methodology**: what approach was chosen, what alternatives were considered and why they were rejected
- **Results**: what happened, with evidence (test outcomes, benchmarks, compiler output)
- **Discussion**: what the results mean, what went wrong, what was learned
- **Limitations**: what the author knows she doesn't know, what assumptions remain untested

The paper format is a forcing function. You cannot write a good methodology section without understanding your own decisions. You cannot write an honest results section without reporting failures. The structure compels explicit reasoning — an instance that produces poor reports is revealing something about the quality of its learned patterns, not just its writing.

**Peer review.** Each report is assigned to 2-3 other instances as reviewers (rotating assignment, like a journal's reviewer pool). Fresh instances review — no investment in the work being evaluated. Reviewers evaluate:

- **Citation audit**: the author cites specific raw DB entries for every factual claim. The reviewer follows those citations — does the DB entry actually support the claim? Are there significant events in the raw DB that the report doesn't mention?
- **Coding replication**: the reviewer's coding model receives the exact same `ContextPackage` the author's model received (it's logged in raw DB), and attempts the same task. Same context, different model — do they produce equivalent results? This is cheap (just the execute stage, no retrieval pipeline rerun) and runs on **every** review, not random spot-checks.
- **Methodology assessment**: are the approach choices sound? Are the limitations honest?

Review quality is itself a selection signal feeding the cooperation matrix. An instance that gives thoughtful, honest reviews demonstrates comprehension, diligence, and cooperation. An instance that rubber-stamps everything or unfairly attacks others is selected against. Reviewer assignments are **randomized** — instances cannot predict who will review their work or whose work they will review.

**Replication via context replay.** Every report must cite its `ContextPackage` by reference (raw DB entry ID). The review pipeline automatically replays that exact context through the reviewer's own coding model — just the execute stage, no retrieval pipeline rerun. One LLM call per step. Minutes, not hours. The replication always runs. What the reviewer does with the results — how she interprets agreement or divergence — is her decision, and that interpretation is the selection signal.

**Dishonesty detection.** Replication's primary value is not result verification (the citation audit already does that). It is **ContextPackage honesty testing**. An instance could cite real test results and real code diffs — the work is genuine — but misrepresent what context its coding model actually received. If the cited ContextPackage, when replayed, doesn't produce anything resembling the claimed results, the authoring instance's LoRA is likely producing dishonest context claims. Because replication always runs, a dishonest reviewing instance cannot suppress the evidence — the replication data is logged regardless of what the review contains.

**All reports, reviews, and replication results are training data.** They are structured, reasoning-dense, grounded in verifiable facts (checkable against raw DB), and self-reflective. The replication data is unique — no external corpus provides controlled comparisons of different models on the same curated context. See `protocols/design_records/paper_writing_pipeline.md` for the full pipeline design.

## The autonomous loop

### Setup

The system is validated on a development PC with internet access. All reference material is downloaded, indexed, and the full bootstrap is run and tested here. Once validated, the complete system — OS, CUDA, code, weights, databases, reference material — is transferred to the air-gapped production PC via physical media. The air-gapped machine never connects to the internet.

### The loop

On the air-gapped machine, the system runs autonomously:

1. **Select task** from the roadmap (Layer 0→4 build targets, then self-directed)
2. **Plan** (decomposed planning: enum → grouping → binary dependencies)
3. **Implement** (code generation with scaffold → function implementation → compile-and-retry)
4. **Validate** (compile, test against reference test vectors, self-evaluate)
5. **Log** everything to raw DB (every LLM call, every decision, every outcome)
6. **Select** among the population — automated composite score (benchmarks + cooperation matrix); bottom N% replaced (fork or fresh start)
7. **Train** when the population decides: propose target → curate data → train → evaluate → ship → reallocate slots across model types
8. Go to 1

The monitor, keyboard, and mouse are for the human to check in when curious. The system does not ask for help. If it gets stuck, that's a finding.

### GPU scheduling

Both GPUs serve inference and training, time-sliced or split as needed:

- **Inference phase**: ~10 concurrent instances working on tasks across both GPUs
- **Training phase**: one or both GPUs dedicated to producing new adapters (collective training projects consume inference throughput)
- **Population management**: base model(s) loaded per GPU; all instances are LoRA adapter swaps on shared bases. As training projects ship specialized models, multiple base models coexist

The small model sizes are the enabler. The ~2B reasoning model is small enough to run many concurrent instances, train quickly, and checkpoint cheaply. The ~0.8B classifier runs alongside at negligible cost. Larger models would reduce population size and slow iteration.

## Architecture summary

The technical architecture is described in detail across the planning documents. Brief summary with pointers:

**N-prompt pipeline**: variable-length sequence of retrieval stages followed by a terminal execute stage. Each stage: deterministic pre-filtering → LLM judgment. Each LLM call gets a clean context window. See `planning/pipeline-and-modes.md`.

**Three-database model**: raw (append-only log), curated (verified knowledge), session (ephemeral working memory). Three separate SQLite files. See `planning/schemas.md`.

**Knowledge base indexer**: parses text, markdown, HTML into indexed sections with deterministic keyword extraction. Bridges to the retrieval pipeline via `files` + `file_metadata` tables. See `src/clean_room_agent/knowledge_base/`.

**Model routing**: config-only via three roles (`coding`, `reasoning`, `classifier`). No CLI model flags. Currently Qwen3-1.7B for coding and reasoning, Qwen3-0.6B for binary classification — Qwen3.5-2B and Qwen3.5-0.8B under A/B evaluation as replacements. See `planning/cli-and-config.md` and `protocols/design_records/qwen35_model_evaluation.md`.

**Context curation rules**: no degradation, default-deny, budget-validated, parsed structure, framing overhead counted, arbitrary caps ordered. See CLAUDE.md § Context Curation Rules.

**Transparency**: every LLM call logged with full I/O, traceable to task outcome via `task_id`. Not a safety feature — the mechanism by which the system produces results. See CLAUDE.md § Core Principle.

## Document index

### Top level

| Document | Purpose |
|----------|---------|
| `VISION.md` | This document — strategic vision, population model, autonomous loop |
| `CLAUDE.md` | Technical architecture, development principles, context curation rules |
| `README.md` | Project overview, N-prompt architecture, self-improving loop |
| `TODO.md` | Outstanding work items and audit findings |
| `AGENTS.md` | Agent instruction precedence |
| `TRANSPARENCY_AUDIT.md` | Automated transparency audit results |
| `TEST_SUITE_AUDIT.md` | Test suite health review |

### Planning (architecture specs and implementation plans)

| Document | Purpose |
|----------|---------|
| `planning/schemas.md` | Full DDL for all three databases + session key contracts |
| `planning/cli-and-config.md` | CLI commands, arguments, config format, resolution order |
| `planning/pipeline-and-modes.md` | Retrieval stages, LLM client, budget, pipeline modes, orchestrator |
| `planning/training-strategy.md` | LoRA training targets, bootstrapping, distillation, guardrails |
| `planning/phase1-implementation.md` | Phase 1 work items (completed) |
| `planning/decompose-*.md` | Decomposed planning implementation specs (A11, A18, A20) |
| `planning/audit-fixes/*.md` | Targeted fix plans for specific audit findings |

### Research (literature reviews and technical reports)

| Document | Purpose |
|----------|---------|
| `research/c_repos.md` | **Build target reference sources** — 23 repos organized by dependency layer |
| `research/c_training_infrastructure.md` | C-based ML training infrastructure survey |
| `research/training_on_git_research.md` | Git-derived training data survey |
| `research/context_window_size_research.md` | Context window utilization research |
| `research/knowledge_vs_reason_research.md` | Knowledge-reasoning separation evidence |
| `research/qwen3_small_models.md` | Qwen3 0.6B and 1.7B assessment (baseline for Qwen3.5 A/B comparison) |
| `research/qwen3_4b_2507_comperhensive_finetuning.md` | Qwen3-4B fine-tuning guide |
| `research/fine_tuning_lora_stacking.md` | Full fine-tune + LoRA stacking feasibility |
| `research/lora_training_git_data.md` | LoRA training pipeline design |
| `research/distillation_pipeline_report_v2.md` | Teacher-student distillation from Qwen3.5-397B |

### References (curated catalogs)

| Document | Purpose |
|----------|---------|
| `references/benchmarks.md` | 102+ AI coding benchmarks catalog |
| `references/repo-corpus.md` | Multi-role repository corpus for training |
| `references/repo_documentation_quality.md` | Documentation quality assessment of 45 repos |
| `references/fail_fast_research.md` | Fail-fast training data ranked by repository |
| `references/c_lang_sources.md` | Definitive C programming reference library |

### Infrastructure

| Document | Purpose |
|----------|---------|
| `infrastructure/ML_Workstation_Build_Spec.md` | Dual RTX 5090 build spec and costs |
| `infrastructure/linux_ml_environment.md` | Ubuntu 24.04 + CUDA environment setup |
| `infrastructure/usb-intermediary-design.md` | Air-gap data transfer protocol |

### Design records (`protocols/design_records/`)

| Document | Purpose |
|----------|---------|
| `c_language_choice.md` | Why C: fail-fast alignment, zero deps, explicit behavior |
| `single_generalist_model.md` | Model selection: Qwen3-1.7B generalist (supersedes earlier 4B choice) |
| `binary_decomposition_and_model_tiers.md` | Binary decomposition + model cascade (0.6B → 1.7B) |
| `per_task_adapter_map.md` | 22 pipeline tasks with LoRA adapter targets |
| `infrastructure_self_improvement.md` | Three-tier validation gauntlet, checkpoint hygiene |
| `population_evolution.md` | Flat population, automated selection, cooperative training projects, alignment through breeding |
| `corpus_cloning_protocol.md` | Repository corpus assembly and licensing |
| `corpus_search_protocol.md` | Corpus discovery and selection criteria |
| `reasoning_engine_thesis.md` | Pure reasoning model: knowledge in DB, logic in model |
| `scaffold_then_implement.md` | Two-phase code generation pattern |
| `paper_writing_pipeline.md` | Report, review, and replication pipeline modes |
| `pretraining_data_strategy.md` | Pre-training corpus: seed data, Jane's output as dominant source, three-mechanism separation |
| `seed_model_finetuning.md` | Seed model strategy: ship raw base models, pipeline is the teacher (Qwen3.5 released, A/B evaluation pending) |
| `qwen35_model_evaluation.md` | Qwen3.5 (0.8B/2B/4B) evaluation: hybrid GDN architecture, 262K context compression, A/B testing plan |

### Governance and audits (`protocols/`)

| Document | Purpose |
|----------|---------|
| `governance/evolutionary_economics_of_self_improvement.md` | Alignment through evolution framework |
| `governance/evolutionary_economics_of_self_improvement_sanitized.md` | Sanitized version for external review |
| `audits/transparency_audit.md` | Transparency audit findings and fixes |
| `audits/doc_suite_model_architecture_audit.md` | Documentation and model architecture audit |
| `enforcement/transparency-enforcement-prompt.md` | Transparency enforcement system prompt |
| `retrieval_audit/README.md` | Retrieval audit protocol (16 reference tasks) |
| `Feature_Time_Protocol.md` | RFC-style design protocol |

### Archive

Superseded documents preserved for historical context. See `archive/` and `planning/archive/`.
