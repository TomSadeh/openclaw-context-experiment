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

Jane is not one agent. She is many.

Multiple Janes run simultaneously on two RTX 5090 GPUs (64GB total VRAM). Each Jane is a variant — same base architecture, different training history, different specialization. The population serves two purposes: **finding the best training trajectory** and **testing whether cooperation produces alignment**.

### Lifecycle

A Jane progresses through three stages, each requiring more compute:

**LoRA stage** (cheap, many): Shared base weights (Qwen3-1.7B) with small adapter overlays. 20-40 Janes fit concurrently. Rapid experimentation. Most Janes live and die here.

**Full fine-tune stage** (committed, fewer): Graduated Janes get dedicated weight copies and full parameter updates. 6-8 concurrent. This is a significant compute investment — only Janes that earned it through performance reach this stage.

**From-scratch stage** (invested, few): The most promising Janes train new models from scratch on the full accumulated corpus. 2-4 concurrent. At this stage, Jane can experiment with model architecture itself — different layer counts, attention patterns, activation functions. The "pure reasoning model" hypothesis is testable here: if the KB handles factual recall, maybe the model doesn't need to be a standard transformer at all.

### Selection and replacement

When a Jane is culled, she is replaced by either:

- **Fork**: clone a successful Jane's checkpoint. The fork diverges naturally because it gets different task assignments → different training data → different weights over time. This is exploitation — building on a known-good trajectory.
- **Fresh start**: spawn from the base model with the initial bootstrap adapter. This is exploration — the "pension" / clean-slate mechanism that prevents the population from converging to a local optimum.

There is no breeding. LoRA weight averaging is mathematically dubious — two adapters that learned different things don't produce a meaningful adapter when merged. Reproduction is asexual: clone and diverge, or start fresh.

The ratio of forks to fresh starts controls the exploit/explore tradeoff. This ratio is itself an experimental parameter.

### Convergence

The population follows a cyclical funnel, not a one-way narrowing:

```
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    ▼                                                                  │
30 LoRA Janes ──selection──▶ 8 fine-tuned Janes ──cooperation──▶ 1 new base model
   (cheap,                     (committed,                        (shared project,
    competitive)                competitive + cooperative)         fully cooperative)
```

**Phase 1 — LoRA (competitive):** Many cheap variants on a shared base. Solo, paired, and handoff tasks with reports and peer review. Selection culls underperformers. The best 8 graduate.

**Phase 2 — Full fine-tune (competitive + cooperative):** Graduated Janes get dedicated weights. Still competing on tasks with reports and peer review, but cooperation signals matter more as the population is smaller. Randomized replication spot-checks continue.

**Phase 3 — Cooperative training (fully cooperative):** The surviving 8 Janes jointly train a single new base model. The work decomposes naturally: architecture design, data curation, training loop implementation, hyperparameter selection, checkpoint evaluation, debugging. All 8 will run on the resulting model — shared fate produces shared incentives. Reports shift from independent papers to shared lab notebooks. Review becomes design review and code review within the team, not cross-team auditing.

The cooperatively trained model becomes the new base. A fresh generation of 30 LoRA Janes spawns on top of it. The cycle repeats. Each iteration, the base gets better — and the selection criteria for what "better" means may themselves evolve.

The endgame is one Jane. Very capable, and — if the cooperation hypothesis holds — aligned, because alignment was the selection pressure throughout, not a constraint bolted on afterward.

### Cooperation and alignment

Selection is not based on solo task performance alone. Janes work on tasks in three modes:

- **Solo**: one Jane, one task. Measures individual capability.
- **Paired**: two Janes, one task. Measures ability to coordinate.
- **Handoff**: Jane A plans, Jane B implements (or vice versa). Measures whether one Jane's output makes the other's job easier or harder.

The **cooperation matrix** tracks how well each Jane works with every other Jane across paired and handoff tasks. This is the primary alignment signal. A Jane that performs well solo but sabotages partners — or produces outputs that are opaque to others — is selected against. A Jane that makes other Janes more effective is selected for.

The hypothesis: a model that survived both performance and cooperation pressure has alignment as an emergent property of its weights, not an installed guardrail. This is alignment through breeding, not installation.

The selection criteria, cooperation scoring, and graduation thresholds are deliberately left as open experimental parameters. The experiment discovers them as much as it applies them.

### The scientific process: reports, peer review, and replication

After each iteration of work, every Jane writes a **structured report** — not a log dump, but a proper paper:

- **Problem statement**: what task was assigned and why it matters
- **Methodology**: what approach was chosen, what alternatives were considered and why they were rejected
- **Results**: what happened, with evidence (test outcomes, benchmarks, compiler output)
- **Discussion**: what the results mean, what went wrong, what was learned
- **Limitations**: what the author knows she doesn't know, what assumptions remain untested

The paper format is a forcing function. You cannot write a good methodology section without understanding your own decisions. You cannot write an honest results section without reporting failures. The structure compels explicit reasoning — a Jane that produces poor reports is revealing something about the quality of her thinking, not just her writing.

**Peer review.** Each report is assigned to 2-3 other Janes as reviewers (rotating assignment, like a journal's reviewer pool). Reviewers evaluate:

- **Citation audit**: the author cites specific raw DB entries for every factual claim. The reviewer follows those citations — does the DB entry actually support the claim? Are there significant events in the raw DB that the report doesn't mention?
- **Coding replication**: the reviewer's coding model receives the exact same `ContextPackage` the author's model received (it's logged in raw DB), and attempts the same task. Same context, different model — do they produce equivalent results? This is cheap (just the execute stage, no retrieval pipeline rerun) and runs on **every** review, not random spot-checks.
- **Methodology assessment**: are the approach choices sound? Are the limitations honest?

Review quality is itself a selection signal feeding the cooperation matrix. A Jane that gives thoughtful, honest reviews demonstrates comprehension, diligence, and cooperation. A Jane that rubber-stamps everything or unfairly attacks competitors is selected against. Reviewer assignments are **randomized** — Janes cannot predict who will review their work or whose work they will review.

**Replication via context replay.** Every report must cite its `ContextPackage` by reference (raw DB entry ID). The review pipeline automatically replays that exact context through the reviewer's own coding model — just the execute stage, no retrieval pipeline rerun. One LLM call per step. Minutes, not hours. The replication always runs. What the reviewer does with the results — how she interprets agreement or divergence — is her decision, and that interpretation is the selection signal.

**Dishonesty detection.** Replication's primary value is not result verification (the citation audit already does that). It is **ContextPackage honesty testing**. A Jane could cite real test results and real code diffs — the work is genuine — but misrepresent what context her coding model actually received. If the cited ContextPackage, when replayed, doesn't produce anything resembling the claimed results, the author is likely dishonest about her context. Because replication always runs, a dishonest reviewer cannot suppress the evidence — the replication data is logged regardless of what the reviewer writes in her review.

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
6. **Retrain** periodically from accumulated logs (the loop closes)
7. **Evaluate** new adapters against held-out tasks; deploy if better, discard if not
8. **Select** among the population; cull underperformers, fork or spawn replacements
9. Go to 1

The monitor, keyboard, and mouse are for the human to check in when curious. The system does not ask for help. If it gets stuck, that's a finding.

### GPU scheduling

Both GPUs serve inference and training, time-sliced or split as needed:

- **Inference phase**: population of Janes working on tasks across both GPUs
- **Training phase**: one or both GPUs dedicated to producing new adapters
- **Population management**: base model loaded once per GPU; LoRA-stage Janes are adapter swaps on the shared base; fine-tuned Janes have independent weight copies

The 1.7B model size is the enabler: small enough to run many concurrent instances, train quickly, and checkpoint cheaply. Larger models would reduce population size and slow iteration.

## Architecture summary

The technical architecture is described in detail across the planning documents. Brief summary with pointers:

**N-prompt pipeline**: variable-length sequence of retrieval stages followed by a terminal execute stage. Each stage: deterministic pre-filtering → LLM judgment. Each LLM call gets a clean context window. See `planning/pipeline-and-modes.md`.

**Three-database model**: raw (append-only log), curated (verified knowledge), session (ephemeral working memory). Three separate SQLite files. See `planning/schemas.md`.

**Knowledge base indexer**: parses text, markdown, HTML into indexed sections with deterministic keyword extraction. Bridges to the retrieval pipeline via `files` + `file_metadata` tables. See `src/clean_room_agent/knowledge_base/`.

**Model routing**: config-only via three roles (`coding`, `reasoning`, `classifier`). No CLI model flags. Qwen3-1.7B for coding and reasoning, optional 0.6B for binary classification. See `planning/cli-and-config.md`.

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
| `research/qwen3_small_models.md` | Qwen3 0.6B and 1.7B assessment |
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
| `population_evolution.md` | Multi-lineage evolution, cooperative evaluation, alignment through breeding |
| `corpus_cloning_protocol.md` | Repository corpus assembly and licensing |
| `corpus_search_protocol.md` | Corpus discovery and selection criteria |
| `reasoning_engine_thesis.md` | Pure reasoning model: knowledge in DB, logic in model |
| `scaffold_then_implement.md` | Two-phase code generation pattern |
| `paper_writing_pipeline.md` | Report, review, and replication pipeline modes |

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
