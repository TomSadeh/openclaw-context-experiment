# Pre-Training Data Strategy — Design Record

**Date:** 2026-03-01
**Status:** Proposed
**Depends on:** `population_evolution.md`, `reasoning_engine_thesis.md`, `c_language_choice.md`

## Problem Statement

Jane will train models from scratch — up to 2B parameters, trending smaller over time as the architecture matures. Standard scaling laws (Chinchilla: ~40B tokens for a 2B model) assume general-purpose models on web data, where the model must memorize facts in its weights. That is explicitly not our goal. The knowledge base handles factual recall; the model only needs reasoning. What pre-training data does a reasoning-only model need, and how much?

## Decision

Three-mechanism separation: pre-training teaches reasoning **form**, fine-tuning teaches reasoning **quality**, the knowledge base provides **facts**. Pre-training does not need quality-filtered data because it teaches form, not content. A minimum viable seed corpus (~5-8B tokens of curated scientific papers, textbooks, and reference code) bootstraps the first model. Jane's own logged output (~0.5-1B tokens/day) becomes the dominant data source within weeks of operation. The data problem is solved by construction — Jane produces more pre-training data than she can consume before she finishes building her own training infrastructure.

## The Three-Mechanism Separation

| Mechanism | What it teaches | Data source | Quality filtering |
|-----------|----------------|-------------|-------------------|
| **Pre-training** | Reasoning **form** | All data — papers, reports, code, textbooks | None needed — form is constant regardless of content quality |
| **Fine-tuning (LoRA)** | Reasoning **quality** | Selected data — outcome-filtered, cherry-picked successful traces | Heavy — only traces that led to successful outcomes |
| **Knowledge base** | **Facts** | Indexed reference material | Curated by construction (textbooks, reference implementations) |

This separation is load-bearing. Pre-training on all data (including bad reasoning traces) works because:

1. **Form is constant across quality.** A bad scientific paper still has: hypothesis → methodology → results → discussion → limitations. A bad Jane report still has: problem statement → approach → evidence → conclusion → citations. The model learns "structure reasoning as claim + evidence + limitation" from every example, good or bad.

2. **Bad content averages out.** Different bad reports are wrong about different things. No systematic bias in the factual errors — they're random noise in the gradient. Good structural patterns are consistent signal. Signal accumulates; noise cancels.

3. **Facts don't need to stick.** Even if some wrong conclusions leak into the weights, the KB provides the authoritative answer at inference time. A model with some leaked bad facts but strong reasoning form is dramatically better than a model trained on Common Crawl, which has systematically wrong information at scale.

The scientific paper analogy is precise: bad papers still teach the correct reasoning form, even when their conclusions are wrong. Peer review already verified the form (structure, citations, methodology section). The content may be disputed, retracted, or simply incorrect — but the form persists because it's the convention, not the finding. Pre-training on bad papers teaches a model to reason in the form of science. Pre-training on Jane's bad reports teaches a model to reason in the form of Jane.

## Why Standard Scaling Laws Don't Apply

**Chinchilla** (Hoffmann et al., 2022) prescribes ~20 tokens per parameter for compute-optimal training. For a 2B model: ~40B tokens. But Chinchilla assumes:

- General-purpose models that must store world knowledge in weights
- Web-crawl data with low signal density
- Single-epoch training (each token seen once)
- The model is the knowledge source (no external retrieval)

None of these hold for Jane:

- **The model is a reasoning engine, not an encyclopedia.** The KB handles factual recall. The model needs to learn how to reason, not what to reason about.
- **The training data is curated.** Scientific papers, textbooks, and Jane's own structured reports have much higher reasoning-signal density per token than web crawl.
- **Multiple epochs are acceptable.** High-quality data bears re-reading — the model extracts different patterns on different passes. Unlike web crawl where repeated exposure causes memorization of noise.
- **External retrieval at inference time.** The model never needs to recall a fact from weights because the retrieval pipeline provides relevant knowledge in every context window.

**Phi-1** (Gunasekar et al., 2023) is the better reference: 1.3B model trained on ~7B tokens of curated textbook-quality data outperformed much larger models trained on web crawl. That's ~5x less data than Chinchilla would prescribe, with better results on the target tasks. The mechanism: curated data has dramatically higher information density per token.

## The Seed Corpus

The seed corpus is the initial pre-training data — prepared on the development PC before the air-gapped machine starts running. Its purpose is to bootstrap functional reasoning in the first model. It does not need to be comprehensive; it needs to be good enough that Jane can start producing useful work (and therefore useful training data).

### Composition

| Source | Tokens | Role |
|--------|--------|------|
| Scientific papers (curated CS, math, physics from arXiv) | 3-5B | Diverse reasoning forms: hypothesis, methodology, evidence evaluation, structured argumentation |
| High-quality code (reference repos from `c_repos.md`, well-documented C) | 1-2B | Precise logic, type discipline, error handling, C idioms, test-driven patterns |
| Textbooks (K&R, CERT C, algorithms, OS, compilers) | 0.3-0.5B | Pedagogical explanation, worked examples, concept progression |
| Structured reference material (man pages, language standards, API docs) | 0.2-0.5B | Precise specification language, contract-style documentation |
| **Total seed** | **~5-8B** | |

### Selection Criteria for Scientific Papers

Not all arXiv papers are equally useful. Priority:

1. **CS systems papers** — closest to Jane's domain. Compiler papers, OS papers, database papers, networking papers. Dense in structured reasoning about concrete artifacts.
2. **Mathematics papers** — proof structure teaches deductive reasoning. Theorem → proof → corollary progression is the archetype of structured argumentation.
3. **Physics papers** — hypothesis → experiment → analysis → conclusion. Teaches empirical reasoning.
4. **ML/AI papers** — methodology sections teach experimental design. But over-representation risks: the model learning to write ML papers instead of learning to reason.

Avoid: survey papers (low reasoning density), very short papers, papers that are primarily data/tables.

### Storage

5-8B tokens ≈ 20-35GB of raw text. Tokenized and processed: ~15-25GB. Trivial relative to the 16TB HDD.

## Jane's Output as Pre-Training Data

### Volume

A 1.7B model on RTX 5090 generates ~200-500 tokens/sec per instance. With 10 instances running 24/7:

- **Output tokens**: 10 × ~300 tok/s × 86,400 sec/day ≈ **260M tokens/day**
- **Input tokens** (also logged — full I/O): context windows with code, KB content, prior reasoning. Typically 2-3x output volume.
- **Total logged**: **~0.5-1B tokens/day**

Even at 1/10th this rate (pessimistic: smaller models, overhead, idle time), that's ~50-100M tokens/day — enough for a full from-scratch training dataset (~10B tokens) in 3-6 months.

**The data problem is solved by construction.** Building Layer 0 through Layer 4 of the C infrastructure stack takes far longer than accumulating sufficient pre-training data. By the time Jane builds her own training infrastructure (Layer 3: CUDA kernels, model loader, training loop), she's sitting on more high-quality, domain-specific, structured reasoning data than she could ever use for a single training run.

### What Makes Jane's Output Uniquely Valuable

No external corpus provides:

- Structured reasoning traces over Jane's specific codebase and architecture
- Full LLM I/O pairs (input context + output reasoning) for every pipeline stage
- Outcome-labeled traces (which reasoning led to successful task completion)
- Report structure (problem → methodology → results → discussion → limitations) applied to real coding tasks
- Citation chains to raw DB entries (verifiable reasoning, not just plausible text)
- Cross-improvement traces (reading and critiquing others' code)
- Review and replication data (same context, different model — controlled comparison)

### Quality Concerns Are Bounded

Early Jane output will contain:
- Wrong conclusions about specific code
- Inefficient approaches to specific problems
- Incomplete reasoning chains
- Incorrect factual claims about the codebase

Why this doesn't matter for pre-training:

1. **Variance averages out.** Different reports are wrong about different things. No systematic bias — wrong conclusions are random noise in the gradient.
2. **Form is constant.** Even bad reports follow the correct structure: state problem, describe approach, show evidence, acknowledge limitations, cite sources. The model learns the pattern, not the specific conclusions.
3. **Fine-tuning handles quality.** Pre-training teaches form; LoRA fine-tuning (outcome-filtered) teaches quality. The separation is clean.
4. **The KB corrects facts.** At inference time, the retrieval pipeline provides authoritative knowledge. Leaked bad facts from pre-training are overridden by KB content in the context window.
5. **Still better than the alternative.** A model with some leaked bad facts but strong reasoning form and domain-specific patterns is dramatically better than a generalist pre-trained on Common Crawl.

## Training Timeline

### Phase 1: Seed Pre-Training (Before Air-Gap)

Prepare on development PC:
1. Curate seed corpus (~5-8B tokens): download arXiv papers, assemble textbooks, index reference repos
2. Pre-train initial 1.7B model (or smaller) on seed corpus
3. Validate: model produces structured reasoning, follows report format, handles C code
4. Transfer to air-gapped machine with the full system

### Phase 2: Jane Runs and Accumulates (Months 1-3)

Jane works on Layer 0-4 build targets using the seed-pre-trained model + LoRA fine-tuning from logged activity:
- Logged output accumulates: ~15-90B tokens per month (depending on throughput)
- LoRA fine-tuning improves task-specific performance continuously
- Raw DB grows as the append-only training corpus

### Phase 3: First From-Scratch Retraining (Month 3-6)

When the population decides (via training project proposal):
1. Assemble corpus: seed data + all Jane output to date
2. Jane's data dominates by volume (likely 80-90% of total)
3. Pre-train new, potentially smaller model from scratch
4. The new model benefits from domain-specific reasoning patterns that no external corpus provides
5. Deploy, evaluate, reallocate slots if the new model outperforms

### Phase 4: Subsequent Retrainings

Each iteration:
- More Jane data available (growing daily)
- Seed corpus becomes a smaller fraction
- Models may shrink further (less parameter count needed as reasoning patterns are more deeply trained)
- The flywheel: smaller model → faster inference → more tokens/day → more training data → better next model

## The Data Flywheel

```
Smaller model
    ↓
Faster inference (more tok/s per instance)
    ↓
More tokens/day logged
    ↓
More pre-training data available
    ↓
Better next model (or same quality, even smaller)
    ↓
(repeat)
```

This flywheel has natural limits — reasoning quality doesn't scale linearly with data volume, and there's a minimum model size below which reasoning degrades regardless of data quality. But within the operating range (0.5-2B parameters), each iteration of the flywheel improves the data-to-model ratio.

## Relationship to Other Design Records

- **`reasoning_engine_thesis.md`**: The pre-training strategy is a direct implementation of the reasoning engine thesis — knowledge in the KB, reasoning in the model. Pre-training teaches reasoning form, not factual knowledge.
- **`population_evolution.md`**: Training projects are how the population decides to retrain from scratch. The data strategy provides the corpus; the population structure provides the governance.
- **`infrastructure_self_improvement.md`**: The validation gauntlet applies to newly pre-trained models. A from-scratch model must clear the performance gate before deployment.
- **`per_task_adapter_map.md`**: LoRA fine-tuning (quality-filtered) sits on top of pre-training (form-teaching). The 22 adapter targets define the fine-tuning layer; this document defines the pre-training layer beneath it.

## What This Does Not Solve

- **Seed corpus curation quality.** The seed is a one-time preparation step, but selecting which arXiv papers, which textbooks, and which reference code to include requires judgment. Bad seed selection doesn't kill the system (Jane's own data eventually dominates), but it slows the bootstrap.
- **Optimal corpus mixing ratio.** The proportion of papers vs. code vs. textbooks vs. Jane's output in each training run is an experimental parameter. No theoretical basis for the optimal mix — it must be discovered empirically.
- **Diminishing returns on Jane's data.** After enough Jane output, additional traces may contribute less. The model may saturate on Jane-specific reasoning patterns while remaining weak on patterns only found in external data. Maintaining some fraction of seed corpus in every training run may be necessary.
- **Catastrophic forgetting.** Retraining from scratch on a Jane-dominated corpus might lose general reasoning patterns from the seed data. Mixing ratios and evaluation on held-out diverse reasoning tasks are the mitigation.
- **Data storage growth.** At ~0.5-1B tokens/day (~2-5GB/day of raw text), storage grows at ~0.7-1.8TB/year. The 16TB HDD handles several years of continuous operation, but eventual data pruning or archival may be needed.
