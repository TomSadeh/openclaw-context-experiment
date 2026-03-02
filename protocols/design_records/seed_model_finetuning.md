# Seed Model Strategy — Design Record

**Date:** 2026-03-02
**Status:** Active (Qwen 3.5 small models released 2026-02-16; evaluation pending A/B testing)
**Depends on:** `pretraining_data_strategy.md`, `reasoning_engine_thesis.md`, `qwen35_model_evaluation.md`
**Supersedes:** Earlier draft (2026-03-01) that proposed pre-deployment teacher-student LoRA training.

## Problem Statement

The air-gapped machine needs a starting model that can do useful work from day one. The question is what "starting" means — does the model need specialized fine-tuning before deployment, or is the raw base model sufficient given the pipeline architecture?

## Decision

Ship raw base models. The pipeline is the teacher.

The N-prompt pipeline architecture — system prompts, binary decomposition, KB retrieval, compilation feedback, retry loops, adjustment rounds — already provides at runtime everything that seed LoRAs would bake into weights. Instead of training LoRAs on synthetic teacher-generated examples before deployment, validate the pipeline on Layer 0 tasks using the development PC, iterate until it works, then ship.

LoRAs are trained post-deployment on real failure data from real tasks, targeting empirically observed failure modes — not speculative ones.

## Why the Pipeline Replaces Seed LoRAs

The original seed LoRA strategy assumed the base model needs to learn output patterns (report structure, JSON format, citation conventions, C code idioms) before deployment. But the pipeline already handles all of these:

| What LoRAs would teach | What the pipeline already does |
|---|---|
| Report structure | System prompt defines the format per stage |
| JSON output format | Schema validation + retry on parse failure |
| Citation conventions | System prompt + default-deny on missing citations |
| C code patterns | KB retrieval puts K&R, CERT C, reference code in context |
| Planning decomposition | Binary decomposition reduces each call to atomic judgments |
| Error recovery | Compilation feedback + adjustment loops + deterministic recovery |

**The key insight: each task Jane does is small by design.** Binary decomposition reduces every LLM call to either:
- A binary classification (0.6B): "Does B depend on A?" — trivially simple
- A focused generation (1.7B): "Implement this function given this stub and contract" — non-trivial but scoped

For focused generation, the model gets curated context (the retrieval pipeline's job), an explicit output format (the system prompt's job), and deterministic feedback (compilation, test results). The model's weights just need basic language competence and reasoning — the pipeline handles everything else.

**What about retry cost?** If the base model produces bad JSON 30% of the time, the retry loop catches it at the cost of 1.4x the calls. On local GPUs, calls are free — the cost is latency, not money. And the retry rate is logged, providing the exact signal needed to decide whether a LoRA would help.

**What about C code quality?** If the model writes syntactically incorrect C, the compilation loop catches it and provides the error message for the next attempt. If it writes semantically wrong C, the test suite catches it and the adjustment round fixes the plan. The pipeline is designed to be robust to model failures.

## Base Model Selection

### Primary Candidates: Qwen 3.5 Small Models (Released)

Qwen 3.5 small models released 2026-02-16 on HuggingFace. Actual sizes differ from predictions:

| Role | Predicted | Actual | Architecture |
|------|-----------|--------|-------------|
| Reasoning | 1.5-2B dense | **Qwen3.5-2B** (2B) | Hybrid GDN + MoE, 262K context |
| Classifier | 0.5B dense | **Qwen3.5-0.8B** (0.9B actual) | Hybrid GDN + MoE, 262K context |
| (contingency) | — | **Qwen3.5-4B** (5B actual) | Hybrid GDN + MoE, 262K context |

**Key differences from predictions:**
- **Not dense** — uses hybrid Gated DeltaNet (linear attention, 3:1 ratio with standard attention) + sparse MoE. LoRA compatibility with GDN layers needs empirical validation.
- **Natively multimodal** — all models include vision encoder. No text-only variants. Vision weights retained for future use (paper figures, diagram understanding).
- **262K native context** — 8x larger than the 32K minimum requirement. Enables aggressive context window compression during base fine-tuning (262K → 32K for reasoning, 262K → 4K for classifier), concentrating attention patterns into the operating range.
- **Benchmark gains**: Qwen3.5-2B shows +15 MMLU-Pro, +11.5 GPQA over Qwen3-1.7B, but -7 IFEval (instruction following regression).

**Evaluation plan:** A/B test both model families through `cra audit` reference tasks before committing. See `qwen35_model_evaluation.md` for the full 3-phase plan. No fine-tuning investment in either family yet.

**Ollama availability:** Not yet in official Ollama library (as of 2026-03-02). Unsloth has GGUF exports available. Expected on Ollama within days. The 4B is pulled as a contingency in case the 2B proves insufficient for structured enumeration tasks.

### Baseline: Qwen 3 1.7B + 0.6B

Qwen 3 models remain the known-good baseline. Already assessed in `research/qwen3_small_models.md`. Standard transformer architecture with well-understood LoRA/PEFT support. 32K native context (no compression opportunity on reasoning model).

### Classifier Model

The classifier handles binary classification tasks (scope judgment, relevance filtering, dependency judgment). Qwen3.5-0.8B (0.9B actual) replaces the predicted 0.5B. Slightly larger than Qwen3-0.6B (+50% parameters) but with 262K native context enabling 65x compression to 4K — a massive attention concentration advantage. The 0.8B has known thinking loop issues in thinking mode, but classifier tasks use non-thinking mode exclusively.

## Pre-Deployment Validation: Layer 0

Instead of training seed LoRAs on synthetic data, validate the pipeline end-to-end on Layer 0 tasks using the development PC with Ollama.

### Why Layer 0

Layer 0 is the actual first work Jane will do on the air-gapped machine — basic C infrastructure (data structures, memory management, string handling). It's genuinely easy compared to later layers, which makes it the right difficulty level for validation:
- If Jane can't do Layer 0 with the pipeline supporting her, LoRAs won't save her — the problem is deeper (model capacity, decomposition strategy, or pipeline bugs).
- If Jane can do Layer 0, we have empirical evidence the architecture works plus real logged data from real tasks.

### Iteration Loop

1. Run `cra solve` on a Layer 0 task with the base model
2. Observe where it fails (the raw DB logs everything)
3. Fix the pipeline — further decomposition, better system prompts, KB content gaps, retrieval tuning
4. Repeat until Layer 0 tasks succeed reliably
5. Ship to the air-gapped machine

This is cheaper, faster, and more informative than training LoRAs:
- **Cheaper:** No cloud GPU, no teacher API costs. Runs on the development PC.
- **Faster:** Each iteration is a pipeline run (minutes), not a training run (hours).
- **More informative:** Failures reveal pipeline bugs and decomposition gaps, which LoRAs wouldn't fix anyway.

### What "Succeeds Reliably" Means

- The model produces correct C code that compiles (possibly after retry)
- Test suite passes (possibly after adjustment rounds)
- The retry/adjustment rate is logged — a baseline for post-deployment comparison
- The pipeline doesn't hit unrecoverable failures (parse failures that exhaust retries, adjustment loops that diverge)

Perfection isn't required. Layer 0 tasks should succeed eventually, with the pipeline's recovery mechanisms doing their job. The retry rate and adjustment count are the metrics — not first-attempt success rate.

## What Ships to the Air-Gapped Machine

1. **Reasoning base model** — Qwen3.5-2B or Qwen3-1.7B (pending A/B test), unmodified base weights
2. **Classifier base model** — Qwen3.5-0.8B or Qwen3-0.6B (pending A/B test), unmodified base weights
3. **Pipeline** — the clean-room agent runtime, validated on Layer 0
4. **Seed corpus** — the pre-training data from `pretraining_data_strategy.md` (for future from-scratch training)
5. **Reference repos** — full clones from `c_repos.md`
6. **Knowledge base sources** — textbooks, standards documents, reference material

No LoRAs. No synthetic training data. No teacher-generated examples. The pipeline is the seed.

## Post-Deployment LoRA Training

LoRAs are trained after deployment, on real data from real tasks, targeting empirically observed failure modes.

### When to Train a LoRA

A LoRA is justified when the logs show a **systematic failure pattern** that:
1. Occurs repeatedly across different tasks (not a one-off)
2. Cannot be fixed by further decomposition or prompt engineering
3. Has a clear training signal (the raw DB contains both the failures and the eventual correct outputs)

Examples of patterns that might warrant a LoRA:
- Base model consistently produces invalid JSON despite explicit format instructions → train a format-compliance LoRA
- Base model generates Python-style C (no explicit memory management, missing includes) → train a C-idiom LoRA
- Base model fails at dependency reasoning even with binary decomposition → train a dependency-judgment LoRA for the 0.6B

Examples of patterns that don't warrant a LoRA:
- Base model struggles with a specific type of C construct → add it to the KB
- Base model misunderstands task intent → improve the task analysis prompt
- Base model includes irrelevant files → tune the retrieval stages

### Training Data Source

The raw DB logs every LLM call with full I/O, tagged by task outcome. For any systematic failure:
- **Negative examples:** Calls where the model produced bad output (wrong format, incorrect code, failed compilation)
- **Positive examples:** Calls where the model (possibly after retries) produced correct output, or where the adjustment round produced the correct fix
- **Volume:** Jane generates ~0.5-1B tokens/day of logged activity. A few days of operation provides enough examples for targeted LoRA training.

### Training Infrastructure

LoRA training happens on the air-gapped machine's dedicated training GPU (1× RTX 5090 32GB, see `hardware_split_inference_training.md`). QLoRA on a 1.7B model uses ~4-6 GB VRAM and trains in 0.5-1.5 hours per 10K examples. No cloud compute needed. Inference continues uninterrupted on the separate inference GPUs during training.

## Deferred: Teacher-Student Distillation

The original strategy of generating synthetic training data from a large teacher model (Qwen 3.5 Plus API) is preserved as an escalation path, not the default.

### When to Escalate

If Layer 0 validation fails — the base model cannot do useful work even with the full pipeline supporting it — and the failures are not fixable by pipeline iteration (decomposition, prompts, KB), then teacher-student distillation becomes relevant.

### Preserved Cost Estimates (for reference)

**Teacher model pricing (March 2026):**

| Model | Input | Output | Provider |
|---|---|---|---|
| Qwen 3.5 Plus | $0.10/M tokens | $0.40/M tokens | OpenRouter |
| Qwen 3.5 Dense | $0.25/M tokens | $2.00/M tokens | OpenRouter |
| Qwen-Plus (Alibaba direct) | ~$0.11/M tokens | ~$0.44/M tokens | Alibaba Cloud |

For 60K examples: ~$27-130 for teacher generation + $20-60 for cloud GPU training. Total $70-240 including iteration. Trivial cost, but unnecessary if the pipeline handles the bootstrap.

## Relationship to Pre-Training Strategy

| | Seed Strategy (this doc) | From-Scratch Pre-Training |
|---|---|---|
| **When** | Before air-gap, on development PC | After months of Jane's operation, on local hardware |
| **What** | Pipeline validation on Layer 0 tasks | Full pre-training from initial weights |
| **Data** | None (pipeline is the seed) | Seed corpus + Jane's output (~10B+ tokens) |
| **Goal** | Verify pipeline + base model can do Layer 0 | Build a purpose-trained reasoning engine |
| **Cost** | $0 (runs locally) | Days of local GPU time |
| **Result** | Validated pipeline + raw base models | Next-generation model, potentially smaller |

The pipeline is the bridge — gets Jane started producing useful work (and training data) immediately. The from-scratch pre-training is the destination — a purpose-built reasoning engine trained on Jane's own structured output.

## Relationship to Further Decomposition

The pipeline's binary decomposition is not finished. Current calls that still require the 1.7B model to read large context and enumerate results (change point enumeration, symbol targeting) can be further decomposed — just as planning was decomposed into binary dependency judgments, and scaffolding was decomposed into per-function implementation.

Each round of decomposition reduces the cognitive demand on the model, which:
- Makes the base model more likely to succeed without LoRAs
- Makes any eventual LoRA more targeted (less to teach per adapter)
- Increases the number of calls but decreases per-call complexity (favorable tradeoff on local GPUs)

Further decomposition is a pipeline improvement, not a model improvement. It happens during pre-deployment validation on Layer 0.

## Open Questions

- ~~**Qwen 3.5 small dense model sizes and capabilities.** Update this document when released.~~ **Resolved:** Released 2026-02-16. Sizes: 0.8B, 2B, 4B, 9B. Hybrid GDN architecture (not dense as predicted). See `qwen35_model_evaluation.md`.
- **Layer 0 task definitions.** Need concrete Layer 0 task specifications to run pre-deployment validation. These are the actual tasks Jane will start with on the air-gapped machine.
- **Base model threshold.** How bad can the base model be before LoRAs become necessary? The retry/adjustment loops provide significant tolerance, but there's some floor below which the model can't produce useful output at any retry count. Empirical — Layer 0 validation answers this.
- **Decomposition ceiling.** How far can binary decomposition go? At some point, further decomposition produces more calls than the quality improvement justifies. The tradeoff is latency (more calls, each fast) vs. quality (fewer calls, each harder). On local GPUs with fast inference, latency is cheap.
