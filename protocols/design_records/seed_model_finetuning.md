# Seed Model Strategy — Design Record

**Date:** 2026-03-02
**Status:** Active (Qwen 3.5 small models released 2026-02-16; evaluation pending A/B testing)
**Depends on:** `pretraining_data_strategy.md`, `reasoning_engine_thesis.md`, `qwen35_model_evaluation.md`
**Supersedes:** Earlier draft (2026-03-01) that proposed pre-deployment teacher-student LoRA training.

## Problem Statement

The air-gapped machine needs a starting model that can do useful work from day one. The question is what "starting" means — does the model need specialized fine-tuning before deployment, or is the raw base model sufficient given the pipeline architecture?

## Decision

Run Layer 0 on the dev PC with raw base models. Use the logged activity to full-fine-tune the base models (context compression + C coding style + IN2). Ship the fine-tuned models to the air-gapped machine. Withhold the Layer 0 code and training data — Jane recreates Layer 0 from scratch.

### Revised Strategy (Mar 2026): Train-Then-Ship

The original decision was "ship raw base models, the pipeline is the teacher." That holds for task-specific capabilities — the pipeline compensates for a model that doesn't know C idioms or JSON formats at runtime via system prompts, KB retrieval, compilation feedback, and retry loops.

But the pipeline **cannot compensate for structural model-level inefficiencies**:
- A model attending across 262K positions when it only ever sees 32K wastes attention compute on every single call
- A model with no C exposure generates Python-style code that fails compilation repeatedly
- A model with no positional robustness training loses signal in the middle of curated context

These are fixed costs per LLM call that no amount of prompt engineering eliminates. Context compression, C coding style, and IN2 positional robustness must be baked into the weights before deployment. The only question was where the training data comes from.

**Answer: Layer 0.** Run the 47 Layer 0 tasks on the dev PC with the raw base model + pipeline. The base model will struggle — and that's the point. Every failed compilation, every retry cycle, every adjustment round produces training pairs. The worse the base model performs, the more training data we get. This is a virtuous cycle: bad base model → many failures → lots of training data → better fine-tuned model.

### Why the Pipeline Still Matters

The pipeline is still the teacher for task-specific capabilities. The fine-tune handles three cross-cutting objectives only:

| Fine-tune objective | What it does | Why the pipeline can't |
|---|---|---|
| Context compression (262K → 32K/4K) | Concentrates attention patterns into operating range | Structural — no prompt can change RoPE frequencies |
| C coding style | Reduces Python-prior interference, teaches C idioms | Pipeline compensates via retries, but each retry costs latency |
| IN2 positional robustness | Uniform attention across the context window | Pipeline can't control where the model attends |

Everything else — report structure, JSON format, planning decomposition, error recovery — the pipeline handles at runtime via system prompts, binary decomposition, and retry loops. Those don't need to be in the weights.

### The Withholding Test

The fine-tuned models ship to the air-gapped machine **without** the Layer 0 code or training data. Jane recreates Layer 0 from scratch using:
- The fine-tuned model (which learned C patterns and compressed attention from the dev PC run)
- The knowledge base (K&R, CERT C, reference repos — same as the dev PC run)
- The pipeline (retrieval, decomposition, compilation feedback — same as the dev PC run)

What's withheld:
- The Layer 0 source code (so Jane can't retrieve her own previous solutions)
- The raw DB from the dev PC run (so there's no training data contamination)
- The task-specific LoRAs (none exist yet — only the full fine-tune ships)

This is a genuine capability test. If the fine-tuned model recreates Layer 0 faster and with fewer retries than the raw base model did on the dev PC, the fine-tuning transferred the *process* of writing C, not memorized the *output*. At 2B parameters with a full fine-tune, verbatim memorization of specific code is implausible — the model learns patterns (how to structure an allocator, how to handle hash collisions) not specific implementations.

**Comparison metric:**

| | Dev PC run (control) | Air-gapped recreation (treatment) |
|---|---|---|
| Model | Raw base | Full-fine-tuned on control's data |
| Pipeline | Same | Same |
| Knowledge base | Same | Same |
| Layer 0 code | Produced | Withheld |
| Training data | Produced | Withheld |
| Measured | Retry rate, compile rate, test pass rate, time | Same metrics — compare |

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

## Pre-Deployment: Layer 0 Run + Full Fine-Tune

### Phase 1: Run Layer 0 with Raw Base Models

Run all 47 Layer 0 tasks on the dev PC with the raw base model + pipeline. This serves two purposes simultaneously:

1. **Pipeline validation.** Identify and fix pipeline bugs, decomposition gaps, KB content holes, retrieval failures. Every pipeline fix benefits both the dev PC run and the eventual air-gapped deployment.
2. **Training data collection.** Every LLM call is logged to the raw DB with full I/O. Failures are the primary product — the worse the base model is at C, the more training data we collect.

### Iteration Loop (Pipeline Debugging)

1. Run `cra solve` on a Layer 0 task with the base model
2. Observe where it fails (the raw DB logs everything)
3. Fix the pipeline — further decomposition, better system prompts, KB content gaps, retrieval tuning
4. Repeat until Layer 0 tasks succeed reliably (possibly after many retries)
5. Proceed to Phase 2

"Succeeds reliably" does NOT mean first-attempt success. It means:
- The model eventually produces correct C code that compiles (after retries)
- Test suite eventually passes (after adjustment rounds)
- The pipeline doesn't hit unrecoverable failures (parse failures that exhaust retries, adjustment loops that diverge)

High retry rates are expected and desirable — each retry is a training pair.

### Expected Training Data Volume

The base model will struggle with C. This is the point — failures multiply training data:

| Source | Per task (optimistic) | Per task (realistic) | × 47 tasks |
|--------|----------------------|---------------------|------------|
| Binary judgments | 50-100 | 50-100 | 2,350-4,700 |
| Structured enumeration | 5-15 | 10-30 (retries) | 470-1,400 |
| Code generation attempts | 10-50 | 50-200+ (3-10 attempts per function) | 2,350-9,400+ |
| Adjustment rounds | 2-5 | 10-30 (multiple plan revisions) | 470-1,400 |
| Compiler error→fix pairs | 5-10 | 30-100+ (gold data) | 1,400-4,700+ |
| **Total** | **~3K-8K** | **~7K-21K** | **~7K-22K+** |

The compiler error→fix pairs are the most valuable data: they directly teach C-specific patterns (missing includes, pointer errors, memory management). DPO preference pairs come naturally — "code that didn't compile" vs "code that did" from the same function.

### Phase 2: Full Fine-Tune

After Layer 0 completes (or enough tasks complete to produce sufficient data), run the base model full fine-tune. This combines four data sources in a single training run:

| Objective | Data source | Volume |
|-----------|------------|--------|
| Context compression (262K → 32K/4K) | RoPE frequency retraining (structural, minimal data) | — |
| C coding style | Layer 0 code generation + error→fix pairs | ~5K-15K real pairs |
| IN2 positional robustness | Synthetic positional QA data (generated, unlimited) | ~10K-50K synthetic |
| Fail-fast patterns | Fail-fast corpus from reference repos | ~5K-10K |

**Total: ~20K-75K training pairs.** This is comfortably in range for a full fine-tune of a 2B model (10K-100K for meaningful capability shift).

**Two fine-tune runs:**
- **Reasoning model** (2B → 32K context): C coding style + IN2 + fail-fast + context compression. Training time: ~2-6 hours on RTX 5090 (or dev PC GPU, slower).
- **Classifier model** (0.8B → 4K context): Context compression + IN2. The 5K+ binary judgment pairs provide the training data. Training time: ~1-2 hours.

### Phase 3: Validate the Fine-Tuned Models

Before shipping, re-run a subset of Layer 0 tasks with the fine-tuned models to verify improvement:
- Does retry rate decrease vs the raw base model run?
- Does first-attempt compile rate increase?
- Does the fine-tuned model produce more idiomatic C?
- Do binary judgment accuracy metrics improve on the classifier?

If no measurable improvement, the fine-tune failed — debug before shipping. If improvement is clear, proceed to deployment.

## What Ships to the Air-Gapped Machine

1. **Fine-tuned reasoning model** — Qwen3.5-2B or Qwen3-1.7B (pending A/B test), full-fine-tuned on Layer 0 data (context compression + C coding style + IN2 + fail-fast)
2. **Fine-tuned classifier model** — Qwen3.5-0.8B or Qwen3-0.6B (pending A/B test), full-fine-tuned (context compression + IN2)
3. **Raw base models (unmodified)** — for A/B comparison on the air-gapped machine and as future retraining checkpoints
4. **Full-window base model** — unmodified base with original 262K context, for audit/fallback (see training-strategy.md Section 2.6)
5. **Pipeline** — the clean-room agent runtime, validated on Layer 0
6. **Seed corpus** — the pre-training data from `pretraining_data_strategy.md` (for future from-scratch training)
7. **Reference repos** — full clones from `c_repos.md`
8. **Knowledge base sources** — textbooks, standards documents, reference material

**What does NOT ship:**
- The Layer 0 source code (Jane recreates it from scratch — the capability test)
- The raw DB from the dev PC run (no training data contamination)
- Task-specific LoRAs (none exist yet — only the full fine-tune ships)

No LoRAs. No synthetic training data. No teacher-generated examples. The fine-tuned base models and the pipeline are the seed.

## Post-Deployment: Layer 0 Recreation + LoRA Training

### Layer 0 Recreation

Jane's first task on the air-gapped machine: recreate Layer 0 from scratch using the fine-tuned models. This is both useful work (she needs the Layer 0 infrastructure) and the definitive validation of the fine-tuning.

The recreation run produces:
- **Performance comparison data.** Retry rates, compile rates, test pass rates vs the dev PC baseline. If the fine-tuned model is better, the training worked.
- **Fresh training data.** The recreation generates a new set of logged activity, independent of the dev PC data. This becomes the foundation for per-task LoRA training.
- **The actual Layer 0 code.** Which Jane needs for Layer 1 and beyond.

### Per-Task LoRA Training

After Layer 0 recreation, LoRAs are trained on the combined data from the recreation run, targeting per-task adapters (A1-A22 per `per_task_adapter_map.md`). This follows the execution priority in `training-strategy.md` Section 8:

1. **Binary judgment adapters (A1-A9)** first — highest data volume, simplest tasks, validates 0.8B viability
2. **Design/generation adapters (A15-A22)** second — highest impact on output quality
3. **Structured enumeration adapters (A10-A14)** last — most data-scarce

A LoRA is justified when the logs show a **systematic failure pattern** that:
1. Occurs repeatedly across different tasks (not a one-off)
2. Cannot be fixed by further decomposition or prompt engineering
3. Has a clear training signal (the raw DB contains both the failures and the eventual correct outputs)

### Training Infrastructure

LoRA training happens on the air-gapped machine's dedicated training GPU (1× RTX 5090 32GB, see `hardware_split_inference_training.md`). QLoRA on a 2B model uses ~4-6 GB VRAM and trains in 0.5-1.5 hours per 10K examples. No cloud compute needed. Inference continues uninterrupted on the separate inference GPUs during training.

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
| **What** | Layer 0 run + full fine-tune (context compression + C style + IN2) | Full pre-training from initial weights |
| **Data** | Layer 0 pipeline activity (~15K-25K real pairs + synthetic IN2) | Seed corpus + Jane's output (~10B+ tokens) |
| **Goal** | Ship a context-compressed, C-capable base model | Build a purpose-trained reasoning engine |
| **Cost** | Dev PC time for Layer 0 + hours for fine-tune | Days of local GPU time |
| **Result** | Fine-tuned base models + validated pipeline | Next-generation model, potentially smaller |

The fine-tuned base models are the bridge — context-compressed attention, C coding patterns, and positional robustness baked into the weights before Jane starts real work. The from-scratch pre-training is the destination — a purpose-built reasoning engine trained on Jane's own structured output.

## Relationship to Further Decomposition

The pipeline's binary decomposition is not finished. Current calls that still require the 1.7B model to read large context and enumerate results (change point enumeration, symbol targeting) can be further decomposed — just as planning was decomposed into binary dependency judgments, and scaffolding was decomposed into per-function implementation.

Each round of decomposition reduces the cognitive demand on the model, which:
- Makes the base model more likely to succeed without LoRAs
- Makes any eventual LoRA more targeted (less to teach per adapter)
- Increases the number of calls but decreases per-call complexity (favorable tradeoff on local GPUs)

Further decomposition is a pipeline improvement, not a model improvement. It happens during pre-deployment validation on Layer 0.

## Open Questions

- ~~**Qwen 3.5 small dense model sizes and capabilities.** Update this document when released.~~ **Resolved:** Released 2026-02-16. Sizes: 0.8B, 2B, 4B, 9B. Hybrid GDN architecture (not dense as predicted). See `qwen35_model_evaluation.md`.
- **Layer 0 task definitions.** Need concrete Layer 0 task specifications to run the dev PC Layer 0 run. These are the actual tasks Jane will recreate on the air-gapped machine. See `planning/layer0_task_inventory.md`.
- **Fine-tune validation threshold.** What improvement over raw base model justifies shipping the fine-tuned model? Proposed: ≥20% reduction in retry rate OR ≥15% improvement in first-attempt compile rate. If the fine-tune shows no improvement, debug before shipping — don't ship a model that didn't learn.
- **Decomposition ceiling.** How far can binary decomposition go? At some point, further decomposition produces more calls than the quality improvement justifies. The tradeoff is latency (more calls, each fast) vs. quality (fewer calls, each harder). On local GPUs with fast inference, latency is cheap.
- **Qwen3.5 GDN LoRA compatibility.** Does PEFT/Unsloth support LoRA on Gated DeltaNet layers? Full fine-tune is less affected (all parameters updated), but per-task LoRAs (Phase 4) depend on this. See `qwen35_model_evaluation.md`.
