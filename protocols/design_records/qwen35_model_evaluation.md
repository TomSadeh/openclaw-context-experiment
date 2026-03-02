# Qwen3.5 Model Evaluation and A/B Testing Plan

Date: 2026-03-02

## Context

Qwen3.5 small models released 2026-02-16. This evaluates them as potential replacements for the Qwen3 models currently in the architecture (Qwen3-1.7B reasoning, Qwen3-0.6B classifier). No fine-tuning investment has been made in Qwen3 models yet — timing is ideal for evaluation before committing.

## Model Mapping

| Role | Current (Qwen3) | Challenger (Qwen3.5) | Param change |
|------|-----------------|----------------------|-------------|
| Classifier (0.6B) | Qwen3-0.6B | Qwen3.5-0.8B (0.9B actual) | +50% |
| Reasoning (1.7B) | Qwen3-1.7B | Qwen3.5-2B | +18% |
| (eliminated tier) | — | Qwen3.5-4B (5B actual) | (re-evaluation candidate) |

## Architecture Change: Hybrid Gated Delta Networks

Qwen3.5 is NOT a standard transformer. This is a regime shift:

- **3:1 hybrid ratio**: 3 Gated DeltaNet (linear attention) layers per 1 standard softmax attention layer
- **Gated DeltaNet**: Based on [arxiv 2412.06464](https://arxiv.org/abs/2412.06464). Combines Mamba2's gated decay with delta rule hidden state updates. Linear-time complexity (vs quadratic for standard attention).
- **All models natively multimodal** (vision + text). No text-only variants in this release.
- **262K native context** across all sizes. Extensible to 1M with YaRN on 4B+.
- **Thinking/non-thinking modes** built in at all sizes.

### LoRA Implications

Standard LoRA targets Q/K/V/O attention projections. With 75% of layers being GDN (different weight matrices — gating parameters, delta rule parameters), LoRA adapter strategy needs empirical validation:

- **Best case**: PEFT/Unsloth already supports GDN layers, LoRA works across all layers.
- **Acceptable case**: LoRA targets only the 1-in-4 standard attention layers + FFN. Reduced adaptation surface but may suffice given the quality of the base.
- **Worst case**: Custom adapter code needed. Blocks adoption until resolved.

This is an empirical question — try it, measure loss curves, see what PEFT handles.

## Benchmark Comparison: Qwen3.5-2B vs Qwen3-1.7B

| Benchmark | Qwen3.5-2B | Qwen3-1.7B | Delta |
|-----------|-----------|-----------|-------|
| MMLU-Pro (non-thinking) | 55.3 | 40.2 | **+15.1** |
| MMLU-Pro (thinking) | 66.5 | 56.5 | **+10.0** |
| GPQA (thinking) | 51.6 | 40.1 | **+11.5** |
| SuperGPQA (thinking) | 37.5 | 31.2 | **+6.3** |
| MMLU-Redux | 69.2 | 64.4 | +4.8 |
| IFEval (non-thinking) | 61.2 | 68.2 | **-7.0** |

Massive knowledge/reasoning gains. IFEval regression (instruction following) is a concern for structured output parsing but may be offset by thinking mode improvements.

Coding benchmarks not published for 0.8B or 2B. The 4B has LiveCodeBench v6: 55.8, GPQA Diamond: 76.2.

## Key Insight: Context Window Compression Advantage

The training strategy (Section 2.3) already established that context reduction is a quality mechanism, not just a cost optimization. Qwen3.5's 262K native context makes this dramatically more powerful:

**Current plan (Qwen3):**
- 0.6B: 32K stock → 4K target (8x reduction)
- 1.7B: 32K stock → 32K target (no reduction needed)

**With Qwen3.5:**
- 0.8B: 262K stock → 4K target (65x reduction)
- 2B: 262K stock → 32K target (8x reduction)

The 2B case is the big win. Qwen3-1.7B at 32K stock had no room for context compression — the operating range already matched the model's trained range. Qwen3.5-2B at 262K stock gives a full 8x compression ratio on the reasoning model, matching what was previously only available on the classifier tier.

**Why this matters for quality**: The model learned long-range dependency patterns across 262K during pretraining. Compressing to 32K via RoPE retraining concentrates those attention patterns into the operating range. The model's capacity that was spread across 262K positions is now focused on 32K — every position gets more attention resolution. This is free performance on top of the already-superior base capability.

The 0.8B classifier case goes from 8x to 65x reduction. Whether this extreme ratio is feasible needs ablation (test 4K vs 8K vs 16K), but the headroom is massive.

## Vision Capability: Retain, Don't Strip

All Qwen3.5 models are natively multimodal. The vision encoder weights are baked in.

**Decision: Keep the base model weights intact.** Rationale:

1. **Future use is real.** Jane will eventually need vision for: reading figures in research papers, verifying plot/diagram outputs, understanding diagram-based documentation, visual code review (screenshot-based bug reports).
2. **VRAM cost is marginal at 2B scale.** The vision overhead in the 0.8B (0.9B actual) and 2B models is a small fraction of total parameters.
3. **Stripping vision weights is irreversible and risky.** May break model internals in unpredictable ways if the architecture expects vision pathways to exist.
4. **Keep a copy of the unmodified base** for eventual vision fine-tuning, separate from the context-compressed text-only variant.

## Evaluation Plan: A/B Testing via Pipeline

No need for community feedback or external benchmark results. The pipeline IS the benchmark.

### Phase 1: Raw Base Comparison (pre-fine-tuning)

Run both model families through the existing pipeline on reference tasks:

1. `cra audit` with Qwen3-1.7B (reasoning) + Qwen3-0.6B (classifier) — baseline
2. `cra audit` with Qwen3.5-2B (reasoning) + Qwen3.5-0.8B (classifier) — challenger
3. Compare: must_contain_recall, exclusion_accuracy, parse_success_rate, budget_utilization

Metrics that matter for our use case:
- **Structured output parse rate**: Does the model follow JSON/XML format instructions? (IFEval regression concern)
- **Binary judgment accuracy**: Does 0.8B match or exceed 0.6B on yes/no tasks?
- **Code edit quality**: Do search/replace edits apply cleanly?
- **Planning coherence**: Do decomposed plans produce valid dependency graphs?

### Phase 2: LoRA Compatibility Check

1. Attempt LoRA training on Qwen3.5-2B using Unsloth/PEFT
2. Verify which layers are adaptable (standard attention, GDN, FFN)
3. Measure: training loss convergence, inference quality post-adaptation
4. If GDN layers aren't supported, measure quality with attention-only LoRA

### Phase 3: Context-Compressed Comparison

1. Full fine-tune Qwen3.5-2B with 262K → 32K context reduction + coding style + IN2
2. Full fine-tune Qwen3.5-0.8B with 262K → 4K (or 8K, ablate)
3. Re-run `cra audit` comparison against context-compressed Qwen3 variants

### Decision Criteria

- If Qwen3.5 matches or exceeds Qwen3 on pipeline metrics AND LoRA works: **switch**
- If Qwen3.5 exceeds on reasoning but LoRA is limited: **use Qwen3.5 as base without LoRA initially**, add LoRA when PEFT support matures
- If Qwen3.5 underperforms on structured output parsing: **stay on Qwen3**, re-evaluate when instruction-tuned variants release

## Timing

This evaluation does not block any current work. The coding harness must be operational before A/B testing can begin. Sequence:

1. Complete Layer 0 pass (get `cra index` + `cra audit` working on self) — **current work**
2. Run baseline audit with Qwen3 models — **first measurement**
3. Run challenger audit with Qwen3.5 models — **comparison**
4. Decide base model family before any fine-tuning investment — **gate decision**

## Revision Note

The training-strategy.md Section 2.5 already anticipated this:

> "When Qwen 3.5 small models release (expected with 64K+ base context), the reduction ratios and RoPE retraining parameters will need recalculation."

Actual numbers: 262K base context, 8x larger than anticipated. The architecture and rationale are validated; the specific context reduction targets need recalculation as predicted. The context compression advantage is larger than expected.
