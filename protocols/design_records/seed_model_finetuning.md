# Seed Model Fine-Tuning — Design Record

**Date:** 2026-03-01
**Status:** Proposed (pending Qwen 3.5 small dense release)
**Depends on:** `pretraining_data_strategy.md`, `reasoning_engine_thesis.md`

## Problem Statement

The air-gapped machine needs a starting model that already knows the reasoning form — report structure, citation patterns, structured argumentation over code. A raw generalist base model can reason but doesn't know Jane's specific patterns. Pre-training from scratch requires the air-gapped hardware. Fine-tuning a base model on curated examples of the target reasoning form is cheap, fast, and can be done now on cloud compute. The result is a better seed model that gives Jane a head start.

## Decision

Fine-tune a small dense base model (Qwen 3.5 small, when released, or Qwen 3 1.7B as fallback) on 10K-100K curated examples of the target reasoning form using cloud GPU compute. This produces the **seed model** — the starting point that ships to the air-gapped machine. Not pre-training (that comes later, from Jane's own data). Just teaching the form.

## Why Fine-Tune Before the Hardware Arrives

1. **No reason to wait.** Cloud GPU time for fine-tuning a 1-2B model costs $20-50 and takes hours. The air-gapped hardware isn't built yet.
2. **Better starting point.** A model that already knows the report format, citation conventions, and C code analysis patterns will produce useful work (and therefore useful training data) from day one.
3. **The teacher is available now.** Large models (Qwen 3.5 large, Claude) can generate thousands of high-quality training examples in the target form. This teacher capacity won't be available on the air-gapped machine.
4. **Iteration is cheap.** If the first fine-tune doesn't work well, try different data mixes, different base models, different hyperparameters — all on cloud compute before committing to hardware.

## Base Model Selection

### Primary: Qwen 3.5 Small Dense (Pending Release)

Qwen 3.5 small dense models are expected imminently (HuggingFace collection updated 2026-03-01). Expected sizes: likely 0.5B, 1.5B, 3B based on Qwen naming patterns.

**Target size: 1.5-2B** (or whatever falls in that range). Rationale:
- Large enough for structured reasoning
- Small enough for 8-12 concurrent instances on 2x RTX 5090
- Qwen 3.5 base should be stronger than Qwen 3 at the same parameter count
- Dense (not MoE) — simpler for LoRA training and from-scratch retraining later

**Evaluate when released:**
- Benchmark against Qwen 3 1.7B on structured reasoning tasks
- Check base model (not instruct) availability — we want the base for fine-tuning
- Check tokenizer compatibility with existing pipeline
- Check context window size (32K minimum for the pipeline architecture)

### Fallback: Qwen 3 1.7B

If Qwen 3.5 small dense is delayed or doesn't include a model in the 1-2B range, use Qwen 3 1.7B base. Already assessed in `research/qwen3_small_models.md`. The fine-tuning strategy is identical regardless of base model.

### Classifier Model

The 0.6B classifier also benefits from fine-tuning on the target classification patterns (scope judgment, relevance filtering). If Qwen 3.5 releases a 0.5B, evaluate as a replacement for Qwen 3 0.6B. Fine-tune separately on binary classification examples from the pipeline.

## Training Data

The fine-tuning data teaches the reasoning **form**, not factual knowledge. Each example demonstrates the target pattern: structured reasoning over concrete artifacts with citations.

### Data Sources

**1. Teacher-generated synthetic reports (primary source, ~50-80% of examples)**

Use a large teacher model (Qwen 3.5 large, Claude) to generate examples in Jane's report format over real code from the reference repos in `research/c_repos.md`:

- **Code analysis reports**: given a C function from a reference repo, write a structured analysis — purpose, approach, strengths, weaknesses, comparison to alternatives, limitations. Cite specific line numbers.
- **Bug analysis reports**: given a commit diff (bug fix), write a report — problem statement, root cause analysis, methodology for finding it, the fix, what it doesn't address.
- **Architecture analysis**: given a module or subsystem, write a report on its design — dependencies, interface contracts, tradeoffs, potential improvements.
- **Review reports**: given two implementations of the same function, write a comparative review — which is better on what axes, with evidence.

Format for every example:
```
Problem statement: [what and why]
Methodology: [approach chosen, alternatives considered]
Results: [what happened, with evidence]
Discussion: [what it means, what went wrong]
Limitations: [what remains unknown or untested]
```

**2. Scientific paper excerpts (~10-20% of examples)**

Curated sections from CS systems papers, math proofs, physics methodology:
- Methodology sections (approach justification)
- Discussion sections (interpreting results, acknowledging limitations)
- Proof structures (theorem → proof → corollary)

Not full papers — extracted sections that demonstrate specific reasoning patterns. The goal is reasoning form diversity beyond Jane's specific domain.

**3. C code reasoning examples (~10-20% of examples)**

Structured reasoning over C code specifically:
- Reading a function and explaining what it does (with line references)
- Identifying a bug from symptoms and tracing to root cause
- Comparing two implementations on specific axes (speed, memory, correctness, readability)
- Explaining why a particular C idiom is used (error handling, resource cleanup, etc.)

### Volume

Target: **20K-50K examples** for the initial fine-tune. Each example: ~500-2000 tokens. Total: ~10-100M tokens.

This is a fine-tune, not pre-training. The base model already has language competence and general reasoning from its original pre-training. We're teaching it a specific pattern of reasoning, not building capability from scratch. 20K high-quality examples is likely sufficient; 50K provides margin.

### Quality Control

Teacher-generated examples should be reviewed (sampled, not exhaustive):
- Does the report follow the structure?
- Are citations to specific lines/functions present and accurate?
- Are limitations honest (not boilerplate)?
- Is the reasoning traceable (could someone follow the chain)?

Reject examples where the teacher hallucinated code, cited non-existent lines, or produced generic analysis without engaging with the specific code.

## Fine-Tuning Procedure

### Cloud Compute

**Service options** (evaluate pricing at time of execution):
- RunPod: spot instances, cheap for short runs
- Lambda: reserved GPU time
- Together AI: fine-tuning API (managed, less control)
- Modal: serverless GPU, pay per second

**GPU requirement:** One A100 80GB or equivalent. Fine-tuning a 1-2B model on 50K examples fits comfortably. A single H100 would be faster but unnecessary.

**Estimated cost:** $20-50 for the full fine-tune (a few hours of GPU time). Multiple iterations at different hyperparameters: $100-200 total budget is generous.

### Training Configuration

- **Method:** Start with LoRA. Cheaper, faster to iterate, and may be sufficient — the base model already has language competence and general reasoning; we're only teaching a specific output pattern. If LoRA doesn't produce strong enough structure compliance and citation quality, escalate to full fine-tune.
- **LoRA config:** Rank 16-64, alpha = 2x rank, target all attention + MLP layers. Standard for pattern-teaching fine-tunes on small models.
- **Learning rate:** ~2e-4 for LoRA (higher than full fine-tune), with warmup.
- **Epochs:** 2-3 over the dataset. Watch for overfitting on the specific examples vs. learning the general pattern.
- **Evaluation:** Hold out 10% of examples. Evaluate on: does the model produce the correct report structure on unseen code? Are citations present? Are limitations sections non-empty?
- **Escalation to full fine-tune:** Only if LoRA evaluation shows the reasoning form isn't sticking — the model reverts to base behavior on unseen code, or citations are absent/hallucinated despite training examples. Full fine-tune is the fallback, not the default.

### Evaluation Before Deployment

Before shipping the fine-tuned model to the air-gapped machine:

1. **Structure compliance:** Give the model unseen C code and a task. Does it produce a report with all required sections?
2. **Citation quality:** Does the model cite specific line numbers, function names, or code artifacts? Are citations accurate?
3. **Reasoning depth:** Does the model engage with the specific code or produce generic boilerplate?
4. **Limitation honesty:** Does the model identify real limitations or produce performative hedging?
5. **C code comprehension:** Can the model read C code and reason about it correctly (not just summarize)?
6. **Comparison with base model:** Does the fine-tuned model outperform the raw base on all five criteria above?

If the fine-tuned model doesn't clearly outperform the base on structure compliance and citation quality, the fine-tune failed — iterate on data quality or hyperparameters before shipping.

## What Ships to the Air-Gapped Machine

1. **Seed reasoning model** — the fine-tuned 1.5-2B base model
2. **Seed classifier model** — fine-tuned 0.5-0.6B on binary classification examples
3. **Seed corpus** — the pre-training data from `pretraining_data_strategy.md` (for future from-scratch training)
4. **Fine-tuning dataset** — the 20-50K examples used for the seed fine-tune (for reproduction and iteration)
5. **Reference repos** — full clones from `c_repos.md`
6. **Knowledge base sources** — textbooks, standards documents, reference material

The seed model is the starting point, not the destination. Jane's own output will eventually provide the data for from-scratch pre-training. The seed just needs to be good enough that Jane produces useful work from day one.

## Relationship to Pre-Training Strategy

This design record and `pretraining_data_strategy.md` address different time horizons:

| | Seed Fine-Tune (this doc) | From-Scratch Pre-Training |
|---|---|---|
| **When** | Before air-gap, on cloud compute | After months of Jane's operation, on local hardware |
| **Base** | Existing Qwen 3.5 base model | From initial weights |
| **Data** | 20-50K curated examples (~50M tokens) | Seed corpus + Jane's output (~10B+ tokens) |
| **Goal** | Teach reasoning form to existing model | Build a purpose-trained reasoning engine |
| **Method** | LoRA first, full fine-tune only if needed | Full pre-training from initial weights |
| **Cost** | $10-50 cloud GPU (LoRA is cheaper) | Days of local GPU time |
| **Result** | Seed model for air-gapped machine | Next-generation model, potentially smaller |

The seed fine-tune is a bridge — gets Jane started producing useful work (and training data) immediately. The from-scratch pre-training is the destination — a purpose-built reasoning engine trained on Jane's own structured output.

## Open Questions

- **Qwen 3.5 small dense model sizes and capabilities.** Update this document when released.
- **Optimal teacher model for synthetic data generation.** Claude produces high-quality structured text but is expensive at scale. Qwen 3.5 large (if available) may be more cost-effective for generating 50K examples. A mix may work — Claude for the highest-quality seed examples, Qwen for volume.
- **LoRA sufficiency.** LoRA is the default. Full fine-tune is the escalation path if LoRA doesn't embed the reasoning form deeply enough. Empirical — evaluate on structure compliance and citation quality.
- **Classifier fine-tuning data.** The classifier's binary judgment examples can likely be generated synthetically from the pipeline's existing prompt templates. Lower effort than the reasoning model fine-tune.
- **How much iteration is needed.** The first fine-tune may work well or may need significant data/hyperparameter iteration. Budget for 3-5 iterations before settling on the final seed model.
