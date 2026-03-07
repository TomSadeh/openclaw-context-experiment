# Training Strategy v2

Supersedes `training-strategy.md` (v1). Written 2026-03-07 during Layer 0 benchmark runs.

**What changed since v1:** We have real pipeline data from wet benchmarks. The deployment model collapsed from three environments (dev → outsource → air-gap) to two (dev PC → air-gapped machine). Teacher API is available now. Model family settled (Qwen3.5). The scaffold decomposition (v2.2) added 6 new LLM micro-stages not in the original 22-adapter inventory.

**Retained from v1:** Three-database architecture, per-task LoRA adapters on shared bases, binary decomposition pattern, context window reduction rationale, IN2 positional robustness, self-improvement guardrails, diffusion LM research direction (Section 13 of v1 — unchanged, still speculative).

---

## 1. Training Objective: One Combined Full Fine-Tune

Each base model undergoes a single full fine-tune combining three objectives in one training run:

1. **Context window reduction** — 262K → 32K (2B reasoning) and 262K → 4K (0.8B classifier). RoPE frequency retraining. The research case is unchanged from v1 Section 2.3: shorter windows produce better output because attention computation scales O(n²), and empirically models utilize <20% of long contexts.

2. **C coding style** — fail-fast error handling, no defensive patterns, narrow exception clauses, `typedef struct` idiom, POSIX conventions. Trained from the fail-fast corpus (v1 Section 6.7) plus C reference repo patterns.

3. **IN2 positional robustness** — information-intensive training for uniform attention across the reduced window. Synthetic QA pairs where answers require attending to specific segments at any position.

These three are free riders on each other: context reduction changes the positional encoding, which requires the model to re-learn attention patterns, which is exactly when IN2 supervision is most effective, which is exactly when coding style patterns are easiest to imprint.

### 1.1 Base Models

| Role | Model | Stock context | Target context | Reduction |
|------|-------|--------------|----------------|-----------|
| Reasoning + Coding | Qwen3.5-2B | 262K | 32K | 8x |
| Classifier | Qwen3.5-0.8B | 262K | 4K | 65x |

Both models ship with the fine-tune. Raw base models also ship for A/B comparison.

### 1.2 Training Data Sources for Full Fine-Tune

| Source | Pairs | Purpose |
|--------|-------|---------|
| Layer 0 pipeline activity | ~15K-25K | Real C code generation attempts (failures + retries + successes). Organic distribution. |
| Synthetic IN2 | ~5K-10K | Positional robustness. QA pairs with answers at random positions within 32K/4K windows. |
| Fail-fast corpus | ~2K-5K | Error handling patterns. Extracted from codebase + C reference repos. |
| C reference repos (23 indexed) | ~5K-10K | C coding conventions. Function-level examples from cJSON, musl, SQLite, etc. |
| Teacher-student pairs | ~5K-20K | Qwen3.5-397B generates reference outputs for Layer 0 tasks. See Section 3. |

**Total**: ~30K-70K pairs per base model. Fits a single full fine-tune run on RTX 5090 (32GB) in ~1-2 days for the 2B model, ~hours for the 0.8B.

---

## 2. Per-Task LoRA Adapters

### 2.1 Updated Adapter Inventory

The v2.2 scaffold decomposition added 6 micro-stages. The updated inventory has **28 tasks** across 4 patterns. New tasks marked with ★.

**Pattern 1 — Binary Judgment (0.8B base, rank 8-16)**

| # | Task | Input → Output |
|---|------|----------------|
| A1 | Scope judgment | task + file desc → yes/no |
| A2 | Precision pass 1 | task + symbol → yes/no |
| A3 | Precision pass 2 | task + pass-1 survivor → yes/no |
| A4 | Precision pass 3 | task + non-primary → yes/no |
| A5 | Similarity judgment | task + function pair → yes/no |
| A6 | Part dependency | part A + part B → yes/no |
| A7 | Step dependency | step A + step B → yes/no |
| A8 | KB pattern relevance | function + KB section → yes/no |
| A9 | Routing | task + stage desc → yes/no |
| A25 ★ | Type validity (2C) | type def → yes/no |
| A26 ★ | Signature validity (3C) | function sig → yes/no |

**Pattern 2 — Structured Enumeration (2B base, rank 16-32)**

| # | Task | Input → Output |
|---|------|----------------|
| A10 | Change point enum | task + context → file/symbol list |
| A11 | Part grouping | change points → grouped parts |
| A12 | Symbol targeting | part + context → specific symbols |
| A13 | Interface enum | plan + context → function list + file layout |
| A14 | Task analysis | raw task + file tree → structured query |

**Pattern 3 — Design/Generation (2B base, rank 32-64)**

| # | Task | Input → Output |
|---|------|----------------|
| A15 | Step design | symbol targets + context → PartPlan |
| A16 | Header generation | interface spec → .h file |
| A17 | Implement (per-step) | curated context + step → code edits |
| A18 | Function implement | scaffold + stub + KB → function body |
| A19 | Test implement | context + test step → test code |
| A20 | Adjustment | failures + changes → revised steps |
| A21 | Documentation | source + context → doc edits |
| A22 | Refilter | file list + budget → subset |

**Pattern 4 — Scaffold Micro-Stages (2B base, rank 16-32) ★ NEW**

| # | Task | Input → Output |
|---|------|----------------|
| A23 ★ | Type need discovery (2A) | function seed → needed custom types + includes |
| A24 ★ | Type field synthesis (2B) | type name + consumers → kind + fields |
| A27 ★ | Return type (3A) | function seed + types → return type string |
| A28 ★ | Param shape (3B1) | function + return type + types → param list |

**Why separate Pattern 4:** Scaffold micro-stages have distinct characteristics:
- **Per-function, not per-task**: A typical task with 4 functions produces 4× calls per stage.
- **Tight output budgets**: 128-512 tokens max (vs 4096 for generation).
- **Structured JSON output**: Small, predictable schemas.
- **High volume**: 4-6 calls per function × 4-6 functions × 4 stages = 64-144 training pairs per pipeline run.

A23/A24 could potentially share an adapter (both deal with type information). A27/A28 could share (both deal with signature information). Empirical question — start shared, split if accuracy suffers.

### 2.2 LoRA Training on Top of Fine-Tuned Base

Per-task LoRAs train *after* the full fine-tune, on the fine-tuned base. The base provides context compression + C style + positional robustness; the LoRA provides task specialization.

Training data per adapter comes from:
1. **Pipeline activity logs** (raw DB) — organic pairs from Layer 0 runs, filtered by `stage_name` and `task_runs.success`.
2. **Teacher pairs** — Qwen3.5-397B generates reference outputs for the same inputs. See Section 3.
3. **DPO pairs** — for A15, A17, A18, A19: temperature-varied generation on same task, paired by validation outcome (pass/fail).

---

## 3. Teacher-Student Distillation

### 3.1 The Teacher is Available Now

Qwen3.5-397B is accessible via API during the pre-deployment phase. The v1 strategy deferred teacher distillation to "Phase 4 on the connected machine." v2 front-loads it: **every Layer 0 benchmark run generates teacher pair opportunities.**

The workflow:
1. Run a Layer 0 task through the pipeline with raw 2B base model.
2. For each LLM call in the pipeline, replay the same (system_prompt, user_prompt) through Qwen3.5-397B via API.
3. Store the teacher's response alongside the student's in raw DB.
4. After Layer 0 completes (47 tasks × N retries), we have both student and teacher outputs for every call.

**Cost structure**: Layer 0 is ~47 tasks. Each task generates ~30-50 LLM calls. At ~4K tokens/call average, that's ~47 × 40 × 4K = ~7.5M input tokens + ~2M output tokens per full run. At current API rates, this is affordable to run multiple times.

### 3.2 Teacher Pair Quality

Not all teacher pairs are equally useful:

| Stage type | Teacher value | Rationale |
|------------|--------------|-----------|
| Binary judgment (A1-A9, A25-A26) | **Low** | Ground truth from pipeline outcomes is better than teacher opinion. Teacher adds volume but not quality. |
| Scaffold micro-stages (A23-A24, A27-A28) | **High** | Teacher produces cleaner JSON, fewer repetition loops, better type/signature choices. Direct quality improvement. |
| Structured enum (A10-A14) | **High** | Data-scarce stages (~1 per run). Teacher is the volume multiplier. |
| Design/generation (A15-A22) | **Medium** | Teacher produces better code, but validation (compile + test) is the real quality signal. Teacher useful for cold-start. |

### 3.3 Tokenizer Compatibility

Qwen3.5-397B and Qwen3.5-2B share the same tokenizer family. This enables **logit-level distillation** (KL divergence on token probabilities), not just response-level SFT. Logit distillation is strictly better when available — it transfers the teacher's uncertainty distribution, not just its mode.

This is an upgrade from v1, which noted tokenizer incompatibility between Qwen3 (150K vocab) and Qwen3.5 (250K vocab) and settled for response-level SFT only.

---

## 4. Layer 0 as Data Factory

Layer 0 is 47 C infrastructure tasks. The training strategy treats these runs as data production, not just capability testing.

### 4.1 Data Production Per Run

| Component | Pairs per task | Pairs per Layer 0 |
|-----------|---------------|-------------------|
| Binary judgments (scope, precision, routing) | 50-100+ | 2.5K-5K |
| Scaffold micro-stages | 16-36 (4 stages × 4-9 functions) | 750-1.7K |
| Planning stages | 5-10 | 235-470 |
| Code generation | 4-10 (per step) | 190-470 |
| Test generation | 2-6 | 94-280 |
| **Total per run** | | **~4K-8K** |

With retries (expected: 2-3 attempts per task with raw base model), a single Layer 0 run produces **~15K-25K pairs**. Multiple runs (varying temperature, model variants for A/B) push this to ~50K-100K.

### 4.2 Failure Is the Product

The worse the base model performs on Layer 0, the more retries the orchestrator attempts, the more training data is generated. A task that fails 3 times before succeeding produces 4× the data of a first-attempt success. The failed attempts are negative examples for DPO; the successful attempt is the positive example.

This inverts the usual relationship between model quality and training data: **bad performance = more data = better fine-tune = better performance on recreation test.**

### 4.3 Recreation Test

After the full fine-tune, ship the fine-tuned models to the air-gapped machine WITHOUT Layer 0 code or training data. Jane recreates Layer 0 from scratch as a capability test. Recreation data then feeds the per-task LoRA training loop (Phase 4).

---

## 5. Pre-Deployment Training Pipeline

The concrete sequence before deployment:

```
Step 1: Run Layer 0 (47 tasks) with raw Qwen3.5-2B
        → ~15K-25K student pairs (organic, from failures + successes)
        → Fix pipeline bugs found during runs (ongoing now)

Step 2: Replay Layer 0 calls through Qwen3.5-397B API
        → ~15K-25K teacher pairs (same inputs, better outputs)

Step 3: Generate synthetic IN2 + fail-fast + C style pairs
        → ~10K-20K supplementary pairs

Step 4: Combined full fine-tune (one run per base model)
        → Fine-tuned Qwen3.5-2B (32K context)
        → Fine-tuned Qwen3.5-0.8B (4K context)
        Training: RTX 5090 or outsourced GPU. ~1-2 days for 2B, ~hours for 0.8B.

Step 5: Validate fine-tuned models on held-out Layer 0 tasks
        → Must show measurable improvement over raw base
        → A/B test: raw base vs fine-tuned on same tasks

Step 6: Ship to air-gapped machine
        → Fine-tuned models (primary)
        → Raw base models (A/B comparison)
        → NO Layer 0 code or training data
```

Steps 1-2 are happening now. Step 1 is the benchmark loop we're currently in. Step 2 can run in parallel once the pipeline is reliable enough to complete tasks.

---

## 6. Post-Deployment Training (Air-Gapped)

### 6.1 Per-Task LoRA Training Loop

Once deployed, the self-improvement loop runs without internet:

1. Jane runs tasks (recreating Layer 0 first, then real work).
2. Raw DB accumulates organic training pairs tagged by `stage_name` + `task_id`.
3. Periodically (daily or after N tasks), extract per-task datasets from raw DB.
4. Train per-task LoRA on the fine-tuned base. Evaluate on held-out set.
5. A/B test new adapter vs current on live tasks. Adopt if better.

### 6.2 No Teacher Post-Deployment

All teacher distillation happens pre-deployment (Steps 2-3 above). Post-deployment training is student-only, using organic pipeline activity as the sole data source. This is sufficient because:
- Binary tasks (A1-A9, A25-A26) get unambiguous ground truth from pipeline outcomes.
- Scaffold + design tasks benefit from the pre-deployment teacher pairs baked into the fine-tuned base.
- Per-task LoRAs on a well-initialized base need less data than training from scratch.

### 6.3 Self-Improvement Guardrails

Unchanged from v1 Section 10. Key points:
- Planning decomposition reduces per-call complexity to binary judgments, making 2B self-improvement plausible.
- Plateau expected after ~2 iterations at small scale. Per-task specialization may extend this.
- Adapter versioning with rollback. Never deploy an adapter that regresses on held-out eval.
- The train/eval split is per-task, not global. Each of the 28 adapters has its own eval set.

---

## 7. Execution Priority (Revised)

v1's three-tier priority assumed LoRA training was the first activity. v2 recognizes that we're currently in the **data production phase** — the first priority is pipeline reliability, not model training.

### 7.1 Current Phase: Pipeline Reliability + Data Production

| Priority | Activity | Status |
|----------|----------|--------|
| 1 | Fix pipeline bugs (B1-B9) so Layer 0 tasks complete reliably | **In progress** |
| 2 | Run all 47 Layer 0 tasks through pipeline | Blocked on #1 |
| 3 | Replay Layer 0 calls through 397B teacher | Blocked on #2 |
| 4 | Generate supplementary training pairs (IN2, fail-fast, C style) | Can start now |

### 7.2 Next Phase: Full Fine-Tune

| Priority | Activity | Dependency |
|----------|----------|------------|
| 5 | Combined full fine-tune (2B at 32K + 0.8B at 4K) | Requires ~30K+ pairs from #2-4 |
| 6 | Validate on held-out Layer 0 tasks | Requires #5 |
| 7 | Ship to air-gapped machine | Requires #6 pass |

### 7.3 Post-Deployment Phase: Per-Task LoRAs

| Priority | Activity | Dependency |
|----------|----------|------------|
| 8 | Binary adapters (A1-A9, A25-A26): highest data volume, fastest to train | Layer 0 recreation data |
| 9 | Scaffold micro-stage adapters (A23-A24, A27-A28): high volume, structured output | Layer 0 recreation data |
| 10 | Design/generation adapters (A15-A22): DPO pairs from plan validation harness | Harness operational |
| 11 | Structured enum adapters (A10-A14): most data-scarce, last | Sufficient organic data or teacher pairs from pre-deployment |

---

## 8. What Stays from v1

The following sections of `training-strategy.md` (v1) are unchanged and should be read alongside this document:

- **Section 2.3** — Context window reduction research and rationale
- **Section 2.4** — Why context reduction compounds with LoRAs
- **Section 2.6** — Full-window generalist model (audit, A/B, fallback)
- **Section 4** — Raw DB as per-task training corpus
- **Section 5** — Training artifact storage
- **Section 6** — Bootstrapping from external repo history (cold-start datasets, plan validation harness)
- **Section 9** — Evaluation methodology (per-task eval sets, evaluation protocol)
- **Section 10** — Self-improvement guardrails
- **Section 11** — Evidence base and advanced techniques
- **Section 13** — Diffusion LM research direction (speculative, unchanged)

---

## 9. What's Obsolete in v1

| v1 Section | Status | Replacement |
|------------|--------|-------------|
| Section 3.1 (Phases 1-3 MVP deployment) | **Obsolete** | We're past MVP. Ollama is the current transport. |
| Section 7.2 (Teacher models table) | **Superseded** | Single teacher: Qwen3.5-397B. Same tokenizer family. |
| Section 7.4 (Training infrastructure) | **Superseded** | RTX 5090 local or outsourced. No vLLM needed for training. |
| Section 8 (Execution priority) | **Superseded** | Section 7 of this document. |
| Section 12 (Deployment lifecycle) | **Superseded** | Sections 5-6 of this document. Three-environment model collapsed to two. |
| Adapter inventory (22 tasks) | **Superseded** | 28 tasks (Section 2.1). Six scaffold micro-stages added. |
| "A/B testing Qwen3 vs Qwen3.5" | **Resolved** | Qwen3.5 primary. Qwen3 retained for comparison. |
