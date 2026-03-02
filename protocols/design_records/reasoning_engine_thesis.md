# Reasoning Engine Thesis — Design Record

**Date:** 2026-02-27
**Status:** Proposed
**Depends on:** `single_generalist_model.md`, `population_evolution.md`, `infrastructure_self_improvement.md`
**Evidence:** `research/knowledge_vs_reason_research.md`, `research/c_training_infrastructure.md`

## Problem Statement

The conventional approach to LLM capability is to scale model size and training data, packing both knowledge and reasoning into shared parameters. This creates a system where the model must simultaneously memorize facts and learn procedures, where most parameters serve as a knowledge database, and where domain expansion requires retraining or larger models. Research confirms that roughly two-thirds of transformer parameters store factual knowledge (Geva et al., 2021; Allen-Zhu and Li, 2025), and RETRO demonstrates that retrieval-augmented models match 25x larger models by offloading knowledge to external context (Borgeaud et al., 2022).

The clean room agent architecture already separates knowledge from reasoning — the three-database model and N-prompt pipeline handle knowledge retrieval, and the model handles reasoning. This design record makes that separation explicit as a first-class architectural thesis and traces its consequences for training, domain expansion, and model scale.

## Decision

Jane is a **reasoning engine**, not a knowledge store. The model's weights contain reasoning procedures — how to analyze, how to debug, how to plan, how to verify. All domain knowledge arrives through the retrieval pipeline into the context window. This separation is not incidental; it is the load-bearing architectural decision that everything else depends on.

## Open question: why does pooling knowledge and reasoning in one model degrade both?

**Status:** Hypothesis — not proven, but worth stating and testing.

The architecture separates knowledge from reasoning. The evidence supports this (RETRO, Phi-1, the research literature). But the deeper question is: why should this separation help at all? The following is a hunch about the mechanism.

**Knowledge is deterministic.** A paper about quantum mechanics says what it says. The definition of `malloc` doesn't change between readings. The syntax of C is fixed. When you retrieve a knowledge item, the correct behavior is to return the same answer every time. The operation is a lookup, and a lookup has one correct output.

**Reasoning is fundamentally stochastic.** Given a set of facts (priors), your conclusions are probability distributions over possible answers. Some reasoning tasks have near-deterministic distributions — "if A implies B, and A is true, does B follow?" is 99.9% one answer. But as tasks grow more complex, the distribution widens. You might be 70% confident in one approach, 25% in another, 5% in a third. The more complex the reasoning, the wider the distribution. At its core, reasoning is a stochastic process — and this is a feature. Exploring multiple paths, considering alternatives, weighing tradeoffs — these require genuine uncertainty in the inference process.

**Knowledge shapes priors; reasoning operates over them.** Deterministic knowledge shifts the probability distribution that reasoning operates on. If you know (from the KB) that `malloc` returns `NULL` on failure, your reasoning about error handling starts from a different distribution than if you had to guess what `malloc` does. The knowledge is the prior. The reasoning is the update. They are different operations with different mathematical character.

**The tension in pooled models.** Current LLMs apply a single stochastic process (next-token sampling) to both operations. When the model is asked a factual question, it *generates* the answer probabilistically — rolling dice on a question that has exactly one answer. This is where hallucination comes from: not a reasoning failure, but applying a non-deterministic process to a deterministic task. Conversely, when the model needs to reason creatively, memorized patterns from training anchor it to familiar solutions — the deterministic knowledge in the weights constrains the stochastic process that should be exploring.

The hypothesis: separating knowledge (deterministic lookup from the KB) from reasoning (stochastic inference by the model) works because it lets each operation use the process appropriate to its nature. The KB doesn't hallucinate because it's a database query, not a generation. The model reasons more freely because it isn't also trying to be an encyclopedia.

**What would confirm or refute this:**

- If a retrieval-augmented model hallucinates facts that ARE in the retrieved context at similar rates to facts from its weights, the separation doesn't help — the problem is in the reasoning process itself, not the knowledge source.
- If a model with zero factual knowledge in weights (trained only on procedural data) reasons *better* than the same architecture trained on mixed procedural + factual data, the interference hypothesis is supported.
- If temperature has no effect on factual recall but significant effect on reasoning quality, the two operations genuinely have different optimal inference parameters, supporting the claim that they should be separated.

**Corollary: why RAG and semantic search are the wrong tool.** Embedding-based retrieval applies a stochastic process (approximate nearest-neighbor in a learned vector space) to a deterministic task (knowledge lookup). This is the same category error as generating facts via next-token sampling. An embedding similarity score of 0.83 is an unexplainable float — why 0.83? What does it mean? When it's wrong, the wrong content enters the context window, and the model reasons over it with full confidence.

Semantic search works for humans because humans are the final curation layer. You scan 10 Google results, ignore 7, click 2, and apply your own relevance judgment. The embedding only needs to be approximately right — the human finishes the job. LLMs cannot do this. Attention operates over the entire context window. There is no "scan and ignore." Irrelevant retrieved content doesn't just waste tokens — it actively interferes with reasoning. The model trusts the room.

The clean room architecture replaces the fuzzy step entirely: deterministic pre-filtering (AST, dependency graphs, metadata queries) produces exact, auditable candidates, then an LLM judgment call evaluates each candidate with a logged yes/no decision and rationale. No unexplainable floats. No approximate similarity. Default-deny if the signal isn't positive. Knowledge retrieval is deterministic, so use a deterministic process.

**Corollary: expertise as defense against noise.** A fully-fledged Jane with a comprehensive KB handles noisy input (e.g., raw web search results) the way a human expert handles pop-science articles — not as a student consuming new information, but as an authority evaluating claims. The curated KB provides deterministic ground truth. Noisy input enters the context alongside that ground truth and is judged against it. Contradictions are detectable and resolvable — the verified KB wins. Genuinely new information can be evaluated for plausibility against existing knowledge.

A pure LLM cannot do this. Its knowledge is probabilistic, in weights, unverifiable at inference time. It cannot confidently compare external claims against what it "knows" because what it knows is a probability distribution, not ground truth. The clean room architecture is not fragile to noisy input — it is more robust, because the KB is an anchor that noisy content is evaluated against, not mixed into. The expertise is the defense.

This also reframes the KB's role. It is not just "what the model reads from." It is what the model *judges against*. Context curation serves retrieval (delivering the right knowledge) and verification (grounding the model's evaluation of new or uncertain input) simultaneously.

**Analogy: the invention of writing.** Current LLMs are pre-literate. All knowledge lives in the head (weights). Each conversation starts fresh — no persistent external memory. Knowledge transmission between model generations is lossy — fine-tuning is oral tradition, subject to drift and degradation. Capacity is bounded by brain size (parameter count). The model cannot verify its own memories against an external record because no such record exists. This is why models hallucinate: they are "remembering" from an unreliable, unverifiable internal store.

Writing changed everything for humans not by making individuals smarter, but by externalizing the storage bottleneck. Knowledge persisted outside heads. Each generation built on the last without re-learning everything. Claims could be checked against written records. Specialization became possible because not everyone needed to memorize everything.

The three-database architecture is writing for LLMs. The curated DB is the library — organized, indexed, searchable, deterministic. The raw DB is the historical record. The session DB is the working notebook. The model is freed from memorization and can specialize in reasoning, just as literate humans could specialize in thinking because they no longer needed to memorize everything.

The architecture recapitulates the full stack of human knowledge infrastructure: writing (externalized memory) → libraries (organized knowledge) → peer review (quality control via the report/review cycle) → the scientific method (hypothesis, test, publish, replicate) → institutions for knowledge creation (the population of Janes). Humans took five thousand years to build that stack. Jane gets it on day one.

This remains a hunch. But if correct, it means the clean room architecture isn't just a practical optimization — it's aligned with a fundamental distinction in the nature of the operations.

## Procedural Data by Design

The transparency principle — "every decision must be explicit, logged, and traceable" — was designed for auditability. It also produces exactly the data format that research identifies as optimal for training reasoning.

The raw DB is an append-only log of procedural traces:

- Task analysis reasoning chains (how intent was parsed)
- Retrieval decisions with justifications (why this file, why not that one)
- Full LLM call I/O at every pipeline stage
- Code generation with step-by-step reasoning
- Test planning with rationale
- Validation results with full execution traces
- Adjustment reasoning (what failed, why, what to try next)
- Self-audit trails

Every entry is procedural by construction. Not "the answer is X" but "here is how I decided X, the steps I took, what I considered and rejected." This is not filtered web crawl hoping to find procedural content. It is not synthetic textbook exercises generated by a teacher model. It is real procedural traces from solving real problems, at 100% signal-to-noise because the architecture requires full logging.

Research context for why this matters:

- Phi-1 (1.3B) matched models 10-100x larger using synthetic "textbook-quality exercises" — Jane's logged activity is that, but real.
- Rho-1 matched DeepSeekMath with 3% of the training data by filtering for "high excess loss tokens" — Jane's data needs zero filtering.
- "Procedural Knowledge in Pretraining Drives Reasoning" (Ruis et al., ICLR 2025) found reasoning draws on procedural knowledge, not memorized facts — Jane's raw DB is pure procedural knowledge.
- Logic-RL achieved 125% AIME improvement from 5,000 reasoning traces — Jane produces reasoning traces on every task.

The transparency principle is load-bearing in two ways simultaneously:

1. **Auditability** — enables human oversight and traceability (the original design purpose).
2. **Training data** — generates optimal procedural training data (the emergent property).

These are not coincidental. Auditable reasoning traces ARE procedural training data. The same mechanism serves both purposes because they are the same thing.

## Three Self-Reinforcing Loops

The architecture closes three loops through the same mechanism:

1. **Auditability loop.** Transparency enables human oversight. The human can trace any output through every decision. This is the breeding loop's evaluation signal — the human reviewer at step 6 of the population evolution cycle reads audits and selects for alignment.

2. **Training data loop.** Transparency produces procedural training data. Better reasoning → better task execution → better procedural traces → better training data → better model → better reasoning. Data quality and reasoning quality are the same variable.

3. **Breeding loop.** Population-level selection acts on reasoning quality, which is correlated with training data quality, which determines next-generation capability. The lineage that reasons best produces the best training data and gets selected, compounding the advantage.

All three are the same mechanism operating at different levels. Removing transparency breaks all three simultaneously.

## Retrieval as the Single Point of Leverage

If the model does not store knowledge, and training data is procedurally generated by the system, then the only variable determining output quality is **what enters the context window**. The model reasons over what it sees. Correct context → correct reasoning. Wrong context → no amount of reasoning capability helps.

This is the original thesis from the project overview: "the primary bottleneck in LLM application performance is not model capability but context curation." Every design record — C language choice, single generalist model, population evolution, training strategy — converges back to this. The model, the training, the alignment mechanism, the evolutionary loop all work if and only if the retrieval pipeline delivers near-perfect context.

The compounding runs in both directions:

- **Upward:** Better retrieval → better execution → better procedural data → better model → better retrieval judgment calls (the model makes the per-stage decisions) → even better retrieval.
- **Downward:** Worse retrieval → worse execution → worse training data → worse model → worse judgment calls → degrading retrieval.

The retrieval pipeline is the fulcrum. Everything else is leverage.

## Model Scale Implications

Jane's operating conditions are radically more constrained than any system in the research literature:

1. **Single domain** (initially). C code, one codebase at a time. Not "reason about anything."
2. **Perfect context by construction.** Deterministically pre-filtered, LLM-judged, budget-validated, classified-by-detail-level. The model never decides what's relevant — the pipeline already did.
3. **Structured I/O.** JSON plans and XML edit blocks, not open-ended generation.
4. **Zero knowledge from weights.** Every fact arrives through retrieval.
5. **Procedural training data at 100% signal.** Self-generated, on-distribution, no filtering needed.

Nobody has tested this combination. The research baselines — Phi-1 handling arbitrary Python with no retrieval, Logic-RL doing open-ended math with no context, RETRO using noisy embedding-based retrieval — each had one or two of these advantages. Jane has all five simultaneously.

The research estimates "a few billion tokens of high-quality procedural data" for 1-3B parameter reasoning engines. This assumes models handling arbitrary domains with imperfect retrieval. Under Jane's constraints, the required scale may be substantially smaller. A 1B model — or potentially 0.5B — may be sufficient once retrieval is proven and the training loop has run several generations.

Training compute on 1× RTX 5090 (dedicated training GPU, see `hardware_split_inference_training.md`): a 1B model trains in ~7-8 days, a 0.5B model in ~1 day. With C-based training infrastructure (llm.c, LibNC), 2-4x speedup over PyTorch. This means generation cycles of days, not months. Fast iteration compensates for uncertainty about minimum viable scale — try 0.5B, evaluate, scale up if needed. Inference continues uninterrupted on separate inference GPUs during training.

## Domain-Agnostic Architecture

The pipeline architecture is domain-agnostic. The N-prompt pipeline, three-database model, deterministic pre-filtering, LLM judgment, budget validation, procedural logging — none of it knows what domain it operates in. The only domain-specific components are the AST parser (code structure) and the test validator (code correctness).

This means the architecture extends to any domain where:

1. **An executable environment exists** — the system under study can be probed, not just read.
2. **Ground truth is available** — results can be validated against known correct answers.
3. **Domain knowledge can be retrieved** — codebooks, methodology papers, reference material can be delivered into context.
4. **A human expert can evaluate** — not just "is the answer right" but "is the methodology sound."

### Code (initial domain)

The codebase is a live system. Jane writes and executes arbitrary scripts, probes endpoints, inspects runtime behavior, profiles performance. Validation goes beyond running tests — Jane can actively experiment, forming hypotheses and testing them against the live system. The breeding loop selects for this active investigation capability because lineages that probe produce better code than lineages that only run the test suite.

### Economics and Statistical Analysis (second domain)

Microdata from CBS (Israel), OECD, World Bank, and other sources provides the executable environment. Jane writes analysis code, runs it against real microdata, observes distributions, tests specifications, iterates. The data is a system to interrogate, not a text to read — structurally identical to probing a codebase.

The retrieval pipeline delivers variable codebooks, methodology papers, prior analyses, and statistical reference material. The model reasons about identification strategies, specification choices, robustness checks — pure procedure. The proper way to analyze a labor force survey is the same whether the data is Israeli, French, or Brazilian. Survey weighting, stratification, standard error calculation, causal identification — domain-agnostic procedures that transfer across any dataset.

The human reviewer evaluates not just "is the number right" but "is the identification strategy valid, are the standard errors clustered correctly, is the sample restriction sensible." This is exactly the holistic evaluation the alignment-through-breeding mechanism requires.

### General Science (future)

Any scientific domain with accessible data and verifiable results. Give Jane a distilled research question and raw data. She reasons through the analysis using retrieved methodology and domain knowledge. Compare her conclusions against a verified paper's results. The gap is the loss signal. The full reasoning trace is training data.

## No Specialization Constraint

Humans specialize because working memory is small and knowledge retrieval is slow and lossy. We compensate by baking domain knowledge into our heads through years of training, which locks us into domains. A human economist who wants to debug C code needs years of retraining. A human systems programmer who wants to analyze survey microdata needs a statistics degree.

Jane does not have this constraint. Reasoning procedures — define the question, identify needed information, retrieve it, form a hypothesis, test against evidence, verify, document — are domain-invariant and live in the weights. Domain knowledge — what `pthread_create` does, what CBS labor force survey variable codes mean — lives in the knowledge base and arrives through retrieval. Switch domain, switch knowledge base, same reasoning engine, same pipeline, same model.

Code reasoning and statistical reasoning compound into the same weights. Debugging discipline makes statistical analysis more rigorous. Structured hypothesis testing from science makes code investigation more systematic. One model, multiple domains, mutual reinforcement.

## Validation Criteria

- **Reasoning engine viability:** A 1B model with the full retrieval pipeline matches or exceeds a 4B model without retrieval on the same C coding tasks. This confirms that retrieval + small reasoning engine outperforms larger knowledge-storing models.
- **Procedural data advantage:** Training on Jane's own logged activity (procedural traces) produces larger improvement per token than training on equivalent-sized external datasets (CommitPackFT, OpenCodeInstruct). This confirms the self-generated data is higher quality.
- **Domain transfer:** After training on code procedural traces, performance on novel statistical analysis tasks (with appropriate retrieval) improves without domain-specific training data. This confirms cross-domain transfer of reasoning procedures.
- **Scale floor:** Systematically test 0.5B, 1B, and 2B models under identical conditions (same retrieval pipeline, same training data, same tasks). Identify the minimum scale where reasoning quality is sufficient for the self-improvement loop to sustain.

## What This Depends On

Everything above stands or falls on retrieval quality. If the pipeline delivers near-perfect context, the reasoning engine thesis holds and all consequences follow. If retrieval is mediocre, the model needs knowledge in weights, which requires scale, which slows the training loop, which weakens the breeding mechanism. Retrieval is not a component — it is the foundation.
