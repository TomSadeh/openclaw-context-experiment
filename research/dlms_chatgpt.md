# Diffusion Language Models for Small-Scale Conditioned Code Generation

## Scope and evaluation criteria

Your setting (facts externalized into a curated context window; the model’s weights mainly learn *reasoning form* and transformation patterns) is unusually well-aligned with what diffusion-style sequence models *promise*—iterative refinement, strong conditioning hooks, and a clean conceptual split between **conditioning (context)** and **denoising (learned update rule)**. But the research record also shows two persistent frictions: **(i) compute/latency overhead from iterative sampling** and **(ii) weaker long-horizon sequential coherence unless the architecture explicitly re-introduces sequence structure**. citeturn29view0turn30view0turn18view0turn10view0

A practical way to evaluate diffusion LMs for your agent is to treat them as candidates for a *conditioned rewrite engine* (context → structured plan/code), not as a drop-in replacement for your 1-token classifier. Empirically, several diffusion LM lines explicitly frame **sampling steps** as a controllable “test-time compute” knob (quality vs speed), which maps naturally onto a per-task “thinking budget.” citeturn10view0turn5search0turn26view0

The most decision-relevant criteria, given your constraints (sub‑2B scale, 22 per-task adapters, long-context conditioning, code/structured outputs, air-gapped deployment), are:

- **Conditioning fidelity under long prompts**: ability to reliably obey supplied KB/code/AST constraints rather than “hallucinate.” Diffusion LMs are often strong at **infilling/editing** and bidirectional constraint satisfaction, but many academic checkpoints were trained/evaluated at 1–2K context, so long-context behavior is not guaranteed without architectural or training support. citeturn18view0turn30view0turn26view0turn21view0  
- **Small-scale competitiveness**: whether diffusion variants match AR baselines at similar parameter counts without requiring prohibitively more pretraining compute. Scaling studies show *similar scaling slopes* but non-trivial constant-factor compute gaps. citeturn13view0turn29view0turn10view0  
- **Adapter friendliness**: can you freeze a base model and train many task-specific adapters (LoRA or equivalent) with stable recipes? At least some diffusion LM work explicitly uses LoRA for fine-tuning, and diffusion ecosystems (especially in image generation) have mature LoRA tooling you can borrow. citeturn5search2turn4search0turn4search6turn4search2  
- **Inference latency profile by task length**: diffusion models tend to have a higher fixed overhead (multiple denoising steps) and only become favorable when they can update *many tokens per step* and/or reduce steps via specialized decoding/caching. citeturn18view0turn30view0turn9view0turn8search0  
- **Sequential reasoning coherence**: whether the model can maintain correct step-to-step dependencies needed for planning and code synthesis. The literature includes both positive results (diffusion-native chain-of-thought; RL post-training) and warning signs (generation order can be non-left-to-right; coherence may require blockwise/semi-AR decoding). citeturn5search0turn5search1turn10view0turn30view0  

## Architecture taxonomy

Diffusion LMs have diversified into several “families” that differ mainly in (a) the **corruption/noise process**, (b) the **training objective**, and (c) the **sampling procedure**. Below is a taxonomy focused on what matters for *conditioned code generation at sub‑2B scale*.

image_group{"layout":"carousel","aspect_ratio":"16:9","query":["masked diffusion language model diagram text denoising","discrete diffusion for text masking process illustration","block diffusion language model KV cache diagram"],"num_per_query":1}

### Discrete diffusion on tokens

**Core mechanism.** A forward process gradually corrupts discrete tokens via a Markov process; the model learns a reverse process that denoises corrupted sequences. D3PM formalizes this with categorical transition matrices (discrete diffusion), generalizing earlier multinomial diffusion constructions. citeturn7search0turn7search16

Key subfamilies:

- **D3PM-style discrete diffusion** (general categorical transitions; often uses a special mask/absorbing symbol): introduces diffusion-like modeling directly in discrete state spaces. citeturn7search0  
- **Masked/absorbing diffusion** (the noising pushes tokens toward an absorbing [MASK] state): especially natural for infilling/rewriting, because you can clamp any subset of tokens as “given” and denoise the rest. citeturn7search1turn10view0turn29view0turn18view0  
- **Ratio/score-based CTMC diffusion (SEDD)**: instead of predicting tokens directly, the model estimates time-dependent *ratios* of data probabilities (a discrete analogue of score modeling), trained with the **score entropy** objective. SEDD reports strong likelihoods at GPT‑2 scale and a clean compute–quality tradeoff through sampling steps. citeturn18view0turn19view1turn19view0  
- **Training-tightening and reparameterizations (RADD, MDLM)**: show that careful objectives and engineering can close much of the gap to AR likelihoods at small scales, and can also enable caching/efficiency tricks when time-conditioning is removed or simplified. citeturn7search1turn16view1turn15view0  
- **Large-scale masked diffusion trained from scratch (LLaDA, SMDM)**: mask-ratio-as-time pretraining + reverse sampling from a fully masked answer, with optional guidance and semi-AR remasking for instruction models. citeturn10view0turn22view0turn29view0  

**Representative models/papers and what they imply for you.**

- **D3PM (2021)**: foundational discrete diffusion framework; code-gen is not the focus, but it sets the mathematical template for token diffusion. citeturn7search0  
- **SEDD (2024)**: competitive with AR at GPT‑2 scale; emphasizes controllable prompting/infilling and step-count tradeoffs. citeturn18view0turn19view1turn19view0  
- **MDLM (2024)**: shows masked diffusion can approach AR perplexity (within ~14% in one configuration) and outperform prior diffusion baselines at similar size; its objective reduces to a weighted mixture of MLM losses, which is appealing if your training data is prompt+completion and you want stable, BERT-like optimization. citeturn15view0turn16view1  
- **SMDM (2025)**: provides the clearest small-scale scaling law result for masked diffusion models and shows conditional inference gains from *unsupervised* classifier-free guidance. citeturn29view0  
- **LLaDA (2025)**: demonstrates that masked diffusion can be trained “LLM-style” with SFT and evaluated on code benchmarks (HumanEval/MBPP) and reasoning; sampling steps are explicitly a tunable hyperparameter. citeturn10view0turn22view0turn8search5  

### Continuous diffusion on embeddings

**Core mechanism.** Map tokens to continuous vectors (embeddings), run a Gaussian diffusion process in that space, then “round” back to discrete tokens. This includes early text diffusion (Diffusion‑LM) and likelihood-based continuous diffusion (Plaid) built using variational diffusion modeling concepts to enable likelihood evaluation via bounds. citeturn13view0turn16view1turn14view1

**Representative models.**
- **Diffusion‑LM (≈2022)** is a classic embedding-space diffusion approach, but early reports showed weak perplexity vs AR in standard LM metrics, motivating later discrete/token diffusion work. citeturn16view1turn18view0  
- **Plaid (2023)** is the most cited likelihood-based continuous diffusion LM line; it explicitly studies scaling laws and releases a 1.3B model (“Plaid 1B”). citeturn13view0turn12search2  

For your use case, embedding diffusion’s major drawback is that *token-level hard constraints* (e.g., exact API names, exact syntax, exact identifiers, exact formatting) can be harder to enforce reliably when you must round from continuous space—this matters more for code than for natural language. That risk is a key reason the community shifted toward discrete/masked token diffusion for coding and instruction-following. citeturn24view0turn25view0turn18view0  

### Simplex diffusion and semi-autoregressive diffusion

**Core mechanism.** Instead of diffusing embeddings, diffuse a *continuous representation over the vocabulary* (logits/simplex), often using cross-entropy training. SSD‑LM is a canonical example: it is **semi-autoregressive**, generating blocks iteratively (to allow variable length) while updating tokens bidirectionally within a block. citeturn28search0turn30view0

Strengths for your setting:
- strong modular controllability (classifier guidance is natural in simplex space),  
- variable-length generation via blockwise/semi-AR decoding,  
- can be adapted to instruction settings and ensembles in later work. citeturn28search0turn28search5turn26view0  

Weaknesses:
- likelihood evaluation can be less straightforward than fully discrete likelihood-bound approaches (a reason BD3‑LM emphasizes that its discrete approach supports tractable likelihood estimates). citeturn30view0  

### Flow matching and rectified flows for discrete text

**Core mechanism.** Train a vector field (or discrete-time analogue) that transports samples from a source distribution (noise) to the data distribution—often framed as solving an ODE, which can reduce sensitivity to noise schedules and enable fewer sampling steps. citeturn6search1turn6search0turn6search3

Two text-relevant threads:

- **FlowSeq (EACL 2024)**: presents flow matching for conditional text generation “in a few steps,” aiming to bypass diffusion drawbacks like slow sampling and schedule tuning, using an “anchor loss.” citeturn6search0turn6search7  
- **Discrete Flow Matching (2024)**: proposes a discrete flow paradigm for high-dimensional discrete data and explicitly reports code-generation benchmarks at **1.7B parameters** (HumanEval/MBPP). citeturn11view0turn12search16  

From a product perspective, flow matching is compelling if it yields **single-digit step counts** at acceptable quality; the open question is whether these few-step samplers retain the fine-grained syntax/logic reliability you need for code, especially at sub‑2B scale. citeturn6search0turn11view0turn24view0  

### Masked generative models and their overlap with diffusion

Masked generative modeling (e.g., BERT-style MLM, MaskGIT-style iterative refinement) overlaps with diffusion in that both learn to reconstruct masked tokens, sometimes iteratively. But diffusion-style approaches typically add: (i) an explicit forward noise process across “time,” (ii) a principled reverse process, and (iii) likelihood bounds / well-defined sampling dynamics. MaskGIT is a prominent iterative masked generation example (in images) that uses a bidirectional transformer and iterative refinement, illustrating the conceptual overlap but not constituting “diffusion” in the strict likelihood-bound sense. citeturn7search2turn10view0turn15view0  

For your situation, the practical takeaway is: **masked token prediction alone is not enough**; you care about (a) controllable decoding dynamics and (b) the ability to allocate more compute on difficult examples (planning/code) and less on easy ones (short structured outputs). Those mechanisms are explicit in diffusion LMs and flow-matching variants. citeturn5search0turn10view0turn26view0  

### Hybrid autoregressive + diffusion

This family is especially relevant to your constraints because it can restore AR’s best system property—**efficient long-context conditioning with KV cache**—while keeping diffusion’s within-block refinement.

Two prominent hybrids:

- **Block Diffusion / BD3‑LMs (ICLR 2025)**: autoregressive over blocks, diffusion *within* each block; explicitly targets variable-length generation and KV caching while improving diffusion likelihoods. citeturn30view0turn31view0  
- **Latent “planning diffusion” + AR decoding (PLANNER; STAR‑LDM)**: diffusion produces a latent plan or semantic embedding, then AR realizes tokens. This is more about long-form coherence/control than raw speed. citeturn7search3turn7search7turn7search23  

For code agents, blockwise hybrids are typically the more direct fit: your outputs are token-exact, and your system already relies on AR-style infrastructure and adapters. citeturn30view0turn29view0turn23view0  

## Evidence at sub‑2B scale and scaling behavior

This section answers: **Which variants have credible evidence below ~2B parameters, and how do they compare to AR?**

### What has actually been demonstrated under 2B

The strongest “small-scale” evidence base (in terms of clear parameter counts + comparisons to AR) is concentrated in **masked discrete diffusion** and **block/hybrid diffusion**, plus **discrete flow matching**.

- **SEDD at GPT‑2 scale (~90M / ~320M non-embedding)** reports that it can beat GPT‑2 on several zero-shot perplexity tasks and offers a compute–quality tradeoff: matching GPT‑2 quality with far fewer network evaluations and improving further with large step counts. citeturn19view0turn19view1turn18view0  
- **MDLM at ~110M** reports better perplexity bounds than prior discrete diffusion baselines on LM1B and trends toward AR perplexity with more training, including a “within ~14%” statement under one configuration. citeturn16view1turn15view0  
- **BD3‑LM / Block Diffusion at ~110M** reports improved perplexity vs SEDD and MDLM on LM1B/OWT and demonstrates variable-length generation far beyond fixed-length diffusion baselines (samples up to ~10× longer than SEDD in their reported statistic). citeturn31view0turn30view0  
- **SMDM scales masked diffusion to 1.1B** and explicitly claims a scaling rate comparable to AR with a smaller constant-factor compute gap than older continuous diffusion (and includes a KV-cache–aided sampling speed comparison). citeturn29view0turn13view0  
- **Discrete Flow Matching scales to 1.7B** and reports code results (HumanEval and 1-shot MBPP pass rates) at that scale. citeturn11view0turn12search16  
- **LLaDA includes a controlled 1B-scale comparison** (same architecture/data/configs between LLaDA and an AR baseline at 1B, per its scalability discussion) and includes code generation among its benchmark categories, though its flagship open weights are 8B. citeturn10view0turn22view0  
- **Plaid spans very small to 1.3B**: it reports a 28M reference model in ablations and releases a 1.3B diffusion LM; it outperforms GPT‑2 124M on likelihood benchmarks but still trails larger GPT‑2 sizes. citeturn14view0turn13view0  

### Scaling behavior: slopes vs constant-factor gaps

A consistent pattern across scaling studies is:

- **Scaling slopes can be similar to AR**, meaning “more compute helps” at a comparable rate. citeturn13view0turn29view0turn10view0  
- But **constant factors are not small** in many settings:
  - Plaid reports diffusion needing ~64× more compute to match AR equivalents in their scaling comparison. citeturn14view1turn13view0  
  - SMDM reports a smaller ~16× compute gap between masked diffusion models and AR models in their IsoFLOP analysis (and frames this as an improvement over the ~64× reported for continuous diffusion). citeturn29view0turn13view0  

For your sub‑2B deployment, these constant factors imply a practical rule: **diffusion LMs are most attractive when you can exploit their strengths (conditioning, editability, parallel decoding) to reduce overall system cost**, not when you only compare next-token likelihood head-to-head under the same pretraining budget. citeturn29view0turn30view0turn18view0  

## Conditioning and controllability for code agents

Your agent is “heavily conditioned” (1–32K tokens of curated code/KB/AST/task description). Conditioning is where diffusion LMs can be genuinely differentiated—but only if the variant’s conditioning mechanism matches your constraints.

### Conditioning mechanisms that map well to your architecture

**Masked-token conditioning (clamping)** is the most natural match. You keep your curated context tokens fixed (“unmasked”), initialize the target region as noisy/masked, and iteratively denoise only that region. This is exactly how LLaDA describes sampling: given a prompt, start from a fully masked response and apply the reverse process for a chosen number of steps; for instruction models it may use a semi-autoregressive block strategy for stability. citeturn10view0turn29view0  

SEDD emphasizes that it can be prompted from arbitrary positions (not only prefix), supporting infilling and other conditioning patterns without retraining specialized heads. citeturn18view0turn19view1  

**Classifier-free guidance (CFG) and guidance-like mechanisms** can strengthen conditioning, but are less “free” in text than in images because you must avoid breaking syntax. SMDM proposes an **unsupervised CFG** that leverages unpaired data and improves conditional inference, which is appealing when you have lots of raw context or unlabeled code corpora. citeturn29view0turn10view0  

### Conditioning at long prompt lengths

Most academic diffusion LM evaluations historically used context lengths like 128–2048 (MDLM reports 128 for LM1B and 1024 for OWT; BD3‑LM reports training context 1024 and demonstrates generation beyond that length). citeturn16view1turn31view0  

For your **1–32K** conditioning window, the most directly relevant public evidence (as of March 2, 2026) is the published benchmark methodology on the **Gemini Diffusion** model page: it explicitly states a non-agentic evaluation with **max prompt length 32K** and reports code benchmark scores and speed. citeturn21view0  

Even if you cannot use that proprietary model in an air-gapped setting, the implication is important: **industry diffusion LMs are now being evaluated with 32K prompts**, suggesting the paradigm is not inherently incompatible with long-context conditioning. citeturn21view0  

### Comparison to AR’s left-to-right conditioning

AR models have a structural advantage: the prefix is always fixed and KV-cache-friendly. Diffusion models can “look both ways,” which helps with constraint satisfaction (infilling, editing, matching structure), but can make it harder to guarantee strict left-to-right dependency flow unless you add blockwise/semi-AR structure. Block Diffusion explicitly positions itself as restoring KV caching and variable-length generation while retaining within-block diffusion refinement. citeturn30view0turn31view0  

For your agent, this suggests a bifurcation:

- If your tasks are mostly **edit/infill/transform** under strong constraints (e.g., “rewrite this code to use API X, preserve behavior, update tests”), masked diffusion can be a strong fit. citeturn18view0turn21view0  
- If tasks are often **long sequential synthesis** (new modules from scratch, multi-file plans that must unfold left-to-right), you likely want a hybrid that reintroduces ordering (block diffusion, semi-AR remasking). citeturn30view0turn10view0turn5search2  

## Fine-tuning, adapters, and training methodology

### Do diffusion LMs support LoRA-style adapters?

Mechanically, most diffusion LMs for text are still **Transformer-based** (the denoiser is a Transformer, sometimes encoder-only / bidirectional attention). That means LoRA can be applied to the same attention/MLP modules you already adapt in AR systems. citeturn30view0turn29view0turn10view0  

There is also direct evidence of LoRA being used in diffusion-LM fine-tuning: a diffusion-LM paper on improving open-ended generation reports fine-tuning LLaDA with LoRA. citeturn5search2turn4search8turn4search0  

While text diffusion doesn’t yet have a single dominant “Unsloth/PEFT/TRL equivalent,” LoRA itself is well-established, and diffusion ecosystems (especially via Hugging Face diffusers) have mature LoRA workflows you can reuse conceptually (even if you are not using a U-Net). citeturn4search2turn4search6  

### Can you maintain 22 per-task adapters?

Nothing about diffusion inherently prevents “many adapters on one base.” The main operational differences vs AR are:

1. **Adapters are used across multiple denoising steps**, so any per-step overhead multiplies by step count. citeturn10view0turn18view0turn31view0  
2. Some diffusion variants require time conditioning; others explicitly remove it (SMDM notes its formulation removes timestep input; MDLM discusses cases where time conditioning affects caching). Removing time conditioning can simplify adapter behavior and enable caching-like accelerations. citeturn29view0turn15view0  
3. If you use block diffusion, you may get back KV-cache and AR-like serving patterns for the block-level autoregressive loop, making per-task adapter switching closer to what you already do today. citeturn30view0  

### Training loop: what changes relative to prompt→completion AR training?

Below are **conceptual** training loops for the most relevant families (formatting your existing corpus is usually manageable, but the loss is different).

#### Masked discrete diffusion (MDLM / SMDM / LLaDA-style)

At a high level:

- Build sequences `[context || target]`.
- Sample a noise level \(t\) (often uniform in [0,1]).
- Corrupt **only the target region** by masking tokens with probability determined by \(t\).
- Train the Transformer to predict the *clean tokens* at masked positions, typically via cross-entropy (sometimes with ELBO-derived weights). citeturn15view0turn29view0turn10view0  

MDLM explicitly frames its simplified objective as a weighted average of masked cross-entropy losses (mixture of MLM losses) and emphasizes that strong performance depends heavily on engineering choices (tokenization, numerically stable objectives, etc.). citeturn15view0turn16view1  

LLaDA’s paper and repo describe SFT in conventional “pairs” form and emphasize that sampling steps are a hyperparameter; they also describe remasking strategies (random vs low-confidence; semi-autoregressive remasking for instruct models). citeturn10view0turn22view0  

#### Score/ratio CTMC diffusion (SEDD)

SEDD defines discrete diffusion as a continuous-time Markov process and trains a model to estimate ratios of probabilities (“concrete score”), using the score entropy loss and a likelihood bound derived from CTMC theory. citeturn18view0turn19view1  

Compared to masked diffusion, this is more “mathematically bespoke,” but has strong evidence at GPT‑2 scale and a clean sampling-steps tradeoff. citeturn18view0turn19view0  

#### Block diffusion (BD3‑LMs)

Block diffusion introduces an autoregressive distribution over blocks, with diffusion within blocks; it also emphasizes that naively training diffusion objectives can suffer from high gradient variance and that data-driven/clipped noise schedules reduce variance and improve perplexity. citeturn30view0turn31view0  

Operationally, this is attractive for you because it can reintroduce **variable-length generation** and **KV caching** while still giving diffusion-style within-block refinement. citeturn30view0turn31view0  

### VRAM at 0.6B and 1.7B scale (practical estimates)

Published diffusion-LM papers emphasize **compute** (FLOPs, steps) more than publishing “VRAM tables,” so the following is a deployment-oriented estimate rather than a literature-reported number.

Key drivers for VRAM in your setting are (a) **sequence length** (1–32K is enormous), (b) **activation checkpointing**, (c) whether you do full fine-tuning vs LoRA, and (d) whether you can use KV caching / blockwise decoding.

Rules of thumb that matter more than exact numbers:

- **Full fine-tuning** a 1.7B Transformer at 32K context is usually dominated by activation memory; without aggressive checkpointing + sequence-parallel tricks, it will be impractical on single-node commodity GPUs.
- **LoRA fine-tuning** is much more feasible because optimizer state is only for adapter params, but *activations still dominate* at long context.
- **Block diffusion** can reduce the “effective” long-context activation footprint during generation by caching at block boundaries, but training still needs to see the long contexts you care about (or you risk a train/inference mismatch). citeturn30view0turn21view0  

Given your current AR setup, a realistic near-term approach is: train diffusion prototypes at **≤4K context** to validate the paradigm (conditioning fidelity, adapter behavior, coherence), then only pay the 32K training cost if the paradigm proves compelling.

## Inference characteristics and serving ecosystem

### Step counts and latency by output length

Diffusion LMs replace “one forward pass per generated token” with “multiple forward passes over a token block,” and so the latency story depends on (i) how many tokens are refined per step and (ii) how many steps you need.

Empirical anchors from the literature:

- **SEDD** describes a predictable quality frontier vs sampling steps and reports that it can match GPT‑2 quality with far fewer network evaluations, while also improving with very large step counts (32–2048 steps in one experiment discussion). citeturn18view0turn19view1  
- **LLaDA** makes the “steps are a hyperparameter” tradeoff explicit and shows performance improves with more steps; the repo also states that optimal performance can occur when sampling steps approach response length, and that sampling speed is slower than AR baselines partly due to fixed context length and lack of KV caching in their baseline implementation. citeturn10view0turn22view0  
- **BD3‑LMs** report, for length 1024/2048, NFEs on the order of the length (1K/2K) for their discrete block diffusion models and contrast this with SSD‑LM’s much larger NFE counts under their settings; they also emphasize that their sampler’s NFEs are upper-bounded by length when tokens are never remasked. citeturn31view0turn30view0  
- **FlowSeq** positions itself as “a few sampling steps” conditional generation, explicitly targeting diffusion’s slow sampling. citeturn6search0turn6search7  

**Implications for your three task lengths:**

- **1-token binary classification**: diffusion is usually a poor fit because any iterative sampling overhead wipes out benefits. If you must use diffusion, you’d likely do *likelihood evaluation* or a single denoising pass with a classifier head rather than “generate 1 token via many-step denoising.” Your current AR classifier architecture is likely to remain best-in-class here. citeturn10view0turn18view0turn31view0  
- **50–200 token structured outputs**: diffusion can be competitive if you can denoise many tokens per step and keep steps modest; step count can plausibly be your per-task “thinking budget.” citeturn5search0turn10view0turn6search0  
- **500+ token code generation**: diffusion only wins if the system supports acceleration (blockwise decoding, caching, speculative methods, or flow-based few-step sampling). Otherwise, large step counts can dominate. citeturn31view0turn30view0turn8search0turn9view0  

### Can step count be adjusted per task as a “thinking budget”?

Yes conceptually, and several works explicitly treat step count as the mechanism to trade compute for quality/reasoning:

- Diffusion-of-Thought explicitly frames diffusion timesteps as a way to trade compute for reasoning performance. citeturn5search0  
- LLaDA describes sampling steps as a tunable hyperparameter trading efficiency and quality. citeturn10view0turn8search5  
- TESS 2 highlights improvement with increased inference-time compute (more diffusion steps). citeturn26view0  

### Inference/serving support for diffusion LMs

The serving ecosystem is less mature than AR, but it is emerging rapidly:

- Core **vLLM** historically did not plan to support diffusion LMs (serving architecture mismatch), per a public issue discussion. citeturn8search34  
- **vLLM-Omni** positions itself as extending support to non-autoregressive architectures including diffusion transformers. citeturn8search14  
- **dInfer (2025)** is an explicit diffusion-LM inference framework reporting high tokens/sec and system optimizations (early termination, decoding optimizations, caching variants) and provides an open-source implementation. citeturn9view0  
- Speculative/acceleration algorithms specialized for diffusion LMs exist (e.g., Spiffy; self-speculative decoding), indicating active work on the “diffusion is too slow” bottleneck. citeturn8search0turn8search11  

For air-gapped deployment, the key question is less “is there a one-click server like Ollama” and more “can we integrate a diffusion sampler into our existing inference stack.” Block diffusion reduces friction because it reuses AR-like caching patterns at block boundaries. citeturn30view0turn31view0  

## Sequential reasoning coherence and preference alignment

### Sequential reasoning coherence

A frequent concern is: if diffusion generates tokens in parallel, can it preserve step-to-step dependency structure needed for planning and code generation?

Evidence is mixed but trending positive:

- **Diffusion-of-Thought (2024)** proposes a diffusion-native chain-of-thought mechanism where reasoning steps “diffuse over time” and reports strong results on controlled reasoning problems, emphasizing compute–performance tradeoffs and self-correction behaviors. citeturn5search0turn5search16  
- **d1 (2025)** shows diffusion LMs can benefit from post-training and reinforcement learning (masked SFT + a critic-free policy-gradient method, diffu-GRPO) to improve reasoning benchmark performance. citeturn5search1turn5search9  
- **LLaDA** explicitly notes phenomena where parts of the final answer can appear earlier than intermediate steps due to remasking; this illustrates that “generation order” is not inherently left-to-right and must be handled carefully if you require orderly step dependencies. citeturn22view0turn10view0  
- **Block diffusion** is explicitly designed to restore sequential structure by generating blocks left-to-right (AR over blocks) while retaining within-block diffusion; this directly targets coherence + serving efficiency. citeturn30view0turn31view0  
- Work on open-ended diffusion LM generation highlights “long decoding-window” problems and proposes decoding/finetuning fixes (convolutional decoding; rejective fine-tuning), suggesting that coherence at long ranges is still an active research problem. citeturn5search2turn5search10  

**Takeaway for code agents.** If your tasks require explicit “step N depends on step N−1” behavior (plans, proofs, multi-stage refactors), you likely want either:
- a diffusion variant that imposes sequential structure (block diffusion / semi-AR remasking), or  
- a training/evaluation regime that pressures the model to keep intermediate reasoning stable (diffusion-native RL or structured SFT matching inference). citeturn30view0turn5search1turn4search12  

### Preference alignment and DPO equivalents

You currently use DPO on AR models (successful vs failed code pairs). The diffusion landscape has several relevant correspondences:

- **D3PO (2025)** explicitly adapts DPO-style preference optimization to **discrete diffusion models** formulated as CTMCs, deriving a loss to fine-tune generation using pairwise preferences while staying close to a reference distribution. citeturn4search3turn4search11  
- In continuous diffusion (especially text-to-image), DPO-style alignment exists and continues to evolve (e.g., Diffusion‑SDPO), showing the general pattern “DPO can be ported to diffusion,” though these results are not language-specific. citeturn3academia37  
- LLaDA’s repo notes a later variant “LLaDA 1.5” that incorporates a technique (VRPO) to reduce gradient variance and improve preference alignment, indicating active development of diffusion-native alignment recipes. citeturn22view0  
- Code-specific diffusion work (DiffuCoder) demonstrates diffusion-native RL methods (coupled-GRPO) improving code benchmark performance, reinforcing that post-training alignment is feasible in principle. citeturn24view0  

For your pipeline, the most conservative path is to treat preference alignment as: **(a) supervised diffusion SFT for “format + correctness,” then (b) D3PO-like preference optimization** if you adopt a discrete diffusion family. citeturn4search3turn5search1turn10view0  

## Industry status and recommended prototypes

### Industry diffusion LMs relevant to code

**Mercury (Inception Labs)** is positioned as a commercial-scale diffusion LLM optimized for speed, with coding-focused variants (“Mercury Coder”) and very high reported throughput on high-end GPUs; the technical report highlights Transformer-based parallel token prediction and references independent evaluations plus public API availability. citeturn20view0turn8search21turn8search18  

**Gemini Diffusion (Google DeepMind)** is presented as an experimental text diffusion model with published benchmark scores across code and reasoning tasks and disclosed speed/overhead numbers; it explicitly lists a max prompt length of 32K in its methodology and reports pass@1 scores on code benchmarks (e.g., HumanEval/MBPP) alongside tokens/sec. citeturn21view0  

For your air-gapped constraint, both are primarily useful as *signals* of maturity and as architectural inspirations; their deployment models are not “open weights you can self-host offline.” citeturn20view0turn21view0turn8search18  

### Open / research ecosystem status

The most actionable open ecosystem components for your constraints are:

- **LLaDA**: open-sourced 8B weights (base + instruct) and inference tooling in Transformers; training framework/data are not fully provided, but the repo includes guidance for adapting AR training code. citeturn22view0turn10view0  
- **SEDD, MDLM, BD3‑LMs, SMDM**: each has publicly available code; BD3‑LMs explicitly mention providing model weights. citeturn12search3turn15view0turn30view0turn29view0  
- **Flow matching tooling**: an open library exists with discrete and continuous flow matching implementations and text examples, useful if you prototype flow matching approaches. citeturn6search34turn6search1  
- **Inference acceleration stacks**: dInfer is open and targets diffusion LM serving efficiency. citeturn9view0  

### Recommendation: the most promising diffusion variants to prototype

Given your constraints (sub‑2B scale, many LoRA adapters, heavy conditioning, code/structured outputs, air-gapped deployment), the evidence most strongly supports **two prototype directions**:

#### Block Diffusion (BD3‑LM family)

**Why it fits.** Block diffusion is explicitly designed to combine diffusion’s refinement with AR’s serving advantages—**variable-length output and KV caching**—which is exactly what you need for long conditioned code outputs in production. citeturn30view0turn31view0  

**Small-scale viability.** The BD3‑LM results include 110M-parameter models and report improved perplexity vs prior diffusion baselines; they also report generation-length statistics indicating it can produce much longer samples than fixed-length diffusion baselines. citeturn31view0turn30view0  

**Adapter strategy.** Because block diffusion has an autoregressive outer loop, your “many LoRAs” workflow maps more naturally onto serving and can reuse AR infrastructure patterns (adapter swapping, caching). citeturn30view0  

**Key risks.**
- Training complexity: the paper emphasizes gradient-variance issues and specialized training/noise schedules. citeturn30view0turn31view0  
- Code-domain gap: published results are mostly text LM; you will need domain-specific pretraining/SFT and careful evaluation on code correctness. citeturn31view0turn24view0  

#### Discrete Flow Matching at 1.7B scale

**Why it fits.** It is one of the few non-AR paradigms that (a) explicitly scales into your parameter regime (≤2B) and (b) reports direct code benchmarks (HumanEval, 1-shot MBPP). citeturn11view0turn12search16  

**Conditioning outlook.** Flow matching is motivated partly by *fewer-step sampling* and reduced schedule sensitivity, which could translate into better latency for long outputs if conditioning remains strong; FlowSeq similarly targets few-step conditional generation. citeturn6search0turn6search7turn6search1  

**Key risks.**
- Ecosystem maturity for text/code is thinner than masked diffusion; fewer “battle-tested” recipes for instruction tuning, adapters, sampling heuristics, and serving. citeturn6search0turn9view0  
- “Few-step” generation may trade off syntactic precision—an especially sensitive axis for code—so you will need correctness-first evaluation. citeturn11view0turn24view0  

## Prototype checklist for your architecture

This checklist is designed to be used variant-by-variant during prototyping and should map tightly to your current AR+LoRA pipeline.

### Model and objective fit

Confirm the variant supports **hard conditioning** on a long context (ideally by clamping tokens / masked-region denoising). citeturn10view0turn18view0turn30view0  
Confirm whether the model’s “generation order” is compatible with your tasks:
- if you need explicit sequential dependency, require a block/semi-AR mechanism. citeturn30view0turn10view0  

### Small-scale feasibility

Verify a published sub‑2B baseline exists and identify its comparison target (GPT‑2 scale, TinyLlama at 1.1B, etc.). citeturn19view0turn29view0turn31view0turn11view0  
Record the **constant-factor compute gap** claims relevant to that family (e.g., ~16× vs ~64×) to bound your pretraining budget. citeturn29view0turn14view1  

### Conditioning quality and evaluation

Test at least three conditioning regimes:
- Prefix-only completion (AR-like)  
- Fill-in-the-middle / edit (code agent critical)  
- Multi-constraint conditioning (e.g., AST + KB + style guide) citeturn18view0turn20view0turn21view0  

If your deployment requires 32K prompts, treat any model trained at ≤2K context as “likely to regress” until proven otherwise; use the Gemini Diffusion 32K methodology as a benchmark target, not as an assumption. citeturn21view0turn16view1turn31view0  

### Adapter plan (22 tasks)

Check whether LoRA fine-tuning is demonstrated or strongly implied for the architecture (Transformer denoiser). citeturn4search0turn5search2turn4search2  
Measure overhead: adapter cost × denoising steps (and × blocks, if block diffusion). citeturn10view0turn31view0  

### Training data reuse

Determine whether your existing (prompt, completion) pairs can be reused directly:
- Masked diffusion families typically can (noise only the completion region; train cross-entropy on masked targets). citeturn15view0turn10view0turn29view0  
- Block diffusion can also reuse pairs but may require block-aware preprocessing and noise-schedule tuning. citeturn30view0turn31view0  

### Inference budget and serving

Decide whether you can afford:
- tens to hundreds of steps (common for some masked diffusion LMs), or  
- “few-step” flow matching (if it holds quality), or  
- block diffusion with AR-like caching. citeturn10view0turn6search0turn30view0  

Pick a serving path early:
- research-grade (custom sampler + PyTorch),  
- diffusion-optimized (dInfer),  
- non-AR serving extensions (vLLM-Omni) if compatible. citeturn9view0turn8search14turn8search34  

### Alignment and safety

If you rely on preference pairs (successful vs failed code outputs), gate on whether the diffusion family has:
- a DPO-style equivalent (D3PO for discrete diffusion) or  
- an RL/post-training recipe you can implement (d1-style RL; diffusion-native GRPO variants). citeturn4search3turn5search1turn24view0