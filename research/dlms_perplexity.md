Diffusion language models (DLMs) are now a broad family spanning discrete corruption on tokens, continuous noise on embeddings, and flow-style refinements; a few variants look directly relevant to “reasoning-only, facts-in-context” code agents at sub‑2B scale.

Below I’ll organize the space and then narrow down to concrete options and risks for your 0.6B/1.7B, per‑task‑LoRA, conditioned code‑generation setup.

1. Taxonomy of diffusion LM variants
Discrete diffusion
Core idea: define a Markov corruption process over discrete tokens (vocabulary), typically via a transition matrix, then train a model to denoise (estimate either posteriors or reverse transitions). Generation starts from heavy corruption (often “all mask/absorbing token”) and iteratively refines.
​

Main families:

D3PM (Denoising Diffusion Probabilistic Models for Discrete Data)

Corruption: applies a learned or fixed transition matrix over tokens; common special case is an absorbing mask token that tokens gradually transition into.
​

Objective: predict original tokens or reverse transitions from corrupted sequence at timestep 
t
t.

Generation: ancestral reverse diffusion over timesteps from pure noise/absorbing state back to text.

Notes: strong theoretical baseline, but naively slow (hundreds of steps) and not competitive with AR LMs on quality without tricks.
​

SEDD (Score Entropy-based Discrete Diffusion)

Corruption: similar discrete Markov chain; focuses on a score-entropy formulation that allows analytic sampling and more efficient training.

Objective: score-based denoising with entropy regularization.

Generation: provides analytic samplers that can reduce steps vs basic discrete DDPM.

Multinomial Diffusion

Corruption: multinomial noise over token distributions (one can view it as diffusing token logits / counts).

Objective: learn score over categorical simplex.

Generation: reverse-time diffusion in multinomial space; mainly language modeling benchmarks so far.

Plaid (continuous + discrete interface)

Corruption: operates in a continuous embedding space but is often listed alongside discrete methods as an alternative parameterization of text diffusion.

Objective/generation: as for continuous diffusion models, but with careful handling of categorical geometry.

MDLM (Masked Diffusion Language Model)

Corruption: absorbing‑style masked diffusion reparameterized as substitution noise; they show the loss decomposes into a mixture of standard masked‑LM losses.
​

Objective: simplified loss equivalent to classical MLM objectives, but respecting a diffusion schedule.
​

Generation: supports ancestral sampling, analytic SEDD‑style sampling, plus an efficient sampler that makes MDLM about 3–4× faster than previous text diffusion models and supports semi‑autoregressive (SAR) generation.
​

Notes: MDLM currently looks like the cleanest engineering instantiation of discrete DLMs (code on GitHub, baselines included).
​

Continuous diffusion on embeddings
Here the forward process adds continuous noise to token embeddings or to a continuous relaxation (e.g., simplex), and a denoiser predicts clean embeddings or score; decoding maps embeddings back to discrete tokens.

Diffusion-LM

Early continuous-noise text diffusion baseline; corruption in embedding space, denoising objective in continuous space, decoding via nearest‑neighbor to vocab.

Results: clearly behind AR GPT‑style models on quality/fluency; often used as a baseline in later work.

SSD-LM (Semi-autoregressive Simplex-based Diffusion LM)

Corruption: continuous diffusion on the probability simplex for blocks of tokens.

Objective: denoise a block 
w
c
:
c
+
B
w 
c:c+B
  given previous context 
w
<
c
w 
<c
  and noise; learns a block-wise score function.
​

Generation: semi‑autoregressive: iterate over blocks of length 
B
B, using diffusion steps within each block; allows bidirectional refinement inside the block while conditioning autoregressively on prior blocks.

Notes: explicitly bridges AR and diffusion; achieves parity or better vs GPT‑2 baselines on unconstrained and controlled text generation at similar size.

Recent continuous DLMs (e.g., RDLM / Continuous Diffusion Model for LM)

Corruption: continuous diffusion respecting the geometry of categorical/simplex space (e.g., Riemannian diffusion).

Objective: score matching on a manifold; aims to improve perplexity and sampling efficiency relative to earlier Diffusion‑LM, D3PM, etc.

Generation: standard multi‑step reverse diffusion; some works explore fewer steps via better parameterization.

Flow matching / rectified flows for text
Flow matching and rectified flows solve an ODE from noise to data instead of a stochastic SDE; in practice they amount to training a velocity field rather than a score.

Rectified flows / conditional flow matching for LM

Corruption/generation: define a path from noise distribution to data and train a model to predict the velocity along that path; sampling integrates ODEs instead of simulating diffusion.
​

Objective: flow matching loss between model velocity and ideal velocity.

Notes: can reduce sampling steps substantially vs DDPM‑style diffusion; several recent continuous-text models (e.g. Bayesian Flow Networks, AR Argmax Flows) fit here.
​

Masked generative models
These overlap conceptually with diffusion when you interpret “timesteps” as progressive masking/unmasking schedules.

MLM / BERT-style masked LMs: random masking and prediction in one step; can be seen as 1‑step discrete denoising.

Iterative masking models (e.g., MaskGIT / ARDM / MAC)

Corruption: schedule of masking and resampling tokens.

Generation: iterative mask‑and‑fill refines the whole sequence in parallel; this is often categorized as discrete diffusion with a learned schedule.
​

LLaDA (Large Language Diffusion with masking)

Conceptually, a masked LM trained with an iterative refinement / entropy‑reduction view of generation.
​

Provides strong evidence that masking‑based refinement can maintain word-order coherence and logical structure at scale.
​

Masked generative models are essentially diffusion with a discrete, often absorbing noise process; MDLM explicitly unifies masked LM and absorbing diffusion.
​

Absorbing state diffusion
Mechanism: forward process gradually replaces tokens with an absorbing symbol (e.g., [MASK] or [PAD]); reverse process learns to map from many‑masked to less‑masked sequences.

D3PM and MDLM implement absorbing‑state variants; MDLM’s SUBS parameterization simplifies the loss to classical MLM terms, making implementation straightforward while preserving a diffusion interpretation.

Hybrid AR + diffusion
SSD-LM is the canonical example: AR over blocks (for global order and conditioning) plus diffusion within blocks (for bidirectional refinement and modular control).

MDLM’s “semi‑autoregressive (SAR) generation” is another hybrid: diffuse/generate subsets of positions conditioned on others, effectively alternating conditional diffusion and AR‑like updates.
​

Other hybrids include ARDM/MAC (ordered iterative masking) that can emulate AR while retaining parallel refinement.
​

2. Small-scale feasibility (<2B) and scaling behavior
Discrete DLMs (D3PM, SEDD, Multinomial, MDLM)

Most published experiments are sub‑billion parameters—often GPT‑2‑class transformer backbones.

MDLM reports SOTA perplexity among diffusion models on LM1B and OpenWebText and competitive zero‑shot perplexity with strong AR baselines at similar size.
​

However, across the survey, AR models still dominate quality for a given parameter count and compute budget; improvements from better parameterization (MDLM, RDLM) narrow but don’t reverse this trend.

There is no clear empirical evidence that diffusion wins specifically at small scale; if anything, diffusion generally needs more compute for parity.
​

Continuous DLMs / SSD-LM

SSD-LM uses GPT‑2‑scale backbones and shows parity or better in generation quality vs same‑scale GPT‑2 on some tasks.

Semi‑autoregressive design appears to help with both quality and decoding flexibility at these small scales.
​

Industry dLLMs (Mercury, etc.)

Mercury’s public comms emphasize speed and code quality vs small AR baselines more than parameter‑efficiency of reasoning at low scale; Mercury Coder “small” reportedly matches GPT‑4o‑mini on code tasks, but this is at an unspecified (probably mid‑size) scale with heavy engineering.

For your use case, the main takeaway is: diffusion at <2B is feasible and has been shown competitive on language modeling and some structured tasks, but there is no strong published evidence that it gives a reasoning‑per‑parameter advantage over AR when you strip out factual memorization.

3. Conditioned generation mechanisms
Conditioning matters a lot for “facts in context, reasoning in weights”.

Common mechanisms across DLMs:

Concatenation conditioning

Treat context as fixed prefix tokens and apply diffusion only over the suffix positions.

SSD-LM: context 
w
<
c
w 
<c
  is kept fixed, and blocks 
w
c
:
c
+
B
w 
c:c+B
  are diffused/denoised conditioned on that context via standard self‑attention.

MDLM / D3PM can do the same by defining which positions are noised vs clamped during diffusion steps.

Cross-attention

For multi‑source conditioning (e.g., KB chunks, AST features), add cross‑attention to an encoded context stream; this is analogous to encoder‑decoder AR models and is straightforward in transformer‑based DLMs.

Most continuous‑embedding DLMs and flow‑based models adopt standard transformer blocks, so cross‑attention is architecturally easy, though not always highlighted explicitly in early papers.
​

Classifier-free style guidance / modular control

SSD-LM markets “modular control”: one can condition on attributes (style, sentiment, etc.) by training conditional/unconditional variants and mixing scores, analogous to CFG in images.

MDLM’s diffusion/MLM view supports adding auxiliary conditioning tokens or embeddings and training the denoiser to respect them.
​

Comparison to AR’s left‑to‑right conditioning:

AR has causal conditioning baked in: later tokens attend to earlier ones; long structured contexts “just work”.

DLMs must explicitly decide which positions are fixed vs denoised and how to feed context; in practice, prefix‑clamping + transformer attention gives you similar conditional expressivity, but with more engineering choices (masking scheme, schedule, which parts to diffuse).

SSD-LM’s block‑wise design is particularly friendly to your regime: you can leave a 1–32K context fixed and diffuse only a bounded block of output while still allowing bidirectional refinement within that block, which can help with structural consistency in code snippets.

4. Fine-tuning, adapters, and tooling
LoRA / adapters on diffusion LMs

Architecturally, almost all DLMs use transformer backbones (attention + MLP blocks); injecting LoRA into attention and MLP weights is straightforward, and many open implementations simply reuse PEFT/LoRA hooks.

MDLM’s GitHub implementation is PyTorch‑based and looks compatible with standard adapter libraries; they also provide AR and SEDD/D3PM baselines, which you could extend with LoRA modules.
​

SSD-LM and similar models are also transformer‑based; nothing in the objective conflicts with parameter‑efficient fine‑tuning.

Established recipes / frameworks

Unlike AR LMs, there is no “Unsloth/TRL for DLMs” equivalent that is widely adopted; most works roll their own training loop.

That said, MDLM’s repo gives a ready‑to‑adapt training framework where you could plug in LoRA; it even includes multiple samplers (ancestral, analytic, efficient) and diffusion variants in one codebase.
​

Multiple per‑task adapters

Conceptually, running 22 per‑task LoRA adapters on a single DLM backbone is as viable as on AR LMs, since the forward pass structure is similar.

The main difference is that you may want task‑specific sampling hyperparameters (number of steps, masking schedule, conditioning strategy) in addition to the adapter weights.

5. Training methodology and data formatting
Using MDLM and SSD-LM as the most practical references:

Training loop
MDLM (masked discrete diffusion)
​

Sample a sequence 
x
0
x 
0
  from your corpus.

Sample a diffusion timestep 
t
t from a schedule.

Apply absorbing/substitution noise to get a corrupted sequence 
x
t
x 
t
 .

Feed 
x
t
x 
t
  (plus optional conditioning) into a transformer that predicts either original tokens or their distribution; the loss reduces to a mixture of MLM‑style cross‑entropy terms weighted by the diffusion schedule.
​

Optimize expected loss over timesteps.

SSD-LM (semi‑autoregressive)

Split sequence into prefix context 
w
<
c
w 
<c
  and block 
w
c
:
c
+
B
w 
c:c+B
 .

Corrupt the block in simplex/continuous space by adding noise.

Condition denoiser on context and noisy block; predict clean block distribution.

Loss is diffusion‑style (e.g., denoising score or cross‑entropy over tokens induced by simplex projection).

Data formatting vs AR
AR: prompt–completion pairs; next‑token cross‑entropy along causal mask.

DLMs: you can reuse exactly the same tokenized sequences, but you don’t need explicit “prompt/completion” splits; instead you either:

treat the full sequence as data and learn to denoise any subset (MDLM), or

decide context/output partitions (SSD-LM, conditional DLM) and diffuse only the output block.

For your agent, your existing prompt–completion corpus can be reused; you simply define a masking/noise scheme that only corrupts the “completion” span while keeping the context tokens intact.

Hyperparameters and VRAM (0.6B / 1.7B)
Backbone: a 0.6B/1.7B transformer is similar to your current Qwen sizes; memory for activations at sequence lengths up to 4–8K is comparable to AR training.

Diffusion‑specific overhead:

Training has an extra timestep dimension only in expectation (you usually sample a single timestep per example per iteration), so VRAM is not multiplied by number of steps.

Inference cost scales with number of sampling steps; VRAM per step is similar to one AR forward pass.

Published MDLM/SSD-LM experiments run at GPT‑2–class sizes and standard hardware (single or few GPUs). Your 0.6B/1.7B targets are within that regime.

Practically, if you can train your AR Qwen‑like models now, you can train a DLM of similar size; the main difference is slower iteration due to multiple forward passes per sample at inference, not significantly at training.

6. Inference characteristics and latency
Typical denoising steps

Classical discrete/continuous DLMs: 50–200 steps are common for good quality.

MDLM’s efficient sampler reduces this by about 3–4× vs older discrete diffusion models, putting you in the 10–50 step range for many tasks.
​

Flow‑matching models can go even lower (single‑digit steps) at similar quality in some image and text settings, though text benchmarks are still emerging.
​

Latency vs AR
Let “one AR token step” be one transformer forward over current context.

(a) Very short outputs (1 token, binary classifier)

AR: 1 forward pass.

DLM: K forward passes over entire sequence for K denoising steps; even with K=10 this is ~10× heavier.

You could instead not use diffusion for pure classification, or treat classification as a 1‑step denoising / scoring problem; standard AR is likely better for this subtask.

(b) Medium outputs (50–200 tokens)

AR: 50–200 sequential passes; latency scales linearly in length.

DLM: K passes where each covers the whole output block in parallel. With K in 10–30, diffusion can be competitive or faster, especially at long sequences. MDLM reports ~3–4× speedups vs older diffusion text models at similar quality, and Mercury claims 5–10× throughput improvements vs frontier AR models by exploiting parallel refinement.

(c) Long outputs (500+ tokens, code)

AR latency grows in proportion to length; caching mitigates but you still do one pass per token.

DLM: cost remains K passes independent of length (up to memory limits), which can be a big win for long code blocks. Mercury specifically targets code and advertises 1000+ tokens/sec on H100s.

Per-task “thinking budget”

K (number of denoising steps) is a natural knob: more steps for harder planning/code synthesis, fewer for classification or simple formatting.

MDLM samplers and SSD-LM’s block‑wise decoding both allow varying K at inference without retraining.

Inference servers

There is no mainstream vLLM/Ollama‑style server for DLMs yet. Most open implementations are custom PyTorch code with simple batching.

Mercury and other commercial offerings provide their own proprietary serving stacks.

7. Sequential reasoning coherence
Concern: diffusion’s parallel updates might scramble logical ordering or step dependencies.

Evidence from SSD-LM and LLaDA‑like masked diffusion:

SSD-LM shows that semi‑autoregressive block generation can maintain strong fluency and coherence vs GPT‑2 on unconstrained text and controlled generation benchmarks.

LLaDA and related masked iterative models demonstrate that appropriate masking schedules and entropy‑reduction training can preserve word order and long‑range dependencies at scale.
​

Key design points for sequential reasoning:

Use structural scaffolds in the conditioning: e.g., explicit “Step 1/Step 2” tokens or an AST‑like layout that diffusion refines rather than inventing wholesale.

Employ hybrid schemes: AR over step indices or high‑level plan, diffusion within each step’s content (exactly SSD-LM’s philosophy but applied to CoT/code blocks).

Allow local parallel refinement but maintain a global AR ordering over coarse units (blocks, functions, plan steps), which aligns well with your use case.

There is not yet a dedicated “sequential reasoning DLM” line of work with CoT benchmarks analogous to AR LLM research, but the empirical results of SSD-LM and masked refinement models show that, with the right schedule, sequential coherence is maintainable.

8. Preference alignment and DPO-like methods
For diffusion in vision, preference optimization / RLHF analogues exist (e.g., reward‑guided sampling, classifier guidance, diffusion‑DPO variants), but text‑specific literature is sparse.

General strategies applicable to DLMs:

Reward‑weighted denoising / score guidance: train an auxiliary reward model over complete samples (e.g., success vs failure of code generations) and use it to guide sampling (classifier guidance in score space).

Pairwise preference losses on final outputs: you can fine‑tune the denoiser parameters with a loss that increases log‑probability (or score) of preferred outputs relative to dispreferred ones, analogous to DPO but operating on the terminal distribution of the diffusion process instead of step‑wise AR probabilities.

No widely adopted “DPO for DLMs” exists yet, but conceptually you can:

treat your trained DLM as a policy over text samples,

compute log‑likelihood under the implicit model (via product of stepwise conditionals),

and apply a DPO‑style objective using samples from old vs new policies.

Given the complexity, a more pragmatic near‑term approach is to keep DPO on an AR critic that scores DLM outputs and use that signal for reranking or for gradient guidance during diffusion (akin to guidance from CLIP in image diffusion).

9. Industry status: Mercury, Gemini Diffusion, LLaDA, others
Mercury (Inception Labs)

Described as a “family of diffusion large language models (dLLMs)” optimized for ultra‑fast text and code generation.

Mercury Coder focuses on code; “small” reportedly matches GPT‑4o‑mini on code tasks while being >10× faster.

Architecture: diffusion‑style coarse‑to‑fine refinement over tokens or embeddings, likely using transformer backbones with custom sampling and caching; proprietary details are limited.

Status: commercial, API and on‑prem available; not open‑weights.
​

Gemini Diffusion (Google)

Public details are limited; generally reported as an internal line of research applying diffusion/flow‑like refinement to text generation within the Gemini family.

No open‑weights architecture publicly documented as of early 2026.

LLaDA (Large Language Diffusion with masking)

Research project demonstrating masked diffusion‑style generation at large scale; open‑source model and code have been released, and analyses compare it conceptually with Mercury.
​

Architecture: transformer masked LM with iterative entropy‑reduction / masking schedule; effectively a high‑end MDLM‑style system.

Other efforts

Bayesian Flow Networks, AR Argmax Flow, and related models implement flow‑matching for discrete or argmax’ed text; they’re primarily research code and not production‑ready, but they inform design of more practical systems.
​

Bottom line: Mercury is the flagship commercial dLLM with code focus and on‑prem support but closed implementation. LLaDA/MDLM are the main open research touchpoints.

10. Concrete recommendations for your setting
You’re targeting:

0.6B and ~1.7B models

22 per‑task LoRA adapters

Strong conditioning on curated context (1–32K tokens of code/AST/KB)

Code and structured output

Air‑gapped deployment

Most promising variants to prototype
1. MDLM (Masked Diffusion Language Model, absorbing discrete diffusion)
​

Why it fits:

Directly unifies absorbing discrete diffusion with standard MLM loss, making implementation and adapter insertion relatively simple.
​

Provides a single codebase with:

D3PM, SEDD, and MDLM baselines;

multiple samplers, including an efficient one that is 3–4× faster than earlier text DLMs and supports semi‑autoregressive generation.
​

Naturally supports conditioning via prefix‑clamping and/or cross‑attention: you can no‑op noise on the context region and only diffuse the output segment, which matches your “facts in context, reasoning in weights” requirement.

Operates at GPT‑2‑style scales today; scaling to 0.6B/1.7B is straightforward.

Key risks:

Limited code‑generation‑specific evidence; you’ll be exploring that frontier yourself.

Even with efficient sampling, you may still need ~10–30 steps for high‑quality code; that’s a nontrivial latency overhead vs AR for short outputs, though potentially beneficial for long ones.

Tooling maturity (no turnkey LoRA/DPO stacks) means more engineering time.

2. SSD-LM‑style semi‑autoregressive diffusion (or an MDLM SAR configuration)

Why it fits:

Semi‑autoregressive design is ideal for code and structured outputs:

Use AR to step over blocks (functions, plan steps, code cells),

Use diffusion within each block for bidirectional refinement and structural consistency.

SSD-LM has empirical parity or improvements vs GPT‑2 on unconstrained and controlled text at similar scale, suggesting the hybrid schedule mitigates some of diffusion’s weaknesses.

Gives you a natural “thinking budget” knob: more diffusion steps on hard code blocks, fewer on simple completions.

Key risks:

Fewer ready‑to‑run open implementations than MDLM; you may need to adapt existing SSD-LM code to modern backbones and add conditioning for large external contexts.

Complexity: you must design block segmentation heuristics (e.g., 64–128 tokens), manage AR vs diffusion schedules, and integrate with your existing agent scaffolding.

How this plugs into your current system
Binary classifier (yes/no on curated context)

Keep this AR (your Qwen3‑0.6B). Diffusion is overkill and slower for 1–2 token outputs.

Reasoning and code generation (1.7B)

Replace or augment the AR generator with:

An MDLM‑style discrete DLM where:

Input: [context tokens; output slots masked/absorbing];

Training: MLM/diffusion loss over output region only;

Inference: 10–30 denoising steps with optional semi‑autoregressive updates.

Or an SSD-LM‑like model:

AR over step labels or code‑block indices;

diffusion inside each block, conditioned on big context and previous blocks.

LoRA adapters

Implement LoRA on attention and MLP layers identical to AR; maintain 22 per‑task adapters and pick K (steps) per task as an additional hyperparameter.

Data reuse

Use your existing prompt–completion pairs; define a mask interval corresponding to completion, keep context fixed, and train diffusion on that. No major corpus refactor is needed.

If you want a strict next step: I’d prototype MDLM at ~0.6B on a narrow code domain (e.g., one language, mid‑length snippets) with prefix conditioning and 10–20 denoising steps, compare to your existing 0.6B AR model on: (1) exact match on unit‑test‑checked tasks; (2) controlled “reasoning pattern” tasks where factual content is fully in context. If MDLM shows better consistency or sample‑efficiency at similar size, it’s worth investing in a 1.7B semi‑autoregressive (SSD-LM‑like) variant tailored to your block‑structured code and planning outputs.