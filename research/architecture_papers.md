# Architecture and training methodology papers

Papers supporting the theoretical foundations, training strategy, and design decisions of the clean room architecture. Companion to `c_cuda_papers.md` (which covers implementation-level algorithms). Organized by topic. Papers marked with **[NEED LINK]** require a download link to be added before air-gapping.

---

## 1. Reasoning-knowledge separation

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| FFN layers as key-value memories | Geva et al., EMNLP 2021 | Defining | **[NEED LINK]** |
| ROME: locating and editing factual associations | Meng, Bau et al., NeurIPS 2022 | Defining | arXiv: 2202.05262 |
| Knowledge Neurons in pretrained transformers | Dai et al., ACL 2022 | Significant | arXiv: 2104.08696 |
| Knowledge capacity scaling laws (2 bits/param) | Allen-Zhu & Li, ICLR 2025 | Defining | **[NEED LINK]** |
| Separable recall vs reasoning circuits | Fartale et al., October 2025 | Significant | **[NEED LINK]** |
| Circuit tracing in Claude 3.5 Haiku | Batson, Gurnee et al. (Anthropic), March 2025 | Significant | **[NEED LINK]** |
| Toy Models of Superposition | Elhage, Olah et al. (Anthropic), 2022 | Defining | arXiv: 2209.10652 |
| Mixture of Parrots (experts ≠ reasoning) | Jelassi et al., ICLR 2025 | Significant | **[NEED LINK]** |
| Grokking: from memorization to generalization | Nanda et al., ICLR 2023 Spotlight | Significant | **[NEED LINK]** |
| RETRO: retrieval-augmented LM (25× fewer params) | Borgeaud et al., ICML 2022 | Defining | arXiv: 2112.04426 |
| InstructRetro: retrieval improves context processing | NVIDIA, 2023 | Significant | **[NEED LINK]** |

## 2. Reasoning-focused training with small data

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| Phi-1 (1.3B matches 10-100× larger) | Gunasekar, Zhang et al., June 2023 | Defining | arXiv: 2306.11644 |
| Phi-1.5 (zero web-crawl, synthetic textbooks) | Li, Bubeck, Eldan et al., September 2023 | Significant | arXiv: 2309.05463 |
| Phi-4 (surpasses teacher GPT-4o on STEM) | Abdin et al., December 2024 | Significant | **[NEED LINK]** |
| TinyStories (28M matches 1.5B) | Eldan & Li, ICLR 2024 | Defining | arXiv: 2305.07759 |
| Rho-1: selective language modeling (3% data) | Lin, Gou et al., NeurIPS 2024 Oral | Defining | arXiv: 2404.07965 |
| Procedural knowledge drives reasoning | Ruis et al., ICLR 2025 | Defining | **[NEED LINK]** |
| Orca 2 (7B beats 70B on reasoning) | Mitra et al., November 2023 | Significant | arXiv: 2311.11045 |
| Distilling Step-by-Step (770M beats 540B PaLM) | Hsieh et al., ACL 2023 Findings | Defining | arXiv: 2305.02301 |
| Logic-RL (5K puzzles → 125% AIME gain) | Xie et al., February 2025 | Defining | **[NEED LINK]** |
| LIMA (1K examples for alignment) | Zhou et al., NeurIPS 2023 | Significant | arXiv: 2305.11206 |
| Demystifying synthetic data (~33% optimal mix) | 2025 | Significant | **[NEED LINK]** |
| DeepSeek-R1 (pure RL, 15.6% → 71% AIME) | January 2025 | Significant | arXiv: 2501.12948 |

## 3. Scaling laws and reasoning compute

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| Chinchilla scaling laws | Hoffmann et al., NeurIPS 2022 | Defining | arXiv: 2203.15556 |
| Emergent abilities of LLMs | Wei et al., TMLR 2022 | Defining | arXiv: 2206.07682 |
| Beyond Chinchilla-Optimal (overtrain for inference) | Sardana & Frankle, ICML 2024 | Defining | arXiv: 2401.00448 |
| Test-time compute beats 14× larger models | Snell et al., ICLR 2025 | Significant | **[NEED LINK]** |
| Observational Scaling Laws | Ruan et al., NeurIPS 2024 Spotlight | Significant | **[NEED LINK]** |
| DS3: joint optimization framework | Ellis-Mohr et al., 2025 | Significant | **[NEED LINK]** |
| Implicit reasoning scaling (0.008 bits/param) | April 2025 | Significant | **[NEED LINK]** |

## 4. In-context learning theory

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| Induction heads as ICL mechanism | Olsson, Elhage, Nanda et al. (Anthropic), 2022 | Defining | arXiv: 2209.11895 |
| Learnability of ICL (PAC bounds) | Wies, Levine, Shashua, NeurIPS 2023 | Defining | **[NEED LINK]** |
| ICL as implicit Bayesian inference | Xie et al., ICLR 2022 | Defining | **[NEED LINK]** |
| ICL task diversity threshold | Raventos et al., NeurIPS 2023 | Significant | **[NEED LINK]** |
| Transformers learn in-context by gradient descent | von Oswald et al., ICML 2023 | Significant | arXiv: 2212.07677 |
| Transformers as algorithms (implicit GD) | Dai et al., ACL 2023 Findings | Significant | **[NEED LINK]** |
| Data properties for ICL (burstiness, Zipf) | Chan et al., NeurIPS 2022 | Significant | **[NEED LINK]** |

## 5. Context window utilization

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| Lost in the Middle | Liu et al., TACL 2024 | Defining | arXiv: 2307.03172 |
| Context length alone hurts (13.9–85% degradation) | Du et al., 2025 | Defining | **[NEED LINK]** |
| NoLiMa (effective context ≤2K for most models) | Modarressi et al., 2025 | Significant | **[NEED LINK]** |
| RULER (effective < 50% of training length) | Hsieh et al., COLM 2024 | Significant | **[NEED LINK]** |
| BABILong (10–20% utilization) | NeurIPS 2024 | Significant | **[NEED LINK]** |
| Distractors hurt reasoning (GSM8K) | Shi et al., ICML 2023 | Significant | **[NEED LINK]** |

## 6. Context compression methods

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| LLMLingua (20× compression) | Jiang et al., EMNLP 2023 | Defining | arXiv: 2310.05736 |
| LLMLingua-2 (BERT-speed, 14×) | Pan et al., ACL 2024 | Significant | arXiv: 2403.12968 |
| LongLLMLingua (question-aware) | Jiang et al., ACL 2024 | Significant | **[NEED LINK]** |
| Gisting (26× compression, zero cost) | Mu et al., NeurIPS 2023 | Significant | **[NEED LINK]** |
| AutoCompressor (40× on Llama-2) | Chevalier et al., EMNLP 2023 | Significant | **[NEED LINK]** |
| ICAE (LoRA encoder, 4×) | Ge et al., ICLR 2024 | Significant | **[NEED LINK]** |
| Activation Beacon (400K tokens, 8× KV reduction) | Zhang et al., ICLR 2025 | Significant | **[NEED LINK]** |
| SnapKV (380× KV compression) | Li et al., NeurIPS 2024 | Significant | **[NEED LINK]** |
| StreamingLLM (4 sink tokens + sliding window) | Xiao et al., ICLR 2024 | Significant | arXiv: 2309.17453 |
| Context distillation | Snell et al., 2022 | Significant | **[NEED LINK]** |
| IN2 training (FILM-7B) | 2024 | Significant | **[NEED LINK]** |
| LongLoRA (4K → 100K context) | Chen et al., ICLR 2024 | Significant | arXiv: 2309.12307 |
| MLA (93.3% KV cache compression) | DeepSeek | Significant | **[NEED LINK]** |

## 7. Code and math transfer to reasoning

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| Code training improves NL reasoning | Aryabumi et al. (Cohere), August 2024 | Defining | **[NEED LINK]** |
| DeepSeekMath (code checkpoint → math) | Shao et al., February 2024 | Significant | arXiv: 2402.03300 |
| Llemma (in-context theorem proving) | Azerbayev et al., ICLR 2024 | Significant | arXiv: 2310.10631 |
| Minerva (arXiv → physics/biology/econ) | Lewkowycz et al., NeurIPS 2022 | Defining | arXiv: 2206.14858 |
| RL generalizes, SFT memorizes | July 2025 | Significant | **[NEED LINK]** |

## 8. Git-derived training data

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| OctoPack / CommitPackFT | Muennighoff et al., ICLR 2024 | Defining | arXiv: 2308.07124 |
| CCT5 (change-aware pretraining) | Lin et al., ESEC/FSE 2023 | Defining | **[NEED LINK]** |
| CommitBART | Liu et al., ACM TOSEM 2024 | Significant | **[NEED LINK]** |
| CoditT5 (edit-plan pretraining) | Zhang et al., ASE 2022 | Significant | **[NEED LINK]** |
| CodeReviewer | Li et al., 2022 (Microsoft) | Significant | arXiv: 2203.09095 |
| Astraios (LoRA best cost-performance) | BigCode, 2024 | Significant | **[NEED LINK]** |
| D-ACT (57–94% drop with temporal split) | SANER 2023 | Defining | **[NEED LINK]** |
| Learning to Represent Edits | Yin, Neubig et al., ICLR 2019 | Significant | arXiv: 1810.13337 |
| CC2Vec (hierarchical change vectors) | Hoang et al., ICSE 2020 | Significant | **[NEED LINK]** |
| CodePlan (temporal + spatial context) | Bairi et al., FSE 2024 (Microsoft) | Significant | **[NEED LINK]** |
| PyDriller | Spadini et al., ESEC/FSE 2018 | Tool | **[NEED LINK]** |

## 9. Hybrid architectures

| Paper | Citation | Label | Link |
|-------|----------|-------|------|
| Mamba (linear scaling SSM) | Gu & Dao, 2024 | Significant | arXiv: 2312.00752 |
| Jamba (Transformer + Mamba + MoE) | AI21 Labs, 2024 | Significant | **[NEED LINK]** |
| NSA: Native Sparse Attention | DeepSeek, ACL 2025 | Significant | **[NEED LINK]** |
| MoBA: Mixture of Block Attention | Moonshot AI, NeurIPS 2025 | Significant | **[NEED LINK]** |
| DuoAttention (retrieval vs streaming heads) | Xiao et al., ICLR 2025 | Significant | **[NEED LINK]** |

---

## Summary

**Total:** ~85 papers across 9 categories.

**Have links:** ~30
**Need links:** ~55

**Priority for initial KB indexing** (papers Jane needs to understand her own architecture):
1. All "Defining" papers in sections 1-5 (reasoning-knowledge separation, small-model training, scaling laws, ICL theory, context utilization)
2. OctoPack/CommitPackFT from section 8 (bootstrapping pipeline)
3. Lost in the Middle + context-length-hurts from section 5 (core thesis evidence)
4. RETRO from section 1 (25× parameter reduction via retrieval)

Combined with the ~45 papers in `c_cuda_papers.md`, the total reference library is **~130 papers**.
