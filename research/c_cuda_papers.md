# Foundational papers for building an LLM system from scratch in C/CUDA

This reference compiles every paper you need to implement a complete LLM training and inference stack without PyTorch or external ML libraries. Each entry carries one of two labels: **Defining reference (must-read)** means the paper introduces the core idea you'll implement; **Significant follow-up** means you should read it only when implementing that specific feature. Where a textbook beats a paper, the textbook is named instead.

### Dual purpose: content and form

These papers serve two roles in the initial knowledge base. First, their **technical content** — the algorithms, math, and implementation details needed for Layers 3-4. Second, their **form** — they are exemplars of proper scientific writing. The Janes write structured reports (problem statement, methodology, results, discussion, limitations), review each other's reports, and periodically replicate each other's work. To do this well, they need to have read real papers.

The following papers are particularly strong exemplars of scientific methodology and should be prioritized for initial KB indexing (not just pretraining):

| Paper | Why it's a good exemplar |
|-------|--------------------------|
| Vaswani et al. (2017) | Clean problem → architecture → ablations → results structure |
| Hu et al. (2021), LoRA | Clear methodology, honest limitations, reproducible from description |
| Dao et al. (2022), FlashAttention | Rigorous IO-complexity analysis backing an engineering contribution |
| Sennrich et al. (2016), BPE | Algorithm precisely defined, reproducible by description alone |
| Micikevicius et al. (2018), Mixed precision | Practical engineering recipe presented with academic rigor |
| Kwon et al. (2023), PagedAttention | Systems paper with clear evaluation methodology and baselines |

---

## 1. Transformer architecture and attention

**The original Transformer.** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin. "Attention Is All You Need." *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, pp. 5998–6008. arXiv: **1706.03762**. — **Defining reference (must-read).** This single paper defines self-attention, multi-head attention, sinusoidal positional encoding, the encoder-decoder structure, and the learning rate warmup schedule that became the default for Transformer training. Everything downstream depends on it.

**Rotary Positional Embeddings (RoPE).** Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. "RoFormer: Enhanced Transformer with Rotary Position Embedding." arXiv: **2104.09864**, 2021; later published in *Neurocomputing*, Vol. 568, 2024. — **Defining reference (must-read).** RoPE is now the dominant positional encoding in open-weight LLMs (LLaMA, Mistral, Qwen, etc.). You will implement this directly in your attention kernel.

**Multi-Query Attention (MQA).** Noam Shazeer. "Fast Transformer Decoding: One Write-Head is All You Need." arXiv: **1911.02150**, 2019. — **Significant follow-up (read if implementing this feature).** Introduces sharing a single key-value head across all query heads to shrink the KV cache and accelerate decoding. This paper also serves as the earliest explicit formalization of KV caching as an optimization target.

**Grouped-Query Attention (GQA).** Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai. "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." *Proceedings of EMNLP 2023*, pp. 4895–4901. arXiv: **2305.13245**. — **Significant follow-up (read if implementing this feature).** GQA generalizes MQA by grouping query heads to share key-value heads — the scheme used in LLaMA 2/3, Mistral, and most modern open models. Read alongside Shazeer (2019).

### Mixture of Experts (MoE)

**Original MoE formulation.** Robert A. Jacobs, Michael I. Jordan, Steven J. Nowlan, Geoffrey E. Hinton. "Adaptive Mixtures of Local Experts." *Neural Computation*, Vol. 3, No. 1, pp. 79–87, 1991. — **Significant follow-up.** The foundational theoretical paper. Worth reading for conceptual grounding, but modern MoE implementations diverge significantly.

**Sparsely-Gated MoE for deep networks.** Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc V. Le, Geoffrey E. Hinton, Jeff Dean. "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer." *ICLR 2017*. arXiv: **1701.06538**. — **Defining reference (must-read).** Introduces top-k gating with noisy routing at scale. This is the paper that made MoE practical for large Transformers.

**Switch Transformer.** William Fedus, Barret Zoph, Noam Shazeer. "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity." *Journal of Machine Learning Research*, Vol. 23, No. 120, pp. 1–39, 2022. arXiv: **2101.03961**. — **Defining reference (must-read).** Simplifies routing to top-1 expert selection and introduces the auxiliary load-balancing loss. The practical blueprint for MoE in LLMs.

**GShard.** Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, Zhifeng Chen. "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding." arXiv: **2006.16668**, 2020; presented at *ICLR 2021*. — **Significant follow-up (read if implementing distributed MoE).** Covers expert parallelism and sharding strategies across devices.

**ST-MoE.** Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. "ST-MoE: Designing Stable and Transferable Sparse Expert Models." arXiv: **2202.08906**, 2022. — **Significant follow-up (read if tuning MoE stability).** Consolidates practical lessons on router z-loss, capacity factors, and training stability for sparse expert models.

---

## 2. Normalization and activations

**Layer Normalization.** Jimmy Lei Ba, Jamie Ryan Kiros, Geoffrey E. Hinton. "Layer Normalization." arXiv: **1607.06450**, 2016. — **Defining reference (must-read).** The original formulation. You will write a CUDA kernel for this.

**RMSNorm.** Biao Zhang, Rico Sennrich. "Root Mean Square Layer Normalization." *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, pp. 12360–12371. arXiv: **1910.07467**. — **Defining reference (must-read).** Drops the mean-centering step from LayerNorm, retaining only the root-mean-square scaling. Used in LLaMA, Mistral, and most modern open LLMs. Simpler kernel, slightly faster.

**GELU.** Dan Hendrycks, Kevin Gimpel. "Gaussian Error Linear Units (GELUs)." arXiv: **1606.08415**, 2016. — **Defining reference (must-read).** The default activation in GPT-2, GPT-3, and BERT-family models. The paper gives both the exact CDF formulation and the tanh approximation you'll implement.

**SiLU / Swish.** Two independent discoveries of the same function *f(x) = x · σ(x)*:

- Stefan Elfwing, Eiji Uchibe, Kenji Doya. "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning." *Neural Networks*, Vol. 107, pp. 3–11, 2018. arXiv: **1702.03118**. — **Significant follow-up.** First publication of SiLU (February 2017).

- Prajit Ramachandran, Barret Zoph, Quoc V. Le. "Searching for Activation Functions." arXiv: **1710.05941**, 2017. — **Defining reference (must-read).** Independently discovered the same function via automated search, naming it "Swish." This paper is more widely cited and provides the broader analysis. SiLU/Swish is the activation used in LLaMA-family models (in the SwiGLU FFN block).

---

## 3. Training algorithms

**Backpropagation.** David E. Rumelhart, Geoffrey E. Hinton, Ronald J. Williams. "Learning representations by back-propagating errors." *Nature*, Vol. 323, No. 6088, pp. 533–536, 1986. — **Defining reference (must-read).** The canonical citation. For implementation details and the chain-rule mechanics you'll code in C, supplement with: Ian Goodfellow, Yoshua Bengio, Aaron Courville, *Deep Learning*, MIT Press, 2016, Chapters 6–8.

**Adam.** Diederik P. Kingma, Jimmy Ba. "Adam: A Method for Stochastic Optimization." *3rd International Conference on Learning Representations (ICLR 2015)*. arXiv: **1412.6980**. — **Defining reference (must-read).** You will implement Adam's first- and second-moment exponential moving averages and bias correction directly.

**AdamW (decoupled weight decay).** Ilya Loshchilov, Frank Hutter. "Decoupled Weight Decay Regularization." *7th International Conference on Learning Representations (ICLR 2019)*. arXiv: **1711.05101**. — **Defining reference (must-read).** Shows that L2 regularization and weight decay are *not* equivalent in Adam, and that decoupling weight decay from the gradient update is critical. AdamW is the standard optimizer for LLM pre-training.

**Cosine annealing / warm restarts.** Ilya Loshchilov, Frank Hutter. "SGDR: Stochastic Gradient Descent with Warm Restarts." *5th International Conference on Learning Representations (ICLR 2017)*. arXiv: **1608.03983**. — **Defining reference (must-read).** Introduces the cosine annealing schedule. Modern LLM training typically uses a cosine decay (without restarts) derived from this paper, combined with linear warmup.

**Learning rate warmup.** There is no single originating paper. The technique evolved across several works:
- The **Transformer paper** (Vaswani et al., 2017, cited above) popularized linear warmup followed by inverse-square-root decay.
- Priya Goyal, Piotr Dollár, Ross Girshick, Pieter Noordhuis, Lukasz Wesolowski, Aapo Kyrola, Andrew Tulloch, Yangqing Jia, Kaiming He. "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour." arXiv: **1706.02677**, 2017. — **Significant follow-up.** This is the canonical reference for linear warmup as a technique for stabilizing large-batch training. Read if you want the theoretical justification; otherwise the Transformer paper's description suffices.

**Mixed precision training.** Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, Hao Wu. "Mixed Precision Training." *6th International Conference on Learning Representations (ICLR 2018)*. arXiv: **1710.03740**. — **Defining reference (must-read).** Describes the complete fp16 training recipe: loss scaling, maintaining an fp32 master copy of weights, and which operations must stay in full precision. Essential for your CUDA implementation.

**Gradient clipping.** Razvan Pascanu, Tomas Mikolov, Yoshua Bengio. "On the difficulty of training recurrent neural networks." *Proceedings of the 30th International Conference on Machine Learning (ICML 2013)*, PMLR 28(3):1310–1318. arXiv: **1211.5063**. — **Defining reference (must-read).** Formally analyzes the exploding gradient problem and proposes gradient norm clipping as the solution. The specific "clip by global norm" algorithm described here is what you'll implement.

**Gradient accumulation.** No foundational paper exists. This is a standard engineering technique — accumulating gradients over multiple micro-batches before performing a weight update — that follows directly from the linearity of gradients. **Textbook reference:** Goodfellow, Bengio, Courville, *Deep Learning*, MIT Press, 2016. In practice, framework documentation (PyTorch, JAX) and Andrej Karpathy's `llm.c` codebase are better references than any paper.

---

## 4. Parameter-efficient fine-tuning

**LoRA.** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen. "LoRA: Low-Rank Adaptation of Large Language Models." *10th International Conference on Learning Representations (ICLR 2022)*. arXiv: **2106.09685**. — **Defining reference (must-read).** Injects trainable low-rank matrices alongside frozen pre-trained weights. You'll implement the A and B decomposition matrices and their forward/backward passes.

**QLoRA.** Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer. "QLoRA: Efficient Finetuning of Quantized LLMs." *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*, Oral. arXiv: **2305.14314**. — **Defining reference (must-read).** Introduces 4-bit NormalFloat quantization, double quantization, and paged optimizers to enable LoRA fine-tuning of 65B-parameter models on a single 48GB GPU.

**AdaLoRA (adaptive rank).** Qingru Zhang, Minshuo Chen, Alexander Bukharin, Nikos Karampatziakis, Pengcheng He, Yu Cheng, Weizhu Chen, Tuo Zhao. "AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning." *11th International Conference on Learning Representations (ICLR 2023)*. arXiv: **2303.10512**. — **Significant follow-up (read if implementing adaptive rank selection).** Allocates different ranks to different weight matrices based on importance scores during training.

**LoRAHub (adapter merging).** Chengsong Huang, Qian Liu, Bill Yuchen Lin, Tianyu Pang, Chao Du, Min Lin. "LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition." *Conference on Language Modeling (COLM 2024)*. arXiv: **2307.13269**. — **Significant follow-up (read if implementing LoRA merging).** Proposes gradient-free methods for composing multiple LoRA modules at inference time.

---

## 5. Tokenization

**Byte Pair Encoding (original, data compression).** Philip Gage. "A New Algorithm for Data Compression." *The C Users Journal*, Vol. 12, No. 2, pp. 23–38, February 1994. — **Significant follow-up.** The original BPE algorithm for compression. Useful for historical context; the NLP adaptation below is the one you'll implement.

**BPE for NLP.** Rico Sennrich, Barry Haddow, Alexandra Birch. "Neural Machine Translation of Rare Words with Subword Units." *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL 2016)*, Vol. 1, pp. 1715–1725. arXiv: **1508.07909**. — **Defining reference (must-read).** Adapts BPE to subword tokenization for NMT. This is the version you'll implement — iterative merge operations on a training corpus to build a vocabulary.

**Byte-level BPE (GPT-2).** Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. "Language Models are Unsupervised Multitask Learners." OpenAI Technical Report, 2019. URL: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf — **Defining reference (must-read).** Section 2.2 introduces byte-level BPE, which operates on UTF-8 bytes rather than Unicode characters, eliminating the need for an unknown token. This is the tokenization scheme used in GPT-2, GPT-3, and many subsequent models.

**SentencePiece.** Taku Kudo, John Richardson. "SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing." *Proceedings of EMNLP 2018: System Demonstrations*, pp. 66–71. arXiv: **1808.06226**. — **Significant follow-up (read if implementing SentencePiece compatibility).** A language-independent tokenization toolkit that treats input as raw Unicode, removing the need for pre-tokenization. Used by LLaMA, T5, and many multilingual models.

**Unigram language model tokenization.** Taku Kudo. "Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates." *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL 2018)*, Vol. 1, pp. 66–75. arXiv: **1804.10959**. — **Significant follow-up (read if implementing unigram tokenization).** Proposes the unigram language model approach to subword segmentation, which is the algorithm underlying SentencePiece's default mode. Conceptually different from BPE — it starts with a large vocabulary and prunes iteratively.

---

## 6. Quantization

**GPTQ.** Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh. "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." *11th International Conference on Learning Representations (ICLR 2023)*. arXiv: **2210.17323**. — **Defining reference (must-read).** One-shot weight quantization using approximate second-order information (based on the OBS framework). Quantizes GPT-scale models to 3–4 bits with minimal accuracy loss. The method you'll likely implement first for post-training quantization.

**AWQ.** Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, Song Han. "AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration." *Proceedings of MLSys 2024*. Best Paper Award. arXiv: **2306.00978**. — **Defining reference (must-read).** Protects salient weight channels (identified via activation magnitudes) by per-channel scaling before quantization. Simpler than GPTQ and often more robust.

**QuIP.** Jerry Chee, Yaohui Cai, Volodymyr Kuleshov, Christopher M. De Sa. "QuIP: 2-Bit Quantization of Large Language Models With Guarantees." *Advances in Neural Information Processing Systems 36 (NeurIPS 2023)*, Spotlight. arXiv: **2307.13304**. — **Significant follow-up (read if implementing 2-bit quantization).** Uses incoherence processing (random orthogonal transformations) to make weights more quantization-friendly, then applies adaptive rounding.

**QuIP#.** Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa. "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks." *41st International Conference on Machine Learning (ICML 2024)*. arXiv: **2402.04396**. — **Significant follow-up.** Extends QuIP with computationally cheaper Hadamard transforms and vector quantization via lattice codebooks for state-of-the-art 2-bit results.

**SqueezeLLM.** Sehoon Kim, Coleman Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W. Mahoney, Kurt Keutzer. "SqueezeLLM: Dense-and-Sparse Quantization." *41st International Conference on Machine Learning (ICML 2024)*. arXiv: **2306.07629**. — **Significant follow-up.** Combines dense-only quantization with a sparse representation for sensitive outlier weights.

**GGML/GGUF k-bit quantization.** No academic paper exists. The quantization schemes (Q4_0, Q4_K_M, Q5_K_M, Q8_0, etc.) used in **llama.cpp** were developed by Georgi Gerganov and Iwan Kawrakow as open-source engineering work. The k-quant formats were introduced in llama.cpp PR #1684 by Kawrakow. **References:** The llama.cpp repository (https://github.com/ggerganov/llama.cpp) and the GGUF specification (https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) are the only authoritative documentation. Read the source code directly — it is well-commented and serves as the de facto specification.

**Quantization-Aware Training for LLMs (LLM-QAT).** Zechun Liu, Barlas Oguz, Changsheng Zhao, Ernie Chang, Pierre Stock, Yashar Mehdad, Yangyang Shi, Raghuraman Krishnamoorthi, Vikas Chandra. "LLM-QAT: Data-Free Quantization Aware Training for Large Language Models." *Findings of ACL 2024*. arXiv: **2305.17888**. — **Significant follow-up (read if implementing QAT).** Uses data generated by the pre-trained model itself to perform quantization-aware training, avoiding the need for the original training data.

---

## 7. GPU kernel optimization

**FlashAttention.** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." *Advances in Neural Information Processing Systems 35 (NeurIPS 2022)*. arXiv: **2205.14135**. — **Defining reference (must-read).** The single most important paper for your CUDA attention kernel. Introduces tiling the attention computation to keep all intermediate results in SRAM, reducing memory IO from O(N²) to O(N) while computing *exact* attention. You will implement the forward and backward pass algorithms described here.

**FlashAttention-2.** Tri Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." *12th International Conference on Learning Representations (ICLR 2024)*. arXiv: **2307.08691**. — **Defining reference (must-read).** Restructures the inner loops for better GPU occupancy — swaps the loop order, reduces non-matmul FLOPs, and partitions work across warps and thread blocks more efficiently. Achieves **50–73%** of theoretical peak FLOPs on A100. You should implement FlashAttention-2's algorithm rather than v1.

**FlashAttention-3.** Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision." *Advances in Neural Information Processing Systems 38 (NeurIPS 2024)*, Spotlight. arXiv: **2407.08608**. — **Significant follow-up (read if targeting Hopper GPUs).** Exploits Hopper-specific features: warp-specialized asynchronous GEMM-softmax pipelining via the Tensor Memory Accelerator (TMA), and FP8 attention with incoherence processing for accuracy. Only relevant if you're writing kernels for H100/H200.

**Memory-efficient attention.** Markus N. Rabe, Charles Staats. "Self-attention Does Not Need O(n²) Memory." arXiv: **2112.05682**, 2021. — **Significant follow-up.** Provides the theoretical foundation proving that exact attention can be computed in O(1) memory per query (excluding the output), using only numerically stable online softmax. FlashAttention builds on this insight. Useful for understanding *why* the tiling trick works.

**GPU GEMM tiling.** Vasily Volkov, James W. Demmel. "Benchmarking GPUs to Tune Dense Linear Algebra." *SC '08: Proceedings of the 2008 ACM/IEEE Conference on Supercomputing*, pp. 1–11. IEEE Press. DOI: 10.1109/SC.2008.5214359. — **Defining reference (must-read).** Won the SC08 Best Student Paper Award and the SC19 Test of Time Award. Establishes the core principles for tiling dense matrix operations on GPUs — treating the GPU as a multithreaded multicore vector processor and using register-level blocking. Their GEMM ran **60% faster** than NVIDIA's CUBLAS at the time. This is the foundational reference for understanding how to write your own GEMM kernels. For the NVIDIA CUTLASS library (CUDA Templates for Linear Algebra Subroutines), no academic paper exists — use the CUTLASS GitHub repository documentation directly.

---

## 8. Inference optimization

**KV caching.** No single paper introduced KV caching — it is an engineering optimization implicit in autoregressive Transformer decoding. The original Transformer (Vaswani et al., 2017) defines the key-value mechanism, and **Shazeer (2019)**, "Fast Transformer Decoding: One Write-Head is All You Need" (arXiv: **1911.02150**), is the first paper to explicitly optimize the KV cache. For implementation, you will cache the K and V tensors from all previous time steps and only compute the new token's Q, K, V at each step. This is straightforward to implement from first principles once you understand the attention mechanism.

**PagedAttention / vLLM.** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. "Efficient Memory Management for Large Language Model Serving with PagedAttention." *Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP 2023)*, pp. 611–626. arXiv: **2309.06180**. — **Defining reference (must-read).** Applies virtual memory / paging concepts to KV cache management, eliminating fragmentation and enabling flexible memory sharing across requests. Achieved **2–4×** throughput improvement over state-of-the-art serving systems.

**Speculative decoding** was independently proposed by two groups:

- Yaniv Leviathan, Matan Kalman, Yossi Matias. "Fast Inference from Transformers via Speculative Decoding." *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202:19274–19286. arXiv: **2211.17192**. — **Defining reference (must-read).** Proposes using a small "draft" model to generate candidate tokens, then verifying them in parallel with the large model. Provably maintains the large model's exact output distribution.

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. "Accelerating Large Language Model Decoding with Speculative Sampling." arXiv: **2302.01318**, 2023. — **Significant follow-up.** DeepMind's independent derivation of the same idea with a slightly different sampling correction scheme. Reading both gives complementary perspectives.

**Continuous batching / Orca.** Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, Byung-Gon Chun. "Orca: A Distributed Serving System for Transformer-Based Generative Models." *16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 2022)*, pp. 521–538. — **Defining reference (must-read).** Introduces iteration-level scheduling (continuous batching), where new requests can join a running batch at each decoding step rather than waiting for the entire batch to complete. This is how every production LLM serving system works today.

---

## 9. Foundational math

**Softmax numerical stability and the log-sum-exp trick.** Both are **standard numerical analysis techniques**, not attributable to a single paper. The "safe softmax" (subtracting the max before exponentiating) and the log-sum-exp identity *log Σ exp(xᵢ) = c + log Σ exp(xᵢ − c)* where *c = max(xᵢ)* predate deep learning entirely. For the most rigorous formal treatment: Pierre Blanchard, Desmond J. Higham, Nicholas J. Higham. "Accurately Computing the Log-Sum-Exp and Softmax Functions." *IMA Journal of Numerical Analysis*, Vol. 41, No. 4, pp. 2311–2330, 2021.

**Recommended textbooks** for both topics:
- Ian Goodfellow, Yoshua Bengio, Aaron Courville, *Deep Learning*, MIT Press, 2016, Chapter 4 (Numerical Computation).
- Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition, SIAM, 2002 — the authoritative reference on numerical stability in scientific computing.

**Xavier / Glorot initialization.** Xavier Glorot, Yoshua Bengio. "Understanding the Difficulty of Training Deep Feedforward Neural Networks." *Proceedings of the 13th International Conference on Artificial Intelligence and Statistics (AISTATS 2010)*, PMLR 9:249–256. — **Defining reference (must-read).** Derives the variance condition for weight initialization that preserves signal magnitude through linear layers with symmetric activations. You'll implement this as the default for linear layers.

**Kaiming / He initialization.** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification." *2015 IEEE International Conference on Computer Vision (ICCV 2015)*, pp. 1026–1034. arXiv: **1502.01852**. — **Defining reference (must-read).** Extends Glorot initialization to account for the asymmetry of ReLU (and PReLU), deriving the variance scaling factor of **2/n** that became standard for networks with ReLU-family activations.

---

## Conclusion

The list above contains **~45 distinct references** spanning nine categories. A handful of patterns emerge that can guide your reading order. Start with the six papers that define the core training loop: Vaswani et al. (2017) for the architecture, Rumelhart et al. (1986) plus Goodfellow's textbook for backprop mechanics, Kingma & Ba (2015) and Loshchilov & Hutter (2019) for AdamW, and Micikevicius et al. (2018) for mixed precision. Then move to the kernel layer: Volkov & Demmel (2008) for GEMM tiling and Dao et al. (2022/2023) for FlashAttention. Everything else — MoE routing, LoRA, quantization, speculative decoding — layers on top once the core loop runs.

Three items have no paper and are better learned from code or textbooks: **gradient accumulation** (textbook technique), **KV caching** (implicit in autoregressive decoding), and **GGML/GGUF quantization** (open-source engineering with no published paper). For numerical stability primitives (softmax, log-sum-exp), Higham's *Accuracy and Stability of Numerical Algorithms* (2nd ed., SIAM, 2002) is the gold-standard textbook.