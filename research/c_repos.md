# Build target reference sources

These repos and texts are blueprints for what the agent builds, organized by dependency layer. Each layer depends only on layers below it. The agent learns C from these sources, then builds its own versions of the same capabilities — no external dependencies at runtime.

The system is air-gapped: no networking stack. Every component communicates via the filesystem or shared memory.

---

## Build layer dependencies

```
Layer 4: Self-Hosting ──────────────── C compiler, agent harness, retrieval pipeline
    │
Layer 3: Inference & Training ──────── CUDA kernels, model loader, tokenizer, LoRA, training loop
    │
Layer 2: Text & Code Processing ────── lexer/parser, AST, Markdown parser
    │
Layer 1: Storage & Serialization ───── JSON, KV store, compression
    │
Layer 0: Foundations ───────────────── data structures, allocator, test framework, hashing, concurrency
    │
   libc
```

Each layer's test suite uses the Layer 0 test framework. Each layer's persistent state uses the Layer 1 KV store. The agent validates each layer before moving up.

---

## Layer 0 — Foundations

**Build targets:** data structures library, memory allocator, test framework, hash functions, concurrency primitives.

**Dependencies:** libc only.

These are the first things the agent builds. Everything above depends on them.

### 1. tezc/sc

| Field | Detail |
|-------|--------|
| **Repository** | [tezc/sc](https://github.com/tezc/sc) |
| **Lines of C** | ~8,000–12,000 |
| **License** | BSD-3-Clause |
| **Build** | CMake |

Blueprint for: **data structures library**. ~20 independent modules (array, buffer, hash map, heap, linked list, queue, string, thread, timer), each a standalone `.h/.c` pair with dedicated test file. Each module independently copy-pasteable. Tests use valgrind and sanitizers. The "readable and easy to debug" design philosophy matches the project's coding style. **2.5K stars**, cross-platform.

### 2. qlibc

| Field | Detail |
|-------|--------|
| **Repository** | [wolkykim/qlibc](https://github.com/wolkykim/qlibc) |
| **Lines of C** | ~10,000–15,000 |
| **License** | BSD-2-Clause |
| **Build** | CMake + Make |

Blueprint for: **OOP-style container API patterns**. Tree tables, hash tables, lists, vectors, queues, and stacks with function pointers embedded in the container struct — get/put/free via vtable-like dispatch. Three-level directory structure: `src/containers/`, `src/extensions/`, `src/utilities/`. Doxygen-generated API documentation. Complements tezc/sc with a different design pattern for the same domain.

### 3. mimalloc

| Field | Detail |
|-------|--------|
| **Repository** | [microsoft/mimalloc](https://github.com/microsoft/mimalloc) |
| **Lines of C** | ~10,000–11,000 |
| **License** | MIT |
| **Build** | CMake |

Blueprint for: **memory allocator**. Source files map to allocator concepts: `alloc.c`, `page.c`, `segment.c`, `arena.c`, `os.c`, `heap.c`, `init.c`, `stats.c`, `bitmap.c`. Backed by a published technical report explaining the design. Self-contained — uses only OS memory APIs. v3.2.8 released February 2026. The allocator the agent builds will underpin every layer above.

### 4. Unity Test Framework

| Field | Detail |
|-------|--------|
| **Repository** | [ThrowTheSwitch/Unity](https://github.com/ThrowTheSwitch/Unity) |
| **Lines of C** | ~8,000–10,000 |
| **License** | MIT |
| **Build** | Make + CMake |

Blueprint for: **test framework**. The framework tests itself — a property the agent's test framework must also have. Core: `unity.c`, `unity.h`, `unity_internals.h`. Extras: fixtures, memory tracking. Works on any C compiler including 8-bit embedded toolchains. Part of the Ceedling ecosystem. The agent validates every layer with this, so it's the first thing built and the most critical Layer 0 component.

### 5. xxHash

| Field | Detail |
|-------|--------|
| **Repository** | [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) |
| **Lines of C** | ~10,000–12,000 |
| **License** | BSD-2-Clause (library) |
| **Build** | Make + CMake |

Blueprint for: **hash functions**. Formal algorithm specification in `doc/xxhash_spec.md`. Runtime CPU dispatch in `xxh_x86dispatch.c/h`. XXH3/XXH128 for high-performance hashing. Every data structure that needs hashing, every integrity check, every content-addressable storage operation uses this. The formal spec is a model for how the agent should document its own algorithms.

### 6. Concurrency Kit

| Field | Detail |
|-------|--------|
| **Repository** | [concurrencykit/ck](https://github.com/concurrencykit/ck) |
| **Lines of C** | ~15,000–25,000 |
| **License** | BSD-2-Clause |
| **Build** | configure + Make |

Blueprint for: **concurrency primitives**. Lock-free hash tables, queues, epoch-based reclamation, hazard pointers, barriers. Architecture-specific headers for memory ordering. Man pages in `doc/`. Required for parallel inference (multi-GPU), concurrent file indexing, and pipeline parallelism. Self-contained — C99 and pthreads only.

### Reference texts for Layer 0

| Text | Coverage |
|------|----------|
| K&R, *The C Programming Language* 2nd ed. | Language foundations, standard library, idioms |
| Jens Gustedt, *Modern C* | C11/C17 features, type-generic programming, atomics |
| SEI CERT C Coding Standard | Undefined behavior catalog, defensive coding rules |

### Layer 0 coverage: **complete**. No gaps.

---

## Layer 1 — Storage & Serialization

**Build targets:** JSON parser, key-value store / embedded database, compression library.

**Dependencies:** Layer 0 (data structures, allocator, hashing).

The three-database model (raw, curated, session) and all config file handling live here. Compression is needed for model weight storage and log archival.

### 7. cJSON

| Field | Detail |
|-------|--------|
| **Repository** | [DaveGamble/cJSON](https://github.com/DaveGamble/cJSON) |
| **Lines of C** | ~7,000–9,000 |
| **License** | MIT |
| **Build** | CMake + Make |

Blueprint for: **JSON parser/generator**. Core: `cJSON.c/h` (parser/printer) plus `cJSON_Utils.c/h` (JSON Pointer and Patch). ANSI C89, zero dependencies. Both automatic and manual memory modes. Handles structured LLM I/O, config files, and serialized pipeline state. **12.2K stars**, fuzz-tested.

### 8. IOWOW

| Field | Detail |
|-------|--------|
| **Repository** | [Softmotions/iowow](https://github.com/Softmotions/iowow) |
| **Lines of C** | ~15,000–20,000 |
| **License** | MIT |
| **Build** | CMake |

Blueprint for: **embedded key-value store**. Skip-list based with write-ahead logging. Multi-directory layout: `kv/`, `fs/`, `json/`, `log/`, `platform/`, `utils/`. Clean C11 with `.clang-tidy` enforcement. Replaces SQLite as the storage engine for the three-database model once the agent self-hosts. Production-tested in EJDB2.

### 9. LZ4

| Field | Detail |
|-------|--------|
| **Repository** | [lz4/lz4](https://github.com/lz4/lz4) |
| **Lines of C** | ~15,000–20,000 |
| **License** | BSD-2-Clause |
| **Build** | Make + CMake |

Blueprint for: **fast compression**. Block-level (`lz4.c/h`, `lz4hc.c/h`) and frame-level streaming (`lz4frame.c/h`). Formal specifications for both formats in `doc/`. Optimized for compression/decompression speed over ratio — correct tradeoff for model weight loading and log archival where I/O speed matters more than storage size. **11.5K stars**.

### 10. miniz

| Field | Detail |
|-------|--------|
| **Repository** | [richgel999/miniz](https://github.com/richgel999/miniz) |
| **Lines of C** | ~8,000–10,000 |
| **License** | MIT |
| **Build** | CMake |

Blueprint for: **Deflate/Inflate + ZIP archive support**. Complementary to LZ4: where LZ4 optimizes for speed, miniz provides compatibility with ubiquitous ZIP/gzip formats. Clean module split: `miniz_tdef.c/h` (compress), `miniz_tinfl.c/h` (decompress), `miniz_zip.c/h` (archives). Pure ANSI C.

### Reference texts for Layer 1

| Text | Coverage |
|------|----------|
| Alex Petrov, *Database Internals* | B-trees, LSM-trees, WAL, storage engine design |
| RFC 8259 (JSON) | JSON format specification |
| LZ4 format specs (in-repo `doc/`) | Compression format reference |

### Layer 1 coverage: **complete**. No gaps.

---

## Layer 2 — Text & Code Processing

**Build targets:** source code lexer/parser with AST, Markdown parser.

**Dependencies:** Layer 0 (data structures, allocator), Layer 1 (serialization for AST persistence).

The retrieval pipeline needs to parse source code (AST extraction, symbol tables, dependency graphs) and documentation (Markdown). The interpreter repos are the primary architecture references — their lexer → parser → AST → tree-walker pipeline is exactly the structure the agent builds for code analysis.

### 11. clox (Crafting Interpreters)

| Field | Detail |
|-------|--------|
| **Repository** | [munificent/craftinginterpreters](https://github.com/munificent/craftinginterpreters) |
| **Lines of C** | ~5,000–6,000 |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **lexer/parser/compiler fundamentals**. Every line explained in the accompanying book. 10 modules: scanner, compiler, VM, memory/GC, hash table, object system, debug, values, chunks. The pedagogical commit history makes it ideal training data — the agent learns not just the patterns but the reasoning behind each design choice. Start here. **10.3K stars**.

### 12. Wren

| Field | Detail |
|-------|--------|
| **Repository** | [wren-lang/wren](https://github.com/wren-lang/wren) |
| **Lines of C** | ~15,000 |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **production-quality interpreter architecture**. Same author as clox but production-grade: compiler, VM, value representation (NaN tagging), GC, debug, and utility modules each in separate `.c/.h` pairs. The evolution from clox to Wren shows how to scale pedagogical code to production without losing clarity. Pratt parser, single-pass compilation. **7.6K stars**.

### 13. Gravity

| Field | Detail |
|-------|--------|
| **Repository** | [marcobambini/gravity](https://github.com/marcobambini/gravity) |
| **Lines of C** | ~14,000–20,000 |
| **License** | MIT |
| **Build** | Make + CMake |

Blueprint for: **compiler/runtime module separation**. `src/compiler/` (lexer, parser, codegen, optimizer), `src/runtime/` (VM, GC, hash tables), `src/shared/` (utilities). Zero external dependencies. The three-directory split is a clean architectural pattern for separating analysis from execution — directly applicable to the agent's code analysis pipeline.

### 14. Janet

| Field | Detail |
|-------|--------|
| **Repository** | [janet-lang/janet](https://github.com/janet-lang/janet) |
| **Lines of C** | ~30,000 |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **scaling to 20+ modules**. `src/core/` contains compile.c, vm.c, parse.c, gc.c, io.c, string.c, table.c, fiber.c, peg.c, and more. Generates amalgamated `janet.c` for single-file embedding while maintaining multi-file source organization. At the upper end of the size range, Janet shows how to maintain module discipline at scale. PEG parsing engine is a bonus reference for structured text extraction. **4.1K stars**.

### 15. cmark

| Field | Detail |
|-------|--------|
| **Repository** | [commonmark/cmark](https://github.com/commonmark/cmark) |
| **Lines of C** | ~10,000 |
| **License** | BSD-2-Clause |
| **Build** | CMake |

Blueprint for: **Markdown parser with AST API**. 18+ source files: `blocks.c`, `inlines.c`, `html.c`, `node.c`, `iterator.c`, `buffer.c`, `utf8.c`, `render.c`, `scanners.c`. Full AST manipulation API — not just parse-to-string but parse-to-tree with visitor pattern. Required for documentation indexing. OSS-Fuzz tested. Foundation for GitHub's cmark-gfm.

### Reference texts for Layer 2

| Text | Coverage |
|------|----------|
| Bob Nystrom, *Crafting Interpreters* | Complete lexer → parser → compiler → VM pipeline (companion to repos #11 and #12) |
| cppreference.com (C section) | Standard library reference, language specification details |

### Layer 2 coverage: **complete**. Five repos cover lexer/parser/AST architecture thoroughly. The tokenizer (BPE) is in Layer 3 because it's model-coupled.

---

## Layer 3 — Inference & Training

**Build targets:** CUDA kernel library, GGUF model loader, inference engine, BPE tokenizer, training loop, LoRA adapter support.

**Dependencies:** Layer 0 (data structures, allocator, concurrency), Layer 1 (storage for weights and checkpoints), Layer 2 (tokenizer text processing).

This is the hardest layer. No single repo covers the full scope. The agent assembles its inference and training stack from multiple partial references, plus papers for the parts no repo covers.

### 16. llm.c

| Field | Detail |
|-------|--------|
| **Repository** | [karpathy/llm.c](https://github.com/karpathy/llm.c) |
| **Lines of C** | ~1,000 (CPU reference) |
| **Lines of CUDA** | 22 kernel files in `dev/cuda/` |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **training loop + CUDA kernel library**. Two distinct values. (1) `train_gpt2.c` is ~1,000 lines implementing forward pass, backward pass, and AdamW for GPT-2 — the complete training loop in one readable file. (2) `dev/cuda/` contains 22 self-contained kernel files, each with multiple implementations progressing from naive to optimized: attention (forward/backward), layernorm (forward/backward), matmul (forward/backward/bias), GELU (forward/backward), softmax, cross-entropy, encoder, residual, AdamW, global norm, permute. Each compiles independently and validates against CPU reference. **29K stars**.

### 17. llama2.c

| Field | Detail |
|-------|--------|
| **Repository** | [karpathy/llama2.c](https://github.com/karpathy/llama2.c) |
| **Lines of C** | ~700 |
| **License** | MIT |
| **Build** | gcc (single file) |

Blueprint for: **minimal inference engine + BPE tokenizer**. ~700 lines implementing the complete Llama 2 inference pipeline: model loading, RoPE, multi-head attention, RMSNorm, SiLU, feed-forward, KV cache, sampling. The tokenizer (~400 lines) implements SentencePiece-compatible BPE with UTF-8 byte-level processing. Zero dependencies — compiles with `gcc -O3 -o run run.c -lm`. Below the 5K LOC floor but architecturally essential as the starting point the agent expands into a multi-file inference engine.

### 18. picolm

| Field | Detail |
|-------|--------|
| **Repository** | [RightNow-AI/picolm](https://github.com/RightNow-AI/picolm) |
| **Lines of C** | ~2,500 |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **GGUF-native inference with integrated tokenizer**. Pure C11, dependencies are only libc/libm/libpthread. Multi-file structure: `tokenizer.c`, `model.c`, `tensor.c`, `quant.c`, `sampler.c`, `grammar.c`. Reads vocabulary directly from GGUF metadata — no separate tokenizer file. Supports GGUF v2/v3, multiple quantization formats (Q2_K through Q8_0, F16, F32). Runs 1B parameter models in ~45MB RAM. The ~80KB binary shows what minimal means. Fills the gap between llama2.c (single-file) and llama.cpp (100K+ LOC).

### 19. gguf-tools

| Field | Detail |
|-------|--------|
| **Repository** | [antirez/gguf-tools](https://github.com/antirez/gguf-tools) |
| **Lines of C** | ~2,000–3,000 |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **GGUF format parsing**. Standalone GGUF parser/inspector by the author of Redis. Files: `gguflib.c/h`, `fp16.c/h`, `sds.c/h` (dynamic strings). Model comparison (detecting fine-tunes), weight analysis, submodel extraction. A focused library the agent can learn GGUF internals from without navigating llama.cpp's complexity. Currently read-only — the agent extends this pattern for GGUF writing (adapter export).

### 20. calm

| Field | Detail |
|-------|--------|
| **Repository** | [zeux/calm](https://github.com/zeux/calm) |
| **Lines of C/CUDA** | ~5,000–8,000 (estimated) |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **production CUDA inference with no dependencies**. Supports 40+ model architectures (Llama, Qwen, Mistral, Gemma, Phi3, Mixtral MoE). Implements: attention with RoPE, RMSNorm/LayerNorm, SiLU/GELU, gated FFN, MoE with top-k routing, fp16/fp8/gf4 quantization. C-first design with CUDA and Metal backends. Maximum single-GPU hardware utilization. Shows how the Layer 3 kernels compose into a complete inference pipeline.

### 21. llama3.cuda

| Field | Detail |
|-------|--------|
| **Repository** | [likejazz/llama3.cuda](https://github.com/likejazz/llama3.cuda) |
| **Lines of CUDA** | <900 |
| **License** | MIT |
| **Build** | nvcc |

Blueprint for: **single-file CUDA inference**. Multi-head attention, matrix operations, and UTF-8 tokenizer for Llama 3 in one file. ~2,800 tok/s on RTX 4080 SUPER (85x CPU speedup). The bridge between llama2.c (CPU, single-file) and calm (CUDA, multi-file) — shows the minimum viable CUDA inference in one readable unit.

### Reference texts for Layer 3

| Text | Coverage |
|------|----------|
| NVIDIA, *CUDA C Programming Guide* | Execution model, memory hierarchy, kernel launch, synchronization |
| Kirk & Hwu, *Programming Massively Parallel Processors* | GPU architecture, parallel patterns, optimization strategies |
| Vaswani et al., "Attention Is All You Need" (2017) | Transformer architecture specification |
| Hu et al., "LoRA: Low-Rank Adaptation" (2021) | LoRA theory, rank selection, which layers to adapt |
| Dao et al., "FlashAttention" (2022) + "FlashAttention-2" (2023) | IO-aware attention algorithm, tiling strategy |
| Sennrich et al., "Subword Units" (2016) | BPE tokenization algorithm |

### Layer 3 gaps

| Gap | Severity | Mitigation |
|-----|----------|------------|
| **GGUF writing** | Medium | gguf-tools is read-only. Extend using GGUF format spec from ggml for saving fine-tuned adapters. |
| **Autodiff framework** | Low | llm.c uses manual backpropagation (explicit gradient computation per layer). Manual backprop works for known architectures. Defer unless the agent trains novel architectures. |
| **Quantization-aware training** | Low | calm and picolm support quantized inference. QAT is a separate concern — defer to empirical needs. |

LoRA is not listed as a gap. The core operation (freeze weights, train two low-rank matrices per layer, merge back) is a straightforward application of the matrix multiplication, backpropagation, and weight-loading patterns already covered by llm.c, the transformer papers, and Hu et al. (2021). Given sufficient documentation on C, full training, and fine-tuning, the agent derives LoRA from first principles.

---

## Layer 4 — Self-Hosting

**Build targets:** C compiler (for compiling its own output), agent harness, retrieval pipeline.

**Dependencies:** all layers below.

The agent rewrites itself in C and compiles its own code. The Python harness, retrieval pipeline, and orchestrator are replaced with C equivalents built on Layers 0–3.

### 22. chibicc

| Field | Detail |
|-------|--------|
| **Repository** | [rui314/chibicc](https://github.com/rui314/chibicc) |
| **Lines of C** | ~10,000–12,000 |
| **License** | MIT |
| **Build** | Make |

Blueprint for: **self-hosting C compiler**. Capable of compiling Git, SQLite, libpng, and itself. Pedagogical commit history — every commit teaches a concept. Modules: `tokenize.c`, `preprocess.c`, `parse.c`, `codegen.c`, `type.c`, `unicode.c`, `hashmap.c`. Zero dependencies. Targets x86-64 Linux. Feature-complete educational project. The end goal: the agent compiles its own code with its own compiler.

### 23. cc65

| Field | Detail |
|-------|--------|
| **Repository** | [cc65/cc65](https://github.com/cc65/cc65) |
| **Lines of C** | ~25,000–40,000 (compiler in `src/cc65/`) |
| **License** | zlib |
| **Build** | Make |

Blueprint for: **multi-tool project with shared library**. Compiler (`src/cc65/`), assembler (`src/ca65/`), linker (`src/ld65/`), shared library (`src/common/`). The multi-tool architecture with shared infrastructure is the pattern the agent needs when its toolchain grows beyond a single compiler. Zero external dependencies.

### Reference texts for Layer 4

| Text | Coverage |
|------|----------|
| Nora Sandler, *Writing a C Compiler* | Modern C compiler construction (x86-64 target) |
| Bryant & O'Hallaron, *Computer Systems: A Programmer's Perspective* | Linking, loading, memory layout, process model |

### Layer 4 gaps

| Gap | Severity | Mitigation |
|-----|----------|------------|
| **Agent harness in C** | Expected | Novel — no reference repo. The Python orchestrator is the specification. Technical primitives (file I/O, process management, string handling) are all covered by lower layers. |
| **Retrieval pipeline in C** | Expected | Novel — no reference repo. The N-prompt pipeline with budget tracking and stage sequencing is well-documented in the existing Python codebase. |

Layer 4 gaps are architectural, not technical: the agent harness and retrieval pipeline are novel only in the sense that no C equivalent exists. The Python implementation serves as a complete specification, and every technical primitive is covered by Layers 0–2.

---

## Quick-reference table

| # | Name | Layer | Domain | ~LOC | License | Build | Key blueprint value |
|---|------|-------|--------|------|---------|-------|---------------------|
| 1 | tezc/sc | 0 | Data structures | 8–12K | BSD-3 | CMake | Independent module-per-concept |
| 2 | qlibc | 0 | Data structures | 10–15K | BSD-2 | CMake+Make | OOP-style container API |
| 3 | mimalloc | 0 | Allocator | 10–11K | MIT | CMake | Research-backed allocator design |
| 4 | Unity | 0 | Test framework | 8–10K | MIT | Make+CMake | Self-testing framework |
| 5 | xxHash | 0 | Hashing | 10–12K | BSD-2 | Make+CMake | Formal algorithm specification |
| 6 | Concurrency Kit | 0 | Concurrency | 15–25K | BSD-2 | configure+Make | Lock-free primitives |
| 7 | cJSON | 1 | JSON parser | 7–9K | MIT | CMake+Make | ANSI C89 parser/generator |
| 8 | IOWOW | 1 | KV store | 15–20K | MIT | CMake | WAL-based persistent storage |
| 9 | LZ4 | 1 | Compression | 15–20K | BSD-2 | Make+CMake | Speed-optimized, formal spec |
| 10 | miniz | 1 | Compression | 8–10K | MIT | CMake | Deflate/ZIP compatibility |
| 11 | clox | 2 | Interpreter | 5–6K | MIT | Make | Every line has a book chapter |
| 12 | Wren | 2 | Interpreter | 15K | MIT | Make | Production interpreter architecture |
| 13 | Gravity | 2 | Interpreter | 14–20K | MIT | Make+CMake | Compiler/runtime separation |
| 14 | Janet | 2 | Language/VM | 30K | MIT | Make | 20+ modules at scale |
| 15 | cmark | 2 | Markdown parser | 10K | BSD-2 | CMake | AST-based with visitor pattern |
| 16 | llm.c | 3 | Training | ~1K + kernels | MIT | Make | 22 progressive CUDA kernels |
| 17 | llama2.c | 3 | Inference | ~700 | MIT | gcc | Minimal inference + BPE tokenizer |
| 18 | picolm | 3 | Inference | ~2,500 | MIT | Make | GGUF-native, 45MB for 1B params |
| 19 | gguf-tools | 3 | Model format | ~2–3K | MIT | Make | Standalone GGUF parser (antirez) |
| 20 | calm | 3 | Inference | ~5–8K | MIT | Make | 40+ models, CUDA, no deps |
| 21 | llama3.cuda | 3 | Inference | <900 | MIT | nvcc | Single-file CUDA bridge |
| 22 | chibicc | 4 | C compiler | 10–12K | MIT | Make | Self-hosting, pedagogical commits |
| 23 | cc65 | 4 | Compiler suite | 25–40K | zlib | Make | Multi-tool shared-library arch |

---

## Gap analysis summary

**Fully covered:** Layers 0, 1, 2. Every build target has at least one well-matched blueprint repo plus reference texts.

**Partially covered:** Layers 3, 4.

Layer 3's remaining gaps are medium-to-low severity. Inference is well-covered across four repos (llama2.c → picolm → calm → llama3.cuda), the tokenizer by llama2.c and picolm, model loading by picolm and gguf-tools, training kernels by llm.c, and CUDA kernel patterns by llm.c's `dev/cuda/` library. LoRA requires no dedicated reference — given the training and fine-tuning coverage from llm.c plus Hu et al. (2021), the agent derives it from the documented primitives.

Layer 4 gaps are expected, not problematic: the agent harness and retrieval pipeline are novel by definition (the agent is writing its own replacement), but the Python implementation is the spec and every technical primitive is already covered by lower layers.

### Cross-layer textbook coverage

| Text | Layers |
|------|--------|
| K&R, *The C Programming Language* | 0, 1, 2, 4 |
| SEI CERT C Coding Standard | 0, 1, 2, 4 |
| Gustedt, *Modern C* | 0, 1, 2 |
| Nystrom, *Crafting Interpreters* | 2 |
| Petrov, *Database Internals* | 1 |
| Kirk & Hwu, *Programming Massively Parallel Processors* | 3 |
| NVIDIA, *CUDA C Programming Guide* | 3 |
| Sandler, *Writing a C Compiler* | 4 |
| Bryant & O'Hallaron, *CS:APP* | 0, 4 |
| Vaswani (2017), Hu (2021), Dao (2022/2023), Sennrich (2016) | 3 |

---

## Dropped repos (from original list)

| Repo | Original category | Reason |
|------|-------------------|--------|
| NNG | Networking | Air-gapped — no networking stack needed |
| Kore | Web framework | Air-gapped — no HTTP server needed |
| hiredis | Redis client | Air-gapped — no network services |
| Monocypher | Crypto | Only hashing needed (xxHash covers it) |
| libhydrogen | Crypto | Same as Monocypher |

---

## Source selection criteria

All repos satisfy: permissive license (MIT, BSD, zlib, CC0), self-contained (minimal deps beyond libc), clean multi-file module boundaries, readable style, and standard builds. Layer 3 repos relax the 5K LOC floor (llama2.c at 700, picolm at 2,500, llama3.cuda at 900) because no larger clean C inference engines exist below llama.cpp's 100K+ — the gap is itself informative: it's where the agent does original work.

## How the original list was filtered

The research evaluated **60+ candidate repositories** across all target domains. Common rejection reasons: single-file/header-only design (tidwall's libraries, stb, nanosvg, linenoise, sds, inih, optparse), below 5K LOC (most standalone data structure libraries), above 50K LOC (Duktape, QuickJS), non-permissive license (Mongoose GPLv2, TinyCC LGPL, lwan GPLv2), monolithic file structure (LMDB's 11K-line mdb.c, yyjson's single file), and archival/abandonment (libmdbx archived, cloudwu/pbc archived, Sophia dormant since ~2018).

Language implementations dominate because they naturally produce well-modularized, self-contained, documented codebases in the 5–50K range. Cryptographic libraries achieve clarity because auditability is a security requirement. Compression/hashing libraries stand out for including formal specifications alongside implementation.
