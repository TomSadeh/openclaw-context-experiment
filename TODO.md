# TODO

## KB Population — C and Python Reference Materials

Populate the knowledge base with all reference materials from both languages so
Jane has full offline access for coding, self-maintenance, and fine-tuning data.

### C References — Current State

Already downloaded (in `knowledge_base/c_references/`):

| Source | Format | Indexed | Notes |
|--------|--------|---------|-------|
| K&R 2nd ed (`knr2/`) | Text | Yes | Cleaned text, 8ch+3app+172sec |
| CERT C (`cert_c/`) | Markdown | Yes | 15 categories+119 rules |
| Crafting Interpreters (`crafting_interpreters/`) | HTML | Yes | 17ch+213sec (C chapters only) |
| cppreference (`cppreference/`) | HTML | Yes | 626 pages |
| Beej's C Guide (`beej_c/`) | PDF | No | Needs PDF parser |
| Beej's C Guide (`beej_c_html/src/`) | Markdown | No | Source repo, bypasses PDF |
| Beej's Network Guide (`beej_network/`) | PDF | No | Needs PDF parser |
| Beej's Network Guide (`beej_network_html/src/`) | Markdown | No | Source repo, bypasses PDF |
| Modern C (`modern_c/`) | PDF | No | Needs PDF parser |
| Modern C (`modern_c_source/`) | LaTeX | No | Source repo (CC-licensed), bypasses PDF |
| OSTEP (`ostep/`) | PDF (58 files) | No | Needs PDF parser |
| musl libc (`musl/`) | C source (16 dirs) | No | Needs C file indexing pass |
| C Pointers Tutorial (`c_pointers_tutorial/`) | Markdown | No | Ted Jensen, public domain |
| A Compiler Writing Journey (`acwj/`) | Markdown + C source | No | 62 steps building a C compiler in C |

### C References — To Acquire

| Source | Priority | Method | Notes |
|--------|----------|--------|-------|
| Expert C Programming (van der Linden) | P1 | Legally obtained PDF/ePub | Deep C, linking, declarations |
| C Interfaces and Implementations (Hanson) | P1 | Legally obtained PDF | ADT patterns, the closest to what Jane builds |
| 21st Century C (Klemens) | P2 | Legally obtained PDF | Modern C tooling and idioms |
| The C Puzzle Book (Feuer) | P2 | Legally obtained PDF | Edge cases, tricky semantics |
| POSIX/SUS specification | P2 | Open HTML from opengroup.org | System call reference |

### Python References — Current State

Downloaded to `knowledge_base/python_references/`. Not yet indexed.
See `sources_manifest.md` for full inventory (~450MB total).

| Source | Path | Size | Status | Priority |
|--------|------|------|--------|----------|
| Selected PEPs (13) | `peps/` | 13 files | Downloaded | P0 |
| Official Python 3.13 docs | `official_docs/python-3.13-docs-html/` | 73MB | Downloaded | P0 |
| Cosmic Python | `books/cosmic_python/` | 21MB | Downloaded | P0 |
| pytest docs | `third_party_snapshots/pytest_docs/` | — | Downloaded | P0 |
| mypy docs | `third_party_snapshots/mypy_docs/` | 28MB | Downloaded | P0 |
| Python Packaging Guide | `third_party_snapshots/packaging_guide/` | 2MB | Downloaded | P0 |
| Clean Architectures in Python | `books/` | — | Not yet acquired | P0 |
| CPython 3.13.3 source | `cpython_source/cpython/` | 146MB | Downloaded | P1 |
| Pydantic docs | `third_party_snapshots/pydantic_docs/` | 15MB | Downloaded | P1 |
| Hypothesis docs | `third_party_snapshots/hypothesis_docs/` | 25MB | Downloaded | P1 |
| Ruff docs | `third_party_snapshots/ruff_docs/` | 16MB | Downloaded (sparse) | P1 |
| Python typing docs | `third_party_snapshots/python_typing/` | 5MB | Downloaded | P1 |
| Pyright docs | `third_party_snapshots/pyright_docs/` | 45MB | Downloaded | P1 |
| Scientific Python Dev Guide | — | — | Failed (Windows path) | P1 |
| FastAPI docs | `third_party_snapshots/fastapi_docs/` | 55MB | Downloaded | P2 |
| Click docs | `third_party_snapshots/click_docs/` | 2MB | Downloaded | P2 |
| Hatch docs | `third_party_snapshots/hatch_docs/` | 14MB | Downloaded | P2 |
| Celery docs | `third_party_snapshots/celery_docs/` | 9MB | Downloaded | P2 |
| Obey the Testing Goat | `books/testing_goat/` | 10MB | Downloaded | P2 |
| Hitchhiker's Guide | `books/hitchhikers_guide/` | 10MB | Downloaded | P2 |
| SQLAlchemy docs | — | — | Not yet acquired | P2 |

### KB Pipeline Prerequisites

The full KB pipeline has three stages. Retrieval requires **all three** — sections
without curated items are silently excluded by the retrieval pipeline
(`kb_stage.py:_select_kb_items` skips sections with no items).

```
cra index-kb         →  sections + metadata (deterministic)
item_extractor       →  items within sections (deterministic, code/prose segmentation)
item_curator         →  labels + type confirmation (Gemini 2.5 Flash, requires API key)
```

| Task | Status | Notes |
|------|--------|-------|
| CLI command for curation pipeline | Not started | `curate_source()` exists as Python API but no `cra curate-kb` command |
| Replace Gemini with local model | Not started | `item_curator.py` uses Gemini API — won't work air-gapped. Needs local classifier alternative |
| PDF parser integration (`opendataloader-pdf`) | Not started | Blocks: Beej C, Beej Net, Modern C, OSTEP, Clean Arch Python PDF |
| musl C source indexing | Not started | C parser exists, needs indexing pass over musl tree |
| HTML parser for Python docs | Done | Same parser used for Crafting Interpreters + cppreference |
| Markdown parser for PEPs | Done | Same parser used for CERT C |
| MkDocs/Sphinx source parsing | Not started | Many Python sources use these; decide: build HTML first or parse source directly |
| Python source support in `index-kb` | Not started | `index-kb` defaults to `c_references/`; needs `--kb-path` awareness for `python_references/` |
| `SOURCE_REGISTRY` entries for Python | Not started | Only C sources registered; Python sources need registry entries + parsers |

### Currently Curated (items populated, retrieval-ready)

Only sources that have been through all three stages are usable by the retrieval
pipeline. Check with `kb_access.get_items_for_section()` — returns empty for
uncurated sections.

| Source | Indexed | Items extracted | Items curated |
|--------|---------|-----------------|---------------|
| K&R 2nd ed | Yes | Yes | Yes (Gemini) |
| CERT C | Yes | ? | ? |
| Crafting Interpreters | Yes | ? | ? |
| cppreference | Yes | ? | ? |
| Everything else | No | No | No |

---

# Pre-Phase 4 — Pipeline Reliability + Codebase Readiness

Two gates before Phase 4 (self-improvement loop) begins:
1. **Jane completes the pipeline fully and reliably** — scaffold, retrieval, execute
   all work end-to-end. She doesn't need to write *good* code yet, just finish.
2. **Codebase is clean enough to build Phase 4 on top of** — code review + docs review.

## Pipeline Reliability

| Task | Status | Notes |
|------|--------|-------|
| Type-need decomposition | In progress (other agent) | Binary classifier judgments, see `planning/type-need-decomposition.md` |
| Progress prints (B10) | Done | `_Progress` class in `runner.py`, stderr, timing at all stage boundaries |
| Repetition loop fixes (B4, B9) | Done | Dedup + step caps + per-stage `max_tokens` + primitive exclusion |
| Paper architecture redesign (B1, B2) | Not started | Write sections at pipeline stage with right context, not post-hoc |
| Scaffold file consolidation (B3) | Not started | Enforce plan's `affected_files` or flag mismatch; may need training data |
| Deterministic reproduction investigation (B8) | Not started | Verify Ollama temperature is applied; log actual params sent |
| L0-010 re-run | Not started | Re-run after type-need decomposition lands |
| Remaining 46 L0 tasks | Not started | Blocked on scaffold reliability; run sequentially, log everything |

## Code Review

Full review of `src/clean_room_agent/`. Not just correctness — this is the
foundation Phase 4 builds on. Clean it before building on it.

| Task | Status | Notes |
|------|--------|-------|
| Transparency and fail-fast audit | Not started | See detailed audit scope below |
| File size reduction | Not started | Split oversized modules, extract shared logic |
| Deduplication | Not started | Identify repeated patterns across modules, consolidate |
| Performance review | Not started | Unnecessary allocations, redundant DB queries, slow paths |
| Simplification | Not started | Remove dead code, collapse unnecessary abstractions, flatten indirection |
| Generative compiler research integration | Not started | Lessons from TACO/Halide/SPIRAL family; pending deep research results |

## Docs Review

Every planning and design doc reviewed, edited, or archived. The docs guided
Phase 1-3 development — some are stale, some overlap, some are superseded.
Phase 4 planning needs a clean foundation, not archaeology.

| Task | Status | Notes |
|------|--------|-------|
| `planning/` audit | Not started | Which docs are current vs stale? Merge overlapping topic files |
| `protocols/` audit | Not started | Design records, audits, enforcement — which still apply? |
| `research/` audit | Not started | Archive completed research, flag anything still referenced |
| Stale doc archival | Not started | Move superseded docs to `archive/` with a note on what replaced them |
| Cross-reference check | Not started | Ensure remaining docs don't reference archived/deleted content |

---

# Phase 3 TODO — Wet Benchmark Findings

Bugs and design issues found during L0-010 wet benchmarks (2026-03-06).
Two runs: `20260306_181633` and `20260306_221000` (proto-jane, qwen3.5:2b raw base model).

---

## B1. Paper: Identical Section Content

**Severity:** Design flaw
**Observed:** Both runs
**Location:** `src/clean_room_agent/report/orchestrator.py`

All five paper sections (Abstract, Problem Statement, Methodology, Results, Appendix)
produce identical prose verbatim. The model receives the same work summary for every
section — a count of DB rows (task_runs, retrieval_decisions, LLM calls, audit events)
scoped to the target task. Since the input is identical, the output is identical.

Example from run 2 paper.md:
> "The evaluation of the target task, identified by task_id scope 02906827-...,
> involved five distinct runs with zero attempts and zero validation results.
> The system successfully executed 96 retrieval decisions, requiring a total of
> 170 calls to the Large Language Model."

This paragraph appears in all five sections word-for-word.

**Root cause:** The report is generated after the entire orchestrator run by querying
raw DB aggregate stats. Every section receives the same context because no
section-specific information (plan details, code artifacts, test results) is threaded
through. The model has nothing to differentiate sections on.

**Fix direction:** Redesign paper architecture so sections are written at the pipeline
stage where the model has the right context. Introduction + Design during planning,
Implementation during coding, Evaluation after validation, Abstract last. See design
discussion in progress.

---

## B2. Paper: Section Headings — Design Gap

**Severity:** Design flaw
**Observed:** Both runs
**Location:** `src/clean_room_agent/report/orchestrator.py`, `report/prompts.py`

The current section list (Abstract, Problem Statement, Methodology, Results, Appendix)
does not match what a technical paper about a coding task should contain. "Problem
Statement" and "Appendix" are filler when the model has nothing to put in them. The
sections should reflect the actual pipeline stages: Introduction (derive engineering
problem from task prompt), Design (plan, decomposition), Implementation (the code),
Evaluation (what worked, what failed), Abstract (summary, written last).

**Fix direction:** Part of the paper architecture redesign (B1).

---

## B3. Scaffold: File Consolidation

**Severity:** Model quality (systemic with raw 2B)
**Observed:** Both runs
**Location:** Scaffold output

The part plan listed `src/main.c` and `src/test_runner.c` as affected files (visible
in working_doc.md: "Related Files: src/main.c, src/test_runner.c"). The scaffold
collapsed everything into a single `main.c`/`main.h` pair. The planned `test_runner.c`
was never created.

For a test runner task, expected separation would be:
- `test_runner.h` / `test_runner.c` — core runner logic
- `test_registry.h` / `test_registry.c` — registry management
- `main.c` — entry point

The 2B model merged all 4 functions into one file, ignoring the plan's file layout.

**Root cause:** The scaffold prompt includes the plan's affected files, but the model
is not constrained to create files matching the plan. The decomposed scaffold
(`decomposed_scaffold.py`) does interface enumeration → header generation →
deterministic stubs, but the interface enumeration is a single LLM call that can
choose to consolidate.

**Fix direction:** This is partly a model capability issue (fine-tuning should help)
and partly a scaffold design issue. The engine could enforce that every file listed in
the plan's `affected_files` gets created, or at minimum flag a mismatch between
planned and actual file layout. Not clear this needs a code fix vs. better training
data — discuss.

---

## ~~B4. Test Plan: Degenerate Repetition Loop~~ ✓ FIXED

**Status:** Fixed — `_deduplicate_steps()` + `_MAX_PLAN_STEPS=20` cap in `parsers.py`.
Applies to all PartPlan pass types (part_plan, test_plan, step_design).
Dangling `depends_on` references cleaned after dedup.

---

## ~~B5. Test Phase Skip: Empty Reason String~~ ✓ FIXED

**Status:** Fixed — added `test_plan is None` reason check in `runner.py`.

---

## ~~B6. No Full Compile+Link Validation~~ ✓ FIXED

**Status:** Fixed — `validate_full_compilation()` in `scaffold.py`, wired into
`runner.py` after code steps complete (C parts only). Compiles+links all `.c` files,
binary deleted on success. Sets `all_code_steps_ok = False` on failure, blocking
doc/test phases. Coexists with per-file syntax checks.

---

## B7. Generated Code: Logic Bugs

**Severity:** Model quality (expected with raw 2B, not a system bug)
**Observed:** Both runs (identical code produced)
**Location:** Benchmark output `source/src/main.c`

Three logic bugs in the generated test runner code:

1. **Inverted pass semantics in `test_runner_run()`** (line 29):
   ```c
   if (registry->tests[i].pass == 1) {
       all_passed = 0;
       break;
   }
   ```
   The header documents `pass` field as: "Stores the outcome: 'pass' (0) or 'fail'
   (1)". So `pass == 1` means the test FAILED, and setting `all_passed = 0` is
   correct for that case. But then line 35: `return all_passed ? 0 : 1;` returns 0
   (success) when `all_passed == 1`, meaning no failures were found. This is actually
   correct logic but contradicts the function's own documentation which says "returns
   0 if all tests passed, 1 if any tests failed" — wait, that IS what it does. The
   naming is confusing (`pass == 1` means fail) but the logic is internally consistent.

   **Revised:** The real bug is the NAMING. The `pass` field uses 0=pass, 1=fail,
   which is the opposite of the conventional C boolean (0=false, nonzero=true). The
   header comment documents this, but the code is a maintenance trap. Not a runtime
   bug, but a design smell.

2. **Wrong report counts in `test_runner_print_report()`** (lines 45–47):
   ```c
   printf("Passed: %d\n", registry->num_tests);
   printf("Failed: %d\n", registry->num_tests);
   ```
   Both Passed and Failed print `num_tests`. There is no logic to count how many
   passed vs. failed. Both lines will always print the same number.

3. **Broken "All Tests Passed" logic** (line 47):
   ```c
   printf("All Tests Passed: %s\n", (registry->num_tests == 0) ? "Yes" : "No");
   ```
   This prints "Yes" only when there are zero tests (vacuous truth), and "No"
   whenever any tests exist, regardless of their results.

**Fix direction:** Not a system fix — this is model output quality. Fine-tuning on
real C code should produce correct logic. The per-function compile check catches
syntax errors but not logic errors. Logic validation requires tests, which were
blocked by B4.

---

## B8. Benchmark: Deterministic Reproduction

**Severity:** Observation (not a bug)
**Observed:** Comparing run 1 and run 2

Both runs produced byte-identical `code_diff.patch` files and near-identical papers.
The code output (`main.c`, `main.h`) is identical across runs. This is unexpected for
`temp > 0` — either:
1. The model's output distribution is so peaked for this task that temperature has
   negligible effect, or
2. Temperature is not being applied, or
3. The Ollama server is caching responses (unlikely for different task IDs)

**Fix direction:** Investigate. Check if Ollama is applying the configured temperature.
Log the actual temperature parameter sent to the API. If the output is genuinely
deterministic at temp=0.7 (or whatever is configured), that's useful information for
understanding the model's confidence distribution on this task.

---

## ~~B9. Scaffold: Repetition Loop (Per-Stage Output Caps)~~ ✓ FIXED

**Status:** Fixed — Added `max_tokens` override to `LLMClient.complete()` chain.
Per-stage caps in `_SCAFFOLD_STAGE_MAX_TOKENS` (type_need: 512, type_fields: 512,
type_validity: 128, func_return: 128, func_params_shape: 256, func_sig_validity: 128).
Parser-level defense: `parse_type_need_response()` deduplicates types and filters
C primitives.

---

## B10. Pipeline Progress Prints

**Severity:** UX
**Gated on:** Pipeline completing end-to-end
**Location:** `src/clean_room_agent/orchestrator/runner.py`

No user-visible progress during pipeline runs. The only output is `INFO:httpx` log
lines on stderr. A 170+ second run gives no indication of where it is or what's slow.

**Design:** Sequential progress lines with hierarchical context, printed to stderr.

```
[meta_plan] retrieval... 3.2s
[meta_plan] planning... 1.8s → 3 parts
[p1] retrieval... 2.1s
[p1] part plan... 1.5s → 4 steps
[p1] scaffold... 4.2s
[p1] step 1/4... 2.0s
[p1] step 2/4... 1.8s
[p1] doc pass... 0.9s
[p1] test plan... 1.2s → 2 steps
[p1] test 1/2... 1.1s
[p2] retrieval... 2.4s
...
```

Requirements:
- Plain stderr lines, no ANSI cursor control (must work in log files and benchmark capture)
- Timing on every line
- `[part_id]` prefix for grep-ability
- Arrow notation (`→`) for key outputs (part count, step count)

---

---

# Code Cleanup — Transparency and Fail-Fast Audit

Systematic audit of the runtime codebase (`src/clean_room_agent/`) for violations
of the project's core principles. These are not bugs — they're architectural drift
where defensive coding patterns crept in despite the explicit policy against them.

## Audit Scope

Review every module in the runtime package for:

### 1. Silent Fallbacks (violates: fail-fast, no fallbacks in core logic)
- `except` blocks that catch and continue instead of adding context and re-raising
- `.get(key, default)` on required config fields (should fail-fast when missing)
- `or "unknown"` / `or []` / `or {}` patterns that mask missing data
- `if x is not None` guards that silently skip instead of erroring on unexpected None

### 2. Missing Decision Logging (violates: transparency is load-bearing)
- Retrieval decisions not logged to raw DB (every include/exclude must be traceable)
- LLM calls without full I/O capture (prompt + response + parameters)
- Stage transitions without timing or outcome records
- Default-deny exclusions that fire without a warning log (Context Curation Rule 2)

### 3. Silent Degradation (violates: Context Curation Rule 1)
- Content truncation without re-filtering (truncating source that was classified as primary)
- Budget overruns handled by trimming instead of re-prioritizing upstream
- Partial rendering of symbols/sections that were classified at a specific detail level
- Framing overhead not counted against budget (Context Curation Rule 5)

### 4. String Heuristics Over Parsed Structure (violates: Context Curation Rule 4)
- `line.startswith("def ")` or similar keyword matching where AST data is available
- Regex-based extraction of signatures, docstrings, or symbol boundaries
- Re-deriving structure from raw source that the indexer already parsed

### 5. Unvalidated LLM Prompts (violates: Context Curation Rule 3)
- Prompts assembled without budget validation against target model context window
- Intermediate prompts (scope, precision, task analysis) that skip budget checks
- No batching logic when prompt exceeds model capacity

### 6. Unordered Caps (violates: Context Curation Rule 6)
- `results[:N]` slicing without prior ordering by a defined relevance criterion
- Numeric limits applied to unranked candidate lists
- Any cap that amounts to random selection rather than curation

## Process

For each violation found:
1. Record: file, line, violation category, current behavior
2. Classify: is this a real risk (masks bugs, loses data) or cosmetic?
3. Fix: add context + re-raise, remove fallback, add logging, or replace heuristic
4. Do NOT add defensive code to "fix" a violation — that makes it worse

Priority: categories 1-3 (silent failures and data loss) before 4-6 (correctness and style).

---

## Summary

| ID | Title | Severity | Category |
|----|-------|----------|----------|
| B1 | Paper: identical section content | Design flaw | Report |
| B2 | Paper: section heading design gap | Design flaw | Report |
| B3 | Scaffold: file consolidation | Model quality | Scaffold |
| ~~B4~~ | ~~Test plan: degenerate repetition loop~~ | ~~Bug~~ | ✓ Fixed |
| ~~B5~~ | ~~Test phase skip: empty reason string~~ | ~~Bug (minor)~~ | ✓ Fixed |
| ~~B6~~ | ~~No full compile+link validation~~ | ~~Design gap~~ | ✓ Fixed |
| B7 | Generated code: logic bugs | Model quality | Code output |
| B8 | Deterministic reproduction across runs | Observation | Benchmark |
| ~~B9~~ | ~~Scaffold: repetition loop (output caps)~~ | ~~Bug~~ | ✓ Fixed |
| B10 | Pipeline progress prints | UX | Orchestrator |
