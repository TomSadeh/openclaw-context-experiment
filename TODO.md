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
