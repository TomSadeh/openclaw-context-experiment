# TODO

Remaining findings from code reviews and audits. Completed items removed — see git history.

---

## Transparency Principle Audit - 2026-02-28 (Pass 2)

### High

- [x] **N1: Shared JSON parser silently strips markdown fences before parsing**
  - File: `src/clean_room_agent/retrieval/utils.py:13-24`
  - Fixed: `parse_json_response()` now fail-fast rejects fenced responses (no silent transformation), and parse errors include the original unmodified raw response text.

- [x] **N2: Parse-failure error messages truncate LLM output to 200 chars**
  - Files:
    - `src/clean_room_agent/execute/decomposed_plan.py:85,120,496,532`
    - `src/clean_room_agent/execute/decomposed_adjustment.py:502`
  - Fixed: removed `response.text[:200]` truncation; parse-type mismatch errors now include full response text.

### Medium

- [x] **N3: KB pattern selection truncates candidate content to first 500 chars**
  - File: `src/clean_room_agent/execute/decomposed_scaffold.py:400`
  - Fixed: removed `[:500]` slicing; KB relevance prompts now include full candidate content, with prompt-budget enforcement handled by existing R3 checks.

- [x] **N4: Invalid `library_sources` config silently resolves to empty set**
  - File: `src/clean_room_agent/indexer/library_scanner.py:76-79`
  - Fixed: `resolve_library_sources()` now validates types and allowed values, raising `ValueError` for invalid `library_sources` instead of silently returning no sources.

---

## Transparency Principle Audit - 2026-02-28 (Pass 3)

### High

- [x] **N5: Cumulative diff is truncated before planning/implement prompts**
  - Files:
    - `src/clean_room_agent/orchestrator/git_ops.py:12-24,121-123`
    - `src/clean_room_agent/orchestrator/runner.py:119-122,229-232`
  - Fixed: truncation path replaced with fail-fast overflow checks. Diff content is no longer degraded; oversized cumulative diffs now raise explicit errors.

- [x] **N6: Validation output capped to 4000 chars before entering prompts**
  - File: `src/clean_room_agent/orchestrator/validator.py:22-27,121-123`
  - Fixed: removed tail truncation from `ValidationResult`; full outputs now flow through unchanged. Oversized outputs fail fast with explicit size errors.

### Medium

- [x] **N7: Binary judgment lowercases full response text before JSON parse fallback**
  - File: `src/clean_room_agent/retrieval/batch_judgment.py:80,88`
  - Fixed: yes/no detection now uses a lowered copy, while JSON fallback parsing receives the original response text unchanged.

---

## Transparency Principle Audit - 2026-03-01 (Pass 4)

### High

- [x] **N8: Similarity candidate-pair cap drops pairs with no audit record**
  - File: `src/clean_room_agent/retrieval/similarity_stage.py:133-135`
  - `find_similar_pairs()` sorts then slices `pairs[:max_pairs]`, but dropped pairs are neither logged nor persisted as an explicit decision.
  - This mirrors earlier scope-cap audit gaps: curation decisions happen, but the dropped set is invisible in the trail.

- [x] **N9: Similarity group-size cap drops confirmed members silently**
  - File: `src/clean_room_agent/retrieval/similarity_stage.py:239-243`
  - `assign_groups()` caps `sorted(members)[:max_group_size]` after LLM-confirmed grouping, with no log/audit of excluded members.
  - Confirmed-similar symbols can disappear from final group mappings without traceable rationale.

### Medium

- [x] **N10: File-hash change audit logs only hash prefixes, not full hashes**
  - File: `src/clean_room_agent/indexer/orchestrator.py:331,378`
  - Change events record `old_hash[:16]/new_hash[:16]` (and `[:12]` in TOCTOU error), which weakens exact traceability for content identity.
  - For deterministic reproducibility, hash transitions should be logged/stored with full digest values.

---


Revalidated against current code on 2026-02-28. Items A1 through C6 are now fixed.


### Root Cause Analysis: Why P0/P1 findings persist across passes

Three systemic failure modes in the audit-fix cycle:

1. **Fix-introduces-violation.** The fix pass replaces one form of a violation with a
   slightly less obvious form of the same violation and marks it "fixed."
   - H1-H3 replaced `[:800]`/`[:500]`/`[:2000]` with `budget_truncate()` — still
     silent truncation, still violates Rule 1 ("fix decisions, not content"). (→ A2)
   - T2-12 added `%.200s` to log unparseable responses — literally introduced a new
     truncation pattern in the same pass where M10 removed `[:200]` from a different
     file. (→ B3)
   - New feature code (decomposed scaffold, `bec696c`) introduced `_strip_code_fences()`
     with no audit logging, during a session surrounded by audit passes. (→ B1)

2. **Incomplete scope.** Fix claims to cover a pattern but only fixes some instances.
   - M2 says ".get(key, False) → direct key lookup in dependency stages" but only
     touched `decomposed_plan.py`. Left identical `.get(key, False)` patterns in
     `decomposed_adjustment.py` (lines 229, 341, 364) and `precision_stage.py`
     (lines 209, 211, 233-234) untouched. (→ C1, C2)
   - T2-2 renamed `_` to `_omitted` at routing caller and called it "fixed." The
     caller still discards the set and returns `""` as reasoning. (→ A3)
   - T2-10 verified ordering was correct but marked the whole finding as "fixed"
     without addressing dropped-candidate audit logging. (→ B4)

3. **Never audited.** Original code or new modules that slipped through every pass.
   - `task_analysis.py` produces `task_type = "unknown"` — original Phase 2 code,
     6 passes touched this file without catching it. (→ A1)
   - `audit/runner.py` returns 1.0 for zero LLM calls — the auditor itself was
     never audited. (→ A4)
   - `raw_queries.py` `failing_tests=None` is ambiguous (pass vs never-ran). (→ B5)
   - `enrichment.py` strips code fences before JSON parse but after logging — original
     code, never caught. (→ B2)

### P0 — Architectural Violations

- [x] **A1: Silent "unknown" task type propagates through pipeline**
  - File: `src/clean_room_agent/retrieval/task_analysis.py:~90`
  - `task_type = "unknown"` assigned when no keyword rule matches, and "unknown"
    is in `VALID_TASK_TYPES`, so it propagates silently through scope, precision,
    and execute stages. Should raise — if task intent is unrecognizable, fail.
  - Origin: original Phase 2 code (`e8aac54`). A previous pass (`1923e7b`) fixed the
    *downstream* `.get('task_type', 'unknown')` consumers but never touched the
    *upstream* producer.

- [x] **A2: `budget_truncate()` violates Rule 1 — degrades content instead of fixing decisions**
  - File: `src/clean_room_agent/token_estimation.py:42-91`
  - Truncates content to fit budget. Rule 1: "If assembled content exceeds the budget,
    the upstream stages made wrong decisions. The correct response is to re-filter."
    `budget_truncate()` is the centralized form of the exact violation it was built to fix.
  - Origin: INTRODUCED by commit `41428bc` (H1-H4 fix). Replaced magic-number truncation
    with centralized truncation. Same violation, better logging.

- [x] **A3: Routing stage discards omitted-stage information and returns empty reasoning**
  - File: `src/clean_room_agent/retrieval/routing.py:49-61`
  - `_omitted` set (stages that failed to parse) is computed but discarded. `return
    selected, ""` loses the distinction between "stage explicitly rejected" vs "stage
    parse-failed and defaulted to exclude."
  - Origin: T2-2 added logging inside `run_binary_judgment()` but the routing CALLER
    was only renamed (`_` → `_omitted`) and called "fixed." Logging at the shared
    function level doesn't fix the caller's loss of information.

- [x] **A4: Audit runner returns 1.0 (perfect score) when zero LLM calls exist**
  - File: `src/clean_room_agent/audit/runner.py:~52`
  - A task with no retrieval calls should fail the audit, not pass it. Returning 1.0
    masks the reality that retrieval never ran.
  - Origin: original audit module code (`2026-02-27`). The auditor was never audited.

### P1 — Silent Data Transformations (Audit Trail Gaps)

- [x] **B1: `_strip_code_fences()` silently modifies LLM output before writing to disk**
  - File: `src/clean_room_agent/execute/decomposed_scaffold.py:50-61,181`
  - Header generation output has code fences stripped with no audit record. The raw
    response logged to DB differs from what's written to disk.
  - Origin: INTRODUCED by commit `bec696c` (decomposed scaffold feature). Then
    `ddfc171` (T2-1 through T2-15) added sub_stage labels and raw_response tracing
    to the same file but didn't catch the fence stripping.

- [x] **B2: Enrichment JSON parsing strips fences between logging and parsing**
  - File: `src/clean_room_agent/llm/enrichment.py:283-301`
  - `_parse_enrichment_response()` strips markdown fences, then parses JSON. The
    `insert_enrichment_output()` call logs `response.text` (original), but the
    actual parsed data came from the modified text. Gap between log and reality.
  - Origin: original enrichment code. Never caught in 6 audit passes.

- [x] **B3: Binary judgment parse failures truncated to 200 chars in log**
  - File: `src/clean_room_agent/retrieval/batch_judgment.py:~93`
  - `%.200s` format truncates unparseable LLM responses in warning logs. A 500-char
    error response loses context needed to diagnose systematic parse patterns.
  - Origin: INTRODUCED by commit `ddfc171` (T2-12 fix). T2-12 added the response
    to the log — but truncated to 200 chars. Meanwhile, M10 in the SAME audit pass
    removed `[:200]` truncation from `runner.py`. Self-contradictory.

- [x] **B4: Scope stage caps drop candidates with no audit record**
  - File: `src/clean_room_agent/retrieval/scope_stage.py:130,147,167`
  - After `_dedup_by_score()` + cap, dropped candidates (beyond `max_deps`,
    `max_co_changes`, `max_metadata`) are never logged. The ordering is correct
    (R6 compliant) but drop decisions are invisible.
  - Origin: T2-10 verified ordering was correct and marked the finding as
    "Already fixed" without addressing the audit trail for drops.

- [x] **B5: Validation result `failing_tests=None` is ambiguous**
  - File: `src/clean_room_agent/db/raw_queries.py:168-183`
  - `failing_tests=None` when tests passed vs when tests never ran — indistinguishable
    in the audit trail.
  - Origin: original Phase 3 code. Never caught.

### P2 — Silent Defaults (Missing Log or Missing Crash)

- [x] **C1: `.get(key, False)` on viability/verdict maps in decomposed_adjustment.py**
  - File: `src/clean_room_agent/execute/decomposed_adjustment.py:229,341,364`
  - Missing verdict silently becomes `False`. The omitted-check guarantees keys for
    the all-omitted case but not for individual missing keys (partial parse failure).
  - Origin: M2 fixed this pattern in `decomposed_plan.py` but missed
    `decomposed_adjustment.py`. Incomplete scope.

- [x] **C2: `.get(key, False)` on classification verdicts in precision_stage.py**
  - File: `src/clean_room_agent/retrieval/precision_stage.py:209,211,233-234`
  - Unclassified symbols silently excluded. Architecturally R2-correct (default-deny)
    but the default firing isn't logged as R2 requires.
  - Origin: M2 scope was "dependency stages" only. These are classification stages.

- [x] **C3: `max_tokens` silently derived as `context_window // 8` without logging**
  - File: `src/clean_room_agent/llm/router.py:76-78`
  - When config omits `max_tokens`, derivation fires with no log. Classified Optional
    in cli-and-config.md but derivation should be visible.
  - Origin: original router code. Never caught.

- [x] **C4: Temperature per-role falls back to `_DEFAULT_TEMPERATURE = 0.0` silently**
  - File: `src/clean_room_agent/llm/router.py:68-72`
  - Classified Supplementary. Fallback fires with no log.
  - Origin: original router code. Never caught.

- [x] **C5: `require_environment_config` returns silent default when section missing**
  - File: `src/clean_room_agent/config.py:164-168`
  - Returns `{"coding_style": _DEFAULT_CODING_STYLE}` with no log.
  - Origin: M9 fix added a KeyError catch for missing `coding_style` within the
    section, but didn't add logging for the "section missing entirely" path.

- [x] **C6: Ollama token fields silently None when response omits them**
  - File: `src/clean_room_agent/llm/client.py:159-160`
  - `prompt_tokens`/`completion_tokens` use `.get()` returning `None`. Incomplete
    token accounting isn't flagged.
  - Origin: original LLM client code. T6 (transparency review) added token capture
    but didn't add validation that the fields exist.

---

## Transparency Principle Audit — 2026-02-28

Core test: "a human must be able to trace any output back through every decision that produced it using only the logs." Findings organized by the specific transparency sub-principle violated.

### Critical — FIXED

- [x] **T2-1: Decomposed stage LLM calls lack sub-stage labels** — Added `sub_stage` column to `retrieval_llm_calls`, threaded `sub_stage=` kwarg through `LoggedLLMClient.complete()` / `EnvironmentLLMClient.complete()` / all flush paths. Each decomposed LLM call now passes its stage name (e.g. `"change_point_enum"`, `"header_gen"`, `"adjustment_finalize"`). `run_binary_judgment` also passes `sub_stage` (defaults to `stage_name`).

- [x] **T2-2: Omitted binary judgment keys discarded by all callers** — Added centralized warning in `run_binary_judgment()` that logs omission count, item count, default action, and sorted keys when `omitted_keys` is non-empty. Renamed `_` to `_omitted` at callers that discard (precision ×3, routing ×1, scaffold ×1) to signal intent.

### High — FIXED

- [x] **T2-3: Precision cascade silently drops when intermediate lists empty** — Added `logger.info(...)` before each early return in `classify_symbols()` when `relevant` is empty (pass1) or `non_primary` is empty (pass2).

- [x] **T2-4: Decomposed scaffold raw_response is synthetic, not actual** — Modified `_run_interface_enum()` and `_run_header_generation()` to also return raw LLM response text. `_assemble_scaffold_result()` now includes `interface_enum_raw` and `header_gen_raw` in the `raw_response` JSON.

- [x] **T2-5: Enrichment LLM calls isolated from main audit trail** — Added `_flush_to_retrieval_llm_calls()` helper that writes enrichment LLM calls to `retrieval_llm_calls` with `call_type="enrichment"` and `task_id="enrichment:{file_path}"`. Called at all three flush sites (error, success, cleanup). `enrichment_outputs` remains canonical.

### Medium — FIXED

- [x] **T2-6: Library scanner skip decisions logged to Python logger only, not raw DB** — `scan_library()` now returns `(files, skipped)` tuple where `skipped` is `list[(path, reason)]`. Caller in `index_libraries()` writes each skip to `audit_events` table via `insert_audit_event()`.

- [x] **T2-7: KB indexer silent-continue patterns without raw DB audit trail** — `index_knowledge_base()` opens `raw_conn` and writes `insert_audit_event()` at each decision point: unknown source, missing directory, empty parse result.

- [x] **T2-8: DB upserts silently overwrite without audit trail** — `_do_index()` checks for existing repo remote_url before upsert and logs changes. Changed file content_hash differences logged to `audit_events`.

- [x] **T2-9: Rollback original_contents excluded from artifact serialization** — `_rollback_part()` now calls `insert_audit_event()` with `component="rollback"`, `event_type="part_rolled_back"`, and JSON detail including files list, git_reset flag, and checkpoint SHA.

- [x] **T2-10: Scope stage metadata search results unordered before capping** — Already fixed: `_dedup_by_score()` sorts by specificity score descending before capping. Added docstring noting T2-10 verification.

- [x] **T2-11: Framing token estimate not validated against actual rendering** — Added `_validate_framing_estimates()` and `_count_actual_framing_tokens()` in context_assembly.py, activated by `CRA_DEBUG_BUDGET` env var. Logs warnings when estimated vs actual framing tokens diverge by >5.

### Low — FIXED

- [x] **T2-12: Binary judgment parse failures log key but not the unparseable response** — Warning logs now include the full unparseable response text (no truncation).

- [x] **T2-13: Similarity stage zero-group outcome silent** — Added `logger.info("assign_groups: no confirmed similar pairs — returning empty groups")` on empty result.

- [x] **T2-14: HTML parser skips entries without logging** — Added `logger = logging.getLogger(__name__)` and `logger.debug(...)` at each silent skip in both `parse_crafting_interpreters` (no title) and `parse_cppreference` (no title, empty content).

- [x] **T2-15: Indexer config silently defaults to empty dict** — Added `logger.info("Indexer effective config: %s", ic or "(all defaults)")` in `_do_index()` after `ic = indexer_config or {}`.

---

## Transparency Audit — 2026-02-28 (commits dfdc871..10f7f12)

All Critical, High, and Medium findings fixed. Low findings fixed except L9.
Fixed in commits 1691294, 41428bc, f2b77c6, de92e51.

### Critical — FIXED

- **C1** catch-and-continue on KB pattern selection — removed try/except
- **C2** catch-and-continue on error classification — removed try/except

### High — FIXED

- **H1** magic-number truncation in compiler_error_classifier — resolved with fail-fast budget assertions (no content truncation).
- **H2** `_FAILURE_MESSAGE_CAP` silent truncation — resolved with fail-fast budget assertions (no content truncation).
- **H3** `_ROOT_CAUSE_DIFF_CAP_CHARS` silent truncation — resolved with fail-fast budget assertions (no content truncation).
- **H4** defensive index guard hiding bad indices — removed, let IndexError propagate

### Medium — FIXED (except M5, M8)

- **M1** `.get(pg.id, [])` → direct key lookup
- **M2** `.get(key, False)` — direct key lookup in dependency stages (and completed for remaining verdict-map call sites in execute/retrieval).
- **M3** `.get(file_path, "")` → raises ValueError with available keys
- **M4** default `logic_error` without warning → added R2 warning log
- **M5** DEFERRED — cross-cutting `error_category` field on StepResult, high blast radius
- **M6** `_classify_failure` silent unknown → added R2 warning log
- **M7** no fail-fast on all-omitted judgments → added ValueError checks
- **M8** NOT A VIOLATION — `require_environment_config` correctly returns Optional default
- **M9** bare KeyError → `.get()` + None check + KeyError with context message
- **M10** `[:200]` log truncation → removed, logs full error

### Low — FIXED (except L9)

- **L1** 80-char rationale truncation → removed
- **L2** deferred SYSTEM_PROMPTS imports → moved to module-level
- **L3** `startswith("#include")` heuristic → documented as acceptable for scaffold code
- **L4** `.get(0, False)` → direct key lookup
- **L5** dead `FAILURE_CATEGORY_RUNTIME` → removed + docstring updated
- **L6** undocumented `"raw_response"` source → removed from docstring
- **L7** subsumed by M9 fix
- **L8** test mock `system=None` default → removed
- **L9** DEFERRED — config template comment is sufficient; cli-and-config.md is archived

---

## Refactor Review (2026-02-26)

### File Size Reduction / Decomposition

#### R1. Decompose `run_orchestrator()` — PARTIAL

Steps 1-4, 8 done (context dataclass, init/cleanup, diff update, rollback). Steps 5-7
deferred (`_run_plan_stage()`, `_execute_code_step()`, `_execute_test_loop()`). Step 9
partial (init/cleanup done, body reduction blocked on steps 5-7).

### LLM Enhancement Opportunities (Deferred — new LLM calls, separate feature pass)

#### R19. Task-aware budget tie-breaking in context assembly
#### R20. LLM-ranked dependency ordering in scope stage
#### R21. Docstring-based pre-filter in precision stage

---

## Deferred Test Gaps

- `cra plan` and `cra solve` success paths — requires live LLM
- `get_adapter_for_stage` with an active adapter — Phase 4
- DB record correctness in orchestrator — tests use MagicMock (functional, not a gap)

---

## Other (Carried Forward)

### Large-file refactoring exceeds context budget

A single 4000+ line file classified as "primary" consumes the entire 32K context window.
R1 prohibits downgrading to signatures, so assembly can't fit the file plus system prompt,
task description, and supporting context. The agent won't create such files itself, but it
may encounter them in external repos.

**Chunked strategy by refactor type** (task analysis already identifies the type):

- **Structural** (split, move, rename, reorganize): signatures + docstrings + return
  statements are sufficient for planning. Edits execute per-symbol with only the relevant
  slice in context. Fits current architecture.
- **Simplify**: function-by-function, method-by-method, class-by-class. Each pass gets
  only the body it's simplifying. Fits current architecture.
- **Deduplication / extract common pattern**: requires seeing multiple bodies simultaneously
  to recognize shared logic. Function-by-function fails because the point is *comparing*
  them. Needs a different retrieval strategy: deterministic candidate pairing from the symbol
  graph (similar signatures, similar callees/imports, similar line counts, similar AST
  structure) to pre-filter likely pairs, then show their bodies side by side within budget.
  This is a new retrieval stage pattern, not a configuration of existing stages.

### Scope inheritance across orchestrator checkpoints

Currently each sub-task in the orchestrator runs a fully isolated retrieval pipeline.
The meta_plan retrieval discovers relevant files and symbols, but that knowledge is
discarded — each subsequent part_plan, code step, adjustment, and test step re-discovers
from scratch using only its narrow task description and plan_artifact Tier 0 seeds.

**Problem:** Isolated retrieval is wasteful (re-discovers the same files N times) and
occasionally blind (a step's narrow description misses files the broad meta_plan found).
But hard-constraining all steps to the meta_plan's scope prevents discovery of files that
only become relevant after code changes or validation failures.

**Design direction:** Soft inheritance — meta_plan scope provides strong seeds (not
boundaries) for subsequent retrievals. Steps can narrow freely and expand when there's
evidence (mentioned in step description, revealed by cumulative_diff, pointed to by
validation errors). Specific checkpoints to consider:

1. **Meta_plan -> part/step retrievals**: inherited scope as Tier 1 seeds
2. **After validation failure**: error patterns + failing file paths as additional seeds
3. **After cumulative_diff growth**: newly-touched files as seeds for subsequent steps
4. **Adjustment pass**: adjustment may identify new files needed for revised steps

Needs live testing before design — run the orchestrator on real tasks and observe where
isolated retrieval makes wrong decisions vs where inheritance would have helped.

### Surface curated DB enrichment metadata in LLM prompts

The enrichment pipeline (`cra enrich`) produces per-file metadata (purpose, module, domain,
concepts, public_api_surface, complexity_notes) and stores it in `file_metadata`. Docstrings
are also indexed. None of this reaches any LLM prompt today:

- **Scope stage** queries `file_metadata.concepts` to *find* files, but discards the metadata
  content — only file paths enter the judgment prompt. The model doesn't know *why* a Tier 4
  file was included.
- **Precision stage** shows symbol names, signatures, and call graph edges, but no docstrings
  or purpose summaries.
- **Execute stage** (`to_prompt_text()`) renders source code only. No file-level metadata.
- **Docstrings** are read in context assembly for line-count boundary calculations only — the
  text is never rendered.
- **Inline comments**, **commit history** are indexed but completely unused.

This is a large item — blocked until the DB is actually populated on real repos. Once
`cra enrich` has run, consider:
1. Adding purpose/domain/concepts to scope judgment prompts (helps relevance decisions).
2. Adding docstring summaries to precision classification (helps detail-level decisions).
3. Adding file-level purpose to execute prompts (helps the model understand unfamiliar code).
4. Surfacing inline TODOs/FIXMEs when task_type is bug_fix.

### Phase 1 Legacy

**8.1** Parser comment classification differs: Python `^#\s*TODO\b` (anchored) vs TS/JS
`\bTODO\b` (anywhere). Intentional per language design.

---

## Commit f26e1c6 Code Review (Remaining)

### Feature 1: Surface Enrichment Metadata — P2

- [x] **1-P2-1: Scope stage metadata only surfaced for non-seeds**
  - File: `src/clean_room_agent/retrieval/scope_stage.py:193-206`
  - Confirmed intentional: tier 0/1 seeds bypass scope LLM judgment by architecture, so metadata prompt surfacing applies only to judged (non-seed) candidates.

- [x] **1-P2-2: `get_file_metadata_batch` IN clause limited by SQLITE_MAX_VARIABLE_NUMBER**
  - File: `src/clean_room_agent/query/api.py:108-128`
  - Fixed by chunking batched `IN` queries (`_IN_CHUNK_SIZE = 900`) and merging results.

- [x] **1-P2-6: No test for token-per-candidate accuracy after metadata additions**
  - Added scope prompt token test: metadata-enabled candidate prompts now verified to estimate higher than the same candidate without metadata.

### Feature 2: Library/Dependency Indexing — P2

- [x] **2-P2-3: `_SKIP_DIRS` not configurable**
  - File: `src/clean_room_agent/indexer/library_scanner.py:13`
  - Fixed: `scan_library(..., skip_dirs=...)` added, wired through `indexer.library_skip_dirs` config with validation and tests.

- [x] **2-P2-6: No CLI test for `cra index-libraries` command**
  - Added CLI coverage for help output and orchestrator invocation path.

### Feature 3: Git Workflow Integration

- [x] **3-P2-8: No integration test for orchestrator git/LIFO fallback path**
  - Added test for git-enabled config falling back to LIFO when `.git` is absent.

### Feature 4: Pipeline Trace Log — P2

- [x] **4-P2-3: Large traces could consume significant memory**
  - File: `src/clean_room_agent/trace.py:15,22-34`
  - Refactored trace logging to stream call sections to a temp file instead of retaining an unbounded in-memory list.

---

## Commit 46b2b5f Code Review (Remaining)

- [x] **5-P2-6: No integration test for `run_single_pass` git lifecycle**
  - Added success/failure lifecycle tests covering branch create/commit/merge/delete and cleanup paths.

---

## Commit 4f6a8df Code Review — KB Indexer (2026-02-27)

### Deferred (P2-P3)
- S5: Domain tie-breaking is arbitrary (dict order)
- S6: No minimum threshold for domain assignment
- S8: Section heading regex may miss OCR-garbled case
- S9: PDF timeout is a magic number



