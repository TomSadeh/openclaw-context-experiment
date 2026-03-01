# TODO Compilation, Revalidation, and Fix Plan (2026-02-28)

This document compiles all actionable TODO items, revalidates prior "fixed" claims against current code, and proposes a concrete fix plan.

## 1) Transparency + Fail-Fast Revalidation (Audit Pass 4 IDs)

### Current status by ID

- `A1` (`unknown` task type propagation): **Fixed**
  - Evidence: `extract_task_signals()` now raises when no rule matches (`src/clean_room_agent/retrieval/task_analysis.py:97`).
- `A2` (`budget_truncate` Rule 1 violation): **Fixed**
  - Evidence: `budget_truncate` removed; `budget_assert()` is fail-fast (`src/clean_room_agent/token_estimation.py`).
  - Note: one stale docstring mention remains in `decomposed_adjustment.py`.
- `A3` (routing omitted-stage info lost): **Fixed**
  - Evidence: reasoning now includes omitted parse-failure stages (`src/clean_room_agent/retrieval/routing.py:64`).
- `A4` (audit runner returns 1.0 on zero calls): **Fixed**
  - Evidence: now raises on zero retrieval calls (`src/clean_room_agent/audit/runner.py:53`).
- `B1` (`_strip_code_fences` silently mutates output): **Open**
  - Evidence: still strips before write (`src/clean_room_agent/execute/decomposed_scaffold.py:50`, `:181`).
- `B2` (enrichment parser strips fences before parse): **Open**
  - Evidence: fence stripping still happens before `json.loads` (`src/clean_room_agent/llm/enrichment.py:286`, `:290`, `:299`).
- `B3` (binary judgment truncates parse-failure log): **Fixed**
  - Evidence: parse-failure logs now use full `%s` in `batch_judgment.py`.
- `B4` (scope caps drop candidates without audit): **Fixed**
  - Evidence: dropped-candidate logging exists for tiers 2/3/4 (`src/clean_room_agent/retrieval/scope_stage.py:137`, `:162`, `:190`).
- `B5` (`failing_tests=None` ambiguity): **Fixed**
  - Evidence: explicit `tests_executed` persisted (`src/clean_room_agent/db/schema.py:284`, `src/clean_room_agent/db/raw_queries.py:172`).
- `C1` (`.get(key, False)` in decomposed_adjustment): **Fixed**
  - Evidence: direct indexing used for verdict maps in adjustment flow.
- `C2` (`.get(key, False)` in precision verdict maps): **Fixed**
  - Evidence: direct indexing used in pass maps in precision stage.
- `C3` (`max_tokens` derivation silent): **Open**
  - Evidence: derives `context_window // 8` with no log (`src/clean_room_agent/llm/router.py:77`).
- `C4` (temperature fallback silent): **Open**
  - Evidence: per-role `.get(..., _DEFAULT_TEMPERATURE)` no audit log (`src/clean_room_agent/llm/router.py:70`).
- `C5` (`require_environment_config` section-missing default silent): **Open**
  - Evidence: returns default map with no log (`src/clean_room_agent/config.py:156` onward).
- `C6` (Ollama token fields silently `None`): **Open**
  - Evidence: `.get()` for `prompt_eval_count`/`eval_count` still unvalidated (`src/clean_room_agent/llm/client.py:159-160`).

### Revalidation summary

- Previously marked fixed but now verified as truly fixed: `A1`, `A2`, `A3`, `A4`, `B3`, `B4`, `B5`, `C1`, `C2`.
- Still true open violations: `B1`, `B2`, `C3`, `C4`, `C5`, `C6`.
- TODO status is stale for several items that should now be checked off.

## 2) Revalidation of Prior `[x]` Claims in TODO

### Transparency Audit section (`T2-*`)

- `T2-1`: still fixed (sub-stage plumbed through logging path).
- `T2-2`: now fully fixed in routing caller (no longer incomplete).
- `T2-3` through `T2-11`: fixed and still present.
- `T2-12`: base finding fixed; prior truncation regression (`B3`) is now also fixed.
- `T2-13`: fixed and present.
- `T2-14`: cannot revalidate directly; referenced parser files are no longer present in current tree.
- `T2-15`: fixed and present (`Indexer effective config` log exists).

### Transparency Audit (`dfdc871..10f7f12`) fixed claims

- `H1/H2/H3`: now materially fixed (central truncation helper removed/replaced by fail-fast `budget_assert`).
- `M2 incomplete scope`: now fixed for remaining call sites.
- `M5/M8/L9`: remain deferred/non-actioned as stated in TODO.

## 3) Remaining Non-Transparency TODO Items (Compiled)

These are still open TODO entries outside the core `A/B/C` audit IDs:

- `1-P2-1`: scope metadata only surfaced for non-seeds (note-level item, still true).
- `1-P2-2`: `get_file_metadata_batch` can exceed SQLite variable limit (still true).
- `1-P2-6`: missing token-per-candidate accuracy test (still open).
- `2-P2-3`: `_SKIP_DIRS` not configurable (still true).
- `2-P2-6`: no CLI test for `cra index-libraries` (still open in CLI tests).
- `3-P2-8`: no integration test for orchestrator git/LIFO fallback path (still open).
- `4-P2-3`: trace logger keeps full call list in memory (still true; unbounded `_calls` list).
- `5-P2-6`: no integration test for `run_single_pass` git lifecycle (still open).
- `S5/S6/S8/S9` (KB indexer deferred items): unchanged/deferred.

Also still present in TODO as design/backlog items:

- Large-file refactor strategy beyond current context budget constraints.
- Scope inheritance across orchestrator checkpoints.
- Surface curated enrichment metadata/docstrings/TODO signals in prompts.
- R1 orchestrator decomposition still partial.
- Deferred live-LLM and integration test gaps.

## 4) Fix Plan for Everything (Ordered)

## Phase A: Close remaining transparency/fail-fast violations first

1. `B1` remove silent scaffold fence stripping.
   - Replace `_strip_code_fences()` path with fail-fast validation:
   - If fenced output is returned, raise `ValueError` with clear diagnostics (raw response already logged via LLM call logs).
   - Add tests that fenced scaffold output fails explicitly.
2. `B2` remove silent enrichment fence stripping.
   - Parse strictly as JSON without mutation.
   - On fenced/non-JSON response, fail with explicit parse error including raw response context.
   - Add tests for fenced response failure path.
3. `C3/C4/C5` add explicit default-firing logs.
   - `ModelRouter`: when deriving `max_tokens` and temperature defaults, emit structured `logger.info` with role list and derived values.
   - `require_environment_config`: log when section missing and default coding style is applied.
4. `C6` enforce token accounting integrity.
   - Validate presence/type of Ollama token fields in `LLMClient.complete()`.
   - If fields missing, raise fail-fast `RuntimeError` with response keys and model info.
   - Add tests for missing token fields.

## Phase B: Update TODO truth state and guard against regression

1. Update `TODO.md` statuses:
   - Mark fixed: `A1/A2/A3/A4/B3/B4/B5/C1/C2`.
   - Keep open: `B1/B2/C3/C4/C5/C6`.
   - Remove stale "incomplete" notes that are no longer true (e.g., `T2-2`, `T2-12` regression note).
2. Add a "revalidation date" marker in TODO for this pass.
3. Add CI checks (transparency tests) to catch reintroduction:
   - no truncation patterns in critical paths,
   - no silent fence-stripping helpers in retrieval/execute/enrichment paths,
   - no silent default without log for required config derivations.

## Phase C: Finish remaining P2 items in TODO

1. `1-P2-2`: chunk large `IN` batches in `get_file_metadata_batch` (e.g., 500 IDs/chunk).
2. `2-P2-3`: make `_SKIP_DIRS` configurable via `[indexer].library_skip_dirs` with safe default.
3. `2-P2-6`: add `click` CLI test for `index-libraries` command.
4. `3-P2-8` and `5-P2-6`: add integration tests around git-enabled orchestrator fallback and `run_single_pass` git lifecycle.
5. `4-P2-3`: refactor `TraceLogger` to stream calls to disk incrementally (bounded memory).
6. `1-P2-6`: add token-per-candidate budget test post-metadata addition.

## Phase D: Planned design work (non-quick-fix backlog)

1. Large-file strategy for refactor tasks: deterministic chunking/retrieval pairing design.
2. Scope inheritance design + live-task validation protocol.
3. Prompt-surface enrichment metadata/docstrings/todos once repo corpus is populated.
4. Complete deferred R1 orchestrator decomposition steps.
5. Revisit KB indexer deferreds (`S5/S6/S8/S9`) with explicit acceptance criteria.

