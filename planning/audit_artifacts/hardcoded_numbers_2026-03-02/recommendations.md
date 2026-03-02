# Hardcoded Number Review Notes (2026-03-02)

Decision labels:
- `keep`
- `promote_to_named_constant`
- `promote_to_config`
- `remove`

## File: src/clean_room_agent/retrieval/stage.py

Reviewed literals (>1 or <-1): `30, 20, 20, 5, 10, 5, 5, 50, 8, 30, 4, 8, 4, 8, 0.3`

- `keep`: all current `_RETRIEVAL_DEFAULTS` values.
- Rationale: centralized defaults, already overrideable via `[retrieval]` config.
- Follow-up: add one explicit per-run audit log of resolved retrieval params (including which came from defaults vs config) to remove silent-default ambiguity.

## File: src/clean_room_agent/retrieval/kb_stage.py

Reviewed literals (>1 or <-1):
- Caps/defaults: `30, 4, 8, 4, 8` (module constants)
- Source-type boosts: `20, 10, 8`
- Candidate scoring weights: `80, 75, 70, 50`
- Tier assignment: `4` (appears twice)

Recommendations:
- `remove`: module constants `MAX_KB_CANDIDATES/MAX_KB_DOMAINS/MAX_KB_FUNCTIONS/MAX_KB_HEADERS/MAX_KB_KEYWORDS` if they are no longer referenced (current path uses `resolve_retrieval_param`).
- `promote_to_named_constant`: source-type boosts (`20/10/8`) and candidate weights (`80/75/70/50`). Keep values for now, but make intent explicit.
- `promote_to_named_constant`: KB scoped-file tier `4` -> `KB_RETRIEVAL_TIER = 4`.
- `keep` values unchanged until behavior review; this is primarily a readability/transparency cleanup.

## Audit Lens Update (Priority Rule)

Primary risk is **hidden assumption + data loss**, not just hardcoded numbers.

For each item, classify by impact on traceability/context:
- `P0 silent_data_loss`: content is truncated/dropped/omitted without explicit hard error + durable audit record.
- `P1 explicit_drop_logged`: content is intentionally excluded, with explicit reason and audit trail.
- `P2 fail_fast_guard`: hard error to prevent unsafe context, with full raw data still logged.
- `P3 harmless_literal`: arithmetic/protocol/format constant with no content-loss effect.

Current confirmed examples:
- `retrieval/context_assembly.py`: no-LLM budget overflow path drops files by priority (explicit but still data-loss to LLM context).
- `orchestrator/validator.py`: 4000-char gate is fail-fast **after** full raw output logging (guard, not silent truncation).
- `report/review_orchestrator.py` chunking is deterministic and lossless at chunking step; failures raise when budget cannot carry a unit.

## Batch Review: data-loss lens

### src/clean_room_agent/knowledge_base/text_parser.py
- `P0 silent_data_loss`: `_find_body_start()` returns hardcoded `350` when Preface is not found, with no warning/error. This can silently drop leading content from parsing.
  - Recommendation: fail-fast with explicit parse error (or at minimum warning + audit event with chosen fallback index and reason).
- Heuristic filters in `_is_chapter_heading` (`len(title) > 80`, marker phrases, etc.) are assumption-heavy but not inherently silent truncation; classify as `P3` unless evidence of missed sections appears.

### src/clean_room_agent/extractors/git_extractor.py
- `P1 explicit_drop_logged?` partial: commits touching more than `co_change_max_files` are excluded from co-change stats. This is intentional quality filtering.
- Gap: drop is not explicitly logged/audited per commit at this layer.
  - Recommendation: add count + sample commit hashes in an audit event where this function is consumed.

### src/clean_room_agent/retrieval/similarity_stage.py
- Pair/group caps (`max_pairs`, `max_group_size`) explicitly log dropped items. Classify as `P1 explicit_drop_logged`.
- No silent truncation found in this file.

### src/clean_room_agent/llm/client.py
- `strip_thinking()` removes `<think>` sections from model response text.
- Not a loss of observability: thinking content is returned separately and persisted by `LoggedLLMClient` (`thinking` field). Classify as `P2` acceptable transform.

### src/clean_room_agent/retrieval/scope_stage.py
- Tier-2/3 caps log dropped candidates with reasons/scores. Classify as `P1 explicit_drop_logged`.
- No silent truncation found.

### src/clean_room_agent/report/citations.py
- No truncation/slicing data-loss paths found.
- Deterministic parser + hard-fail on malformed citations (`P2/P3`, acceptable).

### src/clean_room_agent/retrieval/pipeline.py
- No silent truncation found.
- Stage/context decisions are persisted to raw DB/session with explicit reasons.
- Existing risk remains delegated to `context_assembly` behavior when no LLM refilter is present.

### src/clean_room_agent/retrieval/precision_stage.py
- Caps on callees/callers are explicit candidate pruning before LLM.
- No direct truncation; omitted/default-deny behavior goes through `run_binary_judgment` with explicit default_action.
- Classify as `P1 explicit_drop_logged`/`P2` depending on logging depth in caller.

### src/clean_room_agent/parsers/ts_js_parser.py
- No content truncation in parsing output paths reviewed.
- Numeric literals are parser mechanics, not context-loss controls (`P3`).

## Focus Pass: review_orchestrator + context_assembly + runner

### P0/P1 findings

1) **Format mismatch can corrupt review evidence interpretation** (`P1`)
- `orchestrator/validator.py` stores `validation_results.failing_tests` as JSON array string.
- `report/review_orchestrator.py` reads it using `.split(",")`, treating it as CSV.
- Impact: failing test names in review divergence can be malformed (brackets/quotes retained, comma-sensitive parsing). This is an assumptions mismatch in traceability data handling.
- References:
  - `src/clean_room_agent/orchestrator/validator.py` (JSON write)
  - `src/clean_room_agent/report/review_orchestrator.py` (CSV-style read in `_load_author_attempt_and_validation`)

2) **No-LLM budget fallback still drops context by priority** (`P0`)
- `src/clean_room_agent/retrieval/context_assembly.py` `_trim_to_budget()` drops full files when `llm is None` and budget exceeded.
- It logs decisions, but still silently weakens context quality relative to architecture rule (re-filter upstream rather than degrade via local fallback).
- Recommendation: hard-fail when over budget and `llm is None`.

### Reviewed and acceptable under current lens

- `src/clean_room_agent/report/review_orchestrator.py`
  - Evidence chunking (`_EVIDENCE_CHUNK_CHARS`) is deterministic/lossless at chunk materialization.
  - Budget overflows hard-fail if a single unit/candidate cannot fit after batching/filtering.
  - Filters select subsets for synthesis/verdict, but this is explicit and logged through stage calls.

- `src/clean_room_agent/orchestrator/runner.py`
  - No direct truncation/slicing caps found in this file.
  - Main risk in this path is delegated caps/guards in validator/recovery/context assembly.

## Implemented Fixes (this session)

1) `report/review_orchestrator.py`
- `_load_author_attempt_and_validation` now parses `validation_results.failing_tests` strictly as JSON array of strings.
- Invalid JSON / non-list / non-string entries now raise RuntimeError with attempt_id context.

2) `retrieval/context_assembly.py`
- Removed no-LLM over-budget fallback that dropped files by priority.
- Over-budget assembly without LLM now hard-fails with explicit RuntimeError guidance.
- `_drop_by_priority` helper removed.

3) Tests updated
- `tests/retrieval/test_context_assembly.py` updated for fail-fast no-LLM behavior.
- `tests/report/test_review_orchestrator.py` gained regression tests for failing_tests JSON parsing.

4) `knowledge_base/text_parser.py`
- `_find_body_start` no longer returns hardcoded `350` when `Preface` is not found.
- Parser now fails fast with explicit `RuntimeError` so body-start assumptions are never silent.
- Added regression coverage in `tests/knowledge_base/test_text_parser.py`.

5) `execute/decomposed_adjustment.py`
- Removed failure-message excerpting (`first paragraph only`) in `extract_failure_signals`.
- `FailureSignal.message` now carries full `error_info`; oversized content hard-fails via `budget_assert`.
- Effect: no silent compression of failure evidence before LLM judgment.

6) `execute/compiler_error_classifier.py`
- Removed primary-error block extraction used to shrink compiler output before binary classification.
- Classifier and include-resolution prompts now receive full compiler error text.
- Oversized error payloads now fail fast (`budget_assert`) instead of context trimming.

7) `orchestrator` cumulative diff cap (`50000`)
- Classification: `P2 fail_fast_guard` in production path (explicit config + hard error on overflow).
- Residual hidden-assumption path removed:
  - `cap_cumulative_diff()` and `runner._cap_cumulative_diff()` no longer carry implicit default max chars.
  - Callers must pass `max_chars` explicitly.
- Config template now uses named constant `_DEFAULT_MAX_CUMULATIVE_DIFF_CHARS` for readability/traceability.

8) `models.max_tokens` derivation (`context_window // 8`)
- Classification: hidden assumption risk (budget semantics changed when omitted).
- Implemented fix:
  - `ModelRouter` now requires `[models].max_tokens` explicitly (int or per-role dict).
  - Omission now raises `RuntimeError("Missing 'max_tokens' in [models] config")`.
- Config template updated to include explicit `max_tokens = 4096` (no silent derivation behavior).
- Router tests updated to enforce required-field behavior.

9) `ModelConfig.max_tokens` dataclass default (`4096`)
- Classification: hidden assumption risk when `ModelConfig(...)` is constructed directly.
- Implemented fix:
  - Removed default from `ModelConfig.max_tokens`; constructor now requires explicit value.
  - Updated direct-construction call sites/tests to pass `max_tokens`.
- Result: both router-level config and runtime model config now require explicit output-budget intent.

10) co-change large-commit filter transparency (`co_change_max_files`)
- Classification: `P1 explicit_drop_logged` gap existed (drop happened but no durable summary log).
- Implemented fix in indexing path:
  - Added raw DB audit event `component='git_extractor'`, `event_type='co_change_commit_filter_summary'`.
  - Event detail includes: thresholds used, commits examined, eligible commits, excluded commit count, sample excluded SHAs, excluded pair-slot estimate, final kept pair count.
- Behavior unchanged: filter still excludes broad commits from co-change stats; decision is now explicitly traceable.

