# Transparency Review Report (Part 4)

Date: 2026-03-01
Scope:
- Repo-wide static sweep for fallback/degradation anti-patterns.
- Focus patterns:
  - `.get(..., default)` and `or <default>` fallbacks
  - warn-and-continue behavior
  - catch patterns that can hide state loss
  - cap/slice ordering sanity in retrieval/report/indexer/execute modules

Method:
- `rg`-based global scans across `src/clean_room_agent`.
- Manual triage of high-signal hits in:
  - `trace.py`
  - `report/orchestrator.py`
  - `report/review_orchestrator.py`
  - `retrieval/stage.py`
  - `llm/router.py`
  - `indexer/*`

## Confirmed Violations

1. High: Trace logger silently defaults missing call fields
- Evidence:
  - `src/clean_room_agent/trace.py:65`
  - `src/clean_room_agent/trace.py:66`
  - `src/clean_room_agent/trace.py:70`
- Pattern:
  - `call.get("response", "")`, `call.get("thinking", "")`, `call.get("error", "")`
- Why this violates transparency:
  - Missing schema fields in call records should be fail-fast or explicitly audited.
  - Silent substitution with empty strings can hide upstream logging/instrumentation breakage.

2. High: Review synthesis output is silently defaulted on missing keys
- Evidence:
  - `src/clean_room_agent/report/review_orchestrator.py:229`
  - `src/clean_room_agent/report/review_orchestrator.py:230`
  - `src/clean_room_agent/report/review_orchestrator.py:231`
- Pattern:
  - `synthesis.get("recommendation", "revise")`
  - `synthesis.get("score", 0.0)`
  - `synthesis.get("summary", "")`
- Why this violates transparency:
  - LLM structural omissions should fail explicitly.
  - Defaults permit partial/invalid synthesis outputs to look valid, masking model/output integrity failures.

3. Medium: Omission-scan and evidence-check parsing defaults can mask malformed LLM output
- Evidence:
  - `src/clean_room_agent/report/review_orchestrator.py:501`
  - `src/clean_room_agent/report/review_orchestrator.py:643`
- Pattern:
  - `data.get("significant", [])`
  - `data.get("notes", "")`
- Why this violates transparency:
  - Missing required fields in intermediate judge outputs should raise.
  - Defaults can silently collapse reviewer signal and under-report issues.

4. Medium: Report orchestrator uses inline magic defaults in config `.get(...)`
- Evidence:
  - `src/clean_room_agent/report/orchestrator.py:122`
  - `src/clean_room_agent/report/orchestrator.py:123`
- Pattern:
  - `.get("max_section_revision_rounds", 2)`
  - `.get("max_coherence_revision_rounds", 1)`
- Why this violates transparency:
  - Inline numeric defaults bypass explicit config classification and make behavior less auditable.
  - Should use named constants or required config entries with fail-fast semantics.

## Triage: Acceptable / Contextual Exceptions

1. Retrieval parameter defaults with named map are compliant
- Evidence:
  - `src/clean_room_agent/retrieval/stage.py:189`
- Reason:
  - Uses centralized `_RETRIEVAL_DEFAULTS` constants and type checks.

2. Router defaults with named constants or derivation are compliant
- Evidence:
  - `src/clean_room_agent/llm/router.py` (temperature defaults via `_DEFAULT_TEMPERATURE`, max_tokens derived)
- Reason:
  - Defaults are explicit, logged, and structured.

3. Data-structure `.get` usage in algorithm internals is acceptable
- Evidence:
  - union-find and counting patterns in similarity/decomposed planning/review internals.
- Reason:
  - Not config/data-loss fallbacks; standard deterministic map access patterns.

4. External-format parsing defaults in extractors are acceptable
- Evidence:
  - `src/clean_room_agent/extractors/dependencies.py` (`tsconfig` optional fields)
- Reason:
  - External schema keys are genuinely optional.

## Residual Enforcement Gap

- Structural fallback/transparency linting currently targets selected core dirs and does not enforce equivalent static rules over `report/*`.
- As a result, the confirmed violations above can regress without being caught by current structural test gates.

## Recommended Remediation

1. Remove silent defaults from `trace.py` required call fields; validate schema and raise/audit on missing keys.
2. Make review synthesis keys required (`recommendation`, `score`, `summary`) and fail-fast when absent.
3. Make omission/evidence check fields required in review sub-stages (no default empty values).
4. Replace inline config magic defaults in report orchestrator with named constants or required config entries.
5. Extend structural transparency/fallback lint coverage to include `src/clean_room_agent/report/*`.
