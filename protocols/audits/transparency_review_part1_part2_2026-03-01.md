# Transparency Review Report (Part 1 + Part 2)

Date: 2026-03-01
Scope:
- Part 1: Rule-to-test coverage mapping for transparency requirements in `CLAUDE.md`
- Part 2: Runtime-path audit of `retrieval/`, `llm/`, and `execute/`

Method:
- Reviewed structural enforcement tests (`tests/test_transparency.py`, `tests/test_no_fallbacks.py`).
- Reviewed targeted transparency and retrieval tests (`tests/test_transparency_t2.py`, `tests/retrieval/*`, `tests/test_p0_p1_fixes.py`).
- Audited runtime call paths and invariants in:
  - `src/clean_room_agent/retrieval/*`
  - `src/clean_room_agent/llm/*`
  - `src/clean_room_agent/execute/*`
  - execution wiring in `src/clean_room_agent/orchestrator/runner.py` and `src/clean_room_agent/commands/plan.py`

## Findings (Severity Ordered)

1. High: Budget-overflow refilter can silently downgrade to heuristic dropping
- Evidence:
  - `src/clean_room_agent/retrieval/context_assembly.py:425`
  - In `_refilter_files()`, when the refilter prompt itself exceeds budget, the code logs warning and falls back to `_drop_by_priority(...)`.
- Why this violates transparency principle:
  - Violates Rule 1 ("No degradation. Fix decisions, not content.").
  - The architecture expects over-budget situations to be resolved by decision correction, not fallback heuristic dropping.
- Current behavior:
  - Falls back to non-LLM priority dropping when refilter prompt is too large.
- Test coverage gap:
  - No direct test found for the "refilter prompt too large" fallback branch in `tests/retrieval/test_context_assembly.py`.

2. Medium: Execute-path LLM calls lack runtime enforcement for logging-capable client
- Evidence:
  - `src/clean_room_agent/execute/plan.py:46`
  - `src/clean_room_agent/execute/implement.py:43`
  - `src/clean_room_agent/execute/implement.py:76`
  - `src/clean_room_agent/execute/documentation.py:202`
- Why this is a transparency risk:
  - Retrieval paths enforce logging-capable clients at runtime (`_require_logged_client(...)` pattern).
  - Execute paths rely on caller discipline/type hints only. If misused, LLM calls could run without guaranteed flush/log behavior.
- Current behavior:
  - Orchestrator and command wiring generally pass `LoggedLLMClient`, so typical runtime is compliant.
  - No hard runtime guard inside execute functions themselves.
- Test coverage gap:
  - No negative-path tests asserting execute functions reject non-logging clients.

3. Medium: Structural transparency linting has bounded scope and broad allowlist exemptions
- Evidence:
  - Structural scans limited to `_CORE_DIRS` in:
    - `tests/test_transparency.py:30`
    - `tests/test_no_fallbacks.py:28`
  - Broad catch-and-continue exemptions:
    - `tests/test_no_fallbacks.py:77` (`retrieval/pipeline.py`, line `-1`)
    - `tests/test_no_fallbacks.py:82` (`orchestrator/runner.py`, line `-1`)
- Why this is a transparency risk:
  - Modules outside `_CORE_DIRS` are not covered by the same structural anti-pattern checks.
  - File-wide (`-1`) allowlist entries can mask new violations introduced later in those files.
- Current behavior:
  - Many high-value checks exist and are effective in covered directories.
  - Enforcement blind spots remain for excluded areas and broadly allowlisted files.

## Coverage Assessment Summary

Strong coverage:
- R2 default-deny behavior in retrieval stages.
- R3 prompt budget validation in major retrieval and execute prompt builders.
- R4 parsed-structure usage in context rendering.
- R5 framing-accounting behavior.
- R6 ordered caps with explicit relevance criteria.

Primary gaps:
- Fallback branch behavior when refilter prompt is over budget.
- Runtime contract enforcement symmetry between retrieval and execute paths.
- Structural lint scope breadth and granularity of allowlist exemptions.

## Recommended Next Actions

1. Replace refilter overflow fallback with fail-fast or deterministic re-batching path that preserves Rule 1.
2. Add execute-level `_require_logged_client(...)` runtime checks (plan/implement/documentation and related entry points).
3. Add tests for:
   - refilter-overflow branch behavior,
   - execute client contract negative paths,
   - narrower targeted exceptions replacing file-wide `-1` allowlist entries where practical.
4. Expand structural lint scan scope or introduce companion scans for uncovered directories.
