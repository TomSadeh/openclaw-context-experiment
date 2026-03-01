# Plan 1: Enforce Direct Verdict Map Access

**Audit findings:** T-E, C1, C2  
**Linter rule:** T-E (`test_no_verdict_get_false`)  
**Risk:** Low (mechanical, fail-fast hardening)

## Goal

Remove all `.get(key, False)` reads on verdict maps produced by
`run_binary_judgment()`, and replace them with direct key access so missing keys
raise immediately.

## Architectural Decision

`run_binary_judgment()` is the single source of truth for verdict key coverage.
After it returns, all queried keys must exist in `verdict_map`.

- Missing key must crash (`KeyError`), not silently map to `False`.
- No fallback branch, no soft checks, no defensive `.get()`.

## Scope

Replace every verdict-map pattern of this form:

```python
verdict_map.get(key, False)
```

with:

```python
verdict_map[key]
```

Apply this in:

- `src/clean_room_agent/retrieval/precision_stage.py`
- `src/clean_room_agent/retrieval/routing.py`
- `src/clean_room_agent/retrieval/similarity_stage.py`
- `src/clean_room_agent/execute/decomposed_adjustment.py`
- `src/clean_room_agent/execute/decomposed_plan.py`
- `src/clean_room_agent/execute/decomposed_scaffold.py`

## Special Case: Non-Canonical Verdict Stores

If a map is not the direct output of `run_binary_judgment()` (for example,
copied/aggregated into a dataclass), do not use `.get(..., False)`.

Required handling:

- Either prove all keys are present by construction and use direct access.
- Or add an explicit invariant check at construction time that validates full
  key coverage and raises with context if missing.

Do not add lookup-time fallbacks.

## Verification

1. `pytest tests/test_transparency.py::test_no_verdict_get_false` passes.
2. Repository search shows no remaining `.get(` verdict-map sites with `False`
   fallback in core code paths.
3. Any tests using mocked verdict maps include complete key coverage.

## Acceptance Criteria

- T-E passes with zero new allowlist entries.
- No behavior changes for valid inputs.
- Missing verdict keys now fail fast and visibly.
