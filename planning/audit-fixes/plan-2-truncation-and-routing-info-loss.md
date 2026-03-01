# Plan 2: Remove Truncation and Preserve Routing Audit Detail

**Audit findings:** T-F, B3, A3  
**Linter rule:** T-F (`test_no_format_string_truncation`)  
**Risk:** Low-medium (logging + routing return contract)

## Goal

Eliminate truncation-based information loss and ensure routing outputs preserve
omission/rejection state in caller-visible form.

## Architectural Decisions

- No log truncation for audit-relevant values.
- No key truncation for identifiers used to reconstruct decisions.
- Routing must distinguish:
  - selected by explicit verdict
  - rejected by explicit verdict
  - omitted due to parse failure/default action

## Part A: Remove Truncation

In:

- `src/clean_room_agent/retrieval/batch_judgment.py`
- `src/clean_room_agent/execute/decomposed_adjustment.py`

replace all precision-limited format specifiers (`%.Ns`) with full `%s` output
for LLM responses, parse failures, and classifier diagnostics.

Also remove any associated identifier truncation (for example `str(key)[:100]`)
in the same audit log paths.

## Part B: Preserve Routing State (A3)

In `src/clean_room_agent/retrieval/routing.py`:

1. Keep the omitted set returned by `run_binary_judgment()` (do not discard).
2. Use direct verdict access (`verdict_map[name]`).
3. Build routing reasoning from full state:
   - `selected`
   - `rejected` (false verdict and not omitted)
   - `omitted` (parse-failure/defaulted items)
4. Return reasoning that includes all three states when present.

## Part C: Persist Routing Reasoning

Ensure the caller that records routing decisions persists the returned reasoning
and omitted-stage information to raw audit data, not only transient logs.

If current storage contract is insufficient, extend it so downstream audits can
reconstruct why a stage was skipped.

## Verification

1. `pytest tests/test_transparency.py::test_no_format_string_truncation` passes.
2. `pytest tests/test_transparency.py::test_no_verdict_get_false` passes for
   routing overlap.
3. Routing tests assert reasoning includes omitted-stage information.
4. Search for `%.` + integer + `s` returns no hits in core code.

## Acceptance Criteria

- T-F passes without allowlist expansion.
- Routing no longer returns empty reasoning for mixed verdict/omission cases.
- Omitted-stage information is available in persistent audit records.
