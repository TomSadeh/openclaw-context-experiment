# Plan 3: Fail Fast on Missing Signals and Close Audit Gaps

**Audit findings:** A1, A4, B4, B5  
**Linter rule:** None (behavioral/data-contract fixes)  
**Risk:** Medium (intentional contract tightening)

## Goal

Remove silent success paths and ambiguous states in task analysis, audit scoring,
scope candidate capping, and validation result persistence.

## A1: Unknown Task Type Must Raise

File:

- `src/clean_room_agent/retrieval/task_analysis.py`

Changes:

1. Stop assigning `"unknown"` as a fallback task type.
2. If no rule matches, raise `ValueError` with task words + rule summary.
3. Remove `"unknown"` from task type validation constants/enums.
4. Delete downstream `"unknown"` handling branches; they hide classification
   failure instead of surfacing it.

## A4: Zero LLM Calls Is Not a Score

File:

- `src/clean_room_agent/audit/runner.py`

Changes:

1. Replace zero-call score fallback with a hard failure path.
2. If total retrieval LLM calls is zero, raise an explicit exception (for
   example `ValueError` with task id and metric name).
3. Do not substitute `1.0`, `0.0`, or any sentinel float.

Rationale: score is undefined when no observations exist. Fabricating a number
is silent data corruption.

## B4: Log and Persist Dropped Scope Candidates

File:

- `src/clean_room_agent/retrieval/scope_stage.py`

Changes:

1. Keep ordering-before-cap behavior (already required by Rule 6).
2. For each capped tier, emit full dropped candidate details at normal audit
   visibility (not debug-only):
   - path / file id
   - score
   - reason/tier
3. Persist dropped candidate details into raw audit records, not just logs.
4. Include kept and dropped counts as summary fields.

Do not log only counts. Counts without identities are not auditable.

## B5: Distinguish "Not Run" vs "Ran and Passed"

File:

- `src/clean_room_agent/db/raw_queries.py`

Changes:

1. Add `tests_executed` column to `validation_results`.
2. Make `tests_executed` an explicit required argument to
   `insert_validation_result(...)` (no default).
3. Update all callers to pass `tests_executed` intentionally on every write.
4. Backfill migration value for historical rows as `0` (unknown/not recorded),
   and treat legacy rows as legacy state during analysis.

No default parameter is allowed because it silently picks a meaning.

## Verification

1. Task analysis tests include unmatched-input case that now raises.
2. Audit runner tests assert zero-call path raises.
3. Scope-stage tests verify dropped candidate identities are persisted.
4. Validation-result tests verify `tests_executed` is required and stored.
5. Full suite passes.

## Acceptance Criteria

- No silent `"unknown"` task type can flow through retrieval.
- No fabricated parse-success score exists for zero-call inputs.
- Scope capping produces reconstructable audit trail of dropped items.
- Validation rows encode test execution state unambiguously.
