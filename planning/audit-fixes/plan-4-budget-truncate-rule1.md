# Plan 4: Remove `budget_truncate()` and Enforce Rule 1 Budget Discipline

**Audit finding:** A2  
**Principle:** Context Curation Rule 1 (no degradation)  
**Risk:** Medium-high (changes overflow handling in analysis/classifier paths)

## Goal

Delete prompt-assembly truncation and replace it with fail-fast budget checks
plus deterministic, relevance-ordered pre-filtering.

## Architectural Decisions

- `budget_truncate()` is disallowed because it degrades content after curation.
- Over-budget content must trigger explicit failure unless a deterministic
  pre-filter step has already selected a smaller, relevance-ordered subset.
- No count caps without ordering and justification.
- No byte slicing, substring slicing, or format truncation in replacement path.

## Step 1: Introduce Non-Truncating Budget Check

Add `budget_assert(...)` in place of `budget_truncate(...)` behavior:

- Returns content unchanged if within budget.
- Raises with stage context when over budget.
- Performs no mutation and no fallback.

## Step 2: Replace Each Caller with Structured Pre-Filter + Assert

Current callers are in error/adjustment analysis. Each caller must implement a
deterministic pre-filter that selects by explicit relevance criteria before
`budget_assert(...)`.

Required per caller:

1. Define ordering criterion (for example: direct file/step linkage, recency,
   parser-extracted primary error block, explicit failure association).
2. Select units in order until budget fit, recording selected and dropped units.
3. Persist selection/dropped audit data (identity + reason), not only totals.
4. Run `budget_assert(...)` on assembled result.

If no deterministic relevance ordering can be justified for a caller, raise and
stop rather than introducing arbitrary caps.

## Step 3: Remove `budget_truncate()`

After all callers are migrated:

1. Delete `budget_truncate()` implementation.
2. Remove imports/usages.
3. Add/keep tests that fail on any reintroduction of truncation patterns.

## Migration Sequence

1. Add `budget_assert(...)` and tests.
2. Migrate compiler-error classification caller.
3. Migrate failure-signal extraction caller.
4. Migrate root-cause diff-context caller.
5. Delete `budget_truncate()` and run full suite.

## Verification

1. Unit tests: over-budget input raises (no mutation).
2. Unit tests: each pre-filter emits ordered selection with audit artifacts.
3. Search confirms zero `budget_truncate(` call sites.
4. Transparency tests pass, including no new truncation pattern regressions.
5. Full suite passes.

## Acceptance Criteria

- No prompt assembly path truncates already-curated content.
- Over-budget cases are either pre-filtered structurally or fail fast.
- Audit records can reconstruct what was excluded and why.
