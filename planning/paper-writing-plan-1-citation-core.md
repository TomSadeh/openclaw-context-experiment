# Plan 1: Citation Core (Parser + Validation)

## Goal
Implement deterministic, fail-fast citation parsing and validation per `planning/citation-reference-spec.md`.

## Depends On
- None (first slice).

## Scope
- Add citation parser module (suggested path: `src/clean_room_agent/report/citations.py`).
- Implement canonical grammar parsing for `[@raw:<table>:<id>]` and ranges.
- Implement allowlist enforcement.
- Implement boundary-aware task scoping (`== target_task_id` or `target_task_id + ":"`).
- Implement resolution/scope validation logic against a resolver interface (DB adapter comes later).
- Implement mandatory report template checks:
  - `# Abstract`
  - `# Problem Statement`
  - `# Methodology`
  - `# Results`
  - `# Appendix`
- Implement hard-error types:
  - `CitationParseError`
  - `CitationResolutionError`
  - `CitationScopeError`
  - `CitationCoverageError`
  - `ReportStructureError`
  - `CitationMaterializationMismatchError`

## Out Of Scope
- DB schema migrations.
- DB-backed citation resolution queries.
- Report/review orchestrators.
- CLI command wiring.

## Work Items
1. Define dataclasses/types for `CitationRef` and parse results.
2. Implement single-pass parser with line/column position tracking.
3. Implement template validator for exact heading contract.
4. Implement citation coverage checks by section.
5. Implement validator entry points for authoring/review contexts.
6. Add unit tests from the citation spec matrix, plus boundary tests (`TASK-1` vs `TASK-10`).
7. Provide a resolver protocol/stub used by validators so hard errors are deterministic before DB integration.

## Acceptance Criteria
1. Any malformed `[@` token fails with position-aware `CitationParseError`.
2. Unknown/excluded table fails parse immediately.
3. Out-of-scope references fail with `CitationScopeError`.
4. Missing required headings fail with `ReportStructureError`.
5. Missing required section citations fail with `CitationCoverageError`.
6. Tests cover valid, parse-error, resolution-error, and structure-error cases.
7. Resolution/scope errors are deterministically produced through the resolver interface without DB fallbacks.

## Verification
1. Run parser/validator unit tests only.
2. Confirm no silent fallback behavior.
