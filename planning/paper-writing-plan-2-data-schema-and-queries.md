# Plan 2: Data Schema and Query Layer

## Goal
Add raw DB structures and query APIs needed by report/review pipelines, including immutable ContextPackage storage.

## Depends On
- Plan 1 (citation types/errors reused by query-layer validation tests).

## Scope
- Raw schema updates in `src/clean_room_agent/db/schema.py`:
  - `context_packages` table:
    - `id INTEGER PRIMARY KEY`
    - `task_id TEXT NOT NULL`
    - `task_run_id INTEGER REFERENCES task_runs(id)`
    - `schema_version INTEGER NOT NULL`
    - `package_json TEXT NOT NULL`
    - `package_sha256 TEXT NOT NULL`
    - `created_at TEXT NOT NULL`
  - indexes on `task_id`, `task_run_id`.
  - `reports.citations_json TEXT`.
  - `report_reviews.citation_details_json TEXT`.
- Raw write helpers:
  - insert context package (immutable insert-only).
  - insert report revision (immutable content rows).
  - update report status/metadata only (no in-place content overwrite).
  - insert report review.
- Raw read helpers (new read module) for report/review data access.
- ContextPackage serialization support:
  - `to_dict()` / `from_dict()` for `ContextPackage` + nested models.
  - hash generation/verification contract for replay.
  - required linkage via `task_run_id` and required digest linkage in reports.

## Out Of Scope
- Full report generation logic.
- Full review replication logic.
- CLI integration.

## Work Items
1. Add schema DDL + migration helpers.
2. Add write/read query functions with typed return models.
3. Add context package serialization and hash validation utilities.
4. Add DB tests for schema, inserts, reads, and mismatch handling.

## Acceptance Criteria
1. Context packages are insert-only; no update path exists.
2. Replay load path validates `schema_version` and `package_sha256` and fails hard on mismatch.
3. Citation/review JSON columns persist and round-trip correctly.
4. Query layer can fetch all report/review required task artifacts deterministically.
5. Report content is immutable (new revision rows); only status/metadata are mutable.

## Verification
1. Run DB-focused tests for schema + query helpers.
2. Validate migrations on an existing local DB fixture.
