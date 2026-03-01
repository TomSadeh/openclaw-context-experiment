# Plan 3: Report Pipeline (`cra report`)

## Goal
Implement deterministic report generation with mandatory citation validation and persisted report artifacts.

## Depends On
- Plan 1 (citation parser/validator).
- Plan 2 (schema + query layer + context package persistence).

## Scope
- Add report orchestrator module(s) (suggested package: `src/clean_room_agent/report/`).
- Implement report flow:
  1. Load work data from raw DB by `task_id`.
  2. Generate outline.
  3. Draft sections sequentially.
  4. Run faithfulness check after each section.
  5. Retry/revise on citation/faithfulness failures.
  6. Run coherence review and final revision.
  7. Persist report content + `citations_json` + required `context_package_id`/`context_package_sha256` linkage.
- Add report-specific prompts.
- Add report preflight (separate from retrieval preflight).
- Add CLI command handler and registration:
  - `src/clean_room_agent/commands/report.py`
  - CLI entry in `src/clean_room_agent/cli.py`.

## Out Of Scope
- Full peer review flow.
- Replication compare logic.

## Work Items
1. Build report dataclasses (`ReportSection`, `ReportOutline`, `SectionDraft`, `CoherenceResult`, `ReportResult`).
2. Implement orchestrator control loop with fail-fast section gating.
3. Integrate citation parser/validator into faithfulness pass.
4. Persist inline markdown + materialized `citations_json` in one transaction.
5. Add command wiring and output formatting options.
6. Add unit/integration tests for end-to-end `cra report`.
7. Emit audit events for every validation failure, retry trigger, retry count increment, and terminal failure.

## Acceptance Criteria
1. Report fails hard on malformed/unresolved/out-of-scope citations.
2. Required template headings are enforced.
3. `reports` row includes deterministic citation materialization.
4. All LLM calls are traceable via existing logging path (`task_id`-linked).
5. `cra report <task_id>` produces structured markdown and DB record.
6. Retry/failure path is fully traceable via explicit audit events (no silent retries).

## Verification
1. Run report unit tests and command integration tests.
2. Manually inspect one generated report and verify citation resolution against raw DB.
