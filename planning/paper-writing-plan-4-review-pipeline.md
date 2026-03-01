# Plan 4: Review Pipeline (`cra review`)

## Goal
Implement peer review with strict citation audit, mandatory replication replay, and deterministic divergence reporting.

## Depends On
- Plan 1 (citation parser/validator/template rules).
- Plan 2 (schema + queries + context package load/verification).
- Plan 3 (`reports` generation contract and stored citation materialization).

## Scope
- Add review orchestrator module(s) (suggested package: `src/clean_room_agent/report/`).
- Implement review flow:
  1. Load target report and task metadata.
  2. Re-parse inline citations and validate against DB.
  3. Compare inline parse with `citations_json`; mismatch => hard `CitationMaterializationMismatchError`.
  4. Audit citation claim support.
  5. Run omission scan.
  6. Run mandatory replication replay from referenced context package.
  7. Compute deterministic divergence report:
     - touched file set equality
     - normalized edit operation tuple comparison
     - validation parity comparison
  8. Persist review result + `citation_details_json`.
- Add review-specific prompts.
- Add review preflight (separate from retrieval preflight).
- Add CLI command handler and registration:
  - `src/clean_room_agent/commands/review.py`
  - CLI entry in `src/clean_room_agent/cli.py`.

## Out Of Scope
- Cross-agent cooperation matrix beyond persisted review outputs.

## Work Items
1. Build review dataclasses (`ReplicationOutcome`, `ReviewResult`, per-citation details).
2. Implement citation audit pipeline with strict failure modes.
3. Implement replication execution and deterministic comparison.
4. Persist structured review outputs including citation-level evidence details.
5. Add command wiring and output options.
6. Add integration tests for end-to-end `cra review`.
7. Emit audit events for every citation/replication failure, retry, and terminal disposition with machine-readable reason codes.

## Acceptance Criteria
1. Review fails hard on malformed/dangling/out-of-scope citations.
2. `citations_json` mismatch is a hard failure (no auto-repair on read path).
3. Replication always runs and logs deterministic divergence fields.
4. `report_reviews` row contains aggregate metrics and `citation_details_json`.
5. `cra review <report_id>` produces reproducible, auditable output.
6. Retry/failure paths are fully logged as explicit audit events (no silent recovery).

## Verification
1. Run review unit/integration tests.
2. Manual replay of one reviewed report to confirm deterministic divergence output.
