# Transparency Review Report (Part 5)

Date: 2026-03-01
Scope:
- Consolidated, evidence-backed findings from Parts 1-4.
- Prioritization for remediation planning and execution.

Related reports:
- `protocols/audits/transparency_review_part1_part2_2026-03-01.md`
- `protocols/audits/transparency_review_part3_2026-03-01.md`
- `protocols/audits/transparency_review_part4_2026-03-01.md`

## Findings (Severity Ordered)

1. High: Over-budget refilter path degrades to heuristic dropping
- Evidence:
  - `src/clean_room_agent/retrieval/context_assembly.py:425`
- Violated rule:
  - Rule 1: fix decisions, not content degradation.
- Why it matters:
  - Budget overflow can bypass decision-correction flow and silently alter inclusion behavior.
- Fix pattern:
  - Replace heuristic fallback with fail-fast or deterministic re-batching/reduction path that preserves rule semantics.
- Test gap:
  - No direct test for this exact overflow branch.

2. High: Cleanup/finally sequencing can override root failures and break traceability continuity
- Evidence:
  - `src/clean_room_agent/orchestrator/runner.py:602`
  - `src/clean_room_agent/orchestrator/runner.py:632`
  - `src/clean_room_agent/retrieval/pipeline.py:443`
  - `src/clean_room_agent/retrieval/pipeline.py:448`
- Violated rule:
  - End-to-end traceability guarantee (root-cause preservation).
- Why it matters:
  - Secondary cleanup failures can mask primary faults or prevent archival from running.
- Fix pattern:
  - Preserve primary exception; execute cleanup steps with controlled secondary-error aggregation and explicit audit logging.
- Test gap:
  - Limited negative-path tests for exception precedence and archival execution guarantees in finally chains.

3. High: Silent defaults in trace logger can mask missing call schema fields
- Evidence:
  - `src/clean_room_agent/trace.py:65`
  - `src/clean_room_agent/trace.py:66`
  - `src/clean_room_agent/trace.py:70`
- Violated rule:
  - Fail-fast/no silent fallback for trace-critical fields.
- Why it matters:
  - Missing logging fields become empty strings instead of explicit failures/audit events.
- Fix pattern:
  - Require key presence; raise or emit explicit structured audit event when missing.
- Test gap:
  - No tests asserting failure on missing required call keys.

4. High: Review synthesis silently defaults required result fields
- Evidence:
  - `src/clean_room_agent/report/review_orchestrator.py:229`
  - `src/clean_room_agent/report/review_orchestrator.py:230`
  - `src/clean_room_agent/report/review_orchestrator.py:231`
- Violated rule:
  - Fail-fast on invalid/incomplete LLM outputs.
- Why it matters:
  - Partial LLM responses can be materialized as valid review outcomes.
- Fix pattern:
  - Treat `recommendation`, `score`, `summary` as required keys and fail on absence.
- Test gap:
  - No negative tests forcing missing synthesis keys and asserting hard failure.

5. Medium: Execute-path LLM calls lack runtime logging-client enforcement symmetry
- Evidence:
  - `src/clean_room_agent/execute/plan.py:46`
  - `src/clean_room_agent/execute/implement.py:43`
  - `src/clean_room_agent/execute/implement.py:76`
  - `src/clean_room_agent/execute/documentation.py:202`
- Violated rule:
  - Traceability invariants should not depend on caller discipline.
- Why it matters:
  - Misuse can bypass guaranteed logging behavior.
- Fix pattern:
  - Add execute-level runtime guard (same contract style as retrieval `_require_logged_client`).
- Test gap:
  - No execute negative-path tests for non-logging clients.

6. Medium: Failed passes are not consistently persisted as orchestrator pass records
- Evidence:
  - Failure-only in-memory entries at:
    - `src/clean_room_agent/orchestrator/runner.py:795`
    - `src/clean_room_agent/orchestrator/runner.py:1197`
    - `src/clean_room_agent/orchestrator/runner.py:1424`
    - `src/clean_room_agent/orchestrator/runner.py:1505`
  - Success path DB inserts exist elsewhere in same file.
- Violated rule:
  - Complete decision/action traceability in DB.
- Why it matters:
  - DB reconstruction under-reports failures.
- Fix pattern:
  - Persist explicit failed pass rows (or a dedicated attempt/failure table) for every pass branch.
- Test gap:
  - No strict assertions that all failed passes have corresponding DB records.

7. Medium: Critical update helpers can silently no-op on missing IDs
- Evidence:
  - `src/clean_room_agent/db/raw_queries.py:139`
  - `src/clean_room_agent/db/raw_queries.py:258`
- Violated rule:
  - Fail-fast on broken linkage updates.
- Why it matters:
  - Missing row updates can hide broken ID threading.
- Fix pattern:
  - Add rowcount checks and raise on zero updates.
- Test gap:
  - Missing explicit negative tests for nonexistent update targets.

8. Medium: Report/review intermediate parse defaults can suppress malformed outputs
- Evidence:
  - `src/clean_room_agent/report/review_orchestrator.py:501`
  - `src/clean_room_agent/report/review_orchestrator.py:643`
- Violated rule:
  - No silent fallback on required structured LLM outputs.
- Why it matters:
  - Missing fields can be interpreted as benign empty outputs.
- Fix pattern:
  - Require keys (`significant`, `notes`) and fail if absent.
- Test gap:
  - No targeted malformed-payload key-omission tests for these stages.

9. Medium: Inline magic defaults in report config resolution
- Evidence:
  - `src/clean_room_agent/report/orchestrator.py:122`
  - `src/clean_room_agent/report/orchestrator.py:123`
- Violated rule:
  - Config defaults should be explicit constants or required fields.
- Why it matters:
  - Behavior becomes less transparent and harder to audit/version.
- Fix pattern:
  - Replace inline literals with named constants or required config entries.
- Test gap:
  - No tests enforcing config classification policy for report-specific fields.

## Open Assumptions

1. Current runtime wiring generally uses `LoggedLLMClient` for execute paths, reducing practical exposure, but this remains a contract assumption.
2. Some warning-and-continue patterns are acceptable at operational boundaries; these were excluded unless they materially risk trace loss.

## Consolidated Remediation Priority

P0 (Immediate):
- Fix findings 1-4 (budget degradation, cleanup precedence, trace schema defaults, review synthesis defaults).

P1 (Next):
- Fix findings 5-7 (execute guard symmetry, failed-pass persistence, rowcount fail-fast updates).

P2 (Hardening):
- Fix findings 8-9 and expand static lint coverage to `report/*`.

## Suggested Verification Set

1. Add targeted tests for every P0/P1 negative path.
2. Extend structural lint suites to include report modules.
3. Add regression tests for DB completeness of failed pass traces.
