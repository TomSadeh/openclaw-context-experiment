# Transparency Review Report (Part 3)

Date: 2026-03-01
Scope:
- Data and traceability chain audit across:
  - `src/clean_room_agent/db/*`
  - `src/clean_room_agent/orchestrator/runner.py`
  - `src/clean_room_agent/retrieval/pipeline.py`

Goal:
- Verify that final outputs remain traceable through all logged decisions.
- Detect persistence/correlation failure modes that break auditability.

## Findings (Severity Ordered)

1. High: Cleanup/archival exceptions can override root failures and break the trace chain
- Evidence:
  - `src/clean_room_agent/orchestrator/runner.py:602` (`_cleanup_orchestrator`)
  - `src/clean_room_agent/orchestrator/runner.py:632` (`_git_cleanup` called before archival)
  - `src/clean_room_agent/retrieval/pipeline.py:443` (`finally:`)
  - `src/clean_room_agent/retrieval/pipeline.py:448` (`_archive_session_finally(...)` inside finally)
  - `src/clean_room_agent/retrieval/pipeline.py:461` (`_archive_session_finally` can raise RuntimeError)
- Risk:
  - In `finally` cleanup, a late archival/cleanup error can supersede the original operational failure, damaging root-cause traceability.
  - In orchestrator cleanup order, a propagated git cleanup failure can prevent session archival from running, leaving incomplete audit chain for that task.

2. Medium: Failed sub-passes are not consistently persisted in `orchestrator_passes`
- Evidence:
  - Success paths insert orchestrator pass rows (e.g. `runner.py:717`, `runner.py:778`, `runner.py:1407`, `runner.py:1479`).
  - Multiple failure paths only append in-memory `pass_results` with `task_run_id=None` and do not insert failure pass rows:
    - `runner.py:795` (part_plan failure)
    - `runner.py:1197` (step_implement failure)
    - `runner.py:1424` (test_plan failure)
    - `runner.py:1505` (test_implement failure)
- Risk:
  - DB reconstruction of orchestration history is incomplete for failures.
  - A human tracing output via DB alone may miss failed/aborted pass attempts.

3. Medium: Update helpers silently no-op when target rows are missing
- Evidence:
  - `src/clean_room_agent/db/raw_queries.py:139` (`update_run_attempt_patch`)
  - `src/clean_room_agent/db/raw_queries.py:258` (`update_orchestrator_pass_sha`)
  - Both execute `UPDATE ... WHERE id = ?` without rowcount checks or raises.
- Risk:
  - If ID threading breaks upstream, updates silently disappear.
  - This creates hidden state divergence between actual runtime events and stored audit trail.

## Coverage Notes

- Existing tests verify many positive traceability chains (`tests/db/test_raw_queries_phase3.py`, `tests/orchestrator/test_runner.py`).
- Current tests focus less on negative-path persistence integrity for:
  - cleanup exception precedence/ordering,
  - guaranteed failed-pass persistence records,
  - mandatory rowcount checks for critical update helpers.

## Recommended Remediation

1. Guard cleanup-finally blocks to preserve primary exceptions and continue best-effort archival/closure with explicit secondary error logging.
2. Persist explicit failure records in `orchestrator_passes` (or dedicated pass-attempt table) for all failed pass branches.
3. Add rowcount checks to `update_run_attempt_patch` and `update_orchestrator_pass_sha` and raise on missing target rows.
4. Add targeted tests for these negative paths to enforce traceability guarantees continuously.
