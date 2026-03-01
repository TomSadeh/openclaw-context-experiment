# Refactor Audit - 2026-03-01

## Goal

Simplify the codebase by reducing module size, removing duplication, and improving separation of concerns without changing runtime behavior.

## Findings Summary

1. `orchestrator/runner.py` is oversized and multi-responsibility.
2. `report/orchestrator.py` and `report/review_orchestrator.py` duplicate core stage plumbing.
3. `commands/*` repeats config/logging/trace lifecycle patterns.
4. Budget/stage resolution logic is duplicated between command layer and orchestrator.
5. `commands/plan.py` depends on runner private helpers.
6. `config.create_default_config()` is a large inline template string.
7. DB query modules are broad and grouped by file rather than domain.
8. `retrieval/pipeline.py` and `execute/prompts.py` are broad and split candidates.

## Execution Plan

### Phase 1 - Foundation (small, low-risk)

- [x] Extract orchestrator settings/policy helpers into a shared module.
- [x] Remove command imports of runner private helpers.
- [ ] Keep compatibility wrappers/aliases while migrating.

### Phase 2 - Dedup shared helpers

- [x] Extract shared report/review stage helpers into `report/common_*`.
- [x] Extract command runtime bootstrap (`load config`, `logging`, `trace`) into shared helper(s).

### Phase 3 - Structural splits

- [ ] Split `orchestrator/runner.py` by lifecycle:
  - [x] init/context
  - [~] execution loop (helper extraction in progress)
  - [x] rollback/recovery
  - [x] cleanup/finalization
  - [ ] single-pass path
- [ ] Split DB query modules by domain (`task_runs`, `orchestrator`, `reporting`, `enrichment`, `indexing`).

### Phase 4 - Template and prompt organization

- [ ] Move default config template to a file-based/template-driven approach.
- [ ] Split `execute/prompts.py` by workflow area (plan/implement/scaffold/doc).
- [ ] Split `retrieval/pipeline.py` into run loop vs session archive/resume concerns.

## Current Work Item

Phase 3, item 1:
- Lifecycle extraction started:
  - Added `orchestrator/lifecycle.py` for init/context/session archive/finalize/cleanup.
  - Kept `runner.py` compatibility wrappers for existing tests and patch points.
- Rollback/recovery extraction completed:
  - Added `orchestrator/recovery.py` for cumulative diff + rollback helpers.
  - Kept `runner.py` compatibility wrappers for existing tests and patch points.
- Execution helper extraction started:
  - Added `orchestrator/common.py` for topological sort, task-run lookup, temp-plan writing, and LLM flush/token helpers.
  - Kept `runner.py` compatibility wrappers for existing tests and patch points.
- Next slice: extract the run-loop body (`run_orchestrator` / `run_single_pass`) into dedicated module(s).
