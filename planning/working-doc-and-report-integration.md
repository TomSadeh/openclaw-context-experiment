# Plan: Per-Task Working Documentation + Report Integration

## Context

The orchestrator currently produces one artifact per task: code. The target workflow requires three:
1. **Code** (exists) - patches applied and validated
2. **Working doc** (NEW) - structured document capturing decisions, failures, gotchas
3. **Paper** (exists as `cra report`, needs integration into orchestrator)

This implements Stage 1 (capture) from `protocols/design_records/documentation_curation_pipeline.md` plus deterministic working doc assembly and report integration. Stage 3 (3-instance peer review curation) is deferred.

## Design Decisions

- **Working doc is deterministic** - no LLM call. Notes already have structured content (title, content, related_files). Assembly is mechanical: group by category, sort deterministically, render markdown. The paper/report is the LLM-synthesized polished version.
- **Notes use session DB** - `set_state()` with `note:*` key prefix. No schema changes. Notes ride the existing session archive to raw DB for free.
- **Note keys are collision-safe and traceable** - do not key only by title. Use sequence-based keys: `note:{seq:06d}:{category}:{slug}` so duplicate titles cannot overwrite.
- **Timestamp and ordering are explicit** - use UTC ISO-8601 timestamps and deterministic sort `(timestamp, seq, key)` inside a fixed category order constant.
- **Report integration is non-fatal** - if report generation fails, log warning and continue. The code and working doc are the primary deliverables.
- **Report integration is auditable** - emit raw DB `audit_events` for report started/succeeded/failed (not just logger warnings).
- **Finalization split** - move `_finalize_orchestrator_run()` out of the finally block into the try block (before report generation), so the raw DB has status data when the report queries it. Cleanup (session archive + git) remains in finally as idempotent fallback only.

## Implementation Order

### Step 1: Dataclasses (`src/clean_room_agent/execute/dataclasses.py`)

Add two dataclasses after `ValidationResult`, before the orchestrator section:

```python
@dataclass
class NoteEntry(_SerializableMixin):
    category: str      # decision | failure | gotcha | limitation | status
    module: str        # logical module name
    title: str
    content: str       # 2-5 sentences
    related_files: list[str] = field(default_factory=list)
    timestamp: str = ""
    _REQUIRED = ("category", "module", "title", "content")
    _NON_EMPTY = ("category", "module", "title", "content")

@dataclass
class WorkingDocResult(_SerializableMixin):
    task_id: str
    status: str        # "complete" | "empty"
    note_count: int
    output_path: str
    categories: dict[str, int] = field(default_factory=dict)
    _REQUIRED = ("task_id", "status", "note_count", "output_path")
    _NON_EMPTY = ("task_id", "output_path")
```

Add `working_doc_path: str | None = None` and `report_id: int | None = None` to `OrchestratorResult`.

### Step 2: Working doc module (`src/clean_room_agent/execute/working_doc.py`) - NEW FILE

Three functions:

**`capture_note(session_conn, *, category, module, title, content, related_files)`**
- Validates category against `VALID_CATEGORIES`
- Validates `related_files` is `list[str]` (fail-fast on malformed note payload)
- Increments session counter (for example `notes:seq`)
- Builds key: `note:{seq:06d}:{category}:{slug}` where slug = slugified title
- Creates `NoteEntry`, calls `set_state()`
- Returns the key

**`collect_notes(session_conn) -> list[NoteEntry]`**
- `list_keys(session_conn, prefix="note:")` -> deserialize each -> parse sequence from key -> sort by `(timestamp, seq, key)`
- Malformed notes: log warning, skip (not crash)

**`assemble_working_doc(session_conn, task_id, task_description, repo_path, *, status) -> WorkingDocResult`**
- Calls `collect_notes()`
- Groups by category in fixed order constant: decision -> failure -> gotcha -> limitation -> status
- Renders markdown with header (task_id, description, status, note count) + sections per category
- Writes to `.clean_room/reports/{task_id}/working_doc.md`
- Returns `WorkingDocResult`

Reuses: `set_state`/`get_state`/`list_keys` from `db/session_helpers.py`, `NoteEntry`/`WorkingDocResult` from `execute/dataclasses.py`.

### Step 3: Config + settings

**`config.py`** - Add to `[orchestrator]` template section:
```toml
# working_doc = true
# report_on_completion = false
```

**`orchestrator/settings.py`** - Add two functions following existing pattern (`_use_decomposed_planning` etc.):
- `working_doc_enabled(config) -> bool` (Supplementary, default True)
- `report_on_completion_enabled(config) -> bool` (Supplementary, default False)

### Step 4: Lifecycle split (`src/clean_room_agent/orchestrator/lifecycle.py`)

- Add `finalized: bool = False` field to `_OrchestratorContext`
- In `_cleanup_orchestrator()`, guard the finalization call: `if not ctx.finalized: _finalize_orchestrator_run(...)`
- This allows runner.py to call finalization explicitly before report generation, with cleanup only as fallback if explicit finalization never ran (crash path)

### Step 5: Report scoping fix (`src/clean_room_agent/report/`)

The report's `_load_latest_context_package()` and preflight's context_package check use exact `task_id` match. Orchestrator sub-tasks use IDs like `{task_id}:meta_plan`, so no context_package exists for the root task_id.

**`report/preflight.py`** - Change context_package count query:
```sql
WHERE task_id = ? OR task_id LIKE ?   -- params: (task_id, f"{task_id}:%")
```

**`report/orchestrator.py`** - Same change in `_load_latest_context_package()`.

Backward-compatible: standalone `cra report` still works (OR clause handles both).

### Step 6: Note capture hooks (`src/clean_room_agent/orchestrator/runner.py`)

15 hooks at key decision points. Each is a single `capture_note()` call (3-8 lines). No LLM calls.

| # | Event | Category | Location |
|---|-------|----------|----------|
| 1 | Planning mode selection (decomposed vs monolithic) | decision | After meta-plan config check |
| 2 | Meta-plan completion (N parts identified) | status | After `set_state("meta_plan", ...)` |
| 3 | Part-plan failure | failure | In part-plan except block |
| 4 | Scaffold eligibility decision | decision | After `is_c_part()` check |
| 5 | Scaffold compilation failure | failure | Scaffold rollback path |
| 6 | Compiler error classified | failure | After `classify_compiler_error()` |
| 7 | Deterministic include fix applied | gotcha | After successful recompile |
| 8 | Function max retries exhausted | failure | All attempts failed |
| 9 | Code step implement failure | failure | Step exception handler |
| 10 | Adjustment limit reached | limitation | `adj_count >= max_adj_rounds` |
| 11 | Adjustment revised steps | decision | After step list splice |
| 12 | Doc pass skipped (with reasons) | status | Gate check failed |
| 13 | Validation failure -> rollback | failure | Rollback path |
| 14 | Validation success | status | Success path |
| 15 | Part completion | status | `parts_completed` incremented |

### Step 7: Orchestrator integration (`src/clean_room_agent/orchestrator/runner.py`)

After the status determination block (end of parts loop), still inside the try block:

```
# 1. Working doc assembly (deterministic, always if notes exist)
if working_doc_enabled(config):
    working_doc_result = assemble_working_doc(session_conn, task_id, task, repo_path, status=status)
    set_state(session_conn, "working_doc", working_doc_result.to_dict())

# 2. Finalize orchestrator run (write status to raw DB)
_finalize_orchestrator_run(raw_conn, orch_run_id, status, ...)
ctx.finalized = True

# 3. Report generation (optional, non-fatal, auditable)
if report_on_completion_enabled(config) and status in ("complete", "partial"):
    insert_audit_event(..., component="report", event_type="generation_started", ...)
    report_result = generate_report(repo_path, task_id, config, trace_logger)
    write report to .clean_room/reports/{task_id}/paper.md
    insert_audit_event(..., component="report", event_type="generation_succeeded", ...)
# on exception:
insert_audit_event(..., component="report", event_type="generation_failed", detail=str(e), ...)
logger.warning(...)
```

All three are wrapped in individual try/except with structured audit events + `logger.warning` - non-fatal. The OrchestratorResult gets `working_doc_path` and `report_id` populated.

Also add minimal hooks to `run_single_pass()`: capture note on success/failure of the single implementation step, assemble working doc, optionally generate report.

### Step 8: Tests (`tests/execute/test_working_doc.py`) - NEW FILE

**`capture_note` tests:**
- Valid capture for each of 5 categories
- Invalid category -> `ValueError`
- Key format: `note:{seq}:{category}:{slug}`
- Slug handles spaces, special chars, long titles, empty strings
- Round-trip: capture -> `get_state` -> matches
- Duplicate titles create distinct keys (no overwrite)
- Invalid `related_files` type/shape fails fast

**`collect_notes` tests:**
- Empty session -> empty list
- Multiple notes sorted by timestamp
- Timestamp ties are deterministic (seq/key tie-break)
- Malformed note values skipped (not crash)
- Non-dict values skipped

**`assemble_working_doc` tests:**
- No notes -> "empty" status doc with placeholder text
- Notes grouped by category in correct order
- Empty categories omitted
- All fields rendered (module, files, timestamp, content)
- Output file created at correct path
- WorkingDocResult metadata correct

**`NoteEntry` / `WorkingDocResult` tests:**
- `to_dict()` / `from_dict()` round-trip
- Required field validation
- Non-empty validation

**Runner integration tests (in existing `tests/orchestrator/test_runner.py`):**
- Note hooks fire (verify `set_state` called with `note:` prefix keys)
- Working doc assembly called when enabled, skipped when disabled
- Report generation called when enabled + status complete/partial
- Report generation skipped when disabled or status failed
- Report failure non-fatal
- Report audit events emitted on started/succeeded/failed
- `ctx.finalized` prevents double finalization
- OrchestratorResult fields populated

## Files Summary

| File | Action | What |
|------|--------|------|
| `execute/dataclasses.py` | Edit | Add `NoteEntry`, `WorkingDocResult`; extend `OrchestratorResult` |
| `execute/working_doc.py` | Create | `capture_note`, `collect_notes`, `assemble_working_doc` |
| `orchestrator/settings.py` | Edit | Add `working_doc_enabled()`, `report_on_completion_enabled()` |
| `orchestrator/lifecycle.py` | Edit | Add `finalized` field, guard in `_cleanup_orchestrator` |
| `orchestrator/runner.py` | Edit | 15 note hooks + working doc assembly + report integration |
| `report/preflight.py` | Edit | Scope-aware context_package query |
| `report/orchestrator.py` | Edit | Scope-aware `_load_latest_context_package` |
| `config.py` | Edit | Add 2 config template lines |
| `tests/execute/test_working_doc.py` | Create | Unit tests for working_doc module |
| `tests/orchestrator/test_runner.py` | Edit | Integration tests for hooks + assembly + report |

## Verification

```bash
# Unit tests for new module
python -m pytest tests/execute/test_working_doc.py -v --basetemp .pytest_tmp

# Integration tests
python -m pytest tests/orchestrator/test_runner.py -v --basetemp .pytest_tmp

# Full suite (nothing broken)
python -m pytest tests/ -x --basetemp .pytest_tmp

# Manual smoke test (requires Ollama + models)
cra init && cra index && cra solve "add a hello world function to main.c"
# Check: .clean_room/reports/<task_id>/working_doc.md exists
```