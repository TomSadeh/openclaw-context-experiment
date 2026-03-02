# Plan: `cra run` Command + C Documentation Pass (Fail-Fast + Transparency Compliant)

## Context

Two blockers for end-to-end workflow:
1. No integrated command: users manually chain `cra solve` then `cra report`.
2. Documentation pass is Python-only: C/H files skip doc updates.

Current baseline already shipped (do not regress):
- Full test suite state: **158 passing**.
- Every `retrieval_llm_calls` insert path now carries provenance columns:
  - `model` (existing)
  - `model_version` (new)
  - `adapter` (new)
  - `generation_params` (new)
- Phase-4 provenance values remain `NULL` by default until model routing/config provides them.
- This plan must preserve that behavior unchanged while implementing `cra run` and C doc pass.

This revision enforces:
- single producer for report artifacts per task run
- explicit trace continuity on real `task_id`
- fail-fast command behavior for `cra run`
- default-deny C doc edit policy with bounded documentation zones

Assumption for this repo/workflow:
- This implementation targets C projects only. Documentation pass behavior is specified for `.c`/`.h`.

## Part A: `cra run` Command

### Behavior contract

`cra run <task>` orchestrates solve and report as one command, but must preserve deterministic provenance.

Rules:
1. `run_orchestrator` / `run_single_pass` remains the single source of solve status and task identity.
2. Report generation must have a single producer:
   - Preferred: orchestrator-owned via `orchestrator.report_on_completion = true`.
   - `cra run` must not generate a second report when orchestrator already did.
3. If report is part of `cra run` contract and report generation fails, command exits non-success (fail-fast).
4. Trace must be bound to final task id:
   - initialize trace logger with temporary id
   - call `trace_logger.update_task_id(result.task_id)` immediately after solve

### Implementation shape

**`src/clean_room_agent/cli.py`**
- Add `run` command registration with `--output` path option.

**`src/clean_room_agent/commands/run.py`** (new)
- Bootstrap config exactly as `solve`.
- Run solve (`run_orchestrator` or `run_single_pass`).
- Immediately re-bind trace to solved `task_id`.
- Print status/task/working-doc path from solve result.
- Report handling:
  - If solve status is `failed`: skip report and return non-success.
  - If solve status is `complete`/`partial`:
    - If `result.report_id` already exists, reuse stored report content (load from raw DB by id), validate `report.task_id == result.task_id`, emit a report reuse audit event, and write `--output` if requested.
    - Else generate one report, persist once, write output path.
- Any report failure in this phase is a command failure.

### Transparency and fail-fast constraints

- No dual-write report behavior.
- No "best effort" report swallow in `cra run`.
- Always print/report exact `task_id` used for DB linkage.
- If report content cannot be loaded by existing `report_id`, hard error (data integrity failure).
- Command failure mechanism is explicit: raise `click.ClickException` (or `RuntimeError` that is converted to non-zero exit by CLI boundary), never silent return.
- Do not change LLM-call provenance semantics in this plan:
  - keep writing `model_version`, `adapter`, `generation_params` via existing raw-query contract
  - keep defaults as `NULL` when unset

### Tests

**`tests/test_cli.py`**
- command registration and argument validation for `run`.

**`tests/commands/test_run.py`** (new)
- solve complete + report already present: does not call generator again.
- solve complete + no report: generates exactly once.
- solve partial: report still generated (single producer).
- solve failed: report skipped and command exits non-success.
- report generation failure: command exits non-success.
- trace logger `update_task_id(result.task_id)` called.
- existing `report_id` with mismatched `task_id` fails hard.
- report reuse path emits one audit event.
- `--output` writes report content.

**Regression guard for shipped provenance behavior**
- Add/retain assertions that new `cra run` flows still write `retrieval_llm_calls` rows with provenance columns present.
- Verify null-default behavior remains intact when no Phase-4 config is set:
  - `model_version IS NULL`
  - `adapter IS NULL`
  - `generation_params IS NULL`

## Part B: C Documentation Pass

### Behavior contract

Enable C/H doc pass while preserving default-deny semantics:
- edits may only touch approved documentation comment zones
- non-C files are deterministically skipped by documentation execution path (with explicit log/audit note), and verifier returns `False` for non-C
- parser availability for C is fail-fast on first C doc-pass use (not global startup)

### Scope of allowed C comment edits

Do not treat every `comment` node as documentation.

Allowed zones:
1. File header comment block at top-of-file before first declaration/directive body.
2. Comments directly attached to top-level declarations:
   - function definitions/declarations
   - struct/enum/typedef declarations
3. Doxygen blocks (`/** ... */`, `///`) near declarations.

Disallowed by verifier:
- comments inside executable statement blocks (`if`, `for`, function body internals) unless directly part of existing declaration doc block policy.
- commented-out code transformations that alter non-doc semantics by masking.

Attachment criteria (must be deterministic):
- A comment is "attached" only if:
  - it is an immediate previous named sibling of a top-level declaration under the same parent, allowing only newline/comment trivia between them, and
  - there is no blank-line gap greater than one logical line.
- Inline trailing comments on declaration lines are allowed only for that declaration line.
- Any comment range not meeting these criteria is treated as non-documentation and cannot be edited.

### Files

**`src/clean_room_agent/execute/documentation.py`**
1. Add C parser support:
   - import `tree_sitter_c as tsc`
   - `C_LANGUAGE = Language(tsc.language())`
   - extension map `.c`/`.h` -> `c`
2. Extend `_get_doc_byte_ranges(...)` with C branch that collects only approved doc zones, not all comments.
3. In `verify_doc_only_edits(...)`, select parser by language:
   - python -> `PY_LANGUAGE`
   - c -> `C_LANGUAGE`
   - else -> `False` (default-deny)
4. If C parser dependency missing, raise explicit runtime error with install guidance (fail-fast).

**`src/clean_room_agent/execute/prompts.py`**
1. Add `documentation_c` system prompt.
2. Route `build_documentation_prompt(...)` by extension language (`python` vs `c`).

**Dependency updates**
- Add `tree-sitter-c` dependency in project dependency manifest and lock/update docs as needed.

### Tests

**`tests/execute/test_documentation.py`**
- `.c` and `.h` extension mapping.
- C doxygen/header comment additions accepted.
- Code/signature/include/typedef/macro edits rejected.
- Inline statement-block comment-only edits rejected when outside approved doc zones.
- non-C file input to doc pass is skipped deterministically with explicit status log; non-C verifier input returns `False`.
- missing C parser dependency fails with explicit error.
- declaration-attachment rules enforced (positive + negative cases for sibling/gap constraints).

## Files Summary

| File | Action | Part |
|------|--------|------|
| `src/clean_room_agent/cli.py` | Edit | Add `run` command |
| `src/clean_room_agent/commands/run.py` | Create | Solve+report orchestration with single-producer policy |
| `src/clean_room_agent/execute/documentation.py` | Edit | C parser + bounded C doc-zone verifier |
| `src/clean_room_agent/execute/prompts.py` | Edit | `documentation_c` prompt + routing |
| dependency manifest (`pyproject.toml`/lock) | Edit | Add `tree-sitter-c` |
| `tests/test_cli.py` | Edit | CLI command registration tests |
| `tests/commands/test_run.py` | Create | `cra run` behavior tests |
| `tests/execute/test_documentation.py` | Edit | C verifier and prompt routing tests |

## Verification

```bash
# provenance regression check (null-default semantics unchanged)
python -m pytest tests/test_transparency_t2.py -k provenance -v --basetemp .pytest_tmp

# C documentation pass
python -m pytest tests/execute/test_documentation.py -v --basetemp .pytest_tmp

# cra run command
python -m pytest tests/test_cli.py tests/commands/test_run.py -v --basetemp .pytest_tmp

# full suite
python -m pytest tests/ -x --basetemp .pytest_tmp
```
