# Plan: Whole-File Creation in apply_edits

## Context

`apply_edits()` in `patch.py` is the single primitive through which all code changes reach disk (except decomposed scaffold, which bypasses it). It requires target files to already exist — line 52: `if not file_path.is_file(): errors.append(...)`. This means proto-jane **cannot** handle any Layer 0 task that creates new files from scratch (L0-001 through L0-003, and many others that create new `.c`/`.h` files in new directories).

The decomposed scaffold works around this by writing files directly to disk, but it's C-header/stub-specific and only activates for scaffold-enabled parts. The normal implement path has no file creation capability at all.

The scaffold prompt (`prompts.py` line 266) already documents "empty search for new files" — but this was never implemented in `apply_edits`. We're completing an existing design intent.

## Design: empty search = create file

**Semantics (unambiguous, four cases):**

| search | file exists? | behavior |
|--------|-------------|----------|
| non-empty | yes | normal search/replace (existing) |
| non-empty | no | error: "file does not exist" (existing) |
| empty | no | **CREATE**: write replacement as file content |
| empty | yes | error: "file already exists, use non-empty search to edit" |

No new XML tags, no new dataclasses, no new flags. The empty-search + non-existent-file combination is unambiguous.

**Rollback**: created files must be deleted (not restored to original content). `PatchResult` gets a `files_created: list[str]` field. `rollback_edits()` calls `unlink()` on created files.

## Files to modify

| File | Change |
|------|--------|
| `src/clean_room_agent/execute/patch.py` | Core: validate, apply, rollback for file creation |
| `src/clean_room_agent/execute/dataclasses.py` | Allow empty search in PatchEdit; add files_created to PatchResult |
| `src/clean_room_agent/execute/parsers.py` | Allow empty `<search>` blocks |
| `src/clean_room_agent/execute/prompts.py` | Document file creation in implement/test_implement prompts |
| `tests/execute/test_patch.py` | Test new file creation + rollback |
| `tests/execute/test_parsers.py` | Test empty search parsing |

## Step-by-step changes

### 1. PatchEdit — allow empty search (`dataclasses.py`)

```python
# Line ~352: change _NON_EMPTY
_NON_EMPTY = ("file_path",)  # was ("file_path", "search")
```

`search` stays in `_REQUIRED` (must be present in `from_dict`), but empty string is now legal. This is the only dataclass change.

### 2. PatchResult — track created files (`dataclasses.py`)

```python
@dataclass
class PatchResult(_SerializableMixin):
    success: bool
    files_modified: list[str] = field(default_factory=list)
    files_created: list[str] = field(default_factory=list)  # NEW
    original_contents: dict[str, str] = field(default_factory=dict)
    error_info: str | None = None
```

### 3. Parser — allow empty search (`parsers.py`)

Remove the ValueError on empty search (line ~163):
```python
# REMOVE:
# if not search:
#     raise ValueError(f"Empty <search> block for file {file_path!r}")
```

The `<search></search>` block is still required syntactically (the regex needs it). Empty content is now legal. Non-existent `<search>` tags still raise.

### 4. Core patch logic — validate + apply + rollback (`patch.py`)

**`_validate_and_simulate()`** — replace the file-existence check block:

```python
file_path = repo_path / edit.file_path
is_create = edit.search == ""

if is_create:
    if file_path.is_file():
        errors.append(
            f"Edit {i}: cannot create {edit.file_path} — file already exists "
            f"(use non-empty <search> to edit existing files)"
        )
        continue
    # New file: replacement becomes full content
    simulated[edit.file_path] = edit.replacement
    created_files.add(edit.file_path)
else:
    if not file_path.is_file():
        errors.append(f"Edit {i}: file does not exist: {edit.file_path}")
        continue
    # ... existing search/replace logic unchanged ...
```

Track `created_files: set[str]` alongside `simulated` and `original_contents`. Return it as a third element (or bundle into the return).

**`apply_edits()`** — create parent dirs for new files before writing:

```python
for rel_path, content in simulated.items():
    file_path = repo_path / rel_path
    if rel_path in created_files:
        file_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(file_path, content)
```

Build `PatchResult` with `files_created=sorted(created_files)`.

**`rollback_edits()`** — delete created files after restoring modified files:

```python
# After restoring original_contents (existing logic):
for rel_path in patch_result.files_created:
    file_path = repo_path / rel_path
    try:
        file_path.unlink(missing_ok=True)
    except OSError as e:
        logger.error("Failed to delete created file %s: %s", rel_path, e)
        rollback_errors.append(f"{rel_path}: {e}")
```

### 5. Prompts — document file creation (`prompts.py`)

Add to the `"implement"` rules section:
```
- To create a new file, use an empty <search></search> with the full file content in <replacement>
```

Add to `"test_implement"` — replace the "empty search not allowed" rule:
```
- To create a new test file, use an empty <search></search> with the full file content in <replacement>
```

The `"scaffold"` prompt already has this documented — no change needed.

### 6. Tests

**`test_patch.py`** — new test cases:
- `test_create_new_file`: empty search + non-existent file → creates file with replacement content
- `test_create_file_already_exists`: empty search + existing file → validation error
- `test_create_file_in_new_directory`: parent dir doesn't exist → created automatically
- `test_create_file_rollback`: rollback after creation → file deleted
- `test_mixed_create_and_edit`: one create + one edit in same batch → both work
- `test_create_empty_file`: empty search + empty replacement → creates empty file

**`test_parsers.py`** — new test case:
- `test_parse_empty_search_block`: `<search></search>` produces PatchEdit with `search=""`

## What does NOT change

- **Orchestrator** (`runner.py`): No changes. All call sites use `apply_edits()` → they get file creation for free.
- **Decomposed scaffold**: Still writes directly for its specific workflow. No conflict.
- **Git workflow**: `git add -A` already stages new files. No changes needed.
- **Context assembly / retrieval**: Unaffected — these read from the curated DB, not disk.

## Verification

1. Run existing test suite — no regressions in `test_patch.py`, `test_parsers.py`
2. New unit tests all pass
3. Manual smoke test: create a test repo, run `apply_edits` with a PatchEdit(search="", replacement="...") for a non-existent file → file created
4. Manual smoke test: rollback after creation → file gone
