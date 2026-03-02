# Plan: Remove Git History Retrieval Mechanic

## Rationale

The git history system extracts commits and co-change pairs from `git log`, stores them in 3 database tables, and uses them in Tier 3 of scope expansion during retrieval. Removing it because:

- **Jane works on her own code.** Co-change analysis is for exploring unfamiliar codebases. When you have AST dependency data and task context, co-change adds marginal signal.
- **Commits in SQLite are redundant with git itself.** Anything queryable from `commits`/`file_commits` tables is available from `git log --follow <file>` at runtime.
- **Original rationale (training data from external repos) is deferred.** If Phase 4 bootstrapping needs commit history later, it can be re-added as a training-specific extractor.
- **Most complex part of indexing for least signal.** O(n²) co-change computation, filtering thresholds, boundary conditions — all to produce Tier 3 candidates that the LLM judgment stage filters anyway.

## Inventory of Affected Files

### Source files (11)

| File | Change |
|------|--------|
| `extractors/git_extractor.py` | DELETE entire file (244 lines). Relocate `get_remote_url()` first. |
| `indexer/orchestrator.py` | Remove `_index_git_history()` (~80 lines), its call, update import. |
| `db/schema.py` | Remove 3 table DDLs: `commits`, `file_commits`, `co_changes` + index. |
| `db/queries.py` | Remove `insert_commit()`, `insert_file_commit()`, `upsert_co_change()`. Remove co-change/file_commits lines from `clear_file_children()`. |
| `query/models.py` | Remove `Commit` and `CoChange` dataclasses. Remove those fields from `FileContext`. |
| `query/api.py` | Remove `get_co_change_neighbors()`, `get_recent_commits_for_file()`, related imports and row converters. Remove those fields from `get_file_context()`. |
| `retrieval/scope_stage.py` | Remove `MAX_CO_CHANGES`, Tier 3 block, `max_co_changes` param. |
| `retrieval/stage.py` | Remove `"max_co_changes"` from `_RETRIEVAL_DEFAULTS`. |
| `retrieval/dataclasses.py` | Update tier comment (drop co-change entry). |
| `config.py` | Remove commented git history config fields. |
| `scripts/debug_retrieve.py` | Remove obsolete `expand_scope()` args (`max_co_changes`, `max_metadata`, `max_keywords`) to match the updated scope-stage signature. |

### Test files (8)

| File | Change |
|------|--------|
| `tests/extractors/test_git_extractor.py` | DELETE entire file (330 lines). |
| `tests/retrieval/test_scope_stage.py` | Remove co-change setup, `test_tier_3_co_changes`, update tier assertions. |
| `tests/db/test_queries.py` | Remove all commit/co-change tests tied to removed query APIs/tables (not just insert/clear). |
| `tests/db/test_schema.py` | Remove `commits`, `file_commits`, and `co_changes` from expected curated tables. |
| `tests/query/test_api.py` | Remove commit/co-change fixture setup, 2 test classes, FileContext assertions. |
| `tests/indexer/test_orchestrator.py` | Remove `test_git_history_extracted`, `test_co_change_filter_summary_audit_logged`. |
| `tests/indexer/test_library_indexing.py` | Remove `test_library_no_git_history`. |
| `tests/test_magic_numbers_config.py` | Remove git-history-specific imports/tests and config-template assertions (`co_change_max_files`) tied to removed settings/APIs. |

### Documentation (non-blocking)

| File | Change |
|------|--------|
| `CLAUDE.md` | Remove "git co-change" from retrieval description. |
| `protocols/design_records/reasoning_engine_thesis.md` | Remove "git co-change" from enumeration. |
| `protocols/governance/evolutionary_economics_*.md` | Remove co-change references. |
| `protocols/retrieval_audit/reference_tasks/rt_005_feature_existing.toml` | Delete or rewrite (task is about co-change). |
| `protocols/retrieval_audit/reference_tasks/rt_015_performance.toml` | Remove co-change from should_contain. |

## Execution Order

Ordered to avoid breaking intermediate states. Each phase should compile and pass unmodified tests.

### Phase 1: Relocate `get_remote_url` (keep everything working)

**Step 1.** Create `src/clean_room_agent/extractors/git_utils.py` containing only `get_remote_url()` and `_check_git_available()` — copied from `git_extractor.py`. The indexer still needs `get_remote_url` for `repos.remote_url`.

**Step 2.** Update `indexer/orchestrator.py` import: change `from clean_room_agent.extractors.git_extractor import extract_git_history, get_remote_url` to `from clean_room_agent.extractors.git_utils import get_remote_url`.

**Step 3.** Verify: `python -c "from clean_room_agent.indexer.orchestrator import index_repository"` succeeds.

### Phase 2: Remove consumers (retrieval layer, query API, config)

**Step 4.** `retrieval/scope_stage.py`: Remove `MAX_CO_CHANGES` constant. Remove `max_co_changes` parameter from `expand_scope()`. Remove entire Tier 3 block. Remove `max_co_changes` from `ScopeStage.run()` call. Update docstrings.

**Step 5.** `retrieval/stage.py`: Remove `"max_co_changes": 20` from `_RETRIEVAL_DEFAULTS`.

**Step 6.** `retrieval/dataclasses.py`: Update tier comment — drop co-change entry.

**Step 7.** `query/api.py`: Remove `CoChange`/`Commit` imports, `_row_to_commit`/`_row_to_co_change`, `get_co_change_neighbors()`, `get_recent_commits_for_file()`. Remove those fields from `get_file_context()`.

**Step 8.** `query/models.py`: Remove `Commit` and `CoChange` dataclasses. Remove `co_changes` and `recent_commits` from `FileContext`.

**Step 9.** `config.py`: Remove commented `max_co_changes`, `co_change_max_files`, `co_change_min_count`, `max_commits` lines.

**Step 10.** `scripts/debug_retrieve.py`: Remove obsolete `expand_scope()` args (`max_co_changes`, `max_metadata`, `max_keywords`) so debug runner matches the new scope-stage function signature.

### Phase 3: Remove producers (indexer, DB, extractor)

**Step 11.** `indexer/orchestrator.py`: Delete `_index_git_history()` function entirely. Remove its call in `_do_index()`. Update docstring.

**Step 12.** `db/queries.py`: Remove `insert_commit()`, `insert_file_commit()`, `upsert_co_change()`. In `clear_file_children()`, remove the `file_commits` DELETE and the `co_changes` DELETE.

**Step 13.** `db/schema.py`: Remove `commits` table DDL, `file_commits` table DDL, `co_changes` table DDL, and the `idx_commits_repo_hash` index.

**Step 14.** `extractors/git_extractor.py`: DELETE the entire file.

### Phase 4: Update tests

**Step 15.** DELETE `tests/extractors/test_git_extractor.py`.

**Step 16.** `tests/retrieval/test_scope_stage.py`: Remove `upsert_co_change` import, co-change fixture setup, `test_tier_3_co_changes`. Update tier assertions.

**Step 17.** `tests/db/test_queries.py`: Remove all commit/co-change tests tied to removed query APIs/tables.

**Step 18.** `tests/db/test_schema.py`: Remove `commits`, `file_commits`, and `co_changes` from expected curated tables.

**Step 19.** `tests/query/test_api.py`: Remove commit/co-change fixture setup, `TestCoChangeQueries`, `TestCommitQueries`, FileContext assertions.

**Step 20.** `tests/indexer/test_orchestrator.py`: Remove `test_git_history_extracted` and `test_co_change_filter_summary_audit_logged`.

**Step 21.** `tests/indexer/test_library_indexing.py`: Remove `test_library_no_git_history`.

**Step 22.** `tests/test_magic_numbers_config.py`: remove git-history-specific imports/tests/assertions (`extract_git_history`, `upsert_co_change`, `co_change_max_files` template line assertion).

### Phase 5: Documentation (non-blocking)

**Step 23.** Update `CLAUDE.md` scope description.

**Step 24.** Update design records and governance docs.

**Step 25.** Delete or rewrite `rt_005_feature_existing.toml`. Update `rt_015_performance.toml`.

### Phase 6: Existing database cleanup

The curated DB is cold-startable from `cra index`. Simplest migration: delete `curated.sqlite` and re-index. Optionally add `DROP TABLE IF EXISTS commits, file_commits, co_changes` at the top of `create_curated_schema()` for clean upgrades.

## Verification

```bash
python -m pytest tests/ -x
```

Expected: all tests pass. Test count decreases due to removing git-history/co-change coverage across extractor, DB, query, indexer, and config-plumbing tests.

## Risks

1. **`get_remote_url` relocation** — the indexer still needs this for `repos.remote_url`. Relocating to `git_utils.py` preserves it without keeping the entire extractor.

2. **Tier renumbering** — after removing Tier 3 (co-change), there's a gap: 0, 1, 2, 4. The metadata tier (4) could stay as-is or be renumbered to 3. Since the metadata tier was already removed from scope_stage in a prior refactor (only the comment remains), the practical impact is just updating the comment.

3. **Existing `curated.sqlite` files** — will have orphan tables. `CREATE TABLE IF NOT EXISTS` means they persist harmlessly. Optional `DROP TABLE IF EXISTS` for cleanliness.

4. **Archive docs** — many archived docs reference git history. Leave as-is (historical record).
