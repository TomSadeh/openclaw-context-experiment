# Shared KB Database - Design Plan

## Problem

KB data (`ref_sources`, `ref_sections`, `ref_section_metadata`, `ref_items`)
currently lives inside each repo's per-project `curated.sqlite`. This means:

- Re-running `cra index-kb` and `cra curate-kb` for every project
- Repeating expensive KB curation work per repo
- Storing universal C reference material inside project-local databases

The KB is not project-specific. It should not live in per-project curated state.

## Decision

Split the knowledge base into a shared, standalone `kb.sqlite` and eliminate
bridge files entirely.

Bridge files were a compatibility shim: fake `files` rows
(`file_source='knowledge_base'`, path `kb/{source}/{section_path}`) that made KB
sections look like project files so they could flow through the file-oriented
pipeline. That bought compatibility at the cost of schema noise, query noise,
and identity confusion.

After this change:

- KB data lives in one shared database
- Project `curated.sqlite` contains only project data
- KB retrieval uses first-class KB section identities, not fake project files
- Execute still receives synthetic `kb/...` entries in the assembled context,
  but those are display/runtime artifacts only, not DB rows

## Architecture After

```text
~/.clean_room/kb.sqlite (shared, universal)
  kb_manifest
  ref_sources
  ref_sections
  ref_section_metadata
  ref_items

.clean_room/curated.sqlite (per-project)
  repos, files, symbols, docstrings, dependencies, file_metadata, ...
  No KB tables
  No bridge files
  No file_source='knowledge_base' rows
```

## KB Database Location

Resolution order:

1. `[kb] database` in project `.clean_room/config.toml`
2. Environment variable `CRA_KB_DATABASE`
3. Default: `~/.clean_room/kb.sqlite`

Classification:

- Consumer commands (`cra plan`, `cra solve`, `cra run`): KB path is
  supplementary. If the resolved DB is missing or unreadable, warn and continue
  with no KB results.
- Producer commands (`cra index-kb`, `cra curate-kb`): KB path is required.
  If the resolved path does not exist, create it. If it cannot be created or
  opened read-write, fail hard.

This is not a "required field" in the config sense for consumer commands.

## Connection Model

Add a new connection role:

```python
get_connection(
    "kb",
    repo_path=repo_path,
    read_only=True | False,
)
```

Notes:

- `read_only=True` is used by retrieval/runtime consumers
- `read_only=False` is used by `index-kb` and `curate-kb`
- KB path resolution happens inside the connection layer (or a dedicated helper
  it calls), using the order above
- No `ATTACH`; curated and KB remain separate connections

The existing `KnowledgeBase` class should stay project-focused. KB access moves
to a dedicated `KBAccess` surface that only knows about the shared KB DB.

## Stable Identity And Versioning

This is the main requirement for a shared mutable KB.

A shared `kb.sqlite` is global state. Integer PKs like `section_id` and
`item_id` are valid only inside one specific physical DB instance. They are not
stable across rebuilds. We therefore need both:

- stable section/item keys
- a logged KB build identity

### KB manifest

Add a singleton manifest table:

```python
CREATE TABLE kb_manifest (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    schema_version INTEGER NOT NULL,
    kb_build_id TEXT NOT NULL,
    source_catalog_json TEXT NOT NULL,
    extractor_versions_json TEXT NOT NULL,
    built_at TEXT NOT NULL
);
```

`kb_build_id` should be a deterministic fingerprint of the KB contents and the
extraction/curation versions that produced them.

Every task run that reads KB data should persist `kb_build_id` in:

- session state
- raw retrieval logs
- final `ContextPackage.metadata`

### Stable section and item keys

Add stable keys to KB tables:

```python
ref_sections.section_key TEXT NOT NULL UNIQUE
ref_items.item_key TEXT NOT NULL UNIQUE
```

Recommended derivation:

- `section_key = "{source_name}:{section_path}"`
- `item_key = "{section_key}#item:{ordering}"`

Integer IDs remain valid for in-process lookups, but they are never the
authoritative identity in archived session state, raw logs, or context package
metadata.

## Concrete Runtime Contract

The file-oriented retrieval contract should remain file-oriented. KB should not
masquerade as project files in stage state or raw logs.

### StageContext

Project-side fields stay as they are:

- `scoped_files`
- `included_file_ids`
- `classified_symbols`

Add dedicated KB-side state:

```python
@dataclass
class KBSectionSelection:
    section_id: int                  # ephemeral DB PK for this kb.sqlite only
    section_key: str                 # stable identity
    source_name: str
    section_path: str
    display_path: str                # "kb/{source_name}/{section_path}"
    tier: int
    reason: str
    parent_section_key: str | None = None
    selected_item_ids: list[int] = field(default_factory=list)    # ephemeral
    selected_item_keys: list[str] = field(default_factory=list)   # stable


@dataclass
class StageContext:
    ...
    kb_build_id: str = ""
    kb_selections: list[KBSectionSelection] = field(default_factory=list)
```

Consequences:

- `selected_kb_items` goes away
- `included_file_ids` remains project-only
- KB stage no longer needs to emit fake `ScopedFile` entries for KB sections

### Raw logging

Keep `retrieval_decisions` for project file/symbol decisions only.

Add a dedicated KB log table:

```python
CREATE TABLE kb_retrieval_decisions (
    id INTEGER PRIMARY KEY,
    task_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    kb_build_id TEXT NOT NULL,
    section_key TEXT NOT NULL,
    item_keys_json TEXT,
    included INTEGER NOT NULL,
    tier TEXT,
    reason TEXT,
    timestamp TEXT NOT NULL
);
```

This avoids overloading `retrieval_decisions.file_id` with non-file identities.

### ContextPackage and execute boundary

Execute should stay retrieval-agnostic. It must not read `StageContext`,
`selected_kb_items`, or query the KB DB directly.

KB content still enters `ContextPackage.files` as synthetic rendered entries.
That remains the correct boundary. Recommended shape:

```python
@dataclass
class FileContent:
    file_id: int
    path: str
    language: str
    content: str
    token_estimate: int
    detail_level: str
    included_symbols: list[str] = field(default_factory=list)
    metadata_summary: str = ""
    origin_kind: str = "project"    # "project" | "kb"
    origin_key: str = ""            # path for project, section_key for KB
```

For KB entries:

- `file_id`: may carry `section_id` as an opaque package-local integer
- `path`: `kb/{source_name}/{section_path}` for readability
- `language`: `text`
- `detail_level`: `supporting`
- `origin_kind`: `kb`
- `origin_key`: `section_key`

Execute can keep using `path.startswith("kb/")` as a short-term compatibility
check, but the intended contract is `origin_kind == "kb"`.

## What Changes

### 1. KB stage (`retrieval/kb_stage.py`)

KB search functions return KB sections directly from the shared KB DB.

Before:

- KB search returns bridge-file `File` rows
- stage builds `KBCandidate(file_id=...)`
- stage stores `selected_kb_items[file_id] = [item_ids]`
- stage injects fake KB `ScopedFile` entries

After:

- KB search returns `KBSection` records
- stage builds `KBCandidate(section_id=..., section_key=...)`
- stage performs item selection against section IDs
- stage stores `KBSectionSelection` objects in `context.kb_selections`
- stage logs KB decisions into `kb_retrieval_decisions`

Example:

```python
@dataclass(frozen=True)
class KBCandidate:
    section_id: int
    section_key: str
    section_path: str
    source_name: str
    score: int
    reason: str
```

### 2. Stage context (`retrieval/stage.py`)

Replace:

```python
selected_kb_items: dict[int, list[int]]
```

With:

```python
kb_build_id: str
kb_selections: list[KBSectionSelection]
```

Serialization rules:

- persist `kb_build_id`
- persist both stable keys and ephemeral IDs
- stable keys are authoritative during archive/replay

### 3. Assembly (`retrieval/context_assembly.py`)

KB rendering becomes a separate path.

Project files:

- unchanged
- still classified and rendered from curated + disk

KB sections:

- read from `context.kb_selections`
- fetched through `KBAccess`
- rendered from selected `ref_items`
- added to `ContextPackage.files` as synthetic `FileContent` entries

Assembly should not depend on KB bridge rows, `included_file_ids`, or
`ScopedFile.path.startswith("kb/")`.

### 4. KB API (`query/kb_access.py`)

Introduce a dedicated read-only KB access layer:

```python
class KBAccess:
    def __init__(self, conn: sqlite3.Connection): ...

    def get_manifest(self) -> KBManifest: ...
    def search_by_domain(self, domain: str) -> list[KBSection]: ...
    def search_by_function(self, function: str) -> list[KBSection]: ...
    def search_by_header(self, header: str) -> list[KBSection]: ...
    def search_by_concept(self, concept: str) -> list[KBSection]: ...
    def get_section_context(self, section_id: int) -> dict: ...
    def get_section_context_batch(self, section_ids: list[int]) -> dict[int, dict]: ...
    def get_parent_section(self, section_id: int) -> KBSection | None: ...
    def get_items_for_section(self, section_id: int, *, item_ids=None) -> list[RefItem]: ...
```

`repo_id` disappears from KB queries. KB sections are universal.

### 5. Indexer (`knowledge_base/indexer.py`)

`index-kb` writes to the KB DB only.

Remove bridge-file creation:

- no `upsert_file(...)`
- no `upsert_file_metadata(...)`
- no `upsert_kb_file_bridge(...)`

Indexer also becomes responsible for:

- writing `section_key`
- writing `item_key`
- updating `kb_manifest`

### 6. Schema split (`db/schema.py`, `db/kb_schema.py`)

Move KB tables out of curated schema.

Curated schema removes:

- `ref_sources`
- `ref_sections`
- `ref_section_metadata`
- `ref_items`
- `kb_file_bridge`
- associated indexes and cleanup helpers

KB schema owns:

- `kb_manifest`
- `ref_sources`
- `ref_sections`
- `ref_section_metadata`
- `ref_items`

### 7. Query split (`db/queries.py`, `db/kb_queries.py`)

KB-specific query helpers move out of the project query path.

Remove from project-side queries:

- `upsert_kb_file_bridge`
- `delete_bridge_files_for_source`
- `get_ref_section_content_by_file_id`

KB-side queries should work in terms of section IDs and stable keys.

### 8. CLI (`cli.py`)

- `cra index-kb`: opens/creates shared KB DB read-write
- `cra curate-kb`: opens shared KB DB read-write
- `cra plan`, `cra solve`, `cra run`: open shared KB DB read-only if available
- `cra index`: project-only, no KB involvement

Consumer commands should emit one clear warning when KB is unavailable, not fail
repeatedly in downstream stages.

### 9. Project query cleanup (`query/api.py`)

Remove bridge-file exclusions such as `file_source != 'knowledge_base'` and
delete the `include_kb` parameter from `KnowledgeBase.get_files()`.

The current doc text should refer to `get_files()`, not `get_all_files()`.

### 10. Execute (`execute/decomposed_scaffold.py`)

Execute continues to operate only on assembled context.

Do not make execute read:

- `StageContext`
- KB DB connections
- KB selection state

Short term:

- synthetic `kb/...` paths still let existing code work

Target contract:

- execute identifies KB entries via `FileContent.origin_kind == "kb"`

## Migration

1. Existing `curated.sqlite` files are not auto-migrated.
2. Users rebuild the shared KB with `cra index-kb` and `cra curate-kb`.
3. Curated schema migration must tolerate missing legacy KB tables.
4. Old raw reports remain valid; new KB-aware reporting can union
   `retrieval_decisions` and `kb_retrieval_decisions`.

## Implementation Order

1. `db/kb_schema.py` - add KB schema creation and manifest table
2. `db/kb_queries.py` - add KB-only query helpers
3. `db/connection.py` - add `get_connection("kb")` with path resolution
4. `query/kb_access.py` - add `KBAccess`
5. `knowledge_base/indexer.py` - write KB DB only, no bridge files
6. `retrieval/stage.py` - add `kb_build_id` and `kb_selections`
7. `retrieval/kb_stage.py` - switch to section IDs and KB selections
8. `retrieval/context_assembly.py` - render KB selections separately
9. `retrieval/dataclasses.py` - add `origin_kind` and `origin_key` to `FileContent`
10. `db/schema.py` and raw schema helpers - add `kb_retrieval_decisions`
11. `query/api.py` - remove KB-specific project queries and bridge filters
12. `cli.py` - wire KB connection into producer and consumer commands
13. Tests - update fixtures for shared KB and separate KB logging
