# Implementation Plan: Hierarchical KB Topic Selection

**Design doc:** `protocols/design_records/hierarchical_kb_topic_selection.md`
**Date:** 2026-03-08

## Current State

The KB stage (`kb_stage.py`) currently builds candidates with four signal paths:
1. **Domain signals** - `_DOMAIN_KEYWORDS` keyword matching -> `search_by_domain()`
2. **Function signals** - regex extraction -> `search_by_function()`
3. **Header signals** - `<header.h>` regex -> `search_by_header()`
4. **Keyword signals** - task keywords -> `search_by_concept()` + `search_by_keywords()`

The domain path is broken because common English words create broad false-positive recall. The function, header, and keyword signals remain useful, but after topic selection they should become intra-topic scoring signals, not independent broad-KB recall paths.

After candidate finding, `_judge_kb_candidates()` runs `run_binary_judgment()` on candidate items. Results are grouped into `KBSectionSelection` objects and stored in `context.kb_selections`.

Session DB uses `set_state(conn, key, value)` / `get_state(conn, key)` for JSON key-value storage, but retrieval stages do not receive raw `session_conn`. Stage state is persisted by serializing `StageContext` after each stage.

`ContextPackage` does not have a `kb_sections` field. KB context already flows through ordinary `FileContent` entries with `origin_kind="kb"`.

No `get_items_by_topic_keys()` method exists in `kb_access.py`. No explicit category-hierarchy helper exists in `taxonomy.py`.

## Work Items

### Step 1: Taxonomy helper - `get_category_hierarchy()`

**Files:** `knowledge_base/topic_taxonomy_draft.yaml`, `src/clean_room_agent/knowledge_base/taxonomy.py`

Add a helper that returns category membership from explicit taxonomy metadata:

```python
def get_category_hierarchy(
    taxonomy: dict,
    language: str = "c",
) -> dict[str, list[str]]:
    """Return {category_name: [topic_key, ...]} for one language."""
```

Before implementing this helper, extend `knowledge_base/topic_taxonomy_draft.yaml` with an explicit machine-readable category map, for example:

```yaml
categories:
  c:
    functions:
      - c.functions.basics
      - c.functions.call_by_value
    pointers:
      - c.pointers.basics
      - c.pointers.arrays
  python:
    typing:
      - python.typing.protocol
```

`get_category_hierarchy()` should:
- read category membership from the taxonomy file
- validate that every referenced topic key exists in `topics`
- filter by requested language
- fail fast if the taxonomy is malformed

Do not infer category membership from `topic_key.split(".")[1]`. The current topic namespace is not stable enough to make that a contract.

**Tests:** `tests/knowledge_base/test_taxonomy.py`
- Returns correct categories for C topics
- Subtopics within each category are complete
- Python topics grouped separately
- Raises on category entries that reference unknown topics

### Step 2: Coverage matrix query

**File:** `src/clean_room_agent/query/kb_access.py`

Add method to `KBAccess`:

```python
def get_topic_coverage(self) -> dict[str, dict[int, int]]:
    """Return {topic_key: {source_id: item_count}} for runtime-visible items."""
```

This must use the same runtime visibility policy as item retrieval:
- `runtime_ready = 1`
- source profile exists
- resolved authority band is not `exclude`
- overlap resolution excludes duplicates / excluded items
- source-language selector is respected

Implementation should reuse `_runtime_item_policy_joins()` and `_runtime_item_policy_where()`, not introduce a weaker raw `ref_items` query.

This gates all hierarchy binary calls. Topics with zero runtime-visible items are skipped.

**Tests:** `tests/query/test_api.py`
- Returns correct counts for inserted test items
- Excludes non-runtime-ready items
- Excludes items with empty topic_key
- Excludes items filtered by authority / overlap policy

### Step 3: Items-by-topic-key query

**File:** `src/clean_room_agent/query/kb_access.py`

Add method to `KBAccess`:

```python
def get_items_by_topic_keys(
    self,
    topic_keys: list[str],
    *,
    roles: list[str] | None = None,
) -> list[KBItemRecord]:
    """Retrieve runtime-visible items matching any of the given topic_keys.

    If roles is provided, additionally filter by knowledge_role.
    """
```

Use existing `_runtime_item_policy_joins()` and `_runtime_item_policy_where()` for authority / overlap filtering. Add `WHERE topic_key IN (?, ...)` and optional `AND knowledge_role IN (?, ...)`.

**Tests:** `tests/query/test_api.py`
- Returns items for matching topic keys
- Filters by role when specified
- Respects runtime visibility policy

### Step 4: Source descriptions

**File:** `knowledge_base/kb_source_authority.yaml`

Add a `descriptions` top-level key alongside the existing `rules`:

```yaml
descriptions:
  knr2: "C programming textbook - fundamentals, functions, pointers, structures, I/O, Unix system interface"
  cert_c: "CERT C Coding Standard - secure coding rules, undefined behavior, common vulnerabilities"
  cppreference: "C standard library API reference - function signatures, return values, edge cases"
  crafting_interpreters: "Compiler/interpreter construction guide - scanning, parsing, bytecode, garbage collection"
  modern_c: "Modern C programming guide - C11/C17 idioms, type-generic programming"
  beej_c: "Beginner C programming guide - basics, structs, I/O, memory"
  beej_network: "Network programming guide - sockets, TCP/UDP, client-server, select/poll"
```

**Files:** `src/clean_room_agent/knowledge_base/item_curator.py`, new shared helper module if needed

Do not make retrieval import `item_curator.py` directly. Instead:
- extract or generalize `load_authority_config()` into a shared helper module
- have both item curation and retrieval-side topic selection import that shared loader

No schema change is needed. Descriptions live in YAML, not in the DB.

### Step 5: Hierarchical topic selection functions

**File:** `src/clean_room_agent/retrieval/kb_stage.py`

Add three functions that implement the hierarchy. Each uses `run_binary_judgment()` from `batch_judgment.py`.

#### 5a: `_select_relevant_sources()`

```python
def _select_relevant_sources(
    task: TaskQuery,
    source_descriptions: dict[str, str],
    source_profiles: dict[int, dict],
    llm: LLMClient,
) -> list[int]:
    """Level 0: Binary judgment per source. Returns surviving source IDs.

    Skipped if only one source exists.
    """
```

- If `len(source_profiles) <= 1`: return all source IDs
- Format each source using source name, source type, usage mode, and description
- Binary judgment: "Is this reference source relevant to the task?"
- Return source IDs for sources that pass

#### 5b: `_select_relevant_categories()`

```python
def _select_relevant_categories(
    task: TaskQuery,
    category_hierarchy: dict[str, list[str]],
    coverage: dict[str, dict[int, int]],
    surviving_source_ids: list[int],
    llm: LLMClient,
) -> list[str]:
    """Level 1: Binary judgment per category. Returns surviving category names.

    Skips categories with zero runtime-visible items in surviving sources.
    """
```

- For each category, check if any subtopic has visible items in any surviving source
- Format category as: `Category '{cat}' (subtopics: {', '.join(subtopic_names)})`
- Binary judgment: "Is this topic category relevant to the task?"
- Return category names that pass

#### 5c: `_select_relevant_subtopics()`

```python
def _select_relevant_subtopics(
    task: TaskQuery,
    surviving_categories: list[str],
    category_hierarchy: dict[str, list[str]],
    coverage: dict[str, dict[int, int]],
    surviving_source_ids: list[int],
    llm: LLMClient,
) -> list[str]:
    """Level 2: Binary judgment per subtopic. Returns surviving topic_keys.

    Skips subtopics with zero runtime-visible items in surviving sources.
    """
```

- For each subtopic in each surviving category, check coverage matrix
- Format subtopic as: `Topic '{topic_key}'`
- Binary judgment: "Is this specific topic relevant to the task?"
- Return topic keys that pass

**Tests:** `tests/retrieval/test_kb_stage.py`
- Mock LLM returns yes for specific topics, no for others
- Coverage matrix correctly gates empty topics
- Single source skips Level 0
- Results are correct topic keys

### Step 6: StageContext caching

**Files:** `src/clean_room_agent/retrieval/stage.py`, `src/clean_room_agent/retrieval/kb_stage.py`

Do not pass `session_conn` into retrieval stages.

Add cached KB topic-selection fields to `StageContext`, for example:

```python
kb_selected_source_ids: list[int] | None = None
kb_selected_categories: list[str] | None = None
kb_selected_topic_keys: list[str] | None = None
```

`None` means "cache absent / invalidated". An empty list means "cache computed and selection was empty".

In the KB stage `run()` method:

**Write path**
```python
context.kb_selected_source_ids = selected_source_ids
context.kb_selected_categories = selected_categories
context.kb_selected_topic_keys = selected_topic_keys
```

**Read path**
```python
cached_topics = context.kb_selected_topic_keys
if cached_topics is not None:
    # Skip hierarchy selection, use cached topics directly
```

**Invalidation path**
```python
def invalidate_kb_topic_cache(context: StageContext) -> None:
    context.kb_selected_source_ids = None
    context.kb_selected_categories = None
    context.kb_selected_topic_keys = None
```

Because `StageContext` is already serialized to session by the pipeline after each stage, this cache automatically persists through the existing session mechanism. No stage-level session DB access is required.

**Tests:** `tests/retrieval/test_kb_stage.py`, `tests/retrieval/test_stage.py`
- First invocation populates cache fields on `StageContext`
- `StageContext.to_dict()` / `from_dict()` preserve the cache
- Second invocation reads cache and skips hierarchy binary calls
- After invalidation, next invocation re-runs full hierarchy

### Step 7: Cached-topic materialization

**File:** `src/clean_room_agent/retrieval/kb_stage.py`

Add a helper that materializes runtime-visible items from cached topic keys:

```python
def _materialize_topic_items(
    context: StageContext,
    kb_access: KBAccess,
    *,
    roles: list[str] | None = None,
) -> list[KBItemRecord]:
    """Materialize items from cached topic selection."""
```

- Read `context.kb_selected_topic_keys`
- Call `kb_access.get_items_by_topic_keys(topics, roles=roles)`
- Return runtime-visible `KBItemRecord` rows

The KB stage should then convert these items into the normal retrieval output (`context.kb_selections` today, item-native selection state later). `context_assembly.py` should remain unaware of whether KB selections came from a fresh hierarchy run or from cached topics.

Do not add a separate assembly/session fast path. Execute already receives KB context through regular `ContextPackage.files` entries with `origin_kind="kb"`.

### Step 8: Wire into KB stage `run()`

**File:** `src/clean_room_agent/retrieval/kb_stage.py`

Modify `KBRetrievalStage.run()` to:
1. Check `context.kb_selected_topic_keys` first; if present, use cached topic path
2. If no cache, run the hierarchical selection:
   a. Build coverage matrix via `kb_access.get_topic_coverage()`
   b. Load source descriptions from the shared authority-config loader
   c. Level 0: `_select_relevant_sources()`
   d. Level 1: `_select_relevant_categories()`
   e. Level 2: `_select_relevant_subtopics()`
   f. Write results back to `StageContext`
3. Retrieve items by surviving topic keys
4. Continue with existing binary item judgment and grouping, but only inside the surviving topic/source pool

The domain signal path (`_extract_domain_signals()` -> `search_by_domain()`) is removed from runtime candidate finding.

### Step 9: Update `_find_kb_candidates()`

**File:** `src/clean_room_agent/retrieval/kb_stage.py`

Remove the domain signal path from `_find_kb_candidates()`, and stop using broad KB search APIs inside it.

Instead, `_find_kb_candidates()` should accept `topic_items: list[KBItemRecord]` and score candidates within that already-filtered pool:

```python
for item in topic_items:
    candidates.append(KBItemCandidate(item=item, score=80, reasons=(f"topic={item.topic_key}",)))
```

The remaining function/header/keyword signals should operate on that in-memory pool by inspecting item metadata (`related_functions`, `header`, `concepts`, `label`, `content`).

Do not let `_find_kb_candidates()` recall fresh items from outside the selected topics. Otherwise topic selection becomes advisory instead of load-bearing.

Remove `max_domains` parameter and `MAX_KB_DOMAINS` constant.

### Step 10: Clean up unused domain code

**Files:** `src/clean_room_agent/retrieval/kb_stage.py`, `src/clean_room_agent/knowledge_base/metadata.py`

- Remove `_extract_domain_signals()` from `kb_stage.py`
- Remove `_DOMAIN_KEYWORDS` import from `kb_stage.py`
- `_DOMAIN_KEYWORDS` stays in `metadata.py` because it is still used by section metadata extraction
- Remove `MAX_KB_DOMAINS` constant
- Update tests that reference domain signals

## Dependency Order

```text
Step 1  (taxonomy helper)        - no deps
Step 2  (coverage matrix query)  - depends on runtime-policy helpers
Step 3  (items-by-topic query)   - depends on runtime-policy helpers
Step 4  (source descriptions)    - no deps

Step 5  (hierarchy selection)    - depends on 1, 2, 4
Step 6  (StageContext caching)   - depends on 5
Step 7  (topic materialization)  - depends on 3, 6
Step 8  (wire into run)          - depends on 5, 6, 7
Step 9  (update candidates)      - depends on 8
Step 10 (cleanup)                - depends on 9
```

Steps 1-4 are independent and can be implemented in parallel.
Steps 5-7 can be partially parallel.
Steps 8-10 are sequential.

## Open Questions

1. **Cache invalidation policy:** The cache is normally set once and reused for the task. However, the system must support a rebuild fallback if a downstream stage determines the selected topics are insufficient. The recommended contract is `invalidate_kb_topic_cache(context)` plus a subsequent KB-stage rerun.

2. **Interaction with existing binary item judgment:** After hierarchical topic selection produces items, should we still run per-item binary judgment?
   - **Yes (recommended):** Topic selection finds the right topics, but individual items within a topic may still be irrelevant. This preserves the existing default-deny filter and produces training data.
   - **No:** Topic selection alone decides inclusion. This is cheaper but less conservative.

3. **Prompt format for hierarchy binary calls:** `run_binary_judgment()` is generic enough in principle, but the topic/category prompt format should be validated in tests so the binary calls stay parse-stable.

## Test Strategy

- Steps 1-4: unit tests for each new helper / query
- Steps 5-6: integration tests with mocked LLMs, verifying hierarchy calls only happen for covered topics
- Steps 7-8: integration tests verifying cached-topic materialization produces the same KB selection shape as fresh selection
- Steps 9-10: regression tests; existing test suite must still pass after domain removal
- End-to-end: run the benchmark task and verify broad topics like `control_flow` do not appear unless the hierarchy selected them
