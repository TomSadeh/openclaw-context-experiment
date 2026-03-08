# Hierarchical KB Topic Selection

Date: 2026-03-08

## Problem

The KB retrieval stage uses deterministic keyword matching to extract "domain signals" from task text, then searches for all items in matching domains. This produces massive false positive floods because domain keywords overlap with common English words:

- `"for"` → `control_flow` (matches any task containing the English word "for")
- `"type"` → `data_types` (matches any task mentioning "item type", "source type")
- `"file"` → `io` (matches any task mentioning "source file", "file path")
- `"string"` → `strings` (matches "name string", "format string")
- `"pointer"` → `pointers` (matches "function pointer" in non-pointer contexts)

A "build a test runner" task matched `control_flow` (score=1 on `"for"`), pulling 160 irrelevant items into the candidate pool. The binary relevance judgment downstream works correctly but wastes budget evaluating garbage candidates.

The root cause is architectural: a single deterministic keyword pass tries to do both candidate generation and relevance judgment. The keyword lists are unauditable — there is no principled way to decide whether `"file"` should be a domain keyword or not, because the decision depends on task context that only an LLM can evaluate.

## Design

Replace keyword-based domain extraction with hierarchical binary judgment over the existing topic taxonomy. Three levels, each using `run_binary_judgment()` on the 0.8B classifier:

### Level 0 — Source Relevance (optional, activates with multiple sources)

**Input:** Task description + source metadata (name, type, one-line description).
**Output:** Binary yes/no per source.
**Cost:** One binary call per source (currently 1, eventually 7+).

When only one source exists, this level is skipped (all sources pass). When multiple sources exist, this is the coarsest filter — entire books rejected before examining their topics.

Source metadata is a short description stored per source. Example:

```
knr2: "C programming textbook — fundamentals, functions, pointers, structures, I/O, Unix system interface"
cert_c: "CERT C Coding Standard — secure coding rules, undefined behavior, common vulnerabilities"
cppreference: "C standard library API reference — function signatures, return values, edge cases"
beej_network: "Network programming guide — sockets, TCP/UDP, client-server patterns"
```

**Storage:** Add a `description` text column to `ref_sources`, or store in the authority YAML alongside existing per-source config. The description is set once during source registration and rarely changes.

### Level 1 — Category Relevance

**Input:** Task description + category name + list of its subtopic names.
**Output:** Binary yes/no per category.
**Cost:** One binary call per category in the taxonomy (currently 18 C categories).

The taxonomy already has a natural two-level hierarchy encoded in the topic keys: `c.{category}.{subtopic}`. Categories are:

```
basics (6)        control_flow (8)   data_types (10)   functions (12)
io (10)           memory (2)         operators (8)      pointers (11)
preprocessor (5)  stdlib (15)        structures (8)     data_structures (3)
bit_operations (2) unix (4)          language (1)
```

The prompt for each binary call includes the category name AND its subtopic list, so the classifier has enough context to judge relevance:

```
Task: Build a test runner that registers and executes test functions via function pointers.

Is the topic category "functions" (subtopics: basics, call_by_value, return_types,
external_variables, scope, header_files, static, register, block_structure,
recursion, variadic, command_line_args) relevant to this task?
```

For the test runner example, expected results:
- `functions` → Yes (function pointers, registration)
- `pointers` → Yes (function pointers)
- `structures` → Yes (test registry struct)
- `preprocessor` → Yes (JANE_TEST macro)
- `io` → Yes (printf for output)
- `control_flow` → **No** (no loops/branches are the *topic* of the task)
- `data_types` → No
- `memory` → No

**Filtering by source:** When Level 0 is active, only categories that have items in surviving sources are presented. A category with zero items in any surviving source is skipped (no binary call needed).

### Level 2 — Subtopic Relevance

**Input:** Task description + specific subtopic key.
**Output:** Binary yes/no per subtopic.
**Cost:** One binary call per subtopic in each surviving category (typically 3-12 per category).

For each category that passed Level 1, evaluate its individual subtopics:

```
Task: Build a test runner that registers and executes test functions via function pointers.

Is the specific topic "c.functions.function_pointers" relevant to this task?
```

Expected results for `functions` category:
- `c.functions.basics` → Yes
- `c.functions.function_pointers` → Yes (not in taxonomy — but `c.pointers.function_pointers` is)
- `c.functions.return_types` → Yes
- `c.functions.scope` → Maybe
- `c.functions.recursion` → No
- `c.functions.variadic` → No
- `c.functions.command_line_args` → No

### Result: Topic Keys → Item Lookup

The surviving subtopic keys are exact `topic_key` values in `ref_items`. The item search becomes a direct SQL query:

```sql
SELECT * FROM ref_items
WHERE topic_key IN (?, ?, ?, ...)
AND runtime_ready = 1
```

This replaces `search_by_domain()` entirely. Items per subtopic are typically 5-20, versus 160+ per domain. The total candidate pool is small and precisely targeted.

## Deterministic Pre-Filtering

Before any binary calls, eliminate candidates with zero-cost SQL checks. Run once at KB stage start:

```sql
SELECT topic_key, source_id, COUNT(*) as item_count
FROM ref_items
WHERE runtime_ready = 1
GROUP BY topic_key, source_id
```

This produces a coverage matrix. It gates every binary call:

- **Language filter**: Task language from config → skip all categories for other languages. Deterministic from `[project].primary_language`.
- **Empty topic gate**: If a subtopic has 0 runtime-ready items across all sources, skip the binary call. No point judging relevance of an empty topic.
- **Empty category gate**: If ALL subtopics in a category have 0 items, skip the category-level binary call.
- **Source coverage gate**: If a source has 0 items in any surviving category, skip that source for Level 0.

This is a single SQL query producing a lookup table that can halve the binary call count for free.

## Session Caching: Compute Once, Reuse Across Stages

Topic relevance is a property of the **task**, not the pipeline stage. The planner and coder need the same topics — they differ only in which items they select within those topics (planner wants `background` + `api_fact`; coder wants `example` + `implementation_pattern`).

### The problem with re-computing

Without caching, every stage that needs KB context would re-run the full hierarchical selection. A 12-part plan means 12 execute calls, each spending ~58 binary calls on topic selection. That's 696 redundant binary calls producing the same answers.

### The fix: session DB cache

The KB stage runs the hierarchical selection **once** during retrieval and stores the results in the session DB (per-task ephemeral working memory):

```
Key: kb_selected_sources    → [1, 3]                    (source IDs)
Key: kb_selected_categories → ["functions", "pointers", "structures", "preprocessor", "io"]
Key: kb_selected_topics     → ["c.functions.basics", "c.pointers.function_pointers", ...]
```

Every downstream stage reads from this cache:

1. **Planning** (meta-plan, part-plan): Assembles context from cached topics, filtered to `knowledge_role IN ('background', 'api_fact')`. Gets conceptual grounding.
2. **Coding** (each part): Same cached topics, filtered to `knowledge_role IN ('example', 'implementation_pattern')`. Gets concrete code patterns.
3. **Documentation**: Same cached topics, filtered to `knowledge_role IN ('api_fact', 'background')`. Gets reference-quality descriptions.
4. **Adjustment/retry**: Same cached topics. A retry doesn't need to re-discover that the task is about function pointers.

### Why this is better on every axis

**Auditable:** One explicit topic selection, logged once in the session DB. "Why did the coder get K&R function pointer examples?" → Because the KB stage selected `c.pointers.function_pointers`. Every downstream stage inherits the same selection. There's no second independent binary judgment that might disagree.

**Deterministic:** Downstream stages don't re-roll the dice. Same topics, guaranteed. The only variation is item selection by knowledge_role, which is a deterministic SQL `WHERE` clause.

**Training data:** `(task_description → selected_topics)` is a clean, stable, generalizable signal. Topics are source-independent (they survive when new sources are added) and item-independent (they survive when items are re-curated). This is strictly better training data than `(task_description → individual_items)`, which is fragile to any change in the item corpus.

**Fast:** 58 binary calls once, then 0 for all subsequent stages. The context assembly for each downstream stage is a single SQL query with cached topic_keys.

### Context assembly per stage

Each stage assembles its context package from the cached selection differently:

```python
def assemble_kb_context(session, *, roles: list[str]) -> list[KBItem]:
    """Assemble KB context from cached topic selection, filtered by knowledge_role."""
    selected_topics = session.get("kb_selected_topics")
    items = kb_access.get_items_by_topic_keys(selected_topics)
    return [item for item in items if item.knowledge_role in roles]
```

The `roles` parameter is the only thing that changes between stages. The topic selection is fixed.

## Cost Analysis

### With deterministic pre-filtering and session caching

First retrieval pass (pays the full cost once):
- Coverage matrix query: 1 SQL query
- Level 0: 7 binary calls (or skipped if single source)
- Level 1: ~12 binary calls (18 categories minus empties)
- Level 2: ~30 binary calls (~5 categories × ~6 subtopics, minus empties)
- Total: ~49 binary calls on 0.8B, ~3-5 seconds

All subsequent stages (planning, coding × N parts, docs, adjustment):
- 0 binary calls. Read from session cache. 1 SQL query per stage.

### Comparison to current approach

Current: Each pipeline invocation runs domain keyword matching (noisy) → pulls 200+ candidates → runs binary item judgment on all of them. A 12-part task runs this 13+ times.

New: 49 binary calls once → precise topic set → small item pools per stage. Net savings grow linearly with task complexity.

## What Gets Removed

- `_DOMAIN_KEYWORDS` usage in KB stage — no longer used for candidate finding
- `_extract_domain_signals()` in `kb_stage.py` — replaced by hierarchical selection
- `search_by_domain()` calls from KB stage candidate finding — replaced by topic_key lookup

The `_DOMAIN_KEYWORDS` dictionary remains in `metadata.py` for section metadata extraction during indexing. That usage is independent and unaffected.

`search_by_domain()` in `kb_access.py` remains available for other callers but is no longer the primary KB stage retrieval path.

## What Gets Added

### KB stage (hierarchical selection)

- `_build_coverage_matrix()` — single SQL query, returns `dict[(source_id, category), int]`
- `_select_relevant_sources()` — Level 0, binary judgment per source (skipped if single source)
- `_select_relevant_categories()` — Level 1, binary judgment per category
- `_select_relevant_subtopics()` — Level 2, binary judgment per subtopic in surviving categories

### Taxonomy helpers

- `get_category_hierarchy()` — groups topic keys by `c.{category}.{subtopic}` structure, returns `dict[str, list[str]]`

### KB access

- `get_items_by_topic_keys(topic_keys, *, roles=None)` — direct lookup by cached topic_key list, optional knowledge_role filter

### Session DB

- `kb_selected_sources`, `kb_selected_categories`, `kb_selected_topics` keys — cached selection, written once by KB stage, read by all downstream stages

### Source metadata

- `description` field on `ref_sources` or in authority YAML — one-line source description for Level 0 prompts

## Integration

The three-level selection replaces the candidate-finding phase of the KB stage. The downstream pipeline (binary item relevance judgment, item selection per section, context assembly) is unchanged for the first pass.

Subsequent stages (planning, coding, documentation) bypass the KB stage entirely and assemble context directly from the session-cached topic selection. The `context_assembly.py` module gains a `assemble_kb_context_from_cache()` path that reads session keys and queries items by topic_key + knowledge_role.

The existing `_find_kb_candidates()` function currently calls `_extract_domain_signals()`, `_extract_function_signals()`, `_extract_header_signals()`, and `_extract_keyword_signals()`. The domain signal path is replaced by hierarchical selection. The function, header, and keyword signal paths remain as complementary candidate sources — they find items by stdlib function name, header include, or text match, which the topic hierarchy doesn't cover.

## Traceability

Every topic inclusion traces to a specific binary judgment call:
- "Why did the coder get K&R Ch4 function pointer examples?"
- → Because the session cache contains `c.pointers.function_pointers`
- → Because `c.pointers.function_pointers` passed Level 2 during the KB stage
- → Because `pointers` passed Level 1
- → Because `knr2` passed Level 0 (or was the only source)
- → The coder's context filtered to `knowledge_role = 'example'`

Every step is explicit, logged, and deterministic after the initial selection. The keyword heuristic approach had no such trace — `control_flow` matched because the English word "for" appeared in the prompt.
