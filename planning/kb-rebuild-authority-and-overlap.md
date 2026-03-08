# KB Rebuild, Source Authority, and Overlap Curation

## Problem

The current KB is not trustworthy enough to keep extending incrementally.

There are three distinct issues:

1. The old KB construction path was section-first.
   Runtime retrieval was built around section recall and only later filtered to
   items. That allowed noisy recall, cap-driven drops, and too much dependence
   on section metadata.

2. The KB build entrypoint was wrong for the intended lifecycle.
   `cra index-kb` encourages rebuilding the KB as if it were ordinary runtime
   repo state. It is not. KB construction is expensive offline curation work
   and should be treated as a compiler pipeline, not a routine user command.

3. Overlapping sources have no explicit authority policy.
   If K&R, cppreference, CERT C, and other books all cover related topics, the
   runtime has no principled way to decide which source should dominate for API
   facts, which should dominate for safety rules, and which should only survive
   as examples or supplementary background.

The result is the wrong failure mode: runtime retrieval remains technically
functional, but it can still surface the wrong source, redundant items, or
items from a KB build that was never fully curated for runtime use.

## Non-Negotiable Requirements

1. Runtime sees curated items only.
   No raw `ref_sections.content` reaches a model prompt. Ever.

2. Runtime retrieval is item-first.
   Sections remain provenance/build objects only. They are not retrieval units.

3. Runtime is deterministic.
   No runtime Gemini tie-breaks, no semantic fallbacks, no unlogged
   substitutions.

4. KB construction is offline-only.
   The active runtime should consume a published KB build, not assemble one on
   demand.

5. Overlap handling is explicit.
   If two sources cover the same topic, source preference must be expressed in
   metadata and persisted curation decisions, not improvised at retrieval time.

6. Fail closed.
   If an item is missing curation state, authority metadata, or overlap
   resolution where one is required, it is not runtime-visible.

## Decisions

1. Disable `cra index-kb`.
   KB construction is no longer a normal supported CLI path. The CLI should
   fail hard and point to the offline KB workflow.

2. Archive and remove the current active KB DB.
   The current DB was produced under the old section-first model and should be
   treated as a legacy artifact, not as a base for incremental repair.

3. Rebuild the KB from scratch.
   Re-ingest sources through the deterministic parser and item extractor, then
   curate them properly before publishing a new runtime-visible build.

4. Make sections build-only intermediates.
   Sections are the intermediary through which items are extracted from raw
   source material. Once items carry `topic_key`, `knowledge_role`, `label`,
   domain, and source provenance, sections are no longer needed by runtime.
   The published runtime KB should not contain `ref_sections` or any other
   table whose primary payload is raw section text.

5. Make source authority an explicit KB contract.
   Runtime should not discover source preference from a flat relevance score.
   Source preference belongs in curated metadata.

6. Use Gemini offline for overlap resolution, not online for retrieval.
   Gemini should help decide whether overlapping items are duplicates,
   complementary, or should be excluded, but those decisions must be persisted
   into the KB and replayed deterministically at runtime.

## Target KB Lifecycle

The KB becomes a published artifact with a one-way build pipeline:

1. Parse source material into sections.
2. Extract candidate items deterministically.
3. Curate items with Gemini into structured runtime metadata.
4. Cluster overlapping items by topic and role.
5. Ask Gemini to resolve only the non-trivial overlap clusters.
6. Publish a runtime-ready `kb.sqlite` with a manifest and authority policy.

Runtime consumes only the published artifact.

There are therefore two distinct KB representations:

1. Build workspace.
   Used offline during parsing, extraction, and curation. This may contain
   section rows and raw source passages because extraction needs them.

2. Published runtime artifact.
   Consumed by `plan` / `solve` / `run`. This is item-only. It excludes raw
   sections entirely.

## Source Bring-Up Order

Rebuild sources incrementally. Do not bulk-import everything at once.

1. K&R first.
   It is the cleanest source for validating the extraction and curation
   pipeline end to end.

2. cppreference next.
   It should become the primary API-fact source for standard-library and
   language-reference topics.

3. CERT C next.
   It should become the primary safety-rule source where applicable.

4. Other books after that.
   Add additional sources only when their parser/extractor fit is good enough
   to produce reliable `topic_key`, `knowledge_role`, and runtime-ready items.

## Runtime Retrieval Contract

### Eligibility

An item is runtime-eligible only if all of the following are true:

- `curation_status = 'curated'`
- `runtime_ready = 1`
- `label` is non-empty
- `knowledge_role` is non-empty
- `topic_key` is non-empty
- the parent source passes the runtime language selector
- the source authority rule for that domain and role does not resolve to
  `exclude`
- the overlap-resolution state does not mark the item as duplicate or excluded

If any of these conditions fail, the item does not exist to runtime retrieval.

### Retrieval Unit

The retrieval unit is a curated item, keyed by `item_key`.

Items must be directly discoverable without sections as an intermediate.
This means items must carry enough metadata for query matching:
`topic_key`, `knowledge_role`, `label`, `domain`, source provenance, and
language. Runtime queries hit item metadata directly -- there is no
"find sections, then drill into items" indirection.

Source provenance used by runtime should be denormalized onto item-facing
runtime rows, not recovered by reading section tables.

### Runtime Ranking

Runtime ranking is deterministic and ordered. It should not collapse everything
into one opaque score.

Recommended ordering:

1. Eligibility gate
2. Match bucket
3. Authority band
4. Topic/overlap status
5. Priority rank
6. Lexical item relevance
7. Stable key tie-break

Where:

- match bucket prefers exact function/header/topic matches over broad keyword
  or domain-only matches
- authority band is `primary`, `secondary`, `supplementary`, or `exclude`
- topic/overlap status prefers canonical items over complementary items and
  excludes duplicates
- priority rank is an explicit numeric ranking inside the authority band
- lexical item relevance is SQLite FTS/BM25 or equivalent deterministic
  full-text ranking over curated item fields
- stable key tie-break is `item_key`

Lexical ranking is never the policy source of truth. It only orders otherwise
eligible items within the authority policy.

### Runtime Diversity Control

Overlap control must be source-aware and topic-aware.

Runtime should enforce:

- maximum items per query per source
- maximum items per topic
- canonical item before supplementary duplicates
- complementary items only when they add a different role or different scoped
  information

These limits come from curated authority metadata, not from blind global caps.

## Authority Model

Source preference should not be a single global number. It must be specific to
the kind of knowledge being retrieved.

There are three levels of authority:

1. Source defaults
2. Domain-and-role rules
3. Topic-cluster resolutions

Resolution precedence is explicit:

1. Topic-cluster resolution for exact `(topic_key, knowledge_role)` wins.
2. Otherwise use the source's domain-and-role rule.
3. Otherwise use the source default profile.

Source defaults and domain rules provide the prior. Topic-cluster resolution is
the override for exact conflicts that were reviewed during overlap curation.

### 1. Source Defaults

Every source gets a default profile describing how it should behave when no
more specific rule exists.

```sql
CREATE TABLE kb_source_profiles (
    source_id INTEGER PRIMARY KEY
        REFERENCES ref_sources(id) ON DELETE CASCADE,
    default_authority_band TEXT NOT NULL
        CHECK (default_authority_band IN (
            'primary', 'secondary', 'supplementary', 'exclude'
        )),
    default_priority_rank INTEGER NOT NULL,
    usage_mode TEXT NOT NULL
        CHECK (usage_mode IN (
            'reference', 'tutorial', 'safety_rules', 'implementation_book'
        )),
    max_items_per_query INTEGER NOT NULL,
    max_items_per_topic INTEGER NOT NULL,
    notes TEXT
);
```

Example intent:

- cppreference: `usage_mode='reference'`
- CERT C: `usage_mode='safety_rules'`
- K&R: `usage_mode='tutorial'` or `implementation_book`

### 2. Domain-And-Role Authority Rules

Many sources are authoritative only for certain knowledge types.

```sql
CREATE TABLE kb_source_authority_rules (
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL
        REFERENCES ref_sources(id) ON DELETE CASCADE,
    domain TEXT NOT NULL,
    knowledge_role TEXT NOT NULL,
    authority_band TEXT NOT NULL
        CHECK (authority_band IN (
            'primary', 'secondary', 'supplementary', 'exclude'
        )),
    priority_rank INTEGER NOT NULL,
    max_items_per_query INTEGER NOT NULL,
    max_items_per_topic INTEGER NOT NULL,
    note TEXT,
    UNIQUE (source_id, domain, knowledge_role)
);
```

This is where we encode rules such as:

- cppreference is primary for `api_fact` in `memory_management`
- CERT C is primary for `safety_rule` in `memory_management`
- K&R is secondary for `example` in `memory_management`
- Crafting Interpreters is primary for VM implementation patterns, but excluded
  for standard-library API facts

### 3. Topic-Cluster Resolutions

Some overlaps cannot be resolved cleanly with source defaults alone. We need a
persisted topic-level decision for those cases.

A topic cluster is defined by:

- `topic_key`
- `knowledge_role`

For example:

- `c.stdlib.malloc` + `api_fact`
- `c.stdlib.malloc` + `example`
- `c.io.fopen` + `safety_rule`

## Item Metadata Required For Authority

Curated items need explicit runtime semantics.

```sql
ALTER TABLE ref_items ADD COLUMN source_id INTEGER NOT NULL;
ALTER TABLE ref_items ADD COLUMN domain TEXT NOT NULL;
ALTER TABLE ref_items ADD COLUMN knowledge_role TEXT NOT NULL;
ALTER TABLE ref_items ADD COLUMN topic_key TEXT NOT NULL;
ALTER TABLE ref_items ADD COLUMN provenance_title TEXT NOT NULL;
ALTER TABLE ref_items ADD COLUMN provenance_path TEXT NOT NULL;
ALTER TABLE ref_items ADD COLUMN runtime_ready INTEGER NOT NULL DEFAULT 0;
```

`ref_items` should be the canonical runtime table.

Runtime search should also require a materialized search surface:

```sql
CREATE VIRTUAL TABLE ref_item_search USING fts5(
    item_key UNINDEXED,
    label,
    content,
    domain,
    knowledge_role,
    topic_key,
    source_name,
    source_language,
    provenance_title,
    provenance_path,
    tokenize = 'unicode61'
);
```

Recommendation:

- keep `ref_items` as the canonical normalized runtime rows
- keep `ref_sources` for source-level identity and language
- keep `ref_item_search` as the required denormalized lexical query layer
- do not make runtime query `ref_sections`

Recommended `knowledge_role` values:

- `api_fact`
- `safety_rule`
- `example`
- `implementation_pattern`
- `background`

Recommended `topic_key` style:

- `c.stdlib.malloc`
- `c.stdlib.free`
- `c.io.fopen`
- `c.control_flow.for`
- `vm.bytecode.call_frames`
- `python.typing.protocol`
- `python.stdlib.pathlib`

The topic key namespace is language-prefixed to support both C and Python
sources in the shared KB. The authority model, overlap clustering, and
runtime ranking must generalize across languages -- the same tables and
rules apply to Python reference materials.

### Topic Taxonomy Source Of Truth

`topic_key` values must come from a versioned taxonomy file.

Temporary source of truth for the first rebuild pass:

- `knowledge_base/topic_taxonomy_draft.yaml`

This file is intentionally temporary. During source bring-up, each source
should be reviewed against it and gaps should be fixed explicitly. Once the
taxonomy is stable, replace it with the permanent reviewed file:

- `references/kb_topic_taxonomy.yaml`

The manifest must record:

- `topic_taxonomy_version`
- `topic_taxonomy_hash`

Gemini may only emit keys from the active taxonomy file. If it emits an unknown
key, the output is invalid and the item remains `runtime_ready = 0`.

### Assignment Strategy

`topic_key` and `knowledge_role` are assigned during item curation.
Deterministic assignment is preferred; Gemini is used only where
deterministic rules cannot resolve.

**Deterministic (preferred):**

- cppreference items: `topic_key` derived from page path
  (`en/c/memory/malloc` -> `c.stdlib.malloc`). `knowledge_role = api_fact`
  by default for reference pages.
- CERT C items: `topic_key` from rule identifier and category
  (`MEM30-C` -> `c.stdlib.malloc` via rule-to-topic mapping).
  `knowledge_role = safety_rule` by source profile.
- Section path and title parsing for sources with structured hierarchies.

**Gemini (when deterministic fails):**

- Narrative prose items (K&R, books) where a section covers multiple topics
  in a single passage. Gemini assigns the primary `topic_key` from a
  closed vocabulary; if a passage genuinely spans multiple topics, the item
  extractor should have split it into multiple items upstream.
- Ambiguous `knowledge_role` where the same item could be `example` or
  `implementation_pattern`. Gemini picks one; the pipeline validates
  against the closed set.

Assignment validation: if `topic_key` or `knowledge_role` is empty or not
in the closed vocabulary after curation, the item stays
`runtime_ready = 0`.

`runtime_ready` is the hard runtime gate.

If an item is curated but not yet approved for runtime use, it stays
`runtime_ready = 0`.

## Overlap Clustering And Resolution

Overlap handling should not be pairwise across the whole KB. That would be slow
and noisy. Instead:

1. Cluster items deterministically by `(topic_key, knowledge_role)`.
2. Detect trivial single-source or single-item clusters and accept them.
3. Send only multi-item conflict clusters to Gemini for structured review.

### Cluster Tables

```sql
CREATE TABLE kb_overlap_clusters (
    id INTEGER PRIMARY KEY,
    cluster_key TEXT NOT NULL UNIQUE,
    topic_key TEXT NOT NULL,
    knowledge_role TEXT NOT NULL,
    resolution_status TEXT NOT NULL
        CHECK (resolution_status IN ('pending', 'resolved')),
    preferred_item_key TEXT,
    preferred_source_id INTEGER
        REFERENCES ref_sources(id) ON DELETE SET NULL,
    resolution_method TEXT,
    resolution_reason TEXT,
    reviewed_model TEXT,
    reviewed_at TEXT
);

CREATE TABLE kb_overlap_cluster_items (
    cluster_id INTEGER NOT NULL
        REFERENCES kb_overlap_clusters(id) ON DELETE CASCADE,
    item_key TEXT NOT NULL
        REFERENCES ref_items(item_key) ON DELETE CASCADE,
    overlap_role TEXT NOT NULL
        CHECK (overlap_role IN (
            'canonical', 'duplicate', 'complementary', 'excluded'
        )),
    complements_item_key TEXT,
    PRIMARY KEY (cluster_id, item_key)
);
```

This gives runtime a deterministic answer to questions like:

- which item is the canonical API fact for `malloc`
- which item is only a duplicate and should never be shown
- which item is complementary and may survive if the topic budget allows it

## Gemini's Role

Gemini belongs in offline curation only.

It should never be used to rescue runtime retrieval.

### What Gemini Does

For non-trivial overlap clusters, Gemini receives the candidate items and
returns structured judgments such as:

- which item is canonical
- which items are duplicates
- which items are complementary
- which items should be excluded from runtime
- which source should be preferred for this topic and role
- a short authority reason

### What Gemini Does Not Do

- it does not run during retrieval
- it does not decide language filtering
- it does not override missing deterministic metadata
- it does not emit free-form prose that runtime has to interpret later

### Suggested Structured Output

```json
{
  "topic_key": "c.stdlib.malloc",
  "knowledge_role": "api_fact",
  "preferred_item_key": "cppreference:memory/malloc#item:0",
  "preferred_source_name": "cppreference",
  "duplicates": [
    "knr2:ch8/malloc#item:1"
  ],
  "complementary": [
    {
      "item_key": "cert_c:MEM/malloc-rules#item:0",
      "complements_item_key": "cppreference:memory/malloc#item:0"
    }
  ],
  "excluded": [],
  "reason": "cppreference is the canonical API description; CERT adds safety constraints; K&R item duplicates the API fact without adding distinct runtime value."
}
```

The pipeline must validate this strictly.

If Gemini output is invalid or incomplete, the cluster remains unresolved and no
items in that unresolved cluster become runtime-ready.

## Manifest And Publish Contract

The published KB build needs explicit authority provenance.

Extend `kb_manifest` with:

- `authority_policy_version`
- `authority_manifest_hash`
- `overlap_curation_version`

The manifest should fingerprint:

- the source catalog
- extractor version
- item curator version
- overlap resolver version
- authority rules

Runtime logs should persist `kb_build_id` exactly as they already do for the
shared KB path.

## Build-Time Validation Gates

The KB build should fail if any of these hold:

1. A runtime-ready item has no `knowledge_role`.
2. A runtime-ready item has no `topic_key`.
3. A runtime-ready item belongs to a source with no source profile.
4. A runtime-ready item resolves to no authority rule and no source default.
5. A conflict cluster is unresolved but contains runtime-ready items.
6. A runtime-ready item is marked duplicate or excluded in overlap metadata.
7. A runtime-visible item is missing `curation_status='curated'`.

These are build errors, not runtime warnings.

## Runtime Query Surface Changes

The runtime KB access layer should query curated items directly and attach
authority metadata to each candidate.

Candidate fields should include at least:

- `item_key`
- `label`
- `item_type`
- `knowledge_role`
- `topic_key`
- `source_name`
- `source_type`
- `source_language`
- `domain`
- `provenance_title`
- `provenance_path`
- `authority_band`
- `priority_rank`
- `overlap_role`

All queries are item-direct. There is no section-mediated discovery path. Runtime should query `ref_item_search` joined to `ref_items` and `ref_sources`, never `ref_sections`.

Queries should support:

- exact `topic_key` lookup (`c.stdlib.malloc`)
- `knowledge_role` filtering (`api_fact`, `safety_rule`)
- `source_language` filtering (`c`, `python`)
- domain lookup
- curated keyword/FTS lookup over item `label` and `content`

Section-level APIs, if they exist at all, are build/provenance helpers only.

## Implementation Order

### Phase 1: Freeze And Reset

1. Disable `cra index-kb` in `cli.py`.
2. Archive the current active `kb.sqlite`.
3. Remove the active runtime KB DB.

### Phase 2: Schema And Build Contracts

1. Add the source-profile and authority-rule tables.
2. Add `knowledge_role`, `topic_key`, and `runtime_ready` to `ref_items`.
3. Add overlap-cluster tables.
4. Extend the manifest with authority and overlap fingerprints.
5. Make KB build validation fail closed on missing authority metadata.

### Phase 3: Offline Curation Pipeline

1. Rebuild K&R sections.
2. Re-run deterministic item extraction.
3. Run Gemini item curation into the new structured fields.
4. Deterministically cluster overlaps by topic and role.
5. Run Gemini only on unresolved overlap clusters.
6. Publish a runtime-ready K&R-only KB build first.

### Phase 4: Runtime Refactor

1. Remove section-first runtime recall.
2. Make item-first search the only runtime query path.
3. Apply authority rules and overlap metadata during ranking.
4. Keep context assembly item-only.
5. Verify that no `ref_sections.content` can enter prompts.

### Phase 5: Source Expansion

1. Add cppreference.
2. Add CERT C.
3. Add other books only after extraction and overlap quality are acceptable.

## Verification

1. Unit tests for authority-rule resolution.
2. Unit tests for overlap-cluster persistence and validation.
3. Unit tests for item-only runtime search.
4. Tests that flagged, unresolved, duplicate, and excluded items never appear
   in runtime retrieval.
5. Tests that section content never enters assembled model context.
6. Tests that source-language filtering composes correctly with authority rules.
7. Dry-run rebuild of K&R from raw source to published `kb.sqlite`.

## End State

When this plan is complete:

- KB construction is offline and deliberate
- the active KB DB is a published artifact, not a scratch workspace
- runtime retrieval operates on curated items only
- overlapping books no longer compete implicitly
- source preference is encoded in deterministic metadata
- Gemini contributes where it is strongest, during curation, and disappears
  from runtime






