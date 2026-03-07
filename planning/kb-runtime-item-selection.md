# KB Runtime Item Selection - Design Plan

## Problem

KB sections currently enter the context window as raw full text. With 909 curated
items across 183 K&R sections (and more sources coming), this wastes tokens on
irrelevant prose while burying the code examples the model actually needs.

The curation pipeline (deterministic extraction + Gemini labeling) already produced
typed, labeled items. The runtime integration must let the model select items by
number and have the engine inject only the selected content.

## Current Flow

```
KB stage (kb_stage.py)
  -> deterministic signal search (domain, functions, headers, concepts)
  -> binary judgment per section ("is this section relevant?")
  -> adds relevant sections as ScopedFile(tier=4, path="kb/...")

Precision stage (precision_stage.py)
  -> extracts symbols from included files
  -> 3-pass binary cascade (relevant? -> primary? -> supporting/type_context?)
  -> KB files have no AST symbols -> skip precision entirely

Assembly (context_assembly.py)
  -> KB bypass: files with path "kb/" get detail_level="supporting" automatically
  -> _read_file_source() reads full section text from ref_sections table
  -> _render_at_level() passes full text through (no symbol-based rendering)
  -> Full section text enters ContextPackage as FileContent
```

**Problem points:**
1. KB sections skip precision -> no item-level selection happens
2. Assembly renders full text -> no item-aware rendering
3. The model sees everything or nothing per section

## Proposed Flow

```
KB stage (unchanged)
  -> same signal search + binary judgment
  -> relevant sections enter pipeline as ScopedFile(tier=4)

KB Item Selection (NEW - runs after KB section judgment)
  -> for each relevant KB section, load item catalog from ref_items
  -> show model: section title + item catalog (index, type, label - NO content)
  -> model picks item indices relevant to the task
  -> store selected item IDs on StageContext

Assembly (modified)
  -> for KB files: fetch selected items from ref_items by ID
  -> render each item as: [type] label\n<content>
  -> if no items selected for a section, exclude it (R2 default-deny)
  -> budget accounts for item content + per-item framing
```

## Design Decisions

### D1. Where does item selection happen?

**Decision: separate LLM call inside KB stage (as a dedicated sub-step).**

Options considered:
- (a) Inside precision stage - Rejected. Precision does symbol classification for
  code files. KB items are a different data type with different structure. Overloading
  precision makes both harder to reason about.
- (b) Inside KB stage as a dedicated sub-step - Selected. KB retrieval remains in
  one stage, but now has two granularities: section relevance, then item relevance.
  This preserves a separate LLM call without adding a registered pipeline stage.
- (c) At assembly time, deterministically - Rejected. Without an LLM call, we'd
  need heuristics for which items matter. Type-based filtering (e.g., "only code
  items") is too coarse. The whole point is the model picks what it needs.
- (d) Separate registered stage (`kb_item_selection`) - Deferred. Keep as an
  option if later we need stage-level observability or independent retries.

Implementation: add an item-selection sub-step in `kb_stage.py` that runs after
section-level judgment. It is a separate LLM call, but still part of KB stage
execution for MVP.

### D2. What does the model see during item selection?

**Catalog format (per section):**
```
Section: ch1/1.1 - Getting Started
Items:
  [0] explanation: introduction to getting started with C
  [1] complete_program: hello world program
  [2] explanation: discussion of printf format strings
  [3] code_snippet: printf format string examples
  [4] explanation: character escape sequences in C

Which items are needed for this task? Return JSON only.
```

The model sees type + label only. Content is NOT shown - that's the whole point.
Labels are 5-15 words (from Gemini curation). This makes the catalog cheap
(~20 tokens per item vs ~200+ tokens per item if content were shown).

**Binary judgment vs. list selection:**
- Binary per-item: `run_binary_judgment()` on each item. Pro: reuses existing
  infrastructure. Con: N LLM calls per section (expensive for 10+ items).
- List selection: single prompt per section, model returns list of indices.
  Pro: 1 call per section. Con: needs a new parser for the response.

**Decision: single prompt per section with index list response.** The catalog is
small enough (~200 tokens for 10 items) to fit in one call.

**Parser contract (strict):**
- Required response format: JSON object `{"selected_indices": [0, 2, 4]}`.
- Invalid JSON or invalid shape: default-deny for that section (no selected items),
  with a structured warning in logs.
- Validation: integers only, in range, unique.
- Out-of-range, non-integer, or duplicate values are dropped and logged.
- If no valid indices remain after validation, section is excluded.

### D3. How are selected items stored?

**Option A: New field on StageContext**
```python
# StageContext
selected_kb_items: dict[int, list[int]] = field(default_factory=dict)  # file_id -> [ref_item DB IDs]
```

**Option B: Reuse classified_symbols with a KB-specific kind**
Create ClassifiedSymbol entries where symbol_id = ref_item.id, kind = item_type.
Assembly checks file_source and renders accordingly.

**Decision: Option A.** KB items are not symbols. Conflating them in
ClassifiedSymbol would require awkward special-casing throughout precision and
assembly. A dedicated field is cleaner and self-documenting.

### D4. How does assembly render selected items?

**Format in the final ContextPackage:**
```
## kb/knr2/ch1/1.1_getting_started [text] (supporting)
Domain: io | Concepts: printf, hello_world

[complete_program] hello world program
#include <stdio.h>
main()
{
    printf("hello, world\\n");
}

[explanation] discussion of printf format strings
A function is called by naming it, followed by a parenthesized list of arguments,
so this calls the function printf with the argument "hello, world\\n". printf is a
library function that prints output...
```

Each item rendered as: `[item_type] label\n<content>\n`

Items are separated by blank lines. No line numbers. No item indices (those were
only for selection). The model sees the content it asked for, labeled by type.

### D5. Budget accounting

Each selected item contributes:
- Content tokens (from item content)
- Per-item framing: `[type] label\n` header (~8 tokens) + trailing newline
- Per-section framing: same as current (`## path [lang] (detail)\nmetadata\n`)

Assembly sums these and checks budget before including. If a section's selected
items exceed remaining budget, run one additional LLM re-filter call over the
already-selected items with remaining budget as an explicit constraint. If the
reduced set fits, include it. If it still cannot fit, drop the section entirely.
This keeps R1 (fix decisions, not content): items are re-selected, not truncated.

### D6. Sections without curated items

Not all KB sources have been curated (only K&R so far). Sections from uncurated
sources (CERT C, cppreference, etc.) have no ref_items rows.

**Decision: exclude uncurated sections entirely.** If a section has no ref_items,
it does not enter the context window. Dumping raw full text is the problem this
feature solves - doing it as a fallback reintroduces the problem. An uncurated
section has no item catalog, so the model can't select from it, so it contributes
nothing. This means curating a source is a prerequisite for it being usable at
runtime. The KB stage's binary judgment still runs on uncurated sections (they
have bridge files and metadata), but assembly drops them if they have no items.

## Implementation Plan

### Step 1: StageContext extension
- Add `selected_kb_items: dict[int, list[int]]` field to StageContext using
  `field(default_factory=dict)` (no mutable default)
- Add serialization/deserialization in `to_dict()`/`from_dict()`

### Step 2: Item selection in KB stage
- Add `_select_kb_items()` function in kb_stage.py
- After `_judge_kb_candidates()` returns included sections:
  - For each included section, query ref_items to build catalog
  - If section has items: run single LLM call with catalog + task
  - Parse response using strict JSON contract; validate indices; log dropped values
  - Map valid indices to ref_item DB IDs
  - Store in `context.selected_kb_items[file_id] = [item_ids]`
  - If section has no items: exclude from context (no uncurated fallback)
- New system prompt for item selection judgment
- New query function: `get_ref_items_for_file(file_id)` or use existing
  `get_ref_items_for_section()` with explicit section_id mapping

### Step 3: Assembly integration
- In `_read_and_render_files()`: check if file_id has selected_kb_items
  - If yes: fetch item content from ref_items by IDs, render in item format
  - If no and KB file: exclude (uncurated sections don't enter context)
  - If no and non-KB file: use existing code path
- Budget: calculate per-item framing + content tokens
- If selected items do not fit: run one additional item re-filter judgment call

### Step 4: KnowledgeBase API
- Add method to look up ref_items given a bridge file_id
- Use explicit `file_id -> section_id` linkage (schema/metadata), not path matching
- Ensure bridge files carry or can resolve section_id directly for stable lookup

### Step 5: Tests
- Unit: item catalog formatting, response parsing, assembly rendering
- Integration: end-to-end with mock LLM returning item selections
