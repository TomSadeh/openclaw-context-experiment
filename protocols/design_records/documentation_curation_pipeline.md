# Documentation Curation Pipeline — Design Record

**Date:** 2026-03-02
**Status:** Proposed
**Depends on:** `population_evolution.md`, `paper_writing_pipeline.md`, `seed_model_finetuning.md`

## Problem Statement

Jane produces three kinds of documentation today: docstrings (code-level), raw DB logs (every LLM call), and formal reports (paper-writing pipeline). None of these are working documentation — the kind that tells a future instance *why* the hash map uses Robin Hood hashing, what was tried and didn't work, or what the gotchas are when integrating two modules.

Each LLM call is a fresh instance. If the reasoning behind a design choice isn't written down somewhere retrievable, it's gone. The raw DB has the trace, but reading through 500 LLM calls to reconstruct a decision is archaeology, not context curation. The architecture needs a documentation pipeline that captures working knowledge during tasks and curates it for future retrieval.

## Decision

Use the session DB as a notepad during tasks. Use a 3-instance peer review to curate notes for promotion. The session is the rough draft, the raw DB is the archive, and only material that passes peer review enters the curated DB.

## The Three-Stage Pipeline

### Stage 1: Capture (During Task)

Jane writes working notes to the session DB during task execution, using the existing KV store with a `note:` key prefix.

**Key contracts (additions to session DB):**

| Key | Writer | Content |
|-----|--------|---------|
| `note:decision:<slug>` | Orchestrator / Execute | Design decision — what was chosen, what was rejected, why |
| `note:failure:<slug>` | Orchestrator / Execute | Something that failed — what, why, root cause, fix |
| `note:gotcha:<slug>` | Orchestrator / Execute | Integration surprise — non-obvious behavior discovered during the task |
| `note:limitation:<slug>` | Orchestrator / Execute | Known limitation — what doesn't work, what's not tested, what's fragile |
| `note:status:<module>` | Orchestrator | Module progress — what's done, what's remaining, what's blocked |

Each note is a JSON object:

```json
{
  "category": "decision",
  "module": "hash_map",
  "title": "Robin Hood hashing over linear probing",
  "content": "Linear probing clusters badly when load factor > 0.6. Robin Hood redistributes probe distances, keeping worst-case lookup bounded. Tried linear probing first — 3 retries on the clustering test before switching.",
  "related_files": ["src/data_structures/map.c", "tests/test_map.c"],
  "timestamp": "2026-04-15T14:32:00Z"
}
```

**When to write notes:**
- A design choice is made between alternatives → `note:decision`
- A retry loop fires (compilation failure, test failure, adjustment round) → `note:failure`
- Something non-obvious is discovered during integration → `note:gotcha`
- A test gap or known weakness is identified → `note:limitation`
- A task completes or a module reaches a milestone → `note:status`

Notes are cheap. Write too many, not too few. The review stage filters.

**Overhead:** One `set_state()` call per note. No LLM calls. No budget impact. The orchestrator already writes `step_result` and `adjustment` keys — notes follow the same pattern.

### Stage 2: Archive (Task Completion)

When a task completes, the session DB is already archived to the raw DB (`session_archives` table, as a blob). This is the existing behavior — no changes needed.

The notes survive in the raw DB as part of the archived session. They are queryable: extract the session blob, open as SQLite, query `SELECT * FROM kv WHERE key LIKE 'note:%'`.

**Accumulation:** Notes accumulate across tasks in the raw DB. A module that takes 5 tasks to build will have notes from all 5 sessions. The review stage sees all of them.

### Stage 3: Curation (3-Instance Peer Review)

Three fresh Jane instances independently review accumulated notes and vote on promotion.

**Trigger:** Periodic (e.g., after every N tasks, or after a module milestone), or on-demand via `cra curate-docs [--module <name>]`.

**Input:** All archived session notes for the target module (or all modules if no filter), extracted from raw DB session archives.

**Process:**

1. **Collect.** Query raw DB for all session archives containing `note:*` keys for the target scope. Extract and deduplicate notes.

2. **Distribute.** Send the note batch to 3 independent Jane instances. Each instance gets:
   - The full set of notes (same input)
   - The current curated DB state for the module (existing docs, if any)
   - The module's source code (for verification)

3. **Classify.** Each instance independently classifies each note:
   - **Promote** — this note contains knowledge that a future instance would need
   - **Reject** — noise, too specific to this task, already captured elsewhere, or wrong
   - **Revise** — the insight is valuable but the note needs rewriting (unclear, incomplete, or inaccurate)

   This is a binary judgment per note — exactly the kind of task the 0.6B classifier handles for obvious cases, with 1.7B escalation for ambiguous ones. The decomposition pattern applies: don't ask "which notes are good?" — ask "is THIS note worth promoting? yes/no" for each note independently.

4. **Vote.** Majority rule (2/3) determines each note's fate:
   - 2+ promote → promoted
   - 2+ reject → rejected
   - 2+ revise → queued for rewrite
   - No majority → defaults to reject (default-deny, consistent with the architecture)

5. **Synthesize.** Promoted notes are grouped by category and module, then a single instance (randomly selected from the 3 reviewers) writes the clean documentation:
   - Decision records → `docs/decisions/<module>/<slug>.md`
   - Module cards → `docs/modules/<module>.md` (updated, not overwritten)
   - Failure postmortems → `docs/failures/<module>/<slug>.md`
   - Integration notes → `docs/integration/<module_a>_<module_b>.md`

6. **Index.** Clean documentation files are indexed into the curated DB via the existing KB indexer. Future retrieval stages find them automatically via metadata search.

7. **Log.** All review decisions (promote/reject/revise per note per instance) are logged to the raw DB. This produces labeled training data for a future documentation-curation LoRA, if one is ever needed.

## Document Types

### Design Decisions

**When:** A non-obvious choice was made between alternatives.

**Template:**
```
# <Module>: <Decision Title>

**Date:** <timestamp>
**Task:** <task_id>

## Context
What prompted the decision. What was the goal.

## Options Considered
- Option A: [description, tradeoffs]
- Option B: [description, tradeoffs]

## Decision
What was chosen and why.

## Evidence
What happened when alternatives were tried (retry counts, failure modes, benchmark numbers).

## Consequences
What this decision constrains or enables downstream.
```

### Module Cards

**When:** A module reaches a milestone (initial implementation, test suite complete, integration with another module).

**Template:**
```
# <Module Name>

**Status:** [in-progress | complete | needs-revision]
**Files:** [list of .h/.c files]
**Test coverage:** [what's tested, what's not]
**Dependencies:** [other L0 modules used]
**Dependents:** [modules that depend on this one]

## Purpose
One paragraph. What this module does and why it exists.

## Design Choices
Bullet list of key decisions (with links to full decision records if they exist).

## Known Limitations
What doesn't work. What's fragile. What hasn't been tested.

## Integration Notes
Gotchas for consumers of this module. Non-obvious behavior. Contract subtleties.

## API Summary
Key functions with one-line descriptions (not full signatures — those are in the header).
```

### Failure Postmortems

**When:** A non-trivial bug was found, or a retry loop fired repeatedly on the same issue.

**Template:**
```
# <Module>: <Failure Title>

**Date:** <timestamp>
**Task:** <task_id>
**Severity:** [crash | wrong-output | performance | build-failure]

## Symptoms
What happened. Error messages, test output, compiler output.

## Investigation
What was checked, in what order, what each finding implied.

## Root Cause
The actual underlying issue.

## Fix
What was changed and why.

## Prevention
What to watch for to avoid this class of bug in the future.
```

### Integration Notes

**When:** Two modules interact and something non-obvious was discovered.

**Template:**
```
# Integration: <Module A> + <Module B>

## Contract
The interface between the two modules. What each expects from the other.

## Gotchas
Non-obvious behavior. Things that broke during integration. Ordering constraints.
Pointer lifetime issues. Memory ownership boundaries.

## Usage Pattern
Canonical example of correct usage.
```

## Cooperation Matrix Signal

The 3-instance review process feeds the cooperation matrix:

- **Note quality:** Track which instances produce notes that get promoted vs. rejected. Instances that write useful notes are better documenters.
- **Review quality:** Track which reviewers agree with the eventual majority. Consistent agreement = reliable reviewer. Consistent outlier = either insightful or unreliable (the population score distinguishes these over time).
- **Synthesis quality:** The randomly-selected synthesizer's output can itself be reviewed in the next curation round. Bad synthesis degrades the module card; good synthesis improves it.

## Relationship to Other Pipelines

| Pipeline | Purpose | Documentation role |
|----------|---------|-------------------|
| **Paper-writing** (`cra report`) | Formal structured reports about completed work | External communication. Heavy format (problem/methodology/results/limitations). Written once. |
| **Documentation curation** (this doc) | Working knowledge accumulated during tasks | Internal knowledge management. Lightweight notes → peer-reviewed docs. Continuously updated. |
| **Raw DB logging** | Append-only trace of every LLM call | The permanent record. Not documentation — data. Queryable but not curated. |
| **KB indexer** (`cra index-kb`) | External reference material (K&R, CERT C, etc.) | Third-party knowledge. Jane reads from it, doesn't write to it. |

The documentation curation pipeline fills the gap between raw logs (too granular) and formal reports (too heavy). It's Jane's own knowledge base — the things she learned by doing, curated by her peers.

## Relationship to the Seed Model Strategy

The seed model strategy (`seed_model_finetuning.md`) says: ship raw base models, iterate the pipeline until Layer 0 works, train LoRAs on real failure data post-deployment.

Documentation curation produces one of the most valuable post-deployment data sources: labeled examples of what knowledge is worth keeping (promoted) and what's noise (rejected). If a documentation-curation LoRA is ever needed, the training data is already there — every review decision is logged with the note content and the 3-instance votes.

## Implementation Notes

**Session DB changes:** None to the schema. The `kv` table already supports arbitrary string keys. Notes use the `note:` prefix convention, same as `stage_output_` and `step_result:` use their prefixes.

**Orchestrator changes:** Add note-writing hooks at key decision points. The orchestrator already tracks retries, adjustments, and step results — notes are a lightweight annotation on the same events.

**New CLI command:** `cra curate-docs [--module <name>] [--since <task_id>]` — triggers the 3-instance review process for accumulated notes.

**New pipeline mode:** `Curate-Docs` mode follows the standard N-prompt pipeline architecture. Retrieval stages pull the accumulated notes from raw DB + current module state from curated DB. Execute stage is the classification + synthesis.

**File layout:**
```
docs/
  decisions/          # Design decision records, organized by module
  modules/            # Module cards, one per module
  failures/           # Failure postmortems, organized by module
  integration/        # Integration notes, per module pair
```

These files live in the project repository alongside the source code. They are indexed into the curated DB by the KB indexer (same mechanism as K&R, CERT C, etc.). Future retrieval stages find them via metadata search. Jane's own documentation is retrievable exactly like any other KB source.

## Open Questions

- **Review frequency.** After every task? Every N tasks? Per-module milestones? Too frequent wastes compute on review. Too infrequent lets notes pile up and the review becomes a bulk job. Likely: trigger when accumulated note count for a module exceeds a threshold (e.g., 10+ notes since last review).
- **Reviewer selection.** Random 3 from the population? Or prefer instances that didn't work on the module (fresh eyes)? The cross-improvement principle suggests fresh instances are better reviewers — but they also have less context. Empirical.
- **Note granularity.** How much should Jane write per note? Too terse and the review can't judge value. Too verbose and notes become mini-reports (use the paper pipeline for that). Target: 2-5 sentences per note. Enough to capture the insight, not enough to be a burden.
- **Module card drift.** Module cards are updated incrementally as new notes are promoted. Over many updates, they may become inconsistent. Periodic "rewrite the whole card from scratch" tasks may be needed. Could be a standard task type: "Review and rewrite the module card for <module> using all promoted documentation."
