# Plan: Implement Paper Writing Pipeline (Report + Review)

## Context

Proto-Jane needs to demonstrate she can write properly — structured reports grounded in verifiable evidence, and peer reviews that audit claims against the database. This is a capability test for the model itself, independent of population infrastructure. The design record (`protocols/design_records/paper_writing_pipeline.md`) is comprehensive. This plan covers full implementation of both `cra report` and `cra review` including replication mechanics.

---

## Part 1: Database Foundation

### 1a. Raw DB schema additions

Add `reports` and `report_reviews` tables to the raw DB schema (in `src/clean_room_agent/db/schema.py`). Schema is already specified in the design record's "Raw DB Schema Additions" section. Both tables reference `task_id` for traceability.

### 1b. Raw DB read queries

The raw DB currently has only insert/update helpers (`src/clean_room_agent/db/raw_queries.py`). The report pipeline needs to READ the raw DB — it's the primary data source. Add a new module for raw DB reads with queries to retrieve:
- Task run records by task_id
- Orchestrator run records and their passes
- Retrieval LLM calls for a task (the full decision trace)
- Retrieval decisions for a task (file inclusion/exclusion)
- Run attempts for a task (code generation attempts)
- Validation results for attempts (test/lint outcomes)
- Audit events for a task

Each query returns structured data (dataclasses or dicts), not raw rows. All queries filter by `task_id` — the fundamental traceability key.

### 1c. Raw DB write queries for reports

Add write helpers for the new tables: `insert_report_revision()`, `update_report_status()`, `insert_report_review()`. Follow the existing pattern in `raw_queries.py`.
Report content is immutable: new content versions are inserted as new revision rows; status/metadata updates do not overwrite prior content.

### 1d. ContextPackage serialization and logging

The design record requires replication to replay the exact ContextPackage. Currently ContextPackage has `to_prompt_text()` but no serialization to dict/JSON and is not logged to raw DB.

Add `to_dict()` / `from_dict()` to ContextPackage (and its nested FileContent). Log the serialized ContextPackage to raw DB in a dedicated `context_packages` table keyed by `task_id` with required `task_run_id` linkage. This must happen in the pipeline runner after assembly completes, before the execute stage runs.

Concrete storage contract for `context_packages`:
- `id INTEGER PRIMARY KEY`
- `task_id TEXT NOT NULL`
- `task_run_id INTEGER REFERENCES task_runs(id)`
- `schema_version INTEGER NOT NULL`
- `package_json TEXT NOT NULL`
- `package_sha256 TEXT NOT NULL`
- `created_at TEXT NOT NULL`

Rules:
- Context packages are immutable (insert-only; no updates).
- Loader must verify both `schema_version` and `package_sha256` before replay (hard error on mismatch).
- Add indexes on `task_id` and `task_run_id`.
- In reports, store required `context_package_id` and required `context_package_sha256` so review replay is explicit and deterministic.

---

## Part 2: Report Dataclasses

Add report-specific dataclasses following the `_SerializableMixin` pattern from `src/clean_room_agent/execute/dataclasses.py`. The design record specifies:
- `ReportSection` — one section in a report outline (id, title, planned content, data sources, dependencies)
- `ReportOutline` — planned report structure (analogous to MetaPlan)
- `SectionDraft` — draft of one section with citations (analogous to StepResult)
- `CoherenceResult` — full-paper coherence review output
- `ReportResult` — final report output (analogous to OrchestratorResult)
- `ReplicationOutcome` — coding replication result (always runs during review)
- `ReviewResult` — full review output (citation audit + replication + assessment)

These go in a new module under `src/clean_room_agent/execute/` or a new `src/clean_room_agent/report/` package.

---

## Part 3: Report Mode System Prompts

Add system prompts for each pass type in the report pipeline. The design record specifies 5 report prompts and 5 review prompts:

**Report prompts:** report_outline (decompose work into sections), section_draft (write one section from work data), faithfulness_check (compare claims against raw DB evidence), coherence_review (assess full paper flow), report_revision (fix identified issues).

**Review prompts:** citation_audit (follow each citation, verify against DB), omission_scan (find significant unreported events in raw DB), replication_compare (compare reviewer's code output against author's), review_methodology (evaluate approach soundness), review_synthesis (produce overall assessment).

Add to `SYSTEM_PROMPTS` dict in `src/clean_room_agent/execute/prompts.py` or a parallel prompts module for the report pipeline.

---

## Part 4: Report Orchestrator

New module implementing the report generation flow. This is structurally isomorphic to the code orchestrator but simpler — no compilation, no LIFO rollback, no git operations. The design record's "Report Orchestrator Flow" section specifies the sequence:

1. **Load work data** — Read raw DB for the target task_id. Pull task_runs, orchestrator_passes, retrieval decisions, run attempts, validation results. This is deterministic SQL, not retrieval stages.

2. **Plan outline** — LLM call to decompose the work into report sections. Input: work data summary. Output: ReportOutline with ordered sections and their data sources.

3. **Write sections sequentially** — For each section in the outline, assemble section-specific context from the work data, then call the LLM to draft prose. Each section sees summaries of completed prior sections (for coherence), not their full text. Every factual claim must include a raw DB citation.

4. **Faithfulness check per section** — After each section draft, an LLM call verifies that cited raw DB entries actually support the claims made. This is mandatory, like testing in the code pipeline.

5. **Revision if unfaithful** — If the faithfulness check finds issues, revise the section with the specific issues identified.

6. **Coherence review** — After all sections are drafted, an LLM call reviews the full paper for narrative flow, consistency, and gaps.

7. **Final revision** — Fix coherence issues if found.

8. **Store and output** — Write the completed report to the `reports` table in raw DB. Output as markdown.

All LLM calls are logged to raw DB via the standard LoggedLLMClient (same as code pipeline). Every call traceable via task_id. All retry/failure transitions are also logged as explicit audit events (validator failure details, retry trigger, retry count, terminal failure reason).

---

## Part 5: Review Orchestrator

New module implementing the peer review flow. Two parts: citation audit and coding replication.

### 5a. Citation audit

1. **Load report** — Read the target report from the `reports` table.
2. **Extract citations** — Parse the report to find all raw DB references using a strict canonical format:
   - Citation format: `[@raw:<table>:<id>]` (example: `[@raw:validation_results:47]`)
   - `<table>` must be from an allowlist of auditable raw tables.
   - `<id>` must be an integer primary key in that table.
   - Any malformed citation or unknown table is a hard error in review mode.
3. **Follow citations** — For each citation, read the actual raw DB entry. Present the (claim, cited evidence) pair to an LLM for binary judgment: does the evidence support the claim?
4. **Scan for omissions** — Query the raw DB for all significant events in the target task (failures, retries, unexpected outcomes). Present events NOT mentioned in the report to an LLM: is this omission significant?

### 5b. Coding replication (always runs)

1. **Extract ContextPackage reference** — Read the required `context_package_id` and `context_package_sha256` from report metadata (appendix may mirror these values for readability). This is a raw DB entry ID pointing to the logged ContextPackage.
2. **Deserialize ContextPackage** — Load the full ContextPackage from raw DB.
3. **Replay through reviewer's model** — Feed the ContextPackage to the execute stage using the reviewer's model (same model in single-Jane testing, different LoRA in multi-Jane). One LLM call per step.
4. **Compare results** — Compare the reviewer's output against the author's `run_attempts` from raw DB using deterministic metrics (no subjective LLM-only comparison):
   - Parse both outputs into normalized edit operations.
   - Compare touched file set equality.
   - Compare operation tuples `(path, start_line, end_line, new_text_sha256)` after normalization.
   - Compare validation outcome parity (`success` and failing test set).
   - Emit a structured divergence report to raw DB with exact mismatch fields.
5. **Interpretation** — LLM call for the reviewer to explain the replication outcome. Normal variation, suspicious divergence, or context dishonesty.

The replication data is always logged, regardless of the reviewer's interpretation. All audit failures/retries in review are logged as explicit audit events with machine-readable reason codes.

### 5c. Review synthesis

Combine citation audit results, replication outcome, and methodology assessment into a final ReviewResult. Score and recommendation. Store to `report_reviews` table.

---

## Part 6: Pipeline Integration

### 6a. Pipeline modes

Do **not** add `"report"` or `"review"` to `src/clean_room_agent/retrieval/preflight.py`.
Decision: implement report/review as separate orchestrators, not retrieval-pipeline modes.

Add report/review-specific preflight checks in a new module (for example `src/clean_room_agent/report/preflight.py`) that validate:
- raw DB existence and required tables (`task_runs`, `run_attempts`, `validation_results`, `reports`, `report_reviews`, `context_packages`)
- target identifiers exist (`task_id` for report, `report_id` for review)
- model config exists for required roles

### 6b. CLI commands

Add `cra report <task_id>` and `cra review <report_id>` command handlers in `src/clean_room_agent/commands/` and register them in `src/clean_room_agent/cli.py`. Follow the existing command pattern (load config, validate, run, output). Options for output format (markdown to stdout or file) and verbosity.

### 6c. Config additions

Add `[report]` and `[review]` sections to config template with the parameters specified in the design record (max sections, max revision rounds, scoring weights).

---

## Part 7: Tests

Unit tests for each component:
- Raw DB read queries (test with populated raw DB)
- Report dataclass serialization roundtrips
- Report orchestrator flow (mock LLM, verify section sequencing and citation insertion)
- Review orchestrator flow (mock LLM, verify citation audit and replication mechanics)
- ContextPackage serialization roundtrip
- CLI commands (integration test with populated raw DB from a completed `cra solve` run)

---

## Dependency Order

```
Part 1 (DB foundation) ──> Part 2 (dataclasses) ──> Part 3 (prompts) ──> Part 4 (report orchestrator)
                                                                     ──> Part 5 (review orchestrator)
                                                                     ──> Part 6 (pipeline integration)
                                                                     ──> Part 7 (tests)
```

Parts 4 and 5 are independent of each other (report and review are separate pipelines). Part 6 depends on both. Part 7 runs throughout.

Part 1d (ContextPackage logging) is a prerequisite for Part 5b (replication replay) but not for anything else.

---

## Verification

1. Run `cra solve` on a task to produce raw DB logs.
2. Run `cra report <task_id>` — verify structured report output with citations to actual raw DB entries.
3. Run `cra review <report_id>` — verify citation audit follows real references, replication replays ContextPackage, review output is structured and scored.
4. Manually follow a sample of citations in the generated report — verify they point to real raw DB entries that support the claims.






