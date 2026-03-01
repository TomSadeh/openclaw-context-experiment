# Citation Reference Spec for Clean Room Agent Reports and Reviews

## Context

Reports and reviews cite raw DB entries as evidence. The current design record uses informal prose citations like `validation_result #47` and `run_attempts #14, #15`. These are ambiguous to parse, impossible to validate deterministically, and would require the LLM to invent ad-hoc formats. This spec defines a canonical, deterministic, fail-fast citation grammar that can be parsed without ambiguity, validated against the database, and used as training signal.

---

## 1. Grammar (EBNF)

```
citation     = "[@" db_ref "]"
db_ref       = "raw:" table ":" id_spec
id_spec      = single_id | range
single_id    = integer
range        = integer ".." integer
integer      = digit { digit }
digit        = "0" | "1" | ... | "9"
table        = allowed_table_name
```

**Canonical form:** `[@raw:<table>:<id>]`

**Examples:**
- `[@raw:validation_results:47]` — single row
- `[@raw:run_attempts:14..15]` — inclusive range (rows 14 and 15)
- `[@raw:orchestrator_passes:8]` — single row

**What is NOT a citation:** Any `[@` token that doesn't match the grammar exactly. No partial matches, no loose parsing. If it starts with `[@` and doesn't parse, that's a hard error in the report (see section 4).

**Ranges:** `a..b` means rows with `id >= a AND id <= b`. The range must be ascending (`a <= b`). Ranges are for citing a contiguous sequence of related entries (e.g., retrieval decisions from a single stage). A range where `a == b` is valid but should be written as a single id (the faithfulness check can flag it as a style warning, not a hard error).

---

## 2. Allowed Table Allowlist

Only raw DB tables that contain task-scoped, auditable data are citable. Curated DB tables are not cited — they're reference context, not evidence of work performed.

| Table | Rationale |
|-------|-----------|
| `task_runs` | Top-level execution records — mode, model, success/failure |
| `run_attempts` | Individual code generation attempts — the actual work product |
| `validation_results` | Test/lint/type-check outcomes per attempt |
| `retrieval_llm_calls` | Every LLM call in retrieval — the decision trace |
| `retrieval_decisions` | Per-file/symbol inclusion/exclusion with reasons |
| `orchestrator_runs` | Orchestrator-level execution records |
| `orchestrator_passes` | Individual passes within orchestrator (meta_plan, part_plan, etc.) |
| `audit_events` | Audit trail events |
| `context_packages` | Logged ContextPackages (to be added — Part 1d of paper-writing-implementation plan) |

**Excluded (with rationale):**

| Table | Why excluded |
|-------|-------------|
| `index_runs` | Indexing is infrastructure, not task work |
| `enrichment_outputs` | Enrichment is preprocessing, not task execution |
| `session_archives` | Binary blobs, not human-readable evidence |
| `training_plans` | Phase 4 training artifacts, not task evidence |
| `training_datasets` | Phase 4 training artifacts |
| `adapter_registry` | Model metadata, not task evidence |
| `reports` | Reports cite raw evidence, not other reports (cross-references use prose, not citations) |
| `report_reviews` | Same — reviews are not cited as evidence |

The allowlist is a named constant in code. Adding a table requires updating the constant and the spec. Removing a table is a breaking change that requires a migration strategy (see section 5).

---

## 3. Task Scoping Rules

**Every cited row must belong to the report's target task.**

A report is about a specific `target_task_id`. Every citation resolves to a row in raw DB. That row must be traceable to the target task:

| Table | Scoping column | Rule |
|-------|---------------|------|
| `task_runs` | `task_id` | Must equal `target_task_id` or be a sub-task (`target_task_id:impl:...`) |
| `run_attempts` | `task_run_id` | The parent `task_runs.task_id` must scope to target |
| `validation_results` | `attempt_id` | The parent chain (`validation_results` → `run_attempts` → `task_runs`) must scope to target |
| `retrieval_llm_calls` | `task_id` | Must match target (including sub-task prefixes) |
| `retrieval_decisions` | `task_id` | Must match target (including sub-task prefixes) |
| `orchestrator_runs` | `task_id` | Must equal `target_task_id` |
| `orchestrator_passes` | `orchestrator_run_id` | The parent `orchestrator_runs.task_id` must scope to target |
| `audit_events` | `task_id` | Must match target (NULL task_id = not scopeable = not citable) |
| `context_packages` | `task_id` | Must match target |

**Sub-task matching:** The orchestrator creates sub-task IDs by appending suffixes (e.g., `task_id:impl:p1:s1`). A citation scopes to the target only if:
- `row.task_id == target_task_id`, or
- `row.task_id` starts with `target_task_id + ":"`.

This is a **boundary-aware** prefix rule. Plain `startsWith(target_task_id)` is invalid because it would mis-scope IDs like `TASK-10` under `TASK-1`.

**Hard error:** A citation that resolves to a row scoped to a different task is a faithfulness violation. The report is claiming evidence from someone else's work.

---

## 4. Validation Rules and Hard Errors

Validation runs in two contexts: **authoring** (faithfulness check during report generation) and **review** (citation audit during peer review). The same validator is used in both — the difference is who triggers it.

### Parse-time errors (hard, immediate)

| Condition | Error |
|-----------|-------|
| `[@` token found but does not match grammar | `CitationParseError` — malformed citation |
| Table name not in allowlist | `CitationParseError` — unknown table |
| ID is zero or negative | `CitationParseError` — invalid ID |
| Range `a > b` | `CitationParseError` — descending range |

### Resolution-time errors (hard, during validation pass)

| Condition | Error |
|-----------|-------|
| Row does not exist in raw DB | `CitationResolutionError` — dangling reference |
| Row exists but scopes to different task | `CitationScopeError` — out-of-scope evidence |
| Range includes IDs that don't exist | `CitationResolutionError` — partial range (all IDs in range must exist) |

### Structural errors (hard, report-level)

| Condition | Error |
|-----------|-------|
| A mandatory section contains zero citations | `CitationCoverageError` — unsupported section |
| Report appendix missing `context_package_ref` | `CitationCoverageError` — replication impossible |

**Mandatory report template (MVP, hard requirement):**
- `# Abstract`
- `# Problem Statement`
- `# Methodology`
- `# Results`
- `# Appendix`

Headings must match exactly (case + punctuation). Missing/renamed/reordered required headings is `ReportStructureError`.

**Mandatory citation sections:** Problem Statement (at least one `task_runs` or `orchestrator_runs` citation), Results (at least one `validation_results` or `run_attempts` citation), Methodology (at least one `retrieval_decisions` or `retrieval_llm_calls` citation). `Abstract` and `Appendix` do not require citations.

### Not errors (warnings only)

| Condition | Treatment |
|-----------|-----------|
| Same row cited multiple times | Warning — redundant but not wrong |
| Range where `a == b` | Style warning — use single ID form |
| Section has citations but low density (heuristic) | Info — reviewer decides significance |

**No silent recovery.** If a citation fails parse or resolution, the faithfulness check fails the section. The report orchestrator retries with the specific error (same pattern as compile-and-retry in code pipeline). If it still fails after max retries, the section is marked as failed and the report status is `"partial"`.

---

## 5. Backward Compatibility

**There is no backward compatibility problem.** No citations exist yet — the paper writing pipeline is unimplemented. The informal examples in the design record (`validation_result #47`) are documentation, not a format contract. The design record will be updated to use the canonical form.

If in the future a table is removed from the allowlist:
- Existing reports with citations to the removed table remain valid in raw DB (the data doesn't change).
- New reports cannot cite the removed table.
- The reviewer's citation audit resolves against the DB as-is — if the table still exists, the row still resolves.
- If the table is actually dropped from the schema, existing citations become dangling references. This is a hard error in citation audit, which is correct — the evidence is gone.

No silent fallback. No "try the old format." No format detection heuristics.

---

## 6. Parsing Algorithm

**Input:** Markdown text (report or review content).
**Output:** List of `CitationRef` objects, each with table name, ID(s), and source position (line, column) in the document.

**Algorithm:**

1. Scan text for the literal two-character sequence `[@`. This is the only entry point. No other pattern initiates citation parsing.

2. From the character after `[@`, attempt to match `raw:` (literal). If it doesn't match, emit `CitationParseError` with position.

3. From the character after `raw:`, read characters until `:` (the table name delimiter). The collected string is the candidate table name. If no `:` found before `]`, newline, or EOF, emit `CitationParseError`.

4. Validate the table name against the allowlist. If not found, emit `CitationParseError`.

5. From the character after the second `:`, read the id_spec:
   - Read digits to form the first integer.
   - If the next two characters are `..`, read digits to form the second integer. This is a range.
   - If the next character is `]`, this is a single ID.
   - Any other character: `CitationParseError`.

6. Expect `]` as the closing delimiter. If not found before newline or EOF, `CitationParseError`.

7. Construct `CitationRef(table, ids, line, col)` where `ids` is either a single int or a (start, end) tuple.

**Properties:**
- Single-pass, left-to-right, no backtracking.
- The `[@` sequence is unique — it doesn't appear in normal markdown (markdown link references use `[text][@ref]`, not `[@` bare).
- No regex ambiguity — each step either matches or fails.
- Position tracking enables error messages like `"line 47, col 23: unknown table 'foo'"`.

---

## 7. Test Matrix

### Valid citations

| Input | Table | IDs | Notes |
|-------|-------|-----|-------|
| `[@raw:validation_results:47]` | validation_results | 47 | Basic single |
| `[@raw:run_attempts:1]` | run_attempts | 1 | Minimum ID |
| `[@raw:retrieval_decisions:312..326]` | retrieval_decisions | 312-326 | Range |
| `[@raw:orchestrator_passes:8]` | orchestrator_passes | 8 | Single |
| `[@raw:task_runs:100]` | task_runs | 100 | Top-level record |
| `[@raw:audit_events:5..5]` | audit_events | 5-5 | Degenerate range (warning, not error) |
| `[@raw:context_packages:3]` | context_packages | 3 | ContextPackage ref |

### Parse errors (malformed)

| Input | Error reason |
|-------|-------------|
| `[@raw:validation_results]` | Missing ID after second colon |
| `[@raw:validation_results:]` | Empty ID |
| `[@raw::47]` | Empty table name |
| `[@validation_results:47]` | Missing `raw:` prefix |
| `[@raw:validation_results:47` | Missing closing `]` |
| `[@raw:validation_results:-1]` | Negative ID |
| `[@raw:validation_results:0]` | Zero ID (SQLite PKs start at 1) |
| `[@raw:validation_results:abc]` | Non-numeric ID |
| `[@raw:validation_results:10..5]` | Descending range |
| `[@raw:foo_table:1]` | Table not in allowlist |
| `[@raw:reports:1]` | `reports` excluded from allowlist |
| `[@curated:files:1]` | Only `raw:` prefix is valid |
| `[@raw:validation_results:1,2,3]` | Comma-separated not supported (use separate citations) |

### Resolution errors (well-formed but invalid against DB)

| Input | DB state | Error reason |
|-------|----------|-------------|
| `[@raw:validation_results:99999]` | Row 99999 doesn't exist | Dangling reference |
| `[@raw:task_runs:5]` | Row 5 exists but `task_id` is a different task | Out-of-scope evidence |
| `[@raw:run_attempts:10..15]` | Rows 10-13 exist, 14-15 don't | Partial range — all must exist |
| `[@raw:audit_events:7]` | Row 7 has `task_id = NULL` | Unscopeable — not citable |

### Embedding in prose (context tests)

| Text | Citations found |
|------|----------------|
| `Tests passed ([@raw:validation_results:47]).` | 1 citation |
| `See [@raw:run_attempts:14] and [@raw:run_attempts:15].` | 2 citations |
| `Decisions [@raw:retrieval_decisions:312..326] show...` | 1 citation (range) |
| `No citations in this sentence.` | 0 citations |
| `Email user[@example.com is not a citation.` | 0 citations (no `[@` — the `@` is preceded by `r`, not `[`) |
| `Markdown link [text][@raw:foo:1] is tricky.` | 1 parse error (`foo` not in allowlist) — the `[@` triggers parsing |

---

## 8. Storage and Review Output Schema Implications

### Citation storage in reports

The `reports` table stores the full markdown `content` with citations embedded inline. No separate citation table — citations are part of the text, parsed on demand.

However, the faithfulness check (during report generation) and citation audit (during review) both parse citations. To avoid re-parsing, store the parsed citation list alongside the report:

Add a column to `reports`:
```
citations_json TEXT    -- JSON array of {"table": str, "ids": [int], "line": int, "col": int}
```

Populated after the faithfulness check passes. This is a materialized parse - the source of truth is always the inline text, but the JSON avoids re-parsing for review. If `citations_json` and inline text disagree, this is a hard `CitationMaterializationMismatchError` (no silent regeneration in validation/review paths). Repair must be explicit (re-run parser and write corrected materialization in a dedicated repair operation).

### Citation audit in reviews

The `report_reviews` table already has `citations_checked` and `citations_verified` (integer counts). Extend with per-citation detail:

Add a column to `report_reviews`:
```
citation_details_json TEXT    -- JSON array of per-citation audit results
```

Each entry:
```
{
  "ref": "[@raw:validation_results:47]",    -- the citation as it appears in text
  "table": "validation_results",
  "ids": [47],
  "claim_context": "Tests passed on first attempt",  -- surrounding prose
  "db_content_summary": "...",              -- what the DB row actually says
  "verified": true,                         -- reviewer's judgment
  "notes": ""                               -- reviewer's explanation if disputed
}
```

This gives the cooperation matrix fine-grained signal: which citations did the reviewer verify, which did she dispute, and what was her reasoning?

### Omission detection

For the omission scan, the reviewer's output includes events found in raw DB but not cited. These are stored in the existing `omissions` column (JSON array of strings). Each omission includes the raw DB reference in canonical citation form so it can be followed:

```
"Row [@raw:run_attempts:16] shows a failed attempt not mentioned in the report."
```

This makes omissions themselves verifiable — the meta-evaluator (or human) can follow the citation to confirm the omission is real.



---

## 9. Implementation Checklist

1. Add citation parser module (for example `src/clean_room_agent/report/citations.py`) with:
- `parse_citations(text: str) -> list[CitationRef]`
- strict grammar handling and position-aware `CitationParseError`

2. Add allowlist + scoping validator (same module or `report/citation_validation.py`) with:
- table allowlist constant
- boundary-aware task scoping check (`== target_task_id` or `target_task_id + ":"`)
- `CitationResolutionError`, `CitationScopeError`, `CitationCoverageError`, `ReportStructureError`

3. Add mandatory-template validator for exact headings:
- `# Abstract`
- `# Problem Statement`
- `# Methodology`
- `# Results`
- `# Appendix`

4. Add raw DB query helpers for citation resolution by table and ID/range:
- deterministic lookups only (no fuzzy matching)
- all IDs in range must resolve

5. Update report generation flow:
- parse + validate citations during faithfulness check
- fail section on any hard citation error
- persist `citations_json` only after successful validation

6. Update review flow:
- re-validate inline citations against DB and task scope
- compare inline parse vs `citations_json`
- raise `CitationMaterializationMismatchError` on mismatch
- persist per-citation audit details in `citation_details_json`

7. Add schema changes:
- `reports.citations_json TEXT`
- `report_reviews.citation_details_json TEXT`

8. Add tests:
- parser unit tests from Section 7 matrix
- task-scope boundary tests (`TASK-1` vs `TASK-10`)
- report template structure tests (missing/renamed/reordered headings)
- materialization mismatch hard-error test
- integration tests for report faithfulness and review citation audit
