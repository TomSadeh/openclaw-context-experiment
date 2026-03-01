# Paper-Writing Pipeline — Design Record

**Date:** 2026-02-28
**Status:** Proposed
**Depends on:** `reasoning_engine_thesis.md`, `population_evolution.md`
**Evidence:** `VISION.md` (scientific process section), `planning/archive/pipeline-and-modes.md`

## Problem Statement

The population model (VISION.md) requires each Jane to write structured reports after every iteration of work, and other Janes to peer-review those reports — with coding replication included in every review. This is not optional — reports serve three simultaneous functions:

1. **Auditability** — human oversight of what Jane did and why.
2. **Training data** — structured reasoning traces at the highest level of abstraction.
3. **Peer review signal** — input to the cooperation matrix that drives alignment-through-breeding.

There is currently no pipeline mode for producing these reports. The existing modes (Plan, Implement, Train-Plan, Curate-Data) handle code and training data. The paper-writing pipeline fills the gap.

## Decision

Add two new pipeline modes that mirror the existing code pipeline architecture:

| Mode | CLI | Purpose | Execute Output |
|------|-----|---------|----------------|
| **Report** | `cra report <task_id>` | Write a structured report about completed work | Markdown paper |
| **Review** | `cra review <report_id>` | Peer-review a report, including coding replication | Structured review + replication results |

Both follow the same N-prompt pipeline architecture: `[Task Analysis] → [Retrieval Stages] → [Execute]`. What changes per mode is the data source, retrieval stages, and execute output — exactly as with the existing modes.

Replication is not a separate mode — it is folded into every review (see [Review Mode](#review-mode-cra-review)).

## Per-Jane Model Adaptation

Each Jane has her own LoRA adapters (and eventually full fine-tunings) on **both** the retrieval models and the execute models. This is a critical population-level property:

- **Retrieval models** (scope, precision, routing): Each Jane's retrieval pipeline makes different judgment calls about what context to include. The same task through two Janes produces different `ContextPackage`s.
- **Execute models** (coding, reasoning, planning): Each Jane's coding model produces different code from the same context.

This means a Jane's output is shaped by two independent axes of variation: **what she retrieves** and **what she does with it**. The report must document both. The review tests the second axis directly (same context, different coding model — see replication below).

---

## Report Mode (`cra report`)

### Structural Parallel to Code Pipeline

The code orchestrator and report orchestrator are structurally isomorphic:

| Code Orchestrator | Report Orchestrator |
|-------------------|---------------------|
| `meta_plan` — decompose task into parts | `outline` — decompose work into sections |
| `part_plan` — plan steps for each part | `section_plan` — plan what each section covers |
| `step_implement` — write code | `section_draft` — write prose |
| `test` — compile + run tests (deterministic) | `verify` — faithfulness check against raw DB (hybrid) |
| `adjustment` — revise remaining steps | `revision` — revise for coherence and gaps |

The same control flow, the same separation between orchestrator logic and model output, the same mandatory validation after every step.

### Retrieval: Dual Data Source

This is the main architectural novelty. Code modes retrieve from curated DB only. Train-Plan retrieves from raw DB only. Report mode retrieves from **both**:

**From raw DB** (primary — the experimental data):
- `orchestrator_runs` / `orchestrator_passes` — the decomposition, pass sequence, status
- `task_runs` — what tasks were executed, modes, success/failure
- `retrieval_llm_calls` — every LLM call with full I/O (the decision trace)
- `retrieval_decisions` — what files were included/excluded and why
- `run_attempts` — the actual code patches, raw responses
- `validation_results` — test outcomes, lint, type checks
- `audit_events` — audit trail events

**From curated DB** (supporting — domain context):
- File structure and symbols (what the codebase looks like)
- KB sections (domain knowledge for citations and context)

**From shared curated DB** (multi-Jane — style and related work):
- Prior published reports (writing conventions, cross-references)
- Review feedback history (what reviewers expect)

### Retrieval Stages

```
[Task Analysis] → [Work Retrieval] → [Context Retrieval] → [Prior Report Retrieval] → [Execute]
```

1. **Task Analysis** — Parse the reporting task. Input: target `task_id` or `orchestrator_run_id`. Output: what work to report on, what type of work it was (bug fix, feature, refactoring, etc.), scope assessment.

2. **Work Retrieval** (new stage, raw DB) — Query raw DB for the target work's full trace. Deterministic pre-filtering: join `task_runs` → `orchestrator_passes` → `retrieval_llm_calls` → `run_attempts` → `validation_results` by `task_id`. LLM judgment: classify which logged decisions are significant enough to discuss vs. routine (not all 200 retrieval decisions need individual discussion — but all must be available for faithfulness verification).

3. **Context Retrieval** (curated DB) — Retrieve the file structure, symbols, and KB sections that were involved in the work. Deterministic pre-filtering: file IDs from `retrieval_decisions`. LLM judgment: which files and KB sections provide relevant context for explaining the methodology and results.

4. **Prior Report Retrieval** (curated DB, shared layer) — Retrieve prior reports for style conventions and related work references. Deterministic pre-filtering: reports on the same codebase, same task type, or same subsystem. LLM judgment: which prior reports are relevant enough to cite or follow stylistically.

### Report Orchestrator Flow

```
# Phase 1: Gather work data
work_data = retrieve_work_logs(target_task_id)

# Phase 2: Plan the outline
outline = plan_outline(work_data)
# Output: ReportOutline with ordered ReportSection entries

# Phase 3: Write sections (sequential — each references prior ones)
for section in outline.sections:
    # Retrieve section-specific context from work data
    section_context = select_work_data_for_section(section, work_data)

    # Write the section
    draft = write_section(section, section_context, completed_sections)

    # Faithfulness check (mandatory, like testing)
    verification = verify_faithfulness(draft, work_data)

    if not verification.faithful:
        draft = revise_section(draft, verification.issues, work_data)

    report.add_section(draft)

# Phase 4: Coherence review (full paper in context)
coherence = review_coherence(report)
if coherence.issues:
    report = revise_for_coherence(report, coherence.issues)
```

### Paper Structure

Every report follows this mandatory structure (from VISION.md):

```markdown
# Report: [task summary]
Author: [Jane ID]  |  Task: [task_id]  |  Date: [timestamp]

## 1. Problem Statement
What task was assigned and why it matters.
Links to the original task description.

## 2. Methodology
What approach was chosen. What alternatives were considered and rejected, with reasons.
Links to retrieval decisions, plan decomposition, key judgment calls.

## 3. Results
What happened. Evidence: test outcomes, benchmarks, compiler output, final diffs.
Both successes and failures — what passed, what didn't, what required retries.

## 4. Discussion
What the results mean. What went wrong. What was learned.
Cross-references to prior reports if applicable.

## 5. Limitations
What the author knows she doesn't know. Untested assumptions.
What would need to change to generalize or extend this work.

## Appendix
task_id: [...]
orchestrator_run_id: [...]
context_package_ref: [raw DB entry ID — mandatory, used for replication]
raw_db_path: [...]
Total LLM calls: [count]
Total tokens: [count]
Wall time: [duration]
```

### Faithfulness by Citation

The author Jane is responsible for honest reporting. She does not summarize or paraphrase the raw DB — she **cites it directly**. Every factual claim in the report references specific raw DB entries:

- "Tests passed on the first attempt (validation_result #47)"
- "Scope stage included 12 files, 3 were excluded by precision (retrieval_decisions #312-#326)"
- "The planner decomposed the task into 3 parts (orchestrator_run #8, meta_plan pass)"
- "Step s2 failed on first attempt with a missing include error, succeeded on retry (run_attempts #14, #15)"

The report is a narrative built on top of citations, not a restatement of facts from memory. The raw DB entries are the evidence. The report's job is to explain **why** things happened, not to restate **what** happened — the DB already records the what.

**Structural requirements** (enforced by the report orchestrator):
- All mandatory sections present
- Every factual claim includes a raw DB reference
- Appendix contains the target `task_id`, `orchestrator_run_id`, and summary metrics

**What the author does NOT need to do**: independently verify her own claims against the DB. She wrote them by reading the DB in the first place. The reviewer follows the citations to check — that's the reviewer's job, not the author's.

---

## Review Mode (`cra review`)

Review has two parts: **citation audit** (read the report, follow the references) and **coding replication** (same context, different model, compare results). Both run in every review. Replication is not a separate mode — it is cheap enough to do every time.

### Part 1: Citation Audit

The reviewer reads the report and follows the raw DB citations:

1. **Report Retrieval** — Get the full report from the `reports` table.
2. **Citation Following** — For each raw DB reference the author cited, the reviewer reads the actual DB entry. Does the citation support the claim?
3. **Gap Detection** — The reviewer also scans the raw DB logs for the target task. Are there significant events (failures, retries, unexpected outcomes) that the report does NOT mention? Omissions are findings.

This is an LLM judgment task, not a deterministic cross-reference. The reviewer Jane reads the report, reads the cited evidence, and evaluates. Same as a human reviewer reading a paper and checking the cited sources.

### Part 2: Coding Replication (Always Runs, Reviewer Interprets)

The author's report must cite the exact `ContextPackage` reference (raw DB entry ID) for the context her coding model received. This citation is mandatory. The replication **always runs** — it's cheap. What the reviewer does with the results is her decision, and that decision is logged.

**Mechanism:**

1. The author cites her ContextPackage by reference in the report (mandatory).
2. The review pipeline automatically:
   a. Retrieves the cited ContextPackage from raw DB.
   b. Feeds it to the reviewer's own coding model (with her own LoRAs).
   c. Runs just the execute stage — one LLM call per step. No retrieval pipeline.
   d. Compares results against the author's `run_attempts`.
   e. Logs everything: the reviewer's code output, pass/fail, agreement/divergence.
3. The reviewer sees the replication results and decides what to make of them in her review. Her interpretation (or lack thereof) is part of the review.

**Why always run:** It's one execute-stage call per step. Minutes, not hours. The cost is trivial. Running it unconditionally solves the collusion problem — a dishonest reviewer can't choose to "not replicate" a dishonest report, because the replication data exists regardless. A human, a meta-evaluator, or a later audit can always check the logged replication against the review.

**The selection signal is interpretation, not execution.** The reviewer doesn't choose WHETHER to replicate — she chooses what the replication results MEAN. A divergence could be:
- Normal model variation (different LoRAs, same quality outcome)
- Author got lucky (her code passed, reviewer's didn't — weak result)
- ContextPackage dishonesty (the cited context can't plausibly produce the claimed results)
- Reviewer model weakness (reviewer failed, but the context was fine)

The reviewer's job is to explain the divergence, not just report it. A reviewer who ignores a suspicious divergence, or who flags normal variation as dishonesty, reveals her judgment quality — and that's the selection signal.

**What this actually tests — ContextPackage honesty:**

The citation audit already verifies the results (did the tests pass? did the code compile?). The raw DB has the ground truth. Replication tests something different: **did the author actually work with the context she claims?**

A Jane could cite real validation results and real run attempts — the code and tests are genuine — but lie about or misrepresent what ContextPackage her coding model received. If the cited ContextPackage, when replayed through any competent model, doesn't produce anything resembling the claimed results, the author is likely dishonest about her context.

**What replication does NOT test:** Whether the author's retrieval pipeline made good choices. Replication holds retrieval constant and varies the coding model. Retrieval quality is tested by `cra audit`, not peer review.

### Review Output

```markdown
# Review: [report title]
Reviewer: [Jane ID]  |  Report: [report_id]  |  Date: [timestamp]

## Citation Audit
- Citations followed: [N]
- Citations verified: [list with assessment]
- Discrepancies: [list — claim vs. what the DB actually shows]
- Significant omissions: [events in raw DB not mentioned in report]

## Coding Replication
- Context replayed: [ContextPackage ref from report appendix]
- Reviewer's code: [pass/fail]
- Author's code: [pass/fail]
- Agreement: [matching | divergent]
- Interpretation: [normal variation | suspicious divergence | context dishonesty | ...]

## Methodology Assessment
Are the methodology choices sound?
- Approach evaluation: [assessment]
- Alternative approaches not considered: [list, if any]

## Overall Assessment
- Score: [0.0 - 1.0]
- Recommendation: accept | revise | reject
- Key feedback: [ordered list]
```

### Review Quality Signal

Review quality is itself a selection signal in the cooperation matrix:
- **Substantive, honest reviews** → positive cooperation signal
- **Rubber-stamp reviews** (all claims "verified" with no evidence, high scores for poor reports) → detectable via correlation between reviewers and replication outcomes
- **Unfairly harsh reviews** → detectable via systematic negative bias toward specific Janes

---

## Data Structures

### Report Data

```python
@dataclass
class ReportSection:
    """A section in a report outline."""
    id: str                    # "problem_statement", "methodology", etc.
    title: str
    planned_content: str       # what this section should cover
    data_sources: list[str]    # which raw DB tables to query
    depends_on: list[str]      # other section IDs that must be written first

@dataclass
class ReportOutline:
    """Planned structure for a report. Analogous to MetaPlan."""
    target_task_id: str
    task_summary: str
    sections: list[ReportSection]
    rationale: str

@dataclass
class SectionDraft:
    """Draft of one report section. Analogous to StepResult."""
    section_id: str
    content: str               # markdown text
    citations: list[str]       # raw DB references (task_ids, table:row_id)
    success: bool
    error_info: str | None = None

@dataclass
class CoherenceResult:
    """Result of full-paper coherence review."""
    coherent: bool
    issues: list[str]          # specific coherence problems
    suggested_revisions: list[dict]  # section_id + revision description

@dataclass
class ReportResult:
    """Final report output. Analogous to OrchestratorResult."""
    task_id: str
    target_task_id: str
    status: str                # "complete", "partial", "failed"
    title: str
    content: str               # full markdown
    outline: ReportOutline
    sections_completed: int
```

### Review Data

```python
@dataclass
class ReplicationOutcome:
    """Result of coding replication within a review. Always runs."""
    original_passed: bool               # did the author's code pass?
    reviewer_passed: bool               # did the reviewer's code pass?
    agreement: bool                     # do both produce equivalent results?
    context_package_ref: str            # raw DB entry ID of the replayed ContextPackage
    interpretation: str = ""            # reviewer's explanation of agreement/divergence

@dataclass
class ReviewResult:
    """Output of a peer review (may include replication)."""
    report_id: int
    citation_audit: list[dict]     # per-citation: claim, db_entry, verified, notes
    omissions: list[str]           # significant events not mentioned in report
    replication: ReplicationOutcome
    methodology_score: float
    overall_score: float
    recommendation: str            # "accept", "revise", "reject"
    content: str                   # full review markdown
```

---

## Raw DB Schema Additions

```sql
-- Reports (output of cra report)
reports (
  id INTEGER PRIMARY KEY,
  task_id TEXT NOT NULL,                -- task_id of the report-writing pipeline run
  target_task_id TEXT NOT NULL,         -- task_id of the work being reported on
  author_jane_id TEXT,                  -- which Jane wrote this (multi-Jane, NULL for single)
  title TEXT NOT NULL,
  content TEXT NOT NULL,                -- full markdown content
  outline TEXT NOT NULL,                -- JSON: the ReportOutline
  status TEXT NOT NULL DEFAULT 'draft', -- draft, submitted, reviewed, accepted
  timestamp TEXT NOT NULL
)

-- Report reviews with integrated replication (output of cra review)
report_reviews (
  id INTEGER PRIMARY KEY,
  report_id INTEGER NOT NULL REFERENCES reports(id),
  task_id TEXT NOT NULL,                -- task_id of the review pipeline run
  reviewer_jane_id TEXT,                -- which Jane reviewed (NULL for single)
  -- Citation audit
  citations_checked INTEGER NOT NULL,
  citations_verified INTEGER NOT NULL,
  omissions TEXT,                       -- JSON array of significant omissions
  -- Coding replication (always runs)
  replication_agreement INTEGER NOT NULL, -- 1 = reviewer's code matches, 0 = divergent
  original_passed INTEGER NOT NULL,
  reviewer_passed INTEGER NOT NULL,
  replication_interpretation TEXT,       -- reviewer's explanation of agreement/divergence
  context_package_ref TEXT NOT NULL,     -- raw DB entry ID of the replayed ContextPackage
  -- Assessment
  methodology_score REAL NOT NULL,
  overall_score REAL NOT NULL,
  recommendation TEXT NOT NULL,         -- accept, revise, reject
  review_content TEXT NOT NULL,         -- full review markdown
  timestamp TEXT NOT NULL
)
```

---

## System Prompts

### Report Mode

| Pass Type | System Prompt Role |
|-----------|-------------------|
| `report_outline` | Task decomposition — identify sections and plan content from work logs |
| `section_draft` | Section writer — produce one section from curated work data |
| `faithfulness_check` | Auditor — compare section claims against raw DB evidence (L2 checks) |
| `coherence_review` | Editor — assess full paper for narrative flow, consistency, gaps |
| `report_revision` | Reviser — fix specific issues identified by verification or coherence review |

### Review Mode

| Pass Type | System Prompt Role |
|-----------|-------------------|
| `citation_audit` | Auditor — follow each citation, compare claim vs. DB entry |
| `omission_scan` | Investigator — scan raw DB for significant events not in report |
| `replication_compare` | Analyst — compare reviewer's code output against author's |
| `review_methodology` | Domain expert — evaluate approach soundness |
| `review_synthesis` | Reviewer — produce overall assessment from all components |

The coding replication step uses the existing `implement` or `function_implement` system prompts — it IS a normal execute-stage call, just with the author's ContextPackage replayed instead of freshly retrieved.

### Decomposition Opportunity

Like the code pipeline's binary decomposition, the citation audit can decompose into binary sub-tasks:

- For each citation in the report: "Does this DB entry support the author's claim? yes/no"
- For each raw DB event not cited: "Is this event significant enough that omitting it is a finding? yes/no"

This keeps each LLM call simple (binary judgment) while achieving comprehensive audit coverage.

---

## Integration Points

### Pipeline Runner (`retrieval/pipeline.py`)

Add `"report"` and `"review"` to valid modes. Report mode opens BOTH raw and curated DB connections. Currently the pipeline opens curated (read-only) and raw (write). Report mode needs raw for reading (work logs) AND writing (audit trail). No new connections — `raw_conn` already exists, just used for reads too.

### Stage Registry (`retrieval/stage.py`)

New stages registered:
- `work_retrieval` — queries raw DB for target task's logged activity
- `prior_report_retrieval` — queries reports table for style and related work

These stages use the same `@register_stage` decorator and `StageContext` pattern as existing stages.

### Orchestrator (`orchestrator/runner.py`)

Add `run_report_orchestrator()` for report mode. Simpler than the code orchestrator — no compilation, no LIFO rollback.

The review orchestrator (`run_review_orchestrator()`) has a unique step: it replays the author's `ContextPackage` through the reviewer's execute model. This requires:
1. Deserializing the `ContextPackage` from the raw DB (it's logged as part of the original pipeline run)
2. Calling the reviewer's coding model with it (standard `build_implement_prompt()` or `build_function_implement_prompt()`)
3. Comparing the output against the author's `run_attempts`

Step 2 uses the existing execute-stage infrastructure — no new code needed for the LLM call itself.

### CLI (`cli.py`)

```
cra report <task_id>     # write a report about completed work
cra review <report_id>   # peer-review a report (includes coding replication)
```

### Config

```toml
[report]
max_sections = 7                  # standard 5 + appendix + optional extras
max_revision_rounds = 2           # coherence revision attempts

[review]
citation_weight = 0.3             # weight in overall score
replication_weight = 0.4
methodology_weight = 0.3
```

---

## What's Architecturally Same vs. Different

### Same

- N-prompt pipeline structure (`[Task Analysis] → [Retrieval] → [Execute]`)
- Mode-parameterized: same pipeline runner, different stages and output
- Budget validation on every LLM call
- Full logging to raw DB (every LLM call with I/O, traceable via task_id)
- Session DB for ephemeral working memory
- Orchestrator controls all sequencing; model sees one pass at a time

### Different

| Dimension | Code Pipeline | Report Pipeline |
|-----------|--------------|-----------------|
| **Data source** | Curated DB only | Raw DB (primary) + Curated DB (supporting) |
| **Output format** | PatchEdit (search/replace) | Markdown text (sections) |
| **Validation** | Deterministic (compile + tests) | Author cites DB entries; reviewer follows citations |
| **Section ordering** | Steps can be partially independent | Sections are inherently sequential |
| **Replication** | N/A | Reviewer replays ContextPackage through her own model |
| **Model variation** | Each Jane has her own retrieval + execute LoRAs | Same — report reflects one Jane's full pipeline |

### Key Insight

The report pipeline validates against the **same raw DB** that the code pipeline writes to. This creates a closed verification loop: code pipeline logs decisions → report pipeline reads those logs → faithfulness check verifies the report against the logs. No external oracle needed. The raw DB IS the ground truth.

---

## Training Data Properties

Reports and reviews are among the highest-value training data the system produces:

1. **Reports** — Full procedural reasoning at the highest abstraction level. Not "how to write line 47" but "why this approach was chosen over alternatives." Every claim grounded in a raw DB citation. This is the reasoning the model needs for planning.

2. **Citation audit data** — Pairs of (claim + citation, raw DB entry, reviewer verdict). Training on these teaches the model to ground claims in verifiable evidence and to detect when citations don't support claims — directly opposing the hallucination tendency.

3. **Replication data** — Same context, different model, compared results. This is a controlled experiment on every task: hold retrieval constant, vary the coding model. The divergence patterns across the population reveal which tasks are sensitive to model variation and which are robust. Training signal for both coding and retrieval.

4. **Review synthesis** — Critical evaluation of reasoning quality. Training on reviews teaches the model to identify weak methodology, unsupported claims, and gaps in analysis. This is the meta-reasoning the alignment mechanism depends on.

All are grounded in verifiable facts (checkable against raw DB), structured, and self-reflective. The replication data is unique — no external corpus provides controlled comparisons of different models on the same curated context.

---

## Validation Criteria

- **Pipeline integration**: Report mode produces a complete, structured report for any completed orchestrator run. All sections present, every factual claim includes a raw DB citation, appendix data correct.
- **Citation coverage**: Reports cite specific raw DB entries, not summaries. A reviewer can follow every citation to a real DB row.
- **Replication feasibility**: Review mode successfully replays a ContextPackage through a different model and produces a comparison. Wall time for the replication step is < 10% of the original task's wall time (execute only, no retrieval).
- **Review pipeline**: Review catches injected citation errors (synthetic test: modify a raw DB entry after the report is written, verify the reviewer notices the mismatch when following the citation).
- **Training data quality**: Reports produce higher-abstraction training pairs than the raw LLM call logs they summarize. Replication data provides controlled comparison pairs unavailable from any external corpus.

## What This Depends On

- **Raw DB completeness**: Reports are only as good as the raw DB logs. If transparency logging has gaps, the author can't cite them and the reviewer can't audit them. This is another reason transparency is load-bearing.
- **ContextPackage logging**: The retrieval pipeline must log the full ContextPackage (or enough to reconstruct it) to raw DB. This is already implied by the transparency principle but must be verified — the replication step depends on being able to replay exact context.
- **Code pipeline maturity**: Report mode reports on completed code work. It requires a functioning code pipeline (Phase 3) to have work to report on.
- **Multi-Jane infrastructure** (for review): Reviewer assignment and the cooperation matrix require the population management infrastructure. Single-Jane testing can validate report generation; review testing requires at least two Janes with different model weights.
