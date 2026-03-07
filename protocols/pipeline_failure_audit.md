# Pipeline Failure Audit Protocol

How to systematically find and fix context curation problems in the pipeline.

The pipeline has a linear flow: raw task → retrieval stages → `ContextPackage` → execute stages. Every execute stage (plan, scaffold, implement, adjust) reads from the same `ContextPackage`. If the context is dirty, everything downstream is dirty. Audit the source, not the symptoms.

---

## Part A: Code Audit (do this first)

Walk the code in three layers, following the data flow. The question at every step is: **what gets in, and should it?**

### Layer 1: What goes into the retrieval pipeline?

Before any LLM call happens, the pipeline reads from the curated DB and builds an initial candidate set. Audit this layer by reading:

- **File index**: What does the curated DB contain for this repo? Are KB sections mixed with repo source files? What does `files` table look like — `file_source` values, path patterns, counts.
- **File tree builder**: How is `repo_file_tree` constructed? Does it include KB paths? Does it have a size cap?
- **Environment brief**: What goes into the `<environment>` block prepended to prompts?

**What to look for**: Data-level pollution. KB content appearing where only repo content should. Unbounded listings. Anything included unconditionally regardless of relevance.

### Layer 2: How do retrieval stages filter?

Each retrieval stage starts with candidates and narrows them. Read the stage code and ask:

- **Task analysis** (`task_analysis.py`): What is assembled into the prompt? What is unconditional vs conditional? Is output budget appropriate for the task (1-2 sentence summary)?
- **Routing** (`routing.py`): How does it decide which stages to run? What context does it receive for that decision?
- **Scope** (`scope_stage.py`): What candidates does it start with? How does it filter? What survives?
- **Precision** (`precision_stage.py`): What symbols does it evaluate? How does it classify detail levels?
- **KB stage** (`kb_stage.py`): How does it select KB sections? Does it pre-filter by domain? What caps exist?
- **Assembly** (`context_assembly.py`): How does it combine survivors into `ContextPackage`? What gets included unconditionally? What gets cut when budget is tight?

**What to look for**: Stages that include too much by default. Stages that don't filter at all for certain input shapes (e.g., greenfield repos with no source files). Candidates that bypass filtering. Budget validation gaps.

### Layer 3: How do execute stages consume the context?

All execute stages receive a `ContextPackage` and build prompts from it. Read:

- **`ContextPackage.to_prompt_text()`**: What does the serialized context look like? How big is it?
- **`build_*_prompt()` in `prompts.py`**: How much of the package goes into each prompt? What other sections are added (intent, prior analysis, cumulative diff)?
- **`build_decomposed_scaffold_prompt()`**: Same questions for scaffold micro-stages.
- **System prompts**: Do they constrain output format and length clearly enough for a small model?

**What to look for**: Prompts where the actual task description is a tiny fraction of total tokens. Prompts that dump context without regard for the stage's actual needs. Output budgets mismatched to expected output size. System prompts that are vague about format.

### Deliverable

A list of findings, each with:
- **Location**: file and line
- **Problem**: what's wrong (e.g., "KB paths included in repo file tree unconditionally")
- **Category**: prompt pollution / missing filter / budget mismatch / format ambiguity
- **Severity**: blocks pipeline / degrades quality / cosmetic
- **Fix direction**: one sentence on what to change

---

## Part B: DB Audit (only if needed)

Use the raw DB to verify findings from Part A against actual run data, or to investigate failures that the code audit doesn't explain.

### 1. Identify the Run

```
benchmarks/results/<timestamp>/proto-jane/L0-<NNN>/output.txt
```

Get `Task ID`. The composite task_id format in the DB:
- `<id>:meta_plan` — meta plan pipeline
- `<id>:part_plan:<part>` — part plan pipeline
- `<id>:scaffold:<part>` — scaffold pipeline
- `<id>:code_step:<part>:<step>` — code steps
- `report:<id>:<hash>` — report generation

### 2. List All LLM Calls

```sql
SELECT id, task_id, stage_name, sub_stage, prompt_tokens, completion_tokens
FROM retrieval_llm_calls
WHERE task_id LIKE '<base_task_id>%'
ORDER BY id;
```

### 3. Anomaly Signals

| Signal | Meaning |
|--------|---------|
| `completion_tokens` = configured max (2048, 4096) | Hit output cap — hallucination or repetition loop |
| `completion_tokens` = 2 | Binary judgment (yes/no) — normal |
| `completion_tokens` far exceeds expected for stage | Over-generation |
| Calls stop abruptly after a stage | That stage crashed |

### 4. Inspect a Specific Call

```sql
SELECT system_prompt, prompt, response
FROM retrieval_llm_calls WHERE id = <call_id>;
```

Ask:
1. **System prompt**: Correct for this stage?
2. **User prompt**: Relevant to the task, or garbage from upstream?
3. **Response**: Expected format, or hallucination / repetition?

### 5. Useful Queries

```sql
-- Token budget summary by stage
SELECT stage_name, sub_stage, COUNT(*) as calls,
       AVG(prompt_tokens) as avg_in, AVG(completion_tokens) as avg_out,
       MAX(completion_tokens) as max_out
FROM retrieval_llm_calls WHERE task_id LIKE '<id>%'
GROUP BY stage_name, sub_stage ORDER BY max_out DESC;

-- Calls that hit the output cap
SELECT id, task_id, stage_name, sub_stage, prompt_tokens, completion_tokens
FROM retrieval_llm_calls WHERE task_id LIKE '<id>%'
  AND completion_tokens >= 512 ORDER BY completion_tokens DESC;
```

---

## Part C: Root Cause Classification

| Category | Description | Fix direction |
|----------|-------------|---------------|
| **Data pollution** | Wrong data in curated DB (e.g., KB paths as repo files) | Fix the indexer or query that mixes data sources |
| **Prompt pollution** | Irrelevant content in prompt drowns out the task | Remove the irrelevant section, or filter it before inclusion |
| **Missing filter** | A retrieval stage doesn't filter for a certain input shape | Add filtering logic for that case |
| **Budget mismatch** | Output budget too large or too small for the stage's actual needs | Set per-stage max_tokens |
| **Format ambiguity** | System prompt doesn't constrain output clearly enough for a small model | Tighten the system prompt |
| **Upstream propagation** | Bad output from stage N poisons stage N+1 | Fix stage N; the downstream failure is a symptom |

---

## Part D: Recording Findings

Add to `TODO.md`:
- Bug ID (B10, B11, ...)
- Location (file:line)
- Root cause category
- Causal chain if upstream propagation is involved
- Fix direction

---

## Appendix: Example Audit — Run 1894efc3 (2026-03-07)

**Observed failure**: scaffold type_need produced repetitive `{"name": "int"}`, JSON truncated at 512 tokens, pipeline crashed.

**DB trace**:

| Call | Stage | Tokens in→out | Finding |
|------|-------|---------------|---------|
| 3872 | task_analysis | 4096→2048 | Hit output cap. Hallucinated Java curriculum. |
| 3966 | scaffold: task_analysis | 4096→2048 | Same hallucination repeated. |
| 4000 | scaffold: type_need | 2479→512 | Hit output cap. 36× `{"name": "int"}`. |

**Code-level root cause**: `task_analysis.py:186` includes `repo_file_tree` unconditionally. For the benchmark repo, this tree contains 1173 KB-indexed section paths (CERT C, K&R, cppreference). The 2B model attends to the 1100-line file tree instead of the 2-line task description.

**Category**: Data pollution (KB paths in file index) → prompt pollution (file tree in task_analysis) → hallucination → upstream propagation to all downstream stages.
