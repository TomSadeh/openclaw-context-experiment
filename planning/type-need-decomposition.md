# Type Need Decomposition

## Problem

The `type_need` scaffold stage asks a 2B model to free-form generate a list of
custom C types needed per function. This triggers repetition loops (B9) and
concept/type confusion (`exit_code` listed as a custom type). The model often
knows the answer but cannot reliably emit constrained structured output.

## Current Flow

```
For each function seed:
    LLM(reasoning): "What custom types does this function need?"
    -> free-form output (was JSON, now flat list)
    -> parse, dedup, filter primitives
    -> also trust the model's guessed system includes
```

One reasoning-model call per function seed, with free-form generation and
string parsing.

## Proposed Flow

```
1. Extract type-like candidates deterministically from the part plan text
2. Filter out function names, C primitives, C keywords, and known system types
3. Binary judgment per candidate (classifier model, 0.8B):
     "Is {name} a custom C type needed anywhere in this part?"
4. Binary judgment per (candidate, function seed):
     "Does function {seed} require type {name}?"
5. Build type_inputs from confirmed candidates + confirmed consumers
6. Resolve owner_header per type from candidate headers
7. Derive header system includes deterministically after type_fields + signatures
8. Derive stub/source system includes separately from deterministic stub needs
```

Zero free-form generation. The model only answers yes/no. `type_need` no longer
owns system-include decisions.

## Candidate Extraction (Step 1)

Sources to scan for type-like identifiers:
- `part_plan.task_summary`
- `step.description` for each step in the plan
- `seed.description` for each function seed
- explicit type cue phrases in the text (`struct X`, `enum X`, `union X`, `typedef X`, `type X`)
- `seed.name` only for exclusion, not inclusion

Identifier patterns:
- PascalCase: `[A-Z][a-zA-Z0-9_]*[a-z][a-zA-Z0-9_]*`
- typedef-style `_t`: `[A-Za-z_][A-Za-z0-9_]*_t`
- explicit type-cue capture: `(struct|enum|union|typedef|type)\s+([A-Za-z_][A-Za-z0-9_]*)`

This is broader than PascalCase-only extraction and covers common C naming
styles such as `foo_t`, `test_runner_t`, and names introduced with explicit type
language in the plan text.

Filter out:
- Function seed names (functions are not types)
- `_C_PRIMITIVE_TYPES` and other known system typedefs (`size_t`, `FILE`, `va_list`, etc.)
- C keywords (`struct`, `enum`, `union`, `typedef`, `void`, etc.)
- Duplicates

Ordering:
- Preserve first appearance order in the plan text
- If batching is needed later, batch in that deterministic order

Expected yield for the L0-010 test runner example:
- `TestRunner`
- `TestResult`
- `TestRegistry`
- `test_registry_t` if the plan uses typedef-style naming instead

## Binary Judgment

Use `run_binary_judgment()` for both binary passes.

### Pass A: Candidate Kind Judgment

Question:
- Is this identifier a custom C type (struct/enum/typedef/union) needed anywhere in this part?

System prompt:
```
You are a C type classifier. Given a task description and a candidate
identifier, determine whether it is a custom C type (struct, enum,
typedef, or union) that must be defined to complete this part.

Answer with exactly one word: "yes" or "no"
```

Task context:
- `part_plan.task_summary`
- concatenated step descriptions for the part

Per-item prompt:
```
Candidate: {name}
Is this a custom C type needed by the part?
```

### Pass B: Consumer Assignment Judgment

Question:
- Does function seed `{seed.name}` require type `{name}`?

System prompt:
```
You are a C interface dependency classifier. Given a function objective and a
candidate custom type, determine whether the function requires that type in its
interface or supporting domain model.

Answer with exactly one word: "yes" or "no"
```

Task context per seed:
```
Task: {part_plan.task_summary}
Function: {seed.name}
Source: {seed.file_path}
Header: {seed.header_path}
Objective: {seed.description}
```

Per-item prompt:
```
Candidate type: {name}
Does this function require the type?
```

R2 behavior:
- Omitted or unparseable binary responses are default-denied and logged
- `type_inputs` is built only from positive judgments

## Building `type_inputs` (Step 5)

For each confirmed type candidate:
- `consumers` = function seeds where Pass B returned `yes`
- `candidate_headers` = `{seed.header_path for seed in consumers}`

This preserves the current downstream contract used by `type_fields`, which
needs the consuming functions as context.

If a confirmed type ends up with zero consumers after Pass B:
- drop it
- log the drop explicitly

## Type Ownership Resolution (Step 6)

The current code picks the first candidate header, which is arbitrary. That
must be replaced.

Ownership rules:
1. If a type has exactly one candidate header, that header owns the type.
2. If a type has multiple candidate headers, run a binary ownership judgment per
   `(type_name, header_path)`:
   - "Should type `{type_name}` be declared in header `{header_path}`?"
3. If ownership judgment yields zero or multiple `yes` headers, raise a hard
   error. Do not silently choose the first header.

This keeps type ownership explicit and traceable instead of path-order driven.

## Include Resolution

Split include resolution into two separate channels.

### Header System Includes

Add a deterministic `_resolve_header_system_includes()` that runs after
`type_fields` and `signature` generation.

```python
def _resolve_header_system_includes(
    interface_types: list[InterfaceType],
    signatures: list[FunctionSignature],
    param_shapes: dict[str, list[dict[str, str]]],
) -> dict[str, set[str]]:
```

Rules:
- Scan field types, return types, and parameter types against `_TYPE_TO_HEADER`
- Populate header-level includes per generated header
- Merge these into `dependency_plan["system_includes"]`
- Do not use task-description string heuristics here

Example map:

```python
_TYPE_TO_HEADER = {
    "size_t": "stddef.h",
    "bool": "stdbool.h",
    "FILE": "stdio.h",
    "int8_t": "stdint.h",
    "int16_t": "stdint.h",
    "int32_t": "stdint.h",
    "int64_t": "stdint.h",
    "uint8_t": "stdint.h",
    "uint16_t": "stdint.h",
    "uint32_t": "stdint.h",
    "uint64_t": "stdint.h",
    "va_list": "stdarg.h",
    "time_t": "time.h",
    "clock_t": "time.h",
}
```

### Stub/Source System Includes

Keep stub/source includes separate from header includes.

Add a deterministic `_resolve_stub_system_includes()` that derives includes from
what the generated stub bodies actually emit, not from English descriptions.

```python
def _resolve_stub_system_includes(
    signatures: list[FunctionSignature],
) -> list[str]:
```

Initial rules:
- Add `stddef.h` if any generated stub returns `NULL`
- Add `stdbool.h` if any generated stub returns `false`
- Extend only when stub generation starts emitting new standard-library tokens

This matches the current implementation detail that stub generation may need
`NULL` or `false` even when the header prototypes do not.

Contract split:
- `dependency_plan["system_includes"]` = header includes
- `enum_result.includes` = stub/source includes only

## Interface Changes

`_run_type_need_stage` should change shape. Keeping `include_by_function` in the
return signature is misleading once includes are resolved later.

```python
def _run_type_need_stage(...) -> tuple[dict[str, dict], dict[str, object]]:
    # Returns: type_inputs, raw_type_need
```

`type_inputs` keeps the current downstream shape:
- `name`
- `consumers`
- `candidate_headers`
- `owner_header`

`raw_type_need` becomes a structured summary, not raw per-function LLM text.
Example:

```python
{
    "extracted_candidates": ["TestRunner", "TestResult"],
    "candidate_verdicts": {"TestRunner": True, "exit_code": False},
    "candidate_omitted": [],
    "consumer_verdicts": {
        "TestRunner::run_suite": True,
        "TestRunner::report_results": False,
    },
    "consumer_omitted": [],
    "ownership_verdicts": {
        "TestRunner::include/test_runner.h": True,
    },
    "ownership_omitted": [],
}
```

Rationale:
- `run_binary_judgment()` returns `verdict_map` and `omitted_keys`, not raw text
- if raw stage payloads stay in the scaffold result, they must be structured
  JSON-serializable summaries rather than pretending to be raw responses

This also implies a small typing cleanup:
- `raw_stage_responses` / `_assemble_scaffold_result()` should accept structured
  JSON-serializable stage payloads, not only `dict[str, str]`

## What Changes

1. `execute/decomposed_scaffold.py`
   - Rewrite `_run_type_need_stage` to use deterministic extraction + two binary passes
   - Add `_extract_type_candidates()`
   - Add `_resolve_type_owners()`
   - Add `_resolve_header_system_includes()`
   - Add `_resolve_stub_system_includes()`
   - Remove `include_by_function` from the type-need stage contract
   - Wire header includes into `_resolve_header_dependencies()`
   - Wire stub/source includes into `enum_result.includes`

2. `execute/parsers.py`
   - Remove `parse_type_need_response()`

3. `execute/prompts.py`
   - Remove `type_need` from scaffold prompt-building if this stage no longer uses
     `build_decomposed_scaffold_prompt()`
   - Keep binary prompt constants next to the helper or in a dedicated constant block,
     but do not treat them as scaffold-generation prompts

4. `_SCAFFOLD_STAGE_MAX_TOKENS`
   - Remove `type_need` entry

5. `execute/dataclasses.py` and scaffold raw-stage plumbing
   - Widen raw-stage payload typing if needed so structured summaries are valid

6. Tests
   - Replace `test_parse_type_need_*` with tests for `_extract_type_candidates()`
   - Add tests for candidate judgment and consumer assignment default-deny behavior
   - Add tests for ownership ambiguity failure
   - Add tests for header include resolution from type expressions
   - Add tests for stub/source include resolution from `NULL` / `false` returns
   - Update scaffold end-to-end mocks to use binary judgments instead of free-form text
