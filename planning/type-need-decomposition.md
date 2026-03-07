# Type Need Decomposition

## Problem

The `type_need` scaffold stage asks a 2B model to free-form generate a list of
custom C types needed per function. This triggers repetition loops (B9) and
concept/type confusion (`exit_code` listed as a custom type). The model knows
the answer but can't reliably generate structured output.

## Current Flow

```
For each function seed:
    LLM(reasoning): "What custom types does this function need?"
    → free-form output (was JSON, now flat list)
    → parse, dedup, filter primitives
```

One LLM call per function, reasoning model, free-form generation.

## Proposed Flow

```
1. Extract PascalCase candidates deterministically from plan text
2. Filter out function names, C primitives, C keywords
3. Binary judgment per candidate (classifier model, 0.8B):
     "Is {name} a custom C type (struct/enum/typedef/union)
      that must be defined for this task? yes/no"
4. Build type_inputs from confirmed candidates
5. Derive system includes deterministically after type_fields stage
```

Zero free-form generation. The model only answers yes/no.

## Candidate Extraction (Step 1)

Sources to scan for PascalCase identifiers:
- `part_plan.task_summary`
- `step.description` for each step in the plan
- `seed.description` for each function seed
- `seed.name` (to exclude, not include)

PascalCase regex: `[A-Z][a-zA-Z0-9_]*[a-z][a-zA-Z0-9_]*` — starts uppercase,
contains at least one lowercase (excludes `ALL_CAPS` constants and single-letter
identifiers).

Filter out:
- Function seed names (these are functions, not types)
- `_C_PRIMITIVE_TYPES` (int, char, size_t, etc.)
- C keywords (struct, enum, void, etc.)

Expected yield for L0-010 test runner: `TestRunner`, `TestResult`, `TestRegistry`
fall out of the plan text naturally.

## Binary Judgment (Step 3)

Uses `run_binary_judgment()` which already:
- Routes to classifier model (0.8B)
- Handles batch execution
- Returns bool per candidate

System prompt:
```
You are a C type classifier. Given a task description and a candidate
identifier, determine whether it is a custom C type (struct, enum,
typedef, or union) that must be defined to complete the task.

Answer with exactly one word: "yes" or "no"
```

User prompt per candidate:
```
Task: {part_plan.task_summary}
Candidate: {name}
Is this a custom type that must be defined?
```

## System Includes (Step 5)

After the type_fields stage produces field types and the signature stage
produces function signatures, system includes can be derived deterministically:

```python
_TYPE_TO_HEADER = {
    "size_t": "stddef.h",
    "bool": "stdbool.h",
    "FILE": "stdio.h",
    "int8_t": "stdint.h", "int16_t": "stdint.h", ...
    "uint8_t": "stdint.h", "uint16_t": "stdint.h", ...
    "NULL": "stddef.h",
    "va_list": "stdarg.h",
    "time_t": "time.h",
    "clock_t": "time.h",
}
```

Scan all field types + parameter types + return types against this map.
Add `stdio.h` if any function has printf/fprintf in its description.
Add `stdlib.h` if any function has malloc/free/exit in its description.

This eliminates the per-function includes LLM call entirely.

## Interface Changes

`_run_type_need_stage` keeps its return signature:
```python
def _run_type_need_stage(...) -> tuple[dict[str, dict], dict[str, set[str]], dict[str, str]]:
    # Returns: type_inputs, include_by_function, raw_by_function
```

- `type_inputs`: same shape, built from confirmed candidates
- `include_by_function`: empty dicts per function (populated later after type_fields)
- `raw_by_function`: binary judgment raw responses instead of LLM generation

Downstream stages (type_fields, type_validity, signatures) are unchanged.

## System Include Resolution

Add a new `_resolve_system_includes()` called after `_run_signature_stage()`:

```python
def _resolve_system_includes(
    interface_types: list[InterfaceType],
    signatures: list[FunctionSignature],
    seeds: list[FunctionSeed],
) -> dict[str, set[str]]:
```

This replaces `include_by_function` from type_need. Wire it into
`_resolve_header_dependencies()` and the final `enum_result.includes`.

## What Changes

1. `execute/decomposed_scaffold.py`:
   - `_run_type_need_stage` → deterministic extraction + `run_binary_judgment()`
   - New `_extract_type_candidates()` helper
   - New `_resolve_system_includes()` helper
   - Move includes resolution after signature stage

2. `execute/parsers.py`:
   - `parse_type_need_response()` can be removed (no more free-form parsing)

3. `execute/prompts.py`:
   - Replace `type_need` system prompt with binary classifier prompt
   - Remove from `_SCAFFOLD_PASS_TYPES` (no longer uses scaffold prompt builder)

4. `_SCAFFOLD_STAGE_MAX_TOKENS`:
   - Remove `type_need` entry (binary judgment has its own cap)

5. Tests:
   - Update `test_parse_type_need_*` → test `_extract_type_candidates()`
   - Update scaffold end-to-end mocks
