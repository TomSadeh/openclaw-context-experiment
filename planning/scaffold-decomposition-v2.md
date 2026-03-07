# Plan: Scaffold Decomposition v2.2 - Maximum Micro-Staging for C (Hard Cutover)

## Decision

Implement v2.2 directly.

- No fallback to old monolithic C scaffold.
- Python scaffold path remains unchanged.
- If v2.2 still fails reliability targets, scale model size.

## Why v2.2 First

The current failure mode is decision overload. v2.2 minimizes per-call cognitive load by splitting each semantic step into the smallest stable units and adding validator gates.

## Non-Negotiables

1. C path is hard cutover.
2. Missing/ambiguous plan seeds are hard errors.
3. Deterministic assembly stays authoritative.
4. No silent repair via hidden heuristics.

## v2.2 Pipeline

### Stage 0: Plan Contract Validation (deterministic)

Fail-fast unless:
- each relevant step has `target_files`
- each relevant step has `target_symbols`
- all target files are C-family (`.c`, `.h`)
- each function symbol maps to exactly one source file

### Stage 1: File Layout Extraction (deterministic)

Build `{source_file -> FunctionSeed[]}` and derive header ownership.

### Stage 2A: Per-Function Type Need Discovery (LLM, `F` calls)

For each function:
- infer required domain types (name + kind only)
- infer required system include hints

Output schema:
```json
{
  "needed_types": [{"name": "TestRegistry", "kind": "struct"}],
  "system_includes": ["stdio.h"]
}
```

### Stage 2B: Per-Type Field Synthesis (LLM, `T` calls)

For each consolidated type:
- generate fields only

Output schema:
```json
{
  "name": "TestRegistry",
  "kind": "struct",
  "fields": [{"name": "count", "type": "int"}]
}
```

### Stage 2C: Per-Type Validity Check (LLM binary, `T` calls)

Binary validator per type:
- “Does this type definition satisfy all consuming function requirements?”

Invalid => hard fail (or regenerate only that type in future iteration).

### Stage 3A: Return Type Selection (LLM, `F` calls)

Per function:
```json
{"return_type": "int"}
```

### Stage 3B1: Parameter Shape Selection (LLM, `F` calls)

Per function, decide argument set semantically:
```json
{
  "params": [
    {"name": "registry", "type": "TestRegistry *"}
  ]
}
```

### Stage 3B2: Parameter String Rendering (LLM or deterministic, `F` calls)

Render final C params string from 3B1:
```json
{"params": "TestRegistry *registry"}
```

### Stage 3C: Signature Validity Check (LLM binary, `F` calls)

Binary validator per function:
- “Is this signature consistent with function intent and available types?”

Invalid => hard fail (or regenerate only that function signature in future iteration).

### Stage 4: Deterministic Consistency Gate

Reject before header assembly on:
- unknown types in signatures
- duplicate type ownership across headers
- file ownership drift from stage 1
- invalid C identifiers
- unresolved include references

### Stage 5: Cross-Header Dependency Resolution (deterministic)

- include local header when full type definition is needed
- use forward declarations for pointer-only cross-header references
- detect cycles; fail if unresolved

### Stage 6: Deterministic Header Assembly

- include guards from path
- sorted system includes
- sorted local includes
- stable topological type ordering
- stable declaration ordering

### Stage 7: Deterministic Stub Generation (existing)

No change.

### Stage 8: Compile Check (existing)

No change.

### Stage 9: Optional Micro-Repair

Error-class-specific repair calls only (no full regeneration).

## Strict Contracts

All LLM outputs must be strict JSON:
- reject markdown/code fences
- reject missing keys / wrong types
- reject invalid `kind` enums
- reject invalid identifier names
- return field-path-specific parse errors

## Call Count

Let:
- `F` = number of functions
- `T` = number of synthesized types

v2.2 base calls:
- 2A: `F`
- 2B: `T`
- 2C: `T`
- 3A: `F`
- 3B1: `F`
- 3B2: `F`
- 3C: `F`

Total: `5F + 2T`

### Examples

| Case | F | T | Total Calls (`5F + 2T`) |
|---|---:|---:|---:|
| L0-010 style | 4 | 2 | 24 |
| Medium task | 8 | 5 | 50 |

## Model-Scaling Trigger (Explicit)

If after v2.2 implementation:
- scaffold compile success on benchmark set is below target for 2 consecutive runs, or
- structural drift (wrong file ownership/signature invalidity) remains above threshold,

then scale up model size and keep the same v2.2 pipeline.

## Data Model Changes

### Add
- `FunctionSeed`
- `TypeField`
- `FunctionSignature`

### Extend
- `InterfaceType.fields: list[TypeField]`

## Files to Modify

| File | Change |
|---|---|
| `execute/dataclasses.py` | add/extend structures |
| `execute/decomposed_scaffold.py` | implement v2.2 C micro-staged flow; remove old monolithic C path |
| `execute/prompts.py` | add prompts for 2A/2B/2C/3A/3B1/3B2/3C |
| `execute/parsers.py` | add strict parsers/validators for all new contracts |
| `tests/execute/test_decomposed_scaffold.py` | add stage and integration tests |
| `tests/execute/test_parsers.py` | strict schema tests |
| `tests/execute/test_prompts.py` | prompt registration/completeness checks |

## Acceptance Criteria

1. Multi-file plan stays multi-file through scaffold.
2. No raw header text generation by LLM in C path.
3. Missing `target_files`/`target_symbols` fails before first LLM call.
4. Repeated runs are deterministic at header text level.
5. L0-010 compiles with planned file split.
6. Validator stages catch malformed type/signature outputs before assembly.
