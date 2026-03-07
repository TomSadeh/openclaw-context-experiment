# Scaffold v2.2 Fix Plan

Audit findings from the first wet benchmark after v2.2 was implemented.
Seven issues (P1–P7), ordered by implementation dependency.

---

## P5. Remove `func_params_render` LLM call (3B2)

**Problem:** Asks the model to render `[{name, type}]` as a C parameter string.
This is a deterministic one-liner: `", ".join(f"{p['type']} {p['name']}" for p in shape)`
or `"void"` if empty. Wasted LLM call.

**Fix:**
- Delete `func_params_render` prompt from `SYSTEM_PROMPTS` in `prompts.py`
- Delete `parse_func_params_response` from `parsers.py`
- In `_run_signature_stage()`: replace the 3B2 LLM call with a deterministic
  render function `_render_params(shape) -> str`
- Delete `func_params_render` from the `_DECOMPOSED_SCAFFOLD_PASS_TYPES` set
- Update tests

**Risk:** None. Pure simplification.

---

## P1. Remove `kind` from type_need (2A) output

**Problem:** 2A asks for `{name, kind}` per type. 2B independently determines
`{name, kind, fields}`. The `kind` from 2A creates aggregation conflicts when
two functions label the same type differently. 2B doesn't need 2A's `kind` —
it determines `kind` on its own from function context.

**Fix:**
- Change `type_need` prompt to output `needed_types: [{name: string}]` (drop `kind`)
- Update `parse_type_need_response()`: remove `kind` validation from items
- In `_run_type_need_stage()`: `type_inputs` records only `name`, `consumers`,
  `candidate_headers`. No `kind` field. Remove the entire conflict check block
  (lines 401–410)
- In `_run_type_fields_stage()`: don't send `kind` in `prior_output` to 2B.
  2B already determines kind independently — just send `{name, owner_header,
  consuming_functions}`
- Remove lines 478–482 (kind mismatch validation between 2A and 2B) — 2B is
  authoritative, there's nothing to validate against
- Remove `_ALLOWED_TYPE_KINDS` from `parsers.py` if no longer used
- Update tests

**Risk:** Low. 2B already determines kind. We're removing a redundant input
that was causing crashes.

---

## P4. Fix `_render_type_definition` for typedef

**Problem:** When `kind == "typedef"`, the renderer does
`typedef <fields[0].type> <name>` — treating it as a simple type alias.
But the most common C pattern is `typedef struct { fields } Name;` which
is what the model usually means by "typedef". The current code can't render
a typedef wrapping a struct with multiple fields.

**Fix:** Since P1 removes `kind` from 2A, 2B now determines kind independently.
The rendering logic in `_render_type_definition` should handle:

- `kind == "struct"` or `kind == "union"`: render as `typedef struct Name { fields } Name;`
  (already works, this IS the current behavior for struct/union — line 981)
- `kind == "enum"`: render as `typedef enum Name { values } Name;` (already works)
- `kind == "typedef"`: this should mean a simple type alias (e.g. `typedef int Count;`).
  Keep current behavior but add a clearer prompt to 2B explaining when to use
  `typedef` vs `struct`. If the model means a struct with fields, it should say
  `struct`, not `typedef`. The `typedef` wrapper in the rendering is automatic.

This is actually already correct in the rendering code (structs render as
`typedef struct Name { ... } Name;`). The problem was that 2A was labeling
structs as `typedef`, and then 2B was forced to agree. With P1 fixed (2A
doesn't report kind), 2B will correctly choose `struct` when it sees multiple
fields needed.

**Fix in 2B prompt:** Clarify that `kind: "struct"` means a struct with named
fields (rendered as `typedef struct`), and `kind: "typedef"` means a simple
alias over an existing type (e.g. `typedef unsigned long size_t`). The model
needs to understand our rendering convention.

**Risk:** Low. The rendering code is correct — the issue was upstream labeling.

---

## P2. Replace crash-on-"no" with retry for validity stages (2C, 3C)

**Problem:** Type validity (2C) and signature validity (3C) are yes/no checks.
If the model says "no", the pipeline crashes. A 2B model may say "no" to its
own output (self-doubt). No retry, no diagnostic.

**Fix:**
- On "no" from 2C: log a warning, re-run 2B (type_fields) for that type with
  the validity failure as context, then re-check 2C. Max 1 retry.
- On "no" from 3C: log a warning, re-run 3A+3B1 for that function with the
  validity failure as context, then re-check 3C. Max 1 retry.
- After retry exhaustion: crash with the existing ValueError (fail-fast
  preserved, but with one chance to self-correct)

**Risk:** Low. Adds one retry loop. The validity stages are cheap (yes/no).

---

## P3. Replace `_extract_unknown_custom_types` heuristic

**Problem:** Uses PascalCase detection + hardcoded `_C_KEYWORDS` set to identify
"unknown custom types" in type expressions. Will false-positive on libc types
like `DIR`, `jmp_buf`, and any type the model uses that isn't in the hardcoded
set. Will false-negative on snake_case custom types.

**Fix:** The consistency gate should only check that type references in
signatures/fields resolve to types in `known_types` (the set produced by 2B)
OR are standard C primitives/qualifiers. Replace the heuristic with:
- Extract all tokens from type expressions
- Subtract `_C_KEYWORDS` (primitives, qualifiers, standard types)
- Subtract `known_types` (project types from 2B)
- Subtract tokens ending in `_t` (POSIX convention)
- Any remaining tokens that appear in `known_types` after case-insensitive
  match are likely typos → warn
- Any remaining tokens: **warn, don't crash**. The compile check (B6) will
  catch real type errors. The consistency gate should catch obvious problems,
  not be a gatekeeper that blocks the pipeline on false positives.

**Risk:** Medium. Relaxing validation. But B6 (compile+link) is the real
backstop now.

---

## P6. Remove duplicate consistency gate call

**Problem:** `_run_consistency_gate()` is called twice — once before and once
after `_resolve_header_dependencies()`. The second call re-checks everything
the first already verified.

**Fix:** Remove the first call (line 143–148). Keep only the second call
(line 157–163) which includes the `dependency_plan` parameter.

**Risk:** None. The second call is a strict superset.

---

## P7. Clean up `_assemble_scaffold_result` raw response

**Problem:** v2.2 path stores `raw_stage_responses` under both `stage_raw` AND
`interface_enum_raw` (duplicate), and emits an empty `header_gen_raw: {}`.
These are vestiges of the v1 format.

**Fix:** v2.2 branch should emit only:
```python
{
    "decomposed": True,
    "language": "c",
    "pipeline": "v2.2",
    "interface_enum": enum_result.to_dict(),
    "stage_raw": raw_stage_responses,
    "header_count": len(header_files),
    "source_count": len(source_files),
}
```

Remove `interface_enum_raw` and `header_gen_raw` from the v2.2 branch.

**Risk:** Low. Only affects raw logging format. No downstream consumers of
these keys in the v2.2 path.

---

## Implementation Order

1. ~~**P5** (remove func_params_render) — standalone, no dependencies~~ ✓ DONE
2. ~~**P1** (remove kind from 2A) — standalone, biggest impact~~ ✓ DONE
3. ~~**P4** (fix typedef rendering) — depends on P1~~ ✓ DONE (rendering code was already correct; P1 fixes upstream labeling)
4. ~~**P6** (remove duplicate gate) — standalone, trivial~~ ✓ DONE
5. ~~**P7** (clean up raw response) — standalone, trivial~~ ✓ DONE (v2.2 branch clean)
6. ~~**P2** (retry on validity "no") — after P1/P4 settle the type flow~~ ✓ DONE
7. ~~**P3** (relax unknown type heuristic) — after P2, least urgent since B6 backstops~~ ✓ DONE

All P1-P7 complete.

---

## B9. Per-Stage Output Caps (post-P7 finding)

**Problem:** Scaffold micro-stages (type_need, type_fields, etc.) inherit the global
`max_tokens=4096` output budget. A 2B model hitting a token generation cliff fills
the entire budget with repetitive content (e.g. hundreds of `{"name": "int"}`),
truncating mid-JSON and causing parse failures.

**Fix:** ✓ DONE — Added `max_tokens` override parameter to `LLMClient.complete()`,
`LoggedLLMClient.complete()`, and `EnvironmentLLMClient.complete()`. Per-stage caps
defined in `_SCAFFOLD_STAGE_MAX_TOKENS` dict in `decomposed_scaffold.py`:
- type_need: 512
- type_fields: 512
- type_validity: 128
- func_return: 128
- func_params_shape: 256
- func_sig_validity: 128

Defense-in-depth: `parse_type_need_response()` now deduplicates types by name and
filters C primitive types (int, char, void, etc.) that should never appear as
"needed custom types".
