# Python Integration Plan

## Overview

Python becomes a second language target within the same project. The pipeline architecture is language-agnostic — retrieval, planning, patch application, validation, and the DB layer all work unchanged. What changes is language-specific plumbing at the edges: dependency resolution, scaffold generation, and stub detection.

This also enables using the agent on itself and on Python projects generally, accumulating training data from real use. The raw DB schema is identical regardless of target language.

Deployment scope for this plan: local machine only, packaged as a frozen executable, with no Python rollout to the air-gapped PC and no Phase 4 self-improvement workflows.


## 0. Deployment Constraints (Local EXE, No Phase 4)

- Python integration is for a local executable build on the dev machine, not for the air-gapped environment.
- Phase 4 commands and workflows (`cra train-plan`, `cra curate-data`, adapter training loops) are out of scope for this Python track.
- Runtime logging to raw DB remains enabled for audit/debug traceability, but is not consumed by an automated self-improvement loop.
- Python environment must be pinned for reproducibility in the frozen build (interpreter version plus dependency lock set).
- Every run should record an environment fingerprint (Python version, executable build version, dependency set hash) in raw DB metadata.


## 1. What Already Works (No Changes)

| Component | Why it works |
|---|---|
| Retrieval pipeline (scope, precision, assembly, budget, KB) | Operates on files/symbols/deps — language-agnostic |
| Python parser | Phase 1, tree-sitter-python, registered in `LANGUAGE_MAP` |
| Python dependency resolver | `_resolve_python_import()` handles absolute + relative imports |
| Patch system | Search/replace is language-agnostic |
| Validator | Runs arbitrary shell commands from `[testing]` config; already extracts pytest failure patterns |
| Decomposed planning | change_point_enum, part_grouping, dependency analysis — all language-agnostic prompts |
| DB architecture (raw/curated/session) | Nothing language-specific |
| Documentation pass | Already branches on `language_from_extension()` |
| KB retrieval + pattern selection | Language-agnostic binary judgments |


## 2. Dependency Resolution: Site-Packages Support

### Problem

`_resolve_python_absolute()` only checks `file_index` (intra-repo files). Third-party imports (`import requests`, `import pandas`) resolve to nothing. The scope stage can't follow dependency edges into libraries, leaving the context window missing critical API surface.

### Solution

Extend import resolution to fall back to installed packages when intra-repo resolution fails.

### 2.1 Site-packages indexing (`cra index --site-packages`)

- Walk `site-packages/` for installed packages
- Parse public API surface with tree-sitter-python:
  - Top-level `__init__.py` re-exports
  - Public modules (no leading `_`)
  - Type stubs (`.pyi` files) if available — prefer these over source
- Store in curated DB as synthetic files (`file_source='site_packages'`, path like `site-packages/{package}/{module}.py`)
- Selective by default: index only packages that appear in the repo's imports (scan repo first, then index only referenced packages)
- Flag `--all-packages` for full indexing
- Indexed site-packages files are retrieval-only context and must be marked non-editable by execute and patch stages

### 2.2 Import resolver extension

- `_resolve_python_absolute()` gains a second resolution pass:
  1. Try `file_index` (intra-repo) — existing behavior
  2. If no match, try `site_packages_index` (indexed third-party packages)
- `site_packages_index` built from curated DB at resolver init time
- No change to the `ResolvedDep` dataclass — target_path just points to the synthetic path

### 2.3 Volume management

Large packages (pandas: ~1,500 files, numpy: ~2,000 files) would overwhelm the curated DB and bloat retrieval. Mitigations:

- **Public API only**: Index `__init__.py` re-exports + one level of public submodules. Skip internals (`_internal/`, `_libs/`, etc.)
- **Stub preference**: `.pyi` stubs are smaller and contain exactly the API surface. typeshed + package-bundled stubs cover most popular libraries
- **Depth cap**: configurable max submodule depth (default 2). `pandas.DataFrame` is indexed; `pandas.core.internals.blocks` is not
- **Lazy indexing**: only index packages on first reference during a task run (alternative to upfront `cra index`)


## 3. OOP-Aware Retrieval

### Problem

Current scope expansion follows import edges. For Python, it also needs to follow inheritance chains, decorator definitions, and metaclass references. Editing `MyView` may require `GenericAPIView` three levels up plus `LoginRequiredMixin`.

### Solution

Extend scope stage expansion to follow OOP edges.

### 3.1 MRO expansion

When a class is added to scope candidates:
- Extract its base classes from the AST (already parsed by tree-sitter-python)
- Add base classes as candidates for the LLM judgment call
- Recurse up to a configurable depth (default 3 — matches typical framework inheritance depth)
- Stop at object / builtins

### 3.2 Decorator tracking

When a decorated function/class is in scope:
- If the decorator is a name resolvable in `file_index`, add the decorator's definition file as a candidate
- Especially important for framework decorators that transform behavior (`@app.route`, `@property`, `@cached_property`)

### 3.3 Budget impact

Python's OOP graph eats retrieval budget fast. One method refactor in a Django app can legitimately touch 15 files across the inheritance chain. The precision stage needs to be aggressive about detail levels to keep the context window clean.

This is also where the binary classifier earns its keep — every inheritance edge is another yes/no judgment call. More complex dependency graphs → more training data for the classifier.


## 4. Python Scaffold

### Design

Same principle as C scaffold: decompose generation into contract design (signatures + docstrings) then per-function implementation. The model gets a smaller, clearer task each time.

### 4.1 C scaffold recap (3 stages)

1. **Interface enum** — enumerate types + function signatures + file assignments
2. **Per-header generation** — one LLM call per .h file (declarations + docstrings)
3. **Deterministic stub generation** — .c files from parsed headers (zero LLM calls)

### 4.2 Python scaffold (2 stages)

1. **Interface enum** — enumerate classes + functions + signatures + type hints + file assignments
2. **Per-module generation** — one LLM call per .py file (complete stub file with imports, class defs, typed signatures, docstrings, `pass` bodies)

No stage 3 needed. C splits headers from source because the language forces it. Python has no declaration/implementation split — the module generation step produces the complete scaffold in one shot.

### 4.3 Interface enum prompt (Python variant)

Output schema:

```json
{
  "classes": [
    {
      "name": "TokenBucket",
      "bases": ["RateLimiter"],
      "file_path": "src/ratelimit/bucket.py",
      "methods": [
        {
          "name": "__init__",
          "params": "self, rate: float, capacity: int",
          "return_type": "None",
          "purpose": "Initialize bucket with fill rate and max capacity."
        },
        {
          "name": "consume",
          "params": "self, tokens: int = 1",
          "return_type": "bool",
          "purpose": "Attempt to consume tokens. Returns True if sufficient tokens available."
        }
      ]
    }
  ],
  "functions": [
    {
      "name": "create_limiter",
      "params": "config: dict",
      "return_type": "RateLimiter",
      "purpose": "Factory function for rate limiter instances.",
      "file_path": "src/ratelimit/factory.py"
    }
  ],
  "imports": ["collections.abc", "dataclasses", "typing"]
}
```

### 4.4 Module generation output (raw .py, one LLM call per file)

```python
"""Rate limiter using token bucket algorithm."""

from __future__ import annotations

from src.ratelimit.base import RateLimiter


class TokenBucket(RateLimiter):
    """Token bucket rate limiter with configurable rate and capacity."""

    def __init__(self, rate: float, capacity: int) -> None:
        """Initialize bucket with fill rate and max capacity.

        Args:
            rate: Tokens added per second.
            capacity: Maximum token count.
        """
        pass

    def consume(self, tokens: int = 1) -> bool:
        """Attempt to consume tokens. Returns True if sufficient tokens available."""
        pass
```

### 4.5 Validation

- `python -m py_compile <file>` instead of `gcc -fsyntax-only`
- Same compile-and-retry loop structure in the orchestrator
- Optionally `mypy --check-untyped-defs <file>` for type consistency (if mypy available)

### 4.6 Per-function implementation

Identical structure to C:
- Extract stubs: find `def` nodes with `pass`-only body via tree-sitter-python
- Implement one function at a time with the scaffold as context
- The model sees the full module (signatures + docstrings for everything) but only fills one function body

Stub detection: a function body containing only `pass` (or `raise NotImplementedError()`). Simpler than C's stub detection (single return statement heuristic).

### 4.7 Compiler error classifiers

C has three error classifiers: missing_include, signature_mismatch, missing_definition. Python equivalents:

| C classifier | Python equivalent | Trigger |
|---|---|---|
| `error_missing_include` | `error_missing_import` | `NameError`, `ImportError`, `ModuleNotFoundError` |
| `error_signature_mismatch` | `error_type_mismatch` | mypy type errors, `TypeError` on call |
| `error_missing_definition` | `error_missing_attribute` | `AttributeError`, undefined name |

These would be new binary classifier prompts following the same pattern.


## 5. Implementation Components

### 5.1 New / modified files

| File | Change |
|---|---|
| `execute/scaffold.py` | Add `is_python_part()`. Refactor to `get_part_language()` returning `"c"`, `"python"`, or `None` |
| `execute/decomposed_scaffold.py` | Add `decomposed_scaffold_python()` (2-stage variant) |
| `execute/prompts.py` | Add `interface_enum_python`, `module_gen`, `function_implement_python` system prompts |
| `execute/scaffold.py` | Add `validate_python_scaffold()` (`py_compile`), `extract_python_stubs()` |
| `extractors/dependencies.py` | Extend `_resolve_python_absolute()` with site-packages fallback |
| `orchestrator/runner.py` | Branch scaffold pass on `get_part_language()` |
| `retrieval/scope.py` | Add MRO expansion + decorator tracking |
| `commands/index.py` | Add `--site-packages` flag |
| `execute/compiler_error_classifier.py` | Add Python error classifier prompts |

### 5.2 Dataclass changes

`InterfaceEnumeration` currently has `types` (C structs/enums), `functions`, and `includes`. For Python:

Option A: Extend with `classes` field (list of class specs with methods). Keep `functions` for module-level functions. `includes` becomes `imports`.

Option B: Separate `InterfaceEnumerationPython` dataclass.

**Recommendation**: Option A. The dataclass gains a `classes` field and an `imports` field. C uses `types` + `functions` + `includes`; Python uses `classes` + `functions` + `imports`. The unused fields stay empty. `ScaffoldResult` is unchanged — `source_files` lists the .py files (no `header_files`).

### 5.3 Config additions

```toml
[deployment]
profile = "local_python_exe"
enable_phase4_modes = false

[scaffold]
enabled = true
# C settings (existing)
compiler = "gcc"
compiler_flags = "-c -fsyntax-only -Wall"
# Python settings (new)
python_validator = "py_compile"        # or "mypy"
python_validator_flags = ""
```


## 6. Work Order

Ordered by dependency and value:

### Phase A: Core Python support (scaffold + validation)

1. `get_part_language()` refactor - replace `is_c_part()` with language detection
2. Python interface_enum prompt + dataclass extension
3. Python module_gen prompt
4. `decomposed_scaffold_python()` - 2-stage scaffold
5. `validate_python_scaffold()` - py_compile validation
6. `extract_python_stubs()` - stub detection via tree-sitter-python
7. `function_implement_python` prompt
8. Orchestrator branch - route to C or Python scaffold based on language
9. Python error classifiers (missing_import, type_mismatch, missing_attribute)
10. Enforce non-editable guard for `file_source='site_packages'` paths in execute and patch pipeline

### Phase B: Dependency resolution

11. Site-packages scanner (public API surface extraction)
12. `cra index --site-packages` CLI integration
13. Import resolver site-packages fallback
14. Record environment fingerprint during indexing and task runs

### Phase C: OOP-aware retrieval

15. MRO expansion in scope stage
16. Decorator tracking in scope stage
17. Budget tuning for deeper dependency graphs

### Phase D: Validation

18. Test on this repo (`clean-room-agent`) - `cra plan` on a real Python task
19. Test on a third-party Python project
20. Compare retrieval quality with/without site-packages indexing
21. Validate frozen EXE run path on the local machine (index, plan, solve, validation)
22. Verify Phase 4 commands are disabled or hidden under `local_python_exe` profile

## 7. Training Data Implications

Every Python session generates:
- **Binary judgments** from KB retrieval, scope expansion, MRO traversal, decorator relevance - high volume due to deeper dependency graphs
- **Scaffold contracts** - interface_enum + module_gen pairs linked to eventual implementation quality
- **Error classification** - Python error classifier calls with ground truth from retry outcomes

The deeper dependency graphs in Python OOP codebases mean significantly more binary judgment calls per task compared to C.

All telemetry uses the same raw DB schema regardless of language. The `retrieval_llm_calls` table captures full prompt + response for every call. Task outcomes (validation pass/fail) provide debug and audit traceability for local execution. For this track, these logs are not fed into an automated Phase 4 training pipeline.
