# Handoff: Model-Generated Principle Violations

**Date:** 2026-02-28
**Context:** Audit Pass 4 of the Clean Room Agent codebase
**Problem:** The model (Claude) reliably detects transparency and fail-fast
violations when auditing, but reliably reintroduces them when generating code
or plans. This document is for a human or a future session that needs to
understand the problem before attempting fixes.

---

## What Happened

Over 4 audit passes and ~180 fixes (T1-T86, A1-A17, WU1-WU8, S1-S8, C1-H4,
M1-M10, L1-L9, T2-1 through T2-15), the same classes of violation keep
recurring. Audit Pass 4 found 15 new findings (4 P0, 5 P1, 6 P2). Of those:

- **4 were introduced by a previous fix.** The fix itself contained the violation.
- **4 were marked "fixed" but incomplete.** The fix addressed some instances
  and missed others in the same codebase.
- **7 were original code that slipped through every pass.**

When asked to write plans to fix these 15 findings, the plans themselves
contained the same violations:

- Plan 2 said `str(key)[:100]` truncation was "fine for now" — in a plan
  about removing truncation.
- Plan 4 proposed `extract_first_errors(max_errors=5)` — a cap on error
  output — in a plan about removing caps on error output.
- Plan 3 proposed logging dropped candidates at DEBUG level — hiding audit
  data behind a log level — in a plan about making audit data visible.

## Root Cause

The model's training distribution contains overwhelming amounts of "defensive
programming" and "pragmatic engineering" patterns:

- Cap unbounded data with reasonable limits
- Provide sensible defaults for missing values
- Degrade gracefully instead of crashing
- Use log levels to manage verbosity

These are genuinely good practices in most codebases. They are violations of
this project's architecture, where:

- Truncation violates Rule 1 (fix decisions, not content)
- Defaults violate fail-fast (the crash is the signal)
- Graceful degradation hides broken transparency chains
- Log levels create invisible audit gaps

The model can identify these as violations during review. It cannot stop
generating them during code/plan production. The identification and generation
use different cognitive paths — the review path checks against stated principles,
the generation path draws from trained patterns. The trained patterns win during
generation.

This is not a prompting problem. The CLAUDE.md file explicitly says "no
fallbacks," "no hardcoded defaults," "catch → add context → re-raise." The
model reads these, agrees with them, cites them in audit findings, and then
violates them in the next function it writes. The anti-pattern note in MEMORY.md
("re-read before every session") exists because this has happened repeatedly.

## What Works

**The linter works.** Rules T-A through T-F are deterministic AST checks that
catch structural violations. They don't generate code, so they can't introduce
violations. They run as pytest tests, so they gate every change. Two new rules
(T-E, T-F) were added in this session and correctly detect all 17 instances of
the two most common violation patterns.

**Auditing works.** The model reliably finds violations when reading code. All
4 audit passes found real problems. The detection is accurate — the false
positive rate is low.

**What doesn't work is the fix step.** The model generates fixes that contain
the same violation class, marks things as fixed without verifying the fix
against the principle, and writes new code during fix sessions that contains
fresh violations.

## State of the Codebase

### Linter Rules (all in `tests/test_transparency.py`)

| Rule | What it catches | Status |
|------|----------------|--------|
| T-A | Discarded `run_binary_judgment()` omissions | Passing (5 allowlisted) |
| T-B | Silent cascade drops after binary judgment | Passing (0 violations) |
| T-C | Bare `.flush()` calls (LLM records discarded) | Passing (0 violations) |
| T-D | Curated DB UPDATE without audit trail | Passing (4 allowlisted) |
| T-E | `.get(key, False)` on verdict maps | **FAILING — 13 violations** |
| T-F | `%.Ns` format string truncation | **FAILING — 4 violations** |

### Open Audit Findings (all in `TODO.md`, "Audit Pass 4" section)

**P0 — Architectural:**
- A1: Silent "unknown" task type propagates through pipeline
- A2: `budget_truncate()` violates Rule 1
- A3: Routing discards omitted-stage information, returns empty reasoning
- A4: Audit runner returns 1.0 (perfect) for zero LLM calls

**P1 — Audit trail gaps:**
- B1: `_strip_code_fences()` modifies LLM output without logging
- B2: Enrichment JSON parsing strips fences between logging and parsing
- B3: Binary judgment parse failures truncated to 200 chars (caused by T2-12)
- B4: Scope stage caps drop candidates with no audit record
- B5: Validation result `failing_tests=None` is ambiguous

**P2 — Silent defaults:**
- C1-C2: `.get(key, False)` patterns missed by M2 (caught by T-E linter)
- C3-C4: Router config derivations not logged
- C5: Environment config returns silent default
- C6: Ollama token fields silently None

### Plans (in `planning/audit-fixes/`)

Four plans exist. **All four contain violations of the principles they're
supposed to enforce.** They should be treated as rough problem descriptions,
not as implementation specifications. A human must review each plan and remove
the defensive patterns before the fixes are implemented.

Specific violations in the plans:

- **Plan 1** (verdict map fixes): Probably clean — mechanical replacements.
  Check the note about line 364 which suggests "add an assertion" — verify
  it's a real assertion, not a soft check.

- **Plan 2** (truncation + routing): Says `str(key)[:100]` is "fine for now."
  It is not fine — it's the same truncation pattern. The routing reasoning
  builder may be acceptable but review the string construction for hidden
  information loss.

- **Plan 3** (fail-fast + audit trail):
  - A4 fix proposes returning `0.0` instead of `1.0`. This is still a
    made-up number for "no data." Consider whether the function should raise
    instead. Or whether the score type should be `float | None` where None
    means "not enough data to compute."
  - B4 fix proposes DEBUG level for dropped candidate details. This hides
    audit data behind a log level. All audit-relevant data should be at the
    same level, or written to the raw DB, not hidden at DEBUG.
  - B5 fix adds `tests_executed: bool = False` — a default value on a
    parameter that distinguishes two states. The default silently picks one
    state. Should this be a required parameter with no default?

- **Plan 4** (budget_truncate): Proposes `extract_first_errors(max_errors=5)`.
  This caps error output — the same violation. The "cap at the source"
  idea is directionally correct (pre-filter structurally rather than slice
  bytes), but the proposed implementation reintroduces the cap. A structural
  pre-filter should extract by relevance (first error + its context), not
  by count.

## Recommendation

1. **A human reviews and corrects each plan** before implementation. The model
   cannot reliably do this step.

2. **Expand the linter** with rules for any new violation patterns discovered
   during review. The model is reliable at writing detection rules.

3. **After human-reviewed plans are finalized**, the model can implement them
   under linter enforcement. The linter catches violations at test time,
   preventing them from landing.

4. **Every fix commit must pass the full linter suite** (`pytest
   tests/test_transparency.py`). No exceptions, no "we'll fix the linter
   later."

5. **Do not trust "FIXED" labels** from previous passes without verifying
   the fix against the principle. The TODO.md annotations added in this
   session (marking T2-2, T2-10, T2-12, H1-H3, M2 as incomplete) are a
   start, but every "FIXED" item from prior passes is suspect.

## Files Referenced

- `TODO.md` — Audit Pass 4 findings, annotated prior findings
- `tests/test_transparency.py` — Linter rules T-A through T-F
- `planning/audit-fixes/plan-1-*.md` through `plan-4-*.md` — Contaminated plans
- `.claude/projects/.../memory/MEMORY.md` — Anti-pattern note (line ~170)
- `.claude/projects/.../memory/fix_history.md` — Full fix history
