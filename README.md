# Clean Room Agent

**Status**: Phase 3 MVP implemented (`run` end-to-end workflow + retrieval pipeline + audits).

Core thesis: model quality matters, but context curation is the primary bottleneck for coding-agent performance.

## Quickstart

1. Use Python 3.11+.
2. Install:
   - `pip install -e .[dev]`
3. Initialize project config:
   - `python -m clean_room_agent init .`
4. Index repo:
   - `python -m clean_room_agent index .`
5. (Optional) Index dependencies and C reference KB:
   - `python -m clean_room_agent index-libraries .`
   - `python -m clean_room_agent index-kb .`
6. Run the end-to-end workflow:
   - `python -m clean_room_agent run "your task" --repo .`
7. Optional manual stages:
   - `python -m clean_room_agent plan "your task" --repo .`
   - `python -m clean_room_agent solve "your task" --repo .`

## Current CLI Commands

- `init`
- `index`
- `index-libraries`
- `index-kb`
- `enrich`
- `retrieve`
- `plan`
- `solve`
- `run`
- `report`
- `review`
- `audit`

## Runtime Contract (Current)

- All model configuration is in `.clean_room/config.toml` (`[models]` required for LLM-backed commands).
- `retrieve` requires stages and budget, resolved as:
  - CLI -> config -> hard error.
- `plan` resolves stages and budget from config by default.
- `solve` requires `[models]` and `[testing]` config.
- `run` requires `[models]`, `[testing]`, and `[report]` config.
- `run` enforces workflow artifacts:
  - code outcome
  - working document (`working_doc.md`)
  - report paper (`paper.md`, with deterministic fallback paper when synthesis fails)
- `enrich` requires indexed curated DB (`cra index` first).

## Testing Notes

- Default generated test command is:
  - `pytest tests/ --basetemp .pytest_tmp`
- This avoids temp-directory permission issues in restricted environments.
- Full suite:
  - `pytest -q --basetemp .pytest_tmp`

## Architecture Summary

- Three DBs: `raw.sqlite` (append-only logs), `curated.sqlite` (retrieval signals), session DB per task.
- Multi-stage retrieval pipeline: deterministic pre-filtering plus LLM judgment per stage.
- Terminal execute stage handles plan/implementation/report/review generation.
- Traceability is load-bearing: all key decisions and LLM calls are logged.

## Repository Guide

- `src/clean_room_agent/`: runtime implementation
- `tests/`: automated tests
- `planning/`: implementation contracts and phase plans
- `protocols/`: audits and design records
- `research/`, `references/`, `infrastructure/`: supporting materials
