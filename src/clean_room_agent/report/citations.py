"""Deterministic citation parsing and validation for report/review workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


ALLOWED_RAW_CITATION_TABLES: tuple[str, ...] = (
    "task_runs",
    "run_attempts",
    "validation_results",
    "retrieval_llm_calls",
    "retrieval_decisions",
    "orchestrator_runs",
    "orchestrator_passes",
    "audit_events",
    "context_packages",
)

REQUIRED_REPORT_HEADINGS: tuple[str, ...] = (
    "Abstract",
    "Problem Statement",
    "Methodology",
    "Results",
    "Appendix",
)

MANDATORY_CITATION_SECTIONS: tuple[str, ...] = (
    "Problem Statement",
    "Methodology",
    "Results",
)


class CitationParseError(ValueError):
    """Citation token does not conform to the canonical grammar."""


class CitationResolutionError(ValueError):
    """Citation resolved to a missing row in raw DB."""


class CitationScopeError(ValueError):
    """Citation resolved to a row outside the target task scope."""


class CitationCoverageError(ValueError):
    """A mandatory report section has no citations."""


class ReportStructureError(ValueError):
    """Report is missing required heading structure."""


class CitationMaterializationMismatchError(ValueError):
    """Inline citations and stored citation materialization disagree."""


class CitationResolver(Protocol):
    """Minimal resolver contract for deterministic citation validation."""

    def row_exists(self, table: str, row_id: int) -> bool:
        """Return True when the cited row exists."""

    def row_scopes_to_task(self, table: str, row_id: int, target_task_id: str) -> bool:
        """Return True when row belongs to target task or target sub-task scope."""


@dataclass(frozen=True)
class CitationRef:
    """Canonical parsed citation token with source location."""

    table: str
    start_id: int
    end_id: int
    line: int
    col: int
    offset: int
    raw: str

    def __post_init__(self):
        if self.start_id <= 0 or self.end_id <= 0:
            raise ValueError("Citation IDs must be > 0")
        if self.start_id > self.end_id:
            raise ValueError("Citation range must be ascending")

    @property
    def is_range(self) -> bool:
        return self.start_id != self.end_id

    def ids(self) -> list[int]:
        return list(range(self.start_id, self.end_id + 1))

    def to_dict(self) -> dict:
        """Materialized JSON-friendly representation."""
        return {
            "table": self.table,
            "ids": self.ids(),
            "line": self.line,
            "col": self.col,
        }


def parse_citations(text: str) -> list[CitationRef]:
    """Parse all canonical citation tokens from markdown text.

    Any malformed token starting with ``[@`` raises ``CitationParseError``.
    """
    refs: list[CitationRef] = []
    i = 0
    line = 1
    col = 1
    n = len(text)

    while i < n:
        ch = text[i]
        if ch == "[" and i + 1 < n and text[i + 1] == "@":
            ref, consumed = _parse_one_citation(text, i, line, col)
            refs.append(ref)
            i += consumed
            col += consumed
            continue

        if ch == "\n":
            line += 1
            col = 1
            i += 1
            continue

        i += 1
        col += 1

    return refs


def validate_report_structure(text: str) -> dict[str, tuple[int, int]]:
    """Validate mandatory heading contract and return section byte ranges."""
    headings = _scan_top_level_headings(text)
    required_positions: dict[str, int] = {}

    for required in REQUIRED_REPORT_HEADINGS:
        matches = [idx for idx, (name, _offset) in enumerate(headings) if name == required]
        if not matches:
            raise ReportStructureError(f"Missing required heading: # {required}")
        if len(matches) > 1:
            raise ReportStructureError(f"Duplicate required heading: # {required}")
        required_positions[required] = matches[0]

    ordered = [required_positions[name] for name in REQUIRED_REPORT_HEADINGS]
    if ordered != sorted(ordered):
        raise ReportStructureError(
            "Required headings are out of order. "
            "Expected: # Abstract, # Problem Statement, # Methodology, # Results, # Appendix"
        )

    ranges: dict[str, tuple[int, int]] = {}
    for idx, (name, start) in enumerate(headings):
        if name not in REQUIRED_REPORT_HEADINGS:
            continue
        end = len(text)
        for j in range(idx + 1, len(headings)):
            end = headings[j][1]
            break
        ranges[name] = (start, end)
    return ranges


def validate_mandatory_section_citation_coverage(text: str, citations: list[CitationRef]) -> None:
    """Require citations in Problem Statement, Methodology, and Results."""
    section_ranges = validate_report_structure(text)
    for section in MANDATORY_CITATION_SECTIONS:
        start, end = section_ranges[section]
        count = 0
        for ref in citations:
            if start <= ref.offset < end:
                count += 1
        if count == 0:
            raise CitationCoverageError(f"Mandatory section has zero citations: # {section}")


def validate_citations_with_resolver(
    citations: list[CitationRef],
    target_task_id: str,
    resolver: CitationResolver,
) -> None:
    """Validate existence and task scoping using the resolver interface."""
    if not target_task_id:
        raise ValueError("target_task_id must be non-empty")

    for ref in citations:
        for row_id in ref.ids():
            if not resolver.row_exists(ref.table, row_id):
                raise CitationResolutionError(
                    f"Dangling citation {ref.raw} at line {ref.line}, col {ref.col}: "
                    f"missing {ref.table} id={row_id}"
                )
            if not resolver.row_scopes_to_task(ref.table, row_id, target_task_id):
                raise CitationScopeError(
                    f"Out-of-scope citation {ref.raw} at line {ref.line}, col {ref.col}: "
                    f"{ref.table} id={row_id} not in task scope {target_task_id!r}"
                )


def validate_citation_materialization(
    citations: list[CitationRef],
    citations_json: list[dict],
) -> None:
    """Hard-fail when materialized citation JSON disagrees with inline citations."""
    expected = [ref.to_dict() for ref in citations]
    if citations_json != expected:
        raise CitationMaterializationMismatchError(
            "Inline citation parse does not match citations_json materialization"
        )


def is_task_id_in_scope(target_task_id: str, row_task_id: str | None) -> bool:
    """Boundary-aware task scope: exact match or prefixed sub-task."""
    if row_task_id is None:
        return False
    if row_task_id == target_task_id:
        return True
    return row_task_id.startswith(f"{target_task_id}:")


def _scan_top_level_headings(text: str) -> list[tuple[str, int]]:
    """Return list of (heading text without '# ', absolute offset)."""
    headings: list[tuple[str, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        if line.startswith("# "):
            name = line[2:].rstrip("\r\n")
            headings.append((name, offset))
        offset += len(line)
    return headings


def _parse_one_citation(text: str, start: int, line: int, col: int) -> tuple[CitationRef, int]:
    """Parse one citation token beginning at `start` ('[' of `[@`)."""
    n = len(text)
    i = start + 2  # after [@

    if not text.startswith("raw:", i):
        _raise_parse("expected 'raw:' prefix", line, col)
    i += 4

    table_start = i
    while i < n and text[i] not in (":", "]", "\n", "\r"):
        i += 1
    if i >= n or text[i] != ":":
        _raise_parse("missing table delimiter ':'", line, col)
    table = text[table_start:i]
    if table not in ALLOWED_RAW_CITATION_TABLES:
        _raise_parse(f"unknown table '{table}'", line, col)
    i += 1

    id_start = i
    while i < n and text[i].isdigit():
        i += 1
    if i == id_start:
        _raise_parse("missing numeric id", line, col)
    first_id = int(text[id_start:i])
    if first_id <= 0:
        _raise_parse("id must be > 0", line, col)

    last_id = first_id
    if i + 1 < n and text[i:i + 2] == "..":
        i += 2
        second_start = i
        while i < n and text[i].isdigit():
            i += 1
        if i == second_start:
            _raise_parse("range missing end id", line, col)
        last_id = int(text[second_start:i])
        if last_id <= 0:
            _raise_parse("range end id must be > 0", line, col)
        if first_id > last_id:
            _raise_parse("descending range is invalid", line, col)

    if i >= n or text[i] != "]":
        _raise_parse("missing closing ']'", line, col)
    i += 1

    raw = text[start:i]
    return CitationRef(
        table=table,
        start_id=first_id,
        end_id=last_id,
        line=line,
        col=col,
        offset=start,
        raw=raw,
    ), (i - start)


def _raise_parse(reason: str, line: int, col: int) -> None:
    raise CitationParseError(f"line {line}, col {col}: {reason}")

