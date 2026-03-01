"""Tests for report/review citation parser and validators."""

from __future__ import annotations

import pytest

from clean_room_agent.report.citations import (
    CitationCoverageError,
    CitationMaterializationMismatchError,
    CitationParseError,
    CitationResolutionError,
    CitationScopeError,
    ReportStructureError,
    is_task_id_in_scope,
    parse_citations,
    validate_citation_materialization,
    validate_citations_with_resolver,
    validate_mandatory_section_citation_coverage,
    validate_report_structure,
)


class _Resolver:
    def __init__(self, existing: dict[tuple[str, int], bool], scoped: dict[tuple[str, int], bool]):
        self._existing = existing
        self._scoped = scoped

    def row_exists(self, table: str, row_id: int) -> bool:
        return self._existing.get((table, row_id), False)

    def row_scopes_to_task(self, table: str, row_id: int, target_task_id: str) -> bool:
        _ = target_task_id
        return self._scoped.get((table, row_id), False)


def test_parse_valid_single_and_range():
    refs = parse_citations("See [@raw:validation_results:47] and [@raw:run_attempts:14..15].")
    assert len(refs) == 2
    assert refs[0].table == "validation_results"
    assert refs[0].ids() == [47]
    assert refs[1].table == "run_attempts"
    assert refs[1].ids() == [14, 15]


@pytest.mark.parametrize(
    "text",
    [
        "bad [@raw:validation_results]",
        "bad [@raw:validation_results:]",
        "bad [@raw::47]",
        "bad [@validation_results:47]",
        "bad [@raw:validation_results:47",
        "bad [@raw:validation_results:-1]",
        "bad [@raw:validation_results:0]",
        "bad [@raw:validation_results:abc]",
        "bad [@raw:validation_results:10..5]",
        "bad [@raw:foo_table:1]",
        "bad [@raw:reports:1]",
        "bad [@curated:files:1]",
        "bad [@raw:validation_results:1,2,3]",
    ],
)
def test_parse_errors(text: str):
    with pytest.raises(CitationParseError):
        parse_citations(text)


def test_structure_requires_exact_headings_and_order():
    valid = (
        "# Abstract\nx\n"
        "# Problem Statement\nx [@raw:task_runs:1]\n"
        "# Methodology\nx [@raw:retrieval_decisions:2]\n"
        "# Results\nx [@raw:validation_results:3]\n"
        "# Appendix\nx\n"
    )
    ranges = validate_report_structure(valid)
    assert "Abstract" in ranges
    assert "Results" in ranges

    missing = (
        "# Abstract\nx\n"
        "# Problem\nx\n"
        "# Methodology\nx\n"
        "# Results\nx\n"
        "# Appendix\nx\n"
    )
    with pytest.raises(ReportStructureError):
        validate_report_structure(missing)

    wrong_order = (
        "# Abstract\nx\n"
        "# Results\nx\n"
        "# Methodology\nx\n"
        "# Problem Statement\nx\n"
        "# Appendix\nx\n"
    )
    with pytest.raises(ReportStructureError):
        validate_report_structure(wrong_order)


def test_mandatory_section_coverage():
    doc = (
        "# Abstract\nx\n"
        "# Problem Statement\nhas [@raw:task_runs:1]\n"
        "# Methodology\nhas [@raw:retrieval_decisions:2]\n"
        "# Results\nhas [@raw:validation_results:3]\n"
        "# Appendix\nref\n"
    )
    refs = parse_citations(doc)
    validate_mandatory_section_citation_coverage(doc, refs)

    missing_results = (
        "# Abstract\nx\n"
        "# Problem Statement\nhas [@raw:task_runs:1]\n"
        "# Methodology\nhas [@raw:retrieval_decisions:2]\n"
        "# Results\nno citation here\n"
        "# Appendix\nref\n"
    )
    refs_missing = parse_citations(missing_results)
    with pytest.raises(CitationCoverageError):
        validate_mandatory_section_citation_coverage(missing_results, refs_missing)


def test_resolver_validation_dangling_and_scope():
    refs = parse_citations("x [@raw:validation_results:47] y")

    dangling = _Resolver(existing={}, scoped={})
    with pytest.raises(CitationResolutionError):
        validate_citations_with_resolver(refs, "TASK-1", dangling)

    out_of_scope = _Resolver(
        existing={("validation_results", 47): True},
        scoped={("validation_results", 47): False},
    )
    with pytest.raises(CitationScopeError):
        validate_citations_with_resolver(refs, "TASK-1", out_of_scope)

    ok = _Resolver(
        existing={("validation_results", 47): True},
        scoped={("validation_results", 47): True},
    )
    validate_citations_with_resolver(refs, "TASK-1", ok)


def test_materialization_mismatch_is_hard_error():
    refs = parse_citations("x [@raw:validation_results:47] y")
    with pytest.raises(CitationMaterializationMismatchError):
        validate_citation_materialization(refs, [{"table": "validation_results", "ids": [99]}])


def test_boundary_aware_task_scope_helper():
    assert is_task_id_in_scope("TASK-1", "TASK-1")
    assert is_task_id_in_scope("TASK-1", "TASK-1:impl:p1:s1")
    assert not is_task_id_in_scope("TASK-1", "TASK-10")
    assert not is_task_id_in_scope("TASK-1", None)

