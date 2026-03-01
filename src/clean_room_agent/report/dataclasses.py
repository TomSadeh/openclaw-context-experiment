"""Dataclasses for report-mode execution outputs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ReportSection:
    """One section in a generated report."""

    heading: str
    content: str
    citations: list[dict] = field(default_factory=list)
    retries: int = 0
    status: str = "complete"  # complete | failed
    failure_reason: str = ""


@dataclass
class ReportResult:
    """Top-level report-mode output."""

    report_id: int
    task_id: str
    report_task_id: str
    status: str
    content: str
    citations_json: str
    context_package_id: int
    context_package_sha256: str


@dataclass
class ReviewResult:
    """Top-level review-mode output."""

    review_id: int
    report_id: int
    task_id: str
    review_task_id: str
    citations_checked: int
    citations_verified: int
    recommendation: str
    score: float
    summary: str
