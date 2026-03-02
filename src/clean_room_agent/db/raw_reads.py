"""Raw DB read helpers for report/review workflows."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextPackageRecord:
    id: int
    task_id: str
    task_run_id: int
    schema_version: int
    package_json: str
    package_sha256: str
    created_at: str


@dataclass(frozen=True)
class ReportRecord:
    id: int
    task_id: str
    context_package_id: int
    context_package_sha256: str
    content: str
    citations_json: str
    status: str
    supersedes_report_id: int | None
    created_at: str


@dataclass(frozen=True)
class ReportReviewRecord:
    id: int
    report_id: int
    task_id: str
    citations_checked: int
    citations_verified: int
    citation_reviews_json: str
    omissions_json: str
    replication_json: str
    methodology_review: str
    synthesis_json: str
    recommendation: str | None
    score: float | None
    raw_review: str
    created_at: str


def get_context_package_by_id(conn: sqlite3.Connection, context_package_id: int) -> ContextPackageRecord:
    """Load one context package by id. Raises if not found."""
    row = conn.execute(
        """
        SELECT id, task_id, task_run_id, schema_version, package_json, package_sha256, created_at
        FROM context_packages
        WHERE id = ?
        """,
        (context_package_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"context_package id={context_package_id} not found")
    return ContextPackageRecord(
        id=row["id"],
        task_id=row["task_id"],
        task_run_id=row["task_run_id"],
        schema_version=row["schema_version"],
        package_json=row["package_json"],
        package_sha256=row["package_sha256"],
        created_at=row["created_at"],
    )


def get_report_by_id(conn: sqlite3.Connection, report_id: int) -> ReportRecord:
    """Load one report revision by id. Raises if not found."""
    row = conn.execute(
        """
        SELECT id, task_id, context_package_id, context_package_sha256, content,
               citations_json, status, supersedes_report_id, created_at
        FROM reports
        WHERE id = ?
        """,
        (report_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"report id={report_id} not found")
    return ReportRecord(
        id=row["id"],
        task_id=row["task_id"],
        context_package_id=row["context_package_id"],
        context_package_sha256=row["context_package_sha256"],
        content=row["content"],
        citations_json=row["citations_json"],
        status=row["status"],
        supersedes_report_id=row["supersedes_report_id"],
        created_at=row["created_at"],
    )


def get_report_review_by_id(conn: sqlite3.Connection, review_id: int) -> ReportReviewRecord:
    """Load one review by id. Raises if not found."""
    row = conn.execute(
        """
        SELECT id, report_id, task_id, citations_checked, citations_verified,
               citation_reviews_json, omissions_json, replication_json, methodology_review,
               synthesis_json, recommendation, score, raw_review, created_at
        FROM report_reviews
        WHERE id = ?
        """,
        (review_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"report_review id={review_id} not found")
    return ReportReviewRecord(
        id=row["id"],
        report_id=row["report_id"],
        task_id=row["task_id"],
        citations_checked=row["citations_checked"],
        citations_verified=row["citations_verified"],
        citation_reviews_json=row["citation_reviews_json"],
        omissions_json=row["omissions_json"],
        replication_json=row["replication_json"],
        methodology_review=row["methodology_review"],
        synthesis_json=row["synthesis_json"],
        recommendation=row["recommendation"],
        score=row["score"],
        raw_review=row["raw_review"],
        created_at=row["created_at"],
    )
