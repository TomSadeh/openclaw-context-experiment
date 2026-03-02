"""Preflight checks for report/review workflows."""

from __future__ import annotations

from pathlib import Path

from clean_room_agent.db.connection import get_connection

_REQUIRED_RAW_TABLES_FOR_REPORT: tuple[str, ...] = (
    "task_runs",
    "run_attempts",
    "validation_results",
    "reports",
    "report_reviews",
    "context_packages",
)

_REQUIRED_RAW_TABLES_FOR_REVIEW: tuple[str, ...] = (
    "task_runs",
    "run_attempts",
    "validation_results",
    "reports",
    "report_reviews",
    "context_packages",
    "audit_events",
    "retrieval_llm_calls",
)


def run_report_preflight(repo_path: Path, target_task_id: str) -> None:
    """Validate raw DB preconditions for report generation."""
    try:
        conn = get_connection("raw", repo_path=repo_path, read_only=True)
    except FileNotFoundError:
        raise RuntimeError(
            f"Raw DB not found at {repo_path / '.clean_room' / 'raw.sqlite'}. "
            "Run a task first to generate raw logs."
        )

    try:
        _require_tables(conn, _REQUIRED_RAW_TABLES_FOR_REPORT)
        task_count = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ? OR task_id LIKE ?",
            (target_task_id, f"{target_task_id}:%"),
        ).fetchone()[0]
        if task_count == 0:
            raise RuntimeError(
                f"No task_runs found for task scope {target_task_id!r}. "
                "Cannot generate report without raw execution data."
            )
        cp_count = conn.execute(
            "SELECT COUNT(*) FROM context_packages WHERE task_id = ? OR task_id LIKE ?",
            (target_task_id, f"{target_task_id}:%"),
        ).fetchone()[0]
        if cp_count == 0:
            raise RuntimeError(
                f"No context_packages row found for task_id={target_task_id!r}. "
                "Replication linkage is required for report generation."
            )
    finally:
        conn.close()


def run_review_preflight(repo_path: Path, report_id: int) -> None:
    """Validate raw DB preconditions for review generation."""
    try:
        conn = get_connection("raw", repo_path=repo_path, read_only=True)
    except FileNotFoundError:
        raise RuntimeError(
            f"Raw DB not found at {repo_path / '.clean_room' / 'raw.sqlite'}. "
            "Run a task first to generate raw logs."
        )

    try:
        _require_tables(conn, _REQUIRED_RAW_TABLES_FOR_REVIEW)
        report = conn.execute(
            """
            SELECT id, task_id, context_package_id, context_package_sha256
            FROM reports
            WHERE id = ?
            """,
            (report_id,),
        ).fetchone()
        if report is None:
            raise RuntimeError(f"No report found with id={report_id}")
        cp = conn.execute(
            "SELECT id, package_sha256 FROM context_packages WHERE id = ?",
            (report["context_package_id"],),
        ).fetchone()
        if cp is None:
            raise RuntimeError(
                f"Report {report_id} references missing context_package_id={report['context_package_id']}"
            )
        if cp["package_sha256"] != report["context_package_sha256"]:
            raise RuntimeError(
                f"Report {report_id} context package hash mismatch: "
                f"report={report['context_package_sha256']}, context_packages={cp['package_sha256']}"
            )
    finally:
        conn.close()


def _require_tables(conn, required: tuple[str, ...]) -> None:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    found = {row["name"] for row in rows}
    missing = [name for name in required if name not in found]
    if missing:
        raise RuntimeError(
            "Raw DB missing required tables for report workflow: "
            + ", ".join(missing)
        )
