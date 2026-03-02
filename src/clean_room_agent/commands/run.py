"""Business logic for `cra run`."""

from __future__ import annotations

import uuid
from pathlib import Path

import click

from clean_room_agent.commands import (
    configure_logging,
    finalize_trace,
    load_required_config,
    make_trace_logger,
    resolve_repo,
)
from clean_room_agent.config import require_models_config
from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.raw_queries import insert_audit_event
from clean_room_agent.db.raw_reads import get_report_by_id
from clean_room_agent.orchestrator.runner import run_orchestrator, run_single_pass
from clean_room_agent.orchestrator.validator import require_testing_config
from clean_room_agent.report.orchestrator import generate_report


def _load_existing_report(
    repo_path: Path,
    report_id: int,
    expected_task_id: str,
) -> str:
    """Load existing report content and verify task linkage."""
    conn = get_connection("raw", repo_path=repo_path, read_only=True)
    try:
        report = get_report_by_id(conn, report_id)
    finally:
        conn.close()
    if report.task_id != expected_task_id:
        raise RuntimeError(
            f"Report task_id mismatch for report_id={report_id}: "
            f"expected {expected_task_id!r}, found {report.task_id!r}"
        )
    return report.content


def _log_report_reuse(repo_path: Path, task_id: str, report_id: int) -> None:
    """Emit an explicit audit event when reusing an existing report."""
    conn = get_connection("raw", repo_path=repo_path)
    try:
        insert_audit_event(
            conn,
            component="run_command",
            event_type="report_reused",
            task_id=task_id,
            detail=f"report_id={report_id}",
        )
        conn.commit()
    finally:
        conn.close()


def run_run(
    task: str,
    repo_path: str,
    plan_path: str | None,
    output: str | None,
    trace_flag: bool,
    trace_output: str | None,
    verbose: bool,
) -> None:
    """Solve a task and produce (or reuse) a report."""
    configure_logging(verbose)

    repo = resolve_repo(repo_path)
    config = load_required_config(repo)

    require_models_config(config)
    require_testing_config(config)

    trace_task_id = str(uuid.uuid4())
    trace_logger = make_trace_logger(repo, trace_task_id, task, trace_flag, trace_output)

    try:
        if plan_path:
            result = run_single_pass(
                task,
                repo,
                config,
                plan_path=Path(plan_path),
                trace_logger=trace_logger,
            )
        else:
            result = run_orchestrator(task, repo, config, trace_logger=trace_logger)

        if trace_logger is not None:
            trace_logger.update_task_id(result.task_id)

        click.echo(f"Status: {result.status}")
        click.echo(f"Task ID: {result.task_id}")
        click.echo(f"Parts completed: {result.parts_completed}")
        click.echo(f"Steps completed: {result.steps_completed}")
        if result.working_doc_path:
            click.echo(f"Working doc: {result.working_doc_path}")

        if result.status not in ("complete", "partial"):
            raise click.ClickException(f"Solve failed with status={result.status!r}; report skipped.")

        try:
            if result.report_id is not None:
                report_content = _load_existing_report(repo, result.report_id, result.task_id)
                _log_report_reuse(repo, result.task_id, result.report_id)
                report_id = result.report_id
            else:
                report_result = generate_report(
                    repo_path=repo,
                    target_task_id=result.task_id,
                    config=config,
                    trace_logger=trace_logger,
                )
                report_content = report_result.content
                report_id = report_result.report_id
        except Exception as e:
            raise click.ClickException(f"Report generation failed: {e}") from e

        report_path = repo / ".clean_room" / "reports" / result.task_id / "paper.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_content, encoding="utf-8")
        click.echo(f"Report: {report_path}")
        click.echo(f"Report ID: {report_id}")

        if output:
            out_path = Path(output)
            out_path.write_text(report_content, encoding="utf-8")
            click.echo(f"Report written to {out_path}")
    finally:
        finalize_trace(trace_logger)
