"""Business logic for `cra report`."""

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
from clean_room_agent.report.orchestrator import generate_report


def run_report(
    task_id: str,
    repo_path: str,
    output: str | None,
    trace_flag: bool,
    trace_output: str | None,
    verbose: bool,
) -> None:
    """Generate a report for an existing task_id."""
    configure_logging(verbose)

    repo = resolve_repo(repo_path)
    config = load_required_config(repo)

    require_models_config(config)
    if "report" not in config:
        raise click.UsageError(
            "Missing [report] section in .clean_room/config.toml. "
            "Run 'cra init' or add report configuration."
        )

    trace_logger = make_trace_logger(repo, f"report:{task_id}", f"report {task_id}", trace_flag, trace_output)
    try:
        result = generate_report(
            repo_path=repo,
            target_task_id=task_id,
            config=config,
            trace_logger=trace_logger,
        )
    finally:
        finalize_trace(trace_logger)

    if output:
        out_path = Path(output)
        out_path.write_text(result.content, encoding="utf-8")
        click.echo(f"Report written to {out_path}")
    else:
        click.echo(result.content)
    click.echo(f"Report ID: {result.report_id}")
    click.echo(f"Status: {result.status}")
    click.echo(f"Task ID: {result.task_id}")
    click.echo(f"Report Task ID: {result.report_task_id}")
