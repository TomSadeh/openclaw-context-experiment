"""Business logic for `cra report`."""

import logging
from pathlib import Path

import click

from clean_room_agent.commands import make_trace_logger
from clean_room_agent.config import load_config, require_models_config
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
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    repo = Path(repo_path).resolve()
    config = load_config(repo)
    if config is None:
        raise click.UsageError(
            "No config file found. Run 'cra init' to create .clean_room/config.toml"
        )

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
        if trace_logger is not None:
            trace_path = trace_logger.finalize()
            click.echo(f"Trace written to {trace_path}")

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

