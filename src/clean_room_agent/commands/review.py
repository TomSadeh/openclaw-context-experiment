"""Business logic for `cra review`."""

import logging
from pathlib import Path

import click

from clean_room_agent.commands import make_trace_logger
from clean_room_agent.config import load_config, require_models_config
from clean_room_agent.report.review_orchestrator import generate_review


def run_review(
    report_id: int,
    repo_path: str,
    output: str | None,
    trace_flag: bool,
    trace_output: str | None,
    verbose: bool,
) -> None:
    """Generate a review for an existing report id."""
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
    if "review" not in config:
        raise click.UsageError(
            "Missing [review] section in .clean_room/config.toml. "
            "Run 'cra init' or add review configuration."
        )

    trace_logger = make_trace_logger(repo, f"review:{report_id}", f"review {report_id}", trace_flag, trace_output)
    try:
        result = generate_review(
            repo_path=repo,
            report_id=report_id,
            config=config,
            trace_logger=trace_logger,
        )
    finally:
        if trace_logger is not None:
            trace_path = trace_logger.finalize()
            click.echo(f"Trace written to {trace_path}")

    lines = [
        f"Review ID: {result.review_id}",
        f"Report ID: {result.report_id}",
        f"Task ID: {result.task_id}",
        f"Review Task ID: {result.review_task_id}",
        f"Citations verified: {result.citations_verified}/{result.citations_checked}",
        f"Recommendation: {result.recommendation}",
        f"Score: {result.score}",
        f"Summary: {result.summary}",
    ]
    content = "\n".join(lines) + "\n"
    if output:
        out_path = Path(output)
        out_path.write_text(content, encoding="utf-8")
        click.echo(f"Review written to {out_path}")
    else:
        click.echo(content)

