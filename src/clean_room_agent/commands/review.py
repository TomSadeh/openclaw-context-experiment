"""Business logic for `cra review`."""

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
    configure_logging(verbose)

    repo = resolve_repo(repo_path)
    config = load_required_config(repo)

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
        finalize_trace(trace_logger)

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
