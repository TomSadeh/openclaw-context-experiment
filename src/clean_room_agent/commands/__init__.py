"""Shared helpers for CLI commands."""

import logging
from pathlib import Path

import click


def _require_cli_section(config: dict | None, section: str) -> dict:
    """Extract a Required config section or raise click.UsageError.

    Same validation as config.require_config_section but raises UsageError
    for CLI-facing code.
    """
    if config is None:
        raise click.UsageError(
            f"No config file found. Run 'cra init' to create .clean_room/config.toml"
        )
    value = config.get(section)
    if value is None:
        raise click.UsageError(
            f"Missing [{section}] section in .clean_room/config.toml. "
            f"Run 'cra init' to create a default config."
        )
    if not isinstance(value, dict):
        raise click.UsageError(
            f"[{section}] in config.toml must be a table, got {type(value).__name__}"
        )
    return value


def resolve_budget(config: dict | None, role: str = "reasoning") -> tuple[int, int]:
    """Resolve (context_window, reserved_tokens) from config. Raises on missing.

    Uses ModelRouter to resolve context_window so per-role dicts are handled
    correctly (same as orchestrator/runner.py).
    """
    if config is None:
        raise click.UsageError(
            "Budget not configured. Set [budget] in .clean_room/config.toml."
        )
    from clean_room_agent.config import require_models_config
    from clean_room_agent.llm.router import ModelRouter

    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    model_config = router.resolve(role)
    cw = model_config.context_window

    budget_config = _require_cli_section(config, "budget")
    rt = budget_config.get("reserved_tokens")
    if rt is None:
        raise click.UsageError(
            "Budget not configured. Set reserved_tokens in [budget] in .clean_room/config.toml."
        )
    return cw, rt


def resolve_stages(config: dict | None, stages_flag: str | None) -> list[str]:
    """Resolve stage names from CLI flag or config."""
    if stages_flag:
        return [s.strip() for s in stages_flag.split(",")]
    stages_config = _require_cli_section(config, "stages")
    default_stages = stages_config.get("default")
    if not default_stages:
        raise click.UsageError(
            "Stages not configured. Provide --stages or set [stages] default in config.toml."
        )
    return [s.strip() for s in default_stages.split(",")]


def make_trace_logger(repo_path, task_id, task, trace_flag, trace_output):
    """Create a TraceLogger if tracing is enabled, else return None."""
    if not trace_flag and not trace_output:
        return None
    from pathlib import Path

    from clean_room_agent.trace import TraceLogger

    if trace_output:
        output_path = Path(trace_output)
    else:
        output_path = repo_path / ".clean_room" / "traces" / f"trace_{task_id}.md"
    return TraceLogger(output_path, task_id, task)


def configure_logging(verbose: bool) -> None:
    """Configure command logging level."""
    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)


def resolve_repo(repo_path: str) -> Path:
    """Resolve and normalize repository path."""
    return Path(repo_path).resolve()


def load_required_config(repo: Path) -> dict:
    """Load config or raise click.UsageError with standard message."""
    from clean_room_agent.config import load_config

    config = load_config(repo)
    if config is None:
        raise click.UsageError(
            "No config file found. Run 'cra init' to create .clean_room/config.toml"
        )
    return config


def finalize_trace(trace_logger) -> None:
    """Finalize and print trace location if tracing was enabled."""
    if trace_logger is not None:
        trace_path = trace_logger.finalize()
        click.echo(f"Trace written to {trace_path}")
