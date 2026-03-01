"""Business logic for `cra audit`."""

from clean_room_agent.commands import (
    configure_logging,
    load_required_config,
    resolve_budget,
    resolve_repo,
    resolve_stages,
)
from clean_room_agent.config import require_models_config


def run_audit(
    repo_path: str,
    task_filter: str | None,
    stages: str | None,
    trace_flag: bool,
    verbose: bool,
    save_findings: bool,
) -> None:
    """Run the retrieval audit suite."""
    configure_logging(verbose)

    from clean_room_agent.audit.runner import run_audit_suite
    from clean_room_agent.audit.serializer import format_suite_summary
    from clean_room_agent.llm.router import ModelRouter
    from clean_room_agent.retrieval.dataclasses import BudgetConfig

    repo = resolve_repo(repo_path)
    config = load_required_config(repo)

    cw, rt = resolve_budget(config)
    budget = BudgetConfig(context_window=cw, reserved_tokens=rt)
    stage_names = resolve_stages(config, stages)

    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    model_name = router.resolve("reasoning").model

    suite = run_audit_suite(
        repo_path=repo,
        config=config,
        budget=budget,
        stage_names=stage_names,
        model_name=model_name,
        task_filter=task_filter,
        trace_flag=trace_flag,
        save_findings=save_findings,
    )

    click.echo("")
    click.echo(format_suite_summary(suite))
