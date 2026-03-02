"""Orchestrator lifecycle helpers: init/finalize/cleanup/session archival."""

from __future__ import annotations

import logging
import sqlite3
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from clean_room_agent.config import require_config_section, require_models_config
from clean_room_agent.db.connection import _db_path, get_connection
from clean_room_agent.db.raw_queries import (
    insert_orchestrator_run,
    insert_session_archive,
    update_orchestrator_run,
)
from clean_room_agent.db.session_helpers import set_state
from clean_room_agent.execute.dataclasses import PassResult
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.orchestrator.settings import resolve_budget, resolve_stages
from clean_room_agent.retrieval.dataclasses import BudgetConfig

if TYPE_CHECKING:
    from clean_room_agent.llm.client import ModelConfig
    from clean_room_agent.orchestrator.git_ops import GitWorkflow
    from clean_room_agent.trace import TraceLogger

logger = logging.getLogger(__name__)


def _archive_session(raw_conn, repo_path: Path, task_id: str) -> None:
    """Archive session DB to raw DB and delete the file.

    Steps 1-2 (read + insert) are critical - failure propagates.
    Step 3 (delete) is best-effort - archive already succeeded.
    """
    session_file = _db_path(repo_path, "session", task_id)
    if not session_file.exists():
        return

    # Step 1: Read file - failure means broken archival
    try:
        session_blob = session_file.read_bytes()
    except OSError as e:
        raise RuntimeError(
            f"Failed to read session DB for archival: {session_file}"
        ) from e

    # Step 2: Insert into raw DB - failure means audit trail loss
    try:
        insert_session_archive(raw_conn, task_id, session_blob)
        raw_conn.commit()
    except sqlite3.Error as e:
        raise RuntimeError(
            f"Failed to insert session archive into raw DB for task {task_id}"
        ) from e

    # Step 3: Delete file - best-effort, archive already succeeded
    try:
        session_file.unlink()
        logger.debug("Archived and removed session DB for task %s", task_id)
    except OSError as e:
        logger.warning("Session archived but failed to delete file: %s", e)


def _finalize_orchestrator_run(
    raw_conn, orch_run_id: int, status: str,
    error_message: str | None = None, **kwargs,
) -> None:
    """Update orchestrator run record with final status. Failure propagates."""
    now = datetime.now(timezone.utc).isoformat()
    try:
        update_orchestrator_run(
            raw_conn, orch_run_id,
            status=status,
            completed_at=now,
            error_message=error_message,
            **kwargs,
        )
        raw_conn.commit()
    except sqlite3.Error as e:
        raise RuntimeError(
            f"Failed to update orchestrator run {orch_run_id} to status={status!r}"
        ) from e


def _git_cleanup(git, status: str) -> None:
    """Run git end-of-task cleanup: rollback+delete on failure, merge+delete on success.

    Critical operations (rollback, return-to-original, merge) propagate exceptions.
    Branch deletion is best-effort - logged warning on failure.
    """
    if status != "complete":
        # Failure path: rollback, clean, return - all critical, let propagate
        git.rollback_to_checkpoint()
        git.clean_untracked()
        git.return_to_original_branch()
        git.delete_task_branch()
    else:
        # Success path: merge is critical, let propagate
        merged = git.merge_to_original()
        if merged:
            git.delete_task_branch()


@dataclass
class _OrchestratorContext:
    """Shared state for orchestrator helpers."""

    task_id: str
    repo_path: Path
    config: dict
    raw_conn: sqlite3.Connection
    session_conn: sqlite3.Connection
    git: GitWorkflow | None
    trace_logger: TraceLogger | None
    orch_run_id: int
    sequence_order: int
    cumulative_diff: str
    max_diff_chars: int
    pass_results: list[PassResult]
    stage_names: list[str]
    impl_budget: BudgetConfig
    coding_config: ModelConfig
    plan_budget: BudgetConfig | None
    reasoning_config: ModelConfig | None
    tmp_dir: Path
    router: ModelRouter
    max_retries: int
    max_test_retries: int
    max_adj_rounds: int
    doc_pass_enabled: bool
    scaffold_enabled: bool
    scaffold_compiler: str
    scaffold_compiler_flags: str
    finalized: bool = False


def _init_orchestrator(
    task: str,
    repo_path: Path,
    config: dict,
    trace_logger: TraceLogger | None,
    *,
    needs_reasoning: bool = True,
) -> _OrchestratorContext:
    """Create orchestrator context with config resolution, DB, and git.

    Config validation errors raise immediately (fail-fast).
    Caller must use try/finally with _cleanup_orchestrator().
    """
    task_id = str(uuid.uuid4())
    if trace_logger is not None:
        trace_logger.update_task_id(task_id)

    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    coding_config = router.resolve("coding")
    reasoning_config = router.resolve("reasoning") if needs_reasoning else None
    stage_names = resolve_stages(config)

    orch_config = require_config_section(config, "orchestrator")
    max_retries = orch_config.get("max_retries_per_step")
    if max_retries is None:
        raise RuntimeError(
            "Missing max_retries_per_step in [orchestrator] section of config.toml."
        )
    max_test_retries = orch_config.get("max_retries_per_test_step")
    if max_test_retries is None:
        max_test_retries = max_retries
        logger.info(
            "max_retries_per_test_step not set - using max_retries_per_step (%d)",
            max_retries,
        )

    # A11: require max_adjustment_rounds - no hardcoded fallback
    max_adj_rounds = orch_config.get("max_adjustment_rounds")
    if max_adj_rounds is None:
        raise RuntimeError(
            "Missing max_adjustment_rounds in [orchestrator] section of config.toml."
        )

    # A11: require max_cumulative_diff_chars - no hardcoded fallback
    max_diff_chars = orch_config.get("max_cumulative_diff_chars")
    if max_diff_chars is None:
        raise RuntimeError(
            "Missing max_cumulative_diff_chars in [orchestrator] section of config.toml."
        )
    # T64: bounds-check
    if not isinstance(max_diff_chars, int) or max_diff_chars <= 0:
        raise RuntimeError(
            f"max_cumulative_diff_chars must be a positive integer, got {max_diff_chars!r}"
        )

    # documentation_pass is required in [orchestrator]; no runtime default.
    doc_pass_enabled = orch_config["documentation_pass"]

    # scaffold: Optional, default false. When true and target is C, scaffold pass runs.
    scaffold_enabled = orch_config["scaffold_enabled"]
    scaffold_compiler = orch_config["scaffold_compiler"]
    scaffold_compiler_flags = orch_config["scaffold_compiler_flags"]

    # Fail-fast: if scaffold enabled but compiler not found, error at init time
    if scaffold_enabled:
        import shutil as _shutil
        if _shutil.which(scaffold_compiler) is None:
            raise RuntimeError(
                f"scaffold_enabled=true but compiler {scaffold_compiler!r} not found on PATH. "
                f"Install it or set scaffold_enabled = false in [orchestrator] config."
            )

    use_git = orch_config.get("git_workflow")
    if use_git is None:
        raise RuntimeError(
            "Missing git_workflow in [orchestrator] section of config.toml."
        )

    impl_budget = resolve_budget(config, "coding")
    plan_budget = resolve_budget(config, "reasoning") if needs_reasoning else None

    raw_conn = get_connection("raw", repo_path=repo_path)
    session_conn = get_connection("session", repo_path=repo_path, task_id=task_id)

    tmp_dir = repo_path / ".clean_room" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    git = None
    if use_git and (repo_path / ".git").exists():
        from clean_room_agent.orchestrator.git_ops import GitWorkflow as _GitWorkflow

        git = _GitWorkflow(repo_path, task_id)
        git.create_task_branch()
    elif use_git:
        logger.info(
            "git_workflow enabled but no .git directory found - falling back to LIFO"
        )

    orch_run_id = insert_orchestrator_run(
        raw_conn, task_id, str(repo_path), task,
        git_branch=git.branch_name if git else None,
        git_base_ref=git.base_ref if git else None,
    )
    raw_conn.commit()

    return _OrchestratorContext(
        task_id=task_id,
        repo_path=repo_path,
        config=config,
        raw_conn=raw_conn,
        session_conn=session_conn,
        git=git,
        trace_logger=trace_logger,
        orch_run_id=orch_run_id,
        sequence_order=0,
        cumulative_diff="",
        max_diff_chars=max_diff_chars,
        pass_results=[],
        stage_names=stage_names,
        impl_budget=impl_budget,
        coding_config=coding_config,
        plan_budget=plan_budget,
        reasoning_config=reasoning_config,
        tmp_dir=tmp_dir,
        router=router,
        max_retries=max_retries,
        max_test_retries=max_test_retries,
        max_adj_rounds=max_adj_rounds,
        doc_pass_enabled=doc_pass_enabled,
        scaffold_enabled=scaffold_enabled,
        scaffold_compiler=scaffold_compiler,
        scaffold_compiler_flags=scaffold_compiler_flags,
    )


def _cleanup_orchestrator(
    ctx: _OrchestratorContext,
    status: str,
    *,
    error_message: str | None = None,
    cumulative_diff: str = "",
    parts_completed: int = 0,
    steps_completed: int = 0,
    total_parts: int | None = None,
    total_steps: int = 0,
) -> None:
    """Run orchestrator finally block: finalize, session, git, archive, close."""
    primary_exc = sys.exc_info()[1]
    cleanup_errors: list[Exception] = []

    def _record_cleanup_error(step: str, err: Exception) -> None:
        cleanup_errors.append(err)
        if primary_exc is None:
            logger.error("Orchestrator cleanup step failed: %s", step, exc_info=True)
        else:
            logger.error(
                "Secondary cleanup failure (%s) while primary exception is in flight",
                step,
                exc_info=True,
            )

    try:
        if not ctx.finalized:
            _finalize_orchestrator_run(
                ctx.raw_conn, ctx.orch_run_id, status,
                error_message=error_message,
                total_parts=total_parts,
                total_steps=total_steps,
                parts_completed=parts_completed,
                steps_completed=steps_completed,
            )
    except Exception as e:
        _record_cleanup_error("finalize_orchestrator_run", e)

    try:
        set_state(ctx.session_conn, "cumulative_diff", cumulative_diff)
        set_state(ctx.session_conn, "orchestrator_progress", {
            "parts_completed": parts_completed,
            "steps_completed": steps_completed,
            "status": status,
        })
    except Exception as e:
        _record_cleanup_error("session_state_persist", e)
    finally:
        try:
            ctx.session_conn.close()
        except Exception as e:
            _record_cleanup_error("session_close", e)

    # Archive before git cleanup so traceability is persisted even if git cleanup fails.
    try:
        _archive_session(ctx.raw_conn, ctx.repo_path, ctx.task_id)
    except Exception as e:
        _record_cleanup_error("session_archive", e)

    if ctx.git is not None:
        try:
            _git_cleanup(ctx.git, status)
        except Exception as e:
            _record_cleanup_error("git_cleanup", e)

    try:
        ctx.raw_conn.close()
    except Exception as e:
        _record_cleanup_error("raw_close", e)

    try:
        for f in ctx.tmp_dir.glob("plan_*.json"):
            f.unlink()
    except OSError as cleanup_err:
        logger.warning(
            "Failed to clean up temp files in %s: %s", ctx.tmp_dir, cleanup_err
        )

    if primary_exc is None and cleanup_errors:
        raise RuntimeError(
            f"Orchestrator cleanup failed in {len(cleanup_errors)} step(s); see logs for details."
        ) from cleanup_errors[0]

