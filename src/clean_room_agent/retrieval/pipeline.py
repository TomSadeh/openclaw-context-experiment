"""Pipeline runner: orchestrates task analysis, retrieval stages, and context assembly."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from clean_room_agent.config import require_models_config, resolve_project_language_policy
from clean_room_agent.constants import language_from_extension

if TYPE_CHECKING:
    from clean_room_agent.trace import TraceLogger
from clean_room_agent.environment import build_environment_brief, build_repo_file_tree
from clean_room_agent.db.connection import _db_path, get_connection
from clean_room_agent.db.raw_queries import (
    insert_audit_event,
    insert_context_package,
    insert_kb_retrieval_decision,
    insert_retrieval_decision,
    insert_retrieval_llm_call,
    insert_session_archive,
    insert_task_run,
    update_task_run,
)
from clean_room_agent.db.session_helpers import get_state, set_state
from clean_room_agent.llm.client import EnvironmentLLMClient, LoggedLLMClient
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.query.kb_access import KBAccess
from clean_room_agent.retrieval.context_assembly import assemble_context
from clean_room_agent.retrieval.dataclasses import (
    BudgetConfig,
    ContextPackage,
    RefinementRequest,
    ScopedFile,
    TaskQuery,
)
from clean_room_agent.retrieval.preflight import run_preflight_checks
from clean_room_agent.retrieval.routing import route_stages
from clean_room_agent.retrieval.stage import StageContext, get_stage, get_stage_descriptions
from clean_room_agent.retrieval.task_analysis import analyze_task

logger = logging.getLogger(__name__)
_CONTEXT_PACKAGE_SCHEMA_VERSION = 1
_LANGUAGE_LOCKED_CODE_LANGUAGES = frozenset({"c", "python"})


def run_pipeline(
    raw_task: str,
    repo_path: Path,
    stage_names: list[str],
    budget: BudgetConfig,
    mode: str,
    task_id: str,
    config: dict,
    plan_artifact_path: Path | None = None,
    refinement_request: RefinementRequest | None = None,
    trace_logger: "TraceLogger | None" = None,
) -> ContextPackage:
    """Run the full retrieval pipeline.

    1. Preflight checks
    2. Validate stages
    3. Open DB connections
    4. Task analysis (or resume from session for refinement)
    5. Stage loop
    6. Context assembly
    7. Logging and cleanup
    """
    # 1. Preflight
    run_preflight_checks(config, repo_path, mode)
    language_policy = resolve_project_language_policy(config)
    enforce_single_language = language_policy["enforce_single_language"]
    primary_language = language_policy["primary_language"]

    # 2. Validate all stage names and instantiate once
    stages = {name: get_stage(name) for name in stage_names}

    models_config = require_models_config(config)
    router = ModelRouter(models_config)

    # Validate at startup: every stage's preferred_role must be configured.
    # Fail-fast here instead of silently substituting roles at runtime.
    for name, stage in stages.items():
        role = stage.preferred_role
        if not router.has_role(role):
            raise RuntimeError(
                f"Stage {name!r} requires model role {role!r} but it is not "
                f"configured in [models]. Add '{role} = \"<model_tag>\"' to "
                f"[models] in config.toml, or remove {name!r} from stages."
            )

    # Resolve execute model for logging — plan mode uses reasoning, implement uses coding
    execute_model_config = router.resolve("reasoning" if mode == "plan" else "coding")

    # 3. Open connections
    # T17: Pipeline writes raw DB (audit trail) and session DB (ephemeral).
    # Curated DB is read-only here — no cross-DB atomicity risk in Phase 2/3.
    curated_conn = get_connection("curated", repo_path=repo_path, read_only=True)
    raw_conn = get_connection("raw", repo_path=repo_path)
    try:
        kb_conn = get_connection("kb", repo_path=repo_path, read_only=True)
    except FileNotFoundError:
        kb_conn = None
        logger.warning(
            "Shared KB database not found; continuing without KB retrieval. "
            "Run 'cra index-kb' to enable KB context."
        )

    # For refinement re-entry, restore session from the source task's archive
    # before opening the session connection (which would create an empty one).
    if refinement_request is not None:
        _restore_session_from_archive(raw_conn, repo_path, task_id, refinement_request.source_task_id)

    session_conn = get_connection("session", repo_path=repo_path, task_id=task_id)

    total_start = time.monotonic()
    task_run_id = None

    try:
        kb = KnowledgeBase(curated_conn)
        kb_access = KBAccess(kb_conn) if kb_conn is not None else None

        # 5. Resolve repo_id
        repo_row = curated_conn.execute(
            "SELECT id FROM repos WHERE path = ?", (str(repo_path),)
        ).fetchone()
        if not repo_row:
            raise RuntimeError(
                f"No indexed repo at {repo_path}. Run 'cra index' first."
            )
        repo_id = repo_row["id"]

        # 5b. Compute environment brief + repo file tree
        env_brief = build_environment_brief(config, kb, repo_id)
        repo_file_tree = build_repo_file_tree(kb, repo_id)
        brief_text = env_brief.to_prompt_text()

        # 6. Log task_run
        task_run_id = insert_task_run(
            raw_conn,
            task_id=task_id,
            repo_path=str(repo_path),
            mode=mode,
            execute_model=execute_model_config.model,
            context_window=budget.context_window,
            reserved_tokens=budget.reserved_tokens,
            stages=",".join(stage_names),
            plan_artifact=str(plan_artifact_path) if plan_artifact_path else None,
        )
        raw_conn.commit()

        # 7. Task analysis
        if refinement_request is not None:
            # Resume from session — log the deterministic merge decision
            task_query = _resume_task_from_session(session_conn, refinement_request, raw_task, task_id, mode, repo_id)
            insert_retrieval_llm_call(
                raw_conn, task_id, "refinement_merge", "deterministic",
                prompt=json.dumps({
                    "refinement_request": {
                        "missing_files": refinement_request.missing_files,
                        "missing_symbols": refinement_request.missing_symbols,
                        "error_patterns": refinement_request.error_patterns,
                    },
                }),
                response=json.dumps({
                    "intent_summary": task_query.intent_summary,
                    "task_type": task_query.task_type,
                    "mentioned_files": task_query.mentioned_files,
                    "mentioned_symbols": task_query.mentioned_symbols,
                    "keywords": task_query.keywords,
                    "error_patterns": task_query.error_patterns,
                }),
                prompt_tokens=None,
                completion_tokens=None,
                latency_ms=0,
                stage_name="task_analysis",
            )
            raw_conn.commit()
            # Log to trace so the refinement merge is visible in the trace output
            if trace_logger is not None:
                trace_logger.log_calls("task_analysis", "refinement_merge", [{
                    "system": None,
                    "prompt": f"refinement_merge: {refinement_request.missing_files}, {refinement_request.missing_symbols}",
                    "response": f"intent={task_query.intent_summary}, type={task_query.task_type}",
                    "thinking": "",
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "elapsed_ms": 0,
                    "error": "",
                }], model="deterministic")
        else:
            reasoning_config = router.resolve("reasoning", "task_analysis")
            with LoggedLLMClient(reasoning_config) as llm:
                start = time.monotonic()
                task_query = analyze_task(
                    raw_task, task_id, mode, kb, repo_id, llm,
                    repo_file_tree=repo_file_tree,
                    environment_brief=brief_text,
                    retrieval_params=config["retrieval"],
                )
                elapsed = int((time.monotonic() - start) * 1000)

                calls = llm.flush()
                if trace_logger is not None:
                    trace_logger.log_calls("task_analysis", "task_analysis", calls, reasoning_config.model)
                for call in calls:
                    insert_retrieval_llm_call(
                        raw_conn, task_id, "task_analysis", reasoning_config.model,
                        call["prompt"], call["response"],
                        call["prompt_tokens"], call["completion_tokens"],
                        call["elapsed_ms"],
                        stage_name="task_analysis",
                        system_prompt=call["system"],
                        thinking=call.get("thinking"),
                        model_version=reasoning_config.model_version,
                        adapter=reasoning_config.adapter,
                    )
                raw_conn.commit()

            set_state(session_conn, "task_query", {
                "raw_task": task_query.raw_task,
                "intent_summary": task_query.intent_summary,
                "task_type": task_query.task_type,
                "mentioned_files": task_query.mentioned_files,
                "mentioned_symbols": task_query.mentioned_symbols,
                "keywords": task_query.keywords,
                "seed_file_ids": task_query.seed_file_ids,
                "seed_symbol_ids": task_query.seed_symbol_ids,
                "error_patterns": task_query.error_patterns,
            })

        _enforce_task_language_policy(
            task_query=task_query,
            kb=kb,
            primary_language=primary_language,
            enforce_single_language=enforce_single_language,
        )

        # 7b. Stage routing
        # kb_retrieval is always-run: it has its own filtering (domain signals,
        # binary judgment per section) and is the only context source for
        # greenfield projects.  Routing it risks leaving the model ungrounded.
        available_for_routing = {
            name: desc for name, desc in get_stage_descriptions().items()
            if name in stages and name != "kb_retrieval"
        }
        if kb_access is None:
            stages.pop("kb_retrieval", None)
        available_for_routing = _filter_stages_for_language_policy(
            available_for_routing,
            primary_language=primary_language,
            enforce_single_language=enforce_single_language,
        )
        routing_config = router.resolve("reasoning", "stage_routing")
        with LoggedLLMClient(routing_config) as base_routing_llm:
            routing_llm = EnvironmentLLMClient(base_routing_llm, brief_text)
            selected, reasoning = route_stages(
                task_query, available_for_routing, routing_llm,
            )

            calls = routing_llm.flush()
            if trace_logger is not None:
                trace_logger.log_calls("stage_routing", "stage_routing", calls, routing_config.model)
            for call in calls:
                insert_retrieval_llm_call(
                    raw_conn, task_id, "stage_routing", routing_config.model,
                    call["prompt"], call["response"],
                    call["prompt_tokens"], call["completion_tokens"],
                    call["elapsed_ms"],
                    stage_name="stage_routing",
                    system_prompt=call["system"],
                    thinking=call.get("thinking"),
                    sub_stage=call.get("sub_stage"),
                    model_version=routing_config.model_version,
                    adapter=routing_config.adapter,
                )
            insert_audit_event(
                raw_conn,
                component="retrieval_pipeline",
                event_type="routing_decision",
                task_id=task_id,
                detail=json.dumps({
                    "selected_stages": selected,
                    "available_stages": list(available_for_routing.keys()),
                    "reasoning": reasoning,
                }),
            )
            raw_conn.commit()

        set_state(session_conn, "routing_decision", {
            "selected_stages": selected,
            "reasoning": reasoning,
            "available_stages": list(available_for_routing.keys()),
        })

        stage_names = selected
        # Always include kb_retrieval if configured — unless language policy
        # excluded it (KB content is C-specific, not useful for Python projects)
        _kb_excluded_by_policy = (
            enforce_single_language and primary_language == "python"
        )
        if ("kb_retrieval" not in stage_names
                and "kb_retrieval" in stages
                and not _kb_excluded_by_policy
                and kb_access is not None):
            stage_names = stage_names + ["kb_retrieval"]
        stages = {name: stages[name] for name in stage_names}

        # 8. Plan artifact
        plan_file_ids = _resolve_plan_artifact_file_ids(
            kb=kb,
            repo_id=repo_id,
            plan_artifact_path=plan_artifact_path,
            primary_language=primary_language,
            enforce_single_language=enforce_single_language,
        )

        # Initialize stage context
        context = StageContext(
            task=task_query,
            repo_id=repo_id,
            repo_path=str(repo_path),
            primary_language=primary_language,
            enforce_single_language=enforce_single_language,
        )
        context.retrieval_params = config["retrieval"]
        # Seed tier 0 files from plan
        for fid in plan_file_ids:
            f = kb.get_file_by_id(fid)
            if f:
                context.scoped_files.append(ScopedFile(
                    file_id=fid, path=f.path, language=f.language,
                    tier=0, relevance="relevant", reason="plan artifact",
                ))

        # 9. Stage loop
        logged_file_ids: set[int] = set()
        logged_symbol_ids: set[int] = set()
        logged_kb_section_keys: set[str] = set()
        for stage_name in stage_names:
            stage = stages[stage_name]
            # Role was validated at startup — no fallback needed.
            stage_role = stage.preferred_role
            stage_config = router.resolve(stage_role, stage_name)

            # binary_judgment is True when stage uses the classifier role.
            context.retrieval_params["binary_judgment"] = (stage_role == "classifier")

            with LoggedLLMClient(stage_config) as base_llm:
                llm = EnvironmentLLMClient(base_llm, brief_text)
                start = time.monotonic()
                context = stage.run(context, kb, kb_access, task_query, llm)
                elapsed = int((time.monotonic() - start) * 1000)
                context.stage_timings[stage_name] = elapsed

                calls = llm.flush()
                if trace_logger is not None:
                    trace_logger.log_calls(stage_name, stage_name, calls, stage_config.model)
                for call in calls:
                    insert_retrieval_llm_call(
                        raw_conn, task_id, stage_name, stage_config.model,
                        call["prompt"], call["response"],
                        call["prompt_tokens"], call["completion_tokens"],
                        call["elapsed_ms"],
                        stage_name=stage_name,
                        system_prompt=call["system"],
                        thinking=call.get("thinking"),
                        model_version=stage_config.model_version,
                        adapter=stage_config.adapter,
                    )

            # Log decisions only for files new or changed in this stage
            for sf in context.scoped_files:
                if sf.file_id not in logged_file_ids:
                    insert_retrieval_decision(
                        raw_conn, task_id, stage_name, sf.file_id,
                        included=(sf.relevance == "relevant"),
                        tier=str(sf.tier), reason=sf.reason,
                    )
                    logged_file_ids.add(sf.file_id)

            # T16: Log symbol-level decisions if precision stage populated them
            for sym in context.classified_symbols:
                if sym.symbol_id not in logged_symbol_ids:
                    insert_retrieval_decision(
                        raw_conn, task_id, stage_name, sym.file_id,
                        included=(sym.detail_level != "excluded"),
                        reason=sym.reason,
                        symbol_id=sym.symbol_id,
                        detail_level=sym.detail_level,
                    )
                    logged_symbol_ids.add(sym.symbol_id)

            for selection in context.kb_selections:
                if selection.section_key not in logged_kb_section_keys:
                    insert_kb_retrieval_decision(
                        raw_conn,
                        task_id,
                        stage_name,
                        context.kb_build_id,
                        selection.section_key,
                        True,
                        item_keys_json=json.dumps(selection.selected_item_keys),
                        tier=str(selection.tier),
                        reason=selection.reason,
                    )
                    logged_kb_section_keys.add(selection.section_key)
            raw_conn.commit()

            # Save stage output to session
            set_state(session_conn, f"stage_output_{stage_name}", context.to_dict())
            set_state(session_conn, "stage_progress", {
                "completed": stage_names[:stage_names.index(stage_name) + 1],
                "remaining": stage_names[stage_names.index(stage_name) + 1:],
            })

        # 10. Context assembly (pass LLM for R1 re-filter if budget exceeded)
        assembly_config = router.resolve("reasoning")
        with LoggedLLMClient(assembly_config) as base_assembly_llm:
            assembly_llm = EnvironmentLLMClient(base_assembly_llm, brief_text)
            package = assemble_context(
                context,
                budget,
                repo_path,
                llm=assembly_llm,
                kb=kb,
                kb_access=kb_access,
            )

            calls = assembly_llm.flush()
            if trace_logger is not None:
                trace_logger.log_calls("assembly", "assembly_refilter", calls, assembly_config.model)
            for call in calls:
                insert_retrieval_llm_call(
                    raw_conn, task_id, "assembly_refilter", assembly_config.model,
                    call["prompt"], call["response"],
                    call["prompt_tokens"], call["completion_tokens"],
                    call["elapsed_ms"],
                    stage_name="assembly",
                    system_prompt=call["system"],
                    thinking=call.get("thinking"),
                    sub_stage=call.get("sub_stage"),
                    model_version=assembly_config.model_version,
                    adapter=assembly_config.adapter,
                )

        # Log assembly-stage file decisions to raw DB
        for decision in package.metadata["assembly_decisions"]:
            if decision["origin_kind"] == "project":
                file_id = decision["file_id"]
                if file_id is None:
                    raise RuntimeError("Project assembly decision is missing file_id")
                insert_retrieval_decision(
                    raw_conn, task_id, "assembly", file_id,
                    included=decision["included"],
                    reason=decision["reason"],
                )
            else:
                insert_kb_retrieval_decision(
                    raw_conn,
                    task_id,
                    "assembly",
                    context.kb_build_id,
                    decision["origin_key"],
                    decision["included"],
                    item_keys_json=json.dumps(decision.get("item_keys", [])),
                    reason=decision["reason"],
                )
        raw_conn.commit()

        package.environment_brief = brief_text
        package.metadata["stage_timings"] = dict(context.stage_timings)

        # 11. Save final context to session
        set_state(session_conn, "final_context", context.to_dict())

        # 12. Persist immutable ContextPackage for downstream report/review replay.
        if task_run_id is None:
            raise RuntimeError("task_run_id was not initialized before context package persistence")
        package_json = json.dumps(package.to_dict(), sort_keys=True, separators=(",", ":"))
        package_sha256 = hashlib.sha256(package_json.encode("utf-8")).hexdigest()
        context_package_id = insert_context_package(
            raw_conn,
            task_id=task_id,
            task_run_id=task_run_id,
            schema_version=_CONTEXT_PACKAGE_SCHEMA_VERSION,
            package_json=package_json,
            package_sha256=package_sha256,
        )
        raw_conn.commit()
        package.metadata["context_package_id"] = context_package_id
        package.metadata["context_package_sha256"] = package_sha256

        # 13. Update task_run
        total_elapsed = int((time.monotonic() - total_start) * 1000)
        update_task_run(
            raw_conn, task_run_id,
            success=True,
            total_tokens=package.total_token_estimate,
            total_latency_ms=total_elapsed,
        )
        raw_conn.commit()

        return package

    except (ValueError, RuntimeError):
        # Expected failures: bad LLM response, validation, config error
        _mark_task_failed(raw_conn, task_run_id, total_start)
        raise
    except (
        OSError,
        sqlite3.Error,
        TypeError,
        KeyError,
        AttributeError,
        json.JSONDecodeError,
    ):
        # Unexpected operational/internal errors: mark failed in raw DB,
        # log with traceback, then re-raise.
        _mark_task_failed(raw_conn, task_run_id, total_start)
        logger.error("Unexpected error in retrieval pipeline", exc_info=True)
        raise
    except BaseException:
        # Never swallow interrupts or system-exit paths.
        raise
    finally:
        primary_exc = sys.exc_info()[1]

        curated_conn.close()
        if kb_conn is not None:
            kb_conn.close()
        session_conn.close()

        # Archive session DB to raw, then delete the file.
        # Preserve the primary pipeline exception if one is already in flight.
        try:
            _archive_session_finally(raw_conn, repo_path, task_id)
        except RuntimeError:
            if primary_exc is None:
                raise
            logger.error(
                "Secondary cleanup failure during session archival for task %s",
                task_id,
                exc_info=True,
            )
        finally:
            raw_conn.close()


def _filter_stages_for_language_policy(
    available_stages: dict[str, str],
    *,
    primary_language: str | None,
    enforce_single_language: bool,
) -> dict[str, str]:
    """Apply language-policy stage gates before LLM routing."""
    if not enforce_single_language:
        return available_stages
    if primary_language != "python":
        return available_stages
    if "kb_retrieval" not in available_stages:
        return available_stages
    logger.info(
        "Project language lock is python; excluding kb_retrieval from routing candidates."
    )
    filtered = dict(available_stages)
    filtered.pop("kb_retrieval", None)
    return filtered


def _enforce_task_language_policy(
    *,
    task_query: TaskQuery,
    kb: KnowledgeBase,
    primary_language: str | None,
    enforce_single_language: bool,
) -> None:
    """Fail-fast on task signals that conflict with the project language lock."""
    if not enforce_single_language:
        return
    if primary_language not in _LANGUAGE_LOCKED_CODE_LANGUAGES:
        raise RuntimeError(
            "project.enforce_single_language=true requires project.primary_language "
            "to be one of {'c', 'python'}."
        )

    violations: list[str] = []

    for path in sorted(set(task_query.mentioned_files)):
        language = language_from_extension(path)
        if language in _LANGUAGE_LOCKED_CODE_LANGUAGES and language != primary_language:
            violations.append(
                f"mentioned file {path!r} resolves to {language!r}"
            )

    for file_id in sorted(set(task_query.seed_file_ids)):
        f = kb.get_file_by_id(file_id)
        if (
            f is not None
            and f.language in _LANGUAGE_LOCKED_CODE_LANGUAGES
            and f.language != primary_language
        ):
            violations.append(
                f"seed file {f.path!r} is {f.language!r}"
            )

    for symbol_id in sorted(set(task_query.seed_symbol_ids)):
        sym = kb.get_symbol_by_id(symbol_id)
        if sym is None:
            continue
        f = kb.get_file_by_id(sym.file_id)
        if (
            f is not None
            and f.language in _LANGUAGE_LOCKED_CODE_LANGUAGES
            and f.language != primary_language
        ):
            violations.append(
                f"seed symbol {sym.name!r} is in {f.path!r} ({f.language!r})"
            )

    if violations:
        raise RuntimeError(
            "Project language lock violation: "
            f"primary language is {primary_language!r}, but task signals include "
            + "; ".join(violations)
        )


def _resolve_plan_artifact_file_ids(
    *,
    kb: KnowledgeBase,
    repo_id: int,
    plan_artifact_path: Path | None,
    primary_language: str | None,
    enforce_single_language: bool,
) -> list[int]:
    """Resolve plan artifact affected files to file IDs with language-lock checks."""
    if plan_artifact_path is None or not plan_artifact_path.exists():
        return []

    plan_data = json.loads(plan_artifact_path.read_text(encoding="utf-8"))
    affected_files = plan_data["affected_files"]

    plan_file_ids: list[int] = []
    seen_file_ids: set[int] = set()
    for file_entry in affected_files:
        file_path = file_entry["path"] if isinstance(file_entry, dict) else file_entry
        db_file = kb.get_file_by_path(repo_id, file_path)
        language = db_file.language if db_file is not None else language_from_extension(file_path)
        if (
            enforce_single_language
            and primary_language is not None
            and language in _LANGUAGE_LOCKED_CODE_LANGUAGES
            and language != primary_language
        ):
            raise RuntimeError(
                "Project language lock violation in plan artifact: "
                f"primary language is {primary_language!r}, but affected file "
                f"{file_path!r} resolves to {language!r}."
            )
        if db_file is not None and db_file.id not in seen_file_ids:
            seen_file_ids.add(db_file.id)
            plan_file_ids.append(db_file.id)
    return plan_file_ids


def _mark_task_failed(raw_conn, task_run_id: int | None, total_start: float) -> None:
    """Log task failure to raw DB."""
    if task_run_id is not None:
        total_elapsed = int((time.monotonic() - total_start) * 1000)
        update_task_run(raw_conn, task_run_id, success=False, total_latency_ms=total_elapsed)
        raw_conn.commit()


def _archive_session_finally(raw_conn, repo_path: Path, task_id: str) -> None:
    """Archive session DB to raw DB and delete the file."""
    session_file = _db_path(repo_path, "session", task_id)
    if not session_file.exists():
        return

    # Step 1: Read file
    try:
        session_blob = session_file.read_bytes()
    except OSError as e:
        raise RuntimeError(
            f"Failed to read session DB for archival: {session_file}"
        ) from e

    # Step 2: Insert into raw DB
    try:
        insert_session_archive(raw_conn, task_id, session_blob)
        raw_conn.commit()
    except sqlite3.Error as e:
        raise RuntimeError(
            f"Failed to insert session archive into raw DB for task {task_id}"
        ) from e

    # Step 3: Delete file — best-effort, archive already succeeded
    try:
        session_file.unlink()
        logger.debug("Archived and removed session DB for task %s", task_id)
    except OSError as e:
        logger.warning("Session archived but failed to delete file: %s", e)


def _restore_session_from_archive(
    raw_conn,
    repo_path: Path,
    task_id: str,
    source_task_id: str,
) -> None:
    """Restore session DB from a previous task's archive for refinement re-entry.

    The previous pipeline run archived and deleted its session DB.  This
    function retrieves the most recent archive blob for ``source_task_id``
    and writes it as the session file for ``task_id`` so that
    ``_resume_task_from_session`` can read the stored task_query.
    """
    session_file = _db_path(repo_path, "session", task_id)
    if session_file.exists():
        # Session file already exists (e.g. from a prior interrupted run) — nothing to restore
        return

    archive = raw_conn.execute(
        "SELECT session_blob FROM session_archives WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (source_task_id,),
    ).fetchone()
    if not archive:
        raise RuntimeError(
            f"Refinement requested but no session archive found for source task {source_task_id!r}."
        )

    session_file.parent.mkdir(parents=True, exist_ok=True)
    session_file.write_bytes(archive["session_blob"])
    logger.debug(
        "Restored session from archive (source_task_id=%s) for refinement task %s",
        source_task_id, task_id,
    )


def _resume_task_from_session(
    session_conn,
    refinement: RefinementRequest,
    raw_task: str,
    task_id: str,
    mode: str,
    repo_id: int,
) -> TaskQuery:
    """Resume a TaskQuery from session DB, merging refinement request."""
    data = get_state(session_conn, "task_query")
    if data is None:
        raise RuntimeError("No task_query in session DB for refinement re-entry.")

    # Merge refinement info
    extra_files = list(data["mentioned_files"])
    extra_symbols = list(data["mentioned_symbols"])
    extra_keywords = list(data["keywords"])

    extra_files.extend(refinement.missing_files)
    extra_symbols.extend(refinement.missing_symbols)

    task_type = data.get("task_type")
    if not task_type:
        raise ValueError("Task analysis failed to classify task_type")
    if task_type == "unknown":
        raise ValueError("Task analysis produced unknown task_type")

    return TaskQuery(
        raw_task=raw_task,
        task_id=task_id,
        mode=mode,
        repo_id=repo_id,
        mentioned_files=extra_files,
        mentioned_symbols=extra_symbols,
        keywords=extra_keywords,
        error_patterns=list(data["error_patterns"]) + list(refinement.error_patterns),
        task_type=task_type,
        intent_summary=data["intent_summary"],
        seed_file_ids=data["seed_file_ids"],
        seed_symbol_ids=data["seed_symbol_ids"],
    )
