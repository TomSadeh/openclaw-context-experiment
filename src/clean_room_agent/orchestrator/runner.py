"""Orchestrator: deterministic sequencer for plan + implement passes."""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from clean_room_agent.config import (
    require_config_section,
    require_models_config,
    resolve_project_language_policy,
)
from clean_room_agent.constants import language_from_extension
from clean_room_agent.db.connection import _db_path, get_connection
if TYPE_CHECKING:
    from clean_room_agent.orchestrator.git_ops import GitWorkflow
    from clean_room_agent.trace import TraceLogger
from clean_room_agent.db.raw_queries import (
    insert_audit_event,
    insert_orchestrator_pass,
    insert_orchestrator_run,
    insert_retrieval_llm_call,
    insert_run_attempt,
    insert_session_archive,
    insert_task_run,
    mark_part_attempts_rolled_back,
    update_orchestrator_pass_sha,
    update_orchestrator_run,
    update_run_attempt_patch,
)
from clean_room_agent.db.session_helpers import set_state
from clean_room_agent.execute.dataclasses import (
    MetaPlan,
    OrchestratorResult,
    PartPlan,
    PassResult,
    PatchResult,
    PlanArtifact,
    PlanStep,
    RoadmapPRD,
    StepResult,
)
from clean_room_agent.execute.working_doc import assemble_working_doc, capture_note
from clean_room_agent.execute.documentation import run_documentation_pass
from clean_room_agent.execute.compiler_error_classifier import (
    ERROR_CAT_MISSING_INCLUDE,
    add_include_to_file,
    classify_compiler_error,
)
from clean_room_agent.execute.decomposed_adjustment import decomposed_adjustment
from clean_room_agent.execute.decomposed_plan import decomposed_meta_plan, decomposed_part_plan
from clean_room_agent.execute.decomposed_scaffold import (
    decomposed_scaffold,
    decomposed_scaffold_python,
    select_kb_patterns_for_function,
)
from clean_room_agent.execute.implement import execute_implement, execute_test_implement
from clean_room_agent.execute.patch import apply_edits, rollback_edits
from clean_room_agent.execute.plan import execute_plan
from clean_room_agent.execute.scaffold import (
    compile_single_file,
    compile_single_python_file,
    execute_function_implement_python,
    execute_function_implement,
    execute_scaffold,
    extract_function_stubs,
    extract_python_stubs,
    get_part_language,
    validate_full_compilation,
    validate_python_scaffold,
    validate_scaffold_compilation,
)
from clean_room_agent.llm.client import LoggedLLMClient
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.orchestrator import common as _common
from clean_room_agent.orchestrator import lifecycle as _lifecycle
from clean_room_agent.orchestrator import recovery as _recovery
from clean_room_agent.orchestrator.settings import (
    resolve_budget,
    resolve_stages,
    report_on_completion_enabled,
    resolve_budget as _resolve_budget,
    resolve_stages as _resolve_stages,
    working_doc_enabled,
    use_decomposed_adjustment as _use_decomposed_adjustment,
    use_decomposed_error_classification as _use_decomposed_error_classification,
    use_decomposed_part_grouping as _use_decomposed_part_grouping,
    use_decomposed_planning as _use_decomposed_planning,
    use_decomposed_scaffold as _use_decomposed_scaffold,
)
from clean_room_agent.report.orchestrator import generate_report
from clean_room_agent.orchestrator.validator import require_testing_config, run_validation
from clean_room_agent.retrieval.dataclasses import BudgetConfig
from clean_room_agent.retrieval.pipeline import run_pipeline

logger = logging.getLogger(__name__)
_LANGUAGE_LOCKED_CODE_LANGUAGES = frozenset({"c", "python"})

# Compatibility aliases kept in runner for tests/internal callers that patch
# this module directly. Lifecycle implementation lives in lifecycle.py.
_OrchestratorContext = _lifecycle._OrchestratorContext
_LIFECYCLE_ARCHIVE_SESSION = _lifecycle._archive_session
_LIFECYCLE_FINALIZE_ORCH_RUN = _lifecycle._finalize_orchestrator_run
_LIFECYCLE_GIT_CLEANUP = _lifecycle._git_cleanup
_LIFECYCLE_INIT_ORCHESTRATOR = _lifecycle._init_orchestrator
_LIFECYCLE_CLEANUP_ORCHESTRATOR = _lifecycle._cleanup_orchestrator
_RECOVERY_CAP_DIFF = _recovery.cap_cumulative_diff
_RECOVERY_BUILD_DIFF_TEXT = _recovery.build_diff_text
_RECOVERY_UPDATE_DIFF = _recovery.update_cumulative_diff
_RECOVERY_ROLLBACK_PART = _recovery.rollback_part
_MAX_CUMULATIVE_DIFF_CHARS = _recovery.MAX_CUMULATIVE_DIFF_CHARS
_COMMON_ACCUM_TOKENS = _common.accumulate_optional_tokens
_COMMON_FLUSH_CALLS = _common.flush_llm_calls
_COMMON_WRITE_TEMP_PLAN = _common.write_temp_plan
_COMMON_GET_TASK_RUN_ID = _common.get_task_run_id
_COMMON_TOPO_SORT = _common.topological_sort


class _Progress:
    """Pipeline progress printer.  Writes to stderr, no ANSI cursor control."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self._stage_start: float = 0.0

    def _elapsed(self) -> str:
        return f"{time.monotonic() - self._stage_start:.1f}s"

    def start(self, prefix: str, label: str) -> None:
        self._stage_start = time.monotonic()
        print(f"[{prefix}] {label}...", end="", flush=True, file=sys.stderr)

    def done(self, detail: str = "") -> None:
        suffix = f" \u2192 {detail}" if detail else ""
        print(f" {self._elapsed()}{suffix}", flush=True, file=sys.stderr)

    def total(self) -> None:
        wall = time.monotonic() - self._t0
        print(f"[total] {wall:.1f}s", flush=True, file=sys.stderr)


def _archive_session(raw_conn, repo_path: Path, task_id: str) -> None:
    _lifecycle._db_path = _db_path
    _lifecycle.insert_session_archive = insert_session_archive
    _lifecycle.logger = logger
    _LIFECYCLE_ARCHIVE_SESSION(raw_conn, repo_path, task_id)


def _finalize_orchestrator_run(
    raw_conn, orch_run_id: int, status: str,
    error_message: str | None = None, **kwargs,
) -> None:
    _lifecycle.update_orchestrator_run = update_orchestrator_run
    _LIFECYCLE_FINALIZE_ORCH_RUN(
        raw_conn, orch_run_id, status, error_message=error_message, **kwargs
    )


def _git_cleanup(git, status: str) -> None:
    _LIFECYCLE_GIT_CLEANUP(git, status)


def _init_orchestrator(
    task: str,
    repo_path: Path,
    config: dict,
    trace_logger: "TraceLogger | None",
    *,
    needs_reasoning: bool = True,
) -> _OrchestratorContext:
    _lifecycle.require_models_config = require_models_config
    _lifecycle.ModelRouter = ModelRouter
    _lifecycle.resolve_stages = resolve_stages
    _lifecycle.require_config_section = require_config_section
    _lifecycle.resolve_budget = resolve_budget
    _lifecycle.get_connection = get_connection
    _lifecycle.insert_orchestrator_run = insert_orchestrator_run
    _lifecycle.logger = logger
    return _LIFECYCLE_INIT_ORCHESTRATOR(
        task,
        repo_path,
        config,
        trace_logger,
        needs_reasoning=needs_reasoning,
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
    _lifecycle._finalize_orchestrator_run = _finalize_orchestrator_run
    _lifecycle.set_state = set_state
    _lifecycle._archive_session = _archive_session
    _lifecycle._git_cleanup = _git_cleanup
    _lifecycle.logger = logger
    _LIFECYCLE_CLEANUP_ORCHESTRATOR(
        ctx,
        status,
        error_message=error_message,
        cumulative_diff=cumulative_diff,
        parts_completed=parts_completed,
        steps_completed=steps_completed,
        total_parts=total_parts,
        total_steps=total_steps,
    )

def _cap_cumulative_diff(
    diff: str, *, max_chars: int
) -> str:
    _recovery.logger = logger
    return _RECOVERY_CAP_DIFF(diff, max_chars=max_chars)


def _flush_llm_calls(
    llm: LoggedLLMClient, raw_conn, task_id: str, call_type: str, stage_name: str,
    trace_logger: "TraceLogger | None" = None,
) -> tuple[int | None, int | None, int]:
    _common.insert_retrieval_llm_call = insert_retrieval_llm_call
    return _COMMON_FLUSH_CALLS(
        llm,
        raw_conn,
        task_id,
        call_type,
        stage_name,
        trace_logger,
    )


def _write_temp_plan(affected_files: list[str], tmp_dir: Path) -> Path:
    return _COMMON_WRITE_TEMP_PLAN(affected_files, tmp_dir)


def _get_task_run_id(conn, task_id: str) -> int:
    return _COMMON_GET_TASK_RUN_ID(conn, task_id)


def _build_diff_text(edits) -> str:
    return _RECOVERY_BUILD_DIFF_TEXT(edits)


def _update_cumulative_diff(
    git: GitWorkflow | None,
    current_diff: str,
    edits,
    commit_msg: str,
    max_diff_chars: int,
) -> tuple[str, str | None]:
    _recovery.cap_cumulative_diff = _cap_cumulative_diff
    _recovery.build_diff_text = _build_diff_text
    return _RECOVERY_UPDATE_DIFF(
        git,
        current_diff,
        edits,
        commit_msg,
        max_diff_chars,
    )


def _accumulate_optional_tokens(values: list[int | None]) -> int | None:
    return _COMMON_ACCUM_TOKENS(values)


def _rollback_part(
    *,
    git: GitWorkflow | None,
    repo_path: Path,
    part_id: str,
    part_start_sha: str | None,
    code_patches: list,
    doc_patches: list,
    test_patches: list,
    raw_conn,
    task_id: str,
) -> None:
    _recovery.rollback_edits = rollback_edits
    _recovery.mark_part_attempts_rolled_back = mark_part_attempts_rolled_back
    _recovery.insert_audit_event = insert_audit_event
    _recovery.logger = logger
    _RECOVERY_ROLLBACK_PART(
        git=git,
        repo_path=repo_path,
        part_id=part_id,
        part_start_sha=part_start_sha,
        code_patches=code_patches,
        doc_patches=doc_patches,
        test_patches=test_patches,
        raw_conn=raw_conn,
        task_id=task_id,
    )


def _topological_sort(items, get_id, get_deps):
    return _COMMON_TOPO_SORT(items, get_id, get_deps)


def _validate_part_language_policy(
    *,
    part: PartPlan,
    part_id: str,
    part_language: str | None,
    primary_language: str | None,
    enforce_single_language: bool,
) -> None:
    """Fail-fast when a generated part plan violates the project language lock."""
    if not enforce_single_language:
        return
    if primary_language not in _LANGUAGE_LOCKED_CODE_LANGUAGES:
        raise RuntimeError(
            "project.enforce_single_language=true requires project.primary_language "
            "to be set to 'c' or 'python'."
        )
    if part_language == primary_language:
        return

    target_files: list[str] = []
    for step in part.steps:
        target_files.extend(step.target_files)

    if part_language is None:
        raise RuntimeError(
            "Project language lock violation: "
            f"part {part_id!r} produced mixed/unsupported/empty target files "
            f"{target_files!r} while primary language is {primary_language!r}."
        )

    raise RuntimeError(
        "Project language lock violation: "
        f"part {part_id!r} is {part_language!r} but primary language is "
        f"{primary_language!r}."
    )


def _validate_target_files_language_policy(
    *,
    target_files: list[str],
    primary_language: str | None,
    enforce_single_language: bool,
    context_label: str,
) -> None:
    """Fail-fast on mixed/unknown/mismatched target files for single-pass mode."""
    if not enforce_single_language:
        return
    if primary_language not in _LANGUAGE_LOCKED_CODE_LANGUAGES:
        raise RuntimeError(
            "project.enforce_single_language=true requires project.primary_language "
            "to be set to 'c' or 'python'."
        )

    if not target_files:
        raise RuntimeError(
            "Project language lock violation: "
            f"{context_label} has no target files to validate."
        )

    unresolved: list[str] = []
    resolved_languages: set[str] = set()
    for path in target_files:
        language = language_from_extension(path)
        if language not in _LANGUAGE_LOCKED_CODE_LANGUAGES:
            unresolved.append(path)
            continue
        resolved_languages.add(language)

    if unresolved:
        raise RuntimeError(
            "Project language lock violation: "
            f"{context_label} contains unsupported/non-code targets {unresolved!r}. "
            f"Expected only {sorted(_LANGUAGE_LOCKED_CODE_LANGUAGES)} files."
        )

    if len(resolved_languages) != 1:
        raise RuntimeError(
            "Project language lock violation: "
            f"{context_label} mixes languages {sorted(resolved_languages)!r} "
            f"while primary language is {primary_language!r}."
        )

    detected = next(iter(resolved_languages))
    if detected != primary_language:
        raise RuntimeError(
            "Project language lock violation: "
            f"{context_label} resolves to {detected!r} while primary language is "
            f"{primary_language!r}."
        )


def run_orchestrator(
    task: str, repo_path: Path, config: dict,
    trace_logger: "TraceLogger | None" = None,
) -> OrchestratorResult:
    """Run the full orchestrator loop.

    meta_plan -> parts (topo-sorted) -> steps -> implement -> test -> retry -> adjust
    """
    ctx = _init_orchestrator(task, repo_path, config, trace_logger, needs_reasoning=True)

    # Unpack context for body code
    task_id = ctx.task_id
    raw_conn = ctx.raw_conn
    session_conn = ctx.session_conn
    git = ctx.git
    orch_run_id = ctx.orch_run_id
    stage_names = ctx.stage_names
    plan_budget = ctx.plan_budget
    impl_budget = ctx.impl_budget
    reasoning_config = ctx.reasoning_config
    coding_config = ctx.coding_config
    max_retries = ctx.max_retries
    max_test_retries = ctx.max_test_retries
    max_adj_rounds = ctx.max_adj_rounds
    max_diff_chars = ctx.max_diff_chars
    doc_pass_enabled = ctx.doc_pass_enabled
    scaffold_enabled = ctx.scaffold_enabled
    scaffold_compiler = ctx.scaffold_compiler
    scaffold_compiler_flags = ctx.scaffold_compiler_flags
    tmp_dir = ctx.tmp_dir
    pass_results = ctx.pass_results
    working_doc_is_enabled = working_doc_enabled(config)
    report_on_complete = report_on_completion_enabled(config)
    language_policy = resolve_project_language_policy(config)
    enforce_single_language = language_policy["enforce_single_language"]
    primary_language = language_policy["primary_language"]

    step_final_outcomes: dict[str, bool] = {}  # step_key -> final success
    adjustment_counts: dict[str, int] = defaultdict(int)  # part_id -> adjustment count
    cumulative_diff = ""
    parts_completed = 0
    steps_completed = 0
    all_steps_count = 0
    sequence_order = 0
    status = "failed"
    error_msg: str | None = None
    total_parts = 0
    working_doc_path: str | None = None
    report_id: int | None = None
    # Track the active LLM client so unflushed calls are persisted on failure.
    # Updated each time a new LoggedLLMClient is created; flushed in the outer
    # except block to close the traceability gap for failed passes.
    _active_llm: LoggedLLMClient | None = None
    _active_llm_task_id: str | None = None

    def _record_note(
        *,
        category: str,
        module: str,
        title: str,
        content: str,
        related_files: list[str] | None = None,
    ) -> None:
        try:
            capture_note(
                session_conn,
                category=category,
                module=module,
                title=title,
                content=content,
                related_files=related_files or [],
            )
        except Exception as note_exc:
            logger.warning("Failed to capture working-doc note: %s", note_exc)

    progress = _Progress()

    try:
        # === META-PLAN PASS ===
        progress.start("meta_plan", "retrieval")
        sub_task_id = f"{task_id}:meta_plan"
        context = run_pipeline(
            raw_task=task,
            repo_path=repo_path,
            stage_names=stage_names,
            budget=plan_budget,
            mode="plan",
            task_id=sub_task_id,
            config=config,
            trace_logger=trace_logger,
        )

        progress.done()
        progress.start("meta_plan", "planning")

        with LoggedLLMClient(reasoning_config) as llm:
            _active_llm = llm
            _active_llm_task_id = sub_task_id
            try:
                roadmap = execute_plan(
                    context, task, llm,
                    pass_type="roadmap_prd",
                )
                if not isinstance(roadmap, RoadmapPRD):
                    raise TypeError(
                        "roadmap_prd pass must return RoadmapPRD, "
                        f"got {type(roadmap).__name__}"
                    )
                roadmap_json = json.dumps(roadmap.to_dict(), indent=2)
                set_state(session_conn, "roadmap_prd", roadmap.to_dict())

                if _use_decomposed_planning(config):
                    _record_note(
                        category="decision",
                        module="planner",
                        title="Planning mode selected",
                        content="Using decomposed planning for meta-plan and part-plan passes.",
                    )
                    meta_plan = decomposed_meta_plan(
                        context, task, roadmap, llm,
                        use_binary_grouping=_use_decomposed_part_grouping(config),
                    )
                else:
                    _record_note(
                        category="decision",
                        module="planner",
                        title="Planning mode selected",
                        content="Using monolithic planning for meta-plan and part-plan passes.",
                    )
                    meta_plan = execute_plan(
                        context, task, llm,
                        pass_type="meta_plan",
                        prior_stage_output=roadmap_json,
                    )
            finally:
                _flush_llm_calls(llm, raw_conn, sub_task_id, "execute_plan", "execute_plan", trace_logger)

        meta_task_run_id = _get_task_run_id(raw_conn, sub_task_id)

        insert_orchestrator_pass(
            raw_conn, orch_run_id, meta_task_run_id, "meta_plan", sequence_order,
        )
        raw_conn.commit()
        sequence_order += 1

        pass_results.append(PassResult(
            pass_type="meta_plan", task_run_id=meta_task_run_id,
            success=True, artifact=meta_plan,
        ))

        progress.done(f"{len(meta_plan.parts)} parts")

        set_state(session_conn, "meta_plan", meta_plan.to_dict())
        _record_note(
            category="status",
            module="planner",
            title="Meta-plan complete",
            content=f"Meta-plan identified {len(meta_plan.parts)} parts.",
        )

        update_orchestrator_run(
            raw_conn, orch_run_id,
            total_parts=len(meta_plan.parts),
            status="running",
        )
        raw_conn.commit()

        # === PART LOOP (topological order) ===
        sorted_parts = _topological_sort(
            meta_plan.parts, lambda p: p.id, lambda p: p.depends_on,
        )
        total_parts = len(sorted_parts)

        for part in sorted_parts:
            part_start_sha = git.get_head_sha() if git else None

            # --- PART-PLAN PASS ---
            progress.start(part.id, "retrieval")
            temp_plan_path = _write_temp_plan(part.affected_files, tmp_dir)
            sub_task_id = f"{task_id}:part_plan:{part.id}"

            try:
                part_context = run_pipeline(
                    raw_task=part.description,
                    repo_path=repo_path,
                    stage_names=stage_names,
                    budget=plan_budget,
                    mode="plan",
                    task_id=sub_task_id,
                    config=config,
                    plan_artifact_path=temp_plan_path,
                    trace_logger=trace_logger,
                )

                progress.done()
                progress.start(part.id, "part plan")

                with LoggedLLMClient(reasoning_config) as llm:
                    _active_llm = llm
                    _active_llm_task_id = sub_task_id
                    try:
                        if _use_decomposed_planning(config):
                            part_plan = decomposed_part_plan(
                                part_context, part.description, part.id, llm,
                                cumulative_diff=cumulative_diff or None,
                            )
                        else:
                            part_plan = execute_plan(
                                part_context, part.description, llm,
                                pass_type="part_plan",
                                cumulative_diff=cumulative_diff or None,
                            )
                    finally:
                        _flush_llm_calls(llm, raw_conn, sub_task_id, "execute_plan", "execute_plan", trace_logger)

                part_task_run_id = _get_task_run_id(raw_conn, sub_task_id)

                insert_orchestrator_pass(
                    raw_conn, orch_run_id, part_task_run_id, "part_plan", sequence_order,
                    part_id=part.id,
                )
                raw_conn.commit()
                sequence_order += 1

                pass_results.append(PassResult(
                    pass_type="part_plan", task_run_id=part_task_run_id,
                    success=True, artifact=part_plan,
                ))

                progress.done(f"{len(part_plan.steps)} steps")

                set_state(session_conn, f"part_plan:{part.id}", part_plan.to_dict())
                _record_note(
                    category="status",
                    module="part_plan",
                    title=f"Part-plan complete: {part.id}",
                    content=f"Part-plan produced {len(part_plan.steps)} steps.",
                    related_files=part.affected_files,
                )

            except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                logger.error("Part plan failed for %s: %s", part.id, e)
                _record_note(
                    category="failure",
                    module="part_plan",
                    title=f"Part planning failed: {part.id}",
                    content=str(e),
                    related_files=part.affected_files,
                )
                insert_orchestrator_pass(
                    raw_conn, orch_run_id, None, "part_plan", sequence_order,
                    part_id=part.id,
                )
                raw_conn.commit()
                sequence_order += 1
                pass_results.append(PassResult(
                    pass_type="part_plan", task_run_id=None, success=False,
                ))
                continue

            part_language = get_part_language(part_plan)
            _validate_part_language_policy(
                part=part_plan,
                part_id=part.id,
                part_language=part_language,
                primary_language=primary_language,
                enforce_single_language=enforce_single_language,
            )

            # --- SCAFFOLD PASS (language-specific) ---
            scaffold_active = False
            scaffold_context = None
            use_decomposed = False
            scaffold_language = (
                part_language if scaffold_enabled and part_language in {"c", "python"} else None
            )
            _record_note(
                category="decision",
                module="scaffold",
                title=f"Scaffold eligibility for {part.id}",
                content=(
                    f"Scaffold pass enabled for {scaffold_language} part."
                    if scaffold_language is not None
                    else "Scaffold pass skipped for unsupported/mixed part language or disabled setting."
                ),
                related_files=part.affected_files,
            )
            if scaffold_language is not None:
                progress.start(part.id, "scaffold retrieval")
                logger.info(
                    "Scaffold pass: %s part detected for %s",
                    scaffold_language,
                    part.id,
                )
                sub_task_id = f"{task_id}:scaffold:{part.id}"

                scaffold_context = run_pipeline(
                    raw_task=part.description,
                    repo_path=repo_path,
                    stage_names=stage_names,
                    budget=plan_budget,
                    mode="plan",
                    task_id=sub_task_id,
                    config=config,
                    trace_logger=trace_logger,
                )

                progress.done()
                progress.start(part.id, "scaffold")
                use_decomposed = _use_decomposed_scaffold(config)

                with LoggedLLMClient(reasoning_config) as scaffold_llm:
                    _active_llm = scaffold_llm
                    _active_llm_task_id = sub_task_id
                    try:
                        if use_decomposed:
                            if scaffold_language == "c":
                                scaffold_result = decomposed_scaffold(
                                    scaffold_context, part_plan, scaffold_llm,
                                    repo_path=repo_path,
                                    cumulative_diff=cumulative_diff or None,
                                )
                            else:
                                scaffold_result = decomposed_scaffold_python(
                                    scaffold_context, part_plan, scaffold_llm,
                                    repo_path=repo_path,
                                    cumulative_diff=cumulative_diff or None,
                                )
                        else:
                            if scaffold_language != "c":
                                raise RuntimeError(
                                    "Python scaffold requires decomposed_scaffold = true."
                                )
                            scaffold_result = execute_scaffold(
                                scaffold_context, part_plan, scaffold_llm,
                                cumulative_diff=cumulative_diff or None,
                            )
                    finally:
                        _flush_llm_calls(
                            scaffold_llm, raw_conn, sub_task_id,
                            "execute_scaffold", "execute_scaffold", trace_logger,
                        )

                if use_decomposed:
                    # Decomposed scaffold writes files directly — no apply_edits.
                    # Verify files were created.
                    all_scaffold_paths = scaffold_result.header_files + scaffold_result.source_files
                    if not all_scaffold_paths:
                        raise RuntimeError(
                            f"Decomposed scaffold produced no files for part {part.id}"
                        )
                    scaffold_patch = PatchResult(
                        success=True,
                        files_modified=all_scaffold_paths,
                    )
                else:
                    # Monolithic scaffold — apply edits as before
                    if not scaffold_result.edits:
                        raise RuntimeError(
                            f"Scaffold generation produced no edits for part {part.id}"
                        )
                    scaffold_patch = apply_edits(scaffold_result.edits, repo_path)

                # Validate compilation
                all_scaffold_files = scaffold_result.header_files + scaffold_result.source_files
                if scaffold_language == "c":
                    compiled, comp_output = validate_scaffold_compilation(
                        all_scaffold_files, repo_path,
                        compiler=scaffold_compiler,
                        flags=scaffold_compiler_flags,
                    )
                else:
                    compiled, comp_output = validate_python_scaffold(
                        all_scaffold_files, repo_path,
                    )
                scaffold_result.compilation_output = comp_output

                if not compiled:
                    rollback_edits(scaffold_patch, repo_path)
                    _record_note(
                        category="failure",
                        module="scaffold",
                        title=f"Scaffold compilation failed: {part.id}",
                        content=comp_output,
                        related_files=all_scaffold_files,
                    )
                    raise RuntimeError(
                        f"Scaffold compilation failed for part {part.id}:\n{comp_output}"
                    )

                logger.info("Scaffold compiled successfully for %s", part.id)

                # Extract function/method stubs for per-function implementation.
                if scaffold_language == "c":
                    stubs = extract_function_stubs(
                        scaffold_result.source_files, repo_path,
                    )
                else:
                    stubs = extract_python_stubs(
                        scaffold_result.source_files, repo_path,
                    )
                scaffold_result.function_stubs = stubs
                if not stubs:
                    raise RuntimeError(
                        f"Scaffold compiled but no function stubs extracted for part {part.id}"
                    )

                scaffold_active = True
                progress.done(f"{len(stubs)} stubs")
                logger.info(
                    "Scaffold extracted %d function stubs for %s",
                    len(stubs), part.id,
                )

                scaffold_task_run_id = _get_task_run_id(raw_conn, sub_task_id)
                insert_orchestrator_pass(
                    raw_conn, orch_run_id, scaffold_task_run_id, "scaffold",
                    sequence_order, part_id=part.id,
                )
                raw_conn.commit()
                sequence_order += 1

                pass_results.append(PassResult(
                    pass_type="scaffold",
                    task_run_id=scaffold_task_run_id,
                    success=True,
                    artifact=scaffold_result,
                ))

                set_state(session_conn, f"scaffold:{part.id}", scaffold_result.to_dict())

            # --- CODE STEP LOOP or PER-FUNCTION IMPLEMENT (within part) ---
            # Track applied code patches for LIFO rollback
            code_patch_results = []
            code_step_results = []
            all_code_steps_ok = True

            if scaffold_active:
                # Per-function implement loop: each stub gets an independent LLM call
                # against the compact scaffold context (~3-5K tokens vs 20K+)
                scaffold_content: dict[str, str] = {}
                for sf in scaffold_result.header_files + scaffold_result.source_files:
                    sf_path = repo_path / sf
                    if sf_path.exists():
                        scaffold_content[sf] = sf_path.read_text(encoding="utf-8", errors="replace")

                # KB pattern selection (decomposed scaffold mode only)
                use_kb = use_decomposed and scaffold_context is not None
                use_error_classification = (
                    scaffold_language == "c"
                    and use_decomposed
                    and _use_decomposed_error_classification(config)
                )
                func_stage_name = (
                    "execute_function_implement_python"
                    if scaffold_language == "python"
                    else "execute_function_implement"
                )

                total_stubs = len(scaffold_result.function_stubs)
                for stub_idx, stub in enumerate(scaffold_result.function_stubs):
                    progress.start(part.id, f"func {stub_idx + 1}/{total_stubs} {stub.name}")
                    sub_task_id = f"{task_id}:func_impl:{part.id}:{stub.name}"
                    step_key = f"{part.id}:func:{stub.name}"
                    func_result = None
                    func_success = False

                    # Select KB patterns if decomposed scaffold is enabled
                    kb_patterns: list[str] | None = None
                    if use_kb:
                        with LoggedLLMClient(coding_config) as kb_llm:
                            _active_llm = kb_llm
                            _active_llm_task_id = sub_task_id
                            try:
                                kb_patterns = select_kb_patterns_for_function(
                                    stub, scaffold_context, kb_llm,
                                )
                            finally:
                                _flush_llm_calls(
                                    kb_llm, raw_conn, sub_task_id,
                                    "select_kb_patterns", "select_kb_patterns",
                                    trace_logger,
                                )

                    # Compile-and-retry loop
                    compiler_error: str | None = None
                    pre_impl_content: dict[str, str] | None = None

                    for attempt in range(max_retries + 1):
                        suffix = f":retry_{attempt}" if attempt > 0 else ""
                        attempt_task_id = f"{sub_task_id}{suffix}"

                        try:
                            # Save pre-implementation state on first attempt
                            if attempt == 0:
                                pre_impl_content = {
                                    k: v for k, v in scaffold_content.items()
                                    if k == stub.file_path
                                }

                            with LoggedLLMClient(coding_config) as func_llm:
                                _active_llm = func_llm
                                _active_llm_task_id = attempt_task_id
                                try:
                                    if scaffold_language == "python":
                                        func_result = execute_function_implement_python(
                                            stub, scaffold_content, func_llm,
                                            kb_patterns=kb_patterns if attempt == 0 else None,
                                            compiler_error=compiler_error,
                                        )
                                    else:
                                        func_result = execute_function_implement(
                                            stub, scaffold_content, func_llm,
                                            kb_patterns=kb_patterns if attempt == 0 else None,
                                            compiler_error=compiler_error,
                                        )
                                finally:
                                    _flush_llm_calls(
                                        func_llm, raw_conn, attempt_task_id,
                                        func_stage_name, func_stage_name,
                                        trace_logger,
                                    )

                            # Apply edits (raises on failure)
                            patch_result = apply_edits(func_result.edits, repo_path)

                            # Update scaffold_content with the new implementation
                            for edit in func_result.edits:
                                if edit.file_path in scaffold_content:
                                    sf_path_obj = repo_path / edit.file_path
                                    if sf_path_obj.exists():
                                        scaffold_content[edit.file_path] = sf_path_obj.read_text(
                                            encoding="utf-8", errors="replace"
                                        )

                            # Per-function compilation check (if decomposed scaffold)
                            if use_decomposed:
                                if scaffold_language == "python":
                                    compiled, comp_error = compile_single_python_file(
                                        stub.file_path,
                                        repo_path,
                                    )
                                else:
                                    compiled, comp_error = compile_single_file(
                                        stub.file_path, repo_path,
                                        compiler=scaffold_compiler,
                                        flags=scaffold_compiler_flags,
                                    )
                                if not compiled:
                                    logger.warning(
                                        "Function %s validation failed (attempt %d/%d): %s",
                                        stub.name, attempt + 1, max_retries + 1,
                                        comp_error,
                                    )

                                    # Classify error and attempt deterministic recovery
                                    if use_error_classification:
                                        with LoggedLLMClient(coding_config) as cls_llm:
                                            _active_llm = cls_llm
                                            _active_llm_task_id = attempt_task_id
                                            try:
                                                classification = classify_compiler_error(
                                                    comp_error, stub.file_path,
                                                    scaffold_content, stub, cls_llm,
                                                )
                                            finally:
                                                _flush_llm_calls(
                                                    cls_llm, raw_conn, attempt_task_id,
                                                    "classify_compiler_error", "classify_compiler_error",
                                                    trace_logger,
                                                )
                                        if classification is not None:
                                            _record_note(
                                                category="failure",
                                                module="compiler",
                                                title=f"Compiler error classified: {stub.name}",
                                                content=f"Classification category: {classification.category}.",
                                                related_files=[stub.file_path],
                                            )

                                        if classification is not None and classification.category == ERROR_CAT_MISSING_INCLUDE and classification.suggested_include:
                                            # Deterministic fix: insert include and re-compile
                                            add_include_to_file(
                                                stub.file_path,
                                                classification.suggested_include,
                                                scaffold_content,
                                                repo_path,
                                            )
                                            recompiled, recomp_error = compile_single_file(
                                                stub.file_path, repo_path,
                                                compiler=scaffold_compiler,
                                                flags=scaffold_compiler_flags,
                                            )
                                            if recompiled:
                                                logger.info(
                                                    "Function %s: deterministic include fix succeeded (%s)",
                                                    stub.name, classification.suggested_include,
                                                )
                                                _record_note(
                                                    category="gotcha",
                                                    module="compiler",
                                                    title=f"Deterministic include fix applied: {stub.name}",
                                                    content=(
                                                        f"Added include {classification.suggested_include} and recompilation succeeded."
                                                    ),
                                                    related_files=[stub.file_path],
                                                )
                                                # Don't consume a retry attempt — jump to success path
                                                code_patch_results.append(patch_result)
                                                steps_completed += 1
                                                func_success = True
                                                cumulative_diff, commit_sha = _update_cumulative_diff(
                                                    git, cumulative_diff, func_result.edits,
                                                    f"cra: {part.id}:func:{stub.name}",
                                                    max_diff_chars,
                                                )
                                                break
                                            else:
                                                # Include fix didn't fully resolve — set enriched error for retry
                                                compiler_error = classification.diagnostic_context or comp_error
                                                if attempt < max_retries:
                                                    continue
                                        elif classification is not None and classification.diagnostic_context:
                                            # Enriched error context for retry
                                            compiler_error = classification.diagnostic_context
                                            if attempt < max_retries:
                                                continue
                                        else:
                                            # logic_error or classification failed — raw error for retry
                                            compiler_error = comp_error
                                            if attempt < max_retries:
                                                continue
                                    else:
                                        # No error classification — blind retry (existing behavior)
                                        if attempt < max_retries:
                                            compiler_error = comp_error
                                            continue

                                    # All retries exhausted — rollback to stub
                                    if pre_impl_content:
                                        for fpath, content in pre_impl_content.items():
                                            (repo_path / fpath).write_text(
                                                content, encoding="utf-8",
                                            )
                                            scaffold_content[fpath] = content
                                    logger.error(
                                        "Function %s failed compilation after %d attempts, rolled back",
                                        stub.name, max_retries + 1,
                                    )
                                    _record_note(
                                        category="failure",
                                        module="function_implement",
                                        title=f"Function retries exhausted: {stub.name}",
                                        content=(
                                            f"Compilation still failed after {max_retries + 1} attempts; rolled back to scaffold."
                                        ),
                                        related_files=[stub.file_path],
                                    )
                                    func_success = False
                                    break

                            # Success path
                            code_patch_results.append(patch_result)
                            steps_completed += 1
                            func_success = True

                            cumulative_diff, commit_sha = _update_cumulative_diff(
                                git, cumulative_diff, func_result.edits,
                                f"cra: {part.id}:func:{stub.name}",
                                max_diff_chars,
                            )
                            break  # Exit retry loop on success

                        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                            logger.error(
                                "Function implement failed for %s (attempt %d): %s",
                                stub.name, attempt + 1, e,
                            )
                            if attempt >= max_retries:
                                _record_note(
                                    category="failure",
                                    module="function_implement",
                                    title=f"Function implementation failed: {stub.name}",
                                    content=str(e),
                                    related_files=[stub.file_path],
                                )
                                func_success = False
                                break

                    progress.done("ok" if func_success else "FAILED")
                    step_final_outcomes[step_key] = func_success
                    if not func_success:
                        all_code_steps_ok = False

                    if func_result is not None:
                        code_step_results.append(func_result)

                    pass_results.append(PassResult(
                        pass_type="function_implement",
                        task_run_id=None,
                        success=func_success,
                        artifact=func_result,
                    ))

                all_steps_count += len(scaffold_result.function_stubs)

            else:
                # Normal code step loop (existing behavior)
                sorted_steps = _topological_sort(
                    part_plan.steps, lambda s: s.id, lambda s: s.depends_on,
                )

                # Use index-based iteration so adjustment can splice revised
                # steps into the remaining portion of the list (T25).
                step_idx = 0
                while step_idx < len(sorted_steps):
                    step = sorted_steps[step_idx]
                    progress.start(part.id, f"step {step_idx + 1}/{len(sorted_steps)} {step.id}")
                    step_success = False
                    step_result = None
                    attempt_num = 0

                    for attempt in range(max_retries + 1):
                        attempt_num = attempt + 1

                        # IMPLEMENT
                        suffix = f":retry_{attempt}" if attempt > 0 else ""
                        sub_task_id = f"{task_id}:impl:{part.id}:{step.id}{suffix}"
                        temp_plan_path = _write_temp_plan(step.target_files, tmp_dir)

                        try:
                            impl_context = run_pipeline(
                                raw_task=step.description,
                                repo_path=repo_path,
                                stage_names=stage_names,
                                budget=impl_budget,
                                mode="implement",
                                task_id=sub_task_id,
                                config=config,
                                plan_artifact_path=temp_plan_path,
                                trace_logger=trace_logger,
                            )

                            with LoggedLLMClient(coding_config) as impl_llm:
                                _active_llm = impl_llm
                                _active_llm_task_id = sub_task_id
                                try:
                                    step_result = execute_implement(
                                        impl_context, step, impl_llm,
                                        plan=part_plan,
                                        cumulative_diff=cumulative_diff or None,
                                    )
                                finally:
                                    impl_pt, impl_ct, impl_ms = _flush_llm_calls(
                                        impl_llm, raw_conn, sub_task_id,
                                        "execute_implement", "execute_implement",
                                        trace_logger,
                                    )

                            impl_task_run_id = _get_task_run_id(raw_conn, sub_task_id)

                            # Log run_attempt with actual token counts (T40) and
                            # patch_applied=False; updated after apply succeeds (T27).
                            attempt_id = insert_run_attempt(
                                raw_conn, impl_task_run_id, attempt_num,
                                impl_pt, impl_ct, impl_ms,
                                step_result.raw_response,
                                False,
                            )
                            raw_conn.commit()

                            impl_pass_id = insert_orchestrator_pass(
                                raw_conn, orch_run_id, impl_task_run_id, "step_implement", sequence_order,
                                part_id=part.id, step_id=step.id,
                            )
                            raw_conn.commit()
                            sequence_order += 1

                            # APPLY EDITS — validation failures return success=False
                            patch_result = apply_edits(step_result.edits, repo_path)
                            if not patch_result.success:
                                raise RuntimeError(f"Patch validation failed: {patch_result.error_info}")

                            # Patch actually applied — update the DB record (T27)
                            update_run_attempt_patch(raw_conn, attempt_id, True)
                            raw_conn.commit()

                            step_success = True
                            code_patch_results.append(patch_result)
                            pass_results.append(PassResult(
                                pass_type="step_implement", task_run_id=impl_task_run_id,
                                success=True, artifact=step_result,
                            ))
                            break

                        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                            logger.error("Step implement failed for %s:%s: %s", part.id, step.id, e)
                            _record_note(
                                category="failure",
                                module="step_implement",
                                title=f"Code step failed: {part.id}:{step.id}",
                                content=str(e),
                                related_files=step.target_files,
                            )
                            insert_orchestrator_pass(
                                raw_conn, orch_run_id, None, "step_implement", sequence_order,
                                part_id=part.id, step_id=step.id,
                            )
                            raw_conn.commit()
                            sequence_order += 1
                            pass_results.append(PassResult(
                                pass_type="step_implement", task_run_id=None, success=False,
                            ))
                            # Continue to next retry attempt (don't break the loop)

                    progress.done("ok" if step_success else "FAILED")
                    # Track final outcome for this code step
                    step_key = f"{part.id}:{step.id}"
                    step_final_outcomes[step_key] = step_success
                    code_step_results.append(step_result)

                    # Update state
                    if step_success and step_result:
                        cumulative_diff, commit_sha = _update_cumulative_diff(
                            git, cumulative_diff, step_result.edits,
                            f"cra: {part.id}:{step.id} — {step.description}",
                            max_diff_chars,
                        )
                        if commit_sha is not None:
                            update_orchestrator_pass_sha(raw_conn, impl_pass_id, commit_sha)
                            raw_conn.commit()
                        set_state(session_conn, f"step_result:{part.id}:{step.id}", {
                            "success": True, "edits_count": len(step_result.edits),
                        })

                        # Only count successfully completed steps (T26)
                        steps_completed += 1
                    else:
                        all_code_steps_ok = False

                    # ADJUSTMENT PASS (after every code step)
                    adj_count = adjustment_counts[part.id]
                    if adj_count >= max_adj_rounds:
                        logger.info(
                            "Adjustment limit reached for part %s (%d/%d)",
                            part.id, adj_count, max_adj_rounds,
                        )
                        _record_note(
                            category="limitation",
                            module="adjustment",
                            title=f"Adjustment limit reached: {part.id}",
                            content=f"Reached {adj_count}/{max_adj_rounds} adjustment rounds.",
                        )
                    else:
                        try:
                            adj_sub_task_id = f"{task_id}:adjust:{part.id}:after_{step.id}"
                            remaining_desc = f"Remaining steps after {step.id} in part {part.id}"
                            adj_context = run_pipeline(
                                raw_task=remaining_desc,
                                repo_path=repo_path,
                                stage_names=stage_names,
                                budget=plan_budget,
                                mode="plan",
                                task_id=adj_sub_task_id,
                                config=config,
                                trace_logger=trace_logger,
                            )

                            with LoggedLLMClient(reasoning_config) as adj_llm:
                                _active_llm = adj_llm
                                _active_llm_task_id = adj_sub_task_id
                                try:
                                    if _use_decomposed_adjustment(config):
                                        remaining = sorted_steps[step_idx + 1:]
                                        adjustment = decomposed_adjustment(
                                            adj_context, remaining_desc, adj_llm,
                                            prior_results=[step_result] if step_result else None,
                                            remaining_steps=remaining,
                                            cumulative_diff=cumulative_diff or None,
                                        )
                                    else:
                                        adjustment = execute_plan(
                                            adj_context, remaining_desc, adj_llm,
                                            pass_type="adjustment",
                                            prior_results=[step_result] if step_result else None,
                                            cumulative_diff=cumulative_diff or None,
                                        )
                                finally:
                                    _flush_llm_calls(adj_llm, raw_conn, adj_sub_task_id, "execute_adjust", "execute_adjust", trace_logger)

                            adj_task_run_id = _get_task_run_id(raw_conn, adj_sub_task_id)

                            insert_orchestrator_pass(
                                raw_conn, orch_run_id, adj_task_run_id, "adjustment", sequence_order,
                                part_id=part.id, step_id=step.id,
                            )
                            raw_conn.commit()
                            sequence_order += 1

                            set_state(session_conn, f"adjustment:{part.id}:after_{step.id}", adjustment.to_dict())

                            # Replace remaining steps with revised ones (T25).
                            # Safe because we use index-based iteration.
                            if adjustment.revised_steps:
                                sorted_steps[step_idx + 1:] = adjustment.revised_steps
                                _record_note(
                                    category="decision",
                                    module="adjustment",
                                    title=f"Adjustment revised plan: {part.id}",
                                    content=(
                                        f"Replaced remaining steps with {len(adjustment.revised_steps)} revised steps."
                                    ),
                                )

                            pass_results.append(PassResult(
                                pass_type="adjustment", task_run_id=adj_task_run_id,
                                success=True, artifact=adjustment,
                            ))

                            adjustment_counts[part.id] = adj_count + 1

                        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                            logger.warning("Adjustment pass failed for %s:after_%s: %s", part.id, step.id, e)
                            _record_note(
                                category="failure",
                                module="adjustment",
                                title=f"Adjustment failed after step {step.id}: {part.id}",
                                content=str(e),
                                related_files=part.affected_files,
                            )
                            # T66: Record adjustment failure in session state
                            set_state(session_conn, f"adjustment:{part.id}:after_{step.id}", {
                                "success": False, "error": str(e),
                            })
                            pass_results.append(PassResult(
                                pass_type="adjustment", success=False,
                            ))

                    step_idx += 1

                all_steps_count += len(part_plan.steps)

            # --- FULL COMPILE+LINK CHECK (C parts only, after all code steps) ---
            if all_code_steps_ok and cumulative_diff and part_language == "c":
                modified_files: list[str] = []
                for cp in code_patch_results:
                    for f in cp.files_modified:
                        if f not in modified_files:
                            modified_files.append(f)
                link_ok, link_output = validate_full_compilation(
                    modified_files, repo_path, compiler=scaffold_compiler,
                )
                if not link_ok:
                    all_code_steps_ok = False
                    _record_note(
                        category="failure",
                        module="compile_link",
                        title=f"Full compile+link failed: {part.id}",
                        content=link_output,
                        related_files=modified_files,
                    )
                else:
                    _record_note(
                        category="status",
                        module="compile_link",
                        title=f"Full compile+link succeeded: {part.id}",
                        content=f"All {len(modified_files)} C files compile and link together.",
                        related_files=modified_files,
                    )

            # --- DOCUMENTATION PASS (after code steps, before tests) ---
            doc_patch_results: list[PatchResult] = []

            if doc_pass_enabled and all_code_steps_ok and cumulative_diff:
                progress.start(part.id, "doc pass")
                try:
                    # Collect unique files modified by code steps
                    doc_modified_files: list[str] = []
                    for cp in code_patch_results:
                        for f in cp.files_modified:
                            if f not in doc_modified_files:
                                doc_modified_files.append(f)

                    doc_model_config = ctx.router.resolve("reasoning", stage_name="documentation")
                    with LoggedLLMClient(doc_model_config) as doc_llm:
                        _active_llm = doc_llm
                        _active_llm_task_id = f"{task_id}:doc:{part.id}"
                        try:
                            doc_patch_results = run_documentation_pass(
                                doc_modified_files, repo_path,
                                task, part.description,
                                doc_llm, doc_model_config,
                                part_context.environment_brief or None,
                            )
                        finally:
                            doc_pt, doc_ct, doc_ms = _flush_llm_calls(
                                doc_llm, raw_conn, f"{task_id}:doc:{part.id}",
                                "documentation", "documentation",
                                trace_logger,
                            )

                    # Commit + update cumulative diff after doc edits
                    doc_sha: str | None = None
                    if doc_patch_results:
                        cumulative_diff, doc_sha = _update_cumulative_diff(
                            git, cumulative_diff, [],
                            f"cra: {part.id}:docs", max_diff_chars,
                        )

                    doc_task_run_id = insert_task_run(
                        raw_conn, f"{task_id}:doc:{part.id}",
                        str(repo_path), "documentation",
                        doc_model_config.model,
                        doc_model_config.context_window,
                        doc_model_config.max_tokens,
                        "",
                    )
                    insert_orchestrator_pass(
                        raw_conn, orch_run_id, doc_task_run_id, "documentation", sequence_order,
                        part_id=part.id, commit_sha=doc_sha,
                    )
                    raw_conn.commit()
                    sequence_order += 1

                    pass_results.append(PassResult(
                        pass_type="documentation", success=True,
                    ))

                    set_state(session_conn, f"doc_pass:{part.id}", {
                        "files_processed": len(doc_modified_files),
                        "files_patched": len(doc_patch_results),
                    })
                    progress.done(f"{len(doc_patch_results)} patched")
                    _record_note(
                        category="status",
                        module="documentation",
                        title=f"Documentation pass complete: {part.id}",
                        content=(
                            f"Processed {len(doc_modified_files)} files; "
                            f"patched {len(doc_patch_results)} files."
                        ),
                        related_files=doc_modified_files,
                    )

                except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                    logger.warning("Documentation pass failed for %s: %s", part.id, e)
                    pass_results.append(PassResult(
                        pass_type="documentation", success=False,
                    ))
            elif doc_pass_enabled:
                reasons: list[str] = []
                if not all_code_steps_ok:
                    reasons.append("code steps not all successful")
                if not cumulative_diff:
                    reasons.append("no cumulative diff")
                _record_note(
                    category="status",
                    module="documentation",
                    title=f"Documentation pass skipped: {part.id}",
                    content=f"Skipped because {', '.join(reasons)}.",
                )

            # --- TESTING PHASE (after all code steps for this part) ---
            test_plan = None
            test_patch_results = []

            if all_code_steps_ok and cumulative_diff:
                # TEST PLAN
                progress.start(part.id, "test plan")
                try:
                    test_plan_task_id = f"{task_id}:test_plan:{part.id}"
                    test_plan_desc = (
                        f"Plan tests for part {part.id}: {part.description}"
                    )
                    test_affected = []
                    for sr in code_step_results:
                        if sr and sr.success:
                            for edit in sr.edits:
                                if edit.file_path not in test_affected:
                                    test_affected.append(edit.file_path)
                    temp_plan_path = _write_temp_plan(test_affected, tmp_dir)

                    test_plan_context = run_pipeline(
                        raw_task=test_plan_desc,
                        repo_path=repo_path,
                        stage_names=stage_names,
                        budget=plan_budget,
                        mode="plan",
                        task_id=test_plan_task_id,
                        config=config,
                        plan_artifact_path=temp_plan_path,
                        trace_logger=trace_logger,
                    )

                    with LoggedLLMClient(reasoning_config) as tp_llm:
                        _active_llm = tp_llm
                        _active_llm_task_id = test_plan_task_id
                        try:
                            test_plan = execute_plan(
                                test_plan_context, test_plan_desc, tp_llm,
                                pass_type="test_plan",
                                cumulative_diff=cumulative_diff or None,
                            )
                        finally:
                            _flush_llm_calls(tp_llm, raw_conn, test_plan_task_id, "execute_plan", "execute_plan", trace_logger)

                    tp_task_run_id = _get_task_run_id(raw_conn, test_plan_task_id)

                    insert_orchestrator_pass(
                        raw_conn, orch_run_id, tp_task_run_id, "test_plan", sequence_order,
                        part_id=part.id,
                    )
                    raw_conn.commit()
                    sequence_order += 1

                    pass_results.append(PassResult(
                        pass_type="test_plan", task_run_id=tp_task_run_id,
                        success=True, artifact=test_plan,
                    ))

                    set_state(session_conn, f"test_plan:{part.id}", test_plan.to_dict())
                    progress.done(f"{len(test_plan.steps)} test steps")
                    _record_note(
                        category="status",
                        module="test_plan",
                        title=f"Test plan complete: {part.id}",
                        content=f"Generated {len(test_plan.steps)} test steps.",
                        related_files=test_affected,
                    )

                except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                    logger.error("Test plan failed for %s: %s", part.id, e)
                    _record_note(
                        category="failure",
                        module="test_plan",
                        title=f"Test plan failed: {part.id}",
                        content=str(e),
                        related_files=part.affected_files,
                    )
                    insert_orchestrator_pass(
                        raw_conn, orch_run_id, None, "test_plan", sequence_order,
                        part_id=part.id,
                    )
                    raw_conn.commit()
                    sequence_order += 1
                    pass_results.append(PassResult(
                        pass_type="test_plan", task_run_id=None, success=False,
                    ))
                    test_plan = None

            # TEST STEP LOOP
            if test_plan is not None:
                sorted_test_steps = _topological_sort(
                    test_plan.steps, lambda s: s.id, lambda s: s.depends_on,
                )

                total_test_steps = len(sorted_test_steps)
                for test_step_idx, test_step in enumerate(sorted_test_steps):
                    progress.start(part.id, f"test {test_step_idx + 1}/{total_test_steps} {test_step.id}")
                    test_step_success = False
                    test_step_result = None

                    for test_attempt in range(max_test_retries + 1):
                        suffix = f":retry_{test_attempt}" if test_attempt > 0 else ""
                        test_sub_task_id = f"{task_id}:test_impl:{part.id}:{test_step.id}{suffix}"
                        test_target_files = test_step.target_files or test_affected
                        temp_plan_path = _write_temp_plan(test_target_files, tmp_dir)

                        try:
                            test_impl_context = run_pipeline(
                                raw_task=test_step.description,
                                repo_path=repo_path,
                                stage_names=stage_names,
                                budget=impl_budget,
                                mode="implement",
                                task_id=test_sub_task_id,
                                config=config,
                                plan_artifact_path=temp_plan_path,
                                trace_logger=trace_logger,
                            )

                            with LoggedLLMClient(coding_config) as test_llm:
                                _active_llm = test_llm
                                _active_llm_task_id = test_sub_task_id
                                try:
                                    test_step_result = execute_test_implement(
                                        test_impl_context, test_step, test_llm,
                                        test_plan=test_plan,
                                        cumulative_diff=cumulative_diff or None,
                                    )
                                finally:
                                    ti_pt, ti_ct, ti_ms = _flush_llm_calls(
                                        test_llm, raw_conn, test_sub_task_id,
                                        "execute_test_implement", "execute_test_implement",
                                        trace_logger,
                                    )

                            ti_task_run_id = _get_task_run_id(raw_conn, test_sub_task_id)

                            attempt_id = insert_run_attempt(
                                raw_conn, ti_task_run_id, test_attempt + 1,
                                ti_pt, ti_ct, ti_ms,
                                test_step_result.raw_response,
                                False,
                            )
                            raw_conn.commit()

                            ti_pass_id = insert_orchestrator_pass(
                                raw_conn, orch_run_id, ti_task_run_id, "test_implement", sequence_order,
                                part_id=part.id, step_id=test_step.id,
                            )
                            raw_conn.commit()
                            sequence_order += 1

                            # Validation failures return success=False
                            test_patch_result = apply_edits(test_step_result.edits, repo_path)
                            if not test_patch_result.success:
                                raise RuntimeError(f"Test patch validation failed: {test_patch_result.error_info}")

                            update_run_attempt_patch(raw_conn, attempt_id, True)
                            raw_conn.commit()

                            test_step_success = True
                            test_patch_results.append(test_patch_result)
                            pass_results.append(PassResult(
                                pass_type="test_implement", task_run_id=ti_task_run_id,
                                success=True, artifact=test_step_result,
                            ))
                            _record_note(
                                category="status",
                                module="test_implement",
                                title=f"Test step applied: {part.id}:{test_step.id}",
                                content="Test implementation patch applied successfully.",
                                related_files=test_step.target_files or test_affected,
                            )
                            break

                        except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                            logger.error("Test step implement failed for %s:%s: %s", part.id, test_step.id, e)
                            _record_note(
                                category="failure",
                                module="test_implement",
                                title=f"Test step failed: {part.id}:{test_step.id}",
                                content=f"Attempt {test_attempt + 1}/{max_test_retries + 1}: {e}",
                                related_files=test_step.target_files or test_affected,
                            )
                            insert_orchestrator_pass(
                                raw_conn, orch_run_id, None, "test_implement", sequence_order,
                                part_id=part.id, step_id=test_step.id,
                            )
                            raw_conn.commit()
                            sequence_order += 1
                            pass_results.append(PassResult(
                                pass_type="test_implement", task_run_id=None, success=False,
                            ))
                            # Continue to next retry attempt (don't break the loop)

                    progress.done("ok" if test_step_success else "FAILED")
                    step_key = f"{part.id}:test:{test_step.id}"
                    step_final_outcomes[step_key] = test_step_success

                    if test_step_success and test_step_result:
                        cumulative_diff, commit_sha = _update_cumulative_diff(
                            git, cumulative_diff, test_step_result.edits,
                            f"cra: {part.id}:test:{test_step.id} — {test_step.description}",
                            max_diff_chars,
                        )
                        if commit_sha is not None:
                            update_orchestrator_pass_sha(raw_conn, ti_pass_id, commit_sha)
                            raw_conn.commit()
                        set_state(session_conn, f"test_step_result:{part.id}:{test_step.id}", {
                            "success": True, "edits_count": len(test_step_result.edits),
                        })
            else:
                reasons: list[str] = []
                if not all_code_steps_ok:
                    reasons.append("code steps not all successful")
                if not cumulative_diff:
                    reasons.append("no cumulative diff")
                if test_plan is None and all_code_steps_ok and cumulative_diff:
                    reasons.append("test plan failed or was not generated")
                _record_note(
                    category="status",
                    module="test_plan",
                    title=f"Testing phase skipped: {part.id}",
                    content=f"Skipped because {', '.join(reasons)}.",
                    related_files=part.affected_files,
                )

            # --- VALIDATION (code + doc + tests together) ---
            validation = None
            if code_patch_results or doc_patch_results or test_patch_results:
                # We need an attempt_id for validation logging. Use the last
                # code step's attempt_id if available.
                last_attempt_id = raw_conn.execute(
                    "SELECT id FROM run_attempts ORDER BY id DESC LIMIT 1"
                ).fetchone()
                if last_attempt_id is not None:
                    val_attempt_id = last_attempt_id["id"]
                else:
                    # No run_attempts yet (scaffold flow). Create one for validation FK.
                    val_task_run_id = insert_task_run(
                        raw_conn, f"{task_id}:validation:{part.id}",
                        str(repo_path), "validation",
                        ctx.coding_config.model, ctx.coding_config.context_window,
                        config.get("budget", {}).get("reserved_tokens", 0),
                        "validation",
                    )
                    val_attempt_id = insert_run_attempt(
                        raw_conn, val_task_run_id,
                        1, None, None, 0, "", True,
                    )
                    raw_conn.commit()

                validation = run_validation(repo_path, config, raw_conn, val_attempt_id)

                if not validation.success:
                    _record_note(
                        category="failure",
                        module="validation",
                        title=f"Validation failed, rollback triggered: {part.id}",
                        content=validation.test_output or "Validation failed; part rolled back.",
                    )
                    _rollback_part(
                        git=git, repo_path=repo_path,
                        part_id=part.id, part_start_sha=part_start_sha,
                        code_patches=code_patch_results,
                        doc_patches=doc_patch_results,
                        test_patches=test_patch_results,
                        raw_conn=raw_conn, task_id=task_id,
                    )

                    # Mark all steps for this part as failed since validation failed
                    for key in list(step_final_outcomes):
                        if key.startswith(f"{part.id}:"):
                            if step_final_outcomes[key]:
                                step_final_outcomes[key] = False
                                steps_completed -= 1
                else:
                    _record_note(
                        category="status",
                        module="validation",
                        title=f"Validation succeeded: {part.id}",
                        content="Validation passed for code, docs, and tests in this part.",
                    )

            parts_completed += 1
            _record_note(
                category="status",
                module="orchestrator",
                title=f"Part completed: {part.id}",
                content="Part execution reached completion checkpoint.",
                related_files=part.affected_files,
            )

        # Determine final status from per-step final outcomes (not individual attempts)
        if not step_final_outcomes:
            status = "failed"
        elif all(step_final_outcomes.values()):
            status = "complete"
        elif any(step_final_outcomes.values()):
            status = "partial"
        else:
            status = "failed"

        if working_doc_is_enabled:
            try:
                working_doc_result = assemble_working_doc(
                    session_conn,
                    task_id,
                    task,
                    repo_path,
                    status=status,
                )
                set_state(session_conn, "working_doc", working_doc_result.to_dict())
                working_doc_path = working_doc_result.output_path
            except Exception as working_doc_exc:
                raise RuntimeError(
                    f"Working doc assembly failed for task {task_id}: {working_doc_exc}"
                ) from working_doc_exc

        _finalize_orchestrator_run(
            raw_conn,
            orch_run_id,
            status,
            error_message=error_msg,
            total_parts=total_parts or None,
            total_steps=all_steps_count,
            parts_completed=parts_completed,
            steps_completed=steps_completed,
        )
        ctx.finalized = True

        if report_on_complete and status in ("complete", "partial"):
            progress.start("report", "generating")
            try:
                insert_audit_event(
                    raw_conn,
                    component="report",
                    event_type="generation_started",
                    task_id=task_id,
                )
                raw_conn.commit()
                report_result = generate_report(
                    repo_path=repo_path,
                    target_task_id=task_id,
                    config=config,
                    trace_logger=trace_logger,
                )
                report_dir = repo_path / ".clean_room" / "reports" / task_id
                report_dir.mkdir(parents=True, exist_ok=True)
                report_path = report_dir / "paper.md"
                report_path.write_text(report_result.content, encoding="utf-8")
                report_id = report_result.report_id
                insert_audit_event(
                    raw_conn,
                    component="report",
                    event_type="generation_succeeded",
                    task_id=task_id,
                    item_path=str(report_path),
                    detail=f"report_id={report_id}",
                )
                raw_conn.commit()
                progress.done()
            except Exception as report_exc:
                progress.done("FAILED")
                try:
                    insert_audit_event(
                        raw_conn,
                        component="report",
                        event_type="generation_failed",
                        task_id=task_id,
                        detail=str(report_exc),
                    )
                    raw_conn.commit()
                except Exception as audit_exc:
                    logger.warning("Failed to write report failure audit event: %s", audit_exc)
                logger.warning("Report generation failed: %s", report_exc)

        progress.total()

    except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
        logger.error("Orchestrator failed: %s", e)
        status = "failed"
        error_msg = str(e)
        # Flush any unflushed LLM calls so failed passes still produce training data.
        if _active_llm is not None and _active_llm.calls:
            try:
                _flush_llm_calls(
                    _active_llm, raw_conn, _active_llm_task_id or task_id,
                    "execute_plan", "execute_plan_failed", trace_logger,
                )
            except Exception as flush_exc:
                logger.warning("Failed to flush LLM calls on error: %s", flush_exc)

    finally:
        _cleanup_orchestrator(
            ctx, status,
            error_message=error_msg,
            cumulative_diff=cumulative_diff,
            parts_completed=parts_completed,
            steps_completed=steps_completed,
            total_steps=all_steps_count,
        )

    return OrchestratorResult(
        task_id=task_id,
        status=status,
        parts_completed=parts_completed,
        steps_completed=steps_completed,
        cumulative_diff=cumulative_diff,
        pass_results=pass_results,
        working_doc_path=working_doc_path,
        report_id=report_id,
    )


def run_single_pass(
    task: str,
    repo_path: Path,
    config: dict,
    *,
    plan_path: Path,
    trace_logger: "TraceLogger | None" = None,
) -> OrchestratorResult:
    """Run a single atomic implement pass from a pre-computed plan.

    Creates orchestrator_run/pass DB records and session DB matching
    the full orchestrator path (T67).
    """
    ctx = _init_orchestrator(task, repo_path, config, trace_logger, needs_reasoning=False)

    # Unpack context
    task_id = ctx.task_id
    raw_conn = ctx.raw_conn
    session_conn = ctx.session_conn
    git = ctx.git
    orch_run_id = ctx.orch_run_id
    stage_names = ctx.stage_names
    impl_budget = ctx.impl_budget
    coding_config = ctx.coding_config
    max_retries = ctx.max_retries
    max_diff_chars = ctx.max_diff_chars
    doc_pass_enabled = ctx.doc_pass_enabled
    pass_results = ctx.pass_results
    working_doc_is_enabled = working_doc_enabled(config)
    report_on_complete = report_on_completion_enabled(config)
    language_policy = resolve_project_language_policy(config)
    enforce_single_language = language_policy["enforce_single_language"]
    primary_language = language_policy["primary_language"]

    # Load plan artifact
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    artifact = PlanArtifact.from_dict(plan_data)

    # Create a synthetic step from the plan
    target_files = [f["path"] if isinstance(f, dict) else f for f in artifact.affected_files]
    step = PlanStep(
        id="single_pass",
        description=artifact.task_summary,
        target_files=target_files,
    )

    cumulative_diff = ""
    last_validation = None
    status = "failed"
    error_msg: str | None = None
    steps_completed = 0
    sequence_order = 0
    working_doc_path: str | None = None
    report_id: int | None = None
    _active_llm: LoggedLLMClient | None = None
    _active_llm_task_id: str | None = None

    def _record_note(
        *,
        category: str,
        module: str,
        title: str,
        content: str,
        related_files: list[str] | None = None,
    ) -> None:
        try:
            capture_note(
                session_conn,
                category=category,
                module=module,
                title=title,
                content=content,
                related_files=related_files or [],
            )
        except Exception as note_exc:
            logger.warning("Failed to capture working-doc note: %s", note_exc)

    try:
        _validate_target_files_language_policy(
            target_files=target_files,
            primary_language=primary_language,
            enforce_single_language=enforce_single_language,
            context_label="single-pass plan artifact",
        )

        for attempt in range(max_retries + 1):
            suffix = f":retry_{attempt}" if attempt > 0 else ""
            sub_task_id = f"{task_id}:impl{suffix}"

            context = run_pipeline(
                raw_task=task,
                repo_path=repo_path,
                stage_names=stage_names,
                budget=impl_budget,
                mode="implement",
                task_id=sub_task_id,
                config=config,
                plan_artifact_path=plan_path,
                trace_logger=trace_logger,
            )

            with LoggedLLMClient(coding_config) as impl_llm:
                _active_llm = impl_llm
                _active_llm_task_id = sub_task_id
                try:
                    step_result = execute_implement(
                        context, step, impl_llm,
                        failure_context=last_validation,
                    )
                finally:
                    impl_pt, impl_ct, impl_ms = _flush_llm_calls(
                        impl_llm, raw_conn, sub_task_id,
                        "execute_implement", "execute_implement",
                        trace_logger,
                    )

            impl_task_run_id = _get_task_run_id(raw_conn, sub_task_id)

            # Log run_attempt with actual token counts (T40) and
            # patch_applied=False; updated after apply succeeds (T27).
            attempt_id = insert_run_attempt(
                raw_conn, impl_task_run_id, attempt + 1,
                impl_pt, impl_ct, impl_ms,
                step_result.raw_response,
                False,
            )
            raw_conn.commit()

            # T67: Log orchestrator_pass for each attempt
            sp_pass_id = insert_orchestrator_pass(
                raw_conn, orch_run_id, impl_task_run_id, "step_implement", sequence_order,
                step_id="single_pass",
            )
            raw_conn.commit()
            sequence_order += 1

            # execute_implement always returns success=True or raises ValueError
            assert step_result.success, "execute_implement must return success=True or raise"

            patch_result = apply_edits(step_result.edits, repo_path)
            if not patch_result.success:
                _record_note(
                    category="failure",
                    module="single_pass",
                    title="Single-pass patch application failed",
                    content=patch_result.error_info or "Patch validation failed.",
                    related_files=step.target_files,
                )
                pass_results.append(PassResult(
                    pass_type="step_implement", task_run_id=impl_task_run_id,
                    success=False, artifact=step_result,
                ))
                continue

            # Patch actually applied — update the DB record (T27)
            update_run_attempt_patch(raw_conn, attempt_id, True)
            raw_conn.commit()

            doc_patch_results: list[PatchResult] = []
            if doc_pass_enabled and patch_result.files_modified:
                try:
                    doc_model_config = ctx.router.resolve("reasoning", stage_name="documentation")
                    with LoggedLLMClient(doc_model_config) as doc_llm:
                        _active_llm = doc_llm
                        _active_llm_task_id = f"{task_id}:doc:single_pass:{attempt}"
                        try:
                            doc_patch_results = run_documentation_pass(
                                patch_result.files_modified,
                                repo_path,
                                task,
                                "Single-pass documentation refinement",
                                doc_llm,
                                doc_model_config,
                                context.environment_brief or None,
                            )
                        finally:
                            _flush_llm_calls(
                                doc_llm, raw_conn, f"{task_id}:doc:single_pass:{attempt}",
                                "documentation", "documentation",
                                trace_logger,
                            )
                    pass_results.append(PassResult(
                        pass_type="documentation",
                        success=True,
                    ))
                except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
                    logger.warning("Documentation pass failed for single pass: %s", e)
                    pass_results.append(PassResult(
                        pass_type="documentation",
                        success=False,
                    ))

            last_validation = run_validation(repo_path, config, raw_conn, attempt_id)

            if last_validation.success:
                cumulative_diff, commit_sha = _update_cumulative_diff(
                    git, cumulative_diff, step_result.edits,
                    "cra: single_pass", max_diff_chars,
                )
                if commit_sha is not None:
                    update_orchestrator_pass_sha(raw_conn, sp_pass_id, commit_sha)
                    raw_conn.commit()
                pass_results.append(PassResult(
                    pass_type="step_implement", task_run_id=impl_task_run_id,
                    success=True, artifact=step_result,
                ))
                _record_note(
                    category="status",
                    module="single_pass",
                    title="Single-pass validation succeeded",
                    content="Implementation patch applied and validation passed.",
                    related_files=step.target_files,
                )
                status = "complete"
                steps_completed = 1
                break
            else:
                if git is not None:
                    git.rollback_part()
                else:
                    for doc_patch_result in reversed(doc_patch_results):
                        rollback_edits(doc_patch_result, repo_path)
                    rollback_edits(patch_result, repo_path)
                # A6: mark this attempt as rolled back
                update_run_attempt_patch(raw_conn, attempt_id, False)
                raw_conn.commit()
                pass_results.append(PassResult(
                    pass_type="step_implement", task_run_id=impl_task_run_id,
                    success=False, artifact=step_result,
                ))
                _record_note(
                    category="failure",
                    module="single_pass",
                    title="Single-pass validation failed",
                    content=last_validation.test_output or "Validation failed; patch rolled back.",
                    related_files=step.target_files,
                )

        if working_doc_is_enabled:
            try:
                working_doc_result = assemble_working_doc(
                    session_conn,
                    task_id,
                    task,
                    repo_path,
                    status=status,
                )
                set_state(session_conn, "working_doc", working_doc_result.to_dict())
                working_doc_path = working_doc_result.output_path
            except Exception as working_doc_exc:
                raise RuntimeError(
                    f"Working doc assembly failed for task {task_id}: {working_doc_exc}"
                ) from working_doc_exc

        _finalize_orchestrator_run(
            raw_conn,
            orch_run_id,
            status,
            error_message=error_msg,
            total_parts=1,
            total_steps=1,
            parts_completed=1 if steps_completed else 0,
            steps_completed=steps_completed,
        )
        ctx.finalized = True

        if report_on_complete and status in ("complete", "partial"):
            try:
                insert_audit_event(
                    raw_conn,
                    component="report",
                    event_type="generation_started",
                    task_id=task_id,
                )
                raw_conn.commit()
                report_result = generate_report(
                    repo_path=repo_path,
                    target_task_id=task_id,
                    config=config,
                    trace_logger=trace_logger,
                )
                report_dir = repo_path / ".clean_room" / "reports" / task_id
                report_dir.mkdir(parents=True, exist_ok=True)
                report_path = report_dir / "paper.md"
                report_path.write_text(report_result.content, encoding="utf-8")
                report_id = report_result.report_id
                insert_audit_event(
                    raw_conn,
                    component="report",
                    event_type="generation_succeeded",
                    task_id=task_id,
                    item_path=str(report_path),
                    detail=f"report_id={report_id}",
                )
                raw_conn.commit()
            except Exception as report_exc:
                try:
                    insert_audit_event(
                        raw_conn,
                        component="report",
                        event_type="generation_failed",
                        task_id=task_id,
                        detail=str(report_exc),
                    )
                    raw_conn.commit()
                except Exception as audit_exc:
                    logger.warning("Failed to write report failure audit event: %s", audit_exc)
                logger.warning("Report generation failed: %s", report_exc)

    except (ValueError, RuntimeError, OSError, httpx.HTTPError) as e:
        logger.error("Single pass failed: %s", e)
        status = "failed"
        error_msg = str(e)
        # Flush any unflushed LLM calls so failed passes still produce training data.
        if _active_llm is not None and _active_llm.calls:
            try:
                _flush_llm_calls(
                    _active_llm, raw_conn, _active_llm_task_id or task_id,
                    "execute_implement", "execute_implement_failed", trace_logger,
                )
            except Exception as flush_exc:
                logger.warning("Failed to flush LLM calls on error: %s", flush_exc)

    finally:
        _cleanup_orchestrator(
            ctx, status,
            error_message=error_msg,
            cumulative_diff=cumulative_diff,
            parts_completed=1 if steps_completed else 0,
            steps_completed=steps_completed,
            total_parts=1,
            total_steps=1,
        )

    return OrchestratorResult(
        task_id=task_id,
        status=status,
        parts_completed=1 if steps_completed else 0,
        steps_completed=steps_completed,
        cumulative_diff=cumulative_diff,
        pass_results=pass_results,
        working_doc_path=working_doc_path,
        report_id=report_id,
    )

