"""Report generation orchestrator (`cra report`)."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path

from clean_room_agent.config import require_config_section, require_models_config
from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.raw_queries import (
    insert_audit_event,
    insert_report_revision,
    insert_retrieval_llm_call,
)
from clean_room_agent.llm.client import LoggedLLMClient
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.report.citations import (
    CitationCoverageError,
    CitationResolver,
    parse_citations,
    validate_citations_with_resolver,
    validate_mandatory_section_citation_coverage,
    validate_report_structure,
)
from clean_room_agent.report.dataclasses import ReportResult, ReportSection
from clean_room_agent.report.preflight import run_report_preflight
from clean_room_agent.report.prompts import SYSTEM_PROMPTS
from clean_room_agent.token_estimation import validate_prompt_budget

logger = logging.getLogger(__name__)
_CONTEXT_PACKAGE_SCHEMA_VERSION = 1
_DEFAULT_MAX_SECTION_REVISION_ROUNDS = 2
_DEFAULT_MAX_COHERENCE_REVISION_ROUNDS = 1


class _SqliteCitationResolver(CitationResolver):
    """Citation resolver backed by raw sqlite connection."""

    def __init__(self, conn):
        self._conn = conn

    def row_exists(self, table: str, row_id: int) -> bool:
        row = self._conn.execute(f"SELECT 1 FROM {table} WHERE id = ?", (row_id,)).fetchone()
        return row is not None

    def row_scopes_to_task(self, table: str, row_id: int, target_task_id: str) -> bool:
        if table == "task_runs":
            row = self._conn.execute("SELECT task_id FROM task_runs WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                return False
            return _is_scoped_task_id(target_task_id, row["task_id"])
        if table in ("retrieval_llm_calls", "retrieval_decisions", "audit_events", "context_packages"):
            row = self._conn.execute(f"SELECT task_id FROM {table} WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                return False
            task_id = row["task_id"]
            if task_id is None:
                return False
            return _is_scoped_task_id(target_task_id, task_id)
        if table == "run_attempts":
            row = self._conn.execute(
                """
                SELECT tr.task_id
                FROM run_attempts ra
                JOIN task_runs tr ON tr.id = ra.task_run_id
                WHERE ra.id = ?
                """,
                (row_id,),
            ).fetchone()
            if row is None:
                return False
            return _is_scoped_task_id(target_task_id, row["task_id"])
        if table == "validation_results":
            row = self._conn.execute(
                """
                SELECT tr.task_id
                FROM validation_results vr
                JOIN run_attempts ra ON ra.id = vr.attempt_id
                JOIN task_runs tr ON tr.id = ra.task_run_id
                WHERE vr.id = ?
                """,
                (row_id,),
            ).fetchone()
            if row is None:
                return False
            return _is_scoped_task_id(target_task_id, row["task_id"])
        if table == "orchestrator_runs":
            row = self._conn.execute("SELECT task_id FROM orchestrator_runs WHERE id = ?", (row_id,)).fetchone()
            if row is None:
                return False
            return row["task_id"] == target_task_id
        if table == "orchestrator_passes":
            row = self._conn.execute(
                """
                SELECT o.task_id
                FROM orchestrator_passes p
                JOIN orchestrator_runs o ON o.id = p.orchestrator_run_id
                WHERE p.id = ?
                """,
                (row_id,),
            ).fetchone()
            if row is None:
                return False
            return row["task_id"] == target_task_id
        raise RuntimeError(f"Unsupported citation table for scoping: {table}")


def generate_report(
    repo_path: Path,
    target_task_id: str,
    config: dict,
    trace_logger=None,
) -> ReportResult:
    """Generate a report for a task and persist it in raw DB."""
    run_report_preflight(repo_path, target_task_id)
    report_cfg = require_config_section(config, "report")
    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    model = router.resolve("reasoning", stage_name="report_outline")
    report_task_id = f"report:{target_task_id}:{uuid.uuid4().hex[:8]}"
    section_rounds_cfg = report_cfg.get("max_section_revision_rounds")
    if section_rounds_cfg is None:
        max_section_retries = _DEFAULT_MAX_SECTION_REVISION_ROUNDS
    else:
        max_section_retries = int(section_rounds_cfg)
    coherence_rounds_cfg = report_cfg.get("max_coherence_revision_rounds")
    if coherence_rounds_cfg is None:
        max_coherence_retries = _DEFAULT_MAX_COHERENCE_REVISION_ROUNDS
    else:
        max_coherence_retries = int(coherence_rounds_cfg)
    if max_section_retries < 0:
        raise RuntimeError("report.max_section_revision_rounds must be >= 0")
    if max_coherence_retries < 0:
        raise RuntimeError("report.max_coherence_revision_rounds must be >= 0")

    raw_conn = get_connection("raw", repo_path=repo_path)
    resolver = _SqliteCitationResolver(raw_conn)
    try:
        summary = _load_work_summary(raw_conn, target_task_id)
        context_package = _load_latest_context_package(raw_conn, target_task_id)

        with LoggedLLMClient(model) as llm:
            section_names = _generate_outline(
                llm, model, raw_conn, report_task_id, summary, trace_logger
            )
            sections = _draft_sections(
                llm, model, raw_conn, resolver, report_task_id, target_task_id, section_names,
                summary, max_section_retries, trace_logger,
            )
            content = _assemble_report(sections)

            # Coherence pass with bounded configurable revision rounds.
            coherence_round = 0
            while True:
                coherence_prompt = (
                    "Full report markdown:\n\n"
                    f"{content}\n\n"
                    "Return PASS if coherent and complete; else FAIL: <issues>"
                )
                coherence = _complete_stage(
                    llm, raw_conn, report_task_id, model.model, "coherence_review",
                    SYSTEM_PROMPTS["coherence_review"], coherence_prompt, trace_logger,
                )
                if not coherence.strip().upper().startswith("FAIL:"):
                    break
                _log_report_audit(
                    raw_conn, target_task_id, "coherence_failure",
                    f"coherence_round={coherence_round} issues: {coherence}",
                )
                if coherence_round >= max_coherence_retries:
                    break
                revision_prompt = (
                    "Revise this report to resolve these issues.\n"
                    f"Issues:\n{coherence}\n\nReport:\n{content}"
                )
                content = _complete_stage(
                    llm, raw_conn, report_task_id, model.model, "report_revision",
                    SYSTEM_PROMPTS["report_revision"], revision_prompt, trace_logger,
                )
                coherence_round += 1

        validate_report_structure(content)
        refs = parse_citations(content)
        validate_mandatory_section_citation_coverage(content, refs)
        validate_citations_with_resolver(refs, target_task_id, resolver)
        citations_json = json.dumps([ref.to_dict() for ref in refs], separators=(",", ":"))

        status = "complete"
        for section in sections:
            if section.status != "complete":
                status = "partial"
                break

        report_id = insert_report_revision(
            raw_conn,
            task_id=target_task_id,
            context_package_id=context_package["id"],
            context_package_sha256=context_package["package_sha256"],
            content=content,
            citations_json=citations_json,
            status=status,
        )
        raw_conn.commit()
        return ReportResult(
            report_id=report_id,
            task_id=target_task_id,
            report_task_id=report_task_id,
            status=status,
            content=content,
            citations_json=citations_json,
            context_package_id=context_package["id"],
            context_package_sha256=context_package["package_sha256"],
        )
    finally:
        raw_conn.close()


def _load_work_summary(raw_conn, target_task_id: str) -> str:
    rows = raw_conn.execute(
        """
        SELECT
          (SELECT COUNT(*) FROM task_runs WHERE task_id = ? OR task_id LIKE ?) AS task_runs_count,
          (SELECT COUNT(*) FROM run_attempts ra JOIN task_runs tr ON tr.id = ra.task_run_id
             WHERE tr.task_id = ? OR tr.task_id LIKE ?) AS run_attempts_count,
          (SELECT COUNT(*) FROM validation_results vr
             JOIN run_attempts ra ON ra.id = vr.attempt_id
             JOIN task_runs tr ON tr.id = ra.task_run_id
             WHERE tr.task_id = ? OR tr.task_id LIKE ?) AS validation_results_count,
          (SELECT COUNT(*) FROM retrieval_decisions
             WHERE task_id = ? OR task_id LIKE ?) AS retrieval_decisions_count,
          (SELECT COUNT(*) FROM retrieval_llm_calls
             WHERE task_id = ? OR task_id LIKE ?) AS retrieval_llm_calls_count,
          (SELECT COUNT(*) FROM audit_events
             WHERE task_id = ? OR task_id LIKE ?) AS audit_events_count
        """,
        (
            target_task_id, f"{target_task_id}:%",
            target_task_id, f"{target_task_id}:%",
            target_task_id, f"{target_task_id}:%",
            target_task_id, f"{target_task_id}:%",
            target_task_id, f"{target_task_id}:%",
            target_task_id, f"{target_task_id}:%",
        ),
    ).fetchone()
    return (
        f"Target task_id scope: {target_task_id}\n"
        f"task_runs={rows['task_runs_count']}\n"
        f"run_attempts={rows['run_attempts_count']}\n"
        f"validation_results={rows['validation_results_count']}\n"
        f"retrieval_decisions={rows['retrieval_decisions_count']}\n"
        f"retrieval_llm_calls={rows['retrieval_llm_calls_count']}\n"
        f"audit_events={rows['audit_events_count']}\n"
    )


def _load_latest_context_package(raw_conn, target_task_id: str):
    row = raw_conn.execute(
        """
        SELECT id, task_run_id, schema_version, package_json, package_sha256
        FROM context_packages
        WHERE task_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (target_task_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(
            f"No context_packages row found for task_id={target_task_id!r}"
        )
    if row["schema_version"] != _CONTEXT_PACKAGE_SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported context_package schema_version={row['schema_version']} "
            f"(expected {_CONTEXT_PACKAGE_SCHEMA_VERSION})"
        )
    digest = hashlib.sha256(row["package_json"].encode("utf-8")).hexdigest()
    if digest != row["package_sha256"]:
        raise RuntimeError(
            f"Context package hash mismatch for id={row['id']}: "
            f"computed={digest}, stored={row['package_sha256']}"
        )
    return row


def _generate_outline(
    llm: LoggedLLMClient,
    model,
    raw_conn,
    report_task_id: str,
    summary: str,
    trace_logger,
) -> list[str]:
    prompt = (
        "Generate JSON outline for this task report.\n"
        "Format: {\"sections\": [\"Abstract\", \"Problem Statement\", \"Methodology\", \"Results\", \"Appendix\"]}\n"
        f"Summary:\n{summary}\n"
    )
    response_text = _complete_stage(
        llm,
        raw_conn,
        report_task_id,
        model.model,
        "report_outline",
        SYSTEM_PROMPTS["report_outline"],
        prompt,
        trace_logger,
        sub_stage="report_outline",
    )
    data = _extract_json_object(response_text)
    if "sections" not in data or not isinstance(data["sections"], list):
        raise RuntimeError("report_outline response missing 'sections' list")
    names: list[str] = []
    for item in data["sections"]:
        if not isinstance(item, str):
            raise RuntimeError("report_outline sections must be strings")
        names.append(item.strip())
    if len(names) == 0:
        raise RuntimeError("report_outline returned zero sections")
    # Enforce required headings deterministically.
    for required in ("Abstract", "Problem Statement", "Methodology", "Results", "Appendix"):
        if required not in names:
            names.append(required)
    return names


def _draft_sections(
    llm: LoggedLLMClient,
    model,
    raw_conn,
    resolver: CitationResolver,
    report_task_id: str,
    target_task_id: str,
    section_names: list[str],
    summary: str,
    max_section_retries: int,
    trace_logger,
) -> list[ReportSection]:
    sections: list[ReportSection] = []
    prior_sections: list[dict] = []
    for section_name in section_names:
        retries = 0
        last_error = ""
        content = ""
        while retries <= max_section_retries:
            prior_blocks = []
            for item in prior_sections:
                prior_blocks.append(
                    f"## {item['heading']}\n{item['content']}\n"
                )
            prior_text = "\n".join(prior_blocks)
            prompt = (
                f"Section: {section_name}\n"
                f"Prior sections:\n{prior_text}\n\n"
                f"Work summary:\n{summary}\n\n"
                "Write markdown body text for this section only."
            )
            if prior_sections and not _prompt_fits(
                prompt,
                SYSTEM_PROMPTS["section_draft"],
                llm.config.context_window,
                llm.config.max_tokens,
                "section_draft",
            ):
                heading_manifest = [
                    {
                        "heading": item["heading"],
                        "content_chars": len(item["content"]),
                    }
                    for item in prior_sections
                ]
                filter_prompt = (
                    f"Target section: {section_name}\n"
                    f"Work summary:\n{summary}\n\n"
                    f"Prior section manifest:\n{json.dumps(heading_manifest, sort_keys=True)}\n"
                )
                filter_response = _complete_stage(
                    llm,
                    raw_conn,
                    report_task_id,
                    model.model,
                    "section_prior_filter",
                    SYSTEM_PROMPTS["section_prior_filter"],
                    filter_prompt,
                    trace_logger,
                    sub_stage=section_name,
                )
                data = _extract_json_object(filter_response)
                selected_headings = data.get("selected_headings")
                if not isinstance(selected_headings, list):
                    raise RuntimeError("section_prior_filter.selected_headings must be a list")
                selected_set = set()
                for heading in selected_headings:
                    if not isinstance(heading, str):
                        raise RuntimeError("section_prior_filter heading entries must be strings")
                    selected_set.add(heading)
                filtered_prior_blocks = []
                for item in prior_sections:
                    if item["heading"] in selected_set:
                        filtered_prior_blocks.append(f"## {item['heading']}\n{item['content']}\n")
                filtered_prior_text = "\n".join(filtered_prior_blocks)
                prompt = (
                    f"Section: {section_name}\n"
                    f"Prior sections:\n{filtered_prior_text}\n\n"
                    f"Work summary:\n{summary}\n\n"
                    "Write markdown body text for this section only."
                )
                if not _prompt_fits(
                    prompt,
                    SYSTEM_PROMPTS["section_draft"],
                    llm.config.context_window,
                    llm.config.max_tokens,
                    "section_draft",
                ):
                    raise RuntimeError(
                        "section_draft prompt still exceeds budget after section_prior_filter selection"
                    )
            content = _complete_stage(
                llm, raw_conn, report_task_id, model.model, "section_draft",
                SYSTEM_PROMPTS["section_draft"], prompt, trace_logger, sub_stage=section_name,
            )

            faithfulness_prompt = (
                f"Section name: {section_name}\n"
                "Evaluate faithfulness against this work summary and citation constraints.\n"
                f"Summary:\n{summary}\n\nSection:\n{content}"
            )
            faithfulness = _complete_stage(
                llm, raw_conn, report_task_id, model.model, "faithfulness_check",
                SYSTEM_PROMPTS["faithfulness_check"], faithfulness_prompt, trace_logger, sub_stage=section_name,
            )

            try:
                refs = parse_citations(content)
                for ref in refs:
                    validate_citations_with_resolver([ref], target_task_id, resolver)
                if section_name in ("Problem Statement", "Methodology", "Results") and not refs:
                    raise CitationCoverageError(f"section {section_name} missing citations")
                if not faithfulness.strip().upper().startswith("PASS"):
                    raise RuntimeError(f"faithfulness_check failed: {faithfulness}")
                sections.append(
                    ReportSection(
                        heading=section_name,
                        content=content,
                        citations=[r.to_dict() for r in refs],
                        retries=retries,
                        status="complete",
                    )
                )
                prior_sections.append({"heading": section_name, "content": content})
                break
            except (
                CitationCoverageError,
                RuntimeError,
                ValueError,
            ) as e:
                last_error = str(e)
                _log_report_audit(
                    raw_conn,
                    target_task_id,
                    "section_retry",
                    f"section={section_name} retry={retries} reason={last_error}",
                )
                retries += 1
                if retries > max_section_retries:
                    sections.append(
                        ReportSection(
                            heading=section_name,
                            content=content,
                            citations=[],
                            retries=retries - 1,
                            status="failed",
                            failure_reason=last_error,
                        )
                    )
                    _log_report_audit(
                        raw_conn,
                        target_task_id,
                        "section_terminal_failure",
                        f"section={section_name} reason={last_error}",
                    )
                    break
        # loop end
    return sections


def _assemble_report(sections: list[ReportSection]) -> str:
    lines: list[str] = []
    for section in sections:
        lines.append(f"# {section.heading}")
        lines.append("")
        lines.append(section.content)
        lines.append("")
        if section.status != "complete":
            lines.append(
                f"_Section status: failed. reason: {section.failure_reason}_"
            )
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def _complete_stage(
    llm: LoggedLLMClient,
    raw_conn,
    report_task_id: str,
    model_name: str,
    stage_name: str,
    system_prompt: str,
    prompt: str,
    trace_logger,
    sub_stage: str | None = None,
) -> str:
    model_cfg = llm.config
    validate_prompt_budget(prompt, system_prompt, model_cfg.context_window, model_cfg.max_tokens, stage_name)
    llm.complete(prompt, system=system_prompt, sub_stage=sub_stage)
    calls = llm.flush()
    if trace_logger is not None:
        trace_logger.log_calls(stage_name, stage_name, calls, model_name)
    if len(calls) != 1:
        raise RuntimeError(f"Expected one LLM call for stage {stage_name}, got {len(calls)}")
    call = calls[0]
    insert_retrieval_llm_call(
        raw_conn,
        report_task_id,
        stage_name,
        model_name,
        call["prompt"],
        call["response"],
        call["prompt_tokens"],
        call["completion_tokens"],
        call["elapsed_ms"],
        stage_name=stage_name,
        system_prompt=call["system"],
        thinking=call.get("thinking"),
        sub_stage=call.get("sub_stage"),
    )
    raw_conn.commit()
    return call["response"]


def _extract_json_object(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise RuntimeError("Expected JSON object in LLM response")
    raw = text[start:end + 1]
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise RuntimeError("Expected JSON object response")
    return data


def _prompt_fits(
    prompt: str,
    system_prompt: str,
    context_window: int,
    max_tokens: int,
    stage_name: str,
) -> bool:
    try:
        validate_prompt_budget(prompt, system_prompt, context_window, max_tokens, stage_name)
    except ValueError:
        return False
    return True


def _is_scoped_task_id(target_task_id: str, row_task_id: str | None) -> bool:
    if row_task_id is None:
        return False
    if row_task_id == target_task_id:
        return True
    return row_task_id.startswith(f"{target_task_id}:")


def _log_report_audit(raw_conn, target_task_id: str, event_type: str, detail: str) -> None:
    insert_audit_event(
        raw_conn,
        component="report_orchestrator",
        event_type=event_type,
        detail=detail,
        task_id=target_task_id,
    )
    raw_conn.commit()
