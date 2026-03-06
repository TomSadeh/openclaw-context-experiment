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
    insert_report_revision,
)
from clean_room_agent.llm.client import LoggedLLMClient
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.report.common_stages import (
    complete_stage as _complete_stage,
    extract_json_object as _extract_json_object,
    is_scoped_task_id as _is_scoped_task_id,
    log_audit_event as _log_audit_event,
    prompt_fits as _prompt_fits,
)
from clean_room_agent.report.citations import (
    CitationResolver,
    REQUIRED_REPORT_HEADINGS,
    parse_citations,
    validate_citations_with_resolver,
    validate_mandatory_section_citation_coverage,
    validate_report_structure,
)
from clean_room_agent.report.dataclasses import ReportResult, ReportSection
from clean_room_agent.report.preflight import run_report_preflight
from clean_room_agent.report.prompts import SYSTEM_PROMPTS

logger = logging.getLogger(__name__)
_CONTEXT_PACKAGE_SCHEMA_VERSION = 1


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
    model = router.resolve("reasoning", stage_name="report")
    report_task_id = f"report:{target_task_id}:{uuid.uuid4().hex[:8]}"

    raw_conn = get_connection("raw", repo_path=repo_path)
    resolver = _SqliteCitationResolver(raw_conn)
    try:
        summary = _load_work_summary(raw_conn, target_task_id)
        context_package = _load_latest_context_package(raw_conn, target_task_id)

        section_citations = _build_section_citations(raw_conn, target_task_id)

        with LoggedLLMClient(model) as llm:
            section_names = list(REQUIRED_REPORT_HEADINGS)
            sections = _draft_sections(
                llm, model, raw_conn, resolver, report_task_id, target_task_id, section_names,
                summary, section_citations, trace_logger,
            )
            # Assembly is deterministic: headings from REQUIRED_REPORT_HEADINGS,
            # citations from _build_section_citations. No coherence revision —
            # a 2B model rewriting the full paper loses headings and citations.
            content = _assemble_report(sections)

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
        WHERE task_id = ? OR task_id LIKE ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (target_task_id, f"{target_task_id}:%"),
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


# -- Deterministic citation injection --
# The engine queries the raw DB for evidence rows scoped to the target task,
# then appends citation lines to each section.  The model never sees citation
# syntax — it just writes prose.

# Maps each mandatory-citation section to the raw DB tables that provide evidence.
_SECTION_EVIDENCE_TABLES: dict[str, list[str]] = {
    "Problem Statement": ["task_runs"],
    "Methodology": ["retrieval_decisions", "orchestrator_passes"],
    "Results": ["task_runs", "run_attempts", "validation_results"],
}


def _build_section_citations(raw_conn, target_task_id: str) -> dict[str, str]:
    """Query raw DB and build citation lines for each mandatory section.

    Returns a dict mapping section name to a markdown evidence line like:
      "Evidence: [@raw:task_runs:1], [@raw:task_runs:2]"
    Sections with no matching rows get an empty string (no citations injected).
    """
    scope_clause = "task_id = ? OR task_id LIKE ?"
    scope_params = (target_task_id, f"{target_task_id}:%")

    result: dict[str, str] = {}
    for section_name, tables in _SECTION_EVIDENCE_TABLES.items():
        refs: list[str] = []
        for table in tables:
            # Not all tables have task_id directly — route by table.
            if table in ("task_runs", "retrieval_decisions"):
                rows = raw_conn.execute(
                    f"SELECT id FROM {table} WHERE {scope_clause} ORDER BY id",
                    scope_params,
                ).fetchall()
            elif table == "orchestrator_passes":
                rows = raw_conn.execute(
                    f"SELECT op.id FROM orchestrator_passes op "
                    f"JOIN orchestrator_runs orr ON orr.id = op.orchestrator_run_id "
                    f"WHERE orr.{scope_clause} ORDER BY op.id",
                    scope_params,
                ).fetchall()
            elif table == "run_attempts":
                rows = raw_conn.execute(
                    f"SELECT ra.id FROM run_attempts ra "
                    f"JOIN task_runs tr ON tr.id = ra.task_run_id "
                    f"WHERE tr.{scope_clause} ORDER BY ra.id",
                    scope_params,
                ).fetchall()
            elif table == "validation_results":
                rows = raw_conn.execute(
                    f"SELECT vr.id FROM validation_results vr "
                    f"JOIN run_attempts ra ON ra.id = vr.attempt_id "
                    f"JOIN task_runs tr ON tr.id = ra.task_run_id "
                    f"WHERE tr.{scope_clause} ORDER BY vr.id",
                    scope_params,
                ).fetchall()
            else:
                rows = []

            for row in rows:
                refs.append(f"[@raw:{table}:{row['id']}]")

        if refs:
            # Use range notation for consecutive IDs from the same table
            # to keep evidence lines readable.
            result[section_name] = "\n\nEvidence: " + _compact_refs(refs)
        else:
            result[section_name] = ""
    return result


def _compact_refs(refs: list[str]) -> str:
    """Collapse consecutive IDs into range notation.

    [@raw:t:1], [@raw:t:2], [@raw:t:3], [@raw:t:5] → [@raw:t:1-3], [@raw:t:5]
    """
    import re
    # Group by table
    groups: dict[str, list[int]] = {}
    for ref in refs:
        m = re.match(r"\[@raw:(\w+):(\d+)\]", ref)
        if not m:
            continue
        table, rid = m.group(1), int(m.group(2))
        groups.setdefault(table, []).append(rid)

    parts: list[str] = []
    for table, ids in groups.items():
        ids.sort()
        # Build ranges
        i = 0
        while i < len(ids):
            start = ids[i]
            end = start
            while i + 1 < len(ids) and ids[i + 1] == end + 1:
                end = ids[i + 1]
                i += 1
            if start == end:
                parts.append(f"[@raw:{table}:{start}]")
            else:
                parts.append(f"[@raw:{table}:{start}..{end}]")
            i += 1
    return ", ".join(parts)


def _draft_sections(
    llm: LoggedLLMClient,
    model,
    raw_conn,
    resolver: CitationResolver,
    report_task_id: str,
    target_task_id: str,
    section_names: list[str],
    summary: str,
    section_citations: dict[str, str],
    trace_logger,
) -> list[ReportSection]:
    sections: list[ReportSection] = []
    prior_sections: list[dict] = []
    for section_name in section_names:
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
            "Write the body text for this section only. "
            "Do NOT include the section heading — it is added automatically. "
            "Do not include citations — they are added automatically. "
            "Output only the prose content."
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
                "Write markdown body text for this section only. "
                "Do not include citations — they will be added automatically."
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
        content = _strip_echoed_heading(content, section_name)

        # Deterministic citation injection: engine appends evidence refs.
        citation_suffix = section_citations.get(section_name, "")
        if citation_suffix:
            content = content.rstrip() + citation_suffix

        refs = parse_citations(content)
        sections.append(
            ReportSection(
                heading=section_name,
                content=content,
                citations=[r.to_dict() for r in refs],
                retries=0,
                status="complete",
            )
        )
        prior_sections.append({"heading": section_name, "content": content})
    return sections


def _strip_echoed_heading(content: str, heading: str) -> str:
    """Strip leading '# Heading' line if the model echoed it despite instructions."""
    stripped = content.lstrip()
    prefix = f"# {heading}"
    if stripped.startswith(prefix):
        rest = stripped[len(prefix):]
        if not rest or rest[0] in ("\n", "\r"):
            return rest.lstrip("\n\r")
    return content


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


def _log_report_audit(raw_conn, target_task_id: str, event_type: str, detail: str) -> None:
    _log_audit_event(
        raw_conn,
        component="report_orchestrator",
        task_id=target_task_id,
        event_type=event_type,
        detail=detail,
    )
