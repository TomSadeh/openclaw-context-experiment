"""Review orchestrator (`cra review`)."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from clean_room_agent.config import require_config_section, require_models_config
from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.raw_queries import (
    insert_audit_event,
    insert_report_review,
    insert_retrieval_llm_call,
)
from clean_room_agent.db.raw_reads import get_context_package_by_id, get_report_by_id
from clean_room_agent.execute.parsers import parse_implement_response
from clean_room_agent.llm.client import LoggedLLMClient
from clean_room_agent.llm.router import ModelRouter
from clean_room_agent.report.citations import (
    CitationMaterializationMismatchError,
    CitationResolver,
    parse_citations,
    validate_citation_materialization,
    validate_citations_with_resolver,
)
from clean_room_agent.report.dataclasses import ReviewResult
from clean_room_agent.report.preflight import run_review_preflight
from clean_room_agent.report.prompts import SYSTEM_PROMPTS
from clean_room_agent.retrieval.dataclasses import ContextPackage
from clean_room_agent.token_estimation import validate_prompt_budget

_CONTEXT_PACKAGE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class _Divergence:
    reviewer_files: list[str]
    author_files: list[str]
    reviewer_ops: list[tuple[str, int, int, str]]
    author_ops: list[tuple[str, int, int, str]]
    files_equal: bool
    ops_equal: bool
    validation_parity: bool
    author_success: bool
    reviewer_success: bool | None
    reviewer_validation_executed: bool
    author_failing_tests: list[str]
    reviewer_failing_tests: list[str]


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


def generate_review(
    repo_path: Path,
    report_id: int,
    config: dict,
    trace_logger=None,
) -> ReviewResult:
    """Generate a review for an existing report id."""
    run_review_preflight(repo_path, report_id)
    review_cfg = require_config_section(config, "review")
    max_citation_items = int(review_cfg.get("max_citation_audit_items", 200))
    max_omission_items = int(review_cfg.get("max_omission_scan_items", 200))
    if max_citation_items <= 0:
        raise RuntimeError("review.max_citation_audit_items must be > 0")
    if max_omission_items <= 0:
        raise RuntimeError("review.max_omission_scan_items must be > 0")

    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    model = router.resolve("reasoning", stage_name="citation_audit")
    review_task_id = f"review:{report_id}:{uuid.uuid4().hex[:8]}"

    raw_conn = get_connection("raw", repo_path=repo_path)
    resolver = _SqliteCitationResolver(raw_conn)
    try:
        report = get_report_by_id(raw_conn, report_id)
        refs = parse_citations(report.content)
        citations_json = json.loads(report.citations_json)
        if not isinstance(citations_json, list):
            raise RuntimeError("reports.citations_json must be a JSON array")
        validate_citation_materialization(refs, citations_json)
        validate_citations_with_resolver(refs, report.task_id, resolver)

        with LoggedLLMClient(model) as llm:
            citation_details, citations_verified = _audit_citations(
                llm, raw_conn, resolver, review_task_id, report.task_id, report.content, refs,
                max_citation_items, trace_logger,
            )
            omissions = _scan_omissions(
                llm, raw_conn, review_task_id, report.task_id, refs, max_omission_items, trace_logger
            )
            divergence = _run_replication(
                llm, raw_conn, review_task_id, report.task_id, report.context_package_id, trace_logger
            )
            methodology = _complete_stage(
                llm,
                raw_conn,
                review_task_id,
                model.model,
                "review_methodology",
                SYSTEM_PROMPTS["review_methodology"],
                (
                    f"Citations checked={len(citation_details)}, verified={citations_verified}\n"
                    f"Omissions={len(omissions)}\n"
                    f"Replication divergence={json.dumps(_divergence_to_dict(divergence), sort_keys=True)}\n"
                    "Assess methodology quality and risks."
                ),
                trace_logger,
            )
            synthesis_json = _complete_stage(
                llm,
                raw_conn,
                review_task_id,
                model.model,
                "review_synthesis",
                SYSTEM_PROMPTS["review_synthesis"],
                (
                    f"citation_details={json.dumps(citation_details, sort_keys=True)}\n"
                    f"omissions={json.dumps(omissions, sort_keys=True)}\n"
                    f"replication={json.dumps(_divergence_to_dict(divergence), sort_keys=True)}\n"
                    f"methodology={methodology}\n"
                ),
                trace_logger,
            )

        synthesis = _extract_json_object(synthesis_json)
        recommendation = synthesis.get("recommendation", "revise")
        score = float(synthesis.get("score", 0.0))
        summary = synthesis.get("summary", "")
        if not isinstance(recommendation, str):
            raise RuntimeError("review_synthesis.recommendation must be string")
        if not isinstance(summary, str):
            raise RuntimeError("review_synthesis.summary must be string")
        if score < 0.0 or score > 1.0:
            raise RuntimeError("review_synthesis.score must be in [0,1]")

        raw_review = (
            f"Recommendation: {recommendation}\n"
            f"Score: {score}\n"
            f"Summary: {summary}\n"
            f"Methodology: {methodology}\n"
            f"Replication: {json.dumps(_divergence_to_dict(divergence), sort_keys=True)}\n"
        )
        review_id = insert_report_review(
            raw_conn,
            report_id=report_id,
            task_id=report.task_id,
            raw_review=raw_review,
            citations_checked=len(citation_details),
            citations_verified=citations_verified,
            citation_details_json=json.dumps(citation_details, separators=(",", ":")),
            omissions=json.dumps(omissions, separators=(",", ":")),
            recommendation=recommendation,
            score=score,
        )
        raw_conn.commit()
        return ReviewResult(
            review_id=review_id,
            report_id=report_id,
            task_id=report.task_id,
            review_task_id=review_task_id,
            citations_checked=len(citation_details),
            citations_verified=citations_verified,
            recommendation=recommendation,
            score=score,
            summary=summary,
        )
    except CitationMaterializationMismatchError as e:
        _log_review_audit(raw_conn, None, "materialization_mismatch", str(e))
        raise
    finally:
        raw_conn.close()


def _audit_citations(
    llm: LoggedLLMClient,
    raw_conn,
    resolver: CitationResolver,
    review_task_id: str,
    target_task_id: str,
    report_content: str,
    refs,
    max_items: int,
    trace_logger,
) -> tuple[list[dict], int]:
    details: list[dict] = []
    verified = 0
    count = 0
    for ref in refs:
        for row_id in ref.ids():
            if count >= max_items:
                _log_review_audit(
                    raw_conn,
                    target_task_id,
                    "citation_audit_cap_drop",
                    f"dropped citation rows beyond cap={max_items}",
                )
                break
            if not resolver.row_exists(ref.table, row_id):
                raise RuntimeError(f"Citation row missing during audit: {ref.table}:{row_id}")
            row = raw_conn.execute(f"SELECT * FROM {ref.table} WHERE id = ?", (row_id,)).fetchone()
            prompt = (
                f"Citation: [@raw:{ref.table}:{row_id}]\n"
                f"Claim context:\n{_citation_context(report_content, ref.raw)}\n"
                f"DB row:\n{json.dumps(dict(row), sort_keys=True)}\n"
            )
            verdict = _complete_stage(
                llm,
                raw_conn,
                review_task_id,
                llm.config.model,
                "citation_audit",
                SYSTEM_PROMPTS["citation_audit"],
                prompt,
                trace_logger,
                sub_stage=f"{ref.table}:{row_id}",
            ).strip()
            is_verified = verdict.upper().startswith("PASS")
            if is_verified:
                verified += 1
            details.append({
                "ref": f"[@raw:{ref.table}:{row_id}]",
                "table": ref.table,
                "ids": [row_id],
                "claim_context": _citation_context(report_content, ref.raw),
                "db_content_summary": json.dumps(dict(row), sort_keys=True),
                "verified": is_verified,
                "notes": "" if is_verified else verdict,
            })
            count += 1
    return details, verified


def _scan_omissions(
    llm: LoggedLLMClient,
    raw_conn,
    review_task_id: str,
    target_task_id: str,
    refs,
    max_items: int,
    trace_logger,
) -> list[str]:
    cited = {f"validation_results:{r}" for ref in refs if ref.table == "validation_results" for r in ref.ids()}
    rows = raw_conn.execute(
        """
        SELECT vr.id, vr.success
        FROM validation_results vr
        JOIN run_attempts ra ON ra.id = vr.attempt_id
        JOIN task_runs tr ON tr.id = ra.task_run_id
        WHERE tr.task_id = ? OR tr.task_id LIKE ?
        ORDER BY vr.id ASC
        """,
        (target_task_id, f"{target_task_id}:%"),
    ).fetchall()
    candidates: list[str] = []
    for row in rows:
        ref = f"validation_results:{row['id']}"
        if ref in cited:
            continue
        status = "success" if row["success"] else "failure"
        candidates.append(f"Row [@raw:validation_results:{row['id']}] status={status} is not cited.")
        if len(candidates) >= max_items:
            _log_review_audit(
                raw_conn,
                target_task_id,
                "omission_scan_cap_drop",
                f"dropped omissions beyond cap={max_items}",
            )
            break
    if len(candidates) == 0:
        return []
    response = _complete_stage(
        llm,
        raw_conn,
        review_task_id,
        llm.config.model,
        "omission_scan",
        SYSTEM_PROMPTS["omission_scan"],
        "Candidates:\n" + "\n".join(candidates),
        trace_logger,
    )
    data = _extract_json_object(response)
    significant = data.get("significant", [])
    if not isinstance(significant, list):
        raise RuntimeError("omission_scan.significant must be a list")
    out: list[str] = []
    for item in significant:
        if not isinstance(item, str):
            raise RuntimeError("omission_scan significant items must be strings")
        out.append(item)
    return out


def _run_replication(
    llm: LoggedLLMClient,
    raw_conn,
    review_task_id: str,
    target_task_id: str,
    context_package_id: int,
    trace_logger,
) -> _Divergence:
    cp = get_context_package_by_id(raw_conn, context_package_id)
    if cp.schema_version != _CONTEXT_PACKAGE_SCHEMA_VERSION:
        raise RuntimeError(
            f"Unsupported context_package schema_version={cp.schema_version} "
            f"(expected {_CONTEXT_PACKAGE_SCHEMA_VERSION})"
        )
    digest = hashlib.sha256(cp.package_json.encode("utf-8")).hexdigest()
    if digest != cp.package_sha256:
        raise RuntimeError(
            f"Context package hash mismatch for id={cp.id}: computed={digest}, stored={cp.package_sha256}"
        )
    cp_obj = ContextPackage.from_dict(json.loads(cp.package_json))
    prompt = (
        "Replay this task context and output XML edits only.\n\n"
        + cp_obj.to_prompt_text()
    )
    reviewer_output = _complete_stage(
        llm,
        raw_conn,
        review_task_id,
        llm.config.model,
        "replication_execute",
        SYSTEM_PROMPTS["replication_execute"],
        prompt,
        trace_logger,
    )
    author = _load_author_attempt_and_validation(raw_conn, target_task_id)
    divergence = _compare_replication(author, reviewer_output)
    _log_review_audit(
        raw_conn,
        target_task_id,
        "replication_divergence",
        json.dumps(_divergence_to_dict(divergence), sort_keys=True),
    )
    return divergence


def _load_author_attempt_and_validation(raw_conn, target_task_id: str) -> dict:
    row = raw_conn.execute(
        """
        SELECT ra.id AS attempt_id, ra.raw_response
        FROM run_attempts ra
        JOIN task_runs tr ON tr.id = ra.task_run_id
        WHERE tr.task_id = ? OR tr.task_id LIKE ?
        ORDER BY ra.id DESC
        LIMIT 1
        """,
        (target_task_id, f"{target_task_id}:%"),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"No run_attempts found in task scope {target_task_id!r}")
    vr = raw_conn.execute(
        """
        SELECT success, failing_tests
        FROM validation_results
        WHERE attempt_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (row["attempt_id"],),
    ).fetchone()
    if vr is None:
        raise RuntimeError(f"No validation_results for attempt_id={row['attempt_id']}")
    tests: list[str] = []
    if vr["failing_tests"]:
        tests = [s.strip() for s in vr["failing_tests"].split(",") if s.strip()]
    return {
        "raw_response": row["raw_response"],
        "success": bool(vr["success"]),
        "failing_tests": tests,
    }


def _compare_replication(author: dict, reviewer_output: str) -> _Divergence:
    author_edits = parse_implement_response(author["raw_response"])
    reviewer_edits = parse_implement_response(reviewer_output)
    author_ops = _normalize_ops(author_edits)
    reviewer_ops = _normalize_ops(reviewer_edits)
    author_files = sorted({op[0] for op in author_ops})
    reviewer_files = sorted({op[0] for op in reviewer_ops})
    # Reviewer does not execute tests in this phase.
    reviewer_success = None
    reviewer_validation_executed = False
    reviewer_failing_tests: list[str] = []
    author_failing_tests = sorted(set(author["failing_tests"]))
    validation_parity = False
    return _Divergence(
        reviewer_files=reviewer_files,
        author_files=author_files,
        reviewer_ops=reviewer_ops,
        author_ops=author_ops,
        files_equal=(reviewer_files == author_files),
        ops_equal=(reviewer_ops == author_ops),
        validation_parity=validation_parity,
        author_success=author["success"],
        reviewer_success=reviewer_success,
        reviewer_validation_executed=reviewer_validation_executed,
        author_failing_tests=author_failing_tests,
        reviewer_failing_tests=reviewer_failing_tests,
    )


def _normalize_ops(edits) -> list[tuple[str, int, int, str]]:
    ops: list[tuple[str, int, int, str]] = []
    for edit in edits:
        digest = hashlib.sha256(edit.replacement.encode("utf-8")).hexdigest()
        # Line numbers are not present in XML edit format; use deterministic sentinel.
        ops.append((edit.file_path, -1, -1, digest))
    ops.sort()
    return ops


def _citation_context(text: str, raw_citation: str) -> str:
    idx = text.find(raw_citation)
    if idx == -1:
        return ""
    start = max(0, idx - 160)
    end = min(len(text), idx + len(raw_citation) + 160)
    return text[start:end]


def _divergence_to_dict(d: _Divergence) -> dict:
    return {
        "reviewer_files": d.reviewer_files,
        "author_files": d.author_files,
        "reviewer_ops": d.reviewer_ops,
        "author_ops": d.author_ops,
        "files_equal": d.files_equal,
        "ops_equal": d.ops_equal,
        "validation_parity": d.validation_parity,
        "author_success": d.author_success,
        "reviewer_success": d.reviewer_success,
        "reviewer_validation_executed": d.reviewer_validation_executed,
        "author_failing_tests": d.author_failing_tests,
        "reviewer_failing_tests": d.reviewer_failing_tests,
    }


def _complete_stage(
    llm: LoggedLLMClient,
    raw_conn,
    review_task_id: str,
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
        review_task_id,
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


def _is_scoped_task_id(target_task_id: str, row_task_id: str | None) -> bool:
    if row_task_id is None:
        return False
    if row_task_id == target_task_id:
        return True
    return row_task_id.startswith(f"{target_task_id}:")


def _log_review_audit(raw_conn, task_id: str | None, event_type: str, detail: str) -> None:
    insert_audit_event(
        raw_conn,
        component="review_orchestrator",
        event_type=event_type,
        detail=detail,
        task_id=task_id,
    )
    raw_conn.commit()
