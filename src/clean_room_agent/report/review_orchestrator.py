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
_EVIDENCE_CHUNK_CHARS = 3000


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


@dataclass(frozen=True)
class _EvidenceUnit:
    unit_id: str
    field: str
    chunk_index: int
    char_start: int
    char_end: int
    content: str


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
    require_config_section(config, "review")

    models_config = require_models_config(config)
    router = ModelRouter(models_config)
    model = router.resolve("reasoning", stage_name="citation_audit")
    review_task_id = f"review:{report_id}:{uuid.uuid4().hex[:8]}"

    raw_conn = get_connection("raw", repo_path=repo_path)
    resolver = _SqliteCitationResolver(raw_conn)
    audit_task_id: str | None = None
    try:
        report = get_report_by_id(raw_conn, report_id)
        audit_task_id = report.task_id
        refs = parse_citations(report.content)
        citations_json = json.loads(report.citations_json)
        if not isinstance(citations_json, list):
            raise RuntimeError("reports.citations_json must be a JSON array")
        validate_citation_materialization(refs, citations_json)
        validate_citations_with_resolver(refs, report.task_id, resolver)

        with LoggedLLMClient(model) as llm:
            citation_details, citations_verified = _audit_citations(
                llm, raw_conn, resolver, review_task_id, report.task_id, report.content, refs,
                trace_logger,
            )
            omissions = _scan_omissions(
                llm, raw_conn, review_task_id, report.task_id, refs, trace_logger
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
            ) if _prompt_fits(
                (
                    f"citation_details={json.dumps(citation_details, sort_keys=True)}\n"
                    f"omissions={json.dumps(omissions, sort_keys=True)}\n"
                    f"replication={json.dumps(_divergence_to_dict(divergence), sort_keys=True)}\n"
                    f"methodology={methodology}\n"
                ),
                SYSTEM_PROMPTS["review_synthesis"],
                llm.config.context_window,
                llm.config.max_tokens,
                "review_synthesis",
            ) else _run_synthesis_with_filter(
                llm,
                raw_conn,
                review_task_id,
                model.model,
                citation_details,
                omissions,
                _divergence_to_dict(divergence),
                methodology,
                trace_logger,
            )

        synthesis = _extract_json_object(synthesis_json)
        if "recommendation" not in synthesis:
            raise RuntimeError("review_synthesis response missing 'recommendation'")
        if "score" not in synthesis:
            raise RuntimeError("review_synthesis response missing 'score'")
        if "summary" not in synthesis:
            raise RuntimeError("review_synthesis response missing 'summary'")
        recommendation = synthesis["recommendation"]
        score = float(synthesis["score"])
        summary = synthesis["summary"]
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
            citation_reviews_json=json.dumps(citation_details, separators=(",", ":")),
            omissions_json=json.dumps(omissions, separators=(",", ":")),
            replication_json=json.dumps(_divergence_to_dict(divergence), separators=(",", ":")),
            methodology_review=methodology,
            synthesis_json=json.dumps(synthesis, separators=(",", ":")),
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
        _log_review_audit(raw_conn, audit_task_id, "materialization_mismatch", str(e))
        raise
    except Exception as e:
        _log_review_audit(raw_conn, audit_task_id, "review_failure", str(e))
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
    trace_logger,
) -> tuple[list[dict], int]:
    details: list[dict] = []
    verified = 0
    for ref in refs:
        for row_id in ref.ids():
            if not resolver.row_exists(ref.table, row_id):
                raise RuntimeError(f"Citation row missing during audit: {ref.table}:{row_id}")
            row = raw_conn.execute(f"SELECT * FROM {ref.table} WHERE id = ?", (row_id,)).fetchone()
            claim_context = _citation_claim_contexts(report_content, ref.raw)
            row_data = dict(row)
            evidence_units = _materialize_row_evidence(ref.table, row_id, row_data)
            manifest = _build_evidence_manifest(row_data, evidence_units)
            plan_prompt = (
                f"Citation: [@raw:{ref.table}:{row_id}]\n"
                f"Claim context:\n{claim_context}\n"
                f"Field manifest:\n{json.dumps(manifest, sort_keys=True)}\n"
            )
            plan_response = _complete_stage(
                llm,
                raw_conn,
                review_task_id,
                llm.config.model,
                "citation_evidence_plan",
                SYSTEM_PROMPTS["citation_evidence_plan"],
                plan_prompt,
                trace_logger,
                sub_stage=f"{ref.table}:{row_id}",
            )
            selected_fields = _parse_selected_fields(plan_response, manifest)
            selected_units = [u for u in evidence_units if u.field in selected_fields]
            if not selected_units:
                raise RuntimeError(f"citation_evidence_plan selected zero fields for {ref.table}:{row_id}")
            batches = _batch_evidence_units(
                selected_units,
                ref.table,
                row_id,
                claim_context,
                llm.config.context_window,
                llm.config.max_tokens,
                SYSTEM_PROMPTS["citation_evidence_check"],
                "citation_evidence_check",
            )

            checks: list[dict] = []
            for batch_idx, batch in enumerate(batches, start=1):
                check_prompt = (
                    f"Citation: [@raw:{ref.table}:{row_id}]\n"
                    f"Claim context:\n{claim_context}\n"
                    f"Evidence units:\n{json.dumps([_evidence_unit_to_dict(u) for u in batch], sort_keys=True)}\n"
                )
                check_response = _complete_stage(
                    llm,
                    raw_conn,
                    review_task_id,
                    llm.config.model,
                    "citation_evidence_check",
                    SYSTEM_PROMPTS["citation_evidence_check"],
                    check_prompt,
                    trace_logger,
                    sub_stage=f"{ref.table}:{row_id}:batch_{batch_idx}",
                )
                check = _parse_supported_json(check_response, "citation_evidence_check")
                checks.append(
                    {
                        "batch_index": batch_idx,
                        "unit_ids": [u.unit_id for u in batch],
                        "supported": check["supported"],
                        "notes": check["notes"],
                    }
                )

            verdict_prompt = (
                f"Citation: [@raw:{ref.table}:{row_id}]\n"
                f"Claim context:\n{claim_context}\n"
                f"Batch checks:\n{json.dumps(checks, sort_keys=True)}\n"
            )
            if not _prompt_fits(
                verdict_prompt,
                SYSTEM_PROMPTS["citation_verdict"],
                llm.config.context_window,
                llm.config.max_tokens,
                "citation_verdict",
            ):
                filter_prompt = (
                    f"Citation: [@raw:{ref.table}:{row_id}]\n"
                    f"Claim context:\n{claim_context}\n"
                    f"Batch checks:\n{json.dumps(checks, sort_keys=True)}\n"
                )
                filter_response = _complete_stage(
                    llm,
                    raw_conn,
                    review_task_id,
                    llm.config.model,
                    "citation_verdict_filter",
                    SYSTEM_PROMPTS["citation_verdict_filter"],
                    filter_prompt,
                    trace_logger,
                    sub_stage=f"{ref.table}:{row_id}",
                )
                filter_data = _extract_json_object(filter_response)
                selected_indices = filter_data.get("selected_batch_indices")
                if not isinstance(selected_indices, list):
                    raise RuntimeError("citation_verdict_filter.selected_batch_indices must be a list")
                selected_set: set[int] = set()
                for item in selected_indices:
                    if not isinstance(item, int):
                        raise RuntimeError("citation_verdict_filter.selected_batch_indices entries must be integers")
                    selected_set.add(item)
                filtered_checks = [c for c in checks if c["batch_index"] in selected_set]
                if not filtered_checks:
                    raise RuntimeError("citation_verdict_filter selected zero checks")
                verdict_prompt = (
                    f"Citation: [@raw:{ref.table}:{row_id}]\n"
                    f"Claim context:\n{claim_context}\n"
                    f"Batch checks:\n{json.dumps(filtered_checks, sort_keys=True)}\n"
                )
                if not _prompt_fits(
                    verdict_prompt,
                    SYSTEM_PROMPTS["citation_verdict"],
                    llm.config.context_window,
                    llm.config.max_tokens,
                    "citation_verdict",
                ):
                    raise RuntimeError(
                        "citation_verdict prompt still exceeds budget after citation_verdict_filter selection"
                    )
            verdict_response = _complete_stage(
                llm,
                raw_conn,
                review_task_id,
                llm.config.model,
                "citation_verdict",
                SYSTEM_PROMPTS["citation_verdict"],
                verdict_prompt,
                trace_logger,
                sub_stage=f"{ref.table}:{row_id}",
            )
            verdict = _parse_supported_json(verdict_response, "citation_verdict")
            is_verified = verdict["supported"]
            if is_verified:
                verified += 1
            details.append({
                "ref": f"[@raw:{ref.table}:{row_id}]",
                "table": ref.table,
                "ids": [row_id],
                "claim_context": claim_context,
                "evidence_manifest": manifest,
                "selected_fields": selected_fields,
                "checks": checks,
                "verdict": verdict,
                "verified": is_verified,
                "notes": verdict["notes"],
            })
    return details, verified


def _scan_omissions(
    llm: LoggedLLMClient,
    raw_conn,
    review_task_id: str,
    target_task_id: str,
    refs,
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
    if len(candidates) == 0:
        return []
    model_cfg = llm.config
    stage_name = "omission_scan"
    system_prompt = SYSTEM_PROMPTS[stage_name]
    batches = _batch_omission_candidates(
        candidates,
        model_cfg.context_window,
        model_cfg.max_tokens,
        system_prompt,
        stage_name,
    )
    significant: list[str] = []
    for idx, batch in enumerate(batches, start=1):
        response = _complete_stage(
            llm,
            raw_conn,
            review_task_id,
            llm.config.model,
            stage_name,
            system_prompt,
            "Candidates:\n" + "\n".join(batch),
            trace_logger,
            sub_stage=f"batch_{idx}",
        )
        data = _extract_json_object(response)
        if "significant" not in data:
            raise RuntimeError("omission_scan response missing 'significant'")
        batch_significant = data["significant"]
        if not isinstance(batch_significant, list):
            raise RuntimeError("omission_scan.significant must be a list")
        for item in batch_significant:
            if not isinstance(item, str):
                raise RuntimeError("omission_scan significant items must be strings")
            significant.append(item)
    out: list[str] = []
    seen: set[str] = set()
    for item in significant:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _materialize_row_evidence(table: str, row_id: int, row_data: dict) -> list[_EvidenceUnit]:
    """Materialize deterministic, lossless row evidence units with fixed-size chunks."""
    units: list[_EvidenceUnit] = []
    for field in sorted(row_data.keys()):
        value = row_data[field]
        if isinstance(value, str):
            text = value
        elif isinstance(value, (bytes, bytearray, memoryview)):
            text = bytes(value).decode("utf-8", errors="strict")
        else:
            text = json.dumps(value, sort_keys=True)
        if len(text) == 0:
            unit_id = f"{table}:{row_id}:{field}:0"
            units.append(_EvidenceUnit(unit_id, field, 0, 0, 0, text))
            continue
        chunk_index = 0
        start = 0
        while start < len(text):
            end = min(start + _EVIDENCE_CHUNK_CHARS, len(text))
            unit_id = f"{table}:{row_id}:{field}:{chunk_index}"
            units.append(_EvidenceUnit(unit_id, field, chunk_index, start, end, text[start:end]))
            chunk_index += 1
            start = end
    return units


def _build_evidence_manifest(row_data: dict, units: list[_EvidenceUnit]) -> list[dict]:
    counts: dict[str, int] = {}
    for unit in units:
        counts[unit.field] = counts.get(unit.field, 0) + 1
    manifest: list[dict] = []
    for field in sorted(row_data.keys()):
        value = row_data[field]
        if isinstance(value, str):
            value_type = "str"
            total_chars = len(value)
        elif isinstance(value, (bytes, bytearray, memoryview)):
            value_type = "bytes"
            total_chars = len(value)
        else:
            value_type = type(value).__name__
            total_chars = len(json.dumps(value, sort_keys=True))
        manifest.append(
            {
                "field": field,
                "value_type": value_type,
                "total_chars": total_chars,
                "chunk_count": counts.get(field, 0),
            }
        )
    return manifest


def _parse_selected_fields(response_text: str, manifest: list[dict]) -> list[str]:
    data = _extract_json_object(response_text)
    selected = data.get("selected_fields")
    if not isinstance(selected, list):
        raise RuntimeError("citation_evidence_plan.selected_fields must be a list")
    known = {item["field"] for item in manifest}
    out: list[str] = []
    for item in selected:
        if not isinstance(item, str):
            raise RuntimeError("citation_evidence_plan.selected_fields entries must be strings")
        if item not in known:
            raise RuntimeError(f"citation_evidence_plan selected unknown field {item!r}")
        if item not in out:
            out.append(item)
    return out


def _evidence_unit_to_dict(unit: _EvidenceUnit) -> dict:
    return {
        "unit_id": unit.unit_id,
        "field": unit.field,
        "chunk_index": unit.chunk_index,
        "char_start": unit.char_start,
        "char_end": unit.char_end,
        "content": unit.content,
    }


def _batch_evidence_units(
    units: list[_EvidenceUnit],
    table: str,
    row_id: int,
    claim_context: str,
    context_window: int,
    max_tokens: int,
    system_prompt: str,
    stage_name: str,
) -> list[list[_EvidenceUnit]]:
    """Split evidence units into budget-valid batches without dropping units."""
    batches: list[list[_EvidenceUnit]] = []
    current: list[_EvidenceUnit] = []
    for unit in units:
        proposal = current + [unit]
        proposal_prompt = (
            f"Citation: [@raw:{table}:{row_id}]\n"
            f"Claim context:\n{claim_context}\n"
            f"Evidence units:\n{json.dumps([_evidence_unit_to_dict(item) for item in proposal], sort_keys=True)}\n"
        )
        try:
            validate_prompt_budget(
                proposal_prompt,
                system_prompt,
                context_window,
                max_tokens,
                stage_name,
            )
            current = proposal
        except ValueError:
            if not current:
                raise RuntimeError(
                    "Single evidence unit exceeds prompt budget; reduce _EVIDENCE_CHUNK_CHARS"
                )
            batches.append(current)
            current = [unit]
    if current:
        batches.append(current)
    return batches


def _parse_supported_json(response_text: str, stage_name: str) -> dict:
    data = _extract_json_object(response_text)
    if "supported" not in data:
        raise RuntimeError(f"{stage_name} response missing 'supported'")
    if "notes" not in data:
        raise RuntimeError(f"{stage_name} response missing 'notes'")
    supported = data["supported"]
    notes = data["notes"]
    if not isinstance(supported, bool):
        raise RuntimeError(f"{stage_name}.supported must be bool")
    if not isinstance(notes, str):
        raise RuntimeError(f"{stage_name}.notes must be string")
    return {"supported": supported, "notes": notes}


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


def _run_synthesis_with_filter(
    llm: LoggedLLMClient,
    raw_conn,
    review_task_id: str,
    model_name: str,
    citation_details: list[dict],
    omissions: list[str],
    replication: dict,
    methodology: str,
    trace_logger,
) -> str:
    manifest = [
        {
            "ref": item["ref"],
            "verified": item["verified"],
            "selected_field_count": len(item.get("selected_fields", [])),
            "check_count": len(item.get("checks", [])),
        }
        for item in citation_details
    ]
    filter_prompt = (
        f"Citation manifest:\n{json.dumps(manifest, sort_keys=True)}\n"
        f"Omissions count: {len(omissions)}\n"
        f"Replication summary:\n{json.dumps(replication, sort_keys=True)}\n"
    )
    filter_response = _complete_stage(
        llm,
        raw_conn,
        review_task_id,
        model_name,
        "review_synthesis_filter",
        SYSTEM_PROMPTS["review_synthesis_filter"],
        filter_prompt,
        trace_logger,
    )
    data = _extract_json_object(filter_response)
    selected_refs = data.get("selected_refs")
    include_omissions = data.get("include_omissions")
    if not isinstance(selected_refs, list):
        raise RuntimeError("review_synthesis_filter.selected_refs must be a list")
    if not isinstance(include_omissions, bool):
        raise RuntimeError("review_synthesis_filter.include_omissions must be bool")
    selected_set: set[str] = set()
    for item in selected_refs:
        if not isinstance(item, str):
            raise RuntimeError("review_synthesis_filter.selected_refs entries must be strings")
        selected_set.add(item)
    filtered_citations = [item for item in citation_details if item["ref"] in selected_set]
    if not filtered_citations:
        raise RuntimeError("review_synthesis_filter selected zero citation refs")
    synthesis_prompt = (
        f"citation_details={json.dumps(filtered_citations, sort_keys=True)}\n"
        f"omissions={json.dumps(omissions if include_omissions else [], sort_keys=True)}\n"
        f"replication={json.dumps(replication, sort_keys=True)}\n"
        f"methodology={methodology}\n"
    )
    if not _prompt_fits(
        synthesis_prompt,
        SYSTEM_PROMPTS["review_synthesis"],
        llm.config.context_window,
        llm.config.max_tokens,
        "review_synthesis",
    ):
        raise RuntimeError(
            "review_synthesis prompt still exceeds budget after review_synthesis_filter selection"
        )
    return _complete_stage(
        llm,
        raw_conn,
        review_task_id,
        model_name,
        "review_synthesis",
        SYSTEM_PROMPTS["review_synthesis"],
        synthesis_prompt,
        trace_logger,
    )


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
        digest = hashlib.sha256(
            (edit.search + "\n<SEP>\n" + edit.replacement).encode("utf-8")
        ).hexdigest()
        # Line numbers are not present in XML edit format; use deterministic sentinel.
        ops.append((edit.file_path, -1, -1, digest))
    ops.sort()
    return ops


def _batch_omission_candidates(
    candidates: list[str],
    context_window: int,
    max_tokens: int,
    system_prompt: str,
    stage_name: str,
) -> list[list[str]]:
    """Split omission candidates into budget-valid batches without dropping rows."""
    batches: list[list[str]] = []
    current: list[str] = []
    for candidate in candidates:
        proposal = current + [candidate]
        proposal_prompt = "Candidates:\n" + "\n".join(proposal)
        try:
            validate_prompt_budget(
                proposal_prompt,
                system_prompt,
                context_window,
                max_tokens,
                stage_name,
            )
            current = proposal
        except ValueError:
            if not current:
                raise RuntimeError(
                    "Single omission candidate exceeds prompt budget; refine omission candidate rendering"
                )
            batches.append(current)
            current = [candidate]
    if current:
        batches.append(current)
    return batches


def _citation_context(text: str, raw_citation: str) -> str:
    return _citation_claim_contexts(text, raw_citation)


def _citation_claim_contexts(text: str, raw_citation: str) -> str:
    """Collect all paragraph-level occurrences for a citation token, preserving full local context."""
    parts = text.split("\n\n")
    matches: list[str] = []
    for idx, part in enumerate(parts):
        if raw_citation in part:
            matches.append(f"[occurrence {idx + 1}]\n{part.strip()}")
    return "\n\n".join(matches)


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
