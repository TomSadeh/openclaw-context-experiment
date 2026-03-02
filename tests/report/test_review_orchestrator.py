"""Tests for review orchestrator."""

from __future__ import annotations

import hashlib
import json

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.raw_queries import (
    insert_context_package,
    insert_retrieval_decision,
    insert_report_revision,
    insert_run_attempt,
    insert_task_run,
    insert_validation_result,
)
from clean_room_agent.llm.client import ModelConfig
from clean_room_agent.report.citations import parse_citations
from clean_room_agent.report.review_orchestrator import (
    _load_author_attempt_and_validation,
    _parse_supported_json,
    _materialize_row_evidence,
    generate_review,
)


class _FakeLLM:
    responses: list[str] = []

    def __init__(self, config: ModelConfig):
        self.config = config
        self.calls: list[dict] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def complete(self, prompt: str, system: str | None = None, *, sub_stage: str | None = None):
        if not _FakeLLM.responses:
            raise RuntimeError("No fake LLM responses left")
        text = _FakeLLM.responses.pop(0)
        self.calls.append({
            "prompt": prompt,
            "system": system,
            "response": text,
            "thinking": "",
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "elapsed_ms": 1,
            "sub_stage": sub_stage,
        })
        return type("Resp", (), {"text": text, "thinking": None, "prompt_tokens": 12, "completion_tokens": 8})()

    def flush(self):
        calls = self.calls
        self.calls = []
        return calls

    def close(self):
        return None


def _base_config():
    return {
        "models": {
            "provider": "ollama",
            "coding": "qwen3:1.7b",
            "reasoning": "qwen3:1.7b",
            "base_url": "http://localhost:11434",
            "context_window": 32768,
            "max_tokens": 4096,
            "overrides": {},
            "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
        },
        "review": {},
    }


def _seed_report(raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-R1",
        str(tmp_repo),
        "implement",
        "model",
        32768,
        4096,
        "kb_retrieval,scope,precision",
    )
    insert_retrieval_decision(raw_conn, "TASK-R1", "scope", 1, True, reason="seed")
    attempt_id = insert_run_attempt(
        raw_conn,
        task_run_id,
        1,
        100,
        50,
        5,
        '<edit file="a.py"><search>x=1</search><replacement>x=2</replacement></edit>',
        True,
    )
    insert_validation_result(raw_conn, attempt_id, True, tests_executed=True, test_output="ok")
    package_json = '{"task":{"raw_task":"x","task_id":"TASK-R1","mode":"implement","repo_id":1,"mentioned_files":[],"mentioned_symbols":[],"keywords":[],"error_patterns":[],"task_type":"bug_fix","intent_summary":"","seed_file_ids":[],"seed_symbol_ids":[]},"files":[],"total_token_estimate":0,"budget":null,"metadata":{},"environment_brief":""}'
    digest = hashlib.sha256(package_json.encode("utf-8")).hexdigest()
    cp_id = insert_context_package(raw_conn, "TASK-R1", task_run_id, 1, package_json, digest)
    report_content = (
        "# Abstract\ntext\n"
        "# Problem Statement\nProblem [@raw:task_runs:1]\n"
        "# Methodology\nMethod [@raw:retrieval_decisions:1]\n"
        "# Results\nResult [@raw:validation_results:1]\n"
        "# Appendix\nContext package.\n"
    )
    refs_json = json.dumps([ref.to_dict() for ref in parse_citations(report_content)], separators=(",", ":"))
    report_id = insert_report_revision(
        raw_conn,
        task_id="TASK-R1",
        context_package_id=cp_id,
        context_package_sha256=digest,
        content=report_content,
        citations_json=refs_json,
        status="complete",
    )
    raw_conn.commit()
    return report_id


def test_generate_review_persists_review(monkeypatch, raw_conn, tmp_repo):
    report_id = _seed_report(raw_conn, tmp_repo)
    _FakeLLM.responses = [
        '{"selected_fields":["id","task_id"]}',  # citation 1 plan
        '{"supported":true,"notes":"match"}',  # citation 1 check
        '{"supported":true,"notes":"supported"}',  # citation 1 verdict
        '{"selected_fields":["id","stage","reason"]}',  # citation 2 plan
        '{"supported":true,"notes":"match"}',  # citation 2 check
        '{"supported":true,"notes":"supported"}',  # citation 2 verdict
        '{"selected_fields":["id","success","test_output"]}',  # citation 3 plan
        '{"supported":true,"notes":"match"}',  # citation 3 check
        '{"supported":true,"notes":"supported"}',  # citation 3 verdict
        '<edit file="a.py"><search>x=1</search><replacement>x=2</replacement></edit>',  # replication
        "Methodology is acceptable.",  # methodology
        '{"recommendation":"accept","score":0.95,"summary":"Strong evidence and replication match."}',  # synthesis
    ]
    monkeypatch.setattr("clean_room_agent.report.review_orchestrator.LoggedLLMClient", _FakeLLM)
    result = generate_review(tmp_repo, report_id, _base_config())
    assert result.report_id == report_id
    assert result.recommendation == "accept"
    assert result.citations_verified == 3

    conn = get_connection("raw", repo_path=tmp_repo, read_only=True)
    try:
        rr = conn.execute("SELECT * FROM report_reviews WHERE id = ?", (result.review_id,)).fetchone()
        assert rr is not None
        details = json.loads(rr["citation_reviews_json"])
        assert len(details) == 3
        assert rr["replication_json"] != ""
        assert rr["methodology_review"] == "Methodology is acceptable."
    finally:
        conn.close()


def test_generate_review_fails_on_materialization_mismatch(monkeypatch, raw_conn, tmp_repo):
    report_id = _seed_report(raw_conn, tmp_repo)
    raw_conn.execute(
        "UPDATE reports SET citations_json = ? WHERE id = ?",
        ('[{"table":"task_runs","ids":[999],"line":1,"col":1}]', report_id),
    )
    raw_conn.commit()

    _FakeLLM.responses = []
    monkeypatch.setattr("clean_room_agent.report.review_orchestrator.LoggedLLMClient", _FakeLLM)
    with pytest.raises(Exception, match="materialization|Inline citation parse"):
        generate_review(tmp_repo, report_id, _base_config())


def test_materialize_row_evidence_chunks_without_loss():
    units = _materialize_row_evidence(
        "retrieval_llm_calls",
        42,
        {"id": 42, "response": "x" * 6100, "model": "m"},
    )
    response_units = [u for u in units if u.field == "response"]
    assert len(response_units) == 3
    rebuilt = "".join(u.content for u in response_units)
    assert rebuilt == "x" * 6100


def test_parse_supported_json_missing_notes_raises():
    with pytest.raises(RuntimeError, match="missing 'notes'"):
        _parse_supported_json('{"supported": true}', "citation_evidence_check")


def test_generate_review_missing_synthesis_key_raises(monkeypatch, raw_conn, tmp_repo):
    report_id = _seed_report(raw_conn, tmp_repo)
    _FakeLLM.responses = [
        '{"selected_fields":["id","task_id"]}',
        '{"supported":true,"notes":"match"}',
        '{"supported":true,"notes":"supported"}',
        '{"selected_fields":["id","stage","reason"]}',
        '{"supported":true,"notes":"match"}',
        '{"supported":true,"notes":"supported"}',
        '{"selected_fields":["id","success","test_output"]}',
        '{"supported":true,"notes":"match"}',
        '{"supported":true,"notes":"supported"}',
        '<edit file="a.py"><search>x=1</search><replacement>x=2</replacement></edit>',
        "Methodology is acceptable.",
        '{"recommendation":"accept","score":0.95}',
    ]
    monkeypatch.setattr("clean_room_agent.report.review_orchestrator.LoggedLLMClient", _FakeLLM)
    with pytest.raises(RuntimeError, match="missing 'summary'"):
        generate_review(tmp_repo, report_id, _base_config())


def test_load_author_attempt_parses_failing_tests_json(raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-R2",
        str(tmp_repo),
        "implement",
        "model",
        32768,
        4096,
        "scope,precision",
    )
    attempt_id = insert_run_attempt(
        raw_conn,
        task_run_id,
        1,
        10,
        5,
        1,
        '<edit file="a.py"><search>x=1</search><replacement>x=2</replacement></edit>',
        True,
    )
    insert_validation_result(
        raw_conn,
        attempt_id,
        False,
        tests_executed=True,
        test_output="FAILED tests/test_a.py::test_x",
        failing_tests='["tests/test_a.py::test_x","tests/test_b.py::test_y"]',
    )
    raw_conn.commit()

    loaded = _load_author_attempt_and_validation(raw_conn, "TASK-R2")
    assert loaded["failing_tests"] == [
        "tests/test_a.py::test_x",
        "tests/test_b.py::test_y",
    ]


def test_load_author_attempt_rejects_non_json_failing_tests(raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-R3",
        str(tmp_repo),
        "implement",
        "model",
        32768,
        4096,
        "scope,precision",
    )
    attempt_id = insert_run_attempt(
        raw_conn,
        task_run_id,
        1,
        10,
        5,
        1,
        '<edit file="a.py"><search>x=1</search><replacement>x=2</replacement></edit>',
        True,
    )
    insert_validation_result(
        raw_conn,
        attempt_id,
        False,
        tests_executed=True,
        test_output="FAILED tests/test_a.py::test_x",
        failing_tests="tests/test_a.py::test_x,tests/test_b.py::test_y",
    )
    raw_conn.commit()

    with pytest.raises(RuntimeError, match="must be a JSON array string"):
        _load_author_attempt_and_validation(raw_conn, "TASK-R3")
