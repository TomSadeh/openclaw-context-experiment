"""Tests for report orchestrator."""

from __future__ import annotations

import hashlib
import json

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.raw_queries import (
    insert_context_package,
    insert_retrieval_decision,
    insert_run_attempt,
    insert_task_run,
    insert_validation_result,
)
from clean_room_agent.llm.client import ModelConfig
from clean_room_agent.report.orchestrator import generate_report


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
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "elapsed_ms": 1,
            "sub_stage": sub_stage,
        })
        return type("Resp", (), {"text": text, "thinking": None, "prompt_tokens": 10, "completion_tokens": 5})()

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
        "report": {
            "max_section_revision_rounds": 0,
            "max_coherence_revision_rounds": 1,
        },
    }


def test_generate_report_persists_report_and_llm_calls(monkeypatch, raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-1",
        str(tmp_repo),
        "implement",
        "model",
        32768,
        4096,
        "kb_retrieval,scope,precision",
    )
    attempt_id = insert_run_attempt(raw_conn, task_run_id, 1, 10, 5, 1, "resp", True)
    insert_validation_result(raw_conn, attempt_id, True, tests_executed=True, test_output="ok")
    insert_retrieval_decision(raw_conn, "TASK-1", "scope", 1, True, reason="seed")
    package_json = '{"task":{"task_id":"TASK-1"},"files":[]}'
    insert_context_package(
        raw_conn,
        "TASK-1",
        task_run_id,
        1,
        package_json,
        hashlib.sha256(package_json.encode("utf-8")).hexdigest(),
    )
    raw_conn.commit()

    _FakeLLM.responses = [
        '{"sections":["Abstract","Problem Statement","Methodology","Results","Appendix"]}',
        "Summary paragraph.",
        "PASS",
        "Problem evidence [@raw:task_runs:1].",
        "PASS",
        "Method evidence [@raw:retrieval_decisions:1].",
        "PASS",
        "Result evidence [@raw:validation_results:1].",
        "PASS",
        "Appendix details.",
        "PASS",
        "PASS",
    ]
    monkeypatch.setattr("clean_room_agent.report.orchestrator.LoggedLLMClient", _FakeLLM)

    result = generate_report(tmp_repo, "TASK-1", _base_config())
    assert result.status == "complete"
    assert result.task_id == "TASK-1"
    assert "Problem evidence" in result.content

    conn = get_connection("raw", repo_path=tmp_repo, read_only=True)
    try:
        report_row = conn.execute("SELECT * FROM reports WHERE id = ?", (result.report_id,)).fetchone()
        assert report_row is not None
        citations = json.loads(report_row["citations_json"])
        assert len(citations) == 3
        llm_rows = conn.execute(
            "SELECT COUNT(*) AS c FROM retrieval_llm_calls WHERE task_id = ?",
            (result.report_task_id,),
        ).fetchone()
        assert llm_rows["c"] == 12
    finally:
        conn.close()


def test_generate_report_uses_scoped_context_package(monkeypatch, raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-S:impl:p1:s1",
        str(tmp_repo),
        "implement",
        "model",
        32768,
        4096,
        "kb_retrieval,scope,precision",
    )
    attempt_id = insert_run_attempt(raw_conn, task_run_id, 1, 10, 5, 1, "resp", True)
    insert_validation_result(raw_conn, attempt_id, True, tests_executed=True, test_output="ok")
    insert_retrieval_decision(raw_conn, "TASK-S:impl:p1:s1", "scope", 1, True, reason="seed")
    package_json = '{"task":{"task_id":"TASK-S:impl:p1:s1"},"files":[]}'
    insert_context_package(
        raw_conn,
        "TASK-S:impl:p1:s1",
        task_run_id,
        1,
        package_json,
        hashlib.sha256(package_json.encode("utf-8")).hexdigest(),
    )
    raw_conn.commit()

    _FakeLLM.responses = [
        '{"sections":["Abstract","Problem Statement","Methodology","Results","Appendix"]}',
        "Summary paragraph.",
        "PASS",
        "Problem evidence [@raw:task_runs:1].",
        "PASS",
        "Method evidence [@raw:retrieval_decisions:1].",
        "PASS",
        "Result evidence [@raw:validation_results:1].",
        "PASS",
        "Appendix details.",
        "PASS",
        "PASS",
    ]
    monkeypatch.setattr("clean_room_agent.report.orchestrator.LoggedLLMClient", _FakeLLM)

    result = generate_report(tmp_repo, "TASK-S", _base_config())
    assert result.status == "complete"
