"""Preflight tests for report workflow."""

import hashlib

import pytest

from clean_room_agent.db.raw_queries import insert_context_package, insert_task_run
from clean_room_agent.db.raw_queries import insert_report_revision
from clean_room_agent.report.preflight import run_report_preflight, run_review_preflight


def test_report_preflight_requires_task_and_context_package(tmp_repo):
    with pytest.raises(RuntimeError, match="Raw DB not found"):
        run_report_preflight(tmp_repo, "TASK-1")


def test_report_preflight_passes_with_required_data(raw_conn, tmp_repo):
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
    payload = '{"task":{"task_id":"TASK-1"},"files":[]}'
    insert_context_package(
        raw_conn,
        "TASK-1",
        task_run_id,
        1,
        payload,
        hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    )
    raw_conn.commit()
    run_report_preflight(tmp_repo, "TASK-1")


def test_report_preflight_accepts_scoped_context_package(raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-3:meta_plan",
        str(tmp_repo),
        "plan",
        "model",
        32768,
        4096,
        "kb_retrieval,scope,precision",
    )
    payload = '{"task":{"task_id":"TASK-3:meta_plan"},"files":[]}'
    insert_context_package(
        raw_conn,
        "TASK-3:meta_plan",
        task_run_id,
        1,
        payload,
        hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    )
    raw_conn.commit()
    run_report_preflight(tmp_repo, "TASK-3")


def test_review_preflight_passes(raw_conn, tmp_repo):
    task_run_id = insert_task_run(
        raw_conn,
        "TASK-2",
        str(tmp_repo),
        "implement",
        "model",
        32768,
        4096,
        "kb_retrieval,scope,precision",
    )
    payload = '{"task":{"task_id":"TASK-2"},"files":[]}'
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    cp_id = insert_context_package(
        raw_conn,
        "TASK-2",
        task_run_id,
        1,
        payload,
        digest,
    )
    report_id = insert_report_revision(
        raw_conn,
        task_id="TASK-2",
        context_package_id=cp_id,
        context_package_sha256=digest,
        content="# Abstract\nx\n# Problem Statement\nx [@raw:task_runs:1]\n# Methodology\nx [@raw:retrieval_decisions:1]\n# Results\nx [@raw:validation_results:1]\n# Appendix\nx\n",
        citations_json='[{"table":"task_runs","ids":[1],"line":1,"col":1}]',
    )
    raw_conn.commit()
    run_review_preflight(tmp_repo, report_id)
