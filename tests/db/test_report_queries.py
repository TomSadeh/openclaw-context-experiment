"""Tests for report/review raw DB query helpers."""

import json

from clean_room_agent.db.raw_queries import (
    insert_context_package,
    insert_report_revision,
    insert_report_review,
    insert_task_run,
    update_report_status,
)
from clean_room_agent.db.raw_reads import (
    get_context_package_by_id,
    get_report_by_id,
    get_report_review_by_id,
)


def _make_task_run(raw_conn, task_id: str = "task-report"):
    run_id = insert_task_run(
        raw_conn,
        task_id,
        "/repo",
        "implement",
        "model",
        32768,
        4096,
        "kb_retrieval,scope,precision",
    )
    raw_conn.commit()
    return run_id


def test_context_package_insert_and_read(raw_conn):
    task_run_id = _make_task_run(raw_conn)
    payload = {"task": {"task_id": "task-report"}, "files": []}
    package_json = json.dumps(payload, sort_keys=True)
    package_sha = "a" * 64

    cp_id = insert_context_package(
        raw_conn,
        task_id="task-report",
        task_run_id=task_run_id,
        schema_version=1,
        package_json=package_json,
        package_sha256=package_sha,
    )
    raw_conn.commit()

    rec = get_context_package_by_id(raw_conn, cp_id)
    assert rec.task_id == "task-report"
    assert rec.task_run_id == task_run_id
    assert rec.schema_version == 1
    assert rec.package_json == package_json
    assert rec.package_sha256 == package_sha


def test_report_revision_insert_status_update_and_read(raw_conn):
    task_run_id = _make_task_run(raw_conn, task_id="task-report-2")
    cp_id = insert_context_package(
        raw_conn,
        task_id="task-report-2",
        task_run_id=task_run_id,
        schema_version=1,
        package_json='{"x":1}',
        package_sha256="b" * 64,
    )
    report_id = insert_report_revision(
        raw_conn,
        task_id="task-report-2",
        context_package_id=cp_id,
        context_package_sha256="b" * 64,
        content="# Abstract\n...\n",
        citations_json="[]",
        status="partial",
    )
    raw_conn.commit()

    update_report_status(raw_conn, report_id, status="complete")
    raw_conn.commit()

    rec = get_report_by_id(raw_conn, report_id)
    assert rec.task_id == "task-report-2"
    assert rec.context_package_id == cp_id
    assert rec.context_package_sha256 == "b" * 64
    assert rec.status == "complete"


def test_report_review_insert_and_read(raw_conn):
    task_run_id = _make_task_run(raw_conn, task_id="task-report-3")
    cp_id = insert_context_package(
        raw_conn,
        task_id="task-report-3",
        task_run_id=task_run_id,
        schema_version=1,
        package_json='{"x":1}',
        package_sha256="c" * 64,
    )
    report_id = insert_report_revision(
        raw_conn,
        task_id="task-report-3",
        context_package_id=cp_id,
        context_package_sha256="c" * 64,
        content="# Abstract\n...\n",
        citations_json="[]",
    )
    review_id = insert_report_review(
        raw_conn,
        report_id=report_id,
        task_id="task-report-3",
        raw_review="Looks good",
        citations_checked=4,
        citations_verified=3,
        citation_reviews_json='[{"verified":true}]',
        omissions_json='["Row [@raw:run_attempts:16] missing"]',
        replication_json='{"ops_equal":true}',
        methodology_review="Methodology looks sound.",
        synthesis_json='{"recommendation":"accept","score":0.9,"summary":"ok"}',
        recommendation="accept",
        score=0.9,
    )
    raw_conn.commit()

    rec = get_report_review_by_id(raw_conn, review_id)
    assert rec.report_id == report_id
    assert rec.task_id == "task-report-3"
    assert rec.citations_checked == 4
    assert rec.citations_verified == 3
    assert rec.replication_json == '{"ops_equal":true}'
    assert rec.methodology_review == "Methodology looks sound."
    assert rec.recommendation == "accept"
    assert rec.score == 0.9
