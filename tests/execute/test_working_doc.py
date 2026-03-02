"""Tests for deterministic working-doc capture and assembly."""

from __future__ import annotations

from clean_room_agent.db.session_helpers import get_state, set_state
from clean_room_agent.execute.dataclasses import NoteEntry, WorkingDocResult
from clean_room_agent.execute.working_doc import (
    assemble_working_doc,
    capture_note,
    collect_notes,
)


def test_capture_note_round_trip(session_conn):
    key = capture_note(
        session_conn,
        category="decision",
        module="planner",
        title="Choose strategy",
        content="We selected decomposed planning for reliability.",
        related_files=["src/a.py"],
    )
    assert key.startswith("note:000001:decision:")
    payload = get_state(session_conn, key)
    assert payload["title"] == "Choose strategy"
    assert payload["related_files"] == ["src/a.py"]


def test_capture_note_duplicate_titles_do_not_overwrite(session_conn):
    key1 = capture_note(
        session_conn,
        category="status",
        module="orchestrator",
        title="Part done",
        content="First.",
        related_files=[],
    )
    key2 = capture_note(
        session_conn,
        category="status",
        module="orchestrator",
        title="Part done",
        content="Second.",
        related_files=[],
    )
    assert key1 != key2
    assert get_state(session_conn, key1)["content"] == "First."
    assert get_state(session_conn, key2)["content"] == "Second."


def test_capture_note_invalid_category_raises(session_conn):
    import pytest

    with pytest.raises(ValueError, match="Invalid note category"):
        capture_note(
            session_conn,
            category="unknown",
            module="planner",
            title="x",
            content="y",
            related_files=[],
        )


def test_capture_note_invalid_related_files_raises(session_conn):
    import pytest

    with pytest.raises(ValueError, match="related_files must be a list\\[str\\]"):
        capture_note(
            session_conn,
            category="decision",
            module="planner",
            title="x",
            content="y",
            related_files=["ok.py", 3],  # type: ignore[list-item]
        )


def test_collect_notes_sorted_deterministically(session_conn):
    key2 = capture_note(
        session_conn,
        category="status",
        module="m",
        title="B",
        content="b",
        related_files=[],
    )
    key1 = capture_note(
        session_conn,
        category="status",
        module="m",
        title="A",
        content="a",
        related_files=[],
    )
    v1 = get_state(session_conn, key1)
    v2 = get_state(session_conn, key2)
    v1["timestamp"] = "2026-01-01T00:00:00+00:00"
    v2["timestamp"] = "2026-01-01T00:00:00+00:00"
    set_state(session_conn, key1, v1)
    set_state(session_conn, key2, v2)

    notes = collect_notes(session_conn)
    assert [n.title for n in notes] == ["B", "A"]


def test_collect_notes_rejects_malformed_payload_non_dict(session_conn):
    import pytest

    capture_note(
        session_conn,
        category="status",
        module="m",
        title="Good",
        content="ok",
        related_files=[],
    )
    set_state(session_conn, "note:999999:status:bad", "oops")
    with pytest.raises(RuntimeError, match="Malformed note payload"):
        collect_notes(session_conn)


def test_collect_notes_rejects_malformed_payload_invalid_shape(session_conn):
    import pytest

    capture_note(
        session_conn,
        category="status",
        module="m",
        title="Good",
        content="ok",
        related_files=[],
    )
    set_state(session_conn, "note:999998:status:bad2", {"category": "status"})
    with pytest.raises(RuntimeError, match="Malformed note payload"):
        collect_notes(session_conn)


def test_assemble_working_doc_empty(tmp_repo, session_conn):
    result = assemble_working_doc(
        session_conn,
        task_id="TASK-EMPTY",
        task_description="Nothing to do",
        repo_path=tmp_repo,
        status="failed",
    )
    assert result.status == "empty"
    assert result.note_count == 0
    text = (tmp_repo / ".clean_room" / "reports" / "TASK-EMPTY" / "working_doc.md").read_text(encoding="utf-8")
    assert "No structured notes were captured" in text


def test_assemble_working_doc_grouped_output(tmp_repo, session_conn):
    capture_note(
        session_conn,
        category="decision",
        module="planner",
        title="Route",
        content="Used decomposed planning.",
        related_files=["src/planner.py"],
    )
    capture_note(
        session_conn,
        category="failure",
        module="compiler",
        title="Compile issue",
        content="Missing include detected.",
        related_files=["src/a.c"],
    )
    result = assemble_working_doc(
        session_conn,
        task_id="TASK-1",
        task_description="Implement feature",
        repo_path=tmp_repo,
        status="complete",
    )
    assert result.status == "complete"
    assert result.note_count == 2
    assert result.categories == {"decision": 1, "failure": 1}
    text = (tmp_repo / ".clean_room" / "reports" / "TASK-1" / "working_doc.md").read_text(encoding="utf-8")
    assert "## Decision" in text
    assert "## Failure" in text
    assert "- Module: planner" in text
    assert "- Related Files: src/planner.py" in text


def test_note_entry_round_trip():
    entry = NoteEntry(
        category="status",
        module="orchestrator",
        title="Done",
        content="Complete.",
        related_files=[],
        timestamp="2026-01-01T00:00:00+00:00",
    )
    restored = NoteEntry.from_dict(entry.to_dict())
    assert restored == entry


def test_working_doc_result_round_trip():
    result = WorkingDocResult(
        task_id="TASK",
        status="complete",
        note_count=2,
        output_path="/tmp/working_doc.md",
        categories={"decision": 1, "status": 1},
    )
    restored = WorkingDocResult.from_dict(result.to_dict())
    assert restored == result
