"""Deterministic working-doc capture and assembly."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from clean_room_agent.db.session_helpers import get_state, list_keys, set_state
from clean_room_agent.execute.dataclasses import NoteEntry, WorkingDocResult

VALID_CATEGORIES: tuple[str, ...] = ("decision", "failure", "gotcha", "limitation", "status")
CATEGORY_ORDER: tuple[str, ...] = ("decision", "failure", "gotcha", "limitation", "status")


def _slugify_title(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.strip().lower()).strip("-")
    return slug or "untitled"


def _next_sequence(session_conn) -> int:
    raw_seq = get_state(session_conn, "notes:seq")
    seq = 0 if raw_seq is None else int(raw_seq)
    seq += 1
    set_state(session_conn, "notes:seq", seq)
    return seq


def _parse_seq_from_key(key: str) -> int:
    parts = key.split(":", 3)
    if len(parts) < 4:
        raise RuntimeError(f"Malformed note key (expected note:<seq>:<category>:<slug>): {key!r}")
    if not parts[1].isdigit():
        raise RuntimeError(f"Malformed note key sequence (expected digits): {key!r}")
    return int(parts[1])


def capture_note(
    session_conn,
    *,
    category: str,
    module: str,
    title: str,
    content: str,
    related_files: list[str],
) -> str:
    """Capture one structured execution note in session state."""
    if category not in VALID_CATEGORIES:
        raise ValueError(
            f"Invalid note category {category!r}; expected one of {VALID_CATEGORIES}"
        )
    if not isinstance(related_files, list) or any(not isinstance(p, str) for p in related_files):
        raise ValueError("related_files must be a list[str]")

    seq = _next_sequence(session_conn)
    slug = _slugify_title(title)
    key = f"note:{seq:06d}:{category}:{slug}"
    note = NoteEntry(
        category=category,
        module=module,
        title=title,
        content=content,
        related_files=related_files,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    set_state(session_conn, key, note.to_dict())
    return key


def collect_notes(session_conn) -> list[NoteEntry]:
    """Load and deterministically sort session notes."""
    rows: list[tuple[str, int, NoteEntry]] = []
    for key in list_keys(session_conn, prefix="note:"):
        value = get_state(session_conn, key)
        if not isinstance(value, dict):
            raise RuntimeError(
                f"Malformed note payload for key={key!r}: expected dict, got {type(value).__name__}"
            )
        try:
            note = NoteEntry.from_dict(value)
        except Exception as exc:
            raise RuntimeError(f"Malformed note payload for key={key!r}: {exc}") from exc
        rows.append((key, _parse_seq_from_key(key), note))
    rows.sort(key=lambda row: (row[2].timestamp or "", row[1], row[0]))
    return [row[2] for row in rows]


def assemble_working_doc(
    session_conn,
    task_id: str,
    task_description: str,
    repo_path: Path,
    *,
    status: str,
) -> WorkingDocResult:
    """Render deterministic markdown from captured notes."""
    notes = collect_notes(session_conn)
    grouped: dict[str, list[NoteEntry]] = defaultdict(list)
    for note in notes:
        grouped[note.category].append(note)

    report_dir = repo_path / ".clean_room" / "reports" / task_id
    report_dir.mkdir(parents=True, exist_ok=True)
    output_path = report_dir / "working_doc.md"

    lines = [
        "# Working Document",
        "",
        f"- Task ID: {task_id}",
        f"- Task: {task_description}",
        f"- Final Status: {status}",
        f"- Note Count: {len(notes)}",
        "",
    ]
    if not notes:
        lines.extend(
            [
                "No structured notes were captured during this run.",
                "",
            ]
        )
    else:
        for category in CATEGORY_ORDER:
            category_notes = grouped.get(category, [])
            if not category_notes:
                continue
            lines.append(f"## {category.title()}")
            lines.append("")
            for note in category_notes:
                lines.append(f"### {note.title}")
                lines.append(f"- Module: {note.module}")
                lines.append(f"- Timestamp (UTC): {note.timestamp}")
                if note.related_files:
                    lines.append(f"- Related Files: {', '.join(note.related_files)}")
                lines.append("")
                lines.append(note.content)
                lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    category_counts = {cat: len(grouped.get(cat, [])) for cat in CATEGORY_ORDER if grouped.get(cat)}
    return WorkingDocResult(
        task_id=task_id,
        status="empty" if not notes else "complete",
        note_count=len(notes),
        output_path=str(output_path),
        categories=category_counts,
    )
