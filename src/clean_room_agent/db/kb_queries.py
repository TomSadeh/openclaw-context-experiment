"""Shared-KB insert/upsert/delete helpers."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from clean_room_agent.db.helpers import _insert_row, _now
from clean_room_agent.db.kb_schema import KB_SCHEMA_VERSION

_VALID_ITEM_CURATION_STATUSES = frozenset({"pending", "curated", "flagged"})


def upsert_ref_source(
    conn: sqlite3.Connection,
    *,
    name: str,
    source_type: str,
    source_language: str,
    path: str,
    format_: str,
) -> int:
    """Insert or update a KB reference source. Returns the source id."""
    now = _now()
    row = conn.execute("SELECT id FROM ref_sources WHERE name = ?", (name,)).fetchone()
    if row:
        conn.execute(
            "UPDATE ref_sources SET source_type = ?, source_language = ?, path = ?, format = ?, indexed_at = ? "
            "WHERE id = ?",
            (source_type, source_language, path, format_, now, row["id"]),
        )
        return row["id"]
    return _insert_row(
        conn,
        "ref_sources",
        ["name", "source_type", "source_language", "path", "format", "indexed_at"],
        [name, source_type, source_language, path, format_, now],
    )


def insert_ref_section(
    conn: sqlite3.Connection,
    *,
    source_id: int,
    section_key: str,
    title: str,
    section_path: str,
    content: str,
    content_hash: str,
    size_bytes: int,
    section_type: str,
    ordering: int,
    parent_section_id: int | None = None,
    source_file: str | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
) -> int:
    """Insert a KB reference section. Returns the section id."""
    return _insert_row(
        conn,
        "ref_sections",
        [
            "source_id",
            "section_key",
            "title",
            "section_path",
            "content",
            "content_hash",
            "size_bytes",
            "section_type",
            "parent_section_id",
            "source_file",
            "start_line",
            "end_line",
            "ordering",
        ],
        [
            source_id,
            section_key,
            title,
            section_path,
            content,
            content_hash,
            size_bytes,
            section_type,
            parent_section_id,
            source_file,
            start_line,
            end_line,
            ordering,
        ],
    )


def insert_ref_section_metadata(
    conn: sqlite3.Connection,
    *,
    section_id: int,
    domain: str | None = None,
    concepts: str | None = None,
    c_standard: str | None = None,
    header: str | None = None,
    related_functions: str | None = None,
) -> None:
    """Insert metadata for a KB reference section."""
    conn.execute(
        "INSERT INTO ref_section_metadata "
        "(section_id, domain, concepts, c_standard, header, related_functions) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (section_id, domain, concepts, c_standard, header, related_functions),
    )


def delete_ref_sections_for_source(conn: sqlite3.Connection, source_id: int) -> int:
    """Delete all sections for a source. Cascades to metadata and items."""
    conn.execute(
        "DELETE FROM ref_item_search WHERE rowid IN ("
        "SELECT ri.id FROM ref_items ri "
        "JOIN ref_sections rs ON rs.id = ri.section_id "
        "WHERE rs.source_id = ?"
        ")",
        (source_id,),
    )
    cursor = conn.execute(
        "DELETE FROM ref_sections WHERE source_id = ?",
        (source_id,),
    )
    return cursor.rowcount


def _item_search_metadata(conn: sqlite3.Connection, section_id: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT rs.title AS section_title, rs.section_path, rs.section_type, "
        "src.name AS source_name, src.source_type, src.source_language, "
        "rsm.domain, rsm.concepts, rsm.related_functions, rsm.header, rsm.c_standard "
        "FROM ref_sections rs "
        "JOIN ref_sources src ON src.id = rs.source_id "
        "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
        "WHERE rs.id = ?",
        (section_id,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"KB section {section_id} missing while indexing ref_item_search")
    return row


def _index_ref_item_search(
    conn: sqlite3.Connection,
    *,
    item_id: int,
    section_id: int,
    item_key: str,
    label: str | None,
    content: str,
    item_type: str,
) -> None:
    meta = _item_search_metadata(conn, section_id)
    conn.execute(
        "INSERT INTO ref_item_search "
        "(rowid, item_key, label, content, item_type, source_name, source_type, "
        "section_title, section_path, section_type, domain, concepts, related_functions, header, c_standard) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            item_id,
            item_key,
            label or "",
            content,
            item_type,
            meta["source_name"] or "",
            meta["source_type"] or "",
            meta["section_title"] or "",
            meta["section_path"] or "",
            meta["section_type"] or "",
            meta["domain"] or "",
            meta["concepts"] or "",
            meta["related_functions"] or "",
            meta["header"] or "",
            meta["c_standard"] or "",
        ),
    )


def insert_ref_item(
    conn: sqlite3.Connection,
    *,
    section_id: int,
    item_key: str,
    item_type: str,
    start_line: int,
    end_line: int,
    content: str,
    confidence: str,
    ordering: int,
    label: str | None = None,
    needs_review: bool = False,
    curation_status: str,
    curated_by: str | None = None,
    curated_at: str | None = None,
) -> int:
    """Insert a curated KB item. Returns the item id."""
    if curation_status not in _VALID_ITEM_CURATION_STATUSES:
        raise ValueError(
            f"Invalid curation_status {curation_status!r}. "
            f"Expected one of {sorted(_VALID_ITEM_CURATION_STATUSES)}."
        )
    if curation_status == "curated" and not label:
        raise ValueError("Curated KB items require a non-empty label.")
    if curation_status in {"curated", "flagged"} and curated_at is None:
        curated_at = _now()

    item_id = _insert_row(
        conn,
        "ref_items",
        [
            "section_id",
            "item_key",
            "item_type",
            "start_line",
            "end_line",
            "content",
            "confidence",
            "label",
            "needs_review",
            "curation_status",
            "curated_by",
            "curated_at",
            "ordering",
        ],
        [
            section_id,
            item_key,
            item_type,
            start_line,
            end_line,
            content,
            confidence,
            label,
            int(needs_review),
            curation_status,
            curated_by,
            curated_at,
            ordering,
        ],
    )
    if curation_status == "curated":
        _index_ref_item_search(
            conn,
            item_id=item_id,
            section_id=section_id,
            item_key=item_key,
            label=label,
            content=content,
            item_type=item_type,
        )
    return item_id


def delete_ref_items_for_section(conn: sqlite3.Connection, section_id: int) -> int:
    """Delete all items for one section. Returns count deleted."""
    conn.execute(
        "DELETE FROM ref_item_search WHERE rowid IN (SELECT id FROM ref_items WHERE section_id = ?)",
        (section_id,),
    )
    cursor = conn.execute(
        "DELETE FROM ref_items WHERE section_id = ?",
        (section_id,),
    )
    return cursor.rowcount


def delete_ref_items_for_source(conn: sqlite3.Connection, source_id: int) -> int:
    """Delete all items for all sections in a source. Returns count deleted."""
    conn.execute(
        "DELETE FROM ref_item_search WHERE rowid IN ("
        "SELECT ri.id FROM ref_items ri "
        "JOIN ref_sections rs ON rs.id = ri.section_id "
        "WHERE rs.source_id = ?"
        ")",
        (source_id,),
    )
    cursor = conn.execute(
        "DELETE FROM ref_items WHERE section_id IN "
        "(SELECT id FROM ref_sections WHERE source_id = ?)",
        (source_id,),
    )
    return cursor.rowcount


def get_ref_items_for_section(
    conn: sqlite3.Connection,
    section_id: int,
) -> list[dict]:
    """Get all items for a section ordered by `ordering`."""
    rows = conn.execute(
        "SELECT * FROM ref_items WHERE section_id = ? ORDER BY ordering",
        (section_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_ref_items_by_keys(
    conn: sqlite3.Connection,
    item_keys: list[str],
) -> list[dict]:
    """Get items by stable item keys preserving requested order."""
    if not item_keys:
        return []
    placeholders = ",".join("?" for _ in item_keys)
    rows = conn.execute(
        f"SELECT * FROM ref_items WHERE item_key IN ({placeholders})",
        item_keys,
    ).fetchall()
    rows_by_key = {row["item_key"]: dict(row) for row in rows}
    return [rows_by_key[item_key] for item_key in item_keys if item_key in rows_by_key]


def refresh_kb_manifest(
    conn: sqlite3.Connection,
    *,
    extractor_versions: dict[str, str] | None = None,
) -> str:
    """Recompute and persist the KB manifest. Returns the new `kb_build_id`."""
    row = conn.execute(
        "SELECT extractor_versions_json FROM kb_manifest WHERE id = 1"
    ).fetchone()
    merged_versions: dict[str, str] = {}
    if row is not None and row["extractor_versions_json"]:
        merged_versions.update(json.loads(row["extractor_versions_json"]))
    if extractor_versions:
        merged_versions.update(extractor_versions)

    source_rows = conn.execute(
        "SELECT src.name, src.source_type, src.source_language, src.path, src.format, "
        "(SELECT COUNT(*) FROM ref_sections rs WHERE rs.source_id = src.id) AS section_count, "
        "(SELECT COUNT(*) FROM ref_items ri "
        " JOIN ref_sections rs2 ON rs2.id = ri.section_id "
        " WHERE rs2.source_id = src.id) AS item_count "
        "FROM ref_sources src ORDER BY src.name"
    ).fetchall()
    source_catalog = [
        {
            "name": row["name"],
            "source_type": row["source_type"],
            "source_language": row["source_language"],
            "path": row["path"],
            "format": row["format"],
            "section_count": row["section_count"],
            "item_count": row["item_count"],
        }
        for row in source_rows
    ]
    source_catalog_json = json.dumps(
        source_catalog,
        sort_keys=True,
        separators=(",", ":"),
    )
    extractor_versions_json = json.dumps(
        merged_versions,
        sort_keys=True,
        separators=(",", ":"),
    )
    payload = json.dumps(
        {
            "schema_version": KB_SCHEMA_VERSION,
            "source_catalog": source_catalog,
            "extractor_versions": merged_versions,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    kb_build_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    now = _now()
    conn.execute(
        "INSERT INTO kb_manifest "
        "(id, schema_version, kb_build_id, source_catalog_json, extractor_versions_json, built_at) "
        "VALUES (1, ?, ?, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET "
        "schema_version = excluded.schema_version, "
        "kb_build_id = excluded.kb_build_id, "
        "source_catalog_json = excluded.source_catalog_json, "
        "extractor_versions_json = excluded.extractor_versions_json, "
        "built_at = excluded.built_at",
        (
            KB_SCHEMA_VERSION,
            kb_build_id,
            source_catalog_json,
            extractor_versions_json,
            now,
        ),
    )
    return kb_build_id
