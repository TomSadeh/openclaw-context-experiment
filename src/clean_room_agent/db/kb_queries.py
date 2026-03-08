"""Shared-KB insert/upsert/delete helpers."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from clean_room_agent.db.helpers import _insert_row, _now
from clean_room_agent.db.kb_schema import KB_SCHEMA_VERSION

_VALID_ITEM_CURATION_STATUSES = frozenset({"pending", "curated", "flagged"})
_VALID_AUTHORITY_BANDS = frozenset({"primary", "secondary", "supplementary", "exclude"})
_VALID_SOURCE_USAGE_MODES = frozenset({"reference", "tutorial", "safety_rules", "implementation_book"})
_VALID_CLUSTER_RESOLUTION_STATUSES = frozenset({"pending", "resolved"})
_VALID_OVERLAP_ROLES = frozenset({"canonical", "duplicate", "complementary", "excluded"})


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


def upsert_kb_source_profile(
    conn: sqlite3.Connection,
    *,
    source_id: int,
    default_authority_band: str,
    default_priority_rank: int,
    usage_mode: str,
    max_items_per_query: int,
    max_items_per_topic: int,
    notes: str | None = None,
) -> None:
    """Insert or update the default runtime authority profile for a KB source."""
    if default_authority_band not in _VALID_AUTHORITY_BANDS:
        raise ValueError(
            f"Invalid default_authority_band {default_authority_band!r}. "
            f"Expected one of {sorted(_VALID_AUTHORITY_BANDS)}."
        )
    if usage_mode not in _VALID_SOURCE_USAGE_MODES:
        raise ValueError(
            f"Invalid usage_mode {usage_mode!r}. "
            f"Expected one of {sorted(_VALID_SOURCE_USAGE_MODES)}."
        )
    conn.execute(
        "INSERT INTO kb_source_profiles "
        "(source_id, default_authority_band, default_priority_rank, usage_mode, "
        "max_items_per_query, max_items_per_topic, notes) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(source_id) DO UPDATE SET "
        "default_authority_band = excluded.default_authority_band, "
        "default_priority_rank = excluded.default_priority_rank, "
        "usage_mode = excluded.usage_mode, "
        "max_items_per_query = excluded.max_items_per_query, "
        "max_items_per_topic = excluded.max_items_per_topic, "
        "notes = excluded.notes",
        (
            source_id,
            default_authority_band,
            default_priority_rank,
            usage_mode,
            max_items_per_query,
            max_items_per_topic,
            notes,
        ),
    )


def upsert_kb_source_authority_rule(
    conn: sqlite3.Connection,
    *,
    source_id: int,
    domain: str,
    knowledge_role: str,
    authority_band: str,
    priority_rank: int,
    max_items_per_query: int,
    max_items_per_topic: int,
    note: str | None = None,
) -> int:
    """Insert or update a domain-and-role-specific authority rule for a KB source."""
    if authority_band not in _VALID_AUTHORITY_BANDS:
        raise ValueError(
            f"Invalid authority_band {authority_band!r}. "
            f"Expected one of {sorted(_VALID_AUTHORITY_BANDS)}."
        )
    row = conn.execute(
        "SELECT id FROM kb_source_authority_rules "
        "WHERE source_id = ? AND domain = ? AND knowledge_role = ?",
        (source_id, domain, knowledge_role),
    ).fetchone()
    if row:
        conn.execute(
            "UPDATE kb_source_authority_rules SET "
            "authority_band = ?, priority_rank = ?, max_items_per_query = ?, "
            "max_items_per_topic = ?, note = ? "
            "WHERE id = ?",
            (
                authority_band,
                priority_rank,
                max_items_per_query,
                max_items_per_topic,
                note,
                row["id"],
            ),
        )
        return row["id"]
    return _insert_row(
        conn,
        "kb_source_authority_rules",
        [
            "source_id",
            "domain",
            "knowledge_role",
            "authority_band",
            "priority_rank",
            "max_items_per_query",
            "max_items_per_topic",
            "note",
        ],
        [
            source_id,
            domain,
            knowledge_role,
            authority_band,
            priority_rank,
            max_items_per_query,
            max_items_per_topic,
            note,
        ],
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
        "SELECT rs.source_id, rs.section_key, rs.title AS provenance_title, "
        "rs.section_path AS provenance_path, rs.section_type, "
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
    knowledge_role: str,
    topic_key: str,
) -> None:
    meta = _item_search_metadata(conn, section_id)
    conn.execute(
        "INSERT INTO ref_item_search "
        "(rowid, item_key, label, content, item_type, source_name, source_type, "
        "source_language, provenance_title, provenance_path, section_type, domain, "
        "knowledge_role, topic_key, concepts, related_functions, header, c_standard) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            item_id,
            item_key,
            label or "",
            content,
            item_type,
            meta["source_name"] or "",
            meta["source_type"] or "",
            meta["source_language"] or "",
            meta["provenance_title"] or "",
            meta["provenance_path"] or "",
            meta["section_type"] or "",
            meta["domain"] or "",
            knowledge_role,
            topic_key,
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
    knowledge_role: str = "",
    topic_key: str = "",
    runtime_ready: bool = False,
) -> int:
    """Insert a curated KB item. Returns the item id."""
    if curation_status not in _VALID_ITEM_CURATION_STATUSES:
        raise ValueError(
            f"Invalid curation_status {curation_status!r}. "
            f"Expected one of {sorted(_VALID_ITEM_CURATION_STATUSES)}."
        )
    if curation_status == "curated" and not label:
        raise ValueError("Curated KB items require a non-empty label.")
    if runtime_ready and curation_status != "curated":
        raise ValueError("Runtime-ready KB items must have curation_status='curated'.")
    if runtime_ready and not knowledge_role:
        raise ValueError("Runtime-ready KB items require a non-empty knowledge_role.")
    if runtime_ready and not topic_key:
        raise ValueError("Runtime-ready KB items require a non-empty topic_key.")
    if curation_status in {"curated", "flagged"} and curated_at is None:
        curated_at = _now()

    meta = _item_search_metadata(conn, section_id)

    item_id = _insert_row(
        conn,
        "ref_items",
        [
            "section_id",
            "source_id",
            "section_key",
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
            "domain",
            "knowledge_role",
            "topic_key",
            "provenance_title",
            "provenance_path",
            "runtime_ready",
        ],
        [
            section_id,
            meta["source_id"],
            meta["section_key"],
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
            meta["domain"] or "",
            knowledge_role,
            topic_key,
            meta["provenance_title"] or "",
            meta["provenance_path"] or "",
            int(runtime_ready),
        ],
    )
    if curation_status == "curated" and runtime_ready:
        _index_ref_item_search(
            conn,
            item_id=item_id,
            section_id=section_id,
            item_key=item_key,
            label=label,
            content=content,
            item_type=item_type,
            knowledge_role=knowledge_role,
            topic_key=topic_key,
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


def upsert_kb_overlap_cluster(
    conn: sqlite3.Connection,
    *,
    cluster_key: str,
    topic_key: str,
    knowledge_role: str,
    resolution_status: str,
    preferred_item_key: str | None = None,
    preferred_source_id: int | None = None,
    resolution_method: str | None = None,
    resolution_reason: str | None = None,
    reviewed_model: str | None = None,
    reviewed_at: str | None = None,
) -> int:
    """Insert or update a curated overlap-resolution cluster."""
    if resolution_status not in _VALID_CLUSTER_RESOLUTION_STATUSES:
        raise ValueError(
            f"Invalid resolution_status {resolution_status!r}. "
            f"Expected one of {sorted(_VALID_CLUSTER_RESOLUTION_STATUSES)}."
        )
    row = conn.execute(
        "SELECT id FROM kb_overlap_clusters WHERE cluster_key = ?",
        (cluster_key,),
    ).fetchone()
    if row:
        conn.execute(
            "UPDATE kb_overlap_clusters SET "
            "topic_key = ?, knowledge_role = ?, resolution_status = ?, "
            "preferred_item_key = ?, preferred_source_id = ?, "
            "resolution_method = ?, resolution_reason = ?, "
            "reviewed_model = ?, reviewed_at = ? "
            "WHERE id = ?",
            (
                topic_key,
                knowledge_role,
                resolution_status,
                preferred_item_key,
                preferred_source_id,
                resolution_method,
                resolution_reason,
                reviewed_model,
                reviewed_at,
                row["id"],
            ),
        )
        return row["id"]
    return _insert_row(
        conn,
        "kb_overlap_clusters",
        [
            "cluster_key",
            "topic_key",
            "knowledge_role",
            "resolution_status",
            "preferred_item_key",
            "preferred_source_id",
            "resolution_method",
            "resolution_reason",
            "reviewed_model",
            "reviewed_at",
        ],
        [
            cluster_key,
            topic_key,
            knowledge_role,
            resolution_status,
            preferred_item_key,
            preferred_source_id,
            resolution_method,
            resolution_reason,
            reviewed_model,
            reviewed_at,
        ],
    )


def replace_kb_overlap_cluster_items(
    conn: sqlite3.Connection,
    *,
    cluster_id: int,
    items: list[dict[str, str | None]],
) -> None:
    """Replace the member items for an overlap cluster in one operation."""
    conn.execute(
        "DELETE FROM kb_overlap_cluster_items WHERE cluster_id = ?",
        (cluster_id,),
    )
    for item in items:
        overlap_role = item["overlap_role"]
        if overlap_role not in _VALID_OVERLAP_ROLES:
            raise ValueError(
                f"Invalid overlap_role {overlap_role!r}. "
                f"Expected one of {sorted(_VALID_OVERLAP_ROLES)}."
            )
        conn.execute(
            "INSERT INTO kb_overlap_cluster_items "
            "(cluster_id, item_key, overlap_role, complements_item_key) "
            "VALUES (?, ?, ?, ?)",
            (
                cluster_id,
                item["item_key"],
                overlap_role,
                item.get("complements_item_key"),
            ),
        )


def refresh_kb_manifest(
    conn: sqlite3.Connection,
    *,
    extractor_versions: dict[str, str] | None = None,
    authority_policy_version: str | None = None,
    authority_manifest_hash: str | None = None,
    overlap_curation_version: str | None = None,
    topic_taxonomy_version: str | None = None,
    topic_taxonomy_hash: str | None = None,
) -> str:
    """Recompute and persist the KB manifest. Returns the new `kb_build_id`."""
    row = conn.execute(
        "SELECT extractor_versions_json, authority_policy_version, authority_manifest_hash, "
        "overlap_curation_version, topic_taxonomy_version, topic_taxonomy_hash "
        "FROM kb_manifest WHERE id = 1"
    ).fetchone()
    merged_versions: dict[str, str] = {}
    if row is not None and row["extractor_versions_json"]:
        merged_versions.update(json.loads(row["extractor_versions_json"]))
    if extractor_versions:
        merged_versions.update(extractor_versions)
    if row is not None:
        if authority_policy_version is None:
            authority_policy_version = row["authority_policy_version"]
        if authority_manifest_hash is None:
            authority_manifest_hash = row["authority_manifest_hash"]
        if overlap_curation_version is None:
            overlap_curation_version = row["overlap_curation_version"]
        if topic_taxonomy_version is None:
            topic_taxonomy_version = row["topic_taxonomy_version"]
        if topic_taxonomy_hash is None:
            topic_taxonomy_hash = row["topic_taxonomy_hash"]

    source_rows = conn.execute(
        "SELECT src.name, src.source_type, src.source_language, src.path, src.format, "
        "(SELECT COUNT(*) FROM ref_sections rs WHERE rs.source_id = src.id) AS section_count, "
        "(SELECT COUNT(*) FROM ref_items ri "
        " JOIN ref_sections rs2 ON rs2.id = ri.section_id "
        " WHERE rs2.source_id = src.id) AS item_count, "
        "(SELECT COUNT(*) FROM ref_items ri "
        " WHERE ri.source_id = src.id AND ri.runtime_ready = 1) AS runtime_ready_item_count "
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
            "runtime_ready_item_count": row["runtime_ready_item_count"],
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
            "authority_policy_version": authority_policy_version,
            "authority_manifest_hash": authority_manifest_hash,
            "overlap_curation_version": overlap_curation_version,
            "topic_taxonomy_version": topic_taxonomy_version,
            "topic_taxonomy_hash": topic_taxonomy_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    kb_build_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    now = _now()
    conn.execute(
        "INSERT INTO kb_manifest "
        "(id, schema_version, kb_build_id, source_catalog_json, extractor_versions_json, "
        "authority_policy_version, authority_manifest_hash, overlap_curation_version, "
        "topic_taxonomy_version, topic_taxonomy_hash, built_at) "
        "VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(id) DO UPDATE SET "
        "schema_version = excluded.schema_version, "
        "kb_build_id = excluded.kb_build_id, "
        "source_catalog_json = excluded.source_catalog_json, "
        "extractor_versions_json = excluded.extractor_versions_json, "
        "authority_policy_version = excluded.authority_policy_version, "
        "authority_manifest_hash = excluded.authority_manifest_hash, "
        "overlap_curation_version = excluded.overlap_curation_version, "
        "topic_taxonomy_version = excluded.topic_taxonomy_version, "
        "topic_taxonomy_hash = excluded.topic_taxonomy_hash, "
        "built_at = excluded.built_at",
        (
            KB_SCHEMA_VERSION,
            kb_build_id,
            source_catalog_json,
            extractor_versions_json,
            authority_policy_version,
            authority_manifest_hash,
            overlap_curation_version,
            topic_taxonomy_version,
            topic_taxonomy_hash,
            now,
        ),
    )
    return kb_build_id
