"""Curated DB insert/upsert/delete helpers."""

import sqlite3

from clean_room_agent.db.helpers import _insert_row, _now


def upsert_repo(conn: sqlite3.Connection, path: str, remote_url: str | None) -> int:
    """Insert or update a repo. Returns the repo id."""
    now = _now()
    row = conn.execute("SELECT id FROM repos WHERE path = ?", (path,)).fetchone()
    if row:
        conn.execute(
            "UPDATE repos SET remote_url = ?, indexed_at = ? WHERE id = ?",
            (remote_url, now, row["id"]),
        )
        return row["id"]
    return _insert_row(conn, "repos",
        ["path", "remote_url", "indexed_at"],
        [path, remote_url, now],
    )


def upsert_file(
    conn: sqlite3.Connection,
    repo_id: int,
    path: str,
    language: str,
    content_hash: str,
    size_bytes: int,
    file_source: str = "project",
) -> int:
    """Insert or update a file record. Returns the file id."""
    row = conn.execute(
        "SELECT id FROM files WHERE repo_id = ? AND path = ?",
        (repo_id, path),
    ).fetchone()
    if row:
        conn.execute(
            "UPDATE files SET language = ?, content_hash = ?, size_bytes = ?, file_source = ? WHERE id = ?",
            (language, content_hash, size_bytes, file_source, row["id"]),
        )
        return row["id"]
    cursor = conn.execute(
        "INSERT INTO files (repo_id, path, language, content_hash, size_bytes, file_source) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (repo_id, path, language, content_hash, size_bytes, file_source),
    )
    return cursor.lastrowid


def insert_symbol(
    conn: sqlite3.Connection,
    file_id: int,
    name: str,
    kind: str,
    start_line: int,
    end_line: int,
    signature: str | None = None,
    parent_symbol_id: int | None = None,
) -> int:
    """Insert a symbol. Returns the symbol id."""
    return _insert_row(conn, "symbols",
        ["file_id", "name", "kind", "start_line", "end_line", "signature", "parent_symbol_id"],
        [file_id, name, kind, start_line, end_line, signature, parent_symbol_id],
    )


def insert_docstring(
    conn: sqlite3.Connection,
    file_id: int,
    content: str,
    format_: str | None = None,
    parsed_fields: str | None = None,
    symbol_id: int | None = None,
) -> int:
    """Insert a docstring. Returns the docstring id."""
    return _insert_row(conn, "docstrings",
        ["symbol_id", "file_id", "content", "format", "parsed_fields"],
        [symbol_id, file_id, content, format_, parsed_fields],
    )


def insert_inline_comment(
    conn: sqlite3.Connection,
    file_id: int,
    line: int,
    content: str,
    kind: str | None = None,
    is_rationale: bool = False,
    symbol_id: int | None = None,
) -> int:
    """Insert an inline comment. Returns the comment id."""
    return _insert_row(conn, "inline_comments",
        ["file_id", "symbol_id", "line", "content", "kind", "is_rationale"],
        [file_id, symbol_id, line, content, kind, int(is_rationale)],
    )


def insert_dependency(
    conn: sqlite3.Connection,
    source_file_id: int,
    target_file_id: int,
    kind: str,
) -> int:
    """Insert a file-level dependency edge. Returns the dependency id."""
    return _insert_row(conn, "dependencies",
        ["source_file_id", "target_file_id", "kind"],
        [source_file_id, target_file_id, kind],
    )


def insert_symbol_reference(
    conn: sqlite3.Connection,
    caller_symbol_id: int,
    callee_symbol_id: int,
    reference_kind: str,
) -> int:
    """Insert a symbol-level reference edge. Returns the reference id."""
    return _insert_row(conn, "symbol_references",
        ["caller_symbol_id", "callee_symbol_id", "reference_kind"],
        [caller_symbol_id, callee_symbol_id, reference_kind],
    )


def upsert_file_metadata(
    conn: sqlite3.Connection,
    file_id: int,
    purpose: str | None = None,
    module: str | None = None,
    domain: str | None = None,
    concepts: str | None = None,
    public_api_surface: str | None = None,
    complexity_notes: str | None = None,
) -> None:
    """Insert or update file metadata (from enrichment promotion)."""
    conn.execute(
        "INSERT INTO file_metadata "
        "(file_id, purpose, module, domain, concepts, public_api_surface, complexity_notes) "
        "VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(file_id) DO UPDATE SET "
        "purpose = excluded.purpose, module = excluded.module, domain = excluded.domain, "
        "concepts = excluded.concepts, public_api_surface = excluded.public_api_surface, "
        "complexity_notes = excluded.complexity_notes",
        (file_id, purpose, module, domain, concepts, public_api_surface, complexity_notes),
    )


def upsert_ref_source(
    conn: sqlite3.Connection,
    name: str,
    source_type: str,
    path: str,
    format_: str,
) -> int:
    """Insert or update a reference source. Returns the source id."""
    now = _now()
    row = conn.execute("SELECT id FROM ref_sources WHERE name = ?", (name,)).fetchone()
    if row:
        conn.execute(
            "UPDATE ref_sources SET source_type = ?, path = ?, format = ?, indexed_at = ? WHERE id = ?",
            (source_type, path, format_, now, row["id"]),
        )
        return row["id"]
    return _insert_row(conn, "ref_sources",
        ["name", "source_type", "path", "format", "indexed_at"],
        [name, source_type, path, format_, now],
    )


def insert_ref_section(
    conn: sqlite3.Connection,
    source_id: int,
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
    """Insert a reference section. Returns the section id."""
    return _insert_row(conn, "ref_sections",
        ["source_id", "title", "section_path", "content", "content_hash",
         "size_bytes", "section_type", "parent_section_id", "source_file",
         "start_line", "end_line", "ordering"],
        [source_id, title, section_path, content, content_hash,
         size_bytes, section_type, parent_section_id, source_file,
         start_line, end_line, ordering],
    )


def insert_ref_section_metadata(
    conn: sqlite3.Connection,
    section_id: int,
    domain: str | None = None,
    concepts: str | None = None,
    c_standard: str | None = None,
    header: str | None = None,
    related_functions: str | None = None,
) -> None:
    """Insert metadata for a reference section."""
    conn.execute(
        "INSERT INTO ref_section_metadata "
        "(section_id, domain, concepts, c_standard, header, related_functions) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (section_id, domain, concepts, c_standard, header, related_functions),
    )


def upsert_kb_file_bridge(
    conn: sqlite3.Connection,
    file_id: int,
    section_id: int,
) -> None:
    """Insert or update the bridge between a KB file row and ref_section."""
    conn.execute(
        "INSERT INTO kb_file_bridge (file_id, section_id) VALUES (?, ?) "
        "ON CONFLICT(file_id) DO UPDATE SET section_id = excluded.section_id",
        (file_id, section_id),
    )


def delete_ref_sections_for_source(conn: sqlite3.Connection, source_id: int) -> int:
    """Delete all sections (and their metadata) for a source. Returns count deleted."""
    conn.execute(
        "DELETE FROM ref_section_metadata WHERE section_id IN "
        "(SELECT id FROM ref_sections WHERE source_id = ?)",
        (source_id,),
    )
    cursor = conn.execute(
        "DELETE FROM ref_sections WHERE source_id = ?", (source_id,),
    )
    return cursor.rowcount


def delete_bridge_files_for_source(conn: sqlite3.Connection, source_name: str) -> int:
    """Delete bridge files and their metadata for a knowledge base source.

    Deletes child-first (file_metadata before files) to maintain referential integrity.
    Scoped to file_source='knowledge_base' with path prefix 'kb/{source_name}/'.
    Returns the number of files rows deleted.
    """
    pattern = f"kb/{source_name}/%"
    conn.execute(
        "DELETE FROM file_metadata WHERE file_id IN "
        "(SELECT id FROM files WHERE file_source = 'knowledge_base' AND path LIKE ?)",
        (pattern,),
    )
    cursor = conn.execute(
        "DELETE FROM files WHERE file_source = 'knowledge_base' AND path LIKE ?",
        (pattern,),
    )
    return cursor.rowcount


def insert_ref_item(
    conn: sqlite3.Connection,
    section_id: int,
    item_type: str,
    start_line: int,
    end_line: int,
    content: str,
    confidence: str,
    ordering: int,
    label: str | None = None,
    needs_review: bool = False,
) -> int:
    """Insert a curated item for a reference section. Returns the item id."""
    return _insert_row(conn, "ref_items",
        ["section_id", "item_type", "start_line", "end_line", "content",
         "confidence", "label", "needs_review", "ordering"],
        [section_id, item_type, start_line, end_line, content,
         confidence, label, int(needs_review), ordering],
    )


def delete_ref_items_for_section(conn: sqlite3.Connection, section_id: int) -> int:
    """Delete all items for a section. Returns count deleted."""
    cursor = conn.execute(
        "DELETE FROM ref_items WHERE section_id = ?", (section_id,),
    )
    return cursor.rowcount


def delete_ref_items_for_source(conn: sqlite3.Connection, source_id: int) -> int:
    """Delete all items for all sections of a source. Returns count deleted."""
    cursor = conn.execute(
        "DELETE FROM ref_items WHERE section_id IN "
        "(SELECT id FROM ref_sections WHERE source_id = ?)",
        (source_id,),
    )
    return cursor.rowcount


def get_ref_items_for_section(
    conn: sqlite3.Connection,
    section_id: int,
    item_type: str | None = None,
) -> list[dict]:
    """Get all items for a section, optionally filtered by type."""
    if item_type:
        rows = conn.execute(
            "SELECT * FROM ref_items WHERE section_id = ? AND item_type = ? "
            "ORDER BY ordering",
            (section_id, item_type),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM ref_items WHERE section_id = ? ORDER BY ordering",
            (section_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_ref_items_by_ids(
    conn: sqlite3.Connection,
    item_ids: list[int],
) -> list[dict]:
    """Get items by their IDs. Returns them in the requested order."""
    if not item_ids:
        return []
    placeholders = ",".join("?" for _ in item_ids)
    rows = conn.execute(
        f"SELECT * FROM ref_items WHERE id IN ({placeholders})",
        item_ids,
    ).fetchall()
    # Return in requested order
    by_id = {r["id"]: dict(r) for r in rows}
    return [by_id[i] for i in item_ids if i in by_id]


def get_ref_section_content_by_file_id(
    conn: sqlite3.Connection,
    file_id: int,
) -> str | None:
    """Get reference section content via the explicit KB bridge table."""
    row = conn.execute(
        "SELECT rs.content FROM kb_file_bridge kfb "
        "JOIN ref_sections rs ON rs.id = kfb.section_id "
        "WHERE kfb.file_id = ?",
        (file_id,),
    ).fetchone()
    return row["content"] if row else None


def clear_file_children(conn: sqlite3.Connection, file_id: int) -> None:
    """Delete child data owned by a file, keeping the file row itself.

    Use this when re-indexing a changed file so the file_id is preserved.
    Only deletes data that "belongs" to this file:
    - Outgoing dependencies (source_file_id), NOT incoming from other files
    - Symbol references involving this file's symbols
    - Docstrings, comments, metadata, symbols
    """
    conn.execute(
        "DELETE FROM symbol_references WHERE caller_symbol_id IN "
        "(SELECT id FROM symbols WHERE file_id = ?) "
        "OR callee_symbol_id IN (SELECT id FROM symbols WHERE file_id = ?)",
        (file_id, file_id),
    )
    conn.execute("DELETE FROM docstrings WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM inline_comments WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM dependencies WHERE source_file_id = ?", (file_id,))
    conn.execute("DELETE FROM file_metadata WHERE file_id = ?", (file_id,))
    conn.execute("DELETE FROM symbols WHERE file_id = ?", (file_id,))


def delete_file_data(conn: sqlite3.Connection, file_id: int) -> None:
    """Delete a file and all its associated data (full cascade).

    Use this when a file has been removed from the repository.
    Also cleans up incoming dependencies from other files (target side).
    """
    clear_file_children(conn, file_id)
    # Clean up incoming deps from other files that reference this file
    conn.execute("DELETE FROM dependencies WHERE target_file_id = ?", (file_id,))
    conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
