"""DDL and validation for the shared KB database."""

import sqlite3

KB_SCHEMA_VERSION = 3

_REQUIRED_KB_COLUMNS = {
    "kb_manifest": {
        "id",
        "schema_version",
        "kb_build_id",
        "source_catalog_json",
        "extractor_versions_json",
        "built_at",
    },
    "ref_sources": {
        "id",
        "name",
        "source_type",
        "source_language",
        "path",
        "format",
        "indexed_at",
    },
    "ref_sections": {
        "id",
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
    },
    "ref_section_metadata": {
        "section_id",
        "domain",
        "concepts",
        "c_standard",
        "header",
        "related_functions",
    },
    "ref_items": {
        "id",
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
    },
}


def create_kb_schema(conn: sqlite3.Connection) -> None:
    """Create the shared KB schema. Idempotent."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS kb_manifest (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            schema_version INTEGER NOT NULL,
            kb_build_id TEXT NOT NULL,
            source_catalog_json TEXT NOT NULL,
            extractor_versions_json TEXT NOT NULL,
            built_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ref_sources (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL,
            source_language TEXT NOT NULL,
            path TEXT NOT NULL,
            format TEXT NOT NULL,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ref_sections (
            id INTEGER PRIMARY KEY,
            source_id INTEGER NOT NULL REFERENCES ref_sources(id) ON DELETE CASCADE,
            section_key TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            section_path TEXT NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            section_type TEXT NOT NULL,
            parent_section_id INTEGER REFERENCES ref_sections(id) ON DELETE CASCADE,
            source_file TEXT,
            start_line INTEGER,
            end_line INTEGER,
            ordering INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ref_section_metadata (
            section_id INTEGER PRIMARY KEY REFERENCES ref_sections(id) ON DELETE CASCADE,
            domain TEXT,
            concepts TEXT,
            c_standard TEXT,
            header TEXT,
            related_functions TEXT
        );

        CREATE TABLE IF NOT EXISTS ref_items (
            id INTEGER PRIMARY KEY,
            section_id INTEGER NOT NULL REFERENCES ref_sections(id) ON DELETE CASCADE,
            item_key TEXT NOT NULL UNIQUE,
            item_type TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            content TEXT NOT NULL,
            confidence TEXT NOT NULL,
            label TEXT,
            needs_review INTEGER NOT NULL DEFAULT 0,
            curation_status TEXT NOT NULL,
            curated_by TEXT,
            curated_at TEXT,
            ordering INTEGER NOT NULL
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS ref_item_search USING fts5(
            item_key UNINDEXED,
            label,
            content,
            item_type,
            source_name,
            source_type,
            section_title,
            section_path,
            section_type,
            domain,
            concepts,
            related_functions,
            header,
            c_standard,
            tokenize = 'unicode61'
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_ref_sections_source_path
            ON ref_sections(source_id, section_path);
        CREATE INDEX IF NOT EXISTS idx_ref_sections_parent
            ON ref_sections(parent_section_id);
        CREATE INDEX IF NOT EXISTS idx_ref_section_metadata_domain
            ON ref_section_metadata(domain);
        CREATE INDEX IF NOT EXISTS idx_ref_items_section
            ON ref_items(section_id);
        CREATE INDEX IF NOT EXISTS idx_ref_items_type
            ON ref_items(item_type);
        CREATE INDEX IF NOT EXISTS idx_ref_items_curation_status
            ON ref_items(curation_status);
    """)


def validate_kb_schema(conn: sqlite3.Connection) -> None:
    """Fail fast if an existing KB DB does not match the curated item-only schema."""
    table_names = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
        ).fetchall()
    }
    missing_tables = sorted(set(_REQUIRED_KB_COLUMNS) - table_names)
    if "ref_item_search" not in table_names:
        missing_tables.append("ref_item_search")
    if missing_tables:
        raise RuntimeError(
            "KB database does not satisfy the curated item-only schema. "
            "Restore an archived curated kb.sqlite built by the offline KB workflow. "
            f"Missing tables: {', '.join(missing_tables)}."
        )

    for table_name, required_columns in _REQUIRED_KB_COLUMNS.items():
        columns = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        }
        missing_columns = sorted(required_columns - columns)
        if missing_columns:
            raise RuntimeError(
                "KB database does not satisfy the curated item-only schema. "
                "Restore an archived curated kb.sqlite built by the offline KB workflow. "
                f"Table {table_name} is missing columns: {', '.join(missing_columns)}."
            )

    manifest = conn.execute(
        "SELECT schema_version FROM kb_manifest WHERE id = 1"
    ).fetchone()
    if manifest is not None and manifest["schema_version"] != KB_SCHEMA_VERSION:
        raise RuntimeError(
            "KB database schema version is unsupported for the curated item-only runtime. "
            "Restore an archived curated kb.sqlite built by the offline KB workflow. "
            f"Expected schema_version={KB_SCHEMA_VERSION}, found {manifest['schema_version']}."
        )
