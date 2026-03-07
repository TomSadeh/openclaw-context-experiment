"""DDL for the shared KB database."""

import sqlite3

KB_SCHEMA_VERSION = 1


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
            ordering INTEGER NOT NULL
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
    """)
