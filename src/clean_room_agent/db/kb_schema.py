"""DDL and validation for the shared KB database."""

import sqlite3

KB_SCHEMA_VERSION = 4

_REQUIRED_KB_COLUMNS = {
    "kb_manifest": {
        "id",
        "schema_version",
        "kb_build_id",
        "source_catalog_json",
        "extractor_versions_json",
        "authority_policy_version",
        "authority_manifest_hash",
        "overlap_curation_version",
        "topic_taxonomy_version",
        "topic_taxonomy_hash",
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
    "kb_source_profiles": {
        "source_id",
        "default_authority_band",
        "default_priority_rank",
        "usage_mode",
        "max_items_per_query",
        "max_items_per_topic",
        "notes",
    },
    "kb_source_authority_rules": {
        "id",
        "source_id",
        "domain",
        "knowledge_role",
        "authority_band",
        "priority_rank",
        "max_items_per_query",
        "max_items_per_topic",
        "note",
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
    },
    "kb_overlap_clusters": {
        "id",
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
    },
    "kb_overlap_cluster_items": {
        "cluster_id",
        "item_key",
        "overlap_role",
        "complements_item_key",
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
            authority_policy_version TEXT,
            authority_manifest_hash TEXT,
            overlap_curation_version TEXT,
            topic_taxonomy_version TEXT,
            topic_taxonomy_hash TEXT,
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

        CREATE TABLE IF NOT EXISTS kb_source_profiles (
            source_id INTEGER PRIMARY KEY REFERENCES ref_sources(id) ON DELETE CASCADE,
            default_authority_band TEXT NOT NULL,
            default_priority_rank INTEGER NOT NULL,
            usage_mode TEXT NOT NULL,
            max_items_per_query INTEGER NOT NULL,
            max_items_per_topic INTEGER NOT NULL,
            notes TEXT,
            CHECK (default_authority_band IN ('primary', 'secondary', 'supplementary', 'exclude')),
            CHECK (usage_mode IN ('reference', 'tutorial', 'safety_rules', 'implementation_book'))
        );

        CREATE TABLE IF NOT EXISTS kb_source_authority_rules (
            id INTEGER PRIMARY KEY,
            source_id INTEGER NOT NULL REFERENCES ref_sources(id) ON DELETE CASCADE,
            domain TEXT NOT NULL,
            knowledge_role TEXT NOT NULL,
            authority_band TEXT NOT NULL,
            priority_rank INTEGER NOT NULL,
            max_items_per_query INTEGER NOT NULL,
            max_items_per_topic INTEGER NOT NULL,
            note TEXT,
            UNIQUE (source_id, domain, knowledge_role),
            CHECK (authority_band IN ('primary', 'secondary', 'supplementary', 'exclude'))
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
            source_id INTEGER NOT NULL REFERENCES ref_sources(id) ON DELETE CASCADE,
            section_key TEXT NOT NULL,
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
            ordering INTEGER NOT NULL,
            domain TEXT NOT NULL,
            knowledge_role TEXT NOT NULL,
            topic_key TEXT NOT NULL,
            provenance_title TEXT NOT NULL,
            provenance_path TEXT NOT NULL,
            runtime_ready INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS kb_overlap_clusters (
            id INTEGER PRIMARY KEY,
            cluster_key TEXT NOT NULL UNIQUE,
            topic_key TEXT NOT NULL,
            knowledge_role TEXT NOT NULL,
            resolution_status TEXT NOT NULL,
            preferred_item_key TEXT,
            preferred_source_id INTEGER REFERENCES ref_sources(id) ON DELETE SET NULL,
            resolution_method TEXT,
            resolution_reason TEXT,
            reviewed_model TEXT,
            reviewed_at TEXT,
            CHECK (resolution_status IN ('pending', 'resolved'))
        );

        CREATE TABLE IF NOT EXISTS kb_overlap_cluster_items (
            cluster_id INTEGER NOT NULL REFERENCES kb_overlap_clusters(id) ON DELETE CASCADE,
            item_key TEXT NOT NULL REFERENCES ref_items(item_key) ON DELETE CASCADE,
            overlap_role TEXT NOT NULL,
            complements_item_key TEXT,
            PRIMARY KEY (cluster_id, item_key),
            CHECK (overlap_role IN ('canonical', 'duplicate', 'complementary', 'excluded'))
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS ref_item_search USING fts5(
            item_key UNINDEXED,
            label,
            content,
            item_type,
            source_name,
            source_type,
            source_language,
            provenance_title,
            provenance_path,
            section_type,
            domain,
            knowledge_role,
            topic_key,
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
        CREATE INDEX IF NOT EXISTS idx_ref_items_source
            ON ref_items(source_id);
        CREATE INDEX IF NOT EXISTS idx_ref_items_section_key
            ON ref_items(section_key);
        CREATE INDEX IF NOT EXISTS idx_ref_items_type
            ON ref_items(item_type);
        CREATE INDEX IF NOT EXISTS idx_ref_items_curation_status
            ON ref_items(curation_status);
        CREATE INDEX IF NOT EXISTS idx_ref_items_runtime_ready
            ON ref_items(runtime_ready);
        CREATE INDEX IF NOT EXISTS idx_ref_items_domain
            ON ref_items(domain);
        CREATE INDEX IF NOT EXISTS idx_ref_items_topic
            ON ref_items(topic_key);
        CREATE INDEX IF NOT EXISTS idx_ref_items_role
            ON ref_items(knowledge_role);
        CREATE INDEX IF NOT EXISTS idx_kb_overlap_clusters_topic_role
            ON kb_overlap_clusters(topic_key, knowledge_role);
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
