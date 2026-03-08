"""Tests for db/connection.py."""

import sqlite3

import pytest

from clean_room_agent.db.connection import get_connection


class TestGetConnection:
    def test_kb_creates_file(self, tmp_repo, monkeypatch):
        monkeypatch.setenv("CRA_KB_DATABASE", str((tmp_repo / ".clean_room" / "kb.sqlite").resolve()))
        conn = get_connection("kb", repo_path=tmp_repo)
        assert (tmp_repo / ".clean_room" / "kb.sqlite").exists()
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        assert "kb_source_profiles" in tables
        assert "kb_source_authority_rules" in tables
        assert "kb_overlap_clusters" in tables
        assert "kb_overlap_cluster_items" in tables
        conn.close()

    def test_curated_creates_file(self, tmp_repo):
        conn = get_connection("curated", repo_path=tmp_repo)
        assert (tmp_repo / ".clean_room" / "curated.sqlite").exists()
        conn.close()

    def test_raw_creates_file(self, tmp_repo):
        conn = get_connection("raw", repo_path=tmp_repo)
        assert (tmp_repo / ".clean_room" / "raw.sqlite").exists()
        conn.close()

    def test_session_creates_file(self, tmp_repo):
        conn = get_connection("session", repo_path=tmp_repo, task_id="abc-123")
        assert (tmp_repo / ".clean_room" / "sessions" / "session_abc-123.sqlite").exists()
        conn.close()

    def test_session_requires_task_id(self, tmp_repo):
        with pytest.raises(ValueError, match="task_id is required"):
            get_connection("session", repo_path=tmp_repo)

    def test_invalid_role(self, tmp_repo):
        with pytest.raises(ValueError, match="Invalid role"):
            get_connection("invalid", repo_path=tmp_repo)

    def test_wal_mode(self, tmp_repo):
        conn = get_connection("curated", repo_path=tmp_repo)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"
        conn.close()

    def test_foreign_keys_enabled(self, tmp_repo):
        conn = get_connection("curated", repo_path=tmp_repo)
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1
        conn.close()

    def test_row_factory(self, tmp_repo):
        conn = get_connection("curated", repo_path=tmp_repo)
        assert conn.row_factory is sqlite3.Row
        conn.close()

    def test_read_only_existing_db(self, tmp_repo):
        # First create the DB
        conn = get_connection("curated", repo_path=tmp_repo)
        conn.close()
        # Now open read-only
        ro = get_connection("curated", repo_path=tmp_repo, read_only=True)
        # Writing should fail
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("INSERT INTO repos (path, indexed_at) VALUES ('x', 'now')")
        ro.close()

    def test_read_only_nonexistent_db_fails(self, tmp_repo):
        with pytest.raises(FileNotFoundError, match="Run 'cra index' first"):
            get_connection("curated", repo_path=tmp_repo, read_only=True)

    def test_kb_read_only_nonexistent_db_fails(self, tmp_repo, monkeypatch):
        monkeypatch.setenv("CRA_KB_DATABASE", str((tmp_repo / ".clean_room" / "kb.sqlite").resolve()))
        with pytest.raises(FileNotFoundError, match="offline KB workflow"):
            get_connection("kb", repo_path=tmp_repo, read_only=True)

    def test_kb_old_schema_fails_closed(self, tmp_repo, monkeypatch):
        kb_path = (tmp_repo / ".clean_room" / "kb.sqlite").resolve()
        kb_path.parent.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("CRA_KB_DATABASE", str(kb_path))

        conn = sqlite3.connect(str(kb_path))
        conn.executescript("""
            CREATE TABLE kb_manifest (
                id INTEGER PRIMARY KEY,
                schema_version INTEGER NOT NULL,
                kb_build_id TEXT NOT NULL,
                source_catalog_json TEXT NOT NULL,
                extractor_versions_json TEXT NOT NULL,
                built_at TEXT NOT NULL
            );
            INSERT INTO kb_manifest
                (id, schema_version, kb_build_id, source_catalog_json, extractor_versions_json, built_at)
            VALUES
                (1, 2, 'legacy-build', '[]', '{}', '2026-03-07T00:00:00Z');
            CREATE TABLE ref_sources (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                path TEXT NOT NULL,
                format TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );
            CREATE TABLE ref_sections (
                id INTEGER PRIMARY KEY,
                source_id INTEGER NOT NULL,
                section_key TEXT NOT NULL,
                title TEXT NOT NULL,
                section_path TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                section_type TEXT NOT NULL,
                parent_section_id INTEGER,
                source_file TEXT,
                start_line INTEGER,
                end_line INTEGER,
                ordering INTEGER NOT NULL
            );
            CREATE TABLE ref_section_metadata (
                section_id INTEGER PRIMARY KEY,
                domain TEXT,
                concepts TEXT,
                c_standard TEXT,
                header TEXT,
                related_functions TEXT
            );
            CREATE TABLE ref_items (
                id INTEGER PRIMARY KEY,
                section_id INTEGER NOT NULL,
                item_key TEXT NOT NULL,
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
            CREATE VIRTUAL TABLE ref_item_search USING fts5(
                item_key,
                label,
                content
            );
        """)
        conn.commit()
        conn.close()

        with pytest.raises(RuntimeError, match="curated item-only schema"):
            get_connection("kb", repo_path=tmp_repo, read_only=True)

    def test_schema_applied_on_creation(self, tmp_repo):
        conn = get_connection("curated", repo_path=tmp_repo)
        # Should be able to query tables that the schema creates
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        table_names = [t["name"] for t in tables]
        assert "repos" in table_names
        assert "files" in table_names
        assert "symbols" in table_names
        conn.close()

    def test_schema_idempotent(self, tmp_repo):
        """Opening the same DB twice should not error (CREATE IF NOT EXISTS)."""
        conn1 = get_connection("curated", repo_path=tmp_repo)
        count1 = conn1.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
        ).fetchone()[0]
        conn1.close()
        conn2 = get_connection("curated", repo_path=tmp_repo)
        count2 = conn2.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
        ).fetchone()[0]
        assert count2 > 0
        assert count1 == count2
        conn2.close()
