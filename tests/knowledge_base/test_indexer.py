"""Tests for knowledge base indexer orchestrator."""

from pathlib import Path

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.knowledge_base.indexer import (
    SOURCE_REGISTRY,
    _insert_source,
    _parse_source,
    index_knowledge_base,
)
from clean_room_agent.knowledge_base.models import RefSection, make_section_key


_KB_DIR = Path(__file__).resolve().parents[2] / "knowledge_base" / "c_references"


def _configure_temp_repo(tmp_path: Path) -> Path:
    """Create a temp repo configured to use an isolated KB DB."""
    db_dir = tmp_path / ".clean_room"
    db_dir.mkdir(parents=True)
    kb_db_path = (tmp_path / "kb.sqlite").resolve()
    (db_dir / "config.toml").write_text(
        f'[kb]\ndatabase = "{kb_db_path.as_posix()}"\n',
        encoding="utf-8",
    )
    return tmp_path


class TestSourceRegistry:
    """Verify source registry entries are well-formed."""

    def test_all_entries_have_format(self):
        for name, config in SOURCE_REGISTRY.items():
            assert "format" in config, f"{name} missing format"
            assert "type" in config, f"{name} missing type"
            assert "language" in config, f"{name} missing language"

    def test_known_formats(self):
        valid_formats = {"text", "pdf", "html", "markdown"}
        for name, config in SOURCE_REGISTRY.items():
            assert config["format"] in valid_formats, f"{name} has unknown format"


class TestParseSource:
    """Test _parse_source for available sources."""

    @pytest.mark.skipif(not (_KB_DIR / "knr2").exists(), reason="K&R not available")
    def test_parse_knr2(self):
        sections = _parse_source("knr2", SOURCE_REGISTRY["knr2"], _KB_DIR / "knr2")
        assert len(sections) > 100
        chapters = [s for s in sections if s.section_type == "chapter"]
        assert len(chapters) == 8

    @pytest.mark.skipif(not (_KB_DIR / "cert_c").exists(), reason="CERT C not available")
    def test_parse_cert_c(self):
        sections = _parse_source("cert_c", SOURCE_REGISTRY["cert_c"], _KB_DIR / "cert_c")
        assert len(sections) > 100
        rules = [s for s in sections if s.section_type == "rule"]
        assert len(rules) > 100


class TestInsertSource:
    """Test _insert_source with a temp KB DB."""

    def test_insert_synthetic_sections(self, tmp_path):
        repo_path = _configure_temp_repo(tmp_path)
        kb_path = tmp_path / "kb"
        kb_path.mkdir()

        sections = [
            RefSection(
                title="Test Chapter",
                section_path="ch1",
                content="Chapter content here.",
                section_type="chapter",
                ordering=0,
            ),
            RefSection(
                title="Test Section",
                section_path="ch1/1.1",
                content="Section content here.",
                section_type="section",
                ordering=1,
                parent_section_path="ch1",
            ),
        ]

        config = {"type": "book", "format": "text", "language": "c"}
        conn = get_connection("kb", repo_path=repo_path)
        try:
            n_sections, kb_build_id = _insert_source(
                "test_source", config, sections, kb_path, conn,
            )
            assert n_sections == 2
            assert kb_build_id

            source = conn.execute(
                "SELECT * FROM ref_sources WHERE name = 'test_source'"
            ).fetchone()
            assert source is not None

            secs = conn.execute(
                "SELECT * FROM ref_sections ORDER BY ordering"
            ).fetchall()
            assert len(secs) == 2
            assert secs[0]["section_key"] == make_section_key("test_source", "ch1")
            assert secs[1]["section_key"] == make_section_key("test_source", "ch1/1.1")

            meta = conn.execute("SELECT * FROM ref_section_metadata").fetchall()
            assert len(meta) == 2

            manifest = conn.execute(
                "SELECT kb_build_id FROM kb_manifest WHERE id = 1"
            ).fetchone()
            assert manifest is not None
            assert manifest["kb_build_id"] == kb_build_id
        finally:
            conn.close()

    def test_section_content_lookup_by_section_key(self, tmp_path):
        repo_path = _configure_temp_repo(tmp_path)
        kb_path = tmp_path / "kb"
        kb_path.mkdir()

        sections = [
            RefSection(
                title="Malloc Reference",
                section_path="memory/malloc",
                content="void *malloc(size_t size); allocates memory.",
                section_type="function_ref",
                ordering=0,
            ),
        ]

        conn = get_connection("kb", repo_path=repo_path)
        try:
            _insert_source(
                "test_ref",
                {"type": "api_reference", "format": "html", "language": "c"},
                sections,
                kb_path,
                conn,
            )

            section_key = make_section_key("test_ref", "memory/malloc")
            section = conn.execute(
                "SELECT content FROM ref_sections WHERE section_key = ?",
                (section_key,),
            ).fetchone()
            assert section is not None
            assert "malloc" in section["content"]
            assert "allocates memory" in section["content"]
        finally:
            conn.close()

    def test_reindex_clears_old_data(self, tmp_path):
        repo_path = _configure_temp_repo(tmp_path)
        kb_path = tmp_path / "kb"
        kb_path.mkdir()

        sections_v1 = [
            RefSection(
                title="Old Section",
                section_path="s1",
                content="Old content.",
                section_type="section",
                ordering=0,
            ),
        ]
        sections_v2 = [
            RefSection(
                title="New Section",
                section_path="s1",
                content="New content.",
                section_type="section",
                ordering=0,
            ),
            RefSection(
                title="Extra Section",
                section_path="s2",
                content="Extra content.",
                section_type="section",
                ordering=1,
            ),
        ]

        config = {"type": "book", "format": "text", "language": "c"}
        conn = get_connection("kb", repo_path=repo_path)
        try:
            _insert_source("test", config, sections_v1, kb_path, conn)
            _insert_source("test", config, sections_v2, kb_path, conn)

            secs = conn.execute(
                "SELECT * FROM ref_sections ORDER BY ordering"
            ).fetchall()
            assert len(secs) == 2
            assert [row["title"] for row in secs] == ["New Section", "Extra Section"]
        finally:
            conn.close()


class TestContinueOnError:
    """Test continue_on_error flag (S1: fail-fast vs continue)."""

    def _make_temp_db(self, tmp_path):
        return _configure_temp_repo(tmp_path)

    def test_default_raises_on_parse_error(self, tmp_path, monkeypatch):
        """Default (continue_on_error=False) raises RuntimeError on parse failure."""
        repo_path = self._make_temp_db(tmp_path)
        kb_path = tmp_path / "kb"
        (kb_path / "knr2").mkdir(parents=True)
        (kb_path / "knr2" / "knr2_clean.txt").write_text("", encoding="utf-8")

        def _bad_parse(name, config, source_dir):
            raise ValueError("simulated parse failure")

        monkeypatch.setattr(
            "clean_room_agent.knowledge_base.indexer._parse_source", _bad_parse,
        )

        with pytest.raises(RuntimeError, match="Failed to parse source knr2"):
            index_knowledge_base(kb_path, repo_path, sources=["knr2"])

    def test_continue_on_error_removed(self, tmp_path, monkeypatch):
        """continue_on_error parameter no longer accepted (fail-fast only)."""
        repo_path = self._make_temp_db(tmp_path)
        kb_path = tmp_path / "kb"
        (kb_path / "knr2").mkdir(parents=True)
        (kb_path / "knr2" / "knr2_clean.txt").write_text("", encoding="utf-8")

        with pytest.raises(TypeError):
            index_knowledge_base(
                kb_path, repo_path, sources=["knr2"], continue_on_error=True,
            )

    def test_default_raises_on_insert_error(self, tmp_path, monkeypatch):
        """Default (continue_on_error=False) raises RuntimeError on insert failure."""
        repo_path = self._make_temp_db(tmp_path)
        kb_path = tmp_path / "kb"
        (kb_path / "knr2").mkdir(parents=True)
        (kb_path / "knr2" / "knr2_clean.txt").write_text("", encoding="utf-8")

        monkeypatch.setattr(
            "clean_room_agent.knowledge_base.indexer._parse_source",
            lambda name, config, source_dir: [
                RefSection(
                    title="T", section_path="s1", content="c",
                    section_type="section", ordering=0,
                ),
            ],
        )
        monkeypatch.setattr(
            "clean_room_agent.knowledge_base.indexer._insert_source",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("simulated insert failure")),
        )

        with pytest.raises(RuntimeError, match="Failed to insert source knr2"):
            index_knowledge_base(kb_path, repo_path, sources=["knr2"])

    def test_insert_error_always_raises(self, tmp_path, monkeypatch):
        """Insert errors always raise (no continue_on_error mode)."""
        repo_path = self._make_temp_db(tmp_path)
        kb_path = tmp_path / "kb"
        (kb_path / "knr2").mkdir(parents=True)
        (kb_path / "knr2" / "knr2_clean.txt").write_text("", encoding="utf-8")

        monkeypatch.setattr(
            "clean_room_agent.knowledge_base.indexer._parse_source",
            lambda name, config, source_dir: [
                RefSection(
                    title="T", section_path="s1", content="c",
                    section_type="section", ordering=0,
                ),
            ],
        )
        monkeypatch.setattr(
            "clean_room_agent.knowledge_base.indexer._insert_source",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("simulated insert failure")),
        )

        with pytest.raises(RuntimeError, match="Failed to insert source knr2"):
            index_knowledge_base(kb_path, repo_path, sources=["knr2"])


@pytest.mark.skipif(
    not (_KB_DIR / "knr2").exists() or not (_KB_DIR / "cert_c").exists(),
    reason="Reference sources not available",
)
class TestIndexKnowledgeBaseIntegration:
    """Full integration test: index real sources into temp DB."""

    def test_index_knr2_and_cert_c(self, tmp_path):
        _configure_temp_repo(tmp_path)

        result = index_knowledge_base(
            _KB_DIR,
            tmp_path,
            sources=["knr2", "cert_c"],
        )

        assert result.sources_indexed == 2
        assert result.sections_total > 200
        assert result.kb_build_id
        assert len(result.errors) == 0

        conn = get_connection("kb", repo_path=tmp_path, read_only=True)
        try:
            sources = conn.execute("SELECT * FROM ref_sources").fetchall()
            assert len(sources) == 2

            manifest = conn.execute(
                "SELECT kb_build_id FROM kb_manifest WHERE id = 1"
            ).fetchone()
            assert manifest is not None
            assert manifest["kb_build_id"] == result.kb_build_id

            kb_sections = conn.execute(
                "SELECT rs.section_key, m.domain FROM ref_sections rs "
                "JOIN ref_section_metadata m ON m.section_id = rs.id "
                "WHERE m.domain IS NOT NULL "
                "LIMIT 5"
            ).fetchall()
            assert len(kb_sections) > 0
        finally:
            conn.close()
