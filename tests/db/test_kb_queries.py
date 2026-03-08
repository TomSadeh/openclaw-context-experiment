"""Tests for shared-KB query helpers."""

from pathlib import Path

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.kb_queries import (
    insert_ref_item,
    insert_ref_section,
    insert_ref_section_metadata,
    refresh_kb_manifest,
    replace_kb_overlap_cluster_items,
    upsert_kb_overlap_cluster,
    upsert_kb_source_authority_rule,
    upsert_kb_source_profile,
    upsert_ref_source,
)
from clean_room_agent.knowledge_base.models import make_item_key, make_section_key


@pytest.fixture
def kb_conn(tmp_repo, monkeypatch):
    monkeypatch.setenv("CRA_KB_DATABASE", str((tmp_repo / ".clean_room" / "kb.sqlite").resolve()))
    conn = get_connection("kb", repo_path=tmp_repo)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def kb_section(kb_conn):
    source_id = upsert_ref_source(
        kb_conn,
        name="cppreference",
        source_type="api_reference",
        source_language="c",
        path=str(Path("/tmp/cppreference")),
        format_="html",
    )
    section_key = make_section_key("cppreference", "library/memory/malloc")
    section_id = insert_ref_section(
        kb_conn,
        source_id=source_id,
        section_key=section_key,
        title="malloc",
        section_path="library/memory/malloc",
        content="malloc content",
        content_hash="h1",
        size_bytes=100,
        section_type="function_ref",
        ordering=0,
    )
    insert_ref_section_metadata(
        kb_conn,
        section_id=section_id,
        domain="memory_management",
        concepts="malloc,allocation",
        header="<stdlib.h>",
        related_functions="malloc,free",
        c_standard="C89",
    )
    kb_conn.commit()
    return source_id, section_id, section_key


class TestKBSourceAuthorityQueries:
    def test_upsert_source_profile_insert_and_update(self, kb_conn, kb_section):
        source_id, *_ = kb_section
        upsert_kb_source_profile(
            kb_conn,
            source_id=source_id,
            default_authority_band="primary",
            default_priority_rank=10,
            usage_mode="reference",
            max_items_per_query=4,
            max_items_per_topic=2,
            notes="initial",
        )
        upsert_kb_source_profile(
            kb_conn,
            source_id=source_id,
            default_authority_band="secondary",
            default_priority_rank=20,
            usage_mode="reference",
            max_items_per_query=3,
            max_items_per_topic=1,
            notes="updated",
        )
        kb_conn.commit()

        row = kb_conn.execute(
            "SELECT * FROM kb_source_profiles WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        assert row is not None
        assert row["default_authority_band"] == "secondary"
        assert row["default_priority_rank"] == 20
        assert row["max_items_per_query"] == 3
        assert row["notes"] == "updated"

    def test_upsert_source_authority_rule_insert_and_update(self, kb_conn, kb_section):
        source_id, *_ = kb_section
        rule_id = upsert_kb_source_authority_rule(
            kb_conn,
            source_id=source_id,
            domain="memory_management",
            knowledge_role="api_fact",
            authority_band="primary",
            priority_rank=5,
            max_items_per_query=2,
            max_items_per_topic=1,
            note="canonical api facts",
        )
        rule_id_2 = upsert_kb_source_authority_rule(
            kb_conn,
            source_id=source_id,
            domain="memory_management",
            knowledge_role="api_fact",
            authority_band="secondary",
            priority_rank=15,
            max_items_per_query=1,
            max_items_per_topic=1,
            note="updated",
        )
        kb_conn.commit()

        assert rule_id_2 == rule_id
        row = kb_conn.execute(
            "SELECT * FROM kb_source_authority_rules WHERE id = ?",
            (rule_id,),
        ).fetchone()
        assert row["authority_band"] == "secondary"
        assert row["priority_rank"] == 15
        assert row["note"] == "updated"


class TestKBOverlapQueries:
    def test_replace_overlap_cluster_items(self, kb_conn, kb_section):
        source_id, section_id, section_key = kb_section
        insert_ref_item(
            kb_conn,
            section_id=section_id,
            item_key=make_item_key(section_key, 0),
            item_type="explanation",
            start_line=1,
            end_line=4,
            content="malloc semantics",
            confidence="high",
            ordering=0,
            label="malloc semantics",
            curation_status="curated",
            curated_by="gemini-test",
            knowledge_role="api_fact",
            topic_key="c.stdlib.malloc",
            runtime_ready=True,
        )
        insert_ref_item(
            kb_conn,
            section_id=section_id,
            item_key=make_item_key(section_key, 1),
            item_type="code_snippet",
            start_line=5,
            end_line=7,
            content="void *p = malloc(8);",
            confidence="high",
            ordering=1,
            label="malloc example",
            curation_status="curated",
            curated_by="gemini-test",
            knowledge_role="example",
            topic_key="c.stdlib.malloc",
            runtime_ready=True,
        )
        cluster_id = upsert_kb_overlap_cluster(
            kb_conn,
            cluster_key="c.stdlib.malloc::api_fact",
            topic_key="c.stdlib.malloc",
            knowledge_role="api_fact",
            resolution_status="resolved",
            preferred_item_key=make_item_key(section_key, 0),
            preferred_source_id=source_id,
            resolution_method="gemini",
            resolution_reason="canonical api fact",
            reviewed_model="gemini-test",
            reviewed_at="2026-03-08T00:00:00Z",
        )
        replace_kb_overlap_cluster_items(
            kb_conn,
            cluster_id=cluster_id,
            items=[
                {
                    "item_key": make_item_key(section_key, 0),
                    "overlap_role": "canonical",
                    "complements_item_key": None,
                },
                {
                    "item_key": make_item_key(section_key, 1),
                    "overlap_role": "complementary",
                    "complements_item_key": make_item_key(section_key, 0),
                },
            ],
        )
        kb_conn.commit()

        rows = kb_conn.execute(
            "SELECT item_key, overlap_role, complements_item_key "
            "FROM kb_overlap_cluster_items WHERE cluster_id = ? ORDER BY item_key",
            (cluster_id,),
        ).fetchall()
        assert [row["overlap_role"] for row in rows] == ["canonical", "complementary"]
        assert rows[1]["complements_item_key"] == make_item_key(section_key, 0)


class TestKBItemRuntimeMetadata:
    def test_runtime_ready_item_requires_topic_and_role(self, kb_conn, kb_section):
        _, section_id, section_key = kb_section
        with pytest.raises(ValueError, match="knowledge_role"):
            insert_ref_item(
                kb_conn,
                section_id=section_id,
                item_key=make_item_key(section_key, 0),
                item_type="explanation",
                start_line=1,
                end_line=2,
                content="malloc semantics",
                confidence="high",
                ordering=0,
                label="malloc semantics",
                curation_status="curated",
                curated_by="gemini-test",
                runtime_ready=True,
            )

    def test_runtime_ready_item_materializes_runtime_fields(self, kb_conn, kb_section):
        source_id, section_id, section_key = kb_section
        item_key = make_item_key(section_key, 0)
        item_id = insert_ref_item(
            kb_conn,
            section_id=section_id,
            item_key=item_key,
            item_type="explanation",
            start_line=1,
            end_line=3,
            content="malloc allocates memory",
            confidence="high",
            ordering=0,
            label="malloc semantics",
            curation_status="curated",
            curated_by="gemini-test",
            knowledge_role="api_fact",
            topic_key="c.stdlib.malloc",
            runtime_ready=True,
        )
        kb_conn.commit()

        row = kb_conn.execute(
            "SELECT * FROM ref_items WHERE id = ?",
            (item_id,),
        ).fetchone()
        assert row["source_id"] == source_id
        assert row["section_key"] == section_key
        assert row["domain"] == "memory_management"
        assert row["knowledge_role"] == "api_fact"
        assert row["topic_key"] == "c.stdlib.malloc"
        assert row["provenance_title"] == "malloc"
        assert row["provenance_path"] == "library/memory/malloc"
        assert row["runtime_ready"] == 1

        search_row = kb_conn.execute(
            "SELECT source_language, provenance_title, topic_key "
            "FROM ref_item_search WHERE rowid = ?",
            (item_id,),
        ).fetchone()
        assert search_row is not None
        assert search_row["source_language"] == "c"
        assert search_row["provenance_title"] == "malloc"
        assert search_row["topic_key"] == "c.stdlib.malloc"


class TestKBManifestMetadata:
    def test_refresh_manifest_persists_authority_and_taxonomy_metadata(self, kb_conn, kb_section):
        kb_build_id = refresh_kb_manifest(
            kb_conn,
            extractor_versions={"kb_item_curator": "gemini-test"},
            authority_policy_version="draft-v1",
            authority_manifest_hash="authority-hash",
            overlap_curation_version="overlap-v1",
            topic_taxonomy_version="draft-2026-03-08",
            topic_taxonomy_hash="taxonomy-hash",
        )
        kb_conn.commit()

        row = kb_conn.execute(
            "SELECT * FROM kb_manifest WHERE id = 1"
        ).fetchone()
        assert row is not None
        assert row["kb_build_id"] == kb_build_id
        assert row["authority_policy_version"] == "draft-v1"
        assert row["authority_manifest_hash"] == "authority-hash"
        assert row["overlap_curation_version"] == "overlap-v1"
        assert row["topic_taxonomy_version"] == "draft-2026-03-08"
        assert row["topic_taxonomy_hash"] == "taxonomy-hash"
