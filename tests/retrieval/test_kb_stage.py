"""Tests for KB retrieval stage."""

from unittest.mock import MagicMock

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.kb_queries import (
    insert_ref_item,
    insert_ref_section,
    insert_ref_section_metadata,
    refresh_kb_manifest,
    upsert_kb_source_profile,
    upsert_ref_source,
)
from clean_room_agent.db.queries import upsert_repo
from clean_room_agent.knowledge_base.models import make_item_key, make_section_key
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.query.kb_access import KBAccess
from clean_room_agent.retrieval.dataclasses import TaskQuery
from clean_room_agent.retrieval.kb_stage import KBRetrievalStage
from clean_room_agent.retrieval.stage import StageContext


def _mock_binary_llm(answer_by_marker: dict[str, str], *, context_window: int = 32768):
    llm = MagicMock()
    llm.flush = MagicMock()
    llm.config.context_window = context_window
    llm.config.max_tokens = 4096

    def _complete(prompt, system=None, *, sub_stage=None, max_tokens=None):
        response = MagicMock()
        for marker, answer in sorted(answer_by_marker.items(), key=lambda item: len(item[0]), reverse=True):
            if marker in prompt:
                response.text = answer
                return response
        response.text = "no"
        return response

    llm.complete.side_effect = _complete
    return llm


@pytest.fixture
def kb_stage_fixture(tmp_repo, monkeypatch):
    monkeypatch.setenv("CRA_KB_DATABASE", str(tmp_repo / ".clean_room" / "kb.sqlite"))
    curated_conn = get_connection("curated", repo_path=tmp_repo)
    repo_id = upsert_repo(curated_conn, str(tmp_repo), None)
    kb = KnowledgeBase(curated_conn)

    kb_conn = get_connection("kb", repo_path=tmp_repo)
    source_id = upsert_ref_source(
        kb_conn,
        name="cppreference",
        source_type="api_reference",
        source_language="c",
        path="/tmp/cpp",
        format_="html",
    )
    upsert_kb_source_profile(
        kb_conn,
        source_id=source_id,
        default_authority_band="primary",
        default_priority_rank=10,
        usage_mode="reference",
    )

    parent_key = make_section_key("cppreference", "memory")
    malloc_key = make_section_key("cppreference", "memory/malloc")
    free_key = make_section_key("cppreference", "memory/free")

    section_parent = insert_ref_section(
        kb_conn,
        source_id=source_id,
        section_key=parent_key,
        title="Memory chapter",
        section_path="memory",
        content="chapter content",
        content_hash="h0",
        size_bytes=100,
        section_type="section",
        ordering=0,
    )
    section_malloc = insert_ref_section(
        kb_conn,
        source_id=source_id,
        section_key=malloc_key,
        title="malloc",
        section_path="memory/malloc",
        content="malloc content",
        content_hash="h1",
        size_bytes=100,
        section_type="function_ref",
        ordering=1,
        parent_section_id=section_parent,
    )
    section_free = insert_ref_section(
        kb_conn,
        source_id=source_id,
        section_key=free_key,
        title="free",
        section_path="memory/free",
        content="free content",
        content_hash="h2",
        size_bytes=100,
        section_type="function_ref",
        ordering=2,
        parent_section_id=section_parent,
    )

    insert_ref_section_metadata(
        kb_conn,
        section_id=section_parent,
        domain="memory_management",
        concepts="memory,allocation",
        related_functions="malloc,free",
        header="<stdlib.h>",
    )
    insert_ref_section_metadata(
        kb_conn,
        section_id=section_malloc,
        domain="memory_management",
        concepts="malloc,allocation",
        related_functions="malloc",
        header="<stdlib.h>",
    )
    insert_ref_section_metadata(
        kb_conn,
        section_id=section_free,
        domain="memory_management",
        concepts="free,allocation",
        related_functions="free",
        header="<stdlib.h>",
    )

    insert_ref_item(
        kb_conn,
        section_id=section_parent,
        item_key=make_item_key(parent_key, 0),
        item_type="explanation",
        start_line=1,
        end_line=3,
        content="Memory chapter overview",
        confidence="high",
        ordering=0,
        label="memory overview",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="background",
        topic_key="c.memory_management.overview",
        runtime_ready=True,
    )
    insert_ref_item(
        kb_conn,
        section_id=section_malloc,
        item_key=make_item_key(malloc_key, 0),
        item_type="code_snippet",
        start_line=1,
        end_line=4,
        content="void *p = malloc(32);",
        confidence="high",
        ordering=0,
        label="malloc example",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="example",
        topic_key="c.stdlib.malloc",
        runtime_ready=True,
    )
    insert_ref_item(
        kb_conn,
        section_id=section_malloc,
        item_key=make_item_key(malloc_key, 1),
        item_type="explanation",
        start_line=5,
        end_line=8,
        content="malloc allocates bytes.",
        confidence="high",
        ordering=1,
        label="malloc semantics",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="api_fact",
        topic_key="c.stdlib.malloc",
        runtime_ready=True,
    )
    insert_ref_item(
        kb_conn,
        section_id=section_malloc,
        item_key=make_item_key(malloc_key, 2),
        item_type="explanation",
        start_line=9,
        end_line=11,
        content="flagged item should never be runtime-visible",
        confidence="needs_review",
        ordering=2,
        label="flagged malloc note",
        needs_review=True,
        curation_status="flagged",
        curated_by="gemini-test",
        knowledge_role="background",
        topic_key="c.stdlib.malloc",
        runtime_ready=False,
    )
    insert_ref_item(
        kb_conn,
        section_id=section_free,
        item_key=make_item_key(free_key, 0),
        item_type="code_snippet",
        start_line=1,
        end_line=3,
        content="free(p);",
        confidence="high",
        ordering=0,
        label="free example",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="example",
        topic_key="c.stdlib.free",
        runtime_ready=True,
    )
    refresh_kb_manifest(kb_conn, extractor_versions={"kb_test_fixture": "v1"})
    kb_conn.commit()

    yield kb, KBAccess(kb_conn), repo_id, {
        "parent": section_parent,
        "parent_key": parent_key,
        "malloc": section_malloc,
        "malloc_key": malloc_key,
        "free": section_free,
        "free_key": free_key,
    }

    kb_conn.close()
    curated_conn.close()


class TestKBRetrievalStage:
    def test_stage_includes_relevant_kb_items_grouped_by_section(self, kb_stage_fixture):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm(
            {
                "Category: stdlib": "yes",
                "Category: memory": "no",
                "Topic: c.stdlib.malloc": "yes",
                "Topic: c.stdlib.free": "yes",
                "malloc example": "yes",
                "free example": "yes",
            }
        )
        task = TaskQuery(
            raw_task="Implement allocator wrappers using malloc and free from <stdlib.h>",
            task_id="kb-1",
            mode="plan",
            repo_id=repo_id,
            task_type="feature",
            keywords=["malloc", "free", "memory"],
        )
        ctx = StageContext(task=task, repo_id=repo_id, repo_path="/tmp")
        ctx.retrieval_params = {}

        out = KBRetrievalStage().run(ctx, kb, kb_access, task, llm)
        section_keys = {selection.section_key for selection in out.kb_selections}
        assert ids["malloc_key"] in section_keys
        assert ids["free_key"] in section_keys
        assert out.kb_build_id
        assert ctx.kb_selected_source_ids
        assert ctx.kb_selected_categories == ["c:stdlib"]
        assert ctx.kb_selected_topic_keys == ["c.stdlib.malloc", "c.stdlib.free"]

        malloc_selection = next(selection for selection in out.kb_selections if selection.section_key == ids["malloc_key"])
        free_selection = next(selection for selection in out.kb_selections if selection.section_key == ids["free_key"])
        assert malloc_selection.selected_item_keys == ["cppreference:memory/malloc#item:0"]
        assert free_selection.selected_item_keys == ["cppreference:memory/free#item:0"]
        assert all("#item:2" not in key for key in malloc_selection.selected_item_keys)

    def test_stage_does_not_auto_include_parent_sections(self, kb_stage_fixture):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm(
            {
                "Category: stdlib": "yes",
                "Category: memory": "no",
                "Topic: c.stdlib.malloc": "yes",
                "malloc example": "yes",
                "memory overview": "no",
            }
        )
        task = TaskQuery(
            raw_task="Use malloc safely",
            task_id="kb-2",
            mode="plan",
            repo_id=repo_id,
            task_type="feature",
            keywords=["malloc"],
        )
        ctx = StageContext(task=task, repo_id=repo_id, repo_path="/tmp")
        ctx.retrieval_params = {}

        out = KBRetrievalStage().run(ctx, kb, kb_access, task, llm)
        section_keys = {selection.section_key for selection in out.kb_selections}
        assert ids["malloc_key"] in section_keys
        assert ids["parent_key"] not in section_keys

    def test_candidate_cap_logs_dropped_items(self, kb_stage_fixture, caplog):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm(
            {
                "Category: stdlib": "yes",
                "Category: memory": "yes",
                "Topic: c.stdlib.malloc": "yes",
                "Topic: c.stdlib.free": "yes",
                "Topic: c.memory_management.overview": "yes",
                "malloc example": "yes",
                "free example": "yes",
                "memory overview": "yes",
            }
        )
        task = TaskQuery(
            raw_task="malloc free memory allocation chapter",
            task_id="kb-3",
            mode="plan",
            repo_id=repo_id,
            task_type="feature",
            keywords=["malloc", "free", "memory", "allocation"],
        )
        ctx = StageContext(task=task, repo_id=repo_id, repo_path="/tmp")
        ctx.retrieval_params = {"max_kb_candidates": 1}

        with caplog.at_level("INFO"):
            out = KBRetrievalStage().run(ctx, kb, kb_access, task, llm)
        assert "KB stage dropped item candidates beyond cap" in caplog.text
        assert len(out.kb_selections) == 1

    def test_flagged_items_are_never_runtime_visible(self, kb_stage_fixture):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        task = TaskQuery(
            raw_task="malloc flagged note",
            task_id="kb-4",
            mode="plan",
            repo_id=repo_id,
            task_type="feature",
            keywords=["malloc", "flagged"],
        )
        ctx = StageContext(task=task, repo_id=repo_id, repo_path="/tmp")
        ctx.retrieval_params = {}

        items = kb_access.get_items_for_section(ids["malloc"])
        assert {item.item_key for item in items} == {
            "cppreference:memory/malloc#item:0",
            "cppreference:memory/malloc#item:1",
        }
