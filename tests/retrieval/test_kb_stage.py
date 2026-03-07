"""Tests for KB retrieval stage."""

from unittest.mock import MagicMock

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.kb_queries import (
    insert_ref_item,
    insert_ref_section,
    insert_ref_section_metadata,
    refresh_kb_manifest,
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
        if sub_stage == "kb_item_selection" or "Items:" in prompt:
            for marker, answer in sorted(answer_by_marker.items(), key=lambda item: len(item[0]), reverse=True):
                if "Items:" in marker and marker in prompt:
                    response.text = answer
                    return response
            response.text = '{"selected_indices": [0]}'
            return response
        for marker, answer in sorted(answer_by_marker.items(), key=lambda item: len(item[0]), reverse=True):
            if "Items:" not in marker and marker in prompt:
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
        path="/tmp/cpp",
        format_="html",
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
    def test_stage_includes_relevant_kb_sections(self, kb_stage_fixture):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm({"Section: malloc": "yes", "Section: free": "yes"})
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
        malloc_selection = next(selection for selection in out.kb_selections if selection.section_key == ids["malloc_key"])
        free_selection = next(selection for selection in out.kb_selections if selection.section_key == ids["free_key"])
        assert malloc_selection.selected_item_keys
        assert free_selection.selected_item_keys
        paths = {selection.display_path for selection in out.kb_selections}
        assert "kb/cppreference/memory/malloc" in paths
        assert "kb/cppreference/memory/free" in paths

    def test_parent_coherence_auto_include(self, kb_stage_fixture):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm({"Section: malloc": "yes", "Section: free": "no", "Section: Memory chapter": "no"})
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
        assert ids["parent_key"] in section_keys

    def test_candidate_cap_logs_dropped(self, kb_stage_fixture, caplog):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm({"Section: malloc": "yes", "Section: free": "yes", "Section: Memory chapter": "yes"})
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
        assert "KB stage dropped candidates beyond cap" in caplog.text
        assert len(out.kb_selections) >= 1

    def test_invalid_item_selection_response_default_denies_section(self, kb_stage_fixture):
        kb, kb_access, repo_id, ids = kb_stage_fixture
        llm = _mock_binary_llm({
            "Section: malloc": "yes",
            "Section: Memory chapter": "yes",
            "Items:\n  [0] code_snippet: malloc example": "{\"oops\": [0]}",
            "Items:\n  [0] explanation: memory overview": "{\"selected_indices\": [0]}",
        })
        task = TaskQuery(
            raw_task="Use malloc safely",
            task_id="kb-4",
            mode="plan",
            repo_id=repo_id,
            task_type="feature",
            keywords=["malloc"],
        )
        ctx = StageContext(task=task, repo_id=repo_id, repo_path="/tmp")
        ctx.retrieval_params = {}

        out = KBRetrievalStage().run(ctx, kb, kb_access, task, llm)
        section_keys = {selection.section_key for selection in out.kb_selections}
        assert ids["malloc_key"] not in section_keys
        assert ids["parent_key"] in section_keys
