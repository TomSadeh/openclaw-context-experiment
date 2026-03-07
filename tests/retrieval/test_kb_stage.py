"""Tests for KB retrieval stage."""

from unittest.mock import MagicMock

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.queries import (
    insert_ref_item,
    insert_ref_section,
    insert_ref_section_metadata,
    upsert_kb_file_bridge,
    upsert_file,
    upsert_ref_source,
    upsert_repo,
)
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.retrieval.dataclasses import TaskQuery
from clean_room_agent.retrieval.kb_stage import KBRetrievalStage
from clean_room_agent.retrieval.stage import StageContext


def _mock_binary_llm(answer_by_marker: dict[str, str], *, context_window: int = 32768):
    llm = MagicMock()
    llm.flush = MagicMock()
    llm.config.context_window = context_window
    llm.config.max_tokens = 4096

    def _complete(prompt, system=None, *, sub_stage=None, max_tokens=None):
        resp = MagicMock()
        if "Items:" in prompt:
            for marker, answer in sorted(answer_by_marker.items(), key=lambda item: len(item[0]), reverse=True):
                if "Items:" in marker and marker in prompt:
                    resp.text = answer
                    return resp
            resp.text = '{"selected_indices": [0]}'
            return resp
        for marker, answer in sorted(answer_by_marker.items(), key=lambda item: len(item[0]), reverse=True):
            if marker in prompt:
                resp.text = answer
                return resp
        resp.text = "no"
        return resp

    llm.complete.side_effect = _complete
    return llm


@pytest.fixture
def kb_stage_fixture(tmp_repo):
    conn = get_connection("curated", repo_path=tmp_repo)
    repo_id = upsert_repo(conn, str(tmp_repo), None)

    src_id = upsert_ref_source(conn, "cppreference", "api_reference", "/tmp/cpp", "html")
    sec_parent = insert_ref_section(
        conn, src_id, "Memory chapter", "memory", "chapter content", "h0", 100, "section", 0,
    )
    sec_malloc = insert_ref_section(
        conn, src_id, "malloc", "memory/malloc", "malloc content", "h1", 100, "function_ref", 1,
        parent_section_id=sec_parent,
    )
    sec_free = insert_ref_section(
        conn, src_id, "free", "memory/free", "free content", "h2", 100, "function_ref", 2,
        parent_section_id=sec_parent,
    )
    insert_ref_section_metadata(
        conn, sec_parent,
        domain="memory_management",
        concepts="memory,allocation",
        related_functions="malloc,free",
        header="<stdlib.h>",
    )
    insert_ref_section_metadata(
        conn, sec_malloc,
        domain="memory_management",
        concepts="malloc,allocation",
        related_functions="malloc",
        header="<stdlib.h>",
    )
    insert_ref_section_metadata(
        conn, sec_free,
        domain="memory_management",
        concepts="free,allocation",
        related_functions="free",
        header="<stdlib.h>",
    )
    insert_ref_item(
        conn, sec_parent, "explanation", 1, 3, "Memory chapter overview", "high", 0,
        label="memory overview",
    )
    insert_ref_item(
        conn, sec_malloc, "code_snippet", 1, 4, "void *p = malloc(32);", "high", 0,
        label="malloc example",
    )
    insert_ref_item(
        conn, sec_malloc, "explanation", 5, 8, "malloc allocates bytes.", "high", 1,
        label="malloc semantics",
    )
    insert_ref_item(
        conn, sec_free, "code_snippet", 1, 3, "free(p);", "high", 0,
        label="free example",
    )

    f_parent = upsert_file(
        conn, repo_id, "kb/cppreference/memory", "text", "h0", 100, file_source="knowledge_base",
    )
    upsert_kb_file_bridge(conn, f_parent, sec_parent)
    f_malloc = upsert_file(
        conn, repo_id, "kb/cppreference/memory/malloc", "text", "h1", 100, file_source="knowledge_base",
    )
    upsert_kb_file_bridge(conn, f_malloc, sec_malloc)
    f_free = upsert_file(
        conn, repo_id, "kb/cppreference/memory/free", "text", "h2", 100, file_source="knowledge_base",
    )
    upsert_kb_file_bridge(conn, f_free, sec_free)
    conn.commit()
    yield KnowledgeBase(conn), repo_id, {"parent": f_parent, "malloc": f_malloc, "free": f_free}
    conn.close()


class TestKBRetrievalStage:
    def test_stage_includes_relevant_kb_sections(self, kb_stage_fixture):
        kb, repo_id, ids = kb_stage_fixture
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

        out = KBRetrievalStage().run(ctx, kb, task, llm)
        assert ids["malloc"] in out.included_file_ids
        assert ids["free"] in out.included_file_ids
        assert out.selected_kb_items[ids["malloc"]]
        assert out.selected_kb_items[ids["free"]]
        paths = {sf.path for sf in out.scoped_files}
        assert "kb/cppreference/memory/malloc" in paths
        assert "kb/cppreference/memory/free" in paths

    def test_parent_coherence_auto_include(self, kb_stage_fixture):
        kb, repo_id, ids = kb_stage_fixture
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

        out = KBRetrievalStage().run(ctx, kb, task, llm)
        assert ids["malloc"] in out.included_file_ids
        assert ids["parent"] in out.included_file_ids

    def test_candidate_cap_logs_dropped(self, kb_stage_fixture, caplog):
        kb, repo_id, ids = kb_stage_fixture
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
            out = KBRetrievalStage().run(ctx, kb, task, llm)
        assert "KB stage dropped candidates beyond cap" in caplog.text
        assert len(out.included_file_ids) >= 1

    def test_invalid_item_selection_response_default_denies_section(self, kb_stage_fixture):
        kb, repo_id, ids = kb_stage_fixture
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

        out = KBRetrievalStage().run(ctx, kb, task, llm)
        assert ids["malloc"] not in out.included_file_ids
        assert ids["parent"] in out.included_file_ids
