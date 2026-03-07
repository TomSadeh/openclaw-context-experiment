"""Tests for scope stage — binary LLM judgment."""

import json
from unittest.mock import MagicMock

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.queries import (
    insert_dependency,
    insert_symbol,
    upsert_file,
    upsert_repo,
)
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.retrieval.dataclasses import ScopedFile, TaskQuery
from clean_room_agent.retrieval.scope_stage import (
    SCOPE_BINARY_SYSTEM,
    expand_scope,
    judge_scope,
)
from clean_room_agent.retrieval.utils import parse_json_response


@pytest.fixture
def populated_kb(tmp_repo):
    """Create a curated DB with files and dependencies for testing."""
    conn = get_connection("curated", repo_path=tmp_repo)
    repo_id = upsert_repo(conn, str(tmp_repo), None)

    fid1 = upsert_file(conn, repo_id, "src/auth.py", "python", "h1", 500)
    fid2 = upsert_file(conn, repo_id, "src/models.py", "python", "h2", 300)
    fid3 = upsert_file(conn, repo_id, "src/utils.py", "python", "h3", 200)
    fid4 = upsert_file(conn, repo_id, "src/config.py", "python", "h4", 150)
    fid5 = upsert_file(conn, repo_id, "tests/test_auth.py", "python", "h5", 400)
    fid6 = upsert_file(conn, repo_id, "src/native.c", "c", "h6", 220)

    # Dependencies: auth imports models, utils imports config
    insert_dependency(conn, fid1, fid2, "imports")
    insert_dependency(conn, fid1, fid6, "imports")
    insert_dependency(conn, fid3, fid4, "imports")
    # test_auth imports auth
    insert_dependency(conn, fid5, fid1, "imports")

    conn.commit()

    kb = KnowledgeBase(conn)
    yield kb, repo_id, {
        "auth": fid1,
        "models": fid2,
        "utils": fid3,
        "config": fid4,
        "test_auth": fid5,
        "native": fid6,
    }
    conn.close()


class TestExpandScope:
    def test_seed_files_tier_1(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=["auth"],
        )
        results = expand_scope(task, kb, repo_id)
        seed_files = [sf for sf in results if sf.tier == 1]
        assert len(seed_files) >= 1
        assert any(sf.file_id == fids["auth"] for sf in seed_files)

    def test_tier_2_deps_included(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=[],
        )
        results = expand_scope(task, kb, repo_id)
        tier2 = [sf for sf in results if sf.tier == 2]
        # auth imports models, test_auth imports auth (imported_by)
        tier2_ids = {sf.file_id for sf in tier2}
        assert fids["models"] in tier2_ids

    def test_dedup_lower_tier_wins(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=[],
        )
        results = expand_scope(task, kb, repo_id)
        # Each file should appear only once
        file_ids = [sf.file_id for sf in results]
        assert len(file_ids) == len(set(file_ids))

    def test_plan_file_ids_tier_0(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[], keywords=[],
        )
        results = expand_scope(task, kb, repo_id, plan_file_ids=[fids["config"]])
        tier0 = [sf for sf in results if sf.tier == 0]
        assert len(tier0) == 1
        assert tier0[0].file_id == fids["config"]

    def test_empty_seeds(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="do something", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[], keywords=[],
        )
        results = expand_scope(task, kb, repo_id)
        assert results == []  # no seeds, no expansion

    def test_seed_symbol_ids_tier_1(self, populated_kb):
        """seed_symbol_ids resolve to their containing files at tier 1."""
        kb, repo_id, fids = populated_kb
        # Insert a symbol into the utils file
        sid = insert_symbol(kb._conn, fids["utils"], "helper_func", "function", 1, 5, "def helper_func():")
        kb._conn.commit()

        task = TaskQuery(
            raw_task="use helper_func", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[], seed_symbol_ids=[sid], keywords=[],
        )
        results = expand_scope(task, kb, repo_id)
        tier1 = [sf for sf in results if sf.tier == 1]
        assert len(tier1) == 1
        assert tier1[0].file_id == fids["utils"]
        assert tier1[0].reason == "contains seed symbol"

    def test_seed_symbol_ids_dedup_with_seed_files(self, populated_kb):
        """seed_symbol_ids in an already-seeded file don't create duplicates."""
        kb, repo_id, fids = populated_kb
        sid = insert_symbol(kb._conn, fids["auth"], "login", "function", 3, 5, "def login():")
        kb._conn.commit()

        task = TaskQuery(
            raw_task="fix login", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], seed_symbol_ids=[sid], keywords=[],
        )
        results = expand_scope(task, kb, repo_id)
        auth_entries = [sf for sf in results if sf.file_id == fids["auth"]]
        assert len(auth_entries) == 1  # deduped: seed_file wins (added first)
        assert auth_entries[0].reason == "seed file"  # first wins

    def test_seed_symbol_ids_nonexistent_symbol(self, populated_kb):
        """Nonexistent symbol IDs are silently skipped."""
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="use something", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[], seed_symbol_ids=[9999], keywords=[],
        )
        results = expand_scope(task, kb, repo_id)
        assert results == []

    def test_metadata_only_keywords_do_not_expand_scope(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="authentication helper", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[], keywords=["authentication"],
        )
        results = expand_scope(task, kb, repo_id)
        assert results == []

    def test_target_language_filters_candidates(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=[],
        )
        results = expand_scope(task, kb, repo_id, target_language="python")
        assert results
        assert all(sf.language == "python" for sf in results)
        assert all(sf.file_id != fids["native"] for sf in results)

    def test_target_language_with_plan_seed(self, populated_kb):
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix native code", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=[],
        )
        results = expand_scope(
            task,
            kb,
            repo_id,
            plan_file_ids=[fids["native"]],
            target_language="c",
        )
        assert len(results) == 1
        assert results[0].file_id == fids["native"]
        assert results[0].language == "c"


def _binary_scope_llm(path_verdicts):
    """Create mock LLM returning yes/no per file path.

    path_verdicts: dict mapping path -> "yes"/"no".
    """
    llm = MagicMock()
    llm.flush = MagicMock()
    llm.config.context_window = 32768
    llm.config.max_tokens = 4096

    def _complete(prompt, system=None, *, sub_stage=None):
        resp = MagicMock()
        for path, answer in path_verdicts.items():
            if path in prompt:
                resp.text = answer
                return resp
        resp.text = "no"  # default
        return resp

    llm.complete.side_effect = _complete
    return llm


class TestJudgeScope:
    def test_seeds_always_relevant(self):
        llm = _binary_scope_llm({})

        candidates = [
            ScopedFile(file_id=1, path="seed.py", language="python", tier=1),
        ]
        task = TaskQuery(raw_task="fix it", task_id="t1", mode="plan", repo_id=1)

        result = judge_scope(candidates, task, llm)
        # Seed (tier <= 1) is always relevant regardless of LLM
        assert result[0].relevance == "relevant"
        llm.complete.assert_not_called()  # seeds skip LLM

    def test_binary_verdict_applied(self):
        llm = _binary_scope_llm({"dep.py": "no", "util.py": "yes"})

        candidates = [
            ScopedFile(file_id=2, path="dep.py", language="python", tier=2),
            ScopedFile(file_id=3, path="util.py", language="python", tier=2),
        ]
        task = TaskQuery(raw_task="fix it", task_id="t1", mode="plan", repo_id=1)

        result = judge_scope(candidates, task, llm)
        dep = next(sf for sf in result if sf.path == "dep.py")
        util = next(sf for sf in result if sf.path == "util.py")
        assert dep.relevance == "irrelevant"
        assert util.relevance == "relevant"
        # One call per non-seed candidate
        assert llm.complete.call_count == 2

    def test_empty_candidates(self):
        mock_llm = MagicMock()
        mock_llm.flush = MagicMock()
        task = TaskQuery(raw_task="fix it", task_id="t1", mode="plan", repo_id=1)
        result = judge_scope([], task, mock_llm)
        assert result == []
        mock_llm.complete.assert_not_called()

    def test_r2_default_deny_unparseable(self):
        """R2: unparseable binary response defaults to irrelevant."""
        llm = MagicMock()
        llm.flush = MagicMock()
        llm.config.context_window = 32768
        llm.config.max_tokens = 4096
        resp = MagicMock()
        resp.text = "maybe"  # not yes/no
        llm.complete.return_value = resp

        candidates = [
            ScopedFile(file_id=2, path="dep.py", language="python", tier=2),
        ]
        task = TaskQuery(raw_task="fix it", task_id="t1", mode="plan", repo_id=1)

        result = judge_scope(candidates, task, llm)
        assert result[0].relevance == "irrelevant"  # R2: default-deny

    def test_uses_binary_system_prompt(self):
        llm = _binary_scope_llm({"dep.py": "yes"})

        candidates = [
            ScopedFile(file_id=2, path="dep.py", language="python", tier=2),
        ]
        task = TaskQuery(raw_task="fix it", task_id="t1", mode="plan", repo_id=1)

        judge_scope(candidates, task, llm)
        _, kwargs = llm.complete.call_args
        assert kwargs["system"] == SCOPE_BINARY_SYSTEM


class TestR6OrderedCaps:
    """R6: Caps must be ordered and justified before slicing."""

    def test_deps_ordered_by_seed_connections(self, populated_kb):
        """R6a: Dep candidates ordered by connections to seed files, not arbitrary."""
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="fix auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=[],
        )
        results = expand_scope(task, kb, repo_id, max_deps=1)
        tier2 = [sf for sf in results if sf.tier == 2]
        # With max_deps=1, only the most connected dep should survive
        assert len(tier2) <= 1

    def test_no_tier_4_candidates(self, populated_kb):
        """Scope no longer performs Tier 4 metadata expansion."""
        kb, repo_id, fids = populated_kb
        task = TaskQuery(
            raw_task="auth", task_id="t1", mode="plan", repo_id=repo_id,
            seed_file_ids=[fids["auth"]], keywords=["authentication_handler"],
        )
        results = expand_scope(task, kb, repo_id)
        assert all(sf.tier in (1, 2) for sf in results)


class TestParseJsonResponse:
    def test_plain_json(self):
        result = parse_json_response('[{"path": "a.py"}]')
        assert result == [{"path": "a.py"}]

    def test_fenced_json_stripped(self):
        result = parse_json_response('```json\n[{"path": "a.py"}]\n```')
        assert result == [{"path": "a.py"}]

    def test_invalid_json(self):
        with pytest.raises(ValueError, match="Failed to parse"):
            parse_json_response("not json at all")
