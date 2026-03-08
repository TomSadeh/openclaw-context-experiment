"""Tests for stage protocol, context, and registry."""

import json

import pytest

from clean_room_agent.retrieval.dataclasses import (
    ClassifiedSymbol,
    ScopedFile,
    TaskQuery,
)
from clean_room_agent.retrieval.stage import (
    KBSectionSelection,
    StageContext,
    StageInfo,
    _STAGE_REGISTRY,
    get_stage,
    get_stage_descriptions,
    register_stage,
)


@pytest.fixture
def sample_task():
    return TaskQuery(
        raw_task="fix the bug", task_id="t1", mode="plan", repo_id=1,
        seed_file_ids=[10], keywords=["bug"],
    )


class TestStageContext:
    def test_initial_state(self, sample_task):
        ctx = StageContext(task=sample_task, repo_id=1, repo_path="/repo")
        assert ctx.scoped_files == []
        assert ctx.included_file_ids == set()
        assert ctx.classified_symbols == []
        assert ctx.kb_build_id == ""
        assert ctx.kb_selections == []
        assert ctx.kb_selected_source_ids is None
        assert ctx.kb_selected_categories is None
        assert ctx.kb_selected_topic_keys is None
        assert ctx.tokens_used == 0

    def test_get_relevant_file_ids(self, sample_task):
        ctx = StageContext(task=sample_task, repo_id=1, repo_path="/repo")
        ctx.scoped_files = [
            ScopedFile(file_id=1, path="a.py", language="python", tier=1, relevance="relevant"),
            ScopedFile(file_id=2, path="b.py", language="python", tier=2, relevance="irrelevant"),
            ScopedFile(file_id=3, path="c.py", language="python", tier=3, relevance="relevant"),
        ]
        assert ctx.get_relevant_file_ids() == {1, 3}

    def test_mutation(self, sample_task):
        ctx = StageContext(task=sample_task, repo_id=1, repo_path="/repo")
        ctx.scoped_files.append(
            ScopedFile(file_id=1, path="a.py", language="python", tier=1)
        )
        ctx.included_file_ids.add(1)
        ctx.kb_build_id = "kb-build-1"
        ctx.kb_selections.append(KBSectionSelection(
            section_id=99,
            section_key="knr2:ch1",
            source_name="knr2",
            section_path="ch1",
            display_path="kb/knr2/ch1",
            tier=4,
            reason="kb_retrieval: concept=stdio",
            selected_item_ids=[7, 8],
            selected_item_keys=["knr2:ch1#item:0", "knr2:ch1#item:1"],
        ))
        ctx.kb_selected_source_ids = [1]
        ctx.kb_selected_categories = ["pointers"]
        ctx.kb_selected_topic_keys = ["c.pointers.function_pointers"]
        ctx.tokens_used = 100
        ctx.stage_timings["scope"] = 500
        assert len(ctx.scoped_files) == 1
        assert 1 in ctx.included_file_ids
        assert ctx.kb_build_id == "kb-build-1"
        assert ctx.kb_selections[0].selected_item_ids == [7, 8]

    def test_to_dict(self, sample_task):
        ctx = StageContext(task=sample_task, repo_id=1, repo_path="/repo")
        ctx.scoped_files = [
            ScopedFile(file_id=1, path="a.py", language="python", tier=1, relevance="relevant"),
        ]
        ctx.classified_symbols = [
            ClassifiedSymbol(symbol_id=10, file_id=1, name="foo", kind="function",
                             start_line=1, end_line=5, detail_level="primary"),
        ]
        ctx.included_file_ids = {1}
        ctx.kb_build_id = "kb-build-42"
        ctx.kb_selections = [
            KBSectionSelection(
                section_id=42,
                section_key="cppreference:memory/malloc",
                source_name="cppreference",
                section_path="memory/malloc",
                display_path="kb/cppreference/memory/malloc",
                tier=4,
                reason="kb_retrieval: related_function=malloc",
                selected_item_ids=[1001, 1002],
                selected_item_keys=[
                    "cppreference:memory/malloc#item:0",
                    "cppreference:memory/malloc#item:1",
                ],
            ),
        ]
        ctx.kb_selected_source_ids = [7]
        ctx.kb_selected_categories = ["functions", "pointers"]
        ctx.kb_selected_topic_keys = ["c.functions.basics", "c.pointers.function_pointers"]
        ctx.tokens_used = 200

        data = ctx.to_dict()
        assert data["repo_id"] == 1
        assert data["repo_path"] == "/repo"
        assert len(data["scoped_files"]) == 1
        assert data["scoped_files"][0]["path"] == "a.py"
        assert len(data["classified_symbols"]) == 1
        assert data["classified_symbols"][0]["name"] == "foo"
        assert data["included_file_ids"] == [1]
        assert data["kb_build_id"] == "kb-build-42"
        assert data["kb_selections"][0]["section_key"] == "cppreference:memory/malloc"
        assert data["kb_selected_source_ids"] == [7]
        assert data["kb_selected_categories"] == ["functions", "pointers"]
        assert data["kb_selected_topic_keys"] == ["c.functions.basics", "c.pointers.function_pointers"]
        assert data["tokens_used"] == 200

    def test_from_dict_round_trip(self, sample_task):
        ctx = StageContext(task=sample_task, repo_id=1, repo_path="/repo")
        ctx.scoped_files = [
            ScopedFile(file_id=5, path="x.py", language="python", tier=2,
                       relevance="relevant", reason="dep"),
        ]
        ctx.classified_symbols = [
            ClassifiedSymbol(symbol_id=20, file_id=5, name="bar", kind="class",
                             start_line=10, end_line=30, detail_level="supporting",
                             reason="context"),
        ]
        ctx.included_file_ids = {5}
        ctx.kb_build_id = "kb-build-99"
        ctx.kb_selections = [
            KBSectionSelection(
                section_id=5,
                section_key="knr2:ch2",
                source_name="knr2",
                section_path="ch2",
                display_path="kb/knr2/ch2",
                tier=4,
                reason="kb_retrieval: concept=arrays",
                selected_item_ids=[200, 201],
                selected_item_keys=["knr2:ch2#item:0", "knr2:ch2#item:1"],
            ),
        ]
        ctx.kb_selected_source_ids = [2]
        ctx.kb_selected_categories = ["arrays"]
        ctx.kb_selected_topic_keys = ["c.basics.arrays"]
        ctx.tokens_used = 500
        ctx.stage_timings = {"scope": 100}

        restored = StageContext.from_dict(ctx.to_dict(), sample_task)
        assert restored.repo_id == 1
        assert len(restored.scoped_files) == 1
        assert restored.scoped_files[0].path == "x.py"
        assert len(restored.classified_symbols) == 1
        assert restored.classified_symbols[0].name == "bar"
        assert restored.included_file_ids == {5}
        assert restored.kb_build_id == "kb-build-99"
        assert restored.kb_selections[0].selected_item_ids == [200, 201]
        assert restored.kb_selected_source_ids == [2]
        assert restored.kb_selected_categories == ["arrays"]
        assert restored.kb_selected_topic_keys == ["c.basics.arrays"]
        assert restored.tokens_used == 500

    def test_to_json(self, sample_task):
        ctx = StageContext(task=sample_task, repo_id=1, repo_path="/repo")
        ctx.kb_build_id = "kb-build-json"
        ctx.kb_selections = [
            KBSectionSelection(
                section_id=5,
                section_key="knr2:ch3",
                source_name="knr2",
                section_path="ch3",
                display_path="kb/knr2/ch3",
                tier=4,
                reason="kb_retrieval: concept=pointers",
                selected_item_ids=[10],
                selected_item_keys=["knr2:ch3#item:0"],
            ),
        ]
        ctx.kb_selected_source_ids = [3]
        ctx.kb_selected_categories = ["pointers"]
        ctx.kb_selected_topic_keys = ["c.pointers.basics"]
        data = json.loads(ctx.to_json())
        assert data["repo_id"] == 1
        assert data["kb_build_id"] == "kb-build-json"
        assert data["kb_selections"][0]["selected_item_keys"] == ["knr2:ch3#item:0"]
        assert data["kb_selected_topic_keys"] == ["c.pointers.basics"]

    def test_from_dict_backward_compat_missing_kb_topic_cache(self, sample_task):
        data = {
            "repo_id": 1,
            "repo_path": "/repo",
            "scoped_files": [],
            "included_file_ids": [],
            "classified_symbols": [],
            "kb_build_id": "",
            "kb_selections": [],
            "tokens_used": 0,
            "stage_timings": {},
        }
        restored = StageContext.from_dict(data, sample_task)
        assert restored.kb_selected_source_ids is None
        assert restored.kb_selected_categories is None
        assert restored.kb_selected_topic_keys is None


class TestStageRegistry:
    def test_register_and_get(self):
        original = dict(_STAGE_REGISTRY)

        @register_stage("test_stage_123", description="A test stage for unit tests")
        class TestStage123:
            @property
            def name(self):
                return "test_stage_123"

            def run(self, context, kb, kb_access, task, llm):
                return context

        stage = get_stage("test_stage_123")
        assert stage.name == "test_stage_123"

        _STAGE_REGISTRY.clear()
        _STAGE_REGISTRY.update(original)

    def test_registry_stores_stage_info(self):
        original = dict(_STAGE_REGISTRY)

        @register_stage("test_info_stage", description="Info test")
        class InfoStage:
            @property
            def name(self):
                return "test_info_stage"

            def run(self, context, kb, kb_access, task, llm):
                return context

        info = _STAGE_REGISTRY["test_info_stage"]
        assert isinstance(info, StageInfo)
        assert info.cls is InfoStage
        assert info.description == "Info test"

        _STAGE_REGISTRY.clear()
        _STAGE_REGISTRY.update(original)

    def test_empty_description_raises(self):
        with pytest.raises(ValueError, match="non-empty description"):
            @register_stage("bad_stage", description="")
            class BadStage:
                pass

    def test_unknown_stage_raises(self):
        with pytest.raises(ValueError, match="Unknown stage"):
            get_stage("nonexistent_stage_xyz")

    def test_builtin_stages_registered(self):
        import clean_room_agent.retrieval.scope_stage  # noqa: F401
        import clean_room_agent.retrieval.precision_stage  # noqa: F401

        scope = get_stage("scope")
        assert scope.name == "scope"

        precision = get_stage("precision")
        assert precision.name == "precision"

    def test_stages_registered_via_package_import(self):
        import clean_room_agent.retrieval  # noqa: F401

        scope = get_stage("scope")
        assert scope.name == "scope"
        precision = get_stage("precision")
        assert precision.name == "precision"

    def test_get_stage_descriptions(self):
        import clean_room_agent.retrieval.scope_stage  # noqa: F401
        import clean_room_agent.retrieval.precision_stage  # noqa: F401

        descs = get_stage_descriptions()
        assert "scope" in descs
        assert "precision" in descs
        assert "import" in descs["scope"].lower() or "files" in descs["scope"].lower()
        assert "symbol" in descs["precision"].lower() or "classif" in descs["precision"].lower()

    def test_builtin_descriptions_non_empty(self):
        import clean_room_agent.retrieval.scope_stage  # noqa: F401
        import clean_room_agent.retrieval.precision_stage  # noqa: F401

        descs = get_stage_descriptions()
        for name, desc in descs.items():
            assert desc, f"Stage {name!r} has empty description"


class TestFromDictMissingKeys:
    def test_missing_scoped_files_raises(self, sample_task):
        data = {
            "repo_id": 1,
            "repo_path": "/repo",
            "included_file_ids": [],
            "classified_symbols": [],
            "kb_build_id": "",
            "kb_selections": [],
            "kb_selected_source_ids": None,
            "kb_selected_categories": None,
            "kb_selected_topic_keys": None,
            "tokens_used": 0,
            "stage_timings": {},
        }
        with pytest.raises(KeyError):
            StageContext.from_dict(data, sample_task)

    def test_missing_tokens_used_raises(self, sample_task):
        data = {
            "repo_id": 1,
            "repo_path": "/repo",
            "scoped_files": [],
            "included_file_ids": [],
            "classified_symbols": [],
            "kb_build_id": "",
            "kb_selections": [],
            "kb_selected_source_ids": None,
            "kb_selected_categories": None,
            "kb_selected_topic_keys": None,
            "stage_timings": {},
        }
        with pytest.raises(KeyError):
            StageContext.from_dict(data, sample_task)

    def test_missing_kb_fields_raises(self, sample_task):
        data = {
            "repo_id": 1,
            "repo_path": "/repo",
            "scoped_files": [],
            "included_file_ids": [],
            "classified_symbols": [],
            "kb_build_id": "",
            "tokens_used": 0,
            "stage_timings": {},
        }
        with pytest.raises(KeyError):
            StageContext.from_dict(data, sample_task)
