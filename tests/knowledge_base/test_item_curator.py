"""Tests for KB item curation — Gemini-powered pass."""

from pathlib import Path

import pytest

from clean_room_agent.knowledge_base.item_curator import (
    _apply_curation,
    _build_curation_prompt,
    _build_system_prompt,
    _parse_curation_response,
    _pre_assign_knowledge_role,
)
from clean_room_agent.knowledge_base.item_extractor import ExtractedItem
from clean_room_agent.knowledge_base.taxonomy import (
    get_valid_knowledge_roles,
    get_valid_topic_keys,
    load_taxonomy,
)


@pytest.fixture
def taxonomy():
    return load_taxonomy()


@pytest.fixture
def valid_roles(taxonomy):
    return get_valid_knowledge_roles(taxonomy)


@pytest.fixture
def valid_topics(taxonomy):
    return get_valid_topic_keys(taxonomy)


class TestPreAssignKnowledgeRole:
    def test_complete_program_is_example(self):
        item = ExtractedItem("complete_program", 0, 5, "code", "deterministic")
        assert _pre_assign_knowledge_role(item) == "example"

    def test_function_definition_is_example(self):
        item = ExtractedItem("function_definition", 0, 5, "code", "deterministic")
        assert _pre_assign_knowledge_role(item) == "example"

    def test_code_snippet_is_example(self):
        item = ExtractedItem("code_snippet", 0, 5, "code", "deterministic")
        assert _pre_assign_knowledge_role(item) == "example"

    def test_declaration_is_example(self):
        item = ExtractedItem("declaration", 0, 1, "int x;", "deterministic")
        assert _pre_assign_knowledge_role(item) == "example"

    def test_prototype_is_api_fact(self):
        item = ExtractedItem("prototype", 0, 1, "int foo(void);", "deterministic")
        assert _pre_assign_knowledge_role(item) == "api_fact"

    def test_explanation_is_none(self):
        item = ExtractedItem("explanation", 0, 3, "text", "deterministic")
        assert _pre_assign_knowledge_role(item) is None

    def test_rule_is_none(self):
        item = ExtractedItem("rule", 0, 2, "text", "deterministic")
        assert _pre_assign_knowledge_role(item) is None


class TestBuildSystemPrompt:
    def test_includes_source_name(self):
        prompt = _build_system_prompt("knr2", "book", ["api_fact"], ["c.basics.hello_world"])
        assert "knr2" in prompt
        assert "book" in prompt

    def test_includes_roles(self):
        prompt = _build_system_prompt("test", "book", ["api_fact", "example"], ["c.basics.hello_world"])
        assert '"api_fact"' in prompt
        assert '"example"' in prompt

    def test_includes_topics(self):
        prompt = _build_system_prompt("test", "book", ["api_fact"], ["c.memory.allocation", "c.io.printf"])
        assert "c.memory.allocation" in prompt
        assert "c.io.printf" in prompt


class TestBuildCurationPrompt:
    def test_includes_section_info(self):
        items = [ExtractedItem("explanation", 0, 2, "hello", "deterministic")]
        prompt = _build_curation_prompt("ch1/intro", "Introduction", "hello\nworld", items)
        assert "ch1/intro" in prompt
        assert "Introduction" in prompt

    def test_includes_domain(self):
        items = [ExtractedItem("explanation", 0, 1, "text", "deterministic")]
        prompt = _build_curation_prompt("p", "T", "text", items, domain="memory_management")
        assert "Domain: memory_management" in prompt

    def test_shows_pre_assigned_role(self):
        items = [ExtractedItem("code_snippet", 0, 1, "code", "deterministic", knowledge_role="example")]
        prompt = _build_curation_prompt("p", "T", "code", items)
        assert "[role=example]" in prompt


class TestParseCurationResponse:
    def test_valid_json(self):
        response = '[{"item_index": 0, "label": "test", "action": "keep", "revised_type": null, "flagged": false, "knowledge_role": "background", "topic_key": "c.basics.hello_world"}]'
        updates = _parse_curation_response(response, 1)
        assert len(updates) == 1
        assert updates[0]["knowledge_role"] == "background"
        assert updates[0]["topic_key"] == "c.basics.hello_world"

    def test_strips_markdown_fences(self):
        response = '```json\n[{"item_index": 0, "label": "test", "action": "keep"}]\n```'
        updates = _parse_curation_response(response, 1)
        assert len(updates) == 1

    def test_invalid_json_raises(self):
        with pytest.raises(Exception):
            _parse_curation_response("not json", 1)

    def test_wrong_type_raises(self):
        with pytest.raises(ValueError, match="JSON array"):
            _parse_curation_response('{"not": "array"}', 1)


class TestApplyCuration:
    def test_applies_label_and_role(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "intro to malloc",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
            "knowledge_role": "background",
            "topic_key": "c.memory.allocation",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert len(result) == 1
        assert result[0].label == "intro to malloc"
        assert result[0].knowledge_role == "background"
        assert result[0].topic_key == "c.memory.allocation"
        assert result[0].curation_status == "curated"

    def test_keeps_deterministic_role(self, valid_roles, valid_topics):
        """Pre-assigned knowledge_role is kept if Gemini doesn't override."""
        items = [ExtractedItem("code_snippet", 0, 1, "code", "deterministic", knowledge_role="example")]
        updates = [{
            "item_index": 0,
            "label": "malloc example",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
            "knowledge_role": "example",
            "topic_key": "c.memory.allocation",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert result[0].knowledge_role == "example"
        assert result[0].topic_key == "c.memory.allocation"

    def test_rejects_invalid_topic_key(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "test",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
            "knowledge_role": "background",
            "topic_key": "invalid.topic.key",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert result[0].topic_key is None  # Invalid key rejected

    def test_rejects_invalid_knowledge_role(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "test",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
            "knowledge_role": "invalid_role",
            "topic_key": "c.memory.allocation",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert result[0].knowledge_role is None  # Invalid role rejected

    def test_merge_preserves_role_and_topic(self, valid_roles, valid_topics):
        items = [
            ExtractedItem("explanation", 0, 2, "text", "deterministic",
                          knowledge_role="background", topic_key="c.basics.hello_world"),
            ExtractedItem("code_snippet", 2, 3, "code", "needs_review",
                          knowledge_role="example", topic_key="c.basics.hello_world"),
        ]
        updates = [
            {"item_index": 0, "label": "intro", "action": "keep",
             "knowledge_role": "background", "topic_key": "c.basics.hello_world"},
            {"item_index": 1, "label": "inline code", "action": "merge"},
        ]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert len(result) == 1
        assert result[0].item_type == "explanation"
        assert result[0].knowledge_role == "background"
        assert result[0].topic_key == "c.basics.hello_world"

    def test_flagged_item_preserves_fields(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "unclear",
            "action": "keep",
            "revised_type": None,
            "flagged": True,
            "knowledge_role": "background",
            "topic_key": "c.memory.allocation",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert result[0].curation_status == "flagged"
        assert result[0].knowledge_role == "background"
        assert result[0].topic_key == "c.memory.allocation"

    def test_missing_gemini_fields_leaves_none(self, valid_roles, valid_topics):
        """When Gemini omits knowledge_role/topic_key, they stay None."""
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "test",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert result[0].knowledge_role is None
        assert result[0].topic_key is None

    def test_null_topic_key_from_gemini(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "test",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
            "knowledge_role": "background",
            "topic_key": None,
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        assert result[0].knowledge_role == "background"
        assert result[0].topic_key is None


class TestSaveRuntimeReadiness:
    """Verify runtime_ready logic without hitting a real DB."""

    def test_curated_with_both_fields_is_runtime_ready(self, valid_roles, valid_topics):
        items = [ExtractedItem("code_snippet", 0, 1, "code", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "malloc call",
            "action": "keep",
            "revised_type": None,
            "flagged": False,
            "knowledge_role": "example",
            "topic_key": "c.memory.allocation",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        item = result[0]
        is_ready = (
            item.curation_status == "curated"
            and item.knowledge_role is not None
            and item.knowledge_role in valid_roles
            and item.topic_key is not None
            and item.topic_key in valid_topics
        )
        assert is_ready

    def test_flagged_is_not_runtime_ready(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "unclear",
            "action": "keep",
            "flagged": True,
            "knowledge_role": "background",
            "topic_key": "c.basics.hello_world",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        item = result[0]
        is_ready = (
            item.curation_status == "curated"
            and item.knowledge_role in valid_roles
            and item.topic_key in valid_topics
        )
        assert not is_ready  # flagged items are not runtime-ready

    def test_missing_topic_is_not_runtime_ready(self, valid_roles, valid_topics):
        items = [ExtractedItem("explanation", 0, 2, "text", "deterministic")]
        updates = [{
            "item_index": 0,
            "label": "test",
            "action": "keep",
            "flagged": False,
            "knowledge_role": "background",
        }]
        result = _apply_curation(items, updates, valid_roles=valid_roles, valid_topics=valid_topics)
        item = result[0]
        is_ready = (
            item.curation_status == "curated"
            and item.knowledge_role is not None
            and item.knowledge_role in valid_roles
            and item.topic_key is not None
            and item.topic_key in valid_topics
        )
        assert not is_ready


class TestAuthorityConfig:
    def test_loads_default_path(self):
        from clean_room_agent.knowledge_base.item_curator import load_authority_config

        config = load_authority_config()
        assert "rules" in config
        assert "descriptions" in config
        assert "version" in config

    def test_has_knr2_rules(self):
        from clean_room_agent.knowledge_base.item_curator import load_authority_config

        config = load_authority_config()
        assert "knr2" in config["rules"]
        rules = config["rules"]["knr2"]
        assert len(rules) >= 3
        roles = {r["role"] for r in rules}
        assert "example" in roles
        assert "api_fact" in roles
        assert config["descriptions"]["knr2"]

    def test_missing_file_raises(self, tmp_path):
        from clean_room_agent.knowledge_base.item_curator import load_authority_config

        with pytest.raises(FileNotFoundError):
            load_authority_config(tmp_path / "nonexistent.yaml")

    def test_valid_bands(self):
        from clean_room_agent.knowledge_base.item_curator import load_authority_config

        config = load_authority_config()
        valid_bands = {"primary", "secondary", "supplementary", "exclude"}
        for source, rules in config["rules"].items():
            for rule in rules:
                assert rule["band"] in valid_bands, f"{source}: invalid band {rule['band']}"
