"""Tests for topic taxonomy loading and validation."""

from pathlib import Path

import pytest

from clean_room_agent.knowledge_base.taxonomy import (
    filter_topics_by_language,
    get_category_hierarchy,
    get_valid_knowledge_roles,
    get_valid_topic_keys,
    load_taxonomy,
    taxonomy_hash,
    taxonomy_version,
)


@pytest.fixture
def taxonomy():
    return load_taxonomy()


class TestLoadTaxonomy:
    def test_loads_default_path(self, taxonomy):
        assert "topics" in taxonomy
        assert "knowledge_roles" in taxonomy
        assert "categories" in taxonomy
        assert "version" in taxonomy

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_taxonomy(tmp_path / "nonexistent.yaml")

    def test_invalid_format_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("just a string")
        with pytest.raises(ValueError, match="valid TOML"):
            load_taxonomy(bad)

    def test_missing_topics_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text('knowledge_roles = ["api_fact"]\ncategories = {}\n')
        with pytest.raises(ValueError, match="topics"):
            load_taxonomy(bad)

    def test_missing_roles_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text('topics = ["c.foo.bar"]\ncategories = {}\n')
        with pytest.raises(ValueError, match="knowledge_roles"):
            load_taxonomy(bad)

    def test_missing_categories_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text('topics = ["c.foo.bar"]\nknowledge_roles = ["api_fact"]\n')
        with pytest.raises(ValueError, match="categories"):
            load_taxonomy(bad)


class TestGetValidSets:
    def test_knowledge_roles(self, taxonomy):
        roles = get_valid_knowledge_roles(taxonomy)
        assert "api_fact" in roles
        assert "example" in roles
        assert "background" in roles
        assert "safety_rule" in roles
        assert "implementation_pattern" in roles

    def test_topic_keys(self, taxonomy):
        topics = get_valid_topic_keys(taxonomy)
        assert "c.memory.allocation" in topics
        assert "c.pointers.basics" in topics
        assert "python.typing.protocol" in topics

    def test_topic_keys_are_frozenset(self, taxonomy):
        topics = get_valid_topic_keys(taxonomy)
        assert isinstance(topics, frozenset)


class TestFilterByLanguage:
    def test_c_topics(self, taxonomy):
        topics = get_valid_topic_keys(taxonomy)
        c_topics = filter_topics_by_language(topics, "c")
        assert all(t.startswith("c.") for t in c_topics)
        assert "c.memory.allocation" in c_topics

    def test_python_topics(self, taxonomy):
        topics = get_valid_topic_keys(taxonomy)
        py_topics = filter_topics_by_language(topics, "python")
        assert all(t.startswith("python.") for t in py_topics)
        assert "python.typing.protocol" in py_topics

    def test_unknown_language_empty(self, taxonomy):
        topics = get_valid_topic_keys(taxonomy)
        assert filter_topics_by_language(topics, "rust") == []

    def test_sorted(self, taxonomy):
        topics = get_valid_topic_keys(taxonomy)
        c_topics = filter_topics_by_language(topics, "c")
        assert c_topics == sorted(c_topics)


class TestCategoryHierarchy:
    def test_c_hierarchy(self, taxonomy):
        hierarchy = get_category_hierarchy(taxonomy, "c")
        assert "stdlib" in hierarchy
        assert "c.stdlib.malloc" in hierarchy["stdlib"]

    def test_python_hierarchy(self, taxonomy):
        hierarchy = get_category_hierarchy(taxonomy, "python")
        assert "typing" in hierarchy
        assert "python.typing.protocol" in hierarchy["typing"]

    def test_unknown_language_empty(self, taxonomy):
        assert get_category_hierarchy(taxonomy, "rust") == {}


class TestVersionAndHash:
    def test_version(self, taxonomy):
        assert taxonomy_version(taxonomy) == "draft-2026-03-08"

    def test_hash_deterministic(self, taxonomy):
        h1 = taxonomy_hash(taxonomy)
        h2 = taxonomy_hash(taxonomy)
        assert h1 == h2
        assert len(h1) == 16

    def test_hash_changes_with_content(self, taxonomy):
        import copy
        modified = copy.deepcopy(taxonomy)
        modified["topics"].append("c.test.new_topic")
        assert taxonomy_hash(modified) != taxonomy_hash(taxonomy)
