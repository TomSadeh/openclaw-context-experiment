"""Topic taxonomy loading and validation for KB item curation."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tomllib

_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "knowledge_base" / "topic_taxonomy_draft.toml"


def load_taxonomy(path: Path | None = None) -> dict:
    """Load the topic taxonomy config. Returns the parsed dict."""
    p = path or _TAXONOMY_PATH
    if not p.exists():
        raise FileNotFoundError(f"Topic taxonomy not found: {p}")
    try:
        with open(p, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Topic taxonomy is not valid TOML: {p}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Topic taxonomy must be a mapping, got {type(data).__name__}")
    if "topics" not in data:
        raise ValueError("Topic taxonomy missing required 'topics' key")
    if "knowledge_roles" not in data:
        raise ValueError("Topic taxonomy missing required 'knowledge_roles' key")
    if "categories" not in data:
        raise ValueError("Topic taxonomy missing required 'categories' key")
    return data


def get_valid_topic_keys(taxonomy: dict) -> frozenset[str]:
    """Extract the set of valid topic_key values from a loaded taxonomy."""
    topics = taxonomy["topics"]
    if not isinstance(topics, list):
        raise ValueError(f"Topic taxonomy 'topics' must be a list, got {type(topics).__name__}")
    return frozenset(topics)


def get_valid_knowledge_roles(taxonomy: dict) -> frozenset[str]:
    """Extract the set of valid knowledge_role values from a loaded taxonomy."""
    roles = taxonomy["knowledge_roles"]
    if not isinstance(roles, list):
        raise ValueError(f"Topic taxonomy 'knowledge_roles' must be a list, got {type(roles).__name__}")
    return frozenset(roles)


def taxonomy_version(taxonomy: dict) -> str:
    """Return the taxonomy version string."""
    return taxonomy.get("version", "unknown")


def taxonomy_hash(taxonomy: dict) -> str:
    """Compute a stable hash of the taxonomy content."""
    topics = sorted(taxonomy.get("topics", []))
    roles = sorted(taxonomy.get("knowledge_roles", []))
    categories = taxonomy.get("categories", {})
    if not isinstance(categories, dict):
        raise ValueError(
            f"Topic taxonomy 'categories' must be a mapping, got {type(categories).__name__}"
        )
    category_parts: list[str] = []
    for language in sorted(categories):
        language_categories = categories[language]
        if not isinstance(language_categories, dict):
            raise ValueError(
                f"Topic taxonomy categories for {language!r} must be a mapping, "
                f"got {type(language_categories).__name__}"
            )
        for category_name in sorted(language_categories):
            topic_keys = language_categories[category_name]
            if not isinstance(topic_keys, list):
                raise ValueError(
                    f"Topic taxonomy category {language}.{category_name} must be a list, "
                    f"got {type(topic_keys).__name__}"
                )
            category_parts.append(
                f"{language}.{category_name}:{','.join(sorted(topic_keys))}"
            )
    payload = (
        f"roles:{','.join(roles)}|"
        f"topics:{','.join(topics)}|"
        f"categories:{'|'.join(category_parts)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def filter_topics_by_language(topic_keys: frozenset[str], language: str) -> list[str]:
    """Return topic keys matching a language prefix, sorted."""
    prefix = language.lower() + "."
    return sorted(key for key in topic_keys if key.startswith(prefix))


def get_category_hierarchy(taxonomy: dict, language: str = "c") -> dict[str, list[str]]:
    """Return {category_name: [topic_key, ...]} for one language."""
    categories = taxonomy["categories"]
    if not isinstance(categories, dict):
        raise ValueError(
            f"Topic taxonomy 'categories' must be a mapping, got {type(categories).__name__}"
        )
    language_categories = categories.get(language)
    if language_categories is None:
        return {}
    if not isinstance(language_categories, dict):
        raise ValueError(
            f"Topic taxonomy categories for {language!r} must be a mapping, "
            f"got {type(language_categories).__name__}"
        )

    valid_topics = get_valid_topic_keys(taxonomy)
    hierarchy: dict[str, list[str]] = {}
    seen_topics: set[str] = set()
    prefix = language.lower() + "."

    for category_name, topic_keys in language_categories.items():
        if not isinstance(category_name, str) or not category_name:
            raise ValueError("Topic taxonomy categories must use non-empty string names")
        if not isinstance(topic_keys, list):
            raise ValueError(
                f"Topic taxonomy category {language}.{category_name} must be a list, "
                f"got {type(topic_keys).__name__}"
            )
        normalized: list[str] = []
        for topic_key in topic_keys:
            if not isinstance(topic_key, str) or not topic_key:
                raise ValueError(
                    f"Topic taxonomy category {language}.{category_name} contains an invalid topic key"
                )
            if topic_key not in valid_topics:
                raise ValueError(
                    f"Topic taxonomy category {language}.{category_name} references unknown topic {topic_key!r}"
                )
            if not topic_key.startswith(prefix):
                raise ValueError(
                    f"Topic taxonomy category {language}.{category_name} contains cross-language topic {topic_key!r}"
                )
            if topic_key in seen_topics:
                raise ValueError(
                    f"Topic taxonomy topic {topic_key!r} appears in multiple categories for {language!r}"
                )
            seen_topics.add(topic_key)
            normalized.append(topic_key)
        hierarchy[category_name] = normalized

    missing = [
        topic_key
        for topic_key in filter_topics_by_language(valid_topics, language)
        if topic_key not in seen_topics
    ]
    if missing:
        raise ValueError(
            f"Topic taxonomy is missing category assignments for {language!r}: {missing}"
        )

    return hierarchy
