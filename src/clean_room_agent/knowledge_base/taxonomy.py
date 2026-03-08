"""Topic taxonomy loading and validation for KB item curation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "knowledge_base" / "topic_taxonomy_draft.yaml"


def load_taxonomy(path: Path | None = None) -> dict:
    """Load the topic taxonomy YAML. Returns the parsed dict."""
    p = path or _TAXONOMY_PATH
    if not p.exists():
        raise FileNotFoundError(f"Topic taxonomy not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Topic taxonomy must be a YAML mapping, got {type(data).__name__}")
    if "topics" not in data:
        raise ValueError("Topic taxonomy missing required 'topics' key")
    if "knowledge_roles" not in data:
        raise ValueError("Topic taxonomy missing required 'knowledge_roles' key")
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
    payload = f"roles:{','.join(roles)}|topics:{','.join(topics)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def filter_topics_by_language(topic_keys: frozenset[str], language: str) -> list[str]:
    """Return topic keys matching a language prefix, sorted."""
    prefix = language.lower() + "."
    return sorted(key for key in topic_keys if key.startswith(prefix))
