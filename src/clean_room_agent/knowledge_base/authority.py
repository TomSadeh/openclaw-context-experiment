"""Shared authority-configuration loading for KB curation and retrieval."""

from __future__ import annotations

from pathlib import Path
import tomllib

_AUTHORITY_CONFIG_PATH = Path(__file__).resolve().parents[3] / "knowledge_base" / "kb_source_authority.toml"


def load_authority_config(path: Path | None = None) -> dict:
    """Load the authority rules config."""
    config_path = path or _AUTHORITY_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Authority config not found: {config_path}")
    try:
        with open(config_path, "rb") as handle:
            data = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Authority config is not valid TOML: {config_path}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Authority config must be a mapping, got {type(data).__name__}"
        )
    if "rules" not in data:
        raise ValueError("Authority config missing required 'rules' key")
    if "descriptions" not in data:
        raise ValueError("Authority config missing required 'descriptions' key")
    if not isinstance(data["rules"], dict):
        raise ValueError("Authority config 'rules' must be a mapping")
    if not isinstance(data["descriptions"], dict):
        raise ValueError("Authority config 'descriptions' must be a mapping")
    return data


def get_source_descriptions(config: dict) -> dict[str, str]:
    """Extract validated source descriptions from loaded authority config."""
    descriptions = config["descriptions"]
    normalized: dict[str, str] = {}
    for source_name, description in descriptions.items():
        if not isinstance(source_name, str) or not source_name:
            raise ValueError("Authority config descriptions must use non-empty string keys")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"Authority config description for {source_name!r} must be a non-empty string"
            )
        normalized[source_name] = description.strip()
    return normalized
