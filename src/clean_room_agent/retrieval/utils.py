"""Shared retrieval utilities."""

import json


def parse_json_response(text: str, context: str = "LLM") -> list | dict:
    """Parse JSON from LLM response.

    Args:
        text: Raw LLM response text.
        context: Label for error messages (e.g. "scope judgment", "precision").
    """
    raw_text = text
    text = text.strip()
    if text.startswith("```"):
        raise ValueError(
            f"Failed to parse {context} JSON: markdown code fences are not allowed.\n"
            f"Raw: {raw_text}"
        )
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse {context} JSON: {e}\nRaw: {raw_text}") from e
