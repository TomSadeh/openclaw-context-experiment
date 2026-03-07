"""Shared retrieval utilities."""

import json


def parse_json_response(text: str, context: str = "LLM") -> list | dict:
    """Parse JSON from LLM response.

    Strips markdown code fences if present — small models add them
    habitually despite system prompt instructions not to.

    Args:
        text: Raw LLM response text.
        context: Label for error messages (e.g. "scope judgment", "precision").
    """
    raw_text = text
    text = text.strip()
    if text.startswith("```"):
        # Strip opening fence (```json, ```JSON, or bare ```)
        first_newline = text.index("\n")
        text = text[first_newline + 1:]
        # Strip closing fence
        if text.rstrip().endswith("```"):
            text = text.rstrip()
            text = text[: text.rfind("```")].rstrip()
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse {context} JSON: {e}\nRaw: {raw_text}") from e
