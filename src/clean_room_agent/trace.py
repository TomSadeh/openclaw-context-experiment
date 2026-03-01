"""Pipeline trace log: human-readable markdown trace of LLM calls."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


import re

logger = logging.getLogger(__name__)


def _safe_fence(content: str) -> str:
    """Return a backtick fence longer than any backtick run in content."""
    longest = 0
    for m in re.finditer(r"`+", content):
        longest = max(longest, len(m.group()))
    return "`" * max(longest + 1, 3)


class TraceLogger:
    """Streams LLM call records into a human-readable markdown trace."""

    def __init__(self, output_path: Path, task_id: str, task_description: str):
        self._output_path = output_path
        self._task_id = task_id
        self._task_description = task_description
        self._finalized = False
        self._next_call_number = 1

        # Running aggregates for summary header (constant memory).
        self._total_calls = 0
        self._total_prompt = 0
        self._total_completion = 0
        self._total_latency = 0
        self._has_none_prompt = False
        self._has_none_completion = False
        self._has_none_latency = False

        # Stream rendered call sections to a temp file to avoid unbounded memory.
        self._sections_file = NamedTemporaryFile(
            mode="w+", encoding="utf-8", delete=False,
            prefix="cra_trace_", suffix=".mdpart",
        )
        self._sections_path = Path(self._sections_file.name)

    def update_task_id(self, new_id: str) -> None:
        """Update the task_id (called by orchestrator after generating the real one)."""
        self._task_id = new_id

    def log_calls(
        self, stage_name: str, call_type: str, calls: list[dict], model: str,
    ) -> None:
        """Record a batch of flushed call dicts from LoggedLLMClient.flush()."""
        for call in calls:
            response = _require_call_field(call, "response")
            thinking = _require_call_field(call, "thinking")
            error = _require_call_field(call, "error")
            record = {
                "stage_name": stage_name,
                "call_type": call_type,
                "model": model,
                "system": call.get("system"),
                "prompt": call.get("prompt"),
                "response": response,
                "thinking": thinking,
                "prompt_tokens": call.get("prompt_tokens"),
                "completion_tokens": call.get("completion_tokens"),
                "elapsed_ms": call.get("elapsed_ms"),
                "error": error,
            }
            self._accumulate_stats(record)
            self._sections_file.write(self._format_call(self._next_call_number, record))
            self._next_call_number += 1

    def finalize(self) -> Path:
        """Write markdown trace to disk. Returns the output path.

        Raises RuntimeError if called more than once.
        """
        if self._finalized:
            raise RuntimeError("TraceLogger.finalize() already called")
        self._finalized = True
        self._output_path.parent.mkdir(parents=True, exist_ok=True)

        parts = [self._build_header()]
        self._sections_file.flush()
        self._sections_file.seek(0)
        sections = self._sections_file.read()
        if sections:
            parts.append(sections)

        self._output_path.write_text("\n".join(parts), encoding="utf-8")
        self._sections_file.close()
        try:
            self._sections_path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("Trace temp section cleanup failed for %s: %s", self._sections_path, e)
        return self._output_path

    def _build_header(self) -> str:
        """Render summary header with aggregate stats."""
        prompt_str = "N/A" if self._has_none_prompt else str(self._total_prompt)
        completion_str = "N/A" if self._has_none_completion else str(self._total_completion)
        latency_str = "N/A" if self._has_none_latency else f"{self._total_latency}ms"

        timestamp = datetime.now(timezone.utc).isoformat()

        return (
            f"# Pipeline Trace: {self._task_id}\n\n"
            f"**Generated:** {timestamp}\n\n"
            f"**Task:** {self._task_description}\n\n"
            f"**Summary:** {self._total_calls} calls | "
            f"Prompt tokens: {prompt_str} | "
            f"Completion tokens: {completion_str} | "
            f"Total latency: {latency_str}\n\n"
            f"---\n"
        )

    def _accumulate_stats(self, call: dict) -> None:
        """Update summary aggregates for one call record."""
        self._total_calls += 1
        pt = call.get("prompt_tokens")
        ct = call.get("completion_tokens")
        ms = call.get("elapsed_ms")
        if pt is None:
            self._has_none_prompt = True
        else:
            self._total_prompt += pt
        if ct is None:
            self._has_none_completion = True
        else:
            self._total_completion += ct
        if ms is None:
            self._has_none_latency = True
        else:
            self._total_latency += ms

    def _format_call(self, call_number: int, call: dict) -> str:
        """Render one call as a markdown section."""
        stage = call["stage_name"]
        call_type = call["call_type"]
        model = call["model"]
        pt = call.get("prompt_tokens")
        ct = call.get("completion_tokens")
        latency = call.get("elapsed_ms")

        pt_str = str(pt) if pt is not None else "N/A"
        ct_str = str(ct) if ct is not None else "N/A"
        latency_str = f"{latency}ms" if latency is not None else "N/A"

        parts = [
            f"\n## Call {call_number}: {stage} ({call_type})",
            f"Model: {model} | Prompt tokens: {pt_str} | "
            f"Completion tokens: {ct_str} | Latency: {latency_str}\n",
        ]

        # System prompt (collapsible)
        system = call["system"]
        if system:
            fence = _safe_fence(system)
            parts.append(
                f"### System Prompt\n"
                f"<details><summary>System prompt ({len(system)} chars)</summary>\n\n"
                f"{fence}\n{system}\n{fence}\n\n"
                f"</details>\n"
            )

        # User prompt (collapsible)
        prompt = call["prompt"]
        if prompt:
            fence = _safe_fence(prompt)
            parts.append(
                f"### User Prompt\n"
                f"<details><summary>User prompt ({len(prompt)} chars)</summary>\n\n"
                f"{fence}\n{prompt}\n{fence}\n\n"
                f"</details>\n"
            )

        # Thinking (collapsible, if present)
        thinking = call["thinking"]
        if thinking:
            fence = _safe_fence(thinking)
            parts.append(
                f"### Thinking\n"
                f"<details><summary>Thinking ({len(thinking)} chars)</summary>\n\n"
                f"{fence}\n{thinking}\n{fence}\n\n"
                f"</details>\n"
            )

        # Response (inline — primary audit target)
        response = call["response"]
        fence = _safe_fence(response)
        parts.append(
            f"### Response\n"
            f"{fence}\n{response}\n{fence}\n"
        )

        # Error (if present)
        error = call["error"]
        if error:
            fence = _safe_fence(error)
            parts.append(f"### Error\n{fence}\n{error}\n{fence}\n")

        return "\n".join(parts)


def _require_call_field(call: dict, field: str) -> str:
    """Require a string field in flushed call records."""
    if field not in call:
        raise RuntimeError(f"TraceLogger.log_calls missing required call field: {field}")
    value = call[field]
    if not isinstance(value, str):
        raise RuntimeError(
            f"TraceLogger.log_calls field {field!r} must be str, got {type(value).__name__}"
        )
    return value
