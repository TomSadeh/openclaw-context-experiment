"""Shared stage helper functions for report/review orchestrators."""

from __future__ import annotations

import json

from clean_room_agent.db.raw_queries import insert_audit_event, insert_retrieval_llm_call
from clean_room_agent.token_estimation import check_prompt_budget, validate_prompt_budget


def complete_stage(
    llm,
    raw_conn,
    task_id: str,
    model_name: str,
    stage_name: str,
    system_prompt: str,
    prompt: str,
    trace_logger,
    sub_stage: str | None = None,
) -> str:
    """Run a single-stage LLM call, log trace/raw DB, and return response text."""
    model_cfg = llm.config
    validate_prompt_budget(
        prompt,
        system_prompt,
        model_cfg.context_window,
        model_cfg.max_tokens,
        stage_name,
    )
    llm.complete(prompt, system=system_prompt, sub_stage=sub_stage)
    calls = llm.flush()
    if trace_logger is not None:
        trace_logger.log_calls(stage_name, stage_name, calls, model_name)
    if len(calls) != 1:
        raise RuntimeError(f"Expected one LLM call for stage {stage_name}, got {len(calls)}")
    call = calls[0]
    insert_retrieval_llm_call(
        raw_conn,
        task_id,
        stage_name,
        model_name,
        call["prompt"],
        call["response"],
        call["prompt_tokens"],
        call["completion_tokens"],
        call["elapsed_ms"],
        stage_name=stage_name,
        system_prompt=call["system"],
        thinking=call.get("thinking"),
        sub_stage=call.get("sub_stage"),
        model_version=llm.config.model_version,
        adapter=llm.config.adapter,
    )
    raw_conn.commit()
    return call["response"]


def extract_json_object(text: str) -> dict:
    """Extract the first top-level JSON object from an LLM response text."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise RuntimeError("Expected JSON object in LLM response")
    raw = text[start:end + 1]
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise RuntimeError("Expected JSON object response")
    return data


def prompt_fits(
    prompt: str,
    system_prompt: str,
    context_window: int,
    max_tokens: int,
    stage_name: str,
) -> bool:
    """Return True if prompt budget validation passes for the given stage."""
    _estimated, _available, fits = check_prompt_budget(
        prompt, system_prompt, context_window, max_tokens
    )
    return fits


def is_scoped_task_id(target_task_id: str, row_task_id: str | None) -> bool:
    """Check if a row task_id belongs to target task scope (task or task:*)."""
    if row_task_id is None:
        return False
    if row_task_id == target_task_id:
        return True
    return row_task_id.startswith(f"{target_task_id}:")


def log_audit_event(
    raw_conn,
    *,
    component: str,
    task_id: str | None,
    event_type: str,
    detail: str,
) -> None:
    """Write an audit event and commit."""
    insert_audit_event(
        raw_conn,
        component=component,
        event_type=event_type,
        detail=detail,
        task_id=task_id,
    )
    raw_conn.commit()
