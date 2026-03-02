"""Shared orchestrator helpers for loop plumbing and bookkeeping."""

from __future__ import annotations

import json
import uuid
from collections import deque
from pathlib import Path

from clean_room_agent.db.raw_queries import insert_retrieval_llm_call


def accumulate_optional_tokens(values: list[int | None]) -> int | None:
    """Sum token counts, returning None if any individual value is None."""
    total = 0
    for value in values:
        if value is None:
            return None
        total += value
    return total


def flush_llm_calls(
    llm,
    raw_conn,
    task_id: str,
    call_type: str,
    stage_name: str,
    trace_logger=None,
) -> tuple[int | None, int | None, int]:
    """Flush LLM call records to raw DB.

    Returns (total_prompt_tokens, total_completion_tokens, total_latency_ms).
    Token counts are None if any individual call reported None.
    """
    prompt_tokens_list: list[int | None] = []
    completion_tokens_list: list[int | None] = []
    total_latency = 0
    calls = llm.flush()
    if trace_logger is not None:
        trace_logger.log_calls(stage_name, call_type, calls, llm.config.model)
    for call in calls:
        insert_retrieval_llm_call(
            raw_conn,
            task_id,
            call_type,
            llm.config.model,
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
        prompt_tokens_list.append(call["prompt_tokens"])
        completion_tokens_list.append(call["completion_tokens"])
        total_latency += call["elapsed_ms"]
    raw_conn.commit()
    return (
        accumulate_optional_tokens(prompt_tokens_list),
        accumulate_optional_tokens(completion_tokens_list),
        total_latency,
    )


def write_temp_plan(affected_files: list[str], tmp_dir: Path) -> Path:
    """Write a minimal plan JSON for Tier 0 seeding in retrieval pipeline."""
    plan_data = {"affected_files": [{"path": path} for path in affected_files]}
    tmp_file = tmp_dir / f"plan_{uuid.uuid4().hex[:8]}.json"
    tmp_file.write_text(json.dumps(plan_data), encoding="utf-8")
    return tmp_file


def get_task_run_id(conn, task_id: str) -> int:
    """Look up task_run_id from raw DB. Raises RuntimeError if not found."""
    row = conn.execute(
        "SELECT id FROM task_runs WHERE task_id = ?", (task_id,)
    ).fetchone()
    if row is None:
        raise RuntimeError(f"task_run not found for {task_id}")
    return row["id"]


def topological_sort(items, get_id, get_deps):
    """Topological sort items by depends_on. Raises on cycles."""
    try:
        id_to_item = {get_id(item): item for item in items}
    except (AttributeError, TypeError, KeyError) as e:
        for item in items:
            try:
                get_id(item)
            except (AttributeError, TypeError, KeyError):
                raise RuntimeError(
                    f"_topological_sort: get_id failed on item {item!r}: {e}"
                ) from e
        raise
    in_degree = {get_id(item): 0 for item in items}
    adjacency = {get_id(item): [] for item in items}
    valid_ids = set(id_to_item.keys())

    for item in items:
        try:
            deps = get_deps(item)
        except (AttributeError, TypeError, KeyError) as e:
            raise RuntimeError(
                f"_topological_sort: get_deps failed on item {item!r}: {e}"
            ) from e
        for dep in deps:
            if dep in valid_ids:
                adjacency[dep].append(get_id(item))
                in_degree[get_id(item)] += 1

    queue = deque(node_id for node_id, degree in in_degree.items() if degree == 0)
    result = []
    while queue:
        node = queue.popleft()
        result.append(id_to_item[node])
        for neighbor in adjacency[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if len(result) != len(items):
        raise RuntimeError(
            "Cycle detected in dependency graph - validate_plan should have "
            "caught this. This indicates a bug or unvalidated plan input."
        )
    return result
