"""Context assembly: build ContextPackage from stage outputs + disk reads."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from clean_room_agent.retrieval.budget import (
    BudgetTracker,
    estimate_framing_tokens,
    estimate_tokens,
)
from clean_room_agent.retrieval.dataclasses import (
    BudgetConfig,
    ContextPackage,
    FileContent,
)
from clean_room_agent.retrieval.stage import KBSectionSelection, StageContext
from clean_room_agent.retrieval.utils import parse_json_response
from clean_room_agent.token_estimation import check_prompt_budget

if TYPE_CHECKING:
    from clean_room_agent.llm.client import LLMClient
    from clean_room_agent.query.api import KnowledgeBase
    from clean_room_agent.query.kb_access import KBAccess

logger = logging.getLogger(__name__)

_DETAIL_PRIORITY = {"primary": 0, "supporting": 1, "type_context": 2}

REFILTER_SYSTEM = (
    "You are Jane, a context budget optimizer. Given a list of files with their sizes and "
    "detail levels, select the subset that fits within the given token budget. "
    "Prioritize primary files, then supporting, then type_context. "
    "Respond with a JSON array of file paths to KEEP: [\"path1.py\", \"path2.py\"]. "
    "Respond with ONLY the JSON array, no markdown fencing or extra text."
)


def assemble_context(
    context: StageContext,
    budget: BudgetConfig,
    repo_path: Path,
    llm: LLMClient | None = None,
    kb: KnowledgeBase | None = None,
    kb_access: KBAccess | None = None,
) -> ContextPackage:
    """Build a budget-compliant ContextPackage from stage outputs."""
    tracker = BudgetTracker(budget)
    assembly_decisions: list[dict] = []

    task_header = f"# Task\n{context.task.raw_task}\n"
    intent_header = f"# Intent\n{context.task.intent_summary}\n" if context.task.intent_summary else ""
    tracker.consume(estimate_tokens(task_header + intent_header))

    file_detail, file_symbols, file_info, sorted_fids, classify_decisions = (
        _classify_project_file_inclusions(context)
    )
    assembly_decisions.extend(classify_decisions)

    rendered_project_files, read_decisions = _read_and_render_project_files(
        sorted_fids, file_info, file_detail, repo_path, context, kb,
    )
    assembly_decisions.extend(read_decisions)

    rendered_kb_files, kb_decisions = _render_kb_selections(
        context.kb_selections,
        kb_access,
    )
    assembly_decisions.extend(kb_decisions)

    rendered_files = rendered_project_files + rendered_kb_files
    rendered_files.sort(
        key=lambda item: (
            _DETAIL_PRIORITY[item["detail"]],
            item["tier"],
            item["path"],
        )
    )

    rendered_files, trim_decisions = _trim_to_budget(
        rendered_files,
        tracker,
        context,
        llm,
    )
    assembly_decisions.extend(trim_decisions)

    file_contents: list[FileContent] = []
    for rendered_file in rendered_files:
        if not tracker.can_fit(rendered_file["tokens"]):
            logger.warning(
                "R1: dropping %s; cannot fit %d tokens in remaining %d budget",
                rendered_file["path"],
                rendered_file["tokens"],
                tracker.remaining,
            )
            assembly_decisions.append(_decision_from_rendered(
                rendered_file,
                included=False,
                reason=(
                    "budget_overflow: "
                    f"{rendered_file['tokens']} tokens exceeds remaining {tracker.remaining}"
                ),
            ))
            continue

        tracker.consume(rendered_file["tokens"])
        file_contents.append(FileContent(
            file_id=rendered_file["entity_id"],
            path=rendered_file["path"],
            language=rendered_file["language"],
            content=rendered_file["rendered"],
            token_estimate=rendered_file["tokens"],
            detail_level=rendered_file["detail"],
            included_symbols=rendered_file["included_symbols"],
            metadata_summary=rendered_file["metadata_summary"],
            origin_kind=rendered_file["origin_kind"],
            origin_key=rendered_file["origin_key"],
        ))
        assembly_decisions.append({
            "origin_kind": rendered_file["origin_kind"],
            "origin_key": rendered_file["origin_key"],
            "file_id": rendered_file["entity_id"] if rendered_file["origin_kind"] == "project" else None,
            "item_keys": list(rendered_file.get("item_keys", [])),
            "included": True,
            "reason": f"included: detail={rendered_file['detail']}, tokens={rendered_file['tokens']}",
        })

    if os.environ.get("CRA_DEBUG_BUDGET"):
        _validate_framing_estimates(file_contents)

    return ContextPackage(
        task=context.task,
        files=file_contents,
        total_token_estimate=tracker.used,
        budget=budget,
        metadata={
            "files_considered": len(file_info) + len(context.kb_selections),
            "files_included": len(file_contents),
            "budget_remaining": tracker.remaining,
            "assembly_decisions": assembly_decisions,
        },
    )


def _validate_framing_estimates(file_contents: list[FileContent]) -> None:
    for file_content in file_contents:
        estimated = estimate_framing_tokens(
            file_content.path,
            file_content.language,
            file_content.detail_level,
            has_metadata=bool(file_content.metadata_summary),
        )
        actual_framing = _count_actual_framing_tokens(file_content)
        if abs(estimated - actual_framing) > 5:
            logger.warning(
                "T2-11 framing mismatch for %s: estimated=%d actual=%d (delta=%d)",
                file_content.path,
                estimated,
                actual_framing,
                estimated - actual_framing,
            )


def _count_actual_framing_tokens(file_content: FileContent) -> int:
    framing_parts = [f"## {file_content.path} [{file_content.detail_level}]"]
    if file_content.metadata_summary:
        framing_parts.append(file_content.metadata_summary)
    framing_parts.append(f"```{file_content.language}")
    framing_parts.append("```")
    framing_text = "\n".join(framing_parts) + "\n"
    return estimate_tokens(framing_text)


def _classify_project_file_inclusions(
    context: StageContext,
) -> tuple[dict[int, str], dict[int, list[str]], dict[int, dict], list[int], list[dict]]:
    file_detail: dict[int, str] = {}
    file_symbols: dict[int, list[str]] = {}
    decisions: list[dict] = []

    for classified_symbol in context.classified_symbols:
        if classified_symbol.detail_level == "excluded":
            continue
        current = file_detail.get(classified_symbol.file_id)
        if current is None or _DETAIL_PRIORITY[classified_symbol.detail_level] < _DETAIL_PRIORITY[current]:
            file_detail[classified_symbol.file_id] = classified_symbol.detail_level
        file_symbols.setdefault(classified_symbol.file_id, []).append(classified_symbol.name)

    for file_id in context.included_file_ids:
        if file_id not in file_detail:
            logger.warning("R2: file_id=%d has no classified symbols; excluding from context", file_id)
            decisions.append({
                "origin_kind": "project",
                "origin_key": "",
                "file_id": file_id,
                "item_keys": [],
                "included": False,
                "reason": "R2: no classified symbols; default exclude",
            })

    file_info: dict[int, dict] = {}
    for scoped_file in context.scoped_files:
        if scoped_file.file_id in file_detail and scoped_file.relevance == "relevant":
            file_info[scoped_file.file_id] = {
                "path": scoped_file.path,
                "language": scoped_file.language,
                "tier": scoped_file.tier,
            }

    sorted_fids = sorted(
        file_info.keys(),
        key=lambda file_id: (
            _DETAIL_PRIORITY[file_detail[file_id]],
            file_info[file_id]["tier"],
            file_info[file_id]["path"],
        ),
    )

    return file_detail, file_symbols, file_info, sorted_fids, decisions


def _read_and_render_project_files(
    sorted_fids: list[int],
    file_info: dict[int, dict],
    file_detail: dict[int, str],
    repo_path: Path,
    context: StageContext,
    kb: KnowledgeBase | None,
) -> tuple[list[dict], list[dict]]:
    metadata_map = {}
    if kb is not None:
        metadata_map = kb.get_file_metadata_batch(list(sorted_fids))

    rendered_files: list[dict] = []
    decisions: list[dict] = []
    for file_id in sorted_fids:
        info = file_info[file_id]
        if file_id not in file_detail:
            logger.warning("R2: file %d has no detail classification; excluding", file_id)
            decisions.append({
                "origin_kind": "project",
                "origin_key": info["path"],
                "file_id": file_id,
                "item_keys": [],
                "included": False,
                "reason": "R2: no detail classification; default exclude",
            })
            continue

        detail = file_detail[file_id]
        source = _read_file_source(info, detail, repo_path)
        rendered = _render_at_level(source, detail, file_id, context, kb=kb)
        content_tokens = estimate_tokens(rendered)

        metadata_summary = ""
        metadata = metadata_map.get(file_id)
        if metadata:
            parts = []
            if metadata.purpose:
                parts.append(f"Purpose: {metadata.purpose}")
            if metadata.domain:
                parts.append(f"Domain: {metadata.domain}")
            if parts:
                metadata_summary = " | ".join(parts)

        meta_tokens = estimate_tokens(metadata_summary) if metadata_summary else 0
        framing_tokens = estimate_framing_tokens(
            info["path"],
            info["language"],
            detail,
            has_metadata=bool(metadata_summary),
        )

        rendered_files.append({
            "entity_id": file_id,
            "origin_kind": "project",
            "origin_key": info["path"],
            "path": info["path"],
            "language": info["language"],
            "detail": detail,
            "rendered": rendered,
            "tokens": content_tokens + framing_tokens + meta_tokens,
            "metadata_summary": metadata_summary,
            "included_symbols": list(file_symbols_for_file(context, file_id)),
            "tier": info["tier"],
            "item_keys": [],
        })

    return rendered_files, decisions


def file_symbols_for_file(context: StageContext, file_id: int) -> list[str]:
    return [
        classified_symbol.name
        for classified_symbol in context.classified_symbols
        if classified_symbol.file_id == file_id and classified_symbol.detail_level != "excluded"
    ]


def _render_kb_selections(
    selections: list[KBSectionSelection],
    kb_access: KBAccess | None,
) -> tuple[list[dict], list[dict]]:
    if not selections:
        return [], []
    if kb_access is None:
        raise RuntimeError(
            "R1: cannot render KB selections without shared KB database access."
        )

    section_context = kb_access.get_section_context_batch([selection.section_id for selection in selections])
    all_item_keys: list[str] = []
    for selection in selections:
        all_item_keys.extend(selection.selected_item_keys)
    items_by_key = {
        item.item_key: item
        for item in kb_access.get_items_by_keys(all_item_keys)
    }

    rendered_files: list[dict] = []
    decisions: list[dict] = []
    for selection in selections:
        if not selection.selected_item_keys:
            decisions.append({
                "origin_kind": "kb",
                "origin_key": selection.section_key,
                "file_id": None,
                "item_keys": [],
                "included": False,
                "reason": "R2: KB selection has no selected items; default exclude",
            })
            continue

        section = section_context.get(selection.section_id)
        if section is None:
            raise RuntimeError(
                f"R1: KB section context missing for {selection.section_key}."
            )

        rendered = _render_selected_kb_items(selection, items_by_key)
        content_tokens = estimate_tokens(rendered)
        metadata_summary = _kb_metadata_summary(section)
        meta_tokens = estimate_tokens(metadata_summary) if metadata_summary else 0
        framing_tokens = estimate_framing_tokens(
            selection.display_path,
            "c",
            "supporting",
            has_metadata=bool(metadata_summary),
        )

        rendered_files.append({
            "entity_id": selection.section_id,
            "origin_kind": "kb",
            "origin_key": selection.section_key,
            "path": selection.display_path,
            "language": "c",
            "detail": "supporting",
            "rendered": rendered,
            "tokens": content_tokens + framing_tokens + meta_tokens,
            "metadata_summary": metadata_summary,
            "included_symbols": [],
            "tier": selection.tier,
            "item_keys": list(selection.selected_item_keys),
        })

    return rendered_files, decisions


def _kb_metadata_summary(section: dict) -> str:
    parts = []
    source_name = section.get("source_name")
    source_type = section.get("source_type")
    if source_name:
        if source_type:
            parts.append(f"Source: {source_name} ({source_type})")
        else:
            parts.append(f"Source: {source_name}")
    if section.get("domain"):
        parts.append(f"Domain: {section['domain']}")
    if section.get("header"):
        parts.append(f"Header: {section['header']}")
    if section.get("related_functions"):
        parts.append(f"Related: {section['related_functions']}")
    return " | ".join(parts)


def _kb_item_label(item) -> str:
    if item.label:
        return item.label
    return f"lines {item.start_line}-{item.end_line}"


def _render_selected_kb_items(
    selection: KBSectionSelection,
    items_by_key: dict,
) -> str:
    parts = []
    for item_key in selection.selected_item_keys:
        item = items_by_key.get(item_key)
        if item is None:
            raise RuntimeError(
                f"R1: KB item selection for {selection.section_key} is inconsistent with the KB database."
            )
        parts.append(f"[{item.item_type}] {_kb_item_label(item)}\n{item.content}")
    return "\n\n".join(parts)


def _trim_to_budget(
    rendered_files: list[dict],
    tracker: BudgetTracker,
    context: StageContext,
    llm: LLMClient | None,
) -> tuple[list[dict], list[dict]]:
    decisions: list[dict] = []
    total_tokens = sum(rendered_file["tokens"] for rendered_file in rendered_files)

    if total_tokens > tracker.remaining:
        files_before = list(rendered_files)
        if llm is not None:
            keep_paths = _refilter_files(rendered_files, tracker.remaining, context, llm)
            rendered_files = [rendered_file for rendered_file in rendered_files if rendered_file["path"] in keep_paths]
            for rendered_file in files_before:
                if rendered_file["path"] not in keep_paths:
                    decisions.append(_decision_from_rendered(
                        rendered_file,
                        included=False,
                        reason=(
                            "refilter: LLM excluded "
                            f"(detail={rendered_file['detail']}, tokens={rendered_file['tokens']})"
                        ),
                    ))
        else:
            raise RuntimeError(
                "R1: budget exceeded during context assembly "
                f"({total_tokens} > {tracker.remaining}) with no refilter LLM. "
                "Provide a logging-capable LLM client for refilter or reduce "
                "upstream candidate selection before assembly."
            )

    rendered_files, group_drops = _enforce_group_integrity(rendered_files, context.classified_symbols)
    for drop in group_drops:
        decisions.append({
            "origin_kind": "project",
            "origin_key": drop["path"],
            "file_id": drop["file_id"],
            "item_keys": [],
            "included": False,
            "reason": drop["reason"],
        })

    return rendered_files, decisions


def _decision_from_rendered(rendered_file: dict, *, included: bool, reason: str) -> dict:
    return {
        "origin_kind": rendered_file["origin_kind"],
        "origin_key": rendered_file["origin_key"],
        "file_id": rendered_file["entity_id"] if rendered_file["origin_kind"] == "project" else None,
        "item_keys": list(rendered_file.get("item_keys", [])),
        "included": included,
        "reason": reason,
    }


def _enforce_group_integrity(
    rendered_files: list[dict],
    classified_symbols: list,
) -> tuple[list[dict], list[dict]]:
    from clean_room_agent.retrieval.dataclasses import ClassifiedSymbol

    group_files: dict[str, set[int]] = {}
    for classified_symbol in classified_symbols:
        if isinstance(classified_symbol, ClassifiedSymbol) and classified_symbol.group_id is not None:
            group_files.setdefault(classified_symbol.group_id, set()).add(classified_symbol.file_id)

    if not group_files:
        return rendered_files, []

    included_project_file_ids = {
        rendered_file.get("entity_id", rendered_file.get("file_id"))
        for rendered_file in rendered_files
        if rendered_file.get("origin_kind", "project") == "project"
    }

    drop_file_ids: set[int] = set()
    for group_id, required_file_ids in group_files.items():
        present = required_file_ids & included_project_file_ids
        if present and present != required_file_ids:
            logger.warning(
                "R2: group %s partially included (%d/%d files); dropping all group files",
                group_id,
                len(present),
                len(required_file_ids),
            )
            drop_file_ids |= present

    if not drop_file_ids:
        return rendered_files, []

    drops: list[dict] = []
    for rendered_file in rendered_files:
        rendered_file_id = rendered_file.get("entity_id", rendered_file.get("file_id"))
        if rendered_file.get("origin_kind", "project") == "project" and rendered_file_id in drop_file_ids:
            drops.append({
                "file_id": rendered_file_id,
                "path": rendered_file["path"],
                "reason": "group_integrity: partial group dropped (R2 default-deny)",
            })

    filtered = [
        rendered_file
        for rendered_file in rendered_files
        if not (
            rendered_file.get("origin_kind", "project") == "project"
            and rendered_file.get("entity_id", rendered_file.get("file_id")) in drop_file_ids
        )
    ]
    return filtered, drops


def _require_logged_client(llm: LLMClient, caller: str) -> None:
    if not hasattr(llm, "flush"):
        raise TypeError(
            f"{caller} requires a logging-capable LLM client (with flush()), "
            f"got {type(llm).__name__}"
        )


def _refilter_files(
    rendered_files: list[dict],
    budget_limit: int,
    context: StageContext,
    llm: LLMClient,
) -> set[str]:
    _require_logged_client(llm, "_refilter_files")

    file_lines = [
        f"- {rendered_file['path']} [{rendered_file['detail']}] ~{rendered_file['tokens']} tokens"
        for rendered_file in rendered_files
    ]

    prompt = (
        f"Task: {context.task.raw_task}\n"
        f"Budget: {budget_limit} tokens available\n\n"
        f"Files (total exceeds budget):\n" + "\n".join(file_lines) + "\n\n"
        "Select the subset of files to keep within budget."
    )

    estimated, available, fits = check_prompt_budget(
        prompt,
        REFILTER_SYSTEM,
        llm.config.context_window,
        llm.config.max_tokens,
    )
    if not fits:
        raise RuntimeError(
            "R3/R1: refilter prompt exceeds model budget "
            f"({estimated} tokens, available {available}). "
            "Upstream curation must reduce candidate set before refilter."
        )

    response = llm.complete(prompt, system=REFILTER_SYSTEM)
    keep_list = parse_json_response(response.text, "refilter")

    if not isinstance(keep_list, list):
        raise ValueError(
            f"R18: refilter LLM returned {type(keep_list).__name__}, expected list. "
            "Cannot curate context with invalid LLM response."
        )

    valid_paths = {rendered_file["path"] for rendered_file in rendered_files}
    keep_paths = {path for path in keep_list if isinstance(path, str) and path in valid_paths}
    dropped = [path for path in keep_list if isinstance(path, str) and path not in valid_paths]
    if dropped:
        logger.warning(
            "R2: refilter LLM suggested %d unknown paths; dropped: %s",
            len(dropped),
            dropped,
        )
    if not keep_paths and keep_list:
        raise ValueError(
            f"R18: refilter LLM returned {len(keep_list)} paths, none valid. "
            f"Expected paths from: {sorted(valid_paths)}"
        )
    return keep_paths


def _read_file_source(
    info: dict,
    detail: str,
    repo_path: Path,
) -> str:
    path = info["path"]
    abs_path = repo_path / path
    try:
        return abs_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, IOError) as error:
        raise RuntimeError(
            f"R1: cannot read file {path!r} (detail={detail}): {error}. "
            "File was classified by precision stage but cannot be read."
        ) from error


def _render_at_level(
    source: str,
    detail_level: str,
    file_id: int,
    context: StageContext,
    kb: KnowledgeBase | None = None,
) -> str:
    if detail_level == "primary":
        return source

    lines = source.split("\n")

    if detail_level == "type_context":
        return _extract_signatures(lines, file_id, context)

    return _extract_supporting(lines, file_id, context, kb=kb)


def _extract_signatures(
    lines: list[str],
    file_id: int | None = None,
    context: StageContext | None = None,
) -> str:
    if context is not None and file_id is not None:
        signatures = []
        for classified_symbol in context.classified_symbols:
            if classified_symbol.file_id == file_id and classified_symbol.detail_level != "excluded":
                if classified_symbol.signature:
                    signatures.append(classified_symbol.signature)
                else:
                    index = classified_symbol.start_line - 1
                    if 0 <= index < len(lines):
                        signatures.append(lines[index])
        if signatures:
            return "\n".join(signatures)

    return "# (no signatures found)"


def _extract_supporting(
    lines: list[str],
    file_id: int,
    context: StageContext,
    kb: KnowledgeBase | None = None,
) -> str:
    file_symbols = [
        classified_symbol
        for classified_symbol in context.classified_symbols
        if classified_symbol.file_id == file_id and classified_symbol.detail_level != "excluded"
    ]

    if not file_symbols:
        return _extract_signatures(lines, file_id, context)

    docstring_lines_by_symbol: dict[int, int] = {}
    if kb is not None:
        docstrings = kb.get_docstrings_for_file(file_id)
        for docstring in docstrings:
            if docstring.symbol_id is not None:
                docstring_lines_by_symbol[docstring.symbol_id] = docstring.content.count("\n") + 1

    parts = []
    previous_end = 0
    for classified_symbol in sorted(file_symbols, key=lambda symbol: symbol.start_line):
        if previous_end > 0 and classified_symbol.start_line > previous_end + 1:
            parts.append("...")

        doc_lines = docstring_lines_by_symbol.get(classified_symbol.symbol_id, 0)
        if doc_lines > 0:
            signature_end = min(classified_symbol.start_line + 1 + doc_lines, classified_symbol.end_line, len(lines))
        else:
            signature_end = min(classified_symbol.end_line, len(lines))

        chunk = "\n".join(lines[max(0, classified_symbol.start_line - 1):signature_end])
        parts.append(chunk)
        previous_end = classified_symbol.end_line

    return "\n".join(parts) if parts else _extract_signatures(lines, file_id, context)
