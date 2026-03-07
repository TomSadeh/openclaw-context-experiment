"""Knowledge-base retrieval stage: multi-signal KB search + binary judgment."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from clean_room_agent.knowledge_base.metadata import _DOMAIN_KEYWORDS, _STDLIB_FUNCTIONS
from clean_room_agent.llm.client import LLMClient
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.query.kb_access import KBAccess
from clean_room_agent.query.models import KBSection
from clean_room_agent.retrieval.batch_judgment import run_binary_judgment
from clean_room_agent.retrieval.dataclasses import TaskQuery
from clean_room_agent.retrieval.stage import (
    KBSectionSelection,
    StageContext,
    register_stage,
    resolve_retrieval_param,
)
from clean_room_agent.retrieval.utils import parse_json_response
from clean_room_agent.token_estimation import validate_prompt_budget

logger = logging.getLogger(__name__)

MAX_KB_CANDIDATES = 30
MAX_KB_DOMAINS = 4
MAX_KB_FUNCTIONS = 8
MAX_KB_HEADERS = 4
MAX_KB_KEYWORDS = 8

_HEADER_RE = re.compile(r"<([a-zA-Z0-9_.-]+\.h)>")
_FUNC_CALL_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(", re.IGNORECASE)
_WORD_RE = re.compile(r"\b[a-z_][a-z0-9_]{2,}\b", re.IGNORECASE)

KB_BINARY_SYSTEM = (
    "You are a C knowledge-base relevance classifier. Given a coding task and one "
    "knowledge-base section, answer whether this section is needed to complete the task. "
    "Respond with ONLY \"yes\" or \"no\"."
)

KB_ITEM_SELECTION_SYSTEM = (
    "You are a C knowledge-base item selector. Given a coding task and a catalog of "
    "curated items from one knowledge-base section, choose the item numbers needed for the task. "
    "Respond with ONLY a JSON object of the form "
    "{\"selected_indices\": [0, 2]}."
)


@dataclass(frozen=True)
class KBCandidate:
    section: KBSection
    score: int
    reason: str

    @property
    def section_id(self) -> int:
        return self.section.id

    @property
    def section_key(self) -> str:
        return self.section.section_key

    @property
    def display_path(self) -> str:
        source_name = self.section.source_name or "unknown"
        return f"kb/{source_name}/{self.section.section_path}"


def _source_type_boost(task_type: str, source_type: str | None) -> int:
    if source_type is None:
        return 0
    if task_type == "feature":
        if source_type == "api_reference":
            return 20
        if source_type == "coding_standard":
            return 10
    if source_type == "book":
        return 8
    return 0


def _dedup_ranked(candidates: list[KBCandidate]) -> list[KBCandidate]:
    best: dict[str, KBCandidate] = {}
    for candidate in candidates:
        previous = best.get(candidate.section_key)
        if previous is None or candidate.score > previous.score:
            best[candidate.section_key] = candidate
    return sorted(best.values(), key=lambda c: (-c.score, c.section_key))


def _extract_domain_signals(task: TaskQuery, *, max_domains: int) -> list[str]:
    text = f"{task.raw_task} {' '.join(task.keywords)}".lower()
    scored: list[tuple[str, int]] = []
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        score = sum(1 for keyword in keywords if keyword.lower() in text)
        if score > 0:
            scored.append((domain, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [domain for domain, _score in scored[:max_domains]]


def _extract_function_signals(task: TaskQuery, *, max_functions: int) -> list[str]:
    text = task.raw_task.lower()
    called = {match.group(1).lower() for match in _FUNC_CALL_RE.finditer(text)}
    words = {match.group(0).lower() for match in _WORD_RE.finditer(text)}
    functions = sorted((called | words) & _STDLIB_FUNCTIONS)
    return functions[:max_functions]


def _extract_header_signals(task: TaskQuery, *, max_headers: int) -> list[str]:
    headers = sorted({f"<{match.group(1)}>" for match in _HEADER_RE.finditer(task.raw_task)})
    return headers[:max_headers]


def _extract_keyword_signals(task: TaskQuery, *, max_keywords: int) -> list[str]:
    return sorted(task.keywords, key=len, reverse=True)[:max_keywords]


def _find_kb_candidates(
    task: TaskQuery,
    kb_access: KBAccess,
    *,
    max_candidates: int,
    max_domains: int,
    max_functions: int,
    max_headers: int,
    max_keywords: int,
) -> list[KBCandidate]:
    domains = _extract_domain_signals(task, max_domains=max_domains)
    functions = _extract_function_signals(task, max_functions=max_functions)
    headers = _extract_header_signals(task, max_headers=max_headers)
    keywords = _extract_keyword_signals(task, max_keywords=max_keywords)

    candidates: list[KBCandidate] = []

    for domain in domains:
        for section in kb_access.search_by_domain(domain):
            candidates.append(KBCandidate(section, 80, f"domain={domain}"))

    for function_name in functions:
        for section in kb_access.search_by_function(function_name):
            candidates.append(KBCandidate(section, 75, f"related_function={function_name}"))

    for header in headers:
        for section in kb_access.search_by_header(header):
            candidates.append(KBCandidate(section, 70, f"header={header}"))

    for keyword in keywords:
        for section in kb_access.search_by_concept(keyword):
            candidates.append(KBCandidate(section, 50, f"concept={keyword}"))

    if not candidates:
        return []

    ranked = _dedup_ranked(candidates)
    boosted = [
        KBCandidate(
            section=candidate.section,
            score=candidate.score + _source_type_boost(task.task_type, candidate.section.source_type),
            reason=candidate.reason,
        )
        for candidate in ranked
    ]
    boosted = _dedup_ranked(boosted)
    kept = boosted[:max_candidates]
    dropped = boosted[max_candidates:]
    if dropped:
        logger.info(
            "KB stage dropped candidates beyond cap: %s",
            [(candidate.display_path, candidate.score, candidate.reason) for candidate in dropped],
        )
    return kept


def _format_kb_section(section: KBSection) -> str:
    return (
        f"Section: {section.title}\n"
        f"Source: {section.source_name} ({section.source_type})\n"
        f"Section type: {section.section_type}\n"
        f"Domain: {section.domain}\n"
        f"Concepts: {section.concepts}\n"
        f"Related functions: {section.related_functions}\n"
        f"Headers: {section.header}\n"
        f"C standard: {section.c_standard}"
    )


def _judge_kb_candidates(
    candidates: list[KBCandidate],
    task: TaskQuery,
    llm: LLMClient,
) -> list[KBCandidate]:
    if not candidates:
        return []

    task_header = f"Task: {task.raw_task}\nIntent: {task.intent_summary}\n\n"

    budget_kept: list[KBCandidate] = []
    budget_dropped: list[KBCandidate] = []
    for candidate in candidates:
        prompt = task_header + _format_kb_section(candidate.section)
        try:
            validate_prompt_budget(
                prompt,
                KB_BINARY_SYSTEM,
                llm.config.context_window,
                llm.config.max_tokens,
                "kb_retrieval_binary",
            )
            budget_kept.append(candidate)
        except ValueError:
            budget_dropped.append(candidate)
    if budget_dropped:
        logger.info(
            "KB stage dropped over-budget candidates before judgment: %s",
            [(candidate.display_path, candidate.score, candidate.reason) for candidate in budget_dropped],
        )

    verdict_map, omitted = run_binary_judgment(
        budget_kept,
        system_prompt=KB_BINARY_SYSTEM,
        task_context=task_header,
        llm=llm,
        format_item=lambda candidate: _format_kb_section(candidate.section),
        stage_name="kb_retrieval",
        item_key=lambda candidate: candidate.section_key,
        default_action="irrelevant",
    )
    if omitted:
        omitted_paths = sorted(
            candidate.display_path
            for candidate in budget_kept
            if candidate.section_key in omitted
        )
        logger.info(
            "KB stage default-denied %d/%d candidates after parse failures: %s",
            len(omitted),
            len(budget_kept),
            omitted_paths,
        )
    return [candidate for candidate in budget_kept if verdict_map[candidate.section_key]]


def _require_logged_client(llm: LLMClient, caller: str) -> None:
    if not hasattr(llm, "flush"):
        raise TypeError(
            f"{caller} requires a logging-capable LLM client (with flush()), "
            f"got {type(llm).__name__}"
        )


def _item_label(item) -> str:
    if item.label:
        return item.label
    return f"lines {item.start_line}-{item.end_line}"


def _parse_item_selection_response(
    response_text: str,
    *,
    item_count: int,
    section_path: str,
) -> list[int]:
    try:
        parsed = parse_json_response(response_text, "kb_item_selection")
    except ValueError:
        logger.warning(
            "R2: kb_item_selection returned invalid JSON for %s; excluding section. Response: %s",
            section_path,
            response_text,
        )
        return []

    if not isinstance(parsed, dict):
        logger.warning(
            "R2: kb_item_selection returned %s for %s; excluding section.",
            type(parsed).__name__,
            section_path,
        )
        return []

    raw_indices = parsed.get("selected_indices")
    if not isinstance(raw_indices, list):
        logger.warning(
            "R2: kb_item_selection missing selected_indices list for %s; excluding section. Response: %s",
            section_path,
            json.dumps(parsed, sort_keys=True),
        )
        return []

    seen: set[int] = set()
    dropped_values: list[object] = []
    for raw_index in raw_indices:
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            dropped_values.append(raw_index)
            continue
        if raw_index < 0 or raw_index >= item_count:
            dropped_values.append(raw_index)
            continue
        if raw_index in seen:
            dropped_values.append(raw_index)
            continue
        seen.add(raw_index)

    if dropped_values:
        logger.warning(
            "KB item selection dropped invalid indices for %s: %s",
            section_path,
            dropped_values,
        )

    return [index for index in range(item_count) if index in seen]


def _merge_kb_selections(
    existing: list[KBSectionSelection],
    additions: list[KBSectionSelection],
) -> list[KBSectionSelection]:
    merged: dict[str, KBSectionSelection] = {selection.section_key: selection for selection in existing}
    for selection in additions:
        previous = merged.get(selection.section_key)
        if previous is None:
            merged[selection.section_key] = selection
            continue

        item_pairs: dict[str, int] = {
            item_key: item_id
            for item_key, item_id in zip(previous.selected_item_keys, previous.selected_item_ids)
        }
        for item_key, item_id in zip(selection.selected_item_keys, selection.selected_item_ids):
            item_pairs.setdefault(item_key, item_id)

        if selection.tier < previous.tier:
            reason = selection.reason
            tier = selection.tier
        else:
            reason = previous.reason
            tier = previous.tier

        merged[selection.section_key] = KBSectionSelection(
            section_id=selection.section_id,
            section_key=selection.section_key,
            source_name=selection.source_name,
            section_path=selection.section_path,
            display_path=selection.display_path,
            tier=tier,
            reason=reason,
            parent_section_key=selection.parent_section_key or previous.parent_section_key,
            selected_item_ids=list(item_pairs.values()),
            selected_item_keys=list(item_pairs.keys()),
        )

    return sorted(merged.values(), key=lambda selection: (selection.tier, selection.display_path, selection.section_key))


def _select_kb_items(
    candidates: list[KBCandidate],
    task: TaskQuery,
    llm: LLMClient,
    kb_access: KBAccess,
) -> list[KBSectionSelection]:
    if not candidates:
        return []

    _require_logged_client(llm, "_select_kb_items")

    selections: list[KBSectionSelection] = []
    for candidate in candidates:
        items = kb_access.get_items_for_section(candidate.section_id)
        if not items:
            logger.info(
                "KB item selection excluded uncurated section: %s",
                candidate.display_path,
            )
            continue

        item_lines = [
            f"  [{index}] {item.item_type}: {_item_label(item)}"
            for index, item in enumerate(items)
        ]
        prompt = (
            f"Task: {task.raw_task}\n"
            f"Intent: {task.intent_summary}\n\n"
            f"Section: {candidate.section.title}\n"
            f"Source: {candidate.section.source_name} ({candidate.section.source_type})\n"
            f"Section type: {candidate.section.section_type}\n"
            "Items:\n"
            + "\n".join(item_lines)
            + "\n\nReturn JSON only."
        )

        try:
            validate_prompt_budget(
                prompt,
                KB_ITEM_SELECTION_SYSTEM,
                llm.config.context_window,
                llm.config.max_tokens,
                "kb_item_selection",
            )
        except ValueError:
            logger.info(
                "KB item selection excluded over-budget section catalog: %s",
                candidate.display_path,
            )
            continue

        response = llm.complete(
            prompt,
            system=KB_ITEM_SELECTION_SYSTEM,
            sub_stage="kb_item_selection",
        )
        selected_indices = _parse_item_selection_response(
            response.text,
            item_count=len(items),
            section_path=candidate.display_path,
        )
        if not selected_indices:
            logger.info(
                "KB item selection excluded section with no valid items: %s",
                candidate.display_path,
            )
            continue

        selected_items = [items[index] for index in selected_indices]
        parent_section_key = None
        if candidate.section.parent_section_id is not None:
            parent = kb_access.get_parent_section(candidate.section_id)
            if parent is not None:
                parent_section_key = parent.section_key

        selections.append(KBSectionSelection(
            section_id=candidate.section_id,
            section_key=candidate.section_key,
            source_name=candidate.section.source_name or "",
            section_path=candidate.section.section_path,
            display_path=candidate.display_path,
            tier=4,
            reason=f"kb_retrieval: {candidate.reason}",
            parent_section_key=parent_section_key,
            selected_item_ids=[item.id for item in selected_items],
            selected_item_keys=[item.item_key for item in selected_items],
        ))

    return selections


@register_stage("kb_retrieval", description=(
    "Finds relevant knowledge-base sections using deterministic signals "
    "(domain, related functions, headers, concepts), then performs per-section "
    "binary relevance judgment."
))
class KBRetrievalStage:
    @property
    def name(self) -> str:
        return "kb_retrieval"

    @property
    def preferred_role(self) -> str:
        return "classifier"

    def run(
        self,
        context: StageContext,
        kb: KnowledgeBase,
        kb_access: KBAccess | None,
        task: TaskQuery,
        llm: LLMClient,
    ) -> StageContext:
        if kb_access is None:
            logger.info("KB retrieval skipped: shared KB database is unavailable.")
            return context

        manifest = kb_access.get_manifest()
        context.kb_build_id = manifest.kb_build_id

        retrieval_params = context.retrieval_params
        candidates = _find_kb_candidates(
            task,
            kb_access,
            max_candidates=int(resolve_retrieval_param(retrieval_params, "max_kb_candidates")),
            max_domains=int(resolve_retrieval_param(retrieval_params, "max_kb_domains")),
            max_functions=int(resolve_retrieval_param(retrieval_params, "max_kb_functions")),
            max_headers=int(resolve_retrieval_param(retrieval_params, "max_kb_headers")),
            max_keywords=int(resolve_retrieval_param(retrieval_params, "max_kb_keywords")),
        )
        if not candidates:
            return context

        included = _judge_kb_candidates(candidates, task, llm)
        if not included:
            return context

        candidate_by_key: dict[str, KBCandidate] = {
            candidate.section_key: candidate for candidate in included
        }
        for candidate in included:
            parent = kb_access.get_parent_section(candidate.section_id)
            if parent is None or parent.section_key in candidate_by_key:
                continue
            logger.info(
                "KB stage auto-included parent section: child=%s parent=%s",
                candidate.display_path,
                f"kb/{parent.source_name}/{parent.section_path}",
            )
            candidate_by_key[parent.section_key] = KBCandidate(
                section=parent,
                score=0,
                reason=f"parent of {candidate.display_path}",
            )

        selections = _select_kb_items(
            list(candidate_by_key.values()),
            task,
            llm,
            kb_access,
        )
        if not selections:
            return context

        context.kb_selections = _merge_kb_selections(context.kb_selections, selections)
        return context
