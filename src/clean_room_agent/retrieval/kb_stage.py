"""Knowledge-base retrieval stage: curated-item search plus binary judgment."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from clean_room_agent.knowledge_base.metadata import _DOMAIN_KEYWORDS, _STDLIB_FUNCTIONS
from clean_room_agent.llm.client import LLMClient
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.query.kb_access import KBAccess
from clean_room_agent.query.models import KBItemRecord
from clean_room_agent.retrieval.batch_judgment import run_binary_judgment
from clean_room_agent.retrieval.dataclasses import TaskQuery
from clean_room_agent.retrieval.prompts import KB_BINARY_SYSTEM
from clean_room_agent.retrieval.stage import (
    KBSectionSelection,
    StageContext,
    register_stage,
    resolve_retrieval_param,
)
from clean_room_agent.token_estimation import validate_prompt_budget

logger = logging.getLogger(__name__)

MAX_KB_CANDIDATES = 30
MAX_KB_DOMAINS = 4
MAX_KB_FUNCTIONS = 8
MAX_KB_HEADERS = 4
MAX_KB_KEYWORDS = 8
_AUTHORITY_ORDER = {"primary": 0, "secondary": 1, "supplementary": 2}
_OVERLAP_ORDER = {"canonical": 0, "complementary": 1}

_HEADER_RE = re.compile(r"<([a-zA-Z0-9_.-]+\.h)>")
_FUNC_CALL_RE = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(", re.IGNORECASE)
_WORD_RE = re.compile(r"\b[a-z_][a-z0-9_]{2,}\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class KBItemCandidate:
    item: KBItemRecord
    score: int
    reasons: tuple[str, ...]

    @property
    def item_key(self) -> str:
        return self.item.item_key

    @property
    def section_id(self) -> int:
        return self.item.section_id

    @property
    def section_key(self) -> str:
        return self.item.section_key

    @property
    def source_name(self) -> str:
        return self.item.source_name or ""

    @property
    def section_path(self) -> str:
        return self.item.provenance_path

    @property
    def display_path(self) -> str:
        source_name = self.item.source_name or "unknown"
        return f"kb/{source_name}/{self.item.provenance_path}"

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons)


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


def _merge_ranked_candidates(candidates: list[KBItemCandidate]) -> list[KBItemCandidate]:
    merged: dict[str, KBItemCandidate] = {}
    for candidate in candidates:
        previous = merged.get(candidate.item_key)
        if previous is None:
            merged[candidate.item_key] = candidate
            continue
        merged[candidate.item_key] = KBItemCandidate(
            item=candidate.item,
            score=previous.score + candidate.score,
            reasons=tuple(sorted(set(previous.reasons) | set(candidate.reasons))),
        )
    return sorted(
        merged.values(),
        key=lambda candidate: (
            -candidate.score,
            _AUTHORITY_ORDER.get(candidate.item.authority_band, 99),
            _OVERLAP_ORDER.get(candidate.item.overlap_role, 99),
            candidate.item.priority_rank,
            candidate.item.source_name or "",
            candidate.item.provenance_path,
            candidate.item.ordering,
            candidate.item.item_key,
        ),
    )


def _normalized_task_text(task: TaskQuery) -> tuple[str, set[str]]:
    text = f"{task.raw_task} {' '.join(task.keywords)}".lower()
    tokens = set(_TOKEN_RE.findall(text))
    return text, tokens


def _task_contains_keyword(text: str, tokens: set[str], keyword: str) -> bool:
    normalized = keyword.lower().strip()
    if not normalized:
        return False
    if " " in normalized or "-" in normalized or normalized.startswith("#"):
        return normalized in text
    return normalized in tokens


def _extract_domain_signals(task: TaskQuery, *, max_domains: int) -> list[str]:
    text, tokens = _normalized_task_text(task)
    scored: list[tuple[str, int]] = []
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        score = sum(1 for keyword in keywords if _task_contains_keyword(text, tokens, keyword))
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
) -> list[KBItemCandidate]:
    domains = _extract_domain_signals(task, max_domains=max_domains)
    functions = _extract_function_signals(task, max_functions=max_functions)
    headers = _extract_header_signals(task, max_headers=max_headers)
    keywords = _extract_keyword_signals(task, max_keywords=max_keywords)

    candidates: list[KBItemCandidate] = []

    for domain in domains:
        for item in kb_access.search_by_domain(domain):
            candidates.append(KBItemCandidate(item=item, score=60, reasons=(f"domain={domain}",)))

    for function_name in functions:
        for item in kb_access.search_by_function(function_name):
            candidates.append(KBItemCandidate(item=item, score=120, reasons=(f"related_function={function_name}",)))

    for header in headers:
        for item in kb_access.search_by_header(header):
            candidates.append(KBItemCandidate(item=item, score=110, reasons=(f"header={header}",)))

    for keyword in keywords:
        for item in kb_access.search_by_concept(keyword):
            candidates.append(KBItemCandidate(item=item, score=85, reasons=(f"concept={keyword}",)))

    if keywords:
        query_terms = keywords + functions + [header.strip("<>") for header in headers]
        for item in kb_access.search_by_keywords(query_terms, limit=None):
            candidates.append(KBItemCandidate(item=item, score=45, reasons=("text_match",)))

    if not candidates:
        return []

    ranked = _merge_ranked_candidates(candidates)
    boosted = [
        KBItemCandidate(
            item=candidate.item,
            score=candidate.score + _source_type_boost(task.task_type, candidate.item.source_type),
            reasons=candidate.reasons,
        )
        for candidate in ranked
    ]
    boosted = _merge_ranked_candidates(boosted)
    kept = boosted[:max_candidates]
    dropped = boosted[max_candidates:]
    if dropped:
        logger.info(
            "KB stage dropped item candidates beyond cap: %s",
            [
                (candidate.item.item_key, candidate.score, candidate.reason)
                for candidate in dropped
            ],
        )
    return kept


def _format_kb_item(item: KBItemRecord) -> str:
    label = item.label or f"lines {item.start_line}-{item.end_line}"
    return (
        f"Item: {label}\n"
        f"Type: {item.item_type}\n"
        f"Source: {item.source_name} ({item.source_type})\n"
        f"Provenance: {item.provenance_title} [{item.provenance_path}]\n"
        f"Section type: {item.section_type}\n"
        f"Domain: {item.domain}\n"
        f"Knowledge role: {item.knowledge_role}\n"
        f"Topic key: {item.topic_key}\n"
        f"Authority: {item.authority_band} (rank {item.priority_rank})\n"
        f"Overlap role: {item.overlap_role}\n"
        f"Concepts: {item.concepts}\n"
        f"Related functions: {item.related_functions}\n"
        f"Headers: {item.header}\n"
        f"C standard: {item.c_standard}\n"
        f"Content:\n{item.content}"
    )


def _judge_kb_candidates(
    candidates: list[KBItemCandidate],
    task: TaskQuery,
    llm: LLMClient,
) -> list[KBItemCandidate]:
    if not candidates:
        return []

    task_header = f"Task: {task.raw_task}\nIntent: {task.intent_summary}\n\n"

    budget_kept: list[KBItemCandidate] = []
    budget_dropped: list[KBItemCandidate] = []
    for candidate in candidates:
        prompt = task_header + _format_kb_item(candidate.item)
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
            "KB stage dropped over-budget item candidates before judgment: %s",
            [
                (candidate.item.item_key, candidate.score, candidate.reason)
                for candidate in budget_dropped
            ],
        )

    verdict_map, omitted = run_binary_judgment(
        budget_kept,
        system_prompt=KB_BINARY_SYSTEM,
        task_context=task_header,
        llm=llm,
        format_item=lambda candidate: _format_kb_item(candidate.item),
        stage_name="kb_retrieval",
        item_key=lambda candidate: candidate.item_key,
        default_action="irrelevant",
    )
    if omitted:
        logger.info(
            "KB stage default-denied %d/%d item candidates after parse failures: %s",
            len(omitted),
            len(budget_kept),
            sorted(omitted),
        )
    return [candidate for candidate in budget_kept if verdict_map[candidate.item_key]]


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


def _group_selected_items(candidates: list[KBItemCandidate]) -> list[KBSectionSelection]:
    grouped: dict[str, list[KBItemCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.section_key, []).append(candidate)

    selections: list[KBSectionSelection] = []
    for section_key, section_candidates in grouped.items():
        ordered_candidates = sorted(section_candidates, key=lambda candidate: candidate.item.ordering)
        first = ordered_candidates[0]
        selections.append(KBSectionSelection(
            section_id=first.section_id,
            section_key=first.section_key,
            source_name=first.source_name,
            section_path=first.section_path,
            display_path=first.display_path,
            tier=4,
            reason="kb_retrieval: " + "; ".join(
                sorted({reason for candidate in ordered_candidates for reason in candidate.reasons})
            ),
            parent_section_key=None,
            selected_item_ids=[candidate.item.id for candidate in ordered_candidates],
            selected_item_keys=[candidate.item_key for candidate in ordered_candidates],
        ))

    return sorted(selections, key=lambda selection: (selection.tier, selection.display_path, selection.section_key))


@register_stage("kb_retrieval", description=(
    "Finds relevant knowledge-base items using deterministic signals "
    "(domain, related functions, headers, concepts, text search), then performs "
    "per-item binary relevance judgment."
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

        selections = _group_selected_items(included)
        context.kb_selections = _merge_kb_selections(context.kb_selections, selections)
        return context
