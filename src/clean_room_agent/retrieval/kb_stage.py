"""Knowledge-base retrieval stage: multi-signal KB search + binary judgment."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from clean_room_agent.knowledge_base.metadata import _DOMAIN_KEYWORDS, _STDLIB_FUNCTIONS
from clean_room_agent.llm.client import LLMClient
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.retrieval.batch_judgment import run_binary_judgment
from clean_room_agent.retrieval.dataclasses import ScopedFile, TaskQuery
from clean_room_agent.retrieval.stage import StageContext, register_stage, resolve_retrieval_param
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
    file_id: int
    path: str
    language: str
    score: int
    reason: str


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
    best: dict[int, KBCandidate] = {}
    for c in candidates:
        prev = best.get(c.file_id)
        if prev is None or c.score > prev.score:
            best[c.file_id] = c
    return sorted(best.values(), key=lambda c: (-c.score, c.file_id))


def _extract_domain_signals(task: TaskQuery, *, max_domains: int) -> list[str]:
    text = f"{task.raw_task} {' '.join(task.keywords)}".lower()
    scored: list[tuple[str, int]] = []
    for domain, kws in _DOMAIN_KEYWORDS.items():
        score = sum(1 for kw in kws if kw.lower() in text)
        if score > 0:
            scored.append((domain, score))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [d for d, _ in scored[:max_domains]]


def _extract_function_signals(task: TaskQuery, *, max_functions: int) -> list[str]:
    text = task.raw_task.lower()
    called = {m.group(1).lower() for m in _FUNC_CALL_RE.finditer(text)}
    words = {w.group(0).lower() for w in _WORD_RE.finditer(text)}
    funcs = sorted((called | words) & _STDLIB_FUNCTIONS)
    return funcs[:max_functions]


def _extract_header_signals(task: TaskQuery, *, max_headers: int) -> list[str]:
    headers = sorted({f"<{m.group(1)}>" for m in _HEADER_RE.finditer(task.raw_task)})
    return headers[:max_headers]


def _extract_keyword_signals(task: TaskQuery, *, max_keywords: int) -> list[str]:
    return sorted(task.keywords, key=len, reverse=True)[:max_keywords]


def _find_kb_candidates(
    task: TaskQuery,
    kb: KnowledgeBase,
    repo_id: int,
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
        for f in kb.search_kb_sections_by_domain(repo_id, domain):
            candidates.append(KBCandidate(f.id, f.path, f.language, 80, f"domain={domain}"))

    for fn in functions:
        for f in kb.search_kb_sections_by_related_function(repo_id, fn):
            candidates.append(KBCandidate(f.id, f.path, f.language, 75, f"related_function={fn}"))

    for hdr in headers:
        for f in kb.search_kb_sections_by_header(repo_id, hdr):
            candidates.append(KBCandidate(f.id, f.path, f.language, 70, f"header={hdr}"))

    for kw in keywords:
        for f in kb.search_kb_sections_by_concept(repo_id, kw):
            candidates.append(KBCandidate(f.id, f.path, f.language, 50, f"concept={kw}"))

    if not candidates:
        return []

    ranked = _dedup_ranked(candidates)

    # Apply source-type weighting after metadata hydration.
    ctx = kb.get_kb_section_context_batch([c.file_id for c in ranked])
    boosted: list[KBCandidate] = []
    for c in ranked:
        source_type = ctx.get(c.file_id, {}).get("source_type")
        boosted.append(KBCandidate(
            c.file_id, c.path, c.language,
            c.score + _source_type_boost(task.task_type, source_type),
            c.reason,
        ))
    boosted = _dedup_ranked(boosted)
    kept = boosted[:max_candidates]
    dropped = boosted[max_candidates:]
    if dropped:
        logger.info(
            "KB stage dropped candidates beyond cap: %s",
            [(c.path, c.score, c.reason) for c in dropped],
        )
    return kept


def _judge_kb_candidates(
    candidates: list[KBCandidate],
    task: TaskQuery,
    llm: LLMClient,
    kb: KnowledgeBase,
) -> tuple[list[KBCandidate], list[KBCandidate]]:
    if not candidates:
        return [], []
    details = kb.get_kb_section_context_batch([c.file_id for c in candidates])

    def _format(c: KBCandidate) -> str:
        d = details[c.file_id]
        return (
            f"Section: {d['title']}\n"
            f"Source: {d['source_name']} ({d['source_type']})\n"
            f"Section type: {d['section_type']}\n"
            f"Domain: {d['domain']}\n"
            f"Concepts: {d['concepts']}\n"
            f"Related functions: {d['related_functions']}\n"
            f"Headers: {d['header']}\n"
            f"C standard: {d['c_standard']}"
        )

    task_header = f"Task: {task.raw_task}\nIntent: {task.intent_summary}\n\n"

    budget_kept: list[KBCandidate] = []
    budget_dropped: list[KBCandidate] = []
    for c in candidates:
        prompt = task_header + _format(c)
        try:
            validate_prompt_budget(
                prompt, KB_BINARY_SYSTEM,
                llm.config.context_window, llm.config.max_tokens,
                "kb_retrieval_binary",
            )
            budget_kept.append(c)
        except ValueError:
            budget_dropped.append(c)
    if budget_dropped:
        logger.info(
            "KB stage dropped over-budget candidates before judgment: %s",
            [(c.path, c.score, c.reason) for c in budget_dropped],
        )

    verdict_map, omitted = run_binary_judgment(
        budget_kept,
        system_prompt=KB_BINARY_SYSTEM,
        task_context=task_header,
        llm=llm,
        format_item=_format,
        stage_name="kb_retrieval",
        item_key=lambda c: c.file_id,
        default_action="irrelevant",
    )
    included = [c for c in budget_kept if verdict_map[c.file_id]]
    return included, budget_dropped


def _merge_scoped_files(existing: list[ScopedFile], additions: list[ScopedFile]) -> list[ScopedFile]:
    merged: dict[int, ScopedFile] = {sf.file_id: sf for sf in existing}
    for sf in additions:
        prev = merged.get(sf.file_id)
        if prev is None or sf.tier < prev.tier:
            merged[sf.file_id] = sf
    # Stable deterministic ordering for auditability.
    return sorted(merged.values(), key=lambda s: (s.tier, s.path, s.file_id))


def _require_logged_client(llm, caller: str) -> None:
    """Enforce LoggedLLMClient at runtime so LLM I/O logging cannot be forgotten."""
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

    return [idx for idx in range(item_count) if idx in seen]


def _select_kb_items(
    candidates: list[KBCandidate],
    task: TaskQuery,
    llm: LLMClient,
    kb: KnowledgeBase,
) -> tuple[list[KBCandidate], dict[int, list[int]]]:
    if not candidates:
        return [], {}

    _require_logged_client(llm, "_select_kb_items")

    selected_candidates: list[KBCandidate] = []
    selected_items: dict[int, list[int]] = {}
    section_context = kb.get_kb_section_context_batch([candidate.file_id for candidate in candidates])

    for candidate in candidates:
        section = section_context.get(candidate.file_id)
        if section is None:
            raise RuntimeError(
                f"KB candidate {candidate.path!r} is missing section context in curated DB."
            )

        items = kb.get_ref_items_for_file(candidate.file_id)
        if not items:
            logger.info(
                "KB item selection excluded uncurated section: %s",
                candidate.path,
            )
            continue

        item_lines = [
            f"  [{idx}] {item.item_type}: {_item_label(item)}"
            for idx, item in enumerate(items)
        ]
        prompt = (
            f"Task: {task.raw_task}\n"
            f"Intent: {task.intent_summary}\n\n"
            f"Section: {section['title']}\n"
            f"Source: {section['source_name']} ({section['source_type']})\n"
            f"Section type: {section['section_type']}\n"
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
                candidate.path,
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
            section_path=candidate.path,
        )
        if not selected_indices:
            logger.info(
                "KB item selection excluded section with no valid items: %s",
                candidate.path,
            )
            continue

        selected_candidates.append(candidate)
        selected_items[candidate.file_id] = [items[idx].id for idx in selected_indices]

    return selected_candidates, selected_items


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
        task: TaskQuery,
        llm: LLMClient,
    ) -> StageContext:
        rp = context.retrieval_params
        candidates = _find_kb_candidates(
            task, kb, context.repo_id,
            max_candidates=int(resolve_retrieval_param(rp, "max_kb_candidates")),
            max_domains=int(resolve_retrieval_param(rp, "max_kb_domains")),
            max_functions=int(resolve_retrieval_param(rp, "max_kb_functions")),
            max_headers=int(resolve_retrieval_param(rp, "max_kb_headers")),
            max_keywords=int(resolve_retrieval_param(rp, "max_kb_keywords")),
        )
        if not candidates:
            return context

        included, _budget_dropped = _judge_kb_candidates(candidates, task, llm, kb)
        if not included:
            return context

        candidate_by_id: dict[int, KBCandidate] = {c.file_id: c for c in included}
        additions: list[ScopedFile] = []
        for c in included:
            additions.append(ScopedFile(
                file_id=c.file_id,
                path=c.path,
                language=c.language,
                tier=4,
                relevance="relevant",
                reason=f"kb_retrieval: {c.reason}",
            ))

        # Parent coherence: include parent sections as supporting context.
        for c in included:
            parent_id = kb.get_kb_parent_file_id(c.file_id)
            if parent_id is None or parent_id in candidate_by_id:
                continue
            parent_file = kb.get_file_by_id(parent_id)
            if parent_file is None:
                continue
            logger.info(
                "KB stage auto-included parent section: child=%s parent=%s",
                c.path, parent_file.path,
            )
            additions.append(ScopedFile(
                file_id=parent_file.id,
                path=parent_file.path,
                language=parent_file.language,
                tier=4,
                relevance="relevant",
                reason=f"kb_retrieval: parent of {c.path}",
            ))
            candidate_by_id[parent_file.id] = KBCandidate(
                file_id=parent_file.id,
                path=parent_file.path,
                language=parent_file.language,
                score=0,
                reason=f"parent of {c.path}",
            )

        selected_candidates, selected_kb_items = _select_kb_items(
            list(candidate_by_id.values()),
            task,
            llm,
            kb,
        )
        if not selected_candidates:
            return context

        selected_ids = {candidate.file_id for candidate in selected_candidates}
        additions = [scoped_file for scoped_file in additions if scoped_file.file_id in selected_ids]

        context.scoped_files = _merge_scoped_files(context.scoped_files, additions)
        context.included_file_ids |= selected_ids
        context.selected_kb_items.update(selected_kb_items)
        return context
