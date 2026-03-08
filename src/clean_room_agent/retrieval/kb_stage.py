"""Knowledge-base retrieval stage: hierarchical topic selection plus per-item judgment."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from clean_room_agent.knowledge_base.authority import get_source_descriptions, load_authority_config
from clean_room_agent.knowledge_base.metadata import _STDLIB_FUNCTIONS
from clean_room_agent.knowledge_base.taxonomy import get_category_hierarchy, load_taxonomy
from clean_room_agent.llm.client import LLMClient
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.query.kb_access import KBAccess
from clean_room_agent.query.models import KBItemRecord, KBSourceProfile
from clean_room_agent.retrieval.batch_judgment import run_binary_judgment
from clean_room_agent.retrieval.dataclasses import TaskQuery
from clean_room_agent.retrieval.prompts import (
    KB_BINARY_SYSTEM,
    KB_CATEGORY_BINARY_SYSTEM,
    KB_SOURCE_BINARY_SYSTEM,
    KB_TOPIC_BINARY_SYSTEM,
)
from clean_room_agent.retrieval.stage import (
    KBSectionSelection,
    StageContext,
    register_stage,
    resolve_retrieval_param,
)
from clean_room_agent.token_estimation import validate_prompt_budget

logger = logging.getLogger(__name__)

MAX_KB_CANDIDATES = 30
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
class KBSourceCandidate:
    profile: KBSourceProfile
    description: str

    @property
    def source_id(self) -> int:
        return self.profile.source_id


@dataclass(frozen=True)
class KBTopicCategory:
    language: str
    name: str
    topic_keys: tuple[str, ...]

    @property
    def cache_key(self) -> str:
        return f"{self.language}:{self.name}"


@dataclass(frozen=True)
class KBTopicCandidate:
    topic_key: str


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


def invalidate_kb_topic_cache(context: StageContext) -> None:
    """Clear cached KB topic selection, forcing recomputation."""
    context.kb_selected_source_ids = None
    context.kb_selected_categories = None
    context.kb_selected_topic_keys = None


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


def _csv_contains(field: str | None, value: str) -> bool:
    if not field:
        return False
    normalized_value = value.strip().lower()
    return normalized_value in {
        part.strip().lower()
        for part in field.split(",")
        if part.strip()
    }


def _normalized_item_text(item: KBItemRecord) -> tuple[str, set[str]]:
    text_parts = [
        item.label or "",
        item.content,
        item.provenance_title,
        item.topic_key,
        item.concepts or "",
        item.related_functions or "",
        item.header or "",
    ]
    text = "\n".join(text_parts).lower()
    return text, set(_TOKEN_RE.findall(text))


def _item_matches_query_terms(item: KBItemRecord, terms: list[str]) -> bool:
    text, tokens = _normalized_item_text(item)
    return any(_task_contains_keyword(text, tokens, term) for term in terms)


def _topic_has_coverage(coverage: dict[str, dict[int, int]], topic_key: str, source_ids: list[int]) -> bool:
    topic_coverage = coverage.get(topic_key, {})
    return any(topic_coverage.get(source_id, 0) > 0 for source_id in source_ids)


def _format_source_candidate(candidate: KBSourceCandidate) -> str:
    profile = candidate.profile
    return (
        f"Source: {profile.source_name}\n"
        f"Type: {profile.source_type}\n"
        f"Language: {profile.source_language}\n"
        f"Usage mode: {profile.usage_mode}\n"
        f"Default authority: {profile.default_authority_band} (rank {profile.default_priority_rank})\n"
        f"Description: {candidate.description}"
    )


def _format_category_candidate(candidate: KBTopicCategory) -> str:
    topic_names = ", ".join(topic_key.split(".")[-1] for topic_key in candidate.topic_keys)
    return (
        f"Language: {candidate.language}\n"
        f"Category: {candidate.name}\n"
        f"Subtopics: {topic_names}"
    )


def _format_topic_candidate(candidate: KBTopicCandidate) -> str:
    return f"Topic: {candidate.topic_key}"


def _select_relevant_sources(
    task: TaskQuery,
    source_descriptions: dict[str, str],
    source_profiles: dict[int, KBSourceProfile],
    llm: LLMClient,
) -> list[int]:
    if not source_profiles:
        return []
    if len(source_profiles) <= 1:
        return sorted(source_profiles)

    candidates: list[KBSourceCandidate] = []
    for profile in sorted(source_profiles.values(), key=lambda item: item.source_name):
        description = source_descriptions.get(profile.source_name)
        if description is None:
            raise RuntimeError(
                f"KB authority config is missing a description for runtime-visible source {profile.source_name!r}."
            )
        candidates.append(KBSourceCandidate(profile=profile, description=description))

    task_header = f"Task: {task.raw_task}\nIntent: {task.intent_summary}\n\n"
    verdict_map, omitted = run_binary_judgment(
        candidates,
        system_prompt=KB_SOURCE_BINARY_SYSTEM,
        task_context=task_header,
        llm=llm,
        format_item=_format_source_candidate,
        stage_name="kb_source_selection",
        item_key=lambda candidate: candidate.source_id,
        default_action="irrelevant",
        sub_stage="kb_source_selection",
    )
    if omitted:
        logger.info(
            "KB source selection default-denied %d/%d sources after parse failures: %s",
            len(omitted),
            len(candidates),
            sorted(omitted),
        )
    return [candidate.source_id for candidate in candidates if verdict_map[candidate.source_id]]


def _build_category_candidates(
    taxonomy: dict,
    source_profiles: dict[int, KBSourceProfile],
    coverage: dict[str, dict[int, int]],
) -> list[KBTopicCategory]:
    coverage_languages = {topic_key.split(".", 1)[0] for topic_key in coverage}
    source_languages = {profile.source_language.lower() for profile in source_profiles.values()}
    active_languages = sorted(source_languages | coverage_languages)

    candidates: list[KBTopicCategory] = []
    for language in active_languages:
        hierarchy = get_category_hierarchy(taxonomy, language)
        if not hierarchy:
            if language in coverage_languages:
                raise RuntimeError(
                    f"Topic taxonomy has no category hierarchy for runtime-visible language {language!r}."
                )
            continue
        for category_name, topic_keys in sorted(hierarchy.items()):
            candidates.append(
                KBTopicCategory(
                    language=language,
                    name=category_name,
                    topic_keys=tuple(topic_keys),
                )
            )
    return candidates


def _select_relevant_categories(
    task: TaskQuery,
    category_candidates: list[KBTopicCategory],
    coverage: dict[str, dict[int, int]],
    surviving_source_ids: list[int],
    llm: LLMClient,
) -> list[KBTopicCategory]:
    gated = [
        candidate
        for candidate in category_candidates
        if any(_topic_has_coverage(coverage, topic_key, surviving_source_ids) for topic_key in candidate.topic_keys)
    ]
    if not gated:
        return []

    task_header = f"Task: {task.raw_task}\nIntent: {task.intent_summary}\n\n"
    verdict_map, omitted = run_binary_judgment(
        gated,
        system_prompt=KB_CATEGORY_BINARY_SYSTEM,
        task_context=task_header,
        llm=llm,
        format_item=_format_category_candidate,
        stage_name="kb_category_selection",
        item_key=lambda candidate: candidate.cache_key,
        default_action="irrelevant",
        sub_stage="kb_category_selection",
    )
    if omitted:
        logger.info(
            "KB category selection default-denied %d/%d categories after parse failures: %s",
            len(omitted),
            len(gated),
            sorted(omitted),
        )
    return [candidate for candidate in gated if verdict_map[candidate.cache_key]]


def _select_relevant_subtopics(
    task: TaskQuery,
    surviving_categories: list[KBTopicCategory],
    coverage: dict[str, dict[int, int]],
    surviving_source_ids: list[int],
    llm: LLMClient,
) -> list[str]:
    gated = [
        KBTopicCandidate(topic_key=topic_key)
        for category in surviving_categories
        for topic_key in category.topic_keys
        if _topic_has_coverage(coverage, topic_key, surviving_source_ids)
    ]
    if not gated:
        return []

    task_header = f"Task: {task.raw_task}\nIntent: {task.intent_summary}\n\n"
    verdict_map, omitted = run_binary_judgment(
        gated,
        system_prompt=KB_TOPIC_BINARY_SYSTEM,
        task_context=task_header,
        llm=llm,
        format_item=_format_topic_candidate,
        stage_name="kb_topic_selection",
        item_key=lambda candidate: candidate.topic_key,
        default_action="irrelevant",
        sub_stage="kb_topic_selection",
    )
    if omitted:
        logger.info(
            "KB topic selection default-denied %d/%d topics after parse failures: %s",
            len(omitted),
            len(gated),
            sorted(omitted),
        )
    return [candidate.topic_key for candidate in gated if verdict_map[candidate.topic_key]]


def _materialize_topic_items(
    context: StageContext,
    kb_access: KBAccess,
    *,
    roles: list[str] | None = None,
) -> list[KBItemRecord]:
    topic_keys = context.kb_selected_topic_keys
    if topic_keys is None:
        raise RuntimeError("KB topic materialization requires cached topic keys.")
    if not topic_keys:
        return []
    source_ids = context.kb_selected_source_ids
    if source_ids is None:
        raise RuntimeError("KB topic materialization requires cached source ids.")
    return kb_access.get_items_by_topic_keys(topic_keys, roles=roles, source_ids=source_ids)


def _find_kb_candidates(
    task: TaskQuery,
    topic_items: list[KBItemRecord],
    *,
    max_candidates: int,
    max_functions: int,
    max_headers: int,
    max_keywords: int,
) -> list[KBItemCandidate]:
    if not topic_items:
        return []

    functions = _extract_function_signals(task, max_functions=max_functions)
    headers = _extract_header_signals(task, max_headers=max_headers)
    keywords = _extract_keyword_signals(task, max_keywords=max_keywords)
    query_terms = keywords + functions + [header.strip("<>") for header in headers]

    candidates: list[KBItemCandidate] = []
    for item in topic_items:
        candidates.append(
            KBItemCandidate(item=item, score=80, reasons=(f"topic={item.topic_key}",))
        )
        for function_name in functions:
            if _csv_contains(item.related_functions, function_name):
                candidates.append(
                    KBItemCandidate(
                        item=item,
                        score=120,
                        reasons=(f"related_function={function_name}",),
                    )
                )
        for header in headers:
            if _csv_contains(item.header, header):
                candidates.append(
                    KBItemCandidate(item=item, score=110, reasons=(f"header={header}",))
                )
        for keyword in keywords:
            if _csv_contains(item.concepts, keyword):
                candidates.append(
                    KBItemCandidate(item=item, score=85, reasons=(f"concept={keyword}",))
                )
        if query_terms and _item_matches_query_terms(item, query_terms):
            candidates.append(
                KBItemCandidate(item=item, score=45, reasons=("text_match",))
            )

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


def _group_selected_items(candidates: list[KBItemCandidate]) -> list[KBSectionSelection]:
    grouped: dict[str, list[KBItemCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.section_key, []).append(candidate)

    selections: list[KBSectionSelection] = []
    for section_key, section_candidates in grouped.items():
        ordered_candidates = sorted(section_candidates, key=lambda candidate: candidate.item.ordering)
        first = ordered_candidates[0]
        selections.append(
            KBSectionSelection(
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
            )
        )

    return sorted(
        selections,
        key=lambda selection: (selection.tier, selection.display_path, selection.section_key),
    )


@register_stage(
    "kb_retrieval",
    description=(
        "Find relevant knowledge-base topics through hierarchical source/category/topic "
        "selection, then judge curated items within the surviving topic pool."
    ),
)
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
        if context.kb_build_id and context.kb_build_id != manifest.kb_build_id:
            logger.info(
                "KB build changed within task (%s -> %s); invalidating cached topic selection.",
                context.kb_build_id,
                manifest.kb_build_id,
            )
            invalidate_kb_topic_cache(context)
            context.kb_selections = []
        context.kb_build_id = manifest.kb_build_id

        source_profiles = kb_access.get_runtime_source_profiles()
        if not source_profiles:
            invalidate_kb_topic_cache(context)
            context.kb_selections = []
            return context

        if context.kb_selected_topic_keys is None:
            taxonomy = load_taxonomy()
            coverage = kb_access.get_topic_coverage()
            authority_config = load_authority_config()
            source_descriptions = get_source_descriptions(authority_config)

            selected_source_ids = _select_relevant_sources(
                task,
                source_descriptions,
                source_profiles,
                llm,
            )
            context.kb_selected_source_ids = selected_source_ids
            if not selected_source_ids:
                context.kb_selected_categories = []
                context.kb_selected_topic_keys = []
                context.kb_selections = []
                return context

            category_candidates = _build_category_candidates(taxonomy, source_profiles, coverage)
            selected_categories = _select_relevant_categories(
                task,
                category_candidates,
                coverage,
                selected_source_ids,
                llm,
            )
            context.kb_selected_categories = [candidate.cache_key for candidate in selected_categories]
            if not selected_categories:
                context.kb_selected_topic_keys = []
                context.kb_selections = []
                return context

            context.kb_selected_topic_keys = _select_relevant_subtopics(
                task,
                selected_categories,
                coverage,
                selected_source_ids,
                llm,
            )
            if not context.kb_selected_topic_keys:
                context.kb_selections = []
                return context

        topic_items = _materialize_topic_items(context, kb_access)
        if not topic_items:
            context.kb_selections = []
            return context

        retrieval_params = context.retrieval_params
        candidates = _find_kb_candidates(
            task,
            topic_items,
            max_candidates=int(resolve_retrieval_param(retrieval_params, "max_kb_candidates")),
            max_functions=int(resolve_retrieval_param(retrieval_params, "max_kb_functions")),
            max_headers=int(resolve_retrieval_param(retrieval_params, "max_kb_headers")),
            max_keywords=int(resolve_retrieval_param(retrieval_params, "max_kb_keywords")),
        )
        if not candidates:
            context.kb_selections = []
            return context

        included = _judge_kb_candidates(candidates, task, llm)
        if not included:
            context.kb_selections = []
            return context

        context.kb_selections = _group_selected_items(included)
        return context
