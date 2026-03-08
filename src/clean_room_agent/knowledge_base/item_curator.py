"""Gemini-powered curation pass for KB items.

Takes the deterministic extraction output and:
  1. Generates short labels for every item
  2. Confirms or reclassifies needs_review items
  3. Merges false-positive code detections back into prose
  4. Flags items it cannot confidently classify
  5. Assigns knowledge_role and topic_key for runtime readiness

The deterministic pass owns segmentation (boundaries are fixed).
Gemini owns labeling, type confirmation, and semantic classification.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from clean_room_agent.knowledge_base.item_extractor import ExtractedItem
from clean_room_agent.knowledge_base.taxonomy import (
    filter_topics_by_language,
    get_valid_knowledge_roles,
    get_valid_topic_keys,
    load_taxonomy,
    taxonomy_hash,
    taxonomy_version,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gemini client — thin wrapper
# ---------------------------------------------------------------------------

_MODEL = "gemini-2.5-flash"

# Deterministic knowledge_role assignment from item_type.
# Code items are unambiguously examples. Prose items need Gemini.
_ITEM_TYPE_TO_ROLE: dict[str, str] = {
    "complete_program": "example",
    "function_definition": "example",
    "code_snippet": "example",
    "declaration": "example",
    "prototype": "api_fact",
}


def _get_client():
    """Get a google-genai client.  Fails fast if no API key."""
    from google import genai  # noqa: PLC0415

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Gemini API key not found.  Set GOOGLE_API_KEY or GEMINI_API_KEY."
        )
    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_system_prompt(
    source_name: str,
    source_type: str,
    knowledge_roles: list[str],
    topic_keys: list[str],
) -> str:
    """Build the system prompt for Gemini curation."""
    roles_list = ", ".join(f'"{r}"' for r in knowledge_roles)
    topics_block = "\n".join(f"  - {t}" for t in topic_keys)

    return f"""\
You are a technical editor curating items from the "{source_name}" reference source (type: {source_type}).

You will receive a section of the source that has been segmented into contiguous, non-overlapping items by a deterministic pass. Each item is either:
- **explanation**: prose text explaining concepts
- **code_snippet**: standalone C code on its own line(s)
- **declaration**: type or variable declaration example
- **function_definition**: complete C function with body
- **complete_program**: full compilable example with main()
- **prototype**: function signature without body

Your tasks:
1. **Label** each item with a short description (5-15 words) of what it contains.
2. **Confirm or reclassify** items marked [REVIEW]. If the item type is wrong, provide the correct type.
3. **Merge detection**: If a [REVIEW] item is actually inline code that belongs to the surrounding prose (not standalone code), set its action to "merge". The engine will merge it into the adjacent explanation item.
4. **Flag** items you cannot confidently classify by setting "flagged": true.
5. **Assign knowledge_role** from the closed set: [{roles_list}].
   - Code items (code_snippet, function_definition, complete_program, declaration) are almost always "example".
   - Prototypes are almost always "api_fact".
   - For explanation items: use "api_fact" if it states factual API behavior, "background" if it explains concepts or context, "safety_rule" if it states a correctness or safety constraint, "implementation_pattern" if it describes a design technique.
6. **Assign topic_key** from the closed vocabulary below. Pick the single most specific matching topic. If no topic matches, set topic_key to null.

VALID TOPIC KEYS:
{topics_block}

CRITICAL RULES:
- You CANNOT change item boundaries. The line ranges are fixed.
- Inline code references within prose (e.g., "the expression x = n++ sets x to 5") are part of the explanation item. Do NOT split them out.
- C comments (/* */ and //) that appear within or immediately before a code block are part of that code block, NOT separate items.
- A line like `printf("hello");` that appears on its own between prose paragraphs IS standalone code — keep it as code_snippet.
- Type description tables like "char character, short integer, long integer" are explanation, not code.
- knowledge_role and topic_key must come from the closed sets above. Any other value is invalid.

Respond with a JSON array. One entry per item, in order:
[
  {{
    "item_index": 0,
    "label": "introduction to getting started with C",
    "action": "keep",
    "revised_type": null,
    "flagged": false,
    "knowledge_role": "background",
    "topic_key": "c.basics.hello_world"
  }},
  {{
    "item_index": 1,
    "label": "hello world program",
    "action": "keep",
    "revised_type": null,
    "flagged": false,
    "knowledge_role": "example",
    "topic_key": "c.basics.hello_world"
  }}
]

Valid actions: "keep" (accept as-is or with revised_type), "merge" (merge into adjacent explanation).
If revised_type is null, the original type is kept.
Respond with ONLY the JSON array, no markdown fencing."""


def _build_curation_prompt(
    section_path: str,
    section_title: str,
    content: str,
    items: list[ExtractedItem],
    *,
    domain: str | None = None,
) -> str:
    """Build the user prompt for Gemini curation."""
    parts = []
    parts.append(f"Section: {section_path} — {section_title}")
    if domain:
        parts.append(f"Domain: {domain}")
    parts.append("")

    # Show full section content with line numbers
    parts.append("=== SECTION CONTENT (with line numbers) ===")
    for i, line in enumerate(content.split("\n")):
        parts.append(f"{i:4d}| {line}")
    parts.append("")

    # Show deterministic segmentation
    parts.append("=== ITEMS (deterministic segmentation) ===")
    for idx, item in enumerate(items):
        review_tag = " [REVIEW]" if item.confidence == "needs_review" else ""
        role_hint = ""
        if item.knowledge_role:
            role_hint = f" [role={item.knowledge_role}]"
        preview = item.content.replace("\n", "\\n")[:120]
        parts.append(
            f"[{idx}] {item.item_type}{review_tag}{role_hint} "
            f"(L{item.start_line}-{item.end_line - 1}): {preview}"
        )
    parts.append("")
    parts.append(
        "Provide labels, confirm/reclassify [REVIEW] items, "
        "assign knowledge_role and topic_key for each item, "
        "and flag anything uncertain."
    )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Deterministic pre-assignment
# ---------------------------------------------------------------------------

def _pre_assign_knowledge_role(item: ExtractedItem) -> str | None:
    """Try to assign knowledge_role deterministically from item_type."""
    return _ITEM_TYPE_TO_ROLE.get(item.item_type)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_curation_response(
    text: str, n_items: int,
) -> list[dict]:
    """Parse Gemini's JSON response into item updates."""
    # Strip markdown fences if present
    text = text.strip()
    if text.startswith("```"):
        first_nl = text.index("\n")
        text = text[first_nl + 1:]
        if text.rstrip().endswith("```"):
            text = text.rstrip()
            text = text[: text.rfind("```")].rstrip()

    updates = json.loads(text)
    if not isinstance(updates, list):
        raise ValueError(f"Expected JSON array, got {type(updates).__name__}")
    if len(updates) != n_items:
        logger.warning(
            "Gemini returned %d updates for %d items — padding/truncating",
            len(updates), n_items,
        )
    return updates


# ---------------------------------------------------------------------------
# Apply curation to items
# ---------------------------------------------------------------------------

def _apply_curation(
    items: list[ExtractedItem],
    updates: list[dict],
    *,
    valid_roles: frozenset[str],
    valid_topics: frozenset[str],
) -> list[ExtractedItem]:
    """Apply Gemini's curation updates to the item list.

    Returns a new list with merges applied and types/labels updated.
    """
    curated: list[ExtractedItem] = []

    # Build a set of items to merge into their neighbors
    merge_indices: set[int] = set()
    for upd in updates:
        idx = upd.get("item_index")
        if idx is not None and upd.get("action") == "merge":
            merge_indices.add(idx)

    for idx, item in enumerate(items):
        if idx in merge_indices:
            # Get the Gemini label for the merged item (for fallback)
            merge_upd = updates[idx] if idx < len(updates) else {}
            merge_label = merge_upd.get("label")

            # Merge this item's content into the previous or next explanation
            if curated and curated[-1].item_type == "explanation":
                # Merge into previous explanation — keep target label, fall back to merge source
                merged_label = curated[-1].label or merge_label
                curated[-1] = ExtractedItem(
                    item_type="explanation",
                    start_line=curated[-1].start_line,
                    end_line=item.end_line,
                    content=curated[-1].content + "\n" + item.content,
                    confidence="gemini",
                    label=merged_label,
                    curation_status="curated",
                    knowledge_role=curated[-1].knowledge_role,
                    topic_key=curated[-1].topic_key,
                )
            else:
                # No previous explanation — keep as explanation
                curated.append(ExtractedItem(
                    item_type="explanation",
                    start_line=item.start_line,
                    end_line=item.end_line,
                    content=item.content,
                    confidence="gemini",
                    label=merge_label or item.label,
                    curation_status="curated",
                    knowledge_role=item.knowledge_role,
                    topic_key=item.topic_key,
                ))
            continue

        # Apply updates from Gemini
        upd = updates[idx] if idx < len(updates) else {}
        new_type = upd.get("revised_type") or item.item_type
        label = upd.get("label") or item.label
        if not label:
            logger.warning(
                "Gemini did not return a label for item %d — using item_type", idx,
            )
            label = f"{new_type} (unlabeled)"
        flagged = upd.get("flagged", False)
        confidence = item.confidence
        if item.confidence == "needs_review" and not flagged:
            confidence = "gemini"  # Gemini confirmed it
        curation_status = "flagged" if flagged else "curated"

        # knowledge_role: prefer deterministic pre-assignment, fall back to Gemini
        knowledge_role = item.knowledge_role
        gemini_role = upd.get("knowledge_role")
        if gemini_role and gemini_role in valid_roles:
            if knowledge_role is None:
                knowledge_role = gemini_role
            # If deterministic already assigned, keep it unless Gemini disagrees
            # on a prose item (where deterministic doesn't assign)

        # topic_key: always from Gemini (no deterministic source for narrative)
        topic_key = item.topic_key
        gemini_topic = upd.get("topic_key")
        if gemini_topic and gemini_topic in valid_topics:
            topic_key = gemini_topic
        elif gemini_topic and gemini_topic not in valid_topics:
            logger.warning(
                "Gemini emitted unknown topic_key %r for item %d — ignoring",
                gemini_topic, idx,
            )

        curated.append(ExtractedItem(
            item_type=new_type,
            start_line=item.start_line,
            end_line=item.end_line,
            content=item.content,
            confidence=confidence,
            label=label,
            curation_status=curation_status,
            knowledge_role=knowledge_role,
            topic_key=topic_key,
        ))

    return curated


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def curate_section(
    section_path: str,
    section_title: str,
    content: str,
    items: list[ExtractedItem],
    *,
    source_name: str = "unknown",
    source_type: str = "book",
    source_language: str = "c",
    domain: str | None = None,
    dry_run: bool = False,
    taxonomy_path=None,
) -> list[ExtractedItem]:
    """Run Gemini curation on a single section's items.

    If dry_run=True, prints the prompt and returns items unchanged.
    """
    taxonomy = load_taxonomy(taxonomy_path)
    valid_roles = get_valid_knowledge_roles(taxonomy)
    valid_topics = get_valid_topic_keys(taxonomy)
    language_topics = filter_topics_by_language(valid_topics, source_language)

    # Deterministic pre-assignment of knowledge_role
    pre_assigned = []
    for item in items:
        role = _pre_assign_knowledge_role(item)
        pre_assigned.append(ExtractedItem(
            item_type=item.item_type,
            start_line=item.start_line,
            end_line=item.end_line,
            content=item.content,
            confidence=item.confidence,
            label=item.label,
            curation_status=item.curation_status,
            knowledge_role=role,
            topic_key=item.topic_key,
        ))

    system_prompt = _build_system_prompt(
        source_name, source_type,
        sorted(valid_roles), language_topics,
    )
    prompt = _build_curation_prompt(
        section_path, section_title, content, pre_assigned,
        domain=domain,
    )

    if dry_run:
        print("=== SYSTEM PROMPT ===")
        print(system_prompt)
        print()
        print("=== USER PROMPT ===")
        print(prompt)
        print()
        print(f"(Would send {len(prompt)} chars to Gemini)")
        return items

    client = _get_client()
    needs_review = [i for i in items if i.confidence == "needs_review"]
    logger.info("Curating %s (%d items, %d review)", section_path, len(items), len(needs_review))

    response = client.models.generate_content(
        model=_MODEL,
        contents=prompt,
        config={
            "system_instruction": system_prompt,
            "temperature": 0.0,
        },
    )

    try:
        updates = _parse_curation_response(response.text, len(pre_assigned))
    except (json.JSONDecodeError, ValueError) as e:
        logger.error(
            "Failed to parse Gemini response for %s: %s\nRaw: %s",
            section_path, e, response.text[:500],
        )
        raise

    return _apply_curation(
        pre_assigned, updates,
        valid_roles=valid_roles,
        valid_topics=valid_topics,
    )


def curate_source(
    source_name: str,
    *,
    source_type: str = "book",
    source_language: str = "c",
    sections: list[tuple[str, str, str]] | None = None,
    dry_run: bool = False,
    save: bool = False,
    repo_path: str | None = None,
    limit: int | None = None,
    delay: float = 1.0,
    taxonomy_path=None,
) -> dict[str, list[ExtractedItem]]:
    """Run curation on sections from a KB source.

    sections: list of (section_path, title, content) tuples.
              If None, reads from the curated DB.
    dry_run: print prompts without calling Gemini.
    save: persist curated items to the DB.
    repo_path: repo root for DB connection (required if save=True).
    limit: max sections to process.
    delay: seconds between API calls (rate limiting).

    Returns dict mapping section_path -> curated items.
    """
    from clean_room_agent.knowledge_base.item_extractor import extract_items

    if sections is None:
        sections = _load_sections_from_db(source_name, repo_path)

    # Load section metadata for domain hints
    domain_map = _load_section_domains(source_name, repo_path)

    results: dict[str, list[ExtractedItem]] = {}
    processed = 0

    for section_path, title, content in sections:
        if limit and processed >= limit:
            break

        items = extract_items(content, section_path=section_path)
        if not items:
            continue

        curated = curate_section(
            section_path, title, content, items,
            source_name=source_name,
            source_type=source_type,
            source_language=source_language,
            domain=domain_map.get(section_path),
            dry_run=dry_run,
            taxonomy_path=taxonomy_path,
        )
        results[section_path] = curated
        processed += 1

        if not dry_run and delay > 0 and processed < len(sections):
            time.sleep(delay)

    if save and not dry_run:
        _save_items_to_db(source_name, results, repo_path, taxonomy_path=taxonomy_path)

    return results


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

# Source type → profile defaults.  Determines authority ordering, not filtering.
_SOURCE_TYPE_PROFILES: dict[str, dict] = {
    "api_reference": {"band": "primary", "rank": 1, "usage": "reference"},
    "coding_standard": {"band": "primary", "rank": 5, "usage": "safety_rules"},
    "book": {"band": "primary", "rank": 10, "usage": "tutorial"},
    "guide": {"band": "secondary", "rank": 20, "usage": "tutorial"},
}


def _save_items_to_db(
    source_name: str,
    results: dict[str, list[ExtractedItem]],
    repo_path: str | None = None,
    *,
    taxonomy_path=None,
) -> None:
    """Persist curated items to the shared KB database."""
    from pathlib import Path

    from clean_room_agent.db.connection import get_connection
    from clean_room_agent.db.kb_queries import (
        delete_ref_items_for_section,
        insert_ref_item,
        refresh_kb_manifest,
        upsert_kb_source_profile,
    )
    from clean_room_agent.knowledge_base.models import make_item_key

    taxonomy = load_taxonomy(taxonomy_path)
    valid_roles = get_valid_knowledge_roles(taxonomy)
    valid_topics = get_valid_topic_keys(taxonomy)

    rp = Path(repo_path) if repo_path else Path(".")
    conn = get_connection("kb", repo_path=rp)

    # Auto-create source profile from source_type
    source_row = conn.execute(
        "SELECT id, source_type FROM ref_sources WHERE name = ?",
        (source_name,),
    ).fetchone()
    if source_row is not None:
        profile = _SOURCE_TYPE_PROFILES.get(source_row["source_type"])
        if profile is None:
            raise ValueError(
                f"No profile mapping for source_type {source_row['source_type']!r}. "
                f"Add it to _SOURCE_TYPE_PROFILES."
            )
        upsert_kb_source_profile(
            conn,
            source_id=source_row["id"],
            default_authority_band=profile["band"],
            default_priority_rank=profile["rank"],
            usage_mode=profile["usage"],
        )

    # Look up section IDs
    section_rows = conn.execute(
        """
        SELECT rs.id, rs.section_path, rs.section_key
        FROM ref_sections rs
        JOIN ref_sources src ON rs.source_id = src.id
        WHERE src.name = ?
        """,
        (source_name,),
    ).fetchall()
    section_rows_by_path = {r["section_path"]: r for r in section_rows}

    total_saved = 0
    total_runtime_ready = 0
    for section_path, items in results.items():
        row = section_rows_by_path.get(section_path)
        if row is None:
            logger.warning("Section %s not found in DB — skipping", section_path)
            continue

        section_id = row["id"]
        section_key = row["section_key"]

        # Clear existing items for this section
        delete_ref_items_for_section(conn, section_id)

        # Insert new items
        for ordering, item in enumerate(items):
            # An item is runtime-ready when it has valid knowledge_role AND topic_key
            is_runtime_ready = (
                item.curation_status == "curated"
                and item.knowledge_role is not None
                and item.knowledge_role in valid_roles
                and item.topic_key is not None
                and item.topic_key in valid_topics
            )

            insert_ref_item(
                conn,
                section_id=section_id,
                item_key=make_item_key(section_key, ordering),
                item_type=item.item_type,
                start_line=item.start_line,
                end_line=item.end_line,
                content=item.content,
                confidence=item.confidence,
                ordering=ordering,
                label=item.label,
                needs_review=item.confidence == "needs_review",
                curation_status=item.curation_status,
                curated_by=_MODEL if item.curation_status in {"curated", "flagged"} else None,
                knowledge_role=item.knowledge_role or "",
                topic_key=item.topic_key or "",
                runtime_ready=is_runtime_ready,
            )
            total_saved += 1
            if is_runtime_ready:
                total_runtime_ready += 1

    refresh_kb_manifest(
        conn,
        extractor_versions={
            "kb_item_extractor": "v1",
            "kb_item_curator": _MODEL,
        },
        topic_taxonomy_version=taxonomy_version(taxonomy),
        topic_taxonomy_hash=taxonomy_hash(taxonomy),
    )
    conn.commit()
    conn.close()
    logger.info(
        "Saved %d items (%d runtime-ready) across %d sections for %s",
        total_saved, total_runtime_ready, len(results), source_name,
    )


def _load_sections_from_db(
    source_name: str,
    repo_path: str | None = None,
) -> list[tuple[str, str, str]]:
    """Load sections from the shared KB database."""
    from pathlib import Path

    from clean_room_agent.db.connection import get_connection

    rp = Path(repo_path) if repo_path else Path(".")
    conn = get_connection("kb", repo_path=rp)
    rows = conn.execute(
        """
        SELECT rs.section_path, rs.title, rs.content
        FROM ref_sections rs
        JOIN ref_sources src ON rs.source_id = src.id
        WHERE src.name = ?
        ORDER BY rs.section_path
        """,
        (source_name,),
    ).fetchall()
    conn.close()
    return [(r["section_path"], r["title"], r["content"]) for r in rows]


def _load_section_domains(
    source_name: str,
    repo_path: str | None = None,
) -> dict[str, str]:
    """Load domain metadata for sections from the KB database."""
    from pathlib import Path

    from clean_room_agent.db.connection import get_connection

    rp = Path(repo_path) if repo_path else Path(".")
    try:
        conn = get_connection("kb", repo_path=rp)
    except Exception:
        return {}
    rows = conn.execute(
        """
        SELECT rs.section_path, rsm.domain
        FROM ref_sections rs
        JOIN ref_sources src ON rs.source_id = src.id
        LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id
        WHERE src.name = ? AND rsm.domain IS NOT NULL
        """,
        (source_name,),
    ).fetchall()
    conn.close()
    return {r["section_path"]: r["domain"] for r in rows}


# ---------------------------------------------------------------------------
# Authority rules
# ---------------------------------------------------------------------------

_AUTHORITY_YAML_PATH = Path(__file__).resolve().parents[3] / "knowledge_base" / "kb_source_authority.yaml"


def load_authority_config(path: Path | None = None) -> dict:
    """Load the authority rules YAML. Returns the parsed dict."""
    import yaml  # noqa: PLC0415

    p = path or _AUTHORITY_YAML_PATH
    if not p.exists():
        raise FileNotFoundError(f"Authority config not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Authority config must be a YAML mapping, got {type(data).__name__}")
    if "rules" not in data:
        raise ValueError("Authority config missing required 'rules' key")
    return data


def apply_authority_rules(
    repo_path: str | None = None,
    *,
    authority_path: Path | None = None,
    sources: list[str] | None = None,
) -> dict[str, int]:
    """Load authority YAML and apply rules to the KB database.

    Returns dict mapping source_name → number of rules applied.
    """
    from pathlib import Path as _Path

    from clean_room_agent.db.connection import get_connection
    from clean_room_agent.db.kb_queries import upsert_kb_source_authority_rule

    config = load_authority_config(authority_path)
    rules_by_source = config["rules"]

    rp = _Path(repo_path) if repo_path else _Path(".")
    conn = get_connection("kb", repo_path=rp)

    # Get source IDs
    source_rows = conn.execute("SELECT id, name FROM ref_sources").fetchall()
    source_id_map = {r["name"]: r["id"] for r in source_rows}

    result: dict[str, int] = {}
    for source_name, rules in rules_by_source.items():
        if sources is not None and source_name not in sources:
            continue
        source_id = source_id_map.get(source_name)
        if source_id is None:
            logger.info("Source %s not in DB — skipping authority rules", source_name)
            continue

        count = 0
        for rule in rules:
            upsert_kb_source_authority_rule(
                conn,
                source_id=source_id,
                domain=rule["domain"],
                knowledge_role=rule["role"],
                authority_band=rule["band"],
                priority_rank=rule["rank"],
            )
            count += 1
        result[source_name] = count

    conn.commit()
    conn.close()
    logger.info("Applied authority rules: %s", result)
    return result
