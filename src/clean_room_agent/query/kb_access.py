"""Read-only access to the shared KB database."""

from __future__ import annotations

import dataclasses
import sqlite3
from typing import Callable, TypeVar

from clean_room_agent.query.models import KBItemRecord, KBManifest, KBSection, KBSourceProfile

_T = TypeVar("_T")
_IN_CHUNK_SIZE = 900
_RUNTIME_ITEM_COLUMNS = (
    "ri.id, ri.section_id, ri.source_id, ri.section_key, ri.item_key, "
    "ri.item_type, ri.start_line, ri.end_line, "
    "ri.content, ri.confidence, ri.label, ri.needs_review, ri.curation_status, "
    "ri.curated_by, ri.curated_at, ri.ordering, ri.domain, ri.knowledge_role, "
    "ri.topic_key, ri.provenance_title, ri.provenance_path, ri.runtime_ready, "
    "{search_alias}.section_type AS section_type, "
    "{search_alias}.source_name AS source_name, "
    "{search_alias}.source_type AS source_type, "
    "{search_alias}.source_language AS source_language, "
    "{search_alias}.concepts AS concepts, "
    "{search_alias}.c_standard AS c_standard, "
    "{search_alias}.header AS header, "
    "{search_alias}.related_functions AS related_functions, "
    "COALESCE(sar.authority_band, sp.default_authority_band) AS authority_band, "
    "COALESCE(sar.priority_rank, sp.default_priority_rank) AS priority_rank, "
    "COALESCE(oci.overlap_role, 'canonical') AS overlap_role, "
    "oc.cluster_key AS cluster_key, "
    "oc.preferred_item_key AS preferred_item_key, "
    "oc.preferred_source_id AS preferred_source_id"
)


def _make_row_converter(dc_type: type[_T]) -> Callable[[sqlite3.Row], _T]:
    field_names = [f.name for f in dataclasses.fields(dc_type)]

    def _convert(row: sqlite3.Row) -> _T:
        return dc_type(**{name: row[name] for name in field_names})

    return _convert


_row_to_manifest = _make_row_converter(KBManifest)
_row_to_kb_item = _make_row_converter(KBItemRecord)
_row_to_kb_source = _make_row_converter(KBSourceProfile)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _escape_fts_phrase(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _runtime_ready_item_where(alias: str) -> str:
    return f"{alias}.curation_status = 'curated' AND {alias}.runtime_ready = 1"


def _runtime_item_policy_where(*, item_alias: str = "ri") -> str:
    return (
        f"{_runtime_ready_item_where(item_alias)} "
        "AND COALESCE(sar.authority_band, sp.default_authority_band) != 'exclude' "
        "AND COALESCE(oc.resolution_status, 'resolved') = 'resolved' "
        "AND COALESCE(oci.overlap_role, 'canonical') NOT IN ('duplicate', 'excluded')"
    )


def _runtime_item_policy_joins(*, item_alias: str = "ri", search_alias: str = "fts") -> str:
    if search_alias == "ref_item_search":
        search_join = f"JOIN ref_item_search ON ref_item_search.rowid = {item_alias}.id "
    else:
        search_join = f"JOIN ref_item_search {search_alias} ON {search_alias}.rowid = {item_alias}.id "
    return (
        search_join +
        f"JOIN kb_source_profiles sp ON sp.source_id = {item_alias}.source_id "
        "LEFT JOIN kb_source_authority_rules sar "
        f"ON sar.id = ("
        f"  SELECT s2.id FROM kb_source_authority_rules s2 "
        f"  WHERE s2.source_id = {item_alias}.source_id "
        f"  AND lower(s2.knowledge_role) = lower({item_alias}.knowledge_role) "
        f"  AND (lower(s2.domain) = lower({item_alias}.domain) OR s2.domain = '*') "
        f"  ORDER BY CASE WHEN s2.domain = '*' THEN 1 ELSE 0 END "
        f"  LIMIT 1"
        f") "
        "LEFT JOIN kb_overlap_cluster_items oci "
        f"ON oci.item_key = {item_alias}.item_key "
        "LEFT JOIN kb_overlap_clusters oc "
        "ON oc.id = oci.cluster_id "
        f"AND oc.topic_key = {item_alias}.topic_key "
        f"AND oc.knowledge_role = {item_alias}.knowledge_role"
    )


class KBAccess:
    """Read-only query access for the shared KB database."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        source_languages: set[str] | None = None,
    ):
        self._conn = conn
        self._source_languages = None if source_languages is None else tuple(
            sorted({language.lower() for language in source_languages})
        )

    def _source_language_clause(self, alias: str) -> tuple[str, list[str]]:
        if self._source_languages is None:
            return "", []
        if not self._source_languages:
            return " AND 0", []
        placeholders = ",".join("?" * len(self._source_languages))
        return (
            f" AND lower({alias}.source_language) IN ({placeholders})",
            list(self._source_languages),
        )

    def get_manifest(self) -> KBManifest:
        row = self._conn.execute(
            "SELECT * FROM kb_manifest WHERE id = 1"
        ).fetchone()
        if row is None:
            raise RuntimeError(
                "KB manifest is missing. Restore a curated kb.sqlite built by the offline KB workflow."
            )
        return _row_to_manifest(row)

    def get_runtime_source_profiles(self) -> dict[int, KBSourceProfile]:
        """Return runtime-visible source profiles keyed by source_id."""
        source_language_clause, source_language_params = self._source_language_clause("src")
        rows = self._conn.execute(
            "SELECT src.id AS source_id, src.name AS source_name, src.source_type, "
            "src.source_language, sp_outer.default_authority_band, "
            "sp_outer.default_priority_rank, sp_outer.usage_mode, sp_outer.notes "
            "FROM ref_sources src "
            "JOIN kb_source_profiles sp_outer ON sp_outer.source_id = src.id "
            f"WHERE EXISTS ("
            "SELECT 1 FROM ref_items ri "
            f"{_runtime_item_policy_joins(item_alias='ri', search_alias='fts')} "
            f"WHERE {_runtime_item_policy_where(item_alias='ri')} AND ri.source_id = src.id"
            f"){source_language_clause} "
            "ORDER BY src.name",
            source_language_params,
        ).fetchall()
        return {
            row["source_id"]: _row_to_kb_source(row)
            for row in rows
        }

    def get_topic_coverage(self) -> dict[str, dict[int, int]]:
        """Return {topic_key: {source_id: item_count}} for runtime-visible items."""
        source_language_clause, source_language_params = self._source_language_clause("fts")
        rows = self._conn.execute(
            "SELECT ri.topic_key, ri.source_id, COUNT(*) AS item_count "
            "FROM ref_items ri "
            f"{_runtime_item_policy_joins(item_alias='ri', search_alias='fts')} "
            f"WHERE {_runtime_item_policy_where(item_alias='ri')} "
            f"AND ri.topic_key != ''{source_language_clause} "
            "GROUP BY ri.topic_key, ri.source_id "
            "ORDER BY ri.topic_key, ri.source_id",
            source_language_params,
        ).fetchall()
        coverage: dict[str, dict[int, int]] = {}
        for row in rows:
            coverage.setdefault(row["topic_key"], {})[row["source_id"]] = row["item_count"]
        return coverage

    def _search_sections(
        self,
        where_clause: str,
        params: list,
    ) -> list[KBSection]:
        source_language_clause, source_language_params = self._source_language_clause("src")
        rows = self._conn.execute(
            "SELECT rs.id, rs.source_id, rs.section_key, rs.title, rs.section_path, "
            "rs.content, rs.content_hash, rs.size_bytes, rs.section_type, "
            "rs.parent_section_id, rs.source_file, rs.start_line, rs.end_line, rs.ordering, "
            "src.name AS source_name, src.source_type, src.source_language, "
            "rsm.domain, rsm.concepts, rsm.c_standard, rsm.header, rsm.related_functions "
            "FROM ref_sections rs "
            "JOIN ref_sources src ON src.id = rs.source_id "
            "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            f"WHERE {where_clause}{source_language_clause} "
            "ORDER BY src.name, rs.ordering",
            [*params, *source_language_params],
        ).fetchall()
        return [KBSection(**dict(row)) for row in rows]

    def _search_items(
        self,
        where_clause: str,
        params: list,
        *,
        order_by: str = (
            "CASE COALESCE(sar.authority_band, sp.default_authority_band) "
            "WHEN 'primary' THEN 0 WHEN 'secondary' THEN 1 "
            "WHEN 'supplementary' THEN 2 ELSE 3 END, "
            "CASE COALESCE(oci.overlap_role, 'canonical') "
            "WHEN 'canonical' THEN 0 WHEN 'complementary' THEN 1 ELSE 2 END, "
            "COALESCE(sar.priority_rank, sp.default_priority_rank), "
            "fts.source_name, ri.provenance_path, ri.ordering, ri.item_key"
        ),
    ) -> list[KBItemRecord]:
        source_language_clause, source_language_params = self._source_language_clause("fts")
        rows = self._conn.execute(
            f"SELECT {_RUNTIME_ITEM_COLUMNS.format(search_alias='fts')} "
            "FROM ref_items ri "
            f"{_runtime_item_policy_joins(item_alias='ri', search_alias='fts')} "
            f"WHERE {_runtime_item_policy_where(item_alias='ri')} "
            f"AND ({where_clause}){source_language_clause} "
            f"ORDER BY {order_by}",
            [*params, *source_language_params],
        ).fetchall()
        return [_row_to_kb_item(row) for row in rows]

    def search_by_domain(self, domain: str) -> list[KBItemRecord]:
        return self._search_items("lower(ri.domain) = lower(?)", [domain])

    def search_by_function(self, function: str) -> list[KBItemRecord]:
        return self._search_items(
            "instr(',' || lower(coalesce(fts.related_functions, '')) || ',', ',' || lower(?) || ',') > 0",
            [function],
        )

    def search_by_header(self, header: str) -> list[KBItemRecord]:
        return self._search_items(
            "instr(',' || lower(coalesce(fts.header, '')) || ',', ',' || lower(?) || ',') > 0",
            [header],
        )

    def search_by_concept(self, concept: str) -> list[KBItemRecord]:
        return self._search_items(
            "instr(',' || lower(coalesce(fts.concepts, '')) || ',', ',' || lower(?) || ',') > 0",
            [concept],
        )

    def search_by_source_type(self, source_type: str) -> list[KBItemRecord]:
        return self._search_items("lower(fts.source_type) = lower(?)", [source_type])

    def get_items_by_topic_keys(
        self,
        topic_keys: list[str],
        *,
        roles: list[str] | None = None,
        source_ids: list[int] | None = None,
    ) -> list[KBItemRecord]:
        """Retrieve runtime-visible items matching topic keys."""
        normalized_topics = [topic_key for topic_key in topic_keys if topic_key]
        if not normalized_topics:
            return []
        unique_topics = list(dict.fromkeys(normalized_topics))
        clauses = [f"ri.topic_key IN ({','.join('?' * len(unique_topics))})"]
        params: list[object] = list(unique_topics)
        if roles is not None:
            normalized_roles = [role for role in roles if role]
            if not normalized_roles:
                return []
            clauses.append(
                f"lower(ri.knowledge_role) IN ({','.join('?' * len(normalized_roles))})"
            )
            params.extend(role.lower() for role in normalized_roles)
        if source_ids is not None:
            normalized_source_ids = list(dict.fromkeys(source_ids))
            if not normalized_source_ids:
                return []
            clauses.append(
                f"ri.source_id IN ({','.join('?' * len(normalized_source_ids))})"
            )
            params.extend(normalized_source_ids)
        return self._search_items(
            " AND ".join(clauses),
            params,
            order_by=(
                "CASE COALESCE(sar.authority_band, sp.default_authority_band) "
                "WHEN 'primary' THEN 0 WHEN 'secondary' THEN 1 "
                "WHEN 'supplementary' THEN 2 ELSE 3 END, "
                "CASE COALESCE(oci.overlap_role, 'canonical') "
                "WHEN 'canonical' THEN 0 WHEN 'complementary' THEN 1 ELSE 2 END, "
                "COALESCE(sar.priority_rank, sp.default_priority_rank), "
                "ri.topic_key, fts.source_name, ri.provenance_path, ri.ordering, ri.item_key"
            ),
        )

    def search_by_keywords(self, terms: list[str], *, limit: int | None = None) -> list[KBItemRecord]:
        normalized = [term.strip() for term in terms if term.strip()]
        if not normalized:
            return []
        source_language_clause, source_language_params = self._source_language_clause("ref_item_search")
        query = " OR ".join(_escape_fts_phrase(term) for term in dict.fromkeys(normalized))
        sql = (
            f"SELECT {_RUNTIME_ITEM_COLUMNS.format(search_alias='ref_item_search')}, "
            "bm25(ref_item_search) AS fts_rank "
            "FROM ref_items ri "
            f"{_runtime_item_policy_joins(item_alias='ri', search_alias='ref_item_search')} "
            f"WHERE {_runtime_item_policy_where(item_alias='ri')} AND ref_item_search MATCH ?{source_language_clause} "
            "ORDER BY fts_rank, "
            "CASE COALESCE(sar.authority_band, sp.default_authority_band) "
            "WHEN 'primary' THEN 0 WHEN 'secondary' THEN 1 "
            "WHEN 'supplementary' THEN 2 ELSE 3 END, "
            "CASE COALESCE(oci.overlap_role, 'canonical') "
            "WHEN 'canonical' THEN 0 WHEN 'complementary' THEN 1 ELSE 2 END, "
            "COALESCE(sar.priority_rank, sp.default_priority_rank), "
            "ref_item_search.source_name, ri.provenance_path, ri.ordering, ri.item_key "
        )
        params: list[object] = [query, *source_language_params]
        if limit is not None:
            sql += "LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [_row_to_kb_item(row) for row in rows]

    def get_section_by_key(self, section_key: str) -> KBSection | None:
        rows = self._search_sections("rs.section_key = ?", [section_key])
        return rows[0] if rows else None

    def get_section_context(self, section_id: int) -> dict:
        batch = self.get_section_context_batch([section_id])
        return batch.get(section_id, {})

    def get_section_context_batch(self, section_ids: list[int]) -> dict[int, dict]:
        if not section_ids:
            return {}
        out: dict[int, dict] = {}
        for i in range(0, len(section_ids), _IN_CHUNK_SIZE):
            chunk = section_ids[i:i + _IN_CHUNK_SIZE]
            placeholders = ",".join("?" * len(chunk))
            source_language_clause, source_language_params = self._source_language_clause("src")
            rows = self._conn.execute(
                "SELECT rs.id AS section_id, rs.section_key, rs.title, rs.section_type, "
                "rs.section_path, rs.parent_section_id, "
                "src.name AS source_name, src.source_type, src.source_language, "
                "rsm.domain, rsm.concepts, rsm.related_functions, rsm.header, rsm.c_standard "
                "FROM ref_sections rs "
                "JOIN ref_sources src ON src.id = rs.source_id "
                "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
                f"WHERE rs.id IN ({placeholders}){source_language_clause}",
                [*chunk, *source_language_params],
            ).fetchall()
            for row in rows:
                out[row["section_id"]] = dict(row)
        return out

    def get_parent_section(self, section_id: int) -> KBSection | None:
        row = self._conn.execute(
            "SELECT prs.id FROM ref_sections rs "
            "JOIN ref_sections prs ON prs.id = rs.parent_section_id "
            "WHERE rs.id = ?",
            (section_id,),
        ).fetchone()
        if row is None:
            return None
        return self.get_section_by_key(
            self._conn.execute(
                "SELECT section_key FROM ref_sections WHERE id = ?",
                (row["id"],),
            ).fetchone()["section_key"]
        )

    def get_items_for_section(
        self,
        section_id: int,
        *,
        item_ids: list[int] | None = None,
    ) -> list[KBItemRecord]:
        if item_ids is None:
            source_language_clause, source_language_params = self._source_language_clause("fts")
            rows = self._conn.execute(
                f"SELECT {_RUNTIME_ITEM_COLUMNS.format(search_alias='fts')} "
                "FROM ref_items ri "
                f"{_runtime_item_policy_joins(item_alias='ri', search_alias='fts')} "
                f"WHERE {_runtime_item_policy_where(item_alias='ri')} "
                f"AND ri.section_id = ?{source_language_clause} "
                "ORDER BY ri.ordering",
                [section_id, *source_language_params],
            ).fetchall()
            return [_row_to_kb_item(row) for row in rows]

        if not item_ids:
            return []

        placeholders = ",".join("?" * len(item_ids))
        source_language_clause, source_language_params = self._source_language_clause("fts")
        rows = self._conn.execute(
            f"SELECT {_RUNTIME_ITEM_COLUMNS.format(search_alias='fts')} "
            "FROM ref_items ri "
            f"{_runtime_item_policy_joins(item_alias='ri', search_alias='fts')} "
            f"WHERE {_runtime_item_policy_where(item_alias='ri')} "
            f"AND ri.section_id = ? AND ri.id IN ({placeholders}){source_language_clause}",
            [section_id, *item_ids, *source_language_params],
        ).fetchall()
        rows_by_id = {row["id"]: _row_to_kb_item(row) for row in rows}
        return [rows_by_id[item_id] for item_id in item_ids if item_id in rows_by_id]

    def get_items_by_keys(self, item_keys: list[str]) -> list[KBItemRecord]:
        if not item_keys:
            return []
        placeholders = ",".join("?" * len(item_keys))
        source_language_clause, source_language_params = self._source_language_clause("fts")
        rows = self._conn.execute(
            f"SELECT {_RUNTIME_ITEM_COLUMNS.format(search_alias='fts')} "
            "FROM ref_items ri "
            f"{_runtime_item_policy_joins(item_alias='ri', search_alias='fts')} "
            f"WHERE {_runtime_item_policy_where(item_alias='ri')} "
            f"AND ri.item_key IN ({placeholders}){source_language_clause}",
            [*item_keys, *source_language_params],
        ).fetchall()
        rows_by_key = {row["item_key"]: _row_to_kb_item(row) for row in rows}
        return [rows_by_key[item_key] for item_key in item_keys if item_key in rows_by_key]
