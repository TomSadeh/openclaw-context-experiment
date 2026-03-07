"""Read-only access to the shared KB database."""

from __future__ import annotations

import dataclasses
import sqlite3
from typing import Callable, TypeVar

from clean_room_agent.query.models import KBItemRecord, KBManifest, KBSection, RefItem

_T = TypeVar("_T")
_IN_CHUNK_SIZE = 900


def _make_row_converter(dc_type: type[_T]) -> Callable[[sqlite3.Row], _T]:
    field_names = [f.name for f in dataclasses.fields(dc_type)]

    def _convert(row: sqlite3.Row) -> _T:
        return dc_type(**{name: row[name] for name in field_names})

    return _convert


_row_to_manifest = _make_row_converter(KBManifest)
_row_to_ref_item = _make_row_converter(RefItem)
_row_to_kb_item = _make_row_converter(KBItemRecord)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _escape_fts_phrase(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _runtime_ready_item_where(alias: str) -> str:
    return f"{alias}.curation_status = 'curated'"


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
        order_by: str = "src.name, rs.ordering, ri.ordering",
    ) -> list[KBItemRecord]:
        source_language_clause, source_language_params = self._source_language_clause("src")
        rows = self._conn.execute(
            "SELECT ri.id, ri.section_id, ri.item_key, ri.item_type, ri.start_line, ri.end_line, "
            "ri.content, ri.confidence, ri.label, ri.needs_review, ri.curation_status, "
            "ri.curated_by, ri.curated_at, ri.ordering, "
            "rs.section_key, rs.title AS section_title, rs.section_path, rs.section_type, "
            "src.name AS source_name, src.source_type, src.source_language, "
            "rsm.domain, rsm.concepts, rsm.c_standard, rsm.header, rsm.related_functions "
            "FROM ref_items ri "
            "JOIN ref_sections rs ON rs.id = ri.section_id "
            "JOIN ref_sources src ON src.id = rs.source_id "
            "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            f"WHERE {_runtime_ready_item_where('ri')} AND ({where_clause}){source_language_clause} "
            f"ORDER BY {order_by}",
            [*params, *source_language_params],
        ).fetchall()
        return [_row_to_kb_item(row) for row in rows]

    def search_by_domain(self, domain: str) -> list[KBItemRecord]:
        return self._search_items("lower(rsm.domain) = lower(?)", [domain])

    def search_by_function(self, function: str) -> list[KBItemRecord]:
        return self._search_items(
            "instr(',' || lower(coalesce(rsm.related_functions, '')) || ',', ',' || lower(?) || ',') > 0",
            [function],
        )

    def search_by_header(self, header: str) -> list[KBItemRecord]:
        return self._search_items(
            "instr(',' || lower(coalesce(rsm.header, '')) || ',', ',' || lower(?) || ',') > 0",
            [header],
        )

    def search_by_concept(self, concept: str) -> list[KBItemRecord]:
        return self._search_items(
            "instr(',' || lower(coalesce(rsm.concepts, '')) || ',', ',' || lower(?) || ',') > 0",
            [concept],
        )

    def search_by_source_type(self, source_type: str) -> list[KBItemRecord]:
        return self._search_items("lower(src.source_type) = lower(?)", [source_type])

    def search_by_keywords(self, terms: list[str], *, limit: int | None = None) -> list[KBItemRecord]:
        normalized = [term.strip() for term in terms if term.strip()]
        if not normalized:
            return []
        source_language_clause, source_language_params = self._source_language_clause("src")
        query = " OR ".join(_escape_fts_phrase(term) for term in dict.fromkeys(normalized))
        sql = (
            "SELECT ri.id, ri.section_id, ri.item_key, ri.item_type, ri.start_line, ri.end_line, "
            "ri.content, ri.confidence, ri.label, ri.needs_review, ri.curation_status, "
            "ri.curated_by, ri.curated_at, ri.ordering, "
            "rs.section_key, rs.title AS section_title, rs.section_path, rs.section_type, "
            "src.name AS source_name, src.source_type, src.source_language, "
            "rsm.domain, rsm.concepts, rsm.c_standard, rsm.header, rsm.related_functions, "
            "bm25(ref_item_search, 8.0, 1.0, 3.0, 1.5, 1.0, 1.5, 1.5, 1.0, 0.5, 1.0, 2.0, 2.0, 0.5) AS fts_rank "
            "FROM ref_item_search "
            "JOIN ref_items ri ON ri.id = ref_item_search.rowid "
            "JOIN ref_sections rs ON rs.id = ri.section_id "
            "JOIN ref_sources src ON src.id = rs.source_id "
            "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            f"WHERE {_runtime_ready_item_where('ri')} AND ref_item_search MATCH ?{source_language_clause} "
            "ORDER BY fts_rank, src.name, rs.ordering, ri.ordering "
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
    ) -> list[RefItem]:
        if item_ids is None:
            source_language_clause, source_language_params = self._source_language_clause("src")
            rows = self._conn.execute(
                "SELECT ref_items.* FROM ref_items "
                "JOIN ref_sections rs ON rs.id = ref_items.section_id "
                "JOIN ref_sources src ON src.id = rs.source_id "
                f"WHERE ref_items.section_id = ? AND {_runtime_ready_item_where('ref_items')}{source_language_clause} "
                "ORDER BY ref_items.ordering",
                [section_id, *source_language_params],
            ).fetchall()
            return [_row_to_ref_item(row) for row in rows]

        if not item_ids:
            return []

        placeholders = ",".join("?" * len(item_ids))
        source_language_clause, source_language_params = self._source_language_clause("src")
        rows = self._conn.execute(
            "SELECT ref_items.* FROM ref_items "
            "JOIN ref_sections rs ON rs.id = ref_items.section_id "
            "JOIN ref_sources src ON src.id = rs.source_id "
            f"WHERE ref_items.section_id = ? AND {_runtime_ready_item_where('ref_items')} "
            f"AND ref_items.id IN ({placeholders}){source_language_clause}",
            [section_id, *item_ids, *source_language_params],
        ).fetchall()
        rows_by_id = {row["id"]: _row_to_ref_item(row) for row in rows}
        return [rows_by_id[item_id] for item_id in item_ids if item_id in rows_by_id]

    def get_items_by_keys(self, item_keys: list[str]) -> list[RefItem]:
        if not item_keys:
            return []
        placeholders = ",".join("?" * len(item_keys))
        source_language_clause, source_language_params = self._source_language_clause("src")
        rows = self._conn.execute(
            "SELECT ref_items.* FROM ref_items "
            "JOIN ref_sections rs ON rs.id = ref_items.section_id "
            "JOIN ref_sources src ON src.id = rs.source_id "
            f"WHERE {_runtime_ready_item_where('ref_items')} AND ref_items.item_key IN ({placeholders})"
            f"{source_language_clause}",
            [*item_keys, *source_language_params],
        ).fetchall()
        rows_by_key = {row["item_key"]: _row_to_ref_item(row) for row in rows}
        return [rows_by_key[item_key] for item_key in item_keys if item_key in rows_by_key]
