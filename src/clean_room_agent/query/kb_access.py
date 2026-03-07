"""Read-only access to the shared KB database."""

from __future__ import annotations

import dataclasses
import sqlite3
from typing import Callable, TypeVar

from clean_room_agent.query.models import KBManifest, KBSection, RefItem

_T = TypeVar("_T")
_IN_CHUNK_SIZE = 900


def _make_row_converter(dc_type: type[_T]) -> Callable[[sqlite3.Row], _T]:
    field_names = [f.name for f in dataclasses.fields(dc_type)]

    def _convert(row: sqlite3.Row) -> _T:
        return dc_type(**{name: row[name] for name in field_names})

    return _convert


_row_to_manifest = _make_row_converter(KBManifest)
_row_to_ref_item = _make_row_converter(RefItem)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class KBAccess:
    """Read-only query access for the shared KB database."""

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def get_manifest(self) -> KBManifest:
        row = self._conn.execute(
            "SELECT * FROM kb_manifest WHERE id = 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("KB manifest is missing. Run 'cra index-kb' first.")
        return _row_to_manifest(row)

    def _search_sections(
        self,
        where_clause: str,
        params: list,
    ) -> list[KBSection]:
        rows = self._conn.execute(
            "SELECT rs.id, rs.source_id, rs.section_key, rs.title, rs.section_path, "
            "rs.content, rs.content_hash, rs.size_bytes, rs.section_type, "
            "rs.parent_section_id, rs.source_file, rs.start_line, rs.end_line, rs.ordering, "
            "src.name AS source_name, src.source_type, "
            "rsm.domain, rsm.concepts, rsm.c_standard, rsm.header, rsm.related_functions "
            "FROM ref_sections rs "
            "JOIN ref_sources src ON src.id = rs.source_id "
            "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            f"WHERE {where_clause} "
            "ORDER BY src.name, rs.ordering",
            params,
        ).fetchall()
        return [KBSection(**dict(row)) for row in rows]

    def search_by_domain(self, domain: str) -> list[KBSection]:
        return self._search_sections("rsm.domain = ?", [domain])

    def search_by_function(self, function: str) -> list[KBSection]:
        escaped = _escape_like(function)
        return self._search_sections(
            "rsm.related_functions LIKE ? ESCAPE '\\'",
            [f"%{escaped}%"],
        )

    def search_by_header(self, header: str) -> list[KBSection]:
        escaped = _escape_like(header)
        return self._search_sections(
            "rsm.header LIKE ? ESCAPE '\\'",
            [f"%{escaped}%"],
        )

    def search_by_concept(self, concept: str) -> list[KBSection]:
        escaped = _escape_like(concept)
        return self._search_sections(
            "rsm.concepts LIKE ? ESCAPE '\\'",
            [f"%{escaped}%"],
        )

    def search_by_source_type(self, source_type: str) -> list[KBSection]:
        return self._search_sections("src.source_type = ?", [source_type])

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
            rows = self._conn.execute(
                "SELECT rs.id AS section_id, rs.section_key, rs.title, rs.section_type, "
                "rs.content, rs.section_path, rs.parent_section_id, "
                "src.name AS source_name, src.source_type, "
                "rsm.domain, rsm.concepts, rsm.related_functions, rsm.header, rsm.c_standard "
                "FROM ref_sections rs "
                "JOIN ref_sources src ON src.id = rs.source_id "
                "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
                f"WHERE rs.id IN ({placeholders})",
                chunk,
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
            rows = self._conn.execute(
                "SELECT * FROM ref_items WHERE section_id = ? ORDER BY ordering",
                (section_id,),
            ).fetchall()
            return [_row_to_ref_item(row) for row in rows]

        if not item_ids:
            return []

        placeholders = ",".join("?" * len(item_ids))
        rows = self._conn.execute(
            f"SELECT * FROM ref_items WHERE section_id = ? AND id IN ({placeholders})",
            [section_id, *item_ids],
        ).fetchall()
        rows_by_id = {row["id"]: _row_to_ref_item(row) for row in rows}
        return [rows_by_id[item_id] for item_id in item_ids if item_id in rows_by_id]

    def get_items_by_keys(self, item_keys: list[str]) -> list[RefItem]:
        if not item_keys:
            return []
        placeholders = ",".join("?" * len(item_keys))
        rows = self._conn.execute(
            f"SELECT * FROM ref_items WHERE item_key IN ({placeholders})",
            item_keys,
        ).fetchall()
        rows_by_key = {row["item_key"]: _row_to_ref_item(row) for row in rows}
        return [rows_by_key[item_key] for item_key in item_keys if item_key in rows_by_key]
