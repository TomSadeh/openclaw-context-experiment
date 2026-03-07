"""KnowledgeBase query API — reads exclusively from the curated DB."""

import dataclasses
import sqlite3
from typing import Callable, TypeVar

from clean_room_agent.query.models import (
    AdapterInfo,
    Comment,
    Dependency,
    Docstring,
    File,
    FileContext,
    FileMetadata,
    RefItem,
    RepoOverview,
    Symbol,
)


_T = TypeVar("_T")


def _make_row_converter(dc_type: type[_T]) -> Callable[[sqlite3.Row], _T]:
    """Create a row-to-dataclass converter using field introspection."""
    field_names = [f.name for f in dataclasses.fields(dc_type)]
    def _convert(row: sqlite3.Row) -> _T:
        return dc_type(**{name: row[name] for name in field_names})
    return _convert


_row_to_file = _make_row_converter(File)
_row_to_symbol = _make_row_converter(Symbol)
_row_to_docstring = _make_row_converter(Docstring)
_row_to_dep = _make_row_converter(Dependency)
_row_to_file_metadata = _make_row_converter(FileMetadata)
_row_to_ref_item = _make_row_converter(RefItem)
_row_to_adapter_info = _make_row_converter(AdapterInfo)

# Conservative chunk size for SQLite IN-clause variables.
# Keeps us below the common SQLITE_MAX_VARIABLE_NUMBER default (999).
_IN_CHUNK_SIZE = 900


class KnowledgeBase:
    """Query API for the curated knowledge base."""

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    # --- File queries ---

    def get_files(
        self, repo_id: int, language: str | None = None, include_kb: bool = False,
    ) -> list[File]:
        """Get indexed files for a repo.

        By default excludes knowledge_base bridge files — those enter the
        pipeline only through the KB retrieval stage, not file enumeration.
        Pass include_kb=True to include them (e.g. for KB-specific queries).
        """
        source_filter = "" if include_kb else "AND file_source != 'knowledge_base'"
        if language:
            rows = self._conn.execute(
                f"SELECT * FROM files WHERE repo_id = ? AND language = ? {source_filter}",
                (repo_id, language),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT * FROM files WHERE repo_id = ? {source_filter}",
                (repo_id,),
            ).fetchall()
        return [_row_to_file(r) for r in rows]

    def get_file_by_id(self, file_id: int) -> File | None:
        row = self._conn.execute(
            "SELECT * FROM files WHERE id = ?", (file_id,)
        ).fetchone()
        return _row_to_file(row) if row else None

    def get_file_by_path(self, repo_id: int, path: str) -> File | None:
        row = self._conn.execute(
            "SELECT * FROM files WHERE repo_id = ? AND path = ?",
            (repo_id, path),
        ).fetchone()
        return _row_to_file(row) if row else None

    def search_files_by_metadata(
        self,
        repo_id: int,
        domain: str | None = None,
        module: str | None = None,
        concepts: str | None = None,
    ) -> list[File]:
        """Search files by enrichment metadata. Returns empty if unpopulated."""
        if domain is None and module is None and concepts is None:
            raise ValueError(
                "search_files_by_metadata requires at least one filter (domain, module, or concepts)"
            )
        conditions = ["f.repo_id = ?"]
        params: list = [repo_id]

        if domain:
            conditions.append("m.domain = ?")
            params.append(domain)
        if module:
            conditions.append("m.module = ?")
            params.append(module)
        if concepts:
            escaped = concepts.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            conditions.append("m.concepts LIKE ? ESCAPE '\\'")
            params.append(f"%{escaped}%")

        query = (
            "SELECT f.* FROM files f "
            "JOIN file_metadata m ON f.id = m.file_id "
            f"WHERE {' AND '.join(conditions)}"
        )
        rows = self._conn.execute(query, params).fetchall()
        return [_row_to_file(r) for r in rows]

    def get_library_files(self, repo_id: int) -> list[File]:
        """Get all files with file_source='library' for a repo."""
        rows = self._conn.execute(
            "SELECT * FROM files WHERE repo_id = ? AND file_source = 'library'",
            (repo_id,),
        ).fetchall()
        return [_row_to_file(r) for r in rows]

    def get_file_metadata(self, file_id: int) -> FileMetadata | None:
        """Get enrichment metadata for a single file."""
        row = self._conn.execute(
            "SELECT * FROM file_metadata WHERE file_id = ?", (file_id,)
        ).fetchone()
        return _row_to_file_metadata(row) if row else None

    def get_file_metadata_batch(self, file_ids: list[int]) -> dict[int, FileMetadata]:
        """Get enrichment metadata for multiple files. Returns {file_id: FileMetadata}."""
        if not file_ids:
            return {}
        result: dict[int, FileMetadata] = {}
        for i in range(0, len(file_ids), _IN_CHUNK_SIZE):
            chunk = file_ids[i:i + _IN_CHUNK_SIZE]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT * FROM file_metadata WHERE file_id IN ({placeholders})",
                chunk,
            ).fetchall()
            result.update({row["file_id"]: _row_to_file_metadata(row) for row in rows})
        return result

    # --- Symbol queries ---

    def get_symbol_by_id(self, symbol_id: int) -> Symbol | None:
        row = self._conn.execute(
            "SELECT * FROM symbols WHERE id = ?", (symbol_id,)
        ).fetchone()
        return _row_to_symbol(row) if row else None

    def get_symbols_for_file(self, file_id: int, kind: str | None = None) -> list[Symbol]:
        if kind:
            rows = self._conn.execute(
                "SELECT * FROM symbols WHERE file_id = ? AND kind = ?",
                (file_id, kind),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM symbols WHERE file_id = ?", (file_id,)
            ).fetchall()
        return [_row_to_symbol(r) for r in rows]

    def search_symbols_by_name(self, repo_id: int, pattern: str) -> list[Symbol]:
        escaped = pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._conn.execute(
            "SELECT s.* FROM symbols s "
            "JOIN files f ON s.file_id = f.id "
            "WHERE f.repo_id = ? AND s.name LIKE ? ESCAPE '\\'",
            (repo_id, f"%{escaped}%"),
        ).fetchall()
        return [_row_to_symbol(r) for r in rows]

    def get_symbol_neighbors(
        self,
        symbol_id: int,
        direction: str,
        kinds: list[str] | None = None,
    ) -> list[Symbol]:
        """Get symbols connected via symbol_references. Python MVP only."""
        if direction == "callees":
            rows = self._conn.execute(
                "SELECT s.* FROM symbols s "
                "JOIN symbol_references r ON s.id = r.callee_symbol_id "
                "WHERE r.caller_symbol_id = ?",
                (symbol_id,),
            ).fetchall()
        elif direction == "callers":
            rows = self._conn.execute(
                "SELECT s.* FROM symbols s "
                "JOIN symbol_references r ON s.id = r.caller_symbol_id "
                "WHERE r.callee_symbol_id = ?",
                (symbol_id,),
            ).fetchall()
        else:
            raise ValueError(f"direction must be 'callers' or 'callees', got {direction!r}")

        symbols = [_row_to_symbol(r) for r in rows]
        if kinds:
            symbols = [s for s in symbols if s.kind in kinds]
        return symbols

    # --- Dependency queries ---

    def get_dependencies(self, file_id: int, direction: str) -> list[Dependency]:
        if direction == "imports":
            rows = self._conn.execute(
                "SELECT * FROM dependencies WHERE source_file_id = ?", (file_id,)
            ).fetchall()
        elif direction == "imported_by":
            rows = self._conn.execute(
                "SELECT * FROM dependencies WHERE target_file_id = ?", (file_id,)
            ).fetchall()
        else:
            raise ValueError(f"direction must be 'imports' or 'imported_by', got {direction!r}")
        return [_row_to_dep(r) for r in rows]

    def get_dependency_subgraph(self, file_ids: list[int], depth: int) -> list[Dependency]:
        """BFS expansion from seed files up to `depth` hops."""
        seen_files = set(file_ids)
        seen_dep_ids: set[int] = set()
        all_deps = []
        frontier = set(file_ids)

        for _ in range(depth):
            if not frontier:
                break
            placeholders = ",".join("?" * len(frontier))
            rows = self._conn.execute(
                f"SELECT * FROM dependencies WHERE source_file_id IN ({placeholders}) "
                f"OR target_file_id IN ({placeholders})",
                list(frontier) + list(frontier),
            ).fetchall()
            new_frontier = set()
            for r in rows:
                dep = _row_to_dep(r)
                if dep.id in seen_dep_ids:
                    continue
                seen_dep_ids.add(dep.id)
                all_deps.append(dep)
                for fid in (dep.source_file_id, dep.target_file_id):
                    if fid not in seen_files:
                        seen_files.add(fid)
                        new_frontier.add(fid)
            frontier = new_frontier

        return all_deps

    # --- Docstring / comment queries ---

    def get_docstrings_for_file(self, file_id: int) -> list[Docstring]:
        rows = self._conn.execute(
            "SELECT * FROM docstrings WHERE file_id = ?", (file_id,)
        ).fetchall()
        return [_row_to_docstring(r) for r in rows]

    def get_rationale_comments(self, file_id: int) -> list[Comment]:
        rows = self._conn.execute(
            "SELECT * FROM inline_comments WHERE file_id = ? AND is_rationale = 1",
            (file_id,),
        ).fetchall()
        return [self._row_to_comment(r) for r in rows]

    # --- Composite queries ---

    def get_file_context(self, file_id: int) -> FileContext | None:
        row = self._conn.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()
        if not row:
            return None
        file = _row_to_file(row)
        return FileContext(
            file=file,
            symbols=self.get_symbols_for_file(file_id),
            docstrings=self.get_docstrings_for_file(file_id),
            rationale_comments=self.get_rationale_comments(file_id),
            dependencies=self.get_dependencies(file_id, "imports"),
        )

    def get_repo_overview(self, repo_id: int) -> RepoOverview:
        # File count (project + library only — KB sections are not project files)
        _NO_KB = "AND file_source != 'knowledge_base'"
        count = self._conn.execute(
            f"SELECT COUNT(*) FROM files WHERE repo_id = ? {_NO_KB}", (repo_id,)
        ).fetchone()[0]

        # Language distribution
        lang_rows = self._conn.execute(
            f"SELECT language, COUNT(*) as cnt FROM files WHERE repo_id = ? {_NO_KB} GROUP BY language",
            (repo_id,),
        ).fetchall()
        language_counts = {r["language"]: r["cnt"] for r in lang_rows}

        # Domain distribution (from enrichment, may be empty)
        domain_rows = self._conn.execute(
            "SELECT m.domain, COUNT(*) as cnt FROM file_metadata m "
            "JOIN files f ON m.file_id = f.id "
            f"WHERE f.repo_id = ? {_NO_KB} AND m.domain IS NOT NULL GROUP BY m.domain",
            (repo_id,),
        ).fetchall()
        domain_counts = {r["domain"]: r["cnt"] for r in domain_rows}

        # Most connected files (by dependency count)
        dep_rows = self._conn.execute(
            "SELECT f.path, "
            "(SELECT COUNT(*) FROM dependencies WHERE source_file_id = f.id) + "
            "(SELECT COUNT(*) FROM dependencies WHERE target_file_id = f.id) as dep_count "
            f"FROM files f WHERE f.repo_id = ? {_NO_KB} ORDER BY dep_count DESC LIMIT 10",
            (repo_id,),
        ).fetchall()
        most_connected = [(r["path"], r["dep_count"]) for r in dep_rows]

        return RepoOverview(
            repo_id=repo_id,
            file_count=count,
            language_counts=language_counts,
            domain_counts=domain_counts,
            most_connected_files=most_connected,
        )

    # --- Adapter queries ---

    def get_adapter_for_stage(self, stage_name: str) -> AdapterInfo | None:
        row = self._conn.execute(
            "SELECT * FROM adapter_metadata WHERE stage_name = ? AND active = 1 "
            "ORDER BY version DESC LIMIT 1",
            (stage_name,),
        ).fetchone()
        return _row_to_adapter_info(row) if row else None

    # --- Knowledge base queries ---

    def get_ref_section_content(self, file_id: int) -> str | None:
        """Get knowledge base section content by bridge file_id."""
        from clean_room_agent.db.queries import get_ref_section_content_by_file_id

        return get_ref_section_content_by_file_id(self._conn, file_id)

    def get_ref_items_for_file(
        self,
        file_id: int,
        *,
        item_ids: list[int] | None = None,
    ) -> list[RefItem]:
        """Get curated ref_items for one KB bridge file.

        When `item_ids` is provided, returns only those items and preserves the
        requested order after filtering out IDs that do not belong to the file.
        """
        if item_ids is None:
            rows = self._conn.execute(
                "SELECT ri.* FROM ref_items ri "
                "JOIN kb_file_bridge kfb ON kfb.section_id = ri.section_id "
                "WHERE kfb.file_id = ? "
                "ORDER BY ri.ordering",
                (file_id,),
            ).fetchall()
            return [_row_to_ref_item(r) for r in rows]

        if not item_ids:
            return []

        placeholders = ",".join("?" * len(item_ids))
        rows = self._conn.execute(
            "SELECT ri.* FROM ref_items ri "
            "JOIN kb_file_bridge kfb ON kfb.section_id = ri.section_id "
            f"WHERE kfb.file_id = ? AND ri.id IN ({placeholders})",
            [file_id, *item_ids],
        ).fetchall()
        items_by_id = {row["id"]: _row_to_ref_item(row) for row in rows}
        return [items_by_id[item_id] for item_id in item_ids if item_id in items_by_id]

    def search_kb_sections_by_domain(self, repo_id: int, domain: str) -> list[File]:
        """Search KB bridge files by exact metadata domain."""
        rows = self._conn.execute(
            "SELECT f.* FROM files f "
            "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
            "JOIN ref_sections rs ON rs.id = kfb.section_id "
            "JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            "WHERE f.repo_id = ? AND f.file_source = 'knowledge_base' AND rsm.domain = ?",
            (repo_id, domain),
        ).fetchall()
        return [_row_to_file(r) for r in rows]

    def search_kb_sections_by_related_function(self, repo_id: int, function_name: str) -> list[File]:
        """Search KB bridge files by related_functions metadata."""
        escaped = function_name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._conn.execute(
            "SELECT f.* FROM files f "
            "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
            "JOIN ref_sections rs ON rs.id = kfb.section_id "
            "JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            "WHERE f.repo_id = ? AND f.file_source = 'knowledge_base' "
            "  AND rsm.related_functions LIKE ? ESCAPE '\\'",
            (repo_id, f"%{escaped}%"),
        ).fetchall()
        return [_row_to_file(r) for r in rows]

    def search_kb_sections_by_header(self, repo_id: int, header: str) -> list[File]:
        """Search KB bridge files by header metadata."""
        escaped = header.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._conn.execute(
            "SELECT f.* FROM files f "
            "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
            "JOIN ref_sections rs ON rs.id = kfb.section_id "
            "JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            "WHERE f.repo_id = ? AND f.file_source = 'knowledge_base' "
            "  AND rsm.header LIKE ? ESCAPE '\\'",
            (repo_id, f"%{escaped}%"),
        ).fetchall()
        return [_row_to_file(r) for r in rows]

    def search_kb_sections_by_concept(self, repo_id: int, concept: str) -> list[File]:
        """Search KB bridge files by concepts metadata."""
        escaped = concept.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._conn.execute(
            "SELECT f.* FROM files f "
            "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
            "JOIN ref_sections rs ON rs.id = kfb.section_id "
            "JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
            "WHERE f.repo_id = ? AND f.file_source = 'knowledge_base' "
            "  AND rsm.concepts LIKE ? ESCAPE '\\'",
            (repo_id, f"%{escaped}%"),
        ).fetchall()
        return [_row_to_file(r) for r in rows]

    def search_kb_sections_by_source_type(self, repo_id: int, source_type: str) -> list[File]:
        """Search KB bridge files by source type (book/api_reference/etc)."""
        rows = self._conn.execute(
            "SELECT f.* FROM files f "
            "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
            "JOIN ref_sections rs ON rs.id = kfb.section_id "
            "JOIN ref_sources src ON src.id = rs.source_id "
            "WHERE f.repo_id = ? AND f.file_source = 'knowledge_base' AND src.source_type = ?",
            (repo_id, source_type),
        ).fetchall()
        return [_row_to_file(r) for r in rows]

    def get_kb_parent_file_id(self, file_id: int) -> int | None:
        """Resolve a KB bridge file_id's parent section bridge file_id."""
        row = self._conn.execute(
            "SELECT pf.id AS parent_file_id FROM files f "
            "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
            "JOIN ref_sections rs ON rs.id = kfb.section_id "
            "JOIN ref_sections prs ON prs.id = rs.parent_section_id "
            "JOIN kb_file_bridge pkfb ON pkfb.section_id = prs.id "
            "JOIN files pf ON pf.id = pkfb.file_id AND pf.repo_id = f.repo_id "
            "WHERE f.id = ? AND f.file_source = 'knowledge_base'",
            (file_id,),
        ).fetchone()
        return row["parent_file_id"] if row else None

    def get_kb_section_context_batch(self, file_ids: list[int]) -> dict[int, dict]:
        """Get rich KB section metadata for bridge file_ids."""
        if not file_ids:
            return {}
        out: dict[int, dict] = {}
        for i in range(0, len(file_ids), _IN_CHUNK_SIZE):
            chunk = file_ids[i:i + _IN_CHUNK_SIZE]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                "SELECT f.id AS file_id, rs.id AS section_id, rs.title, rs.section_type, rs.content, "
                "src.name AS source_name, src.source_type, "
                "rsm.domain, rsm.concepts, rsm.related_functions, rsm.header, rsm.c_standard "
                "FROM files f "
                "JOIN kb_file_bridge kfb ON kfb.file_id = f.id "
                "JOIN ref_sections rs ON rs.id = kfb.section_id "
                "JOIN ref_sources src ON src.id = rs.source_id "
                "LEFT JOIN ref_section_metadata rsm ON rsm.section_id = rs.id "
                f"WHERE f.file_source = 'knowledge_base' AND f.id IN ({placeholders})",
                chunk,
            ).fetchall()
            for row in rows:
                out[row["file_id"]] = {
                    "section_id": row["section_id"],
                    "title": row["title"],
                    "section_type": row["section_type"],
                    "content": row["content"],
                    "source_name": row["source_name"],
                    "source_type": row["source_type"],
                    "domain": row["domain"],
                    "concepts": row["concepts"],
                    "related_functions": row["related_functions"],
                    "header": row["header"],
                    "c_standard": row["c_standard"],
                }
        return out

    # --- Row converters ---

    @staticmethod
    def _row_to_comment(row) -> Comment:
        return Comment(
            id=row["id"],
            file_id=row["file_id"],
            line=row["line"],
            content=row["content"],
            kind=row["kind"],
            is_rationale=bool(row["is_rationale"]),
            symbol_id=row["symbol_id"],
        )
