"""KnowledgeBase query API: reads exclusively from the curated DB."""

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
    RepoOverview,
    Symbol,
)

_T = TypeVar("_T")


def _make_row_converter(dc_type: type[_T]) -> Callable[[sqlite3.Row], _T]:
    """Create a row-to-dataclass converter using field introspection."""
    field_names = [field.name for field in dataclasses.fields(dc_type)]

    def _convert(row: sqlite3.Row) -> _T:
        return dc_type(**{name: row[name] for name in field_names})

    return _convert


_row_to_file = _make_row_converter(File)
_row_to_symbol = _make_row_converter(Symbol)
_row_to_docstring = _make_row_converter(Docstring)
_row_to_dep = _make_row_converter(Dependency)
_row_to_file_metadata = _make_row_converter(FileMetadata)
_row_to_adapter_info = _make_row_converter(AdapterInfo)

_IN_CHUNK_SIZE = 900


class KnowledgeBase:
    """Query API for the curated knowledge base."""

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    # --- File queries ---

    def get_files(self, repo_id: int, language: str | None = None) -> list[File]:
        """Get indexed files for a repo."""
        if language:
            rows = self._conn.execute(
                "SELECT * FROM files WHERE repo_id = ? AND language = ?",
                (repo_id, language),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM files WHERE repo_id = ?",
                (repo_id,),
            ).fetchall()
        return [_row_to_file(row) for row in rows]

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
        return [_row_to_file(row) for row in rows]

    def get_library_files(self, repo_id: int) -> list[File]:
        """Get all files with file_source='library' for a repo."""
        rows = self._conn.execute(
            "SELECT * FROM files WHERE repo_id = ? AND file_source = 'library'",
            (repo_id,),
        ).fetchall()
        return [_row_to_file(row) for row in rows]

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
        for index in range(0, len(file_ids), _IN_CHUNK_SIZE):
            chunk = file_ids[index:index + _IN_CHUNK_SIZE]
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
        return [_row_to_symbol(row) for row in rows]

    def search_symbols_by_name(self, repo_id: int, pattern: str) -> list[Symbol]:
        escaped = pattern.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._conn.execute(
            "SELECT s.* FROM symbols s "
            "JOIN files f ON s.file_id = f.id "
            "WHERE f.repo_id = ? AND s.name LIKE ? ESCAPE '\\'",
            (repo_id, f"%{escaped}%"),
        ).fetchall()
        return [_row_to_symbol(row) for row in rows]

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

        symbols = [_row_to_symbol(row) for row in rows]
        if kinds:
            symbols = [symbol for symbol in symbols if symbol.kind in kinds]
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
        return [_row_to_dep(row) for row in rows]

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
            for row in rows:
                dep = _row_to_dep(row)
                if dep.id in seen_dep_ids:
                    continue
                seen_dep_ids.add(dep.id)
                all_deps.append(dep)
                for file_id in (dep.source_file_id, dep.target_file_id):
                    if file_id not in seen_files:
                        seen_files.add(file_id)
                        new_frontier.add(file_id)
            frontier = new_frontier

        return all_deps

    # --- Docstring / comment queries ---

    def get_docstrings_for_file(self, file_id: int) -> list[Docstring]:
        rows = self._conn.execute(
            "SELECT * FROM docstrings WHERE file_id = ?", (file_id,)
        ).fetchall()
        return [_row_to_docstring(row) for row in rows]

    def get_rationale_comments(self, file_id: int) -> list[Comment]:
        rows = self._conn.execute(
            "SELECT * FROM inline_comments WHERE file_id = ? AND is_rationale = 1",
            (file_id,),
        ).fetchall()
        return [self._row_to_comment(row) for row in rows]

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
        count = self._conn.execute(
            "SELECT COUNT(*) FROM files WHERE repo_id = ?", (repo_id,)
        ).fetchone()[0]

        lang_rows = self._conn.execute(
            "SELECT language, COUNT(*) as cnt FROM files WHERE repo_id = ? GROUP BY language",
            (repo_id,),
        ).fetchall()
        language_counts = {row["language"]: row["cnt"] for row in lang_rows}

        domain_rows = self._conn.execute(
            "SELECT m.domain, COUNT(*) as cnt FROM file_metadata m "
            "JOIN files f ON m.file_id = f.id "
            "WHERE f.repo_id = ? AND m.domain IS NOT NULL GROUP BY m.domain",
            (repo_id,),
        ).fetchall()
        domain_counts = {row["domain"]: row["cnt"] for row in domain_rows}

        dep_rows = self._conn.execute(
            "SELECT f.path, "
            "(SELECT COUNT(*) FROM dependencies WHERE source_file_id = f.id) + "
            "(SELECT COUNT(*) FROM dependencies WHERE target_file_id = f.id) as dep_count "
            "FROM files f WHERE f.repo_id = ? ORDER BY dep_count DESC LIMIT 10",
            (repo_id,),
        ).fetchall()
        most_connected = [(row["path"], row["dep_count"]) for row in dep_rows]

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
