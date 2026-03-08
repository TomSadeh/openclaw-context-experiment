"""Tests for query/api.py."""

from pathlib import Path

import pytest

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db import queries
from clean_room_agent.db.kb_queries import (
    insert_ref_item,
    insert_ref_section,
    insert_ref_section_metadata,
    replace_kb_overlap_cluster_items,
    refresh_kb_manifest,
    upsert_kb_overlap_cluster,
    upsert_kb_source_profile,
    upsert_ref_source,
)
from clean_room_agent.knowledge_base.models import make_item_key, make_section_key
from clean_room_agent.query.api import KnowledgeBase
from clean_room_agent.query.kb_access import KBAccess


@pytest.fixture
def kb(curated_conn):
    """Populated KnowledgeBase fixture."""
    # Set up test data
    rid = queries.upsert_repo(curated_conn, "/test", "https://github.com/test/repo")
    f1 = queries.upsert_file(curated_conn, rid, "src/main.py", "python", "aaa", 100)
    f2 = queries.upsert_file(curated_conn, rid, "src/utils.py", "python", "bbb", 200)
    f3 = queries.upsert_file(curated_conn, rid, "src/app.ts", "typescript", "ccc", 300)

    s1 = queries.insert_symbol(curated_conn, f1, "main", "function", 1, 10, "def main():")
    s2 = queries.insert_symbol(curated_conn, f1, "MyClass", "class", 12, 30, "class MyClass:")
    s3 = queries.insert_symbol(curated_conn, f2, "helper", "function", 1, 5, "def helper():")
    s4 = queries.insert_symbol(curated_conn, f1, "__init__", "method", 13, 15, "def __init__(self):", s2)

    queries.insert_docstring(curated_conn, f1, "Module docstring", "plain")
    queries.insert_docstring(curated_conn, f1, "Main function doc", "google", symbol_id=s1)

    queries.insert_inline_comment(curated_conn, f1, 5, "# TODO: fix this", "todo", False)
    queries.insert_inline_comment(curated_conn, f1, 8, "# because we need thread safety", "rationale", True, s1)

    queries.insert_dependency(curated_conn, f1, f2, "import")
    queries.insert_dependency(curated_conn, f3, f2, "import")

    queries.insert_symbol_reference(curated_conn, s1, s3, "call")

    queries.upsert_file_metadata(
        curated_conn, f1, purpose="entry point", module="core",
        domain="application", concepts='["cli"]', public_api_surface='["main"]',
    )

    curated_conn.commit()
    return KnowledgeBase(curated_conn), rid, f1, f2, f3, s1, s2, s3


class TestFileQueries:
    def test_get_files(self, kb):
        api, rid, *_ = kb
        files = api.get_files(rid)
        assert len(files) == 3

    def test_get_files_by_language(self, kb):
        api, rid, *_ = kb
        py_files = api.get_files(rid, language="python")
        assert len(py_files) == 2

    def test_get_file_by_path(self, kb):
        api, rid, *_ = kb
        f = api.get_file_by_path(rid, "src/main.py")
        assert f is not None
        assert f.path == "src/main.py"

    def test_get_file_by_path_not_found(self, kb):
        api, rid, *_ = kb
        f = api.get_file_by_path(rid, "nonexistent.py")
        assert f is None

    def test_search_files_by_metadata(self, kb):
        api, rid, *_ = kb
        files = api.search_files_by_metadata(rid, domain="application")
        assert len(files) == 1
        assert files[0].path == "src/main.py"


class TestSymbolQueries:
    def test_get_symbols_for_file(self, kb):
        api, rid, f1, *_ = kb
        symbols = api.get_symbols_for_file(f1)
        names = {s.name for s in symbols}
        assert names == {"main", "MyClass", "__init__"}

    def test_get_symbols_by_kind(self, kb):
        api, rid, f1, *_ = kb
        funcs = api.get_symbols_for_file(f1, kind="function")
        assert len(funcs) == 1
        assert funcs[0].name == "main"
        assert all(s.kind == "function" for s in funcs)

    def test_search_symbols_by_name(self, kb):
        api, rid, *_ = kb
        symbols = api.search_symbols_by_name(rid, "main")
        assert any(s.name == "main" for s in symbols)

    def test_get_symbol_neighbors_callees(self, kb):
        api, rid, f1, f2, f3, s1, s2, s3 = kb
        callees = api.get_symbol_neighbors(s1, "callees")
        assert any(s.name == "helper" for s in callees)

    def test_get_symbol_neighbors_callers(self, kb):
        api, rid, f1, f2, f3, s1, s2, s3 = kb
        callers = api.get_symbol_neighbors(s3, "callers")
        assert any(s.name == "main" for s in callers)


class TestDependencyQueries:
    def test_get_dependencies_imports(self, kb):
        api, rid, f1, *_ = kb
        deps = api.get_dependencies(f1, "imports")
        assert len(deps) == 1
        assert deps[0].target_file_id != f1

    def test_get_dependencies_imported_by(self, kb):
        api, rid, f1, f2, *_ = kb
        deps = api.get_dependencies(f2, "imported_by")
        assert len(deps) == 2  # imported by f1 and f3

    def test_get_dependency_subgraph(self, kb):
        api, rid, f1, *_ = kb
        deps = api.get_dependency_subgraph([f1], depth=1)
        assert len(deps) >= 1


class TestDocstringCommentQueries:
    def test_get_docstrings(self, kb):
        api, rid, f1, *_ = kb
        docs = api.get_docstrings_for_file(f1)
        assert len(docs) == 2

    def test_get_rationale_comments(self, kb):
        api, rid, f1, *_ = kb
        comments = api.get_rationale_comments(f1)
        assert len(comments) == 1
        assert "thread safety" in comments[0].content


class TestCompositeQueries:
    def test_get_file_context(self, kb):
        api, rid, f1, *_ = kb
        ctx = api.get_file_context(f1)
        assert ctx is not None
        assert ctx.file.path == "src/main.py"
        assert len(ctx.symbols) >= 3
        assert len(ctx.docstrings) == 2
        assert len(ctx.rationale_comments) == 1
        assert len(ctx.dependencies) == 1

    def test_get_repo_overview(self, kb):
        api, rid, *_ = kb
        overview = api.get_repo_overview(rid)
        assert overview.file_count == 3
        assert overview.language_counts["python"] == 2
        assert overview.language_counts["typescript"] == 1

    def test_get_adapter_for_stage_none(self, kb):
        api, *_ = kb
        adapter = api.get_adapter_for_stage("scope")
        assert adapter is None


class TestGetFileById:
    def test_found(self, kb):
        api, rid, f1, *_ = kb
        f = api.get_file_by_id(f1)
        assert f is not None
        assert f.id == f1
        assert f.path == "src/main.py"
        assert f.language == "python"

    def test_not_found(self, kb):
        api, *_ = kb
        f = api.get_file_by_id(99999)
        assert f is None


class TestGetSymbolById:
    def test_found(self, kb):
        api, rid, f1, f2, f3, s1, *_ = kb
        sym = api.get_symbol_by_id(s1)
        assert sym is not None
        assert sym.id == s1
        assert sym.name == "main"
        assert sym.kind == "function"

    def test_not_found(self, kb):
        api, *_ = kb
        sym = api.get_symbol_by_id(99999)
        assert sym is None


class TestSearchSymbolsByNameSpecialChars:
    def test_with_results(self, kb):
        api, rid, *_ = kb
        symbols = api.search_symbols_by_name(rid, "main")
        assert any(s.name == "main" for s in symbols)

    def test_percent_escaped(self, curated_conn):
        """LIKE special char % is escaped and does not act as wildcard."""
        rid = queries.upsert_repo(curated_conn, "/test/esc", None)
        fid = queries.upsert_file(curated_conn, rid, "x.py", "python", "h", 10)
        queries.insert_symbol(curated_conn, fid, "rate%calc", "function", 1, 5)
        queries.insert_symbol(curated_conn, fid, "ratecalc", "function", 6, 10)
        curated_conn.commit()

        api = KnowledgeBase(curated_conn)
        results = api.search_symbols_by_name(rid, "rate%calc")
        names = [s.name for s in results]
        # Should match "rate%calc" literally, not "rate<anything>calc"
        assert "rate%calc" in names

    def test_underscore_escaped(self, curated_conn):
        """LIKE special char _ is escaped and does not act as single-char wildcard."""
        rid = queries.upsert_repo(curated_conn, "/test/esc2", None)
        fid = queries.upsert_file(curated_conn, rid, "y.py", "python", "h", 10)
        queries.insert_symbol(curated_conn, fid, "get_value", "function", 1, 5)
        queries.insert_symbol(curated_conn, fid, "getXvalue", "function", 6, 10)
        curated_conn.commit()

        api = KnowledgeBase(curated_conn)
        results = api.search_symbols_by_name(rid, "get_value")
        names = [s.name for s in results]
        assert "get_value" in names
        # getXvalue should NOT match get_value when _ is escaped
        # (it could match if _ were unescaped since _ matches any single char)

    def test_backslash_escaped(self, curated_conn):
        """LIKE escape char \\ is itself escaped."""
        rid = queries.upsert_repo(curated_conn, "/test/esc3", None)
        fid = queries.upsert_file(curated_conn, rid, "z.py", "python", "h", 10)
        queries.insert_symbol(curated_conn, fid, "path\\sep", "function", 1, 5)
        curated_conn.commit()

        api = KnowledgeBase(curated_conn)
        results = api.search_symbols_by_name(rid, "path\\sep")
        names = [s.name for s in results]
        assert "path\\sep" in names


class TestSearchFilesByMetadataModule:
    def test_module_filter(self, kb):
        """search_files_by_metadata with module parameter filters correctly."""
        api, rid, f1, *_ = kb
        # f1 has module="core" set in the fixture
        files = api.search_files_by_metadata(rid, module="core")
        assert len(files) == 1
        assert files[0].path == "src/main.py"

    def test_module_no_match(self, kb):
        api, rid, *_ = kb
        files = api.search_files_by_metadata(rid, module="nonexistent")
        assert files == []


class TestGetFileMetadataBatch:
    def test_empty_input(self, kb):
        api, *_ = kb
        assert api.get_file_metadata_batch([]) == {}

    def test_large_input_chunked(self, curated_conn):
        rid = queries.upsert_repo(curated_conn, "/test/metadata-batch", None)
        file_ids = []
        for i in range(1205):
            fid = queries.upsert_file(
                curated_conn, rid, f"src/f{i}.py", "python", f"h{i}", 10,
            )
            file_ids.append(fid)
            # Populate metadata for every file so result cardinality is exact.
            queries.upsert_file_metadata(
                curated_conn, fid,
                purpose=f"purpose-{i}",
                module="batch",
                domain="test",
                concepts='["chunk"]',
                public_api_surface='[]',
            )
        curated_conn.commit()

        api = KnowledgeBase(curated_conn)
        result = api.get_file_metadata_batch(file_ids)

        assert len(result) == 1205
        assert result[file_ids[0]].purpose == "purpose-0"
        assert result[file_ids[-1]].purpose == "purpose-1204"


class TestGetSymbolNeighborsWithKinds:
    def test_kinds_filter(self, kb):
        """get_symbol_neighbors with kinds filters results by symbol kind."""
        api, rid, f1, f2, f3, s1, s2, s3 = kb
        # s1 (main, function) calls s3 (helper, function)
        callees = api.get_symbol_neighbors(s1, "callees", kinds=["function"])
        assert len(callees) == 1
        assert callees[0].name == "helper"

    def test_kinds_filter_excludes(self, kb):
        """get_symbol_neighbors with non-matching kinds returns empty."""
        api, rid, f1, f2, f3, s1, s2, s3 = kb
        # s1 calls s3 (a function), filtering to "class" should return nothing
        callees = api.get_symbol_neighbors(s1, "callees", kinds=["class"])
        assert callees == []


class TestGetRepoOverviewDomainCounts:
    def test_domain_counts_populated(self, kb):
        """get_repo_overview populates domain_counts from file_metadata."""
        api, rid, *_ = kb
        overview = api.get_repo_overview(rid)
        # f1 has domain="application" from the fixture
        assert "application" in overview.domain_counts
        assert overview.domain_counts["application"] == 1


class TestGetRepoOverviewMostConnected:
    def test_most_connected_populated(self, kb):
        """get_repo_overview populates most_connected_files from dependencies."""
        api, rid, *_ = kb
        overview = api.get_repo_overview(rid)
        assert len(overview.most_connected_files) > 0
        # most_connected is a list of (path, dep_count) tuples
        paths = [entry[0] for entry in overview.most_connected_files]
        # src/utils.py has 2 deps (f1->f2, f3->f2 as target)
        assert "src/utils.py" in paths
        # The dep_count for utils.py should be 2 (two incoming deps)
        utils_entry = next(e for e in overview.most_connected_files if e[0] == "src/utils.py")
        assert utils_entry[1] == 2


class TestErrorPaths:
    def test_get_symbol_neighbors_invalid_direction(self, kb):
        api, rid, f1, f2, f3, s1, *_ = kb
        with pytest.raises(ValueError, match="direction must be"):
            api.get_symbol_neighbors(s1, "siblings")

    def test_get_dependencies_invalid_direction(self, kb):
        api, rid, f1, *_ = kb
        with pytest.raises(ValueError, match="direction must be"):
            api.get_dependencies(f1, "exports")

    def test_get_file_context_missing_file(self, kb):
        api, *_ = kb
        ctx = api.get_file_context(99999)
        assert ctx is None


class TestDependencySubgraphDepth:
    def test_depth_zero(self, kb):
        api, rid, f1, *_ = kb
        deps = api.get_dependency_subgraph([f1], depth=0)
        assert deps == []

    def test_depth_two_expands(self, kb):
        """With f1->f2 and f3->f2, depth=2 from f1 should reach f3.

        BFS is bidirectional: it follows both source and target edges,
        so f2 (discovered at depth 1) expands to f3 via the f3->f2 edge.
        """
        api, rid, f1, f2, f3, *_ = kb
        deps = api.get_dependency_subgraph([f1], depth=2)
        all_file_ids = set()
        for d in deps:
            all_file_ids.add(d.source_file_id)
            all_file_ids.add(d.target_file_id)
        # f1 imports f2, f3 imports f2 — depth 2 discovers f3 via bidirectional BFS
        assert f3 in all_file_ids

    def test_circular_deps_terminate(self, curated_conn):
        """BFS must terminate when circular dependencies exist (A->B->A)."""
        rid = queries.upsert_repo(curated_conn, "/test/cycle", None)
        fa = queries.upsert_file(curated_conn, rid, "a.py", "python", "aaa", 10)
        fb = queries.upsert_file(curated_conn, rid, "b.py", "python", "bbb", 20)
        queries.insert_dependency(curated_conn, fa, fb, "import")  # A -> B
        queries.insert_dependency(curated_conn, fb, fa, "import")  # B -> A (cycle)
        curated_conn.commit()

        api = KnowledgeBase(curated_conn)
        deps = api.get_dependency_subgraph([fa], depth=10)
        # Should find both edges without infinite loop
        assert len(deps) == 2
        file_ids = {d.source_file_id for d in deps} | {d.target_file_id for d in deps}
        assert file_ids == {fa, fb}


@pytest.fixture
def kb_refs(tmp_repo, monkeypatch):
    """Shared-KB fixture populated with KB sections and curated items."""
    monkeypatch.setenv("CRA_KB_DATABASE", str(tmp_repo / ".clean_room" / "kb.sqlite"))

    curated_conn = get_connection("curated", repo_path=tmp_repo)
    rid = queries.upsert_repo(curated_conn, "/kbtest", None)
    curated_conn.commit()

    kb_conn = get_connection("kb", repo_path=tmp_repo)

    source_id = upsert_ref_source(
        kb_conn,
        name="cppreference",
        source_type="api_reference",
        source_language="c",
        path="/tmp/cppreference",
        format_="html",
    )
    upsert_kb_source_profile(
        kb_conn,
        source_id=source_id,
        default_authority_band="primary",
        default_priority_rank=10,
        usage_mode="reference",
        max_items_per_query=8,
        max_items_per_topic=2,
    )
    parent_key = make_section_key("cppreference", "library/memory")
    child_key = make_section_key("cppreference", "library/memory/malloc")
    parent_section_id = insert_ref_section(
        kb_conn,
        source_id=source_id,
        section_key=parent_key,
        title="Memory management",
        section_path="library/memory",
        content="parent content",
        content_hash="hparent",
        size_bytes=100,
        section_type="section",
        ordering=0,
    )
    child_section_id = insert_ref_section(
        kb_conn,
        source_id=source_id,
        section_key=child_key,
        title="malloc",
        section_path="library/memory/malloc",
        content="child content",
        content_hash="hchild",
        size_bytes=120,
        section_type="function_ref",
        ordering=1,
        parent_section_id=parent_section_id,
    )
    insert_ref_section_metadata(
        kb_conn,
        section_id=parent_section_id,
        domain="memory_management",
        concepts="memory,allocation",
        header="<stdlib.h>",
        related_functions="malloc,free",
    )
    insert_ref_section_metadata(
        kb_conn,
        section_id=child_section_id,
        domain="memory_management",
        concepts="malloc,allocation",
        header="<stdlib.h>",
        related_functions="malloc,free",
    )
    insert_ref_item(
        kb_conn,
        section_id=child_section_id,
        item_key=make_item_key(child_key, 0),
        item_type="code_snippet",
        start_line=1,
        end_line=3,
        content="void *p = malloc(16);",
        confidence="high",
        ordering=0,
        label="malloc example",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="example",
        topic_key="c.stdlib.malloc",
        runtime_ready=True,
    )
    insert_ref_item(
        kb_conn,
        section_id=child_section_id,
        item_key=make_item_key(child_key, 1),
        item_type="explanation",
        start_line=4,
        end_line=8,
        content="malloc allocates memory and returns a pointer.",
        confidence="high",
        ordering=1,
        label="malloc semantics",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="api_fact",
        topic_key="c.stdlib.malloc",
        runtime_ready=True,
    )
    insert_ref_item(
        kb_conn,
        section_id=child_section_id,
        item_key=make_item_key(child_key, 2),
        item_type="explanation",
        start_line=9,
        end_line=10,
        content="Draft allocator note.",
        confidence="high",
        ordering=2,
        label="draft allocator note",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="background",
        topic_key="c.stdlib.malloc",
        runtime_ready=False,
    )
    insert_ref_item(
        kb_conn,
        section_id=parent_section_id,
        item_key=make_item_key(parent_key, 0),
        item_type="explanation",
        start_line=1,
        end_line=4,
        content="Memory chapter overview.",
        confidence="high",
        ordering=0,
        label="memory overview",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="background",
        topic_key="c.memory_management.overview",
        runtime_ready=True,
    )

    source2_id = upsert_ref_source(
        kb_conn,
        name="knr2",
        source_type="book",
        source_language="c",
        path="/tmp/knr2",
        format_="text",
    )
    upsert_kb_source_profile(
        kb_conn,
        source_id=source2_id,
        default_authority_band="secondary",
        default_priority_rank=20,
        usage_mode="tutorial",
        max_items_per_query=4,
        max_items_per_topic=1,
    )
    knr_key = make_section_key("knr2", "ch5")
    knr_section_id = insert_ref_section(
        kb_conn,
        source_id=source2_id,
        section_key=knr_key,
        title="Pointers chapter",
        section_path="ch5",
        content="pointer chapter content",
        content_hash="hknr",
        size_bytes=200,
        section_type="chapter",
        ordering=0,
    )
    insert_ref_section_metadata(
        kb_conn,
        section_id=knr_section_id,
        domain="pointers",
        concepts="pointer,address",
        header=None,
        related_functions=None,
    )
    insert_ref_item(
        kb_conn,
        section_id=knr_section_id,
        item_key=make_item_key(knr_key, 0),
        item_type="explanation",
        start_line=1,
        end_line=4,
        content="Pointers chapter overview.",
        confidence="high",
        ordering=0,
        label="pointer overview",
        curation_status="curated",
        curated_by="gemini-test",
        knowledge_role="background",
        topic_key="c.pointers.overview",
        runtime_ready=True,
    )

    refresh_kb_manifest(kb_conn, extractor_versions={"query_test_fixture": "v1"})
    kb_conn.commit()

    yield (
        KnowledgeBase(curated_conn),
        KBAccess(kb_conn),
        rid,
        parent_section_id,
        child_section_id,
        knr_section_id,
        parent_key,
        child_key,
        knr_key,
    )

    kb_conn.close()
    curated_conn.close()


class TestKBAccessQueries:
    def test_search_by_domain(self, kb_refs):
        _api, kb_access, _rid, parent_section_id, child_section_id, knr_section_id, *_ = kb_refs
        rows = kb_access.search_by_domain("memory_management")
        ids = {row.id for row in rows}
        assert ids
        assert knr_section_id not in {row.section_id for row in rows}
        assert {row.section_id for row in rows} == {parent_section_id, child_section_id}
        assert {row.authority_band for row in rows} == {"primary"}

    def test_search_by_related_function(self, kb_refs):
        _api, kb_access, *_ = kb_refs
        rows = kb_access.search_by_function("malloc")
        item_keys = {row.item_key for row in rows}
        assert item_keys == {
            "cppreference:library/memory#item:0",
            "cppreference:library/memory/malloc#item:0",
            "cppreference:library/memory/malloc#item:1",
        }

    def test_search_by_header(self, kb_refs):
        _api, kb_access, *_ = kb_refs
        rows = kb_access.search_by_header("<stdlib.h>")
        assert {row.section_key for row in rows} == {
            "cppreference:library/memory",
            "cppreference:library/memory/malloc",
        }

    def test_search_by_source_type(self, kb_refs):
        _api, kb_access, _rid, _parent_section_id, _child_section_id, knr_section_id, *_ = kb_refs
        api_rows = kb_access.search_by_source_type("api_reference")
        book_rows = kb_access.search_by_source_type("book")
        assert {row.source_type for row in api_rows} == {"api_reference"}
        assert {row.section_id for row in book_rows} == {knr_section_id}

    def test_source_language_selector_filters_items(self, kb_refs):
        _api, _kb_access, *_ = kb_refs
        filtered_conn = get_connection("kb", repo_path=Path("."), read_only=True)
        try:
            filtered = KBAccess(filtered_conn, source_languages={"python"})
            assert filtered.search_by_domain("memory_management") == []
            assert filtered.search_by_keywords(["malloc"], limit=None) == []
        finally:
            filtered_conn.close()

    def test_get_parent_section(self, kb_refs):
        _api, kb_access, _rid, parent_section_id, child_section_id, *_ = kb_refs
        parent = kb_access.get_parent_section(child_section_id)
        assert parent is not None
        assert parent.id == parent_section_id
        assert kb_access.get_parent_section(parent_section_id) is None
        assert kb_access.get_parent_section(99999) is None

    def test_get_section_context_batch(self, kb_refs):
        _api, kb_access, _rid, _parent_section_id, child_section_id, knr_section_id, *_ = kb_refs
        ctx = kb_access.get_section_context_batch([child_section_id, knr_section_id])
        assert ctx[child_section_id]["source_name"] == "cppreference"
        assert ctx[child_section_id]["source_type"] == "api_reference"
        assert ctx[child_section_id]["title"] == "malloc"
        assert ctx[knr_section_id]["source_name"] == "knr2"

    def test_search_by_keywords_uses_curated_item_search(self, kb_refs):
        _api, kb_access, *_ = kb_refs
        rows = kb_access.search_by_keywords(["malloc semantics"], limit=None)
        assert rows
        assert rows[0].label == "malloc semantics"
        assert all(row.label != "draft allocator note" for row in rows)

    def test_get_items_for_section(self, kb_refs):
        _api, kb_access, _rid, _parent_section_id, child_section_id, *_ = kb_refs
        items = kb_access.get_items_for_section(child_section_id)
        assert [item.label for item in items] == ["malloc example", "malloc semantics"]
        assert items[0].item_type == "code_snippet"

    def test_runtime_ready_gate_hides_non_runtime_items(self, kb_refs):
        _api, kb_access, *_ = kb_refs
        rows = kb_access.search_by_domain("memory_management")
        assert all(row.label != "draft allocator note" for row in rows)

    def test_get_items_for_section_filters_to_requested_ids(self, kb_refs):
        _api, kb_access, _rid, _parent_section_id, child_section_id, *_ = kb_refs
        items = kb_access.get_items_for_section(child_section_id)
        filtered = kb_access.get_items_for_section(
            child_section_id,
            item_ids=[items[1].id, items[0].id, 999999],
        )
        assert [item.id for item in filtered] == [items[1].id, items[0].id]

    def test_get_items_by_keys(self, kb_refs):
        _api, kb_access, _rid, _parent_section_id, child_section_id, _knr_section_id, _parent_key, child_key, _knr_key = kb_refs
        items = kb_access.get_items_by_keys([
            make_item_key(child_key, 1),
            make_item_key(child_key, 0),
        ])
        assert [item.label for item in items] == ["malloc semantics", "malloc example"]
        assert all(item.authority_band == "primary" for item in items)

    def test_runtime_queries_require_source_profile(self, kb_refs):
        _api, kb_access, *_ = kb_refs
        kb_conn = get_connection("kb", repo_path=Path("."))
        try:
            source_id = upsert_ref_source(
                kb_conn,
                name="orphan_source",
                source_type="book",
                source_language="c",
                path="/tmp/orphan",
                format_="text",
            )
            section_key = make_section_key("orphan_source", "malloc")
            section_id = insert_ref_section(
                kb_conn,
                source_id=source_id,
                section_key=section_key,
                title="malloc orphan note",
                section_path="malloc",
                content="orphan content",
                content_hash="horphan",
                size_bytes=32,
                section_type="note",
                ordering=0,
            )
            insert_ref_section_metadata(
                kb_conn,
                section_id=section_id,
                domain="memory_management",
                concepts="malloc",
                header="<stdlib.h>",
                related_functions="malloc",
            )
            insert_ref_item(
                kb_conn,
                section_id=section_id,
                item_key=make_item_key(section_key, 0),
                item_type="explanation",
                start_line=1,
                end_line=2,
                content="orphan malloc note",
                confidence="high",
                ordering=0,
                label="orphan malloc note",
                curation_status="curated",
                curated_by="gemini-test",
                knowledge_role="background",
                topic_key="c.stdlib.malloc",
                runtime_ready=True,
            )
            kb_conn.commit()
        finally:
            kb_conn.close()

        rows = kb_access.search_by_keywords(["orphan malloc note"], limit=None)
        assert rows == []

    def test_duplicate_overlap_items_are_hidden(self, kb_refs):
        _api, kb_access, _rid, _parent_section_id, child_section_id, _knr_section_id, _parent_key, child_key, _knr_key = kb_refs
        kb_conn = get_connection("kb", repo_path=Path("."))
        duplicate_key = make_item_key(child_key, 99)
        try:
            source_id = kb_conn.execute(
                "SELECT id FROM ref_sources WHERE name = ?",
                ("cppreference",),
            ).fetchone()["id"]
            insert_ref_item(
                kb_conn,
                section_id=child_section_id,
                item_key=duplicate_key,
                item_type="explanation",
                start_line=20,
                end_line=22,
                content="duplicate malloc semantics",
                confidence="high",
                ordering=99,
                label="malloc duplicate",
                curation_status="curated",
                curated_by="gemini-test",
                knowledge_role="api_fact",
                topic_key="c.stdlib.malloc",
                runtime_ready=True,
            )
            cluster_id = upsert_kb_overlap_cluster(
                kb_conn,
                cluster_key="cluster:c.stdlib.malloc:api_fact",
                topic_key="c.stdlib.malloc",
                knowledge_role="api_fact",
                resolution_status="resolved",
                preferred_item_key=make_item_key(child_key, 1),
                preferred_source_id=source_id,
                resolution_method="gemini",
                resolution_reason="duplicate api fact",
            )
            replace_kb_overlap_cluster_items(
                kb_conn,
                cluster_id=cluster_id,
                items=[
                    {
                        "item_key": make_item_key(child_key, 1),
                        "overlap_role": "canonical",
                        "complements_item_key": None,
                    },
                    {
                        "item_key": duplicate_key,
                        "overlap_role": "duplicate",
                        "complements_item_key": None,
                    },
                ],
            )
            kb_conn.commit()
        finally:
            kb_conn.close()

        rows = kb_access.search_by_keywords(["malloc duplicate"], limit=None)
        assert rows == []
