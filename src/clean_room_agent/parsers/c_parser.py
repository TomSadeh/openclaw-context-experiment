"""Tree-sitter based C parser implementing the LanguageParser protocol."""

from __future__ import annotations

import re

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

from clean_room_agent.parsers.base import (
    ExtractedComment,
    ExtractedDocstring,
    ExtractedImport,
    ExtractedReference,
    ExtractedSymbol,
    ParseResult,
    classify_comment_content,
    find_enclosing_symbol_by_line,
    node_text,
)

C_LANGUAGE = Language(tsc.language())

_DOXYGEN_RE = re.compile(r"[@\\](param|return|returns|brief|note|see|file|defgroup|ingroup|struct|enum|typedef)")
_JAVADOC_STYLE_RE = re.compile(r"^\s*\*\s*@\w+", re.MULTILINE)


def _strip_c_comment(text: str) -> str:
    """Strip C comment delimiters from text for classification."""
    if text.startswith("//"):
        return text[2:].lstrip()
    if text.startswith("/*") and text.endswith("*/"):
        inner = text[2:-2]
        # Strip leading * on each line (Doxygen/Javadoc style)
        lines = inner.split("\n")
        stripped = []
        for line in lines:
            s = line.lstrip()
            if s.startswith("*"):
                s = s[1:].lstrip() if len(s) > 1 else ""
            stripped.append(s)
        return "\n".join(stripped).strip()
    return text


def _detect_docstring_format(content: str) -> str:
    """Detect C documentation comment format."""
    if _DOXYGEN_RE.search(content):
        return "doxygen"
    if _JAVADOC_STYLE_RE.search(content):
        return "javadoc"
    return "plain"


def _get_function_name(node) -> str | None:
    """Extract function name from a function_definition or declaration with function_declarator."""
    declarator = node.child_by_field_name("declarator")
    if declarator is None:
        return None
    return _find_identifier_in_declarator(declarator)


def _find_identifier_in_declarator(declarator) -> str | None:
    """Recursively find the identifier inside a (possibly nested) declarator."""
    if declarator.type == "identifier":
        return node_text(declarator, declarator.parent.parent.text if hasattr(declarator, 'text') else b"")
    # function_declarator → first child is the declarator (identifier or pointer_declarator)
    if declarator.type in ("function_declarator", "pointer_declarator", "parenthesized_declarator", "array_declarator"):
        inner = declarator.child_by_field_name("declarator")
        if inner is not None:
            return _find_identifier_in_declarator(inner)
        # Fallback: look for first identifier child
        for child in declarator.children:
            if child.type == "identifier":
                return None  # will be extracted via source bytes
            result = _find_identifier_in_declarator(child)
            if result is not None:
                return result
    return None


class CParser:
    """Tree-sitter based C parser implementing the LanguageParser protocol."""

    def __init__(self) -> None:
        self._parser = Parser(C_LANGUAGE)

    def parse(self, source: bytes, file_path: str) -> ParseResult:
        tree = self._parser.parse(source)
        root = tree.root_node

        symbols: list[ExtractedSymbol] = []
        docstrings: list[ExtractedDocstring] = []
        comments: list[ExtractedComment] = []
        imports: list[ExtractedImport] = []

        # First pass: extract top-level constructs
        self._extract_top_level(root, source, symbols, imports)

        # Extract all comments
        symbol_ranges = [(s.name, s.start_line, s.end_line) for s in symbols]
        self._extract_comments(root, source, comments, symbol_ranges)

        # Extract docstrings: comments immediately before symbols
        self._extract_docstrings(root, source, symbols, docstrings)

        # Second pass: extract references within function bodies
        references = self._extract_references(root, source, symbols)

        return ParseResult(
            symbols=symbols,
            docstrings=docstrings,
            comments=comments,
            imports=imports,
            references=references,
        )

    def _extract_top_level(
        self,
        root,
        source: bytes,
        symbols: list[ExtractedSymbol],
        imports: list[ExtractedImport],
    ) -> None:
        """Extract symbols and imports from the translation unit."""
        for child in root.children:
            if child.type == "function_definition":
                self._handle_function_definition(child, source, symbols)
            elif child.type == "declaration":
                self._handle_declaration(child, source, symbols)
            elif child.type == "type_definition":
                self._handle_type_definition(child, source, symbols)
            elif child.type == "preproc_include":
                self._handle_include(child, source, imports)
            elif child.type == "preproc_def":
                self._handle_preproc_def(child, source, symbols)
            elif child.type == "preproc_function_def":
                self._handle_preproc_function_def(child, source, symbols)
            elif child.type == "enum_specifier":
                # Standalone enum at file scope (rare but possible)
                self._handle_enum(child, source, symbols)
            elif child.type == "struct_specifier":
                self._handle_struct(child, source, symbols)

    def _handle_function_definition(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Extract a function definition symbol."""
        name = self._function_name(node, source)
        if name is None:
            return
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        body = node.child_by_field_name("body")
        if body is not None:
            sig_bytes = source[node.start_byte:body.start_byte]
            signature = sig_bytes.decode("utf-8", errors="replace").rstrip()
        else:
            signature = node_text(node, source)
        symbols.append(ExtractedSymbol(
            name=name,
            kind="function",
            start_line=start_line,
            end_line=end_line,
            signature=signature,
        ))

    def _handle_declaration(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Handle a file-scope declaration (variable, forward decl, or struct/enum def)."""
        # Check for struct/union/enum definitions embedded in a declaration
        for child in node.children:
            if child.type == "struct_specifier" and child.child_by_field_name("body") is not None:
                self._handle_struct(child, source, symbols)
            elif child.type == "enum_specifier" and child.child_by_field_name("body") is not None:
                self._handle_enum(child, source, symbols)

        # Check for function forward declarations vs variable declarations
        for child in node.children:
            if child.type == "function_declarator":
                name = self._declarator_name(child, source)
                if name is not None:
                    symbols.append(ExtractedSymbol(
                        name=name,
                        kind="declaration",
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        signature=node_text(node, source).rstrip(";").strip(),
                    ))
                return
            if child.type in ("init_declarator", "identifier"):
                # Could be a variable or a declarator with function_declarator inside
                if child.type == "init_declarator":
                    decl = child.child_by_field_name("declarator")
                    if decl is not None and decl.type == "function_declarator":
                        name = self._declarator_name(decl, source)
                        if name is not None:
                            symbols.append(ExtractedSymbol(
                                name=name,
                                kind="declaration",
                                start_line=node.start_point[0] + 1,
                                end_line=node.end_point[0] + 1,
                                signature=node_text(node, source).rstrip(";").strip(),
                            ))
                        return
                name = self._declarator_name(child, source)
                if name is not None:
                    symbols.append(ExtractedSymbol(
                        name=name,
                        kind="variable",
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        signature=node_text(node, source).rstrip(";").strip(),
                    ))
                return
            if child.type == "pointer_declarator":
                inner = child
                while inner.type == "pointer_declarator":
                    d = inner.child_by_field_name("declarator")
                    if d is None:
                        break
                    inner = d
                if inner.type == "function_declarator":
                    name = self._declarator_name(inner, source)
                    if name is not None:
                        symbols.append(ExtractedSymbol(
                            name=name,
                            kind="declaration",
                            start_line=node.start_point[0] + 1,
                            end_line=node.end_point[0] + 1,
                            signature=node_text(node, source).rstrip(";").strip(),
                        ))
                    return
                name = self._declarator_name(child, source)
                if name is not None:
                    symbols.append(ExtractedSymbol(
                        name=name,
                        kind="variable",
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        signature=node_text(node, source).rstrip(";").strip(),
                    ))
                return

    def _handle_type_definition(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Handle a typedef (struct, enum, function pointer, or plain type alias)."""
        # The typedef name is the last type_identifier or identifier before ';'
        name = None
        for child in reversed(node.children):
            if child.type == "type_identifier":
                name = node_text(child, source)
                break
            if child.type == "function_declarator":
                name = self._declarator_name(child, source)
                break
            if child.type == "pointer_declarator":
                name = self._declarator_name(child, source)
                break
            if child.type == "array_declarator":
                name = self._declarator_name(child, source)
                break
        if name is None:
            return
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        signature = node_text(node, source).rstrip(";").strip()
        symbols.append(ExtractedSymbol(
            name=name,
            kind="typedef",
            start_line=start_line,
            end_line=end_line,
            signature=signature,
        ))

    def _handle_struct(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Handle a struct/union specifier with a body (definition, not just forward ref)."""
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return  # Anonymous struct
        name = node_text(name_node, source)
        body = node.child_by_field_name("body")
        if body is None:
            return  # Forward reference, not a definition
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        kind = "union" if node.type == "union_specifier" else "struct"
        sig_bytes = source[node.start_byte:body.start_byte]
        signature = sig_bytes.decode("utf-8", errors="replace").rstrip()
        symbols.append(ExtractedSymbol(
            name=name,
            kind=kind,
            start_line=start_line,
            end_line=end_line,
            signature=signature,
        ))

    def _handle_enum(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Handle an enum specifier with a body."""
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return  # Anonymous enum
        name = node_text(name_node, source)
        body = node.child_by_field_name("body")
        if body is None:
            return
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1
        sig_bytes = source[node.start_byte:body.start_byte]
        signature = sig_bytes.decode("utf-8", errors="replace").rstrip()
        symbols.append(ExtractedSymbol(
            name=name,
            kind="enum",
            start_line=start_line,
            end_line=end_line,
            signature=signature,
        ))

    def _handle_include(
        self, node, source: bytes, imports: list[ExtractedImport],
    ) -> None:
        """Handle #include directive."""
        for child in node.children:
            if child.type == "system_lib_string":
                # <stdio.h> → system include
                path = node_text(child, source)
                # Strip angle brackets
                path = path.strip("<>")
                imports.append(ExtractedImport(
                    module=path,
                    names=[],
                    is_relative=False,
                    level=0,
                ))
                return
            if child.type == "string_literal":
                # "myheader.h" → local include
                path = node_text(child, source)
                path = path.strip('"')
                imports.append(ExtractedImport(
                    module=path,
                    names=[],
                    is_relative=True,
                    level=0,
                ))
                return

    def _handle_preproc_def(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Handle #define NAME value."""
        for child in node.children:
            if child.type == "identifier":
                name = node_text(child, source)
                symbols.append(ExtractedSymbol(
                    name=name,
                    kind="macro",
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    signature=node_text(node, source),
                ))
                return

    def _handle_preproc_function_def(
        self, node, source: bytes, symbols: list[ExtractedSymbol],
    ) -> None:
        """Handle #define NAME(args) body."""
        for child in node.children:
            if child.type == "identifier":
                name = node_text(child, source)
                symbols.append(ExtractedSymbol(
                    name=name,
                    kind="macro",
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    signature=node_text(node, source),
                ))
                return

    # -- Comments and Docstrings --

    def _extract_comments(
        self,
        root,
        source: bytes,
        comments: list[ExtractedComment],
        symbol_ranges: list[tuple[str, int, int]],
    ) -> None:
        """Walk the tree and collect all comment nodes."""
        self._walk_for_comments(root, source, comments, symbol_ranges)

    def _walk_for_comments(
        self,
        node,
        source: bytes,
        comments: list[ExtractedComment],
        symbol_ranges: list[tuple[str, int, int]],
    ) -> None:
        if node.type == "comment":
            text = node_text(node, source)
            line = node.start_point[0] + 1
            stripped = _strip_c_comment(text)
            kind, is_rationale = classify_comment_content(stripped)
            symbols_for_lookup = [
                ExtractedSymbol(name=name, kind="", start_line=start, end_line=end)
                for name, start, end in symbol_ranges
            ]
            enclosing = find_enclosing_symbol_by_line(line, symbols_for_lookup)
            comments.append(ExtractedComment(
                line=line,
                content=text,
                kind=kind,
                is_rationale=is_rationale,
                symbol_name=enclosing,
            ))
        for child in node.children:
            self._walk_for_comments(child, source, comments, symbol_ranges)

    def _extract_docstrings(
        self,
        root,
        source: bytes,
        symbols: list[ExtractedSymbol],
        docstrings: list[ExtractedDocstring],
    ) -> None:
        """Extract comments immediately preceding symbol definitions as docstrings."""
        children = root.children
        for i, child in enumerate(children):
            if child.type != "comment":
                continue
            # Look ahead: is the next non-comment sibling a symbol definition?
            next_node = None
            for j in range(i + 1, len(children)):
                if children[j].type == "comment":
                    continue
                next_node = children[j]
                break
            if next_node is None:
                continue
            if next_node.type not in (
                "function_definition", "declaration", "type_definition",
                "enum_specifier", "struct_specifier",
            ):
                continue
            # Check adjacency: comment must end on the line before the definition starts
            comment_end_line = child.end_point[0]
            def_start_line = next_node.start_point[0]
            if def_start_line - comment_end_line > 1:
                continue
            # Find the symbol name this docstring belongs to
            symbol_name = self._symbol_name_for_node(next_node, source)
            if symbol_name is None:
                continue
            text = node_text(child, source)
            content = _strip_c_comment(text)
            fmt = _detect_docstring_format(content)
            docstrings.append(ExtractedDocstring(
                content=content,
                format=fmt,
                symbol_name=symbol_name,
                line=child.start_point[0] + 1,
            ))

    def _symbol_name_for_node(self, node, source: bytes) -> str | None:
        """Get the primary symbol name for a top-level AST node."""
        if node.type == "function_definition":
            return self._function_name(node, source)
        if node.type == "type_definition":
            for child in reversed(node.children):
                if child.type == "type_identifier":
                    return node_text(child, source)
                if child.type in ("function_declarator", "pointer_declarator", "array_declarator"):
                    return self._declarator_name(child, source)
            return None
        if node.type in ("struct_specifier", "union_specifier", "enum_specifier"):
            name_node = node.child_by_field_name("name")
            return node_text(name_node, source) if name_node is not None else None
        if node.type == "declaration":
            for child in node.children:
                if child.type == "function_declarator":
                    return self._declarator_name(child, source)
                if child.type in ("identifier", "init_declarator"):
                    return self._declarator_name(child, source)
                if child.type == "pointer_declarator":
                    return self._declarator_name(child, source)
            return None
        return None

    # -- References --

    def _extract_references(
        self,
        root,
        source: bytes,
        symbols: list[ExtractedSymbol],
    ) -> list[ExtractedReference]:
        """Extract function call references within function bodies."""
        references: list[ExtractedReference] = []
        symbol_names = {s.name for s in symbols}
        for child in root.children:
            if child.type == "function_definition":
                caller = self._function_name(child, source)
                if caller is None:
                    continue
                body = child.child_by_field_name("body")
                if body is None:
                    continue
                seen: set[tuple[str, str]] = set()
                self._scan_for_calls(body, source, caller, symbol_names, references, seen)
        return references

    def _scan_for_calls(
        self,
        node,
        source: bytes,
        caller: str,
        symbol_names: set[str],
        references: list[ExtractedReference],
        seen: set[tuple[str, str]],
    ) -> None:
        """Recursively scan for call_expression nodes."""
        if node.type == "call_expression":
            func_node = node.child_by_field_name("function")
            if func_node is not None and func_node.type == "identifier":
                callee = node_text(func_node, source)
                if callee in symbol_names and callee != caller:
                    key = (caller, callee)
                    if key not in seen:
                        seen.add(key)
                        references.append(ExtractedReference(
                            caller_symbol=caller,
                            callee_symbol=callee,
                            reference_kind="call",
                        ))
        for child in node.children:
            self._scan_for_calls(child, source, caller, symbol_names, references, seen)

    # -- Helpers --

    def _function_name(self, node, source: bytes) -> str | None:
        """Extract the function name from a function_definition node."""
        declarator = node.child_by_field_name("declarator")
        if declarator is None:
            return None
        return self._declarator_name(declarator, source)

    def _declarator_name(self, declarator, source: bytes) -> str | None:
        """Recursively extract the identifier from a declarator chain."""
        if declarator.type == "identifier":
            return node_text(declarator, source)
        if declarator.type == "type_identifier":
            return node_text(declarator, source)
        if declarator.type == "init_declarator":
            inner = declarator.child_by_field_name("declarator")
            if inner is not None:
                return self._declarator_name(inner, source)
        if declarator.type in (
            "function_declarator", "pointer_declarator",
            "parenthesized_declarator", "array_declarator",
        ):
            inner = declarator.child_by_field_name("declarator")
            if inner is not None:
                return self._declarator_name(inner, source)
        # Fallback: find first identifier child
        for child in declarator.children:
            if child.type == "identifier":
                return node_text(child, source)
        return None
