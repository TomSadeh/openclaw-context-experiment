"""Deterministic item extraction from KB sections.

Segments KB section content into contiguous, non-overlapping items
(code blocks vs prose regions).  Each line belongs to exactly one item.

The deterministic pass handles high-confidence boundaries:
  - Complete programs (#include → closing } + prose transition)
  - Function definitions (/* comment */ + signature + body)
  - Standalone code snippets on their own lines

Ambiguous regions are marked needs_review=True for a later Gemini pass.

Item types:
  - complete_program:  full compilable example with main()
  - function_definition: complete function with body
  - code_snippet: standalone code fragment (1+ lines, not a full function)
  - declaration: type/variable declaration example
  - prototype: function prototype/signature without body
  - explanation: prose explaining a concept (inline code refs stay here)
  - rule: a stated principle or requirement of C
"""

from __future__ import annotations

import dataclasses
import re


@dataclasses.dataclass
class ExtractedItem:
    """A contiguous region extracted from a KB section."""

    item_type: str
    start_line: int  # 0-indexed into section content lines
    end_line: int  # exclusive
    content: str
    confidence: str  # 'deterministic' or 'needs_review'
    label: str | None = None  # short description (filled by Gemini later)
    curation_status: str = "pending"
    knowledge_role: str | None = None  # e.g. 'api_fact', 'example', 'background'
    topic_key: str | None = None  # e.g. 'c.stdlib.malloc'


# ---------------------------------------------------------------------------
# Heuristics for line classification
# ---------------------------------------------------------------------------

# Preprocessor directive that starts a code block
_RE_INCLUDE = re.compile(r"^#include\s*[<\"]")
_RE_DEFINE = re.compile(r"^#define\s+\w+")

# C function signature: type + name + (
# Matches: int main(), void squeeze(char s[], int c), static int foo(void)
_RE_FUNC_SIG = re.compile(
    r"^(?:static\s+|extern\s+)?"
    r"(?:(?:unsigned|signed|const|volatile|struct|enum|union)\s+)*"
    r"(?:void|int|char|float|double|long|short|unsigned|signed|size_t|ssize_t|FILE)"
    r"(?:\s*\*)*"
    r"\s+\w+\s*\(",
)

# Simpler pattern for main()
_RE_MAIN = re.compile(r"^main\s*\(")

# C comment start on its own line
_RE_COMMENT_START = re.compile(r"^/\*")
_RE_COMMENT_END = re.compile(r"\*/$")

# Line is a closing brace (possibly with trailing comment)
_RE_CLOSE_BRACE = re.compile(r"^\}\s*(/\*.*\*/\s*)?;?\s*$")

# Prose line: starts with a capital letter and looks like a sentence
# Excludes lines that start with C keywords/types
_C_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while",
    "FILE", "NULL", "EOF", "BUFSIZ", "MAXLINE", "NKEYS",
})


def _is_prose_line(line: str) -> bool:
    """Heuristic: does this line look like English prose?"""
    stripped = line.strip()
    if not stripped:
        return True  # blank lines are neutral, treated as prose
    # Must start with a letter
    if not stripped[0].isalpha():
        return False
    # Should look like a sentence: has spaces
    if " " not in stripped:
        return False
    # Should not end with ; or { or }
    if stripped.rstrip().endswith((";", "{", "}")):
        return False
    # Count English-like words (all alpha, 3+ chars, lowercase)
    words = stripped.split()
    english_words = sum(
        1 for w in words
        if w.rstrip(".,;:()\"'").isalpha()
        and w.rstrip(".,;:()\"'").islower()
        and len(w.rstrip(".,;:()\"'")) >= 3
    )
    # If the line has several English words, it's prose regardless of
    # whether the first word is a C keyword
    if english_words >= 4:
        return True
    # First word is a C keyword and not enough English words — likely code
    first_word = stripped.split()[0].rstrip(".,;:()")
    if first_word in _C_KEYWORDS:
        return False
    # Enough words to be a sentence
    if len(words) >= 3:
        return True
    return False


def _is_code_line(line: str) -> bool:
    """Heuristic: does this line look like C code?"""
    stripped = line.strip()
    if not stripped:
        return False
    # Preprocessor — must look like an actual directive, not prose mentioning one.
    # #include needs < or " after it; #define needs an identifier; others are short.
    # If it starts with # but isn't a real directive, it's prose about preprocessing.
    if stripped.startswith("#"):
        if _RE_INCLUDE.match(stripped) or _RE_DEFINE.match(stripped):
            return True
        if re.match(
            r"^#\s*(?:if|ifdef|ifndef|else|elif|endif|undef|pragma|error|warning)\b",
            stripped,
        ):
            return True
        return False  # starts with # but not a real directive
    # Ends with ; or { or } (strong code signal)
    if stripped.endswith((";", "{", "}")):
        # Reject lines that are clearly prose with a trailing semicolon/brace
        # e.g. "to print this sequence of characters;"
        words = stripped.split()
        if len(words) > 4:
            # Count words that look like English (all alpha, lowercase, 3+ chars)
            english_words = sum(
                1 for w in words
                if w.rstrip(".,;:()").isalpha()
                and w.rstrip(".,;:()").islower()
                and len(w.rstrip(".,;:()")) >= 3
            )
            if english_words >= 3:
                return False  # prose sentence, not code
        return True
    # C comment
    if stripped.startswith("/*") or stripped.startswith("//"):
        return True
    # Continuation of multi-line C comment (starts with *)
    if stripped.startswith("*") and not stripped[0].isalpha():
        return True
    # Opening/closing brace
    if stripped in ("{", "}"):
        return True
    # Assignment or comparison operators — but not in prose
    if re.search(r"[=!<>]=|[+\-*/]=|\+\+|--|->|<<|>>", stripped):
        # Reject if the line has too many regular words (prose with operators)
        alpha_words = [w for w in stripped.split() if w.isalpha() and len(w) > 2]
        if len(alpha_words) > 3:
            return False
        # Reject em-dashes (--) in prose: "character--a single byte"
        if re.search(r"\w--\w", stripped):
            return False
        return True
    # Function call pattern: word(
    if re.search(r"\w+\s*\(", stripped) and not _is_prose_line(stripped):
        return True
    return False


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

def _find_matching_close_brace(lines: list[str], start: int) -> int | None:
    """Find the line index of the } that closes the code block starting at start.

    Tracks brace depth.  Returns None if no matching close found.
    """
    depth = 0
    for i in range(start, len(lines)):
        stripped = lines[i].strip()
        depth += stripped.count("{") - stripped.count("}")
        if depth <= 0 and "{" in "".join(lines[start:i + 1]):
            return i
    return None


def _scan_comment_block(lines: list[str], start: int) -> int:
    """If lines[start] begins a /* comment, return the end line (inclusive).

    If lines[start] is not a comment start, returns start.
    """
    stripped = lines[start].strip()
    if not stripped.startswith("/*"):
        return start
    # Single-line comment
    if "*/" in stripped:
        return start
    # Multi-line: scan for */
    for i in range(start + 1, len(lines)):
        if "*/" in lines[i]:
            return i
    return start  # unterminated — treat as single line


def extract_items(content: str, *, section_path: str = "") -> list[ExtractedItem]:
    """Segment section content into contiguous items.

    Returns a list of ExtractedItem covering every line of content.
    No gaps, no overlaps.
    """
    lines = content.split("\n")
    n = len(lines)
    if n == 0:
        return []

    items: list[ExtractedItem] = []
    i = 0

    while i < n:
        stripped = lines[i].strip()

        # --- Try to detect a code block start ---
        code_start = _try_code_block_start(lines, i)
        if code_start is not None:
            # First, flush any accumulated prose before this code block
            # (handled by the else branch below on previous iterations)

            start_i, end_i, item_type, confidence = code_start
            code_content = "\n".join(lines[start_i:end_i])
            items.append(ExtractedItem(
                item_type=item_type,
                start_line=start_i,
                end_line=end_i,
                content=code_content,
                confidence=confidence,
            ))
            i = end_i
            continue

        # --- Prose: accumulate until we hit a code block ---
        prose_start = i
        i += 1
        while i < n:
            if _try_code_block_start(lines, i) is not None:
                break
            i += 1
        prose_content = "\n".join(lines[prose_start:i])
        # Only create an item if there's non-empty content
        if prose_content.strip():
            items.append(ExtractedItem(
                item_type="explanation",
                start_line=prose_start,
                end_line=i,
                content=prose_content,
                confidence="deterministic",
            ))

    # Post-process: refine item types
    _refine_item_types(items)

    return items


def _try_code_block_start(
    lines: list[str], i: int,
) -> tuple[int, int, str, str] | None:
    """Try to detect a code block starting at line i.

    Returns (start_line, end_line_exclusive, item_type, confidence) or None.
    """
    n = len(lines)
    stripped = lines[i].strip()

    # 1. #include or #define — likely starts a program or code block
    if _RE_INCLUDE.match(stripped) or (
        _RE_DEFINE.match(stripped)
        and (i == 0 or not _is_code_line(lines[i - 1].strip()))
    ):
        # Verify the next non-blank line is also code, not prose.
        # An #include that's immediately followed by prose like "tells the
        # compiler to include information..." is an inline reference, not
        # the start of a code block.
        peek = i + 1
        while peek < n and not lines[peek].strip():
            peek += 1
        if peek < n and _is_prose_line(lines[peek]) and not _is_code_line(lines[peek]):
            return None  # inline #include in prose
        return _scan_code_block_forward(lines, i)

    # 2. /* comment */ potentially followed by function definition
    if stripped.startswith("/*"):
        comment_end = _scan_comment_block(lines, i)
        # Look ahead past the comment for a function signature
        next_code = comment_end + 1
        while next_code < n and not lines[next_code].strip():
            next_code += 1
        if next_code < n:
            next_stripped = lines[next_code].strip()
            if _RE_FUNC_SIG.match(next_stripped) or _RE_MAIN.match(next_stripped):
                # Comment + function definition — scan to closing brace
                close = _find_matching_close_brace(lines, next_code)
                if close is not None:
                    return (i, close + 1, "function_definition", "deterministic")
        # Standalone comment before code — check if next non-empty line is code
        if next_code < n and _is_code_line(lines[next_code]):
            return _scan_code_block_forward(lines, i)
        return None

    # 3. Function signature on its own (no leading comment)
    if _RE_FUNC_SIG.match(stripped) or _RE_MAIN.match(stripped):
        # Check that previous line is prose or blank (not mid-code)
        if i > 0 and _is_code_line(lines[i - 1]):
            return None  # we're inside an already-detected block
        close = _find_matching_close_brace(lines, i)
        if close is not None:
            return (i, close + 1, "function_definition", "deterministic")
        # No closing brace — might be a prototype
        # Scan forward for the semicolon end
        if ";" in stripped:
            return (i, i + 1, "prototype", "deterministic")
        return None

    # 4. Standalone code snippet: a line that looks like code but didn't match
    #    the patterns above.  Only trigger if previous line is prose/blank and
    #    the line has strong code signals.
    if (
        _is_code_line(stripped)
        and not _is_prose_line(lines[i])
        and (i == 0 or _is_prose_line(lines[i - 1]) or not lines[i - 1].strip())
    ):
        # Scan forward to find the end of this snippet
        end = i + 1
        while end < n:
            end_stripped = lines[end].strip()
            if not end_stripped:
                # Blank line — check if next non-blank is prose
                peek = end + 1
                while peek < n and not lines[peek].strip():
                    peek += 1
                if peek >= n or _is_prose_line(lines[peek]):
                    break
                end = peek
                continue
            if _is_code_line(end_stripped):
                end += 1
            else:
                break

        snippet_content = "\n".join(lines[i:end])
        # Skip tiny snippets that are likely just section headers or noise
        if len(snippet_content.strip()) < 3:
            return None

        return (i, end, "code_snippet", "needs_review")

    return None


def _scan_code_block_forward(
    lines: list[str], start: int,
) -> tuple[int, int, str, str]:
    """Scan forward from a known code start to find the block boundary.

    Uses the } + prose transition heuristic.  Bails out if we encounter
    consecutive prose lines without having seen any braces (indicates the
    #include was a one-liner, not a multi-line code block).
    """
    n = len(lines)
    last_close_brace = None
    has_main = False
    has_open_brace = False
    consecutive_prose = 0

    i = start
    while i < n:
        stripped = lines[i].strip()

        if "main(" in stripped or "main (" in stripped:
            has_main = True
        if "{" in stripped:
            has_open_brace = True

        # Track consecutive prose lines.  If we see too many prose lines
        # before encountering any braces, this wasn't a real code block
        # start — bail out early.
        if i > start and _is_prose_line(lines[i]) and stripped:
            consecutive_prose += 1
            if consecutive_prose >= 2 and not has_open_brace:
                # We've read 2+ prose lines without seeing a brace.
                # End the block at the last code line before the prose run.
                end = i - consecutive_prose + 1
                if end <= start:
                    end = start + 1
                return (start, end, "code_snippet", "needs_review")
        else:
            consecutive_prose = 0

        if _RE_CLOSE_BRACE.match(stripped):
            last_close_brace = i
            # Check if next non-blank line is prose
            peek = i + 1
            while peek < n and not lines[peek].strip():
                peek += 1
            if peek >= n or _is_prose_line(lines[peek]):
                # This is our boundary
                end = i + 1
                item_type = "complete_program" if has_main else "function_definition"
                if not has_open_brace:
                    item_type = "code_snippet"
                return (start, end, item_type, "deterministic")

        i += 1

    # No clean boundary found — use last close brace if we found one
    if last_close_brace is not None:
        end = last_close_brace + 1
        item_type = "complete_program" if has_main else "code_snippet"
        return (start, end, item_type, "needs_review")

    # No close brace at all — scan until prose resumes
    end = start + 1
    while end < n:
        if _is_prose_line(lines[end]) and lines[end].strip():
            break
        end += 1

    return (start, end, "code_snippet", "needs_review")


def _refine_item_types(items: list[ExtractedItem]) -> None:
    """Post-process pass: refine item types based on content analysis."""
    for item in items:
        if item.item_type == "explanation":
            continue

        content = item.content

        # Upgrade code_snippet to complete_program if it has main()
        if item.item_type == "code_snippet" and re.search(r"\bmain\s*\(", content):
            if "{" in content and "}" in content:
                item.item_type = "complete_program"

        # Downgrade function_definition to prototype if no body
        if item.item_type == "function_definition":
            if "{" not in content:
                item.item_type = "prototype"

        # Detect declarations: type + variable + ;  with no function body
        if item.item_type == "code_snippet":
            lines = [l.strip() for l in content.split("\n") if l.strip()]
            if len(lines) <= 3 and all("(" not in l for l in lines):
                if all(l.endswith(";") or l.endswith(",") for l in lines):
                    item.item_type = "declaration"


# ---------------------------------------------------------------------------
# Convenience: run on a full section and produce a summary
# ---------------------------------------------------------------------------

def extract_items_summary(content: str, section_path: str = "") -> str:
    """Extract items and return a human-readable summary for inspection."""
    items = extract_items(content, section_path=section_path)
    parts = []
    for idx, item in enumerate(items):
        lines_desc = f"L{item.start_line}-{item.end_line - 1}"
        confidence_tag = "" if item.confidence == "deterministic" else " [REVIEW]"
        # Show first 80 chars of content as preview
        preview = item.content.replace("\n", " ")[:80]
        parts.append(
            f"  [{idx}] {item.item_type}{confidence_tag} ({lines_desc}): {preview}"
        )
    return "\n".join(parts)
