"""Knowledge base indexer: parse sources and write the shared KB database."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import time
from pathlib import Path

from clean_room_agent.db.connection import get_connection
from clean_room_agent.db.kb_queries import (
    delete_ref_sections_for_source,
    insert_ref_section,
    insert_ref_section_metadata,
    refresh_kb_manifest,
    upsert_ref_source,
)
from clean_room_agent.db.raw_queries import insert_audit_event
from clean_room_agent.knowledge_base.metadata import extract_metadata
from clean_room_agent.knowledge_base.models import (
    RefSection,
    make_section_key,
)

logger = logging.getLogger(__name__)


SOURCE_REGISTRY: dict[str, dict] = {
    "knr2": {
        "format": "text",
        "type": "book",
        "language": "c",
        "file": "knr2_clean.txt",
    },
    "cert_c": {
        "format": "markdown",
        "type": "coding_standard",
        "language": "c",
        "file": "cert_c_rules_index.md",
    },
    "crafting_interpreters": {
        "format": "html",
        "type": "book",
        "language": "c",
        "multi_file": True,
    },
    "cppreference": {
        "format": "html",
        "type": "api_reference",
        "language": "c",
        "subdir": "reference/en/c",
    },
    "modern_c": {
        "format": "pdf",
        "type": "book",
        "language": "c",
        "file": "modernC.pdf",
    },
    "beej_c": {
        "format": "pdf",
        "type": "guide",
        "language": "c",
        "file": "bgc.pdf",
    },
    "beej_network": {
        "format": "pdf",
        "type": "guide",
        "language": "c",
        "file": "bgnet.pdf",
    },
    "ostep": {
        "format": "pdf",
        "type": "book",
        "language": "c",
        "multi_file": True,
    },
}


@dataclasses.dataclass
class KBIndexResult:
    """Result of indexing KB reference sources."""

    sources_indexed: int = 0
    sections_total: int = 0
    kb_build_id: str = ""
    errors: list[str] = dataclasses.field(default_factory=list)
    duration_ms: int = 0


def index_knowledge_base(
    kb_path: Path,
    repo_path: Path,
    sources: list[str] | None = None,
) -> KBIndexResult:
    """Index knowledge base reference sources into the shared KB DB."""
    start = time.monotonic()
    result = KBIndexResult()

    raw_conn = get_connection("raw", repo_path=repo_path)
    kb_conn = get_connection("kb", repo_path=repo_path)

    source_names = sources or list(SOURCE_REGISTRY.keys())

    try:
        for name in source_names:
            if name not in SOURCE_REGISTRY:
                result.errors.append(f"Unknown source: {name}")
                insert_audit_event(
                    raw_conn,
                    "kb_indexer",
                    "unknown_source",
                    item_path=name,
                    detail="Not in SOURCE_REGISTRY",
                )
                raw_conn.commit()
                continue

            config = SOURCE_REGISTRY[name]
            source_dir = kb_path / name

            if not source_dir.exists():
                result.errors.append(f"Source directory not found: {source_dir}")
                insert_audit_event(
                    raw_conn,
                    "kb_indexer",
                    "missing_directory",
                    item_path=str(source_dir),
                    detail=f"Source {name} directory not found",
                )
                raw_conn.commit()
                continue

            try:
                sections = _parse_source(name, config, source_dir)
            except Exception as e:
                raise RuntimeError(f"Failed to parse source {name}: {e}") from e

            if not sections:
                logger.info("No sections parsed for source %s", name)
                insert_audit_event(
                    raw_conn,
                    "kb_indexer",
                    "empty_parse",
                    item_path=name,
                    detail="Parser returned no sections",
                )
                raw_conn.commit()
                continue

            try:
                n_sections, kb_build_id = _insert_source(
                    name,
                    config,
                    sections,
                    kb_path,
                    kb_conn,
                )
                result.sources_indexed += 1
                result.sections_total += n_sections
                result.kb_build_id = kb_build_id
                logger.info("Indexed %s: %d sections", name, n_sections)
            except Exception as e:
                raise RuntimeError(f"Failed to insert source {name}: {e}") from e

        result.duration_ms = int((time.monotonic() - start) * 1000)
        return result
    finally:
        kb_conn.close()
        raw_conn.close()


def _parse_source(
    name: str,
    config: dict,
    source_dir: Path,
) -> list[RefSection]:
    """Parse a source using the appropriate parser."""
    fmt = config["format"]

    if fmt == "text":
        from clean_room_agent.knowledge_base.text_parser import parse_knr2

        file_path = source_dir / config["file"]
        text = file_path.read_text(encoding="utf-8", errors="replace")
        return parse_knr2(text)

    if fmt == "markdown":
        from clean_room_agent.knowledge_base.markdown_parser import parse_cert_c

        file_path = source_dir / config["file"]
        text = file_path.read_text(encoding="utf-8")
        return parse_cert_c(text)

    if fmt == "html":
        if name == "crafting_interpreters":
            from clean_room_agent.knowledge_base.html_parser import (
                parse_crafting_interpreters,
            )

            return parse_crafting_interpreters(source_dir)

        if name == "cppreference":
            from clean_room_agent.knowledge_base.html_parser import (
                parse_cppreference,
            )

            subdir = config.get("subdir", "")
            ref_dir = source_dir / subdir if subdir else source_dir
            return parse_cppreference(ref_dir)

    if fmt == "pdf":
        return _parse_pdf_source(name, config, source_dir)

    raise ValueError(f"Unknown format {fmt!r} for source {name!r}")


def _parse_pdf_source(
    name: str,
    config: dict,
    source_dir: Path,
) -> list[RefSection]:
    """Parse PDF sources by converting to markdown first."""
    import subprocess
    import sys
    import tempfile

    from clean_room_agent.knowledge_base.markdown_parser import parse_pdf_markdown

    all_sections: list[RefSection] = []

    if config.get("multi_file"):
        pdf_files = sorted(source_dir.glob("*.pdf"))
    else:
        pdf_files = [source_dir / config["file"]]

    for pdf_file in pdf_files:
        if not pdf_file.exists():
            logger.warning("PDF file not found: %s", pdf_file)
            continue

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "opendataloader_pdf",
                        str(pdf_file),
                        "--format",
                        "markdown",
                        "--output-dir",
                        tmpdir,
                    ],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
            except FileNotFoundError:
                raise RuntimeError(
                    "opendataloader-pdf not installed. "
                    "Install it to index PDF sources: pip install opendataloader-pdf"
                )
            except subprocess.CalledProcessError as e:
                logger.warning(
                    "opendataloader-pdf failed for %s: %s",
                    pdf_file.name,
                    e.stderr.decode(errors="replace")[:500],
                )
                continue

            md_files = list(Path(tmpdir).glob("*.md"))
            if not md_files:
                logger.warning(
                    "No markdown output from opendataloader-pdf for %s",
                    pdf_file.name,
                )
                continue

            md_text = md_files[0].read_text(encoding="utf-8", errors="replace")
            sections = parse_pdf_markdown(md_text, source_file=pdf_file.name)
            all_sections.extend(sections)

    return all_sections


def _insert_source(
    name: str,
    config: dict,
    sections: list[RefSection],
    kb_path: Path,
    conn,
) -> tuple[int, str]:
    """Insert parsed sections into the shared KB DB."""
    try:
        source_id = upsert_ref_source(
            conn,
            name=name,
            source_type=config["type"],
            source_language=config["language"],
            path=str(kb_path / name),
            format_=config["format"],
        )

        delete_ref_sections_for_source(conn, source_id)

        section_id_map: dict[str, int] = {}

        for section in sections:
            content_hash = hashlib.sha256(section.content.encode("utf-8")).hexdigest()[:16]
            parent_id = section_id_map.get(section.parent_section_path)
            section_key = make_section_key(name, section.section_path)

            section_id = insert_ref_section(
                conn,
                source_id=source_id,
                section_key=section_key,
                title=section.title,
                section_path=section.section_path,
                content=section.content,
                content_hash=content_hash,
                size_bytes=len(section.content.encode("utf-8")),
                section_type=section.section_type,
                ordering=section.ordering,
                parent_section_id=parent_id,
                source_file=section.source_file,
                start_line=section.start_line,
                end_line=section.end_line,
            )
            section_id_map[section.section_path] = section_id

            meta = extract_metadata(section.title, section.content)
            insert_ref_section_metadata(
                conn,
                section_id=section_id,
                domain=meta.domain,
                concepts=meta.concepts,
                c_standard=meta.c_standard,
                header=meta.header,
                related_functions=meta.related_functions,
            )

        kb_build_id = refresh_kb_manifest(
            conn,
            extractor_versions={
                "kb_indexer": "v1",
                "kb_metadata": "v1",
            },
        )
        conn.commit()
        return len(sections), kb_build_id
    except Exception:
        conn.rollback()
        raise
