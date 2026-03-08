"""Dataclasses for query API results."""

from dataclasses import dataclass, field


@dataclass
class File:
    id: int
    repo_id: int
    path: str
    language: str
    content_hash: str
    size_bytes: int
    file_source: str = "project"


@dataclass
class Symbol:
    id: int
    file_id: int
    name: str
    kind: str
    start_line: int
    end_line: int
    signature: str | None = None
    parent_symbol_id: int | None = None


@dataclass
class Docstring:
    id: int
    file_id: int
    content: str
    format: str | None = None
    parsed_fields: str | None = None
    symbol_id: int | None = None


@dataclass
class Comment:
    id: int
    file_id: int
    line: int
    content: str
    kind: str | None = None
    is_rationale: bool = False
    symbol_id: int | None = None


@dataclass
class Dependency:
    id: int
    source_file_id: int
    target_file_id: int
    kind: str


@dataclass
class FileMetadata:
    file_id: int
    purpose: str | None = None
    module: str | None = None
    domain: str | None = None
    concepts: str | None = None
    public_api_surface: str | None = None
    complexity_notes: str | None = None


@dataclass
class RefItem:
    id: int
    section_id: int
    source_id: int
    section_key: str
    item_key: str
    item_type: str
    start_line: int
    end_line: int
    content: str
    confidence: str
    label: str | None = None
    needs_review: int = 0
    curation_status: str = ""
    curated_by: str | None = None
    curated_at: str | None = None
    ordering: int = 0
    domain: str = ""
    knowledge_role: str = ""
    topic_key: str = ""
    provenance_title: str = ""
    provenance_path: str = ""
    runtime_ready: int = 0


@dataclass
class AdapterInfo:
    id: int
    stage_name: str
    base_model: str
    model_tag: str
    version: int
    performance_notes: str | None = None
    deployed_at: str = ""


@dataclass
class KBManifest:
    id: int
    schema_version: int
    kb_build_id: str
    source_catalog_json: str
    extractor_versions_json: str
    built_at: str
    authority_policy_version: str | None = None
    authority_manifest_hash: str | None = None
    overlap_curation_version: str | None = None
    topic_taxonomy_version: str | None = None
    topic_taxonomy_hash: str | None = None


@dataclass
class KBSourceProfile:
    source_id: int
    source_name: str
    source_type: str
    source_language: str
    default_authority_band: str
    default_priority_rank: int
    usage_mode: str
    notes: str | None = None


@dataclass
class KBSection:
    id: int
    source_id: int
    section_key: str
    title: str
    section_path: str
    content: str
    content_hash: str
    size_bytes: int
    section_type: str
    parent_section_id: int | None = None
    source_file: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    ordering: int = 0
    source_name: str | None = None
    source_type: str | None = None
    source_language: str | None = None
    domain: str | None = None
    concepts: str | None = None
    c_standard: str | None = None
    header: str | None = None
    related_functions: str | None = None


@dataclass
class KBItemRecord:
    id: int
    section_id: int
    source_id: int
    section_key: str
    item_key: str
    item_type: str
    start_line: int
    end_line: int
    content: str
    confidence: str
    label: str | None = None
    needs_review: int = 0
    curation_status: str = ""
    curated_by: str | None = None
    curated_at: str | None = None
    ordering: int = 0
    domain: str = ""
    knowledge_role: str = ""
    topic_key: str = ""
    provenance_title: str = ""
    provenance_path: str = ""
    runtime_ready: int = 0
    authority_band: str = ""
    priority_rank: int = 0
    overlap_role: str = "canonical"
    cluster_key: str | None = None
    preferred_item_key: str | None = None
    preferred_source_id: int | None = None
    section_type: str = ""
    source_name: str | None = None
    source_type: str | None = None
    source_language: str | None = None
    concepts: str | None = None
    c_standard: str | None = None
    header: str | None = None
    related_functions: str | None = None


@dataclass
class FileContext:
    file: File
    symbols: list[Symbol] = field(default_factory=list)
    docstrings: list[Docstring] = field(default_factory=list)
    rationale_comments: list[Comment] = field(default_factory=list)
    dependencies: list[Dependency] = field(default_factory=list)


@dataclass
class RepoOverview:
    repo_id: int
    file_count: int
    language_counts: dict[str, int] = field(default_factory=dict)
    domain_counts: dict[str, int] = field(default_factory=dict)
    most_connected_files: list[tuple[str, int]] = field(default_factory=list)
