"""TOML config loader and validation."""

import logging
import os
import tomllib
from pathlib import Path

_DEFAULT_CODING_STYLE = "development"
_DEFAULT_MAX_CUMULATIVE_DIFF_CHARS = 50_000
_SUPPORTED_PRIMARY_LANGUAGES = frozenset({"c", "python"})
_SUPPORTED_KB_LANGUAGES = frozenset({"c", "python"})
logger = logging.getLogger(__name__)


def load_config(repo_path: Path) -> dict | None:
    """Load .clean_room/config.toml. Returns None if the file doesn't exist."""
    config_file = repo_path / ".clean_room" / "config.toml"
    if not config_file.exists():
        return None
    with open(config_file, "rb") as f:
        return tomllib.load(f)


def require_config_section(config: dict | None, section: str) -> dict:
    """Extract a Required config section or raise a hard error.

    Use this for sections classified as Required per cli-and-config.md Section 4.4.
    """
    if config is None:
        raise RuntimeError(
            f"No config file found. Run 'cra init' to create .clean_room/config.toml"
        )
    value = config.get(section)
    if value is None:
        raise RuntimeError(
            f"Missing [{section}] section in .clean_room/config.toml. "
            f"Run 'cra init' to create a default config."
        )
    if not isinstance(value, dict):
        raise RuntimeError(
            f"[{section}] in config.toml must be a table, got {type(value).__name__}"
        )
    return value


def require_models_config(config: dict | None) -> dict:
    """Extract [models] section or raise a hard error."""
    if config is None:
        raise RuntimeError(
            "No config file found. Run 'cra init' to create .clean_room/config.toml"
        )
    models = config.get("models")
    if models is None:
        raise RuntimeError(
            "Missing [models] section in .clean_room/config.toml. "
            "Run 'cra init' to configure model settings."
        )
    return models


def resolve_project_language_policy(config: dict | None) -> dict:
    """Resolve optional single-language project policy.

    Returns:
        {
            "enforce_single_language": bool,
            "primary_language": "c" | "python" | None,
        }

    Raises:
        RuntimeError: on malformed [project] configuration.
    """
    if config is None:
        return {"enforce_single_language": False, "primary_language": None}

    section = config.get("project")
    if section is None:
        return {"enforce_single_language": False, "primary_language": None}
    if not isinstance(section, dict):
        raise RuntimeError(
            f"[project] in config.toml must be a table, got {type(section).__name__}"
        )

    enforce = section.get("enforce_single_language", False)
    if not isinstance(enforce, bool):
        raise RuntimeError(
            "project.enforce_single_language must be a boolean "
            f"(got {type(enforce).__name__})"
        )

    primary = section.get("primary_language")
    if primary is not None and not isinstance(primary, str):
        raise RuntimeError(
            "project.primary_language must be a string "
            f"(got {type(primary).__name__})"
        )
    if primary is not None and primary not in _SUPPORTED_PRIMARY_LANGUAGES:
        raise RuntimeError(
            "project.primary_language must be one of "
            f"{sorted(_SUPPORTED_PRIMARY_LANGUAGES)}, got {primary!r}"
        )
    if enforce and primary is None:
        raise RuntimeError(
            "project.enforce_single_language=true requires project.primary_language "
            "to be set to 'c' or 'python'."
        )

    return {
        "enforce_single_language": enforce,
        "primary_language": primary,
    }


def resolve_kb_language_selector(
    config: dict | None,
    *,
    primary_language: str | None = None,
    enforce_single_language: bool = False,
) -> set[str] | None:
    """Resolve the KB runtime language selector.

    Returns:
        `None` when KB retrieval should consider all KB languages.
        An explicit set of languages when KB retrieval should be filtered.
        The empty set when configured selector and project lock do not overlap.

    Raises:
        RuntimeError: on malformed [kb] configuration.
    """
    kb_section = None
    if config is not None:
        kb_section = config.get("kb")
        if kb_section is not None and not isinstance(kb_section, dict):
            raise RuntimeError(
                f"[kb] in config.toml must be a table, got {type(kb_section).__name__}"
            )

    configured_languages: set[str] | None = None
    if isinstance(kb_section, dict) and "languages" in kb_section:
        raw_languages = kb_section["languages"]
        if not isinstance(raw_languages, list):
            raise RuntimeError(
                "kb.languages in config.toml must be a list of language strings"
            )
        normalized: set[str] = set()
        for language in raw_languages:
            if not isinstance(language, str):
                raise RuntimeError(
                    "kb.languages entries must be strings "
                    f"(got {type(language).__name__})"
                )
            if language not in _SUPPORTED_KB_LANGUAGES:
                raise RuntimeError(
                    "kb.languages entries must be one of "
                    f"{sorted(_SUPPORTED_KB_LANGUAGES)}, got {language!r}"
                )
            normalized.add(language)
        configured_languages = normalized

    if enforce_single_language:
        if primary_language is None:
            raise RuntimeError(
                "KB language selector resolution requires primary_language "
                "when project.enforce_single_language=true."
            )
        if configured_languages is None:
            return {primary_language}
        return configured_languages & {primary_language}

    return configured_languages


def resolve_kb_database_path(
    repo_path: Path,
    config: dict | None = None,
) -> Path:
    """Resolve the shared KB database path.

    Resolution order:
    1. [kb].database in project config
    2. CRA_KB_DATABASE environment variable
    3. ~/.clean_room/kb.sqlite
    """
    if config is None:
        config = load_config(repo_path)

    kb_section = None
    if config is not None:
        kb_section = config.get("kb")
        if kb_section is not None and not isinstance(kb_section, dict):
            raise RuntimeError(
                f"[kb] in config.toml must be a table, got {type(kb_section).__name__}"
            )

    if isinstance(kb_section, dict):
        explicit = kb_section.get("database")
        if explicit is not None:
            if not isinstance(explicit, str):
                raise RuntimeError(
                    "kb.database in config.toml must be a string path"
                )
            return Path(explicit).expanduser().resolve()

    env_path = os.environ.get("CRA_KB_DATABASE")
    if env_path:
        return Path(env_path).expanduser().resolve()

    return (Path.home() / ".clean_room" / "kb.sqlite").resolve()


def create_default_config(repo_path: Path) -> Path:
    """Create a default config.toml in .clean_room/. Returns the path."""
    clean_room = repo_path / ".clean_room"
    clean_room.mkdir(parents=True, exist_ok=True)
    config_path = clean_room / "config.toml"
    if config_path.exists():
        raise FileExistsError(f"Config already exists: {config_path}")
    config_path.write_text(
        '[models]\n'
        'provider = "ollama"\n'
        'classifier = "qwen3.5:0.8b"\n'
        'coding = "qwen3.5:2b"\n'
        'reasoning = "qwen3.5:2b"\n'
        'base_url = "http://localhost:11434"\n'
        'context_window = 32768\n'
        'max_tokens = 4096\n'
        '\n'
        '# Thinking mode: OFF by default. The N-prompt pipeline curates context\n'
        '# before the model sees it -- thinking tokens are redundant retrieval at\n'
        '# inference-time prices. Enable only for A/B testing.\n'
        '# To enable: set thinking = true and use thinking model variants\n'
        '# (e.g. reasoning = "qwen3:4b-thinking-2507-q8_0")\n'
        'thinking = false\n'
        '\n'
        '# Per-role context windows (useful when classifier has smaller window)\n'
        '# [models.context_window]\n'
        '# classifier = 8192\n'
        '# coding = 32768\n'
        '# reasoning = 32768\n'
        '\n'
        '# Per-role max_tokens\n'
        '# [models.max_tokens]\n'
        '# classifier = 16\n'
        '# coding = 4096\n'
        '# reasoning = 4096\n'
        '\n'
        '[models.overrides]\n'
        '# Binary decision stages -- route to smallest capable model, cap output\n'
        '# scope = {model = "qwen3:0.6b", context_window = 8192, max_tokens = 16}\n'
        '# similarity = {model = "qwen3:0.6b", context_window = 8192, max_tokens = 16}\n'
        '# precision = {model = "qwen3:0.6b", context_window = 8192, max_tokens = 16}\n'
        '# routing = {model = "qwen3:0.6b", context_window = 8192, max_tokens = 16}\n'
        '# execute_code = "qwen2.5-coder:3b-code-v1"\n'
        '\n'
        '[models.temperature]\n'
        'coding = 0.6\n'
        'reasoning = 0.6\n'
        'classifier = 0.3\n'
        '\n'
        '[budget]\n'
        '# context_window: defaults to [models].context_window if omitted\n'
        'reserved_tokens = 4096\n'
        '\n'
        '[stages]\n'
        'default = "kb_retrieval,scope,precision"\n'
        '\n'
        '# [project]\n'
        '# primary_language = "python"  # or "c"\n'
        '# enforce_single_language = true\n'
        '\n'
        '# [kb]\n'
        '# database = "~/.clean_room/kb.sqlite"\n'
        '# languages = ["c"]\n'
        '\n'
        '[testing]\n'
        'test_command = "pytest tests/ --basetemp .pytest_tmp"\n'
        '# lint_command = "ruff check src/"\n'
        '# type_check_command = "mypy src/"\n'
        'timeout = 120\n'
        '\n'
        '[orchestrator]\n'
        'max_retries_per_step = 1\n'
        '# max_retries_per_test_step = 1  # defaults to max_retries_per_step if omitted\n'
        'max_adjustment_rounds = 3\n'
        'git_workflow = true\n'
        f'max_cumulative_diff_chars = {_DEFAULT_MAX_CUMULATIVE_DIFF_CHARS}\n'
        'documentation_pass = true\n'
        '# working_doc = true  # deterministic working doc assembly at orchestrator end\n'
        '# report_on_completion = false  # run cra report automatically after successful orchestration\n'
        '# scaffold_enabled = false  # C-only: generate compilable scaffolds before implementing\n'
        '# scaffold_compiler = "gcc"  # compiler for scaffold validation\n'
        '# scaffold_compiler_flags = "-c -fsyntax-only -Wall"  # compiler flags for scaffold validation\n'
        '# decomposed_planning = false  # Multi-stage meta-plan/part-plan decomposition\n'
        '# decomposed_scaffold = false  # Multi-stage scaffold for smaller models\n'
        '# decomposed_part_grouping = false  # Pairwise binary part grouping (A11 decomposition)\n'
        '# decomposed_error_classification = false  # Binary compiler error classification on retry (A18 decomposition)\n'
        '\n'
        '[report]\n'
        'max_section_revision_rounds = 2\n'
        'max_coherence_revision_rounds = 1\n'
        '\n'
        '[review]\n'
        '\n'
        '# [retrieval]\n'
        '# max_deps = 30\n'
        '# max_symbol_matches = 10\n'
        '# max_callees = 5\n'
        '# max_callers = 5\n'
        '# max_candidate_pairs = 50\n'
        '# min_composite_score = 0.3\n'
        '# max_group_size = 8\n'
        '# max_kb_candidates = 30\n'
        '# max_kb_domains = 4\n'
        '# max_kb_functions = 8\n'
        '# max_kb_headers = 4\n'
        '# max_kb_keywords = 8\n'
        '\n'
        '# [indexer]\n'
        '# max_file_size = 1048576\n'
        '# library_sources = ["auto"]\n'
        '# library_paths = []\n'
        '# library_skip_dirs = ["tests", "test", "_vendor", "examples", "docs", "__pycache__", ".git"]\n'
        '# library_max_file_size = 524288\n'
        '\n'
        '[environment]\n'
        'coding_style = "development"  # options: development, maintenance, prototyping\n'
    )
    return config_path


def require_environment_config(config: dict | None) -> dict:
    """Extract [environment] section with safe defaults.

    Unlike [models], the [environment] section is optional.
    Returns defaults if absent.
    """
    from clean_room_agent.environment import CODING_STYLES

    if config is None:
        logger.info(
            "Environment config missing (no config loaded); defaulting coding_style to %s",
            _DEFAULT_CODING_STYLE,
        )
        return {"coding_style": _DEFAULT_CODING_STYLE}
    section = config.get("environment")
    if section is None:
        logger.info(
            "Environment section missing; defaulting coding_style to %s",
            _DEFAULT_CODING_STYLE,
        )
        return {"coding_style": _DEFAULT_CODING_STYLE}
    try:
        coding_style = section["coding_style"]
    except KeyError:
        raise KeyError(
            "Missing 'coding_style' in [environment] config section. "
            "Expected one of the valid coding styles."
        ) from None
    if coding_style not in CODING_STYLES:
        raise ValueError(
            f"Unknown coding_style {coding_style!r} in [environment] config. "
            f"Valid options: {', '.join(sorted(CODING_STYLES))}"
        )
    return {"coding_style": coding_style}
