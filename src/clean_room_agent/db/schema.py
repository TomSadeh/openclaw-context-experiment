"""DDL for all three databases — curated, raw, and session."""

import sqlite3


def _migrate_add_column(conn: sqlite3.Connection, table: str, column_def: str) -> None:
    """Idempotent ALTER TABLE ADD COLUMN. Re-raises non-duplicate errors."""
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column_def}")
    except sqlite3.OperationalError as e:
        if "duplicate column" in str(e).lower():
            return  # Column already exists — expected on repeat runs
        raise


def create_curated_schema(conn: sqlite3.Connection) -> None:
    """Create curated DB tables and indexes. Idempotent."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS repos (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            remote_url TEXT,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY,
            repo_id INTEGER NOT NULL REFERENCES repos(id),
            path TEXT NOT NULL,
            language TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            file_source TEXT NOT NULL DEFAULT 'project'
        );

        CREATE TABLE IF NOT EXISTS symbols (
            id INTEGER PRIMARY KEY,
            file_id INTEGER NOT NULL REFERENCES files(id),
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            signature TEXT,
            parent_symbol_id INTEGER REFERENCES symbols(id)
        );

        CREATE TABLE IF NOT EXISTS docstrings (
            id INTEGER PRIMARY KEY,
            symbol_id INTEGER REFERENCES symbols(id),
            file_id INTEGER NOT NULL REFERENCES files(id),
            content TEXT NOT NULL,
            format TEXT,
            parsed_fields TEXT
        );

        CREATE TABLE IF NOT EXISTS inline_comments (
            id INTEGER PRIMARY KEY,
            file_id INTEGER NOT NULL REFERENCES files(id),
            symbol_id INTEGER REFERENCES symbols(id),
            line INTEGER NOT NULL,
            content TEXT NOT NULL,
            kind TEXT,
            is_rationale INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS dependencies (
            id INTEGER PRIMARY KEY,
            source_file_id INTEGER NOT NULL REFERENCES files(id),
            target_file_id INTEGER NOT NULL REFERENCES files(id),
            kind TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS symbol_references (
            id INTEGER PRIMARY KEY,
            caller_symbol_id INTEGER NOT NULL REFERENCES symbols(id),
            callee_symbol_id INTEGER NOT NULL REFERENCES symbols(id),
            reference_kind TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS file_metadata (
            file_id INTEGER PRIMARY KEY REFERENCES files(id),
            purpose TEXT,
            module TEXT,
            domain TEXT,
            concepts TEXT,
            public_api_surface TEXT,
            complexity_notes TEXT
        );

        CREATE TABLE IF NOT EXISTS adapter_metadata (
            id INTEGER PRIMARY KEY,
            stage_name TEXT NOT NULL,
            base_model TEXT NOT NULL,
            model_tag TEXT NOT NULL,
            version INTEGER NOT NULL DEFAULT 1,
            active INTEGER NOT NULL DEFAULT 1,
            performance_notes TEXT,
            deployed_at TEXT NOT NULL
        );

        -- Knowledge base reference tables
        CREATE TABLE IF NOT EXISTS ref_sources (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL,
            path TEXT NOT NULL,
            format TEXT NOT NULL,
            indexed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ref_sections (
            id INTEGER PRIMARY KEY,
            source_id INTEGER NOT NULL REFERENCES ref_sources(id),
            title TEXT NOT NULL,
            section_path TEXT NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            section_type TEXT NOT NULL,
            parent_section_id INTEGER REFERENCES ref_sections(id),
            source_file TEXT,
            start_line INTEGER,
            end_line INTEGER,
            ordering INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS ref_section_metadata (
            section_id INTEGER PRIMARY KEY REFERENCES ref_sections(id),
            domain TEXT,
            concepts TEXT,
            c_standard TEXT,
            header TEXT,
            related_functions TEXT
        );

        CREATE TABLE IF NOT EXISTS kb_file_bridge (
            file_id INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE,
            section_id INTEGER NOT NULL UNIQUE REFERENCES ref_sections(id) ON DELETE CASCADE
        );

        -- Indexes
        CREATE UNIQUE INDEX IF NOT EXISTS idx_repos_path ON repos(path);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_files_repo_path ON files(repo_id, path);
        CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file_id);
        CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
        CREATE INDEX IF NOT EXISTS idx_symbol_refs_caller ON symbol_references(caller_symbol_id);
        CREATE INDEX IF NOT EXISTS idx_symbol_refs_callee ON symbol_references(callee_symbol_id);
        CREATE INDEX IF NOT EXISTS idx_deps_source ON dependencies(source_file_id);
        CREATE INDEX IF NOT EXISTS idx_deps_target ON dependencies(target_file_id);
        CREATE INDEX IF NOT EXISTS idx_file_metadata_domain ON file_metadata(domain);
        CREATE INDEX IF NOT EXISTS idx_file_metadata_module ON file_metadata(module);
        CREATE INDEX IF NOT EXISTS idx_adapter_stage_active ON adapter_metadata(stage_name, active);
        CREATE INDEX IF NOT EXISTS idx_ref_sections_source ON ref_sections(source_id);
        CREATE INDEX IF NOT EXISTS idx_ref_sections_parent ON ref_sections(parent_section_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_ref_sections_source_path ON ref_sections(source_id, section_path);
        CREATE INDEX IF NOT EXISTS idx_ref_section_metadata_domain ON ref_section_metadata(domain);
        CREATE INDEX IF NOT EXISTS idx_kb_file_bridge_section ON kb_file_bridge(section_id);

        -- Knowledge base item extraction (sub-section level)
        CREATE TABLE IF NOT EXISTS ref_items (
            id INTEGER PRIMARY KEY,
            section_id INTEGER NOT NULL REFERENCES ref_sections(id),
            item_type TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            content TEXT NOT NULL,
            confidence TEXT NOT NULL,
            label TEXT,
            needs_review INTEGER NOT NULL DEFAULT 0,
            ordering INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_ref_items_section ON ref_items(section_id);
        CREATE INDEX IF NOT EXISTS idx_ref_items_type ON ref_items(item_type);
    """)

    # Migration: add file_source column for existing DBs
    _migrate_add_column(conn, "files", "file_source TEXT NOT NULL DEFAULT 'project'")


def create_raw_schema(conn: sqlite3.Connection) -> None:
    """Create raw DB tables. Idempotent."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS index_runs (
            id INTEGER PRIMARY KEY,
            repo_path TEXT NOT NULL,
            files_scanned INTEGER NOT NULL,
            files_changed INTEGER NOT NULL,
            duration_ms INTEGER NOT NULL,
            status TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS enrichment_outputs (
            id INTEGER PRIMARY KEY,
            task_id TEXT,
            file_id INTEGER NOT NULL,
            file_path TEXT,
            model TEXT NOT NULL,
            purpose TEXT,
            module TEXT,
            domain TEXT,
            concepts TEXT,
            public_api_surface TEXT,
            complexity_notes TEXT,
            system_prompt TEXT,
            raw_prompt TEXT NOT NULL,
            raw_response TEXT NOT NULL,
            promoted INTEGER NOT NULL DEFAULT 0,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS retrieval_llm_calls (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            call_type TEXT NOT NULL,
            stage_name TEXT,
            model TEXT NOT NULL,
            system_prompt TEXT,
            prompt TEXT NOT NULL,
            response TEXT NOT NULL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            latency_ms INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS retrieval_decisions (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            stage TEXT NOT NULL,
            file_id INTEGER NOT NULL,
            symbol_id INTEGER,
            detail_level TEXT,
            tier TEXT,
            included INTEGER NOT NULL,
            reason TEXT,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS task_runs (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL UNIQUE,
            repo_path TEXT NOT NULL,
            mode TEXT NOT NULL,
            execute_model TEXT NOT NULL,
            context_window INTEGER NOT NULL,
            reserved_tokens INTEGER NOT NULL,
            stages TEXT NOT NULL,
            plan_artifact TEXT,
            success INTEGER,
            total_tokens INTEGER,
            total_latency_ms INTEGER,
            final_diff TEXT,
            final_plan TEXT,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS run_attempts (
            id INTEGER PRIMARY KEY,
            task_run_id INTEGER NOT NULL REFERENCES task_runs(id),
            attempt INTEGER NOT NULL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER,
            latency_ms INTEGER NOT NULL,
            raw_response TEXT NOT NULL,
            patch_applied INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS validation_results (
            id INTEGER PRIMARY KEY,
            attempt_id INTEGER NOT NULL REFERENCES run_attempts(id),
            success INTEGER NOT NULL,
            test_output TEXT,
            lint_output TEXT,
            type_check_output TEXT,
            failing_tests TEXT,
            tests_executed INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS session_archives (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            session_blob BLOB NOT NULL,
            archived_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS training_plans (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            target_stage TEXT NOT NULL,
            base_model TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'logged',
            data_criteria TEXT NOT NULL,
            hyperparameters TEXT,
            improvement_targets TEXT,
            raw_plan TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS training_datasets (
            id INTEGER PRIMARY KEY,
            training_plan_id INTEGER NOT NULL REFERENCES training_plans(id),
            stage_name TEXT NOT NULL,
            base_model TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'logged',
            dataset_path TEXT NOT NULL,
            example_count INTEGER NOT NULL,
            positive_count INTEGER NOT NULL,
            negative_count INTEGER NOT NULL,
            format TEXT NOT NULL DEFAULT 'jsonl',
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS adapter_registry (
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER NOT NULL REFERENCES training_datasets(id),
            stage_name TEXT NOT NULL,
            base_model TEXT NOT NULL,
            model_tag TEXT NOT NULL,
            training_loss REAL,
            eval_metrics TEXT,
            deployed INTEGER NOT NULL DEFAULT 0,
            trained_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orchestrator_runs (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            repo_path TEXT NOT NULL,
            task_description TEXT NOT NULL,
            total_parts INTEGER,
            total_steps INTEGER,
            parts_completed INTEGER NOT NULL DEFAULT 0,
            steps_completed INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            completed_at TEXT
        );

        CREATE TABLE IF NOT EXISTS audit_events (
            id INTEGER PRIMARY KEY,
            task_id TEXT,
            component TEXT NOT NULL,
            event_type TEXT NOT NULL,
            item_path TEXT,
            detail TEXT,
            timestamp TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_audit_events_component ON audit_events(component);
        CREATE INDEX IF NOT EXISTS idx_audit_events_task_id ON audit_events(task_id);

        CREATE TABLE IF NOT EXISTS orchestrator_passes (
            id INTEGER PRIMARY KEY,
            orchestrator_run_id INTEGER NOT NULL REFERENCES orchestrator_runs(id),
            task_run_id INTEGER REFERENCES task_runs(id),
            pass_type TEXT NOT NULL,
            part_id TEXT,
            step_id TEXT,
            sequence_order INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS context_packages (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            task_run_id INTEGER NOT NULL REFERENCES task_runs(id),
            schema_version INTEGER NOT NULL,
            package_json TEXT NOT NULL,
            package_sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_context_packages_task_id ON context_packages(task_id);
        CREATE INDEX IF NOT EXISTS idx_context_packages_task_run_id ON context_packages(task_run_id);

        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY,
            task_id TEXT NOT NULL,
            context_package_id INTEGER NOT NULL REFERENCES context_packages(id),
            context_package_sha256 TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT NOT NULL,
            status TEXT NOT NULL,
            supersedes_report_id INTEGER REFERENCES reports(id),
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_reports_task_id ON reports(task_id);

        CREATE TABLE IF NOT EXISTS report_reviews (
            id INTEGER PRIMARY KEY,
            report_id INTEGER NOT NULL REFERENCES reports(id),
            task_id TEXT NOT NULL,
            citations_checked INTEGER NOT NULL DEFAULT 0,
            citations_verified INTEGER NOT NULL DEFAULT 0,
            citation_reviews_json TEXT NOT NULL,
            omissions_json TEXT NOT NULL,
            replication_json TEXT NOT NULL,
            methodology_review TEXT NOT NULL,
            synthesis_json TEXT NOT NULL,
            recommendation TEXT,
            score REAL,
            raw_review TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
    """)

    # Migrations: idempotent column additions for schema evolution.
    # _migrate_add_column re-raises non-duplicate OperationalErrors.
    _migrate_add_column(conn, "enrichment_outputs", "file_path TEXT")
    _migrate_add_column(conn, "orchestrator_runs", "git_branch TEXT")
    _migrate_add_column(conn, "orchestrator_runs", "git_base_ref TEXT")
    _migrate_add_column(conn, "retrieval_llm_calls", "thinking TEXT")
    _migrate_add_column(conn, "retrieval_llm_calls", "sub_stage TEXT")
    _migrate_add_column(conn, "orchestrator_runs", "error_message TEXT")
    _migrate_add_column(conn, "orchestrator_passes", "commit_sha TEXT")
    _migrate_add_column(conn, "validation_results", "tests_executed INTEGER NOT NULL DEFAULT 0")
    _migrate_add_column(conn, "reports", "citations_json TEXT NOT NULL DEFAULT '[]'")
    _migrate_add_column(conn, "reports", "context_package_sha256 TEXT NOT NULL DEFAULT ''")
    # Phase 4 model provenance: which base model version, adapter version, and
    # generation parameters produced each LLM call.
    # model_version is the internal base checkpoint tag (e.g., "0.6b-4k-base-v1",
    # "1.7b-32k-base-v2", "1.7b-mdlm-v1"). Distinguishes fine-tune iterations
    # and model architecture (AR vs diffusion) beyond the provider's model tag.
    # adapter is the LoRA identifier (e.g., "scope-v1").
    # generation_params is JSON for model-type-specific config (e.g., diffusion
    # step count, noise schedule) that AR models don't need.
    _migrate_add_column(conn, "retrieval_llm_calls", "model_version TEXT")
    _migrate_add_column(conn, "retrieval_llm_calls", "adapter TEXT")
    _migrate_add_column(conn, "retrieval_llm_calls", "generation_params TEXT")
    # Migration (A14): add thinking, prompt_tokens, completion_tokens, latency_ms
    # to enrichment_outputs for full LLM call traceability
    for col, col_type in [
        ("thinking", "TEXT"),
        ("prompt_tokens", "INTEGER"),
        ("completion_tokens", "INTEGER"),
        ("latency_ms", "INTEGER"),
    ]:
        _migrate_add_column(conn, "enrichment_outputs", f"{col} {col_type}")


def create_session_schema(conn: sqlite3.Connection) -> None:
    """Create session DB table. Idempotent."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS kv (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """)
