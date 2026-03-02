"""Orchestrator recovery and cumulative-diff helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from clean_room_agent.db.raw_queries import insert_audit_event, mark_part_attempts_rolled_back
from clean_room_agent.execute.patch import rollback_edits

if TYPE_CHECKING:
    from clean_room_agent.orchestrator.git_ops import GitWorkflow

logger = logging.getLogger(__name__)

# Cap cumulative diff at ~12,500 tokens (4 chars/token).  Oldest entries are
# no longer truncated; overflow is a hard error so upstream scope must be fixed.
DEFAULT_MAX_CUMULATIVE_DIFF_CHARS = 50_000
# Back-compat export used by tests/internal imports.
MAX_CUMULATIVE_DIFF_CHARS = DEFAULT_MAX_CUMULATIVE_DIFF_CHARS


def cap_cumulative_diff(diff: str, *, max_chars: int) -> str:
    """Validate cumulative diff size (fail-fast, no truncation)."""
    from clean_room_agent.orchestrator.git_ops import truncate_diff

    return truncate_diff(diff, max_chars)


def build_diff_text(edits) -> str:
    """Build unified-diff-style text from a list of PatchEdit objects."""
    parts = []
    for edit in edits:
        parts.append(f"--- {edit.file_path}\n-{edit.search}\n+{edit.replacement}\n")
    return "".join(parts)


def update_cumulative_diff(
    git: "GitWorkflow | None",
    current_diff: str,
    edits,
    commit_msg: str,
    max_diff_chars: int,
) -> tuple[str, str | None]:
    """Commit edits (if git enabled) and update cumulative diff."""
    if git is not None:
        sha = git.commit_checkpoint(commit_msg)
        new_diff = git.get_cumulative_diff(max_chars=max_diff_chars)
        return new_diff, sha
    new_diff = cap_cumulative_diff(
        current_diff + build_diff_text(edits),
        max_chars=max_diff_chars,
    )
    return new_diff, None


def rollback_part(
    *,
    git: "GitWorkflow | None",
    repo_path: Path,
    part_id: str,
    part_start_sha: str | None,
    code_patches: list,
    doc_patches: list,
    test_patches: list,
    raw_conn,
    task_id: str,
) -> None:
    """Rollback all patches for a part after validation failure (A6)."""
    if git is not None:
        git.rollback_to_checkpoint(commit_sha=part_start_sha)
    else:
        rollback_errors = []
        for tp in reversed(test_patches):
            try:
                rollback_edits(tp, repo_path)
            except (RuntimeError, OSError) as e:
                rollback_errors.append(str(e))
        for dp in reversed(doc_patches):
            try:
                rollback_edits(dp, repo_path)
            except (RuntimeError, OSError) as e:
                rollback_errors.append(str(e))
        for cp in reversed(code_patches):
            try:
                rollback_edits(cp, repo_path)
            except (RuntimeError, OSError) as e:
                rollback_errors.append(str(e))

    # A6: Mark affected run_attempts as rolled back in raw DB
    # Must happen before any raise - DB should reflect reality even on partial failure
    mark_part_attempts_rolled_back(raw_conn, task_id, part_id)

    # T2-9: log rollback event to raw DB audit trail
    rollback_files = []
    for patches in (code_patches, doc_patches, test_patches):
        for patch in patches:
            if hasattr(patch, "edits"):
                rollback_files.extend(
                    edit.file_path for edit in patch.edits if hasattr(edit, "file_path")
                )
    insert_audit_event(
        raw_conn,
        "rollback",
        "part_rolled_back",
        item_path=part_id,
        detail=json.dumps(
            {
                "files": rollback_files,
                "git_reset": git is not None,
                "sha": part_start_sha,
            }
        ),
        task_id=task_id,
    )

    raw_conn.commit()
    logger.info("Rollback: marked run_attempts as rolled back for part %s", part_id)

    if git is None and rollback_errors:
        raise RuntimeError(f"Rollback partially failed: {rollback_errors}")
