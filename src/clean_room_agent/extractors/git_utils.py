"""Lightweight git helpers used by indexing."""

import subprocess
from pathlib import Path

_git_available: bool | None = None


def _check_git_available() -> None:
    """Raise RuntimeError if git is not on PATH. Cache success."""
    global _git_available
    if _git_available:
        return
    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "git not found on PATH. Install git to use indexing features."
        ) from e
    if result.returncode != 0:
        raise RuntimeError(
            "git not found on PATH. Install git to use indexing features."
        )
    _git_available = True


def get_remote_url(repo_path: Path) -> str | None:
    """Return remote.origin.url, or None when no remote is configured."""
    _check_git_available()
    result = subprocess.run(
        ["git", "config", "--get", "remote.origin.url"],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(repo_path),
    )
    if result.returncode != 0:
        return None
    url = result.stdout.strip()
    return url if url else None
