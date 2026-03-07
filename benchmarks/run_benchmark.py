#!/usr/bin/env python3
"""Layer 0 A/B benchmark runner.

Runs each Layer 0 C task against up to 3 conditions and saves all outputs
for later human evaluation:

  1. proto-jane  — full cra pipeline (retrieval → plan → code → document → report)
  2. raw-model   — direct Ollama /api/generate call, no retrieval
  3. gemini      — Google Gemini API call

Usage:
    python benchmarks/run_benchmark.py --dry-run
    python benchmarks/run_benchmark.py --conditions raw-model --tasks L0-001,L0-020
    python benchmarks/run_benchmark.py --conditions gemini --tasks L0-001
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    csv_path: Path
    results_dir: Path
    conditions: list[str]
    tasks: list[str] | None  # None = all
    ollama_url: str
    ollama_model: str
    gemini_model: str
    proto_jane_timeout: int
    timeout: int
    dry_run: bool
    no_resume: bool


@dataclass
class ConditionResult:
    status: str  # "ok", "error", "timeout"
    wall_sec: float
    exit_code: int | None = None
    output: str = ""
    stderr: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    code_diff: str | None = None
    error_detail: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    source_files: dict[str, str] = field(default_factory=dict)


ALL_CONDITIONS = ["proto-jane", "raw-model", "gemini"]


# ---------------------------------------------------------------------------
# CSV loader
# ---------------------------------------------------------------------------

def load_tasks(csv_path: Path, task_filter: list[str] | None) -> list[dict[str, str]]:
    """Load task rows from CSV, optionally filtering by task IDs."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No tasks found in {csv_path}")
    required = {"task_id", "prompt_simple", "prompt_standalone"}
    missing = required - set(rows[0].keys())
    if missing:
        raise RuntimeError(f"CSV missing required columns: {missing}")
    if task_filter is not None:
        filter_set = set(task_filter)
        rows = [r for r in rows if r["task_id"] in filter_set]
        found = {r["task_id"] for r in rows}
        not_found = filter_set - found
        if not_found:
            raise RuntimeError(f"Tasks not found in CSV: {not_found}")
    return rows


# ---------------------------------------------------------------------------
# Preflight checks
# ---------------------------------------------------------------------------

def preflight(config: RunConfig) -> None:
    """Validate environment before starting the run."""
    if not config.csv_path.exists():
        raise RuntimeError(f"CSV not found: {config.csv_path}")

    if "raw-model" in config.conditions or "proto-jane" in config.conditions:
        _check_ollama(config.ollama_url)

    if "gemini" in config.conditions:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY environment variable not set")

    if "proto-jane" in config.conditions:
        # Verify the CLI module is importable from the current Python
        result = subprocess.run(
            [sys.executable, "-c", "import clean_room_agent.cli"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"clean_room_agent.cli not importable from {sys.executable}: "
                f"{result.stderr.strip()}"
            )


def _check_ollama(url: str) -> None:
    """Verify Ollama is reachable."""
    import httpx

    try:
        resp = httpx.get(f"{url}/api/tags", timeout=10)
        resp.raise_for_status()
    except Exception as exc:
        raise RuntimeError(f"Ollama not reachable at {url}: {exc}") from exc


# ---------------------------------------------------------------------------
# Condition runners
# ---------------------------------------------------------------------------

def run_raw_model(prompt: str, config: RunConfig) -> ConditionResult:
    """Direct Ollama /api/generate call — no retrieval, no planning."""
    import httpx

    t0 = time.monotonic()
    try:
        resp = httpx.post(
            f"{config.ollama_url}/api/generate",
            json={
                "model": config.ollama_model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.3, "num_predict": 4096},
            },
            timeout=config.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        wall = time.monotonic() - t0
        return ConditionResult(
            status="ok",
            wall_sec=round(wall, 2),
            output=data.get("response", ""),
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
        )
    except httpx.TimeoutException:
        return ConditionResult(
            status="timeout",
            wall_sec=round(time.monotonic() - t0, 2),
            error_detail=f"Timed out after {config.timeout}s",
        )
    except Exception as exc:
        return ConditionResult(
            status="error",
            wall_sec=round(time.monotonic() - t0, 2),
            error_detail=str(exc),
        )


def run_gemini(prompt: str, config: RunConfig) -> ConditionResult:
    """Google Gemini API call with retry on 429/503."""
    try:
        from google import genai  # type: ignore[import-untyped]
    except ImportError:
        raise RuntimeError(
            "google-genai not installed. Run: pip install google-genai"
        )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    gen_config = genai.types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=8192,
    )

    max_retries = 3
    backoff_base = 5.0
    last_exc: Exception | None = None
    t0 = time.monotonic()

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=config.gemini_model,
                contents=prompt,
                config=gen_config,
            )
            wall = time.monotonic() - t0
            usage = response.usage_metadata
            return ConditionResult(
                status="ok",
                wall_sec=round(wall, 2),
                output=response.text or "",
                input_tokens=getattr(usage, "prompt_token_count", None),
                output_tokens=getattr(usage, "candidates_token_count", None),
            )
        except Exception as exc:
            last_exc = exc
            exc_str = str(exc)
            if "429" in exc_str or "503" in exc_str or "RESOURCE_EXHAUSTED" in exc_str:
                wait = backoff_base * (2 ** attempt)
                print(f"    Gemini rate-limited (attempt {attempt + 1}/{max_retries}), "
                      f"waiting {wait:.0f}s...")
                time.sleep(wait)
                continue
            # Non-retryable error
            break

    wall = time.monotonic() - t0
    return ConditionResult(
        status="error",
        wall_sec=round(wall, 2),
        error_detail=str(last_exc),
    )


def run_proto_jane(
    prompt: str, task_id: str, config: RunConfig, jane_dir: Path
) -> ConditionResult:
    """Full cra pipeline against an indexed jane/ repo."""
    t0 = time.monotonic()
    try:
        _reset_jane_repo(jane_dir)

        # Record initial SHA for diff
        initial_sha = _git(jane_dir, "rev-parse", "HEAD").stdout.strip()

        # Run cra — tee stderr to terminal (progress prints) and capture it.
        # Stderr is drained in a background thread so progress prints show
        # live while stdout is read in a second thread. The main thread
        # waits on the process with the configured timeout.
        jane_abs = str(jane_dir.resolve())
        proc = subprocess.Popen(
            [sys.executable, "-m", "clean_room_agent", "run", prompt, "--repo", jane_abs],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=jane_abs,
        )
        stderr_lines: list[str] = []
        stdout_chunks: list[str] = []

        def _drain_stderr():
            for line in proc.stderr:
                sys.stderr.write(line)
                sys.stderr.flush()
                stderr_lines.append(line)

        def _drain_stdout():
            stdout_chunks.append(proc.stdout.read())

        t_err = threading.Thread(target=_drain_stderr, daemon=True)
        t_out = threading.Thread(target=_drain_stdout, daemon=True)
        t_err.start()
        t_out.start()
        try:
            proc.wait(timeout=config.proto_jane_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        t_out.join(timeout=5)
        t_err.join(timeout=5)
        stdout_text = "".join(stdout_chunks)
        captured_stderr = "".join(stderr_lines)

        wall = time.monotonic() - t0

        # Parse task ID from stdout
        cra_task_id = _parse_cra_task_id(stdout_text)

        # Capture diff
        diff_result = _git(jane_dir, "diff", f"{initial_sha}..HEAD", check=False)
        diff = diff_result.stdout if diff_result.returncode == 0 else ""

        # Collect generated source files
        source_files: dict[str, str] = {}
        for ext in ("*.c", "*.h"):
            for p in jane_dir.rglob(ext):
                rel = p.relative_to(jane_dir).as_posix()
                if rel.startswith(".clean_room"):
                    continue
                source_files[rel] = p.read_text(encoding="utf-8", errors="replace")

        # Collect artifacts
        artifacts: dict[str, str] = {}
        if cra_task_id:
            report_dir = jane_dir / ".clean_room" / "reports" / cra_task_id
            for fname in ("paper.md", "working_doc.md", "manifest.json"):
                artifact_path = report_dir / fname
                if artifact_path.exists():
                    artifacts[fname] = artifact_path.read_text(encoding="utf-8")

        return ConditionResult(
            status="ok" if proc.returncode == 0 else "error",
            wall_sec=round(wall, 2),
            exit_code=proc.returncode,
            output=stdout_text,
            stderr=captured_stderr,
            code_diff=diff or None,
            artifacts=artifacts,
            source_files=source_files,
            error_detail=captured_stderr if proc.returncode != 0 else None,
        )

    except subprocess.TimeoutExpired:
        return ConditionResult(
            status="timeout",
            wall_sec=round(time.monotonic() - t0, 2),
            error_detail=f"Timed out after {config.proto_jane_timeout}s",
        )
    except Exception as exc:
        return ConditionResult(
            status="error",
            wall_sec=round(time.monotonic() - t0, 2),
            error_detail=str(exc),
        )


def _parse_cra_task_id(stdout: str) -> str | None:
    """Extract 'Task ID: <uuid>' from cra run stdout."""
    for line in stdout.splitlines():
        if line.startswith("Task ID: "):
            return line.split("Task ID: ", 1)[1].strip()
    return None


# ---------------------------------------------------------------------------
# Jane repo management
# ---------------------------------------------------------------------------


def _cra(jane_dir: Path, *args: str, extra_args: list[str] | None = None) -> subprocess.CompletedProcess:
    """Run a cra CLI command against the jane repo using the current Python.

    The repo_path (resolved to absolute) is always appended as the last
    positional argument.  Use extra_args for options like --kb-path.
    """
    jane_abs = str(jane_dir.resolve())
    cmd = [sys.executable, "-m", "clean_room_agent", *args, jane_abs]
    if extra_args:
        cmd.extend(extra_args)
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def _git(jane_dir: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a git command in the jane repo."""
    return subprocess.run(
        ["git", *args],
        cwd=str(jane_dir), check=check, capture_output=True, text=True,
    )


def _ensure_jane_repo(jane_dir: Path, config: RunConfig) -> None:
    """One-time setup: git init, cra init, patch config, cra index, commit.

    The result is a clean git repo with one commit containing .gitignore,
    .clean_room/ excluded from tracking, and curated.sqlite populated.
    """
    from clean_room_agent.config import resolve_kb_database_path

    has_git = (jane_dir / ".git").exists()
    has_curated = (jane_dir / ".clean_room" / "curated.sqlite").exists()

    if has_git and has_curated:
        print(f"  Jane repo already set up at {jane_dir}")
    else:
        print(f"  Setting up jane repo at {jane_dir}...")
        jane_dir.mkdir(parents=True, exist_ok=True)

        # 1. git init
        _git(jane_dir, "init")

        # 2. Create .gitignore that excludes .clean_room/ (must exist before first commit)
        (jane_dir / ".gitignore").write_text(".clean_room/\n", encoding="utf-8")
        _git(jane_dir, "add", ".gitignore")
        _git(jane_dir, "commit", "-m", "initial: empty jane project")

        # 3. cra init + patch config
        _cra(jane_dir, "init")
        _patch_jane_config(jane_dir)

        # 4. cra index (creates curated.sqlite — empty repo, but needed for pipeline)
        print("  Running cra index on jane repo...")
        _cra(jane_dir, "index")

    # 5. cra index-kb — always check, KB database may be missing after architecture changes
    kb_db_path = resolve_kb_database_path(jane_dir)
    if not kb_db_path.exists():
        kb_path = str((Path(__file__).parent.parent / "knowledge_base" / "c_references").resolve())
        kb_sources = "knr2,cert_c,crafting_interpreters,cppreference"
        print(f"  Running cra index-kb ({kb_sources})...")
        _cra(jane_dir, "index-kb", extra_args=["--kb-path", kb_path, "--sources", kb_sources])

    print("  Jane repo setup complete.")


def _patch_jane_config(jane_dir: Path) -> None:
    """Patch cra init config for C benchmark requirements."""
    config_path = jane_dir / ".clean_room" / "config.toml"
    content = config_path.read_text(encoding="utf-8")

    replacements = {
        # Enable working doc
        '# working_doc = true': 'working_doc = true',
        # No test infra in jane initially
        'test_command = "pytest tests/ --basetemp .pytest_tmp"': 'test_command = "true"',
        # Enable C scaffold pipeline
        '# scaffold_enabled = false': 'scaffold_enabled = true',
        '# scaffold_compiler = "gcc"': 'scaffold_compiler = "gcc"',
        '# scaffold_compiler_flags = "-c -fsyntax-only -Wall"': 'scaffold_compiler_flags = "-c -fsyntax-only -Wall"',
        # Enable decomposed planning for small models — all binary decompositions
        '# decomposed_planning = false': 'decomposed_planning = true',
        '# decomposed_part_grouping = false': 'decomposed_part_grouping = true',
        '# decomposed_scaffold = false': 'decomposed_scaffold = true',
        '# decomposed_error_classification = false': 'decomposed_error_classification = true',
        # Uncomment retrieval section (pipeline requires it)
        '# [retrieval]': '[retrieval]',
    }
    for old, new in replacements.items():
        content = content.replace(old, new)

    config_path.write_text(content, encoding="utf-8")


def _get_default_branch(jane_dir: Path) -> str:
    """Get the default branch name (master or main)."""
    return _git(jane_dir, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def _reset_jane_repo(jane_dir: Path) -> None:
    """Reset jane/ repo between tasks: back to setup commit, preserve .clean_room/.

    After reset, the repo has exactly one commit (.gitignore) with a clean
    working tree.  .clean_room/ is gitignored and untouched.
    """
    default_branch = _get_default_branch(jane_dir)

    # Switch to default branch if on a task branch
    _git(jane_dir, "checkout", default_branch)

    # Find the first commit (our setup commit)
    first_sha = _git(
        jane_dir, "rev-list", "--max-parents=0", "HEAD"
    ).stdout.strip().splitlines()[0]

    # Hard reset to setup commit and clean untracked files
    _git(jane_dir, "reset", "--hard", first_sha)
    _git(jane_dir, "clean", "-fd", "--exclude=.clean_room")

    # Delete any task branches created by cra
    result = _git(jane_dir, "branch", "--list", "cra/task/*", check=False)
    for branch in result.stdout.splitlines():
        branch = branch.strip()
        if branch:
            _git(jane_dir, "branch", "-D", branch, check=False)

    # Delete session DBs
    sessions_dir = jane_dir / ".clean_room" / "sessions"
    if sessions_dir.exists():
        for f in sessions_dir.iterdir():
            f.unlink()


# ---------------------------------------------------------------------------
# Result saving
# ---------------------------------------------------------------------------

def _save_result(
    run_dir: Path,
    condition: str,
    task_id: str,
    result: ConditionResult,
) -> None:
    """Save condition result to the run directory. timing.json written last (atomicity)."""
    task_dir = run_dir / condition / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    # Output text (stdout for proto-jane, response for others)
    (task_dir / "output.txt").write_text(result.output, encoding="utf-8")

    # Stderr (proto-jane only)
    if result.stderr:
        (task_dir / "stderr.txt").write_text(result.stderr, encoding="utf-8")

    # Code diff (proto-jane only)
    if result.code_diff:
        (task_dir / "code_diff.patch").write_text(result.code_diff, encoding="utf-8")

    # Artifacts (proto-jane: paper.md, working_doc.md, manifest.json)
    for fname, content in result.artifacts.items():
        (task_dir / fname).write_text(content, encoding="utf-8")

    # Source files (proto-jane: generated .c/.h files, preserving directory structure)
    if result.source_files:
        src_dir = task_dir / "source"
        for rel_path, content in result.source_files.items():
            dest = src_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

    # timing.json — LAST (its existence = "done")
    timing = {
        "status": result.status,
        "wall_sec": result.wall_sec,
        "exit_code": result.exit_code,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "error_detail": result.error_detail,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (task_dir / "timing.json").write_text(
        json.dumps(timing, indent=2), encoding="utf-8"
    )


def _is_done(run_dir: Path, condition: str, task_id: str) -> bool:
    """Check if a task/condition pair has already completed (timing.json exists)."""
    return (run_dir / condition / task_id / "timing.json").exists()


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------

def _generate_summary(run_dir: Path, tasks: list[dict[str, str]], conditions: list[str]) -> None:
    """Walk all timing.json files and produce summary.csv."""
    rows: list[dict[str, Any]] = []
    for task in tasks:
        tid = task["task_id"]
        for cond in conditions:
            timing_path = run_dir / cond / tid / "timing.json"
            if timing_path.exists():
                timing = json.loads(timing_path.read_text(encoding="utf-8"))
                rows.append({
                    "task_id": tid,
                    "section": task.get("section", ""),
                    "component": task.get("component", ""),
                    "difficulty": task.get("difficulty", ""),
                    "condition": cond,
                    "status": timing["status"],
                    "wall_sec": timing["wall_sec"],
                    "input_tokens": timing.get("input_tokens", ""),
                    "output_tokens": timing.get("output_tokens", ""),
                })
            else:
                rows.append({
                    "task_id": tid,
                    "section": task.get("section", ""),
                    "component": task.get("component", ""),
                    "difficulty": task.get("difficulty", ""),
                    "condition": cond,
                    "status": "not_run",
                    "wall_sec": "",
                    "input_tokens": "",
                    "output_tokens": "",
                })

    summary_path = run_dir / "summary.csv"
    fieldnames = [
        "task_id", "section", "component", "difficulty", "condition",
        "status", "wall_sec", "input_tokens", "output_tokens",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

def _write_run_meta(run_dir: Path, config: RunConfig) -> None:
    """Write run_meta.json with args, git sha, models, timestamp."""
    git_sha = _get_git_sha()
    meta = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "csv_path": str(config.csv_path),
        "conditions": config.conditions,
        "tasks_filter": config.tasks,
        "ollama_url": config.ollama_url,
        "ollama_model": config.ollama_model,
        "gemini_model": config.gemini_model,
        "proto_jane_timeout": config.proto_jane_timeout,
        "timeout": config.timeout,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def _get_git_sha() -> str:
    """Get current git SHA, or 'unknown' if not in a git repo."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, capture_output=False,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


# ---------------------------------------------------------------------------
# Run directory resolution
# ---------------------------------------------------------------------------

def _resolve_run_dir(results_dir: Path, no_resume: bool) -> Path:
    """Find existing run dir to resume, or create a new timestamped one."""
    if not no_resume and results_dir.exists():
        # Find most recent run dir (lexicographic sort of YYYYMMDD_HHMMSS)
        existing = sorted(
            [d for d in results_dir.iterdir() if d.is_dir() and (d / "run_meta.json").exists()],
            key=lambda d: d.name,
            reverse=True,
        )
        if existing:
            print(f"Resuming run: {existing[0].name}")
            return existing[0]

    # New run
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_dir / ts
    return run_dir


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------

def _print_dry_run(tasks: list[dict[str, str]], conditions: list[str]) -> None:
    """Print all task/condition pairs without executing."""
    total = len(tasks) * len(conditions)
    print(f"\nDry run: {len(tasks)} tasks × {len(conditions)} conditions = {total} pairs\n")
    print(f"{'Task ID':<10} {'Difficulty':<10} {'Conditions'}")
    print("-" * 50)
    for task in tasks:
        tid = task["task_id"]
        diff = task.get("difficulty", "?")
        conds = ", ".join(conditions)
        print(f"{tid:<10} {diff:<10} {conds}")
    print(f"\nTotal pairs: {total}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _run_condition(
    condition: str,
    prompt: str,
    task_id: str,
    config: RunConfig,
    jane_dir: Path | None,
) -> ConditionResult:
    """Dispatch to the appropriate condition runner."""
    if condition == "raw-model":
        return run_raw_model(prompt, config)
    elif condition == "gemini":
        return run_gemini(prompt, config)
    elif condition == "proto-jane":
        if jane_dir is None:
            raise RuntimeError("jane_dir required for proto-jane condition")
        return run_proto_jane(prompt, task_id, config, jane_dir)
    else:
        raise RuntimeError(f"Unknown condition: {condition}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Layer 0 A/B benchmark runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--csv", dest="csv_path", type=Path,
        default=Path("benchmarks/layer0_task_prompts.csv"),
        help="Input CSV (default: benchmarks/layer0_task_prompts.csv)",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("benchmarks/results"),
        help="Output root (default: benchmarks/results)",
    )
    parser.add_argument(
        "--conditions", type=str, default=None,
        help="Comma-separated conditions: proto-jane,raw-model,gemini (default: all)",
    )
    parser.add_argument(
        "--tasks", type=str, default=None,
        help="Comma-separated task IDs to run (default: all)",
    )
    parser.add_argument(
        "--ollama-url", type=str, default="http://localhost:11434",
        help="Ollama base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--ollama-model", type=str, default="qwen3.5:2b",
        help="Ollama model for raw-model condition (default: qwen3.5:2b)",
    )
    parser.add_argument(
        "--gemini-model", type=str, default="gemini-2.5-pro",
        help="Gemini model name (default: gemini-2.5-pro)",
    )
    parser.add_argument(
        "--proto-jane-timeout", type=int, default=900,
        help="Timeout in seconds for proto-jane (default: 900)",
    )
    parser.add_argument(
        "--timeout", type=int, default=300,
        help="Timeout in seconds for raw-model/gemini (default: 300)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print plan without executing",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Force fresh run (default: resume latest)",
    )

    args = parser.parse_args()

    # Parse conditions
    if args.conditions:
        conditions = [c.strip() for c in args.conditions.split(",")]
        invalid = set(conditions) - set(ALL_CONDITIONS)
        if invalid:
            parser.error(f"Unknown conditions: {invalid}. Valid: {ALL_CONDITIONS}")
    else:
        conditions = list(ALL_CONDITIONS)

    # Parse task filter
    task_filter = None
    if args.tasks:
        task_filter = [t.strip() for t in args.tasks.split(",")]

    config = RunConfig(
        csv_path=args.csv_path,
        results_dir=args.results_dir,
        conditions=conditions,
        tasks=task_filter,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        gemini_model=args.gemini_model,
        proto_jane_timeout=args.proto_jane_timeout,
        timeout=args.timeout,
        dry_run=args.dry_run,
        no_resume=args.no_resume,
    )

    # Load tasks
    tasks = load_tasks(config.csv_path, config.tasks)

    # Dry run
    if config.dry_run:
        _print_dry_run(tasks, conditions)
        return

    # Preflight
    preflight(config)

    # Resolve run directory
    run_dir = _resolve_run_dir(config.results_dir, config.no_resume)
    _write_run_meta(run_dir, config)
    print(f"Run directory: {run_dir}")

    # One-time jane setup
    jane_dir: Path | None = None
    if "proto-jane" in conditions:
        jane_dir = config.csv_path.parent / "jane"
        _ensure_jane_repo(jane_dir, config)

    # Main loop: outer=tasks, inner=conditions
    total_pairs = len(tasks) * len(conditions)
    completed = 0
    skipped = 0
    errors = 0

    for i, task in enumerate(tasks, 1):
        tid = task["task_id"]
        print(f"\n[{i}/{len(tasks)}] Task {tid} ({task.get('difficulty', '?')})")

        for cond in conditions:
            pair_label = f"  {cond}: "

            # proto-jane gets simple prompt (has jane context via retrieval);
            # raw-model and gemini get standalone prompt (no jane context)
            if cond == "proto-jane":
                prompt = task["prompt_simple"]
            else:
                prompt = task.get("prompt_standalone", task["prompt_simple"])

            if _is_done(run_dir, cond, tid):
                print(f"{pair_label}skipped (already done)")
                skipped += 1
                completed += 1
                continue

            print(f"{pair_label}running...", flush=True)
            result = _run_condition(cond, prompt, tid, config, jane_dir)
            _save_result(run_dir, cond, tid, result)

            status_msg = result.status
            if result.status == "ok":
                status_msg = f"ok ({result.wall_sec:.1f}s)"
            elif result.status == "timeout":
                status_msg = f"TIMEOUT ({result.wall_sec:.1f}s)"
                errors += 1
            elif result.status == "error":
                status_msg = f"ERROR ({result.wall_sec:.1f}s)"
                errors += 1

            print(f"{pair_label}{status_msg}")
            completed += 1

    # Generate summary
    _generate_summary(run_dir, tasks, conditions)
    print(f"\n{'=' * 50}")
    print(f"Run complete: {completed}/{total_pairs} pairs "
          f"({skipped} resumed, {errors} errors/timeouts)")
    print(f"Summary: {run_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
