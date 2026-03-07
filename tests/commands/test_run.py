"""Tests for `cra run` command behavior."""

import json
from pathlib import Path

from click.testing import CliRunner

from clean_room_agent.cli import cli
from clean_room_agent.execute.dataclasses import OrchestratorResult
from clean_room_agent.report.dataclasses import ReportResult


def _write_min_config(tmp_path: Path) -> None:
    clean_room = tmp_path / ".clean_room"
    clean_room.mkdir()
    (clean_room / "config.toml").write_text(
        '[models]\nprovider = "ollama"\ncoding = "m"\nreasoning = "m"\n'
        'base_url = "http://x"\ncontext_window = 32768\nmax_tokens = 4096\n'
        '[models.overrides]\n'
        '[models.temperature]\ncoding = 0.0\nreasoning = 0.0\nclassifier = 0.0\n'
        '[testing]\ntest_command = "pytest tests/"\ntimeout = 120\n'
        '[report]\nmax_section_revision_rounds = 1\nmax_coherence_revision_rounds = 1\n'
    )


def _write_config_without_report(tmp_path: Path) -> None:
    clean_room = tmp_path / ".clean_room"
    clean_room.mkdir()
    (clean_room / "config.toml").write_text(
        '[models]\nprovider = "ollama"\ncoding = "m"\nreasoning = "m"\n'
        'base_url = "http://x"\ncontext_window = 32768\nmax_tokens = 4096\n'
        '[models.overrides]\n'
        '[models.temperature]\ncoding = 0.0\nreasoning = 0.0\nclassifier = 0.0\n'
        '[testing]\ntest_command = "pytest tests/"\ntimeout = 120\n'
    )


def _write_config_working_doc_disabled(tmp_path: Path) -> None:
    clean_room = tmp_path / ".clean_room"
    clean_room.mkdir()
    (clean_room / "config.toml").write_text(
        '[models]\nprovider = "ollama"\ncoding = "m"\nreasoning = "m"\n'
        'base_url = "http://x"\ncontext_window = 32768\nmax_tokens = 4096\n'
        '[models.overrides]\n'
        '[models.temperature]\ncoding = 0.0\nreasoning = 0.0\nclassifier = 0.0\n'
        '[testing]\ntest_command = "pytest tests/"\ntimeout = 120\n'
        '[report]\nmax_section_revision_rounds = 1\nmax_coherence_revision_rounds = 1\n'
        '[orchestrator]\nworking_doc = false\n'
    )


def _ensure_working_doc(tmp_path: Path, task_id: str) -> str:
    wd = tmp_path / ".clean_room" / "reports" / task_id / "working_doc.md"
    wd.parent.mkdir(parents=True, exist_ok=True)
    wd.write_text("# Working Document\nok\n", encoding="utf-8")
    return str(wd)


def test_run_generates_report_when_missing(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-1")

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-1",
            status="complete",
            parts_completed=1,
            steps_completed=1,
            report_id=None,
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run.generate_report",
        lambda *args, **kwargs: ReportResult(
            report_id=11,
            task_id="TASK-1",
            report_task_id="report:TASK-1:aaaa1111",
            status="complete",
            content="# Abstract\nok\n",
            citations_json="[]",
            context_package_id=1,
            context_package_sha256="a" * 64,
        ),
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code == 0
    assert "Task ID: TASK-1" in result.output
    assert "Report ID: 11" in result.output
    assert (tmp_path / ".clean_room" / "reports" / "TASK-1" / "paper.md").exists()
    manifest = json.loads((tmp_path / ".clean_room" / "reports" / "TASK-1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["report_source"] == "generated"
    assert manifest["working_doc_path"] == wd_path


def test_run_reuses_existing_report_id(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-2")

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-2",
            status="partial",
            parts_completed=1,
            steps_completed=0,
            report_id=42,
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr("clean_room_agent.commands.run.generate_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("should not run")))
    monkeypatch.setattr("clean_room_agent.commands.run._load_existing_report", lambda *a, **k: "# Abstract\nreused\n")
    monkeypatch.setattr("clean_room_agent.commands.run._log_report_reuse", lambda *a, **k: None)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code == 0
    assert "Report ID: 42" in result.output
    assert "reused" in (tmp_path / ".clean_room" / "reports" / "TASK-2" / "paper.md").read_text(encoding="utf-8")
    manifest = json.loads((tmp_path / ".clean_room" / "reports" / "TASK-2" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["report_source"] == "reused"


def test_run_uses_fallback_paper_when_solve_fails(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-3")

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-3",
            status="failed",
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run.generate_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no context package")),
    )
    monkeypatch.setattr("clean_room_agent.commands.run._persist_fallback_report", lambda *a, **k: 301)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    # Failed orchestrator runs must exit non-zero (fail-fast)
    assert result.exit_code == 1
    paper = (tmp_path / ".clean_room" / "reports" / "TASK-3" / "paper.md").read_text(encoding="utf-8")
    assert "fallback paper" in paper.lower()
    assert "Report ID: 301" in result.output
    manifest = json.loads((tmp_path / ".clean_room" / "reports" / "TASK-3" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["report_source"] == "fallback"
    assert manifest["report_id"] == 301


def test_run_fails_on_report_task_id_mismatch(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-4")

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-4",
            status="complete",
            report_id=50,
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run._load_existing_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Report task_id mismatch")),
    )
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert isinstance(result.exception, RuntimeError)
    assert "report task_id mismatch" in str(result.exception).lower()


def test_run_falls_back_when_report_generation_fails(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-6")

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-6",
            status="complete",
            report_id=None,
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run.generate_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr("clean_room_agent.commands.run._persist_fallback_report", lambda *a, **k: 601)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code == 0
    assert "report source: fallback" in result.output.lower()
    assert "report id: 601" in result.output.lower()


def test_run_updates_trace_task_id(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-5")

    class _Trace:
        def __init__(self):
            self.updated = None

        def update_task_id(self, task_id):
            self.updated = task_id

        def finalize(self):
            return tmp_path / ".clean_room" / "traces" / "trace.md"

    trace = _Trace()
    monkeypatch.setattr("clean_room_agent.commands.run.make_trace_logger", lambda *a, **k: trace)
    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-5",
            status="complete",
            report_id=51,
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr("clean_room_agent.commands.run._load_existing_report", lambda *a, **k: "# Abstract\nreused\n")
    monkeypatch.setattr("clean_room_agent.commands.run._log_report_reuse", lambda *a, **k: None)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path), "--trace"])
    assert result.exit_code == 0
    assert trace.updated == "TASK-5"


def test_run_fails_when_working_doc_missing(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-7",
            status="complete",
            report_id=77,
            working_doc_path=None,
        ),
    )
    monkeypatch.setattr("clean_room_agent.commands.run._load_existing_report", lambda *a, **k: "# Abstract\nreused\n")
    monkeypatch.setattr("clean_room_agent.commands.run._log_report_reuse", lambda *a, **k: None)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert "working_doc artifact missing" in result.output.lower()


def test_run_requires_report_config(tmp_path):
    _write_config_without_report(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert "missing [report] section" in result.output.lower()


def test_run_requires_working_doc_enabled(tmp_path):
    _write_config_working_doc_disabled(tmp_path)
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert "working_doc=true" in result.output.lower()


def test_run_with_plan_uses_single_pass(monkeypatch, tmp_path):
    _write_min_config(tmp_path)
    wd_path = _ensure_working_doc(tmp_path, "TASK-PLAN")
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        '{"task_summary":"x","roadmap":{"problem":"x","goals":["g"]},'
        '"affected_files":[{"path":"a.py"}],"execution_order":["p1"],"rationale":"r"}'
    )

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_single_pass",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-PLAN",
            status="complete",
            report_id=200,
            working_doc_path=wd_path,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("should not run orchestrator")),
    )
    monkeypatch.setattr("clean_room_agent.commands.run._load_existing_report", lambda *a, **k: "# Abstract\nreused\n")
    monkeypatch.setattr("clean_room_agent.commands.run._log_report_reuse", lambda *a, **k: None)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path), "--plan", str(plan_file)])
    assert result.exit_code == 0
    assert "Report ID: 200" in result.output
