"""Tests for `cra run` command behavior."""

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
        'base_url = "http://x"\ncontext_window = 32768\n'
        '[models.overrides]\n'
        '[models.temperature]\ncoding = 0.0\nreasoning = 0.0\nclassifier = 0.0\n'
        '[testing]\ntest_command = "pytest tests/"\ntimeout = 120\n'
        '[report]\nmax_section_revision_rounds = 1\nmax_coherence_revision_rounds = 1\n'
    )


def test_run_generates_report_when_missing(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-1",
            status="complete",
            parts_completed=1,
            steps_completed=1,
            report_id=None,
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


def test_run_reuses_existing_report_id(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-2",
            status="partial",
            parts_completed=1,
            steps_completed=0,
            report_id=42,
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


def test_run_fails_when_solve_fails(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-3",
            status="failed",
        ),
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert "report skipped" in result.output.lower()


def test_run_fails_on_report_task_id_mismatch(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-4",
            status="complete",
            report_id=50,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run._load_existing_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Report task_id mismatch")),
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert "task_id mismatch" in result.output.lower()


def test_run_fails_when_report_generation_fails(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

    monkeypatch.setattr(
        "clean_room_agent.commands.run.run_orchestrator",
        lambda *args, **kwargs: OrchestratorResult(
            task_id="TASK-6",
            status="complete",
            report_id=None,
        ),
    )
    monkeypatch.setattr(
        "clean_room_agent.commands.run.generate_report",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path)])
    assert result.exit_code != 0
    assert "report generation failed" in result.output.lower()


def test_run_updates_trace_task_id(monkeypatch, tmp_path):
    _write_min_config(tmp_path)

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
        ),
    )
    monkeypatch.setattr("clean_room_agent.commands.run._load_existing_report", lambda *a, **k: "# Abstract\nreused\n")
    monkeypatch.setattr("clean_room_agent.commands.run._log_report_reuse", lambda *a, **k: None)

    runner = CliRunner()
    result = runner.invoke(cli, ["run", "do task", "--repo", str(tmp_path), "--trace"])
    assert result.exit_code == 0
    assert trace.updated == "TASK-5"
