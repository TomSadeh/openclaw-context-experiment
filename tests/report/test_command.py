"""Tests for `cra report` command wiring."""

from click.testing import CliRunner

from clean_room_agent.cli import cli
from clean_room_agent.report.dataclasses import ReportResult


def test_report_command_invokes_orchestrator(monkeypatch, tmp_path):
    clean_room = tmp_path / ".clean_room"
    clean_room.mkdir()
    (clean_room / "config.toml").write_text(
        '[models]\nprovider = "ollama"\ncoding = "m"\nreasoning = "m"\n'
        'base_url = "http://x"\ncontext_window = 32768\n'
        '[models.overrides]\n'
        '[models.temperature]\ncoding = 0.0\nreasoning = 0.0\nclassifier = 0.0\n'
        '[report]\nmax_sections = 8\nmax_section_revision_rounds = 1\nmax_coherence_revision_rounds = 1\n'
    )

    def _fake_generate(repo_path, target_task_id, config, trace_logger=None):
        _ = (repo_path, config, trace_logger)
        return ReportResult(
            report_id=7,
            task_id=target_task_id,
            report_task_id="report:TASK-7:abcd1234",
            status="complete",
            content="# Abstract\nok\n",
            citations_json="[]",
            context_package_id=1,
            context_package_sha256="a" * 64,
        )

    monkeypatch.setattr("clean_room_agent.commands.report.generate_report", _fake_generate)
    runner = CliRunner()
    result = runner.invoke(cli, ["report", "TASK-7", "--repo", str(tmp_path)])
    assert result.exit_code == 0
    assert "Report ID: 7" in result.output
    assert "Task ID: TASK-7" in result.output

