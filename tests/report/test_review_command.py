"""Tests for `cra review` command wiring."""

from click.testing import CliRunner

from clean_room_agent.cli import cli
from clean_room_agent.report.dataclasses import ReviewResult


def test_review_command_invokes_orchestrator(monkeypatch, tmp_path):
    clean_room = tmp_path / ".clean_room"
    clean_room.mkdir()
    (clean_room / "config.toml").write_text(
        '[models]\nprovider = "ollama"\ncoding = "m"\nreasoning = "m"\n'
        'base_url = "http://x"\ncontext_window = 32768\n'
        '[models.overrides]\n'
        '[models.temperature]\ncoding = 0.0\nreasoning = 0.0\nclassifier = 0.0\n'
        '[review]\nmax_citation_audit_items = 200\nmax_omission_scan_items = 200\n'
    )

    def _fake_generate(repo_path, report_id, config, trace_logger=None):
        _ = (repo_path, config, trace_logger)
        return ReviewResult(
            review_id=11,
            report_id=report_id,
            task_id="TASK-11",
            review_task_id="review:11:abcd1234",
            citations_checked=4,
            citations_verified=3,
            recommendation="revise",
            score=0.7,
            summary="One omission found.",
        )

    monkeypatch.setattr("clean_room_agent.commands.review.generate_review", _fake_generate)
    runner = CliRunner()
    result = runner.invoke(cli, ["review", "11", "--repo", str(tmp_path)])
    assert result.exit_code == 0
    assert "Review ID: 11" in result.output
    assert "Recommendation: revise" in result.output

