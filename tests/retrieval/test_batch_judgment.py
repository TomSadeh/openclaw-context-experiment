"""Tests for retrieval/batch_judgment.py."""

from unittest.mock import MagicMock

from clean_room_agent.retrieval.batch_judgment import run_binary_judgment


def _mock_llm(response_text: str):
    llm = MagicMock()
    llm.flush = MagicMock()
    llm.config.context_window = 32768
    llm.config.max_tokens = 4096
    response = MagicMock()
    response.text = response_text
    llm.complete.return_value = response
    return llm


def test_binary_yes_no_case_insensitive():
    llm = _mock_llm("YeS")
    verdicts, omitted = run_binary_judgment(
        ["item"],
        system_prompt="sys",
        task_context="task\n",
        llm=llm,
        format_item=lambda x: x,
        stage_name="scope",
    )
    assert verdicts[0] is True
    assert omitted == set()


def test_json_fallback_uses_original_response_text(monkeypatch):
    llm = _mock_llm('{"verdict":"yes","note":"MixedCaseValue"}')
    captured = {}

    def _fake_parse(text, context):
        captured["text"] = text
        captured["context"] = context
        return {"verdict": "yes"}

    monkeypatch.setattr(
        "clean_room_agent.retrieval.batch_judgment.parse_json_response",
        _fake_parse,
    )

    verdicts, omitted = run_binary_judgment(
        ["item"],
        system_prompt="sys",
        task_context="task\n",
        llm=llm,
        format_item=lambda x: x,
        stage_name="precision",
    )

    assert verdicts[0] is True
    assert omitted == set()
    assert captured["text"] == '{"verdict":"yes","note":"MixedCaseValue"}'
    assert captured["context"] == "precision_binary"
