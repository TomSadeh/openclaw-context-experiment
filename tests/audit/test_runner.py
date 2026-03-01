"""Tests for audit runner internals."""

import pytest

from clean_room_agent.audit.runner import _get_parse_success_rate
from clean_room_agent.db.raw_queries import insert_retrieval_llm_call


class TestParseSuccessRate:
    def test_zero_calls_raises(self, raw_conn):
        with pytest.raises(ValueError, match="zero retrieval_llm_calls"):
            _get_parse_success_rate(raw_conn, "task-zero")

    def test_computes_ratio_from_logged_calls(self, raw_conn):
        insert_retrieval_llm_call(
            raw_conn, "task-rate", "scope", "model",
            "prompt1", "response1", 10, 5, 1,
            stage_name="scope",
        )
        insert_retrieval_llm_call(
            raw_conn, "task-rate", "scope", "model",
            "prompt2", "", 10, 5, 1,
            stage_name="scope",
        )
        raw_conn.commit()

        rate = _get_parse_success_rate(raw_conn, "task-rate")
        assert rate == 0.5
