"""Serialization tests for retrieval dataclasses."""

from clean_room_agent.retrieval.dataclasses import (
    BudgetConfig,
    ContextPackage,
    FileContent,
    TaskQuery,
)


def test_file_content_roundtrip():
    fc = FileContent(
        file_id=1,
        path="src/a.py",
        language="python",
        content="print('x')",
        token_estimate=10,
        detail_level="primary",
        included_symbols=["f"],
        metadata_summary="summary",
    )
    assert FileContent.from_dict(fc.to_dict()) == fc


def test_context_package_roundtrip():
    task = TaskQuery(
        raw_task="fix bug",
        task_id="TASK-1",
        mode="implement",
        repo_id=1,
        mentioned_files=["src/a.py"],
        mentioned_symbols=["f"],
        keywords=["bug"],
        error_patterns=["TypeError"],
        task_type="bug_fix",
        intent_summary="fix type issue",
        seed_file_ids=[1],
        seed_symbol_ids=[2],
    )
    cp = ContextPackage(
        task=task,
        files=[
            FileContent(
                file_id=1,
                path="src/a.py",
                language="python",
                content="def f():\n    return 1\n",
                token_estimate=20,
                detail_level="primary",
                included_symbols=["f"],
                metadata_summary="core logic",
            )
        ],
        total_token_estimate=20,
        budget=BudgetConfig(context_window=32768, reserved_tokens=4096),
        metadata={"k": "v"},
        environment_brief="dev mode",
    )
    rebuilt = ContextPackage.from_dict(cp.to_dict())
    assert rebuilt == cp

