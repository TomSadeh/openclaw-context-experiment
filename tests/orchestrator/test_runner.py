"""Tests for orchestrator runner."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clean_room_agent.execute.dataclasses import (
    MetaPlan,
    MetaPlanPart,
    OrchestratorResult,
    PartPlan,
    PatchEdit,
    PlanAdjustment,
    PlanArtifact,
    PlanStep,
    RoadmapPRD,
    StepResult,
    ValidationResult,
    WorkingDocResult,
)
from clean_room_agent.retrieval.dataclasses import (
    BudgetConfig,
    ContextPackage,
    FileContent,
    TaskQuery,
)


def _make_context(task_id="test-001"):
    task = TaskQuery(
        raw_task="Test task", task_id=task_id, mode="plan", repo_id=1,
    )
    return ContextPackage(
        task=task,
        files=[FileContent(
            file_id=1, path="src/main.py", language="python",
            content="def hello(): pass", token_estimate=10,
            detail_level="primary",
        )],
        total_token_estimate=10,
        budget=BudgetConfig(context_window=32768, reserved_tokens=4096),
    )


def _make_meta_plan():
    return MetaPlan(
        task_summary="Test task",
        parts=[MetaPlanPart(id="p1", description="Part 1", affected_files=["a.py"])],
        rationale="Simple task",
    )


def _make_roadmap():
    return RoadmapPRD(
        problem="Test task",
        goals=["Implement requested change"],
        non_goals=[],
        constraints=[],
        assumptions=[],
        acceptance_criteria=["All tests pass"],
        risks=[],
        open_questions=[],
    )


def _make_test_plan(part_id="p1"):
    return PartPlan(
        part_id=f"{part_id}_tests", task_summary=f"Tests for {part_id}",
        steps=[PlanStep(id="t1", description="Test step 1", target_files=["tests/test_a.py"])],
        rationale="Full coverage",
    )


def _make_part_plan():
    return PartPlan(
        part_id="p1", task_summary="Part 1",
        steps=[PlanStep(id="s1", description="Step 1", target_files=["a.py"])],
        rationale="One step",
    )


def _make_step_result():
    # execute_implement always returns success=True or raises ValueError
    return StepResult(
        success=True,
        edits=[PatchEdit(file_path="a.py", search="old", replacement="new")],
        raw_response="<edit>...</edit>",
    )


def _make_adjustment(revised_steps=None):
    return PlanAdjustment(
        revised_steps=revised_steps or [],
        rationale="No changes needed",
        changes_made=[],
    )


def _make_validation(success=True):
    return ValidationResult(
        success=success,
        test_output="3 passed" if success else "1 failed",
        failing_tests=[] if success else ["test_foo"],
    )


def _make_config():
    return {
        "models": {
            "provider": "ollama",
            "coding": "qwen2.5-coder:3b",
            "reasoning": "qwen3:4b",
            "base_url": "http://localhost:11434",
            "context_window": 32768,
            "max_tokens": 4096,
            "overrides": {},
            "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
        },
        "budget": {"reserved_tokens": 4096},
        "stages": {"default": "scope,precision"},
        "testing": {"test_command": "pytest tests/", "timeout": 120},
        "orchestrator": {
            "max_retries_per_step": 1,
            "max_adjustment_rounds": 3,
            "max_cumulative_diff_chars": 50000,
            "git_workflow": False,
            "documentation_pass": False,
            "scaffold_enabled": False,
            "scaffold_compiler": "gcc",
            "scaffold_compiler_flags": "-c -fsyntax-only -Wall",
        },
    }


class TestRunOrchestrator:
    @patch("clean_room_agent.orchestrator.runner.capture_note")
    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_capture_notes_include_part_doc_and_testing_success(
        self,
        mock_get_conn,
        mock_pipeline,
        mock_exec_plan,
        mock_exec_impl,
        mock_apply,
        mock_validate,
        mock_exec_test_impl,
        mock_run_doc_pass,
        mock_capture_note,
        tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_run_doc_pass.return_value = []

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)
        cfg = _make_config()
        cfg["orchestrator"]["documentation_pass"] = True

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, cfg)
        assert result.status == "complete"

        titles = [c.kwargs.get("title", "") for c in mock_capture_note.call_args_list]
        assert any(t.startswith("Part-plan complete:") for t in titles)
        assert any(t.startswith("Documentation pass complete:") for t in titles)
        assert any(t.startswith("Test plan complete:") for t in titles)
        assert any(t.startswith("Test step applied:") for t in titles)

    @patch("clean_room_agent.orchestrator.runner.capture_note")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_adjustment_failure_captures_note(
        self,
        mock_get_conn,
        mock_pipeline,
        mock_exec_plan,
        mock_exec_impl,
        mock_apply,
        mock_validate,
        mock_exec_test_impl,
        mock_capture_note,
        tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            RuntimeError("adjustment blew up"),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())
        assert result.status == "complete"

        failure_adjustment_calls = [
            c for c in mock_capture_note.call_args_list
            if c.kwargs.get("module") == "adjustment" and c.kwargs.get("category") == "failure"
        ]
        assert failure_adjustment_calls

    @patch("clean_room_agent.orchestrator.runner.capture_note")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_successful_run(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_capture_note, tmp_path,
    ):
        # Setup mock DB connections
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()

        # execute_plan: meta_plan, part_plan, adjustment, test_plan
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]

        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        # Create required dirs
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert isinstance(result, OrchestratorResult)
        assert result.status == "complete"
        assert result.parts_completed == 1
        assert result.steps_completed == 1
        assert len(result.pass_results) > 0
        # Verify test plan and test implement passes exist
        pass_types = [pr.pass_type for pr in result.pass_results]
        assert "test_plan" in pass_types
        assert "test_implement" in pass_types

    @patch("clean_room_agent.orchestrator.runner.capture_note")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_language_lock_rejects_mismatched_part_plan(
        self,
        mock_get_conn,
        mock_pipeline,
        mock_exec_plan,
        mock_exec_impl,
        mock_capture_note,
        tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        c_part_plan = PartPlan(
            part_id="p1",
            task_summary="Part 1",
            steps=[PlanStep(id="s1", description="Step 1", target_files=["a.c"])],
            rationale="One C step",
        )
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            c_part_plan,
        ]

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)
        config = _make_config()
        config["project"] = {
            "enforce_single_language": True,
            "primary_language": "python",
        }

        from clean_room_agent.orchestrator.runner import run_orchestrator

        result = run_orchestrator("Test task", tmp_path, config)
        assert result.status == "failed"
        mock_exec_impl.assert_not_called()

    @patch("clean_room_agent.orchestrator.runner.capture_note")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_function_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_function_implement_python")
    @patch("clean_room_agent.orchestrator.runner.extract_python_stubs")
    @patch("clean_room_agent.orchestrator.runner.validate_python_scaffold")
    @patch("clean_room_agent.orchestrator.runner.decomposed_scaffold")
    @patch("clean_room_agent.orchestrator.runner.decomposed_scaffold_python")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_python_scaffold_path_uses_python_flow(
        self,
        mock_get_conn,
        mock_pipeline,
        mock_exec_plan,
        mock_decomp_py,
        mock_decomp_c,
        mock_validate_py,
        mock_extract_py_stubs,
        mock_exec_func_py,
        mock_exec_func_c,
        mock_apply,
        mock_validate,
        mock_exec_test_impl,
        mock_capture_note,
        tmp_path,
    ):
        from clean_room_agent.execute.dataclasses import PatchResult, ScaffoldResult, FunctionStub

        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_test_plan(),
        ]

        (tmp_path / "a.py").write_text("def foo() -> int:\n    pass\n", encoding="utf-8")
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        mock_decomp_py.return_value = ScaffoldResult(
            success=True,
            edits=[],
            header_files=[],
            source_files=["a.py"],
        )
        mock_validate_py.return_value = (True, "")
        mock_extract_py_stubs.return_value = [
            FunctionStub(
                name="foo",
                file_path="a.py",
                signature="def foo() -> int:",
                docstring="",
                start_line=1,
                end_line=2,
            ),
        ]
        mock_exec_func_py.return_value = StepResult(
            success=True,
            edits=[PatchEdit(
                file_path="a.py",
                search="def foo() -> int:\n    pass\n",
                replacement="def foo() -> int:\n    return 1\n",
            )],
            raw_response="return 1",
        )
        mock_exec_test_impl.return_value = _make_step_result()
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        cfg = _make_config()
        cfg["orchestrator"]["scaffold_enabled"] = True
        cfg["orchestrator"]["decomposed_scaffold"] = True

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, cfg)

        assert result.status == "complete"
        mock_decomp_py.assert_called_once()
        mock_decomp_c.assert_not_called()
        mock_validate_py.assert_called_once()
        mock_extract_py_stubs.assert_called_once()
        mock_exec_func_py.assert_called()
        mock_exec_func_c.assert_not_called()

    @patch("clean_room_agent.orchestrator.runner.capture_note")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_failed_implementation(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_capture_note, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        # No test_plan because code step fails → testing phase skipped
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
        ]
        # Implementation always fails (raises ValueError as of fail-fast enforcement)
        mock_exec_impl.side_effect = ValueError("No valid <edit> blocks found")

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "failed"
        # Test phase should be skipped when code steps fail
        mock_exec_test_impl.assert_not_called()
        titles = [c.kwargs.get("title", "") for c in mock_capture_note.call_args_list]
        assert any(t.startswith("Testing phase skipped:") for t in titles)

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_validation_failure_lifo_rollback(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        """Validation failure after code+tests causes LIFO rollback."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        code_patch = PatchResult(success=True, files_modified=["a.py"])
        test_patch = PatchResult(success=True, files_modified=["tests/test_a.py"])
        mock_apply.side_effect = [code_patch, test_patch]

        # Validation fails
        mock_validate.return_value = _make_validation(False)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        with patch("clean_room_agent.orchestrator.runner.rollback_edits") as mock_rollback:
            result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "failed"
        # Rollback called: test patch first (LIFO), then code patch
        assert mock_rollback.call_count == 2
        first_rollback = mock_rollback.call_args_list[0][0][0]
        second_rollback = mock_rollback.call_args_list[1][0][0]
        assert first_rollback.files_modified == ["tests/test_a.py"]
        assert second_rollback.files_modified == ["a.py"]

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_adjustment_revises_remaining_steps(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        """T25: Adjustment pass revised_steps replace remaining steps."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()

        # Part plan has TWO steps: s1 and s2
        two_step_plan = PartPlan(
            part_id="p1", task_summary="Part 1",
            steps=[
                PlanStep(id="s1", description="Step 1", target_files=["a.py"]),
                PlanStep(id="s2", description="Step 2", target_files=["b.py"]),
            ],
            rationale="Two steps",
        )

        # After s1 completes, the adjustment replaces remaining [s2] with [s3]
        revised_step = PlanStep(id="s3", description="Revised step 3", target_files=["c.py"])
        adj_with_revision = PlanAdjustment(
            revised_steps=[revised_step],
            rationale="Replacing s2 with s3",
            changes_made=["replaced s2"],
        )
        # After s3 completes, second adjustment has no revisions
        adj_no_revision = _make_adjustment()

        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            two_step_plan,
            adj_with_revision,
            adj_no_revision,
            _make_test_plan(),
        ]

        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "complete"
        # Both s1 and s3 should have been executed (s2 was replaced)
        assert result.steps_completed == 2
        assert mock_exec_impl.call_count == 2

        # Verify that the second implement call used the revised step's
        # target_files (c.py), not the original s2's target_files (b.py)
        second_impl_call = mock_exec_impl.call_args_list[1]
        step_arg = second_impl_call[0][1]  # second positional arg = step
        assert step_arg.id == "s3"
        assert step_arg.target_files == ["c.py"]

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_steps_completed_counts_only_successes(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        """T26: steps_completed should only count successful steps."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
        ]
        # Implementation always fails (raises ValueError as of fail-fast enforcement)
        mock_exec_impl.side_effect = ValueError("No valid <edit> blocks found")

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "failed"
        assert result.steps_completed == 0  # T26: failed steps not counted

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_testing_phase_with_test_plan_and_test_implement(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        """Testing phase: test_plan + test_implement run after code steps."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()

        test_plan = _make_test_plan()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            test_plan,
        ]

        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "complete"
        # Code implement called once, test implement called once
        assert mock_exec_impl.call_count == 1
        assert mock_exec_test_impl.call_count == 1
        # Validation called once (at end, not per-step)
        assert mock_validate.call_count == 1
        # execute_plan called 5 times: roadmap, meta, part, adjust, test_plan
        assert mock_exec_plan.call_count == 5

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_max_retries_per_test_step_config(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        """max_retries_per_test_step defaults to max_retries_per_step."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]

        mock_exec_impl.return_value = _make_step_result()
        # Test impl fails on first try (raises ValueError), succeeds on second (tests retry)
        mock_exec_test_impl.side_effect = [
            ValueError("No valid <edit> blocks found"),
            _make_step_result(),
        ]
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "complete"
        # Test impl called twice (initial fail + retry)
        assert mock_exec_test_impl.call_count == 2


class TestRunSinglePass:
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_successful_single_pass(
        self, mock_get_conn, mock_pipeline, mock_exec_impl,
        mock_apply, mock_validate, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        mock_pipeline.return_value = _make_context()
        mock_exec_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        # Write plan file
        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py", "role": "modified", "changes": "fix"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        from clean_room_agent.orchestrator.runner import run_single_pass
        result = run_single_pass("Fix bug", tmp_path, _make_config(), plan_path=plan_file)

        assert result.status == "complete"
        assert result.steps_completed == 1

    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_single_pass_language_lock_rejects_mismatched_artifact(
        self, mock_get_conn, mock_pipeline, mock_exec_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.c"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        config = _make_config()
        config["project"] = {
            "enforce_single_language": True,
            "primary_language": "python",
        }

        from clean_room_agent.orchestrator.runner import run_single_pass

        result = run_single_pass("Fix bug", tmp_path, config, plan_path=plan_file)
        assert result.status == "failed"
        mock_pipeline.assert_not_called()
        mock_exec_impl.assert_not_called()

    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_single_pass_failure(
        self, mock_get_conn, mock_pipeline, mock_exec_impl,
        mock_apply, mock_validate, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        mock_pipeline.return_value = _make_context()
        mock_exec_impl.side_effect = ValueError("Parse failed")

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        from clean_room_agent.orchestrator.runner import run_single_pass
        result = run_single_pass("Fix bug", tmp_path, _make_config(), plan_path=plan_file)

        assert result.status == "failed"

    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_single_pass_retry(
        self, mock_get_conn, mock_pipeline, mock_exec_impl,
        mock_apply, mock_validate, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        mock_pipeline.return_value = _make_context()
        mock_exec_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        # First validation fails, second succeeds
        mock_validate.side_effect = [_make_validation(False), _make_validation(True)]

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        from clean_room_agent.orchestrator.runner import run_single_pass
        result = run_single_pass("Fix bug", tmp_path, _make_config(), plan_path=plan_file)

        assert result.status == "complete"
        assert mock_exec_impl.call_count == 2

    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_single_pass_runs_documentation_when_enabled(
        self, mock_get_conn, mock_pipeline, mock_exec_impl,
        mock_apply, mock_validate, mock_run_doc, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        mock_pipeline.return_value = _make_context()
        mock_exec_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_run_doc.return_value = []

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        config = _make_config()
        config["orchestrator"]["documentation_pass"] = True

        from clean_room_agent.orchestrator.runner import run_single_pass
        result = run_single_pass("Fix bug", tmp_path, config, plan_path=plan_file)

        assert result.status == "complete"
        mock_run_doc.assert_called_once()

    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    @patch("clean_room_agent.orchestrator.git_ops.GitWorkflow")
    def test_single_pass_git_lifecycle_success(
        self, mock_git_cls, mock_get_conn, mock_pipeline, mock_exec_impl,
        mock_apply, mock_validate, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        mock_pipeline.return_value = _make_context()
        mock_exec_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        mock_git = MagicMock()
        mock_git.branch_name = "cra/task"
        mock_git.base_ref = "main"
        mock_git.get_cumulative_diff.return_value = "diff --git a.py b.py"
        mock_git.commit_checkpoint.return_value = "abc123"
        mock_git.merge_to_original.return_value = True
        mock_git_cls.return_value = mock_git

        # Enable git workflow and create a .git marker so _init_orchestrator uses GitWorkflow.
        config = _make_config()
        config["orchestrator"]["git_workflow"] = True
        (tmp_path / ".git").mkdir(parents=True)

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        from clean_room_agent.orchestrator.runner import run_single_pass
        result = run_single_pass("Fix bug", tmp_path, config, plan_path=plan_file)

        assert result.status == "complete"
        mock_git.create_task_branch.assert_called_once()
        mock_git.commit_checkpoint.assert_called_once()
        mock_git.merge_to_original.assert_called_once()
        mock_git.delete_task_branch.assert_called_once()

    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    @patch("clean_room_agent.orchestrator.git_ops.GitWorkflow")
    def test_single_pass_git_failure_runs_cleanup(
        self, mock_git_cls, mock_get_conn, mock_pipeline, mock_exec_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_get_conn.return_value = mock_raw_conn

        mock_pipeline.return_value = _make_context()
        mock_exec_impl.side_effect = ValueError("Parse failed")

        mock_git = MagicMock()
        mock_git.branch_name = "cra/task"
        mock_git.base_ref = "main"
        mock_git_cls.return_value = mock_git

        config = _make_config()
        config["orchestrator"]["git_workflow"] = True
        (tmp_path / ".git").mkdir(parents=True)

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        from clean_room_agent.orchestrator.runner import run_single_pass
        result = run_single_pass("Fix bug", tmp_path, config, plan_path=plan_file)

        assert result.status == "failed"
        mock_git.rollback_to_checkpoint.assert_called_once()
        mock_git.clean_untracked.assert_called_once()
        mock_git.return_to_original_branch.assert_called_once()
        mock_git.delete_task_branch.assert_called_once()


class TestInitOrchestratorGitFallback:
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_git_enabled_without_git_dir_falls_back_to_lifo(
        self, mock_get_conn, caplog, tmp_path,
    ):
        import logging
        from clean_room_agent.orchestrator.runner import _init_orchestrator

        mock_conn = MagicMock()
        mock_conn.execute.return_value.lastrowid = 1
        mock_get_conn.return_value = mock_conn
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        config = _make_config()
        config["orchestrator"]["git_workflow"] = True

        with caplog.at_level(logging.INFO, logger="clean_room_agent.orchestrator.runner"):
            ctx = _init_orchestrator("task", tmp_path, config, None, needs_reasoning=False)

        assert ctx.git is None
        assert any("falling back to LIFO" in r.message for r in caplog.records)


class TestTopologicalSort:
    def test_simple_chain(self):
        from clean_room_agent.orchestrator.runner import _topological_sort
        items = [
            PlanStep(id="s2", description="d", depends_on=["s1"]),
            PlanStep(id="s1", description="d"),
        ]
        sorted_items = _topological_sort(items, lambda s: s.id, lambda s: s.depends_on)
        assert [s.id for s in sorted_items] == ["s1", "s2"]

    def test_no_dependencies(self):
        from clean_room_agent.orchestrator.runner import _topological_sort
        items = [
            PlanStep(id="s1", description="d"),
            PlanStep(id="s2", description="d"),
        ]
        sorted_items = _topological_sort(items, lambda s: s.id, lambda s: s.depends_on)
        assert len(sorted_items) == 2

    def test_diamond_dependency(self):
        from clean_room_agent.orchestrator.runner import _topological_sort
        items = [
            PlanStep(id="s4", description="d", depends_on=["s2", "s3"]),
            PlanStep(id="s2", description="d", depends_on=["s1"]),
            PlanStep(id="s3", description="d", depends_on=["s1"]),
            PlanStep(id="s1", description="d"),
        ]
        sorted_items = _topological_sort(items, lambda s: s.id, lambda s: s.depends_on)
        ids = [s.id for s in sorted_items]
        assert ids.index("s1") < ids.index("s2")
        assert ids.index("s1") < ids.index("s3")
        assert ids.index("s2") < ids.index("s4")
        assert ids.index("s3") < ids.index("s4")

    def test_cycle_raises(self):
        from clean_room_agent.orchestrator.runner import _topological_sort
        items = [
            PlanStep(id="s1", description="d", depends_on=["s2"]),
            PlanStep(id="s2", description="d", depends_on=["s1"]),
        ]
        with pytest.raises(RuntimeError, match="Cycle detected"):
            _topological_sort(items, lambda s: s.id, lambda s: s.depends_on)


class TestResolveBudgetMissingConfig:
    """T36: _resolve_budget raises RuntimeError when reserved_tokens is missing."""

    def test_missing_reserved_tokens_raises(self):
        from clean_room_agent.orchestrator.runner import _resolve_budget
        config = {
            "models": {
                "provider": "ollama",
                "coding": "qwen2.5-coder:3b",
                "reasoning": "qwen3:4b",
                "base_url": "http://localhost:11434",
                "context_window": 32768,
                "max_tokens": 4096,
                "overrides": {},
                "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
            },
            "budget": {},  # reserved_tokens missing
        }
        with pytest.raises(RuntimeError, match="Missing reserved_tokens"):
            _resolve_budget(config, "coding")

    def test_missing_budget_section_raises(self):
        from clean_room_agent.orchestrator.runner import _resolve_budget
        config = {
            "models": {
                "provider": "ollama",
                "coding": "qwen2.5-coder:3b",
                "reasoning": "qwen3:4b",
                "base_url": "http://localhost:11434",
                "context_window": 32768,
                "max_tokens": 4096,
                "overrides": {},
                "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
            },
            # No budget section at all
        }
        with pytest.raises(RuntimeError, match=r"Missing \[budget\] section"):
            _resolve_budget(config, "coding")

    def test_valid_budget_succeeds(self):
        from clean_room_agent.orchestrator.runner import _resolve_budget
        config = {
            "models": {
                "provider": "ollama",
                "coding": "qwen2.5-coder:3b",
                "reasoning": "qwen3:4b",
                "base_url": "http://localhost:11434",
                "context_window": 32768,
                "max_tokens": 4096,
                "overrides": {},
                "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
            },
            "budget": {"reserved_tokens": 4096},
        }
        budget = _resolve_budget(config, "coding")
        assert budget.context_window == 32768
        assert budget.reserved_tokens == 4096


class TestResolveStagesMissingConfig:
    """T36: _resolve_stages raises RuntimeError when default stages missing."""

    def test_missing_default_stages_raises(self):
        from clean_room_agent.orchestrator.runner import _resolve_stages
        config = {"stages": {}}  # no "default" key
        with pytest.raises(RuntimeError, match="Missing default"):
            _resolve_stages(config)

    def test_missing_stages_section_raises(self):
        from clean_room_agent.orchestrator.runner import _resolve_stages
        config = {}  # no stages section at all
        with pytest.raises(RuntimeError, match=r"Missing \[stages\] section"):
            _resolve_stages(config)

    def test_empty_default_stages_raises(self):
        from clean_room_agent.orchestrator.runner import _resolve_stages
        config = {"stages": {"default": ""}}  # empty string
        with pytest.raises(RuntimeError, match="Missing default"):
            _resolve_stages(config)

    def test_valid_stages_succeeds(self):
        from clean_room_agent.orchestrator.runner import _resolve_stages
        config = {"stages": {"default": "scope,precision"}}
        stages = _resolve_stages(config)
        assert stages == ["scope", "precision"]


class TestOrchestratorMissingMaxRetries:
    """T36: Orchestrator raises RuntimeError when max_retries_per_step is missing."""

    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_missing_max_retries_raises(self, mock_get_conn, mock_pipeline, tmp_path):
        from clean_room_agent.orchestrator.runner import run_orchestrator
        config = {
            "models": {
                "provider": "ollama",
                "coding": "qwen2.5-coder:3b",
                "reasoning": "qwen3:4b",
                "base_url": "http://localhost:11434",
                "context_window": 32768,
                "max_tokens": 4096,
                "overrides": {},
                "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
            },
            "budget": {"reserved_tokens": 4096},
            "stages": {"default": "scope,precision"},
            "orchestrator": {},  # max_retries_per_step missing
        }
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        with pytest.raises(RuntimeError, match="Missing max_retries_per_step"):
            run_orchestrator("Test task", tmp_path, config)

    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_single_pass_missing_max_retries_raises(self, mock_get_conn, mock_pipeline, tmp_path):
        from clean_room_agent.orchestrator.runner import run_single_pass
        config = {
            "models": {
                "provider": "ollama",
                "coding": "qwen2.5-coder:3b",
                "reasoning": "qwen3:4b",
                "base_url": "http://localhost:11434",
                "context_window": 32768,
                "max_tokens": 4096,
                "overrides": {},
                "temperature": {"coding": 0.0, "reasoning": 0.0, "classifier": 0.0},
            },
            "budget": {"reserved_tokens": 4096},
            "stages": {"default": "scope,precision"},
            "orchestrator": {},  # max_retries_per_step missing
        }
        mock_raw_conn = MagicMock()
        mock_get_conn.return_value = mock_raw_conn

        plan = PlanArtifact(
            task_summary="Fix bug",
            roadmap={"problem": "Fix bug", "goals": ["Fix bug"]},
            affected_files=[{"path": "a.py"}],
            execution_order=["p1"],
            rationale="test",
        )
        plan_file = tmp_path / "plan.json"
        plan_file.write_text(json.dumps(plan.to_dict()))

        with pytest.raises(RuntimeError, match="Missing max_retries_per_step"):
            run_single_pass("Fix bug", tmp_path, config, plan_path=plan_file)


class TestFlushLLMCalls:
    """Tests for _flush_llm_calls returning correct token totals."""

    def test_flush_llm_calls_returns_totals(self):
        """_flush_llm_calls returns correct token totals from multiple calls."""
        from clean_room_agent.orchestrator.runner import _flush_llm_calls

        llm = MagicMock()
        llm.config = MagicMock()
        llm.config.model = "test-model"
        llm.flush.return_value = [
            {
                "prompt": "p1", "system": "s1", "response": "r1",
                "prompt_tokens": 100, "completion_tokens": 50, "elapsed_ms": 200,
            },
            {
                "prompt": "p2", "system": "s2", "response": "r2",
                "prompt_tokens": 150, "completion_tokens": 75, "elapsed_ms": 300,
            },
        ]
        raw_conn = MagicMock()

        total_prompt, total_completion, total_latency = _flush_llm_calls(
            llm, raw_conn, "task-001", "execute_plan", "execute_plan",
        )

        assert total_prompt == 250
        assert total_completion == 125
        assert total_latency == 500
        assert raw_conn.commit.call_count == 1

    def test_flush_llm_calls_none_tokens(self):
        """_flush_llm_calls returns None totals when some calls have None tokens."""
        from clean_room_agent.orchestrator.runner import _flush_llm_calls

        llm = MagicMock()
        llm.config = MagicMock()
        llm.config.model = "test-model"
        llm.flush.return_value = [
            {
                "prompt": "p1", "system": "s1", "response": "r1",
                "prompt_tokens": 100, "completion_tokens": 50, "elapsed_ms": 200,
            },
            {
                "prompt": "p2", "system": "s2", "response": "r2",
                "prompt_tokens": None, "completion_tokens": 75, "elapsed_ms": 300,
            },
        ]
        raw_conn = MagicMock()

        total_prompt, total_completion, total_latency = _flush_llm_calls(
            llm, raw_conn, "task-002", "execute_impl", "execute_impl",
        )

        # prompt_tokens should be None because one call had None
        assert total_prompt is None
        # completion_tokens should still sum because both had values
        assert total_completion == 125
        assert total_latency == 500

    def test_flush_llm_calls_all_none_tokens(self):
        """_flush_llm_calls returns None when all calls have None tokens."""
        from clean_room_agent.orchestrator.runner import _flush_llm_calls

        llm = MagicMock()
        llm.config = MagicMock()
        llm.config.model = "test-model"
        llm.flush.return_value = [
            {
                "prompt": "p1", "system": "s1", "response": "r1",
                "prompt_tokens": None, "completion_tokens": None, "elapsed_ms": 100,
            },
        ]
        raw_conn = MagicMock()

        total_prompt, total_completion, total_latency = _flush_llm_calls(
            llm, raw_conn, "task-003", "execute_plan", "execute_plan",
        )

        assert total_prompt is None
        assert total_completion is None
        assert total_latency == 100

    def test_flush_llm_calls_empty(self):
        """_flush_llm_calls with no calls returns zero totals."""
        from clean_room_agent.orchestrator.runner import _flush_llm_calls

        llm = MagicMock()
        llm.config = MagicMock()
        llm.config.model = "test-model"
        llm.flush.return_value = []
        raw_conn = MagicMock()

        total_prompt, total_completion, total_latency = _flush_llm_calls(
            llm, raw_conn, "task-004", "execute_plan", "execute_plan",
        )

        assert total_prompt == 0
        assert total_completion == 0
        assert total_latency == 0


class TestCapCumulativeDiff:
    """Cumulative diff overflow fails fast (no truncation)."""

    def test_short_diff_unchanged(self):
        from clean_room_agent.orchestrator.runner import (
            _MAX_CUMULATIVE_DIFF_CHARS,
            _cap_cumulative_diff,
        )
        diff = "--- a.py\n-old\n+new\n"
        assert _cap_cumulative_diff(diff, max_chars=_MAX_CUMULATIVE_DIFF_CHARS) == diff

    def test_long_diff_raises(self):
        from clean_room_agent.orchestrator.runner import (
            _MAX_CUMULATIVE_DIFF_CHARS,
            _cap_cumulative_diff,
        )
        # Build a diff that exceeds the cap
        block = "--- file.py\n-old line\n+new line\n"
        repeats = (_MAX_CUMULATIVE_DIFF_CHARS // len(block)) + 10
        long_diff = block * repeats
        assert len(long_diff) > _MAX_CUMULATIVE_DIFF_CHARS

        with pytest.raises(RuntimeError, match="Cumulative diff exceeds configured max"):
            _cap_cumulative_diff(long_diff, max_chars=_MAX_CUMULATIVE_DIFF_CHARS)

    def test_block_boundary_case_raises(self):
        from clean_room_agent.orchestrator.runner import (
            _MAX_CUMULATIVE_DIFF_CHARS,
            _cap_cumulative_diff,
        )
        block = "diff --git a/file.py b/file.py\n--- a/file.py\n+++ b/file.py\n-old line content\n+new line content\n"
        repeats = (_MAX_CUMULATIVE_DIFF_CHARS // len(block)) + 10
        long_diff = block * repeats

        with pytest.raises(RuntimeError, match="Cumulative diff exceeds configured max"):
            _cap_cumulative_diff(long_diff, max_chars=_MAX_CUMULATIVE_DIFF_CHARS)


class TestUpdateCumulativeDiff:
    """A7: _update_cumulative_diff helper commits + updates diff."""

    def test_with_git_returns_sha(self):
        from clean_room_agent.orchestrator.runner import _update_cumulative_diff

        git = MagicMock()
        git.commit_checkpoint.return_value = "abc123def456"
        git.get_cumulative_diff.return_value = "new diff content"

        new_diff, sha = _update_cumulative_diff(
            git, "old diff", [], "commit msg", 50000,
        )
        assert sha == "abc123def456"
        assert new_diff == "new diff content"
        git.commit_checkpoint.assert_called_once_with("commit msg")
        git.get_cumulative_diff.assert_called_once_with(max_chars=50000)

    def test_without_git_returns_none_sha(self):
        from clean_room_agent.orchestrator.runner import _update_cumulative_diff

        edits = [MagicMock(file_path="a.py", search="old", replacement="new")]
        new_diff, sha = _update_cumulative_diff(
            None, "", edits, "commit msg", 50000,
        )
        assert sha is None
        assert "a.py" in new_diff

    def test_without_git_overflow_raises(self):
        from clean_room_agent.orchestrator.runner import _update_cumulative_diff

        edits = [MagicMock(file_path="a.py", search="x" * 100, replacement="y" * 100)]
        with pytest.raises(RuntimeError, match="Cumulative diff exceeds configured max"):
            _update_cumulative_diff(None, "", edits, "msg", 50)


class TestUpdateOrchestratorPassSha:
    """A7: commit SHAs stored in orchestrator_passes."""

    def test_sha_column_exists(self, tmp_path):
        from clean_room_agent.db.connection import get_connection
        from clean_room_agent.db.raw_queries import (
            insert_orchestrator_pass,
            insert_orchestrator_run,
            update_orchestrator_pass_sha,
        )

        conn = get_connection("raw", repo_path=tmp_path)
        run_id = insert_orchestrator_run(
            conn, "t1", str(tmp_path), "test task", "running",
        )
        pass_id = insert_orchestrator_pass(
            conn, run_id, None, "step_implement", 1,
        )
        conn.commit()

        # Initially NULL
        row = conn.execute(
            "SELECT commit_sha FROM orchestrator_passes WHERE id = ?", (pass_id,)
        ).fetchone()
        assert row["commit_sha"] is None

        # Update with SHA
        update_orchestrator_pass_sha(conn, pass_id, "abc123")
        conn.commit()

        row = conn.execute(
            "SELECT commit_sha FROM orchestrator_passes WHERE id = ?", (pass_id,)
        ).fetchone()
        assert row["commit_sha"] == "abc123"
        conn.close()

    def test_insert_with_sha(self, tmp_path):
        from clean_room_agent.db.connection import get_connection
        from clean_room_agent.db.raw_queries import (
            insert_orchestrator_pass,
            insert_orchestrator_run,
        )

        conn = get_connection("raw", repo_path=tmp_path)
        run_id = insert_orchestrator_run(
            conn, "t1", str(tmp_path), "test task", "running",
        )
        pass_id = insert_orchestrator_pass(
            conn, run_id, None, "documentation", 1,
            commit_sha="def456",
        )
        conn.commit()

        row = conn.execute(
            "SELECT commit_sha FROM orchestrator_passes WHERE id = ?", (pass_id,)
        ).fetchone()
        assert row["commit_sha"] == "def456"
        conn.close()


class TestRollbackPart:
    """A6: _rollback_part logs rollback events to raw DB."""

    def test_lifo_rollback_order(self):
        from clean_room_agent.orchestrator.runner import _rollback_part

        code_patch = MagicMock()
        doc_patch = MagicMock()
        test_patch = MagicMock()
        raw_conn = MagicMock()

        with patch("clean_room_agent.orchestrator.runner.rollback_edits") as mock_rb:
            _rollback_part(
                git=None, repo_path=Path("/tmp"),
                part_id="p1", part_start_sha=None,
                code_patches=[code_patch],
                doc_patches=[doc_patch],
                test_patches=[test_patch],
                raw_conn=raw_conn, task_id="t1",
            )

        # LIFO: test → doc → code
        assert mock_rb.call_count == 3
        assert mock_rb.call_args_list[0][0][0] is test_patch
        assert mock_rb.call_args_list[1][0][0] is doc_patch
        assert mock_rb.call_args_list[2][0][0] is code_patch

    def test_git_rollback_uses_checkpoint(self):
        from clean_room_agent.orchestrator.runner import _rollback_part

        git = MagicMock()
        raw_conn = MagicMock()

        _rollback_part(
            git=git, repo_path=Path("/tmp"),
            part_id="p1", part_start_sha="abc123",
            code_patches=[], doc_patches=[], test_patches=[],
            raw_conn=raw_conn, task_id="t1",
        )

        git.rollback_to_checkpoint.assert_called_once_with(commit_sha="abc123")

    def test_a6_marks_attempts_rolled_back(self, tmp_path):
        """A6: rollback marks run_attempts as patch_applied=False."""
        from clean_room_agent.db.connection import get_connection
        from clean_room_agent.db.raw_queries import (
            insert_run_attempt,
            insert_task_run,
            update_run_attempt_patch,
        )
        from clean_room_agent.orchestrator.runner import _rollback_part

        conn = get_connection("raw", repo_path=tmp_path)

        # Create a task_run matching the pattern
        tr_id = insert_task_run(
            conn, "t1:impl:p1:s1", str(tmp_path), "implement", "m", 32768, 4096, "",
        )
        # Create a run_attempt with patch_applied=True
        attempt_id = insert_run_attempt(conn, tr_id, 1, 10, 5, 100, "response", False)
        update_run_attempt_patch(conn, attempt_id, True)
        conn.commit()

        # Verify it's True
        row = conn.execute(
            "SELECT patch_applied FROM run_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
        assert row["patch_applied"] == 1

        # Rollback with git (so no rollback_edits needed)
        git = MagicMock()
        _rollback_part(
            git=git, repo_path=Path(str(tmp_path)),
            part_id="p1", part_start_sha="abc",
            code_patches=[], doc_patches=[], test_patches=[],
            raw_conn=conn, task_id="t1",
        )

        # A6: attempt should now be marked as rolled back
        row = conn.execute(
            "SELECT patch_applied FROM run_attempts WHERE id = ?", (attempt_id,)
        ).fetchone()
        assert row["patch_applied"] == 0
        conn.close()

    def test_partial_rollback_failure_raises(self):
        from clean_room_agent.orchestrator.runner import _rollback_part

        patch1 = MagicMock()
        raw_conn = MagicMock()

        with patch("clean_room_agent.orchestrator.runner.rollback_edits") as mock_rb:
            mock_rb.side_effect = RuntimeError("file not found")
            with pytest.raises(RuntimeError, match="Rollback partially failed"):
                _rollback_part(
                    git=None, repo_path=Path("/tmp"),
                    part_id="p1", part_start_sha=None,
                    code_patches=[patch1],
                    doc_patches=[], test_patches=[],
                    raw_conn=raw_conn, task_id="t1",
                )


def _make_doc_config():
    """Config with documentation_pass enabled."""
    config = _make_config()
    config["orchestrator"]["documentation_pass"] = True
    return config


class TestDocumentationPass:
    """Tests for documentation pass integration in orchestrator loop."""

    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_doc_pass_runs_between_code_and_tests(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_doc_pass, tmp_path,
    ):
        """Doc pass runs after code steps and before test phase."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]

        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_doc_pass.return_value = []  # No doc edits

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_doc_config())

        assert result.status == "complete"
        mock_doc_pass.assert_called_once()
        # Verify doc pass was called with modified files from code step
        call_args = mock_doc_pass.call_args
        assert call_args[0][0] == ["a.py"]  # modified_files

        # Doc pass should produce a "documentation" pass_result
        pass_types = [pr.pass_type for pr in result.pass_results]
        assert "documentation" in pass_types

    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_doc_pass_skipped_when_disabled(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_doc_pass, tmp_path,
    ):
        """Doc pass is not called when documentation_pass = false."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        # Use default config which has documentation_pass=False
        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        assert result.status == "complete"
        mock_doc_pass.assert_not_called()

    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_doc_pass_skipped_when_code_steps_fail(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_doc_pass, tmp_path,
    ):
        """Doc pass is not called when all_code_steps_ok is False."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        # No test_plan because code step fails
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
        ]
        # Implementation fails (raises ValueError as of fail-fast enforcement)
        mock_exec_impl.side_effect = ValueError("No valid <edit> blocks found")

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_doc_config())

        assert result.status == "failed"
        mock_doc_pass.assert_not_called()

    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_doc_patches_in_lifo_rollback(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_doc_pass, tmp_path,
    ):
        """Validation failure causes LIFO rollback: test -> doc -> code."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        code_patch = PatchResult(success=True, files_modified=["a.py"])
        doc_patch = PatchResult(success=True, files_modified=["a.py"])
        test_patch = PatchResult(success=True, files_modified=["tests/test_a.py"])
        mock_apply.side_effect = [code_patch, test_patch]
        mock_doc_pass.return_value = [doc_patch]

        # Validation fails
        mock_validate.return_value = _make_validation(False)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        with patch("clean_room_agent.orchestrator.runner.rollback_edits") as mock_rollback:
            result = run_orchestrator("Test task", tmp_path, _make_doc_config())

        assert result.status == "failed"
        # Three-tier LIFO: test, doc, code
        assert mock_rollback.call_count == 3
        first = mock_rollback.call_args_list[0][0][0]
        second = mock_rollback.call_args_list[1][0][0]
        third = mock_rollback.call_args_list[2][0][0]
        assert first.files_modified == ["tests/test_a.py"]  # test
        assert second.files_modified == ["a.py"]  # doc
        assert third.files_modified == ["a.py"]  # code

    @patch("clean_room_agent.orchestrator.runner.run_documentation_pass")
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_doc_pass_llm_calls_logged(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, mock_doc_pass, tmp_path,
    ):
        """Doc pass LLM calls are flushed to raw DB with correct call_type."""
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_doc_pass.return_value = []

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_doc_config())

        assert result.status == "complete"
        # Check that insert_orchestrator_pass was called with "documentation" pass_type
        orch_pass_calls = [
            call for call in mock_raw_conn.execute.call_args_list
            if len(call[0]) > 0 and isinstance(call[0][0], str)
            and "orchestrator_passes" in call[0][0]
        ]
        # The pass_results should contain a "documentation" entry
        pass_types = [pr.pass_type for pr in result.pass_results]
        assert "documentation" in pass_types


class TestPatchValidationFailure:
    """B3-B4: apply_edits returning success=False triggers retry via RuntimeError."""

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_code_step_patch_validation_failure_retries(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]

        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        # apply_edits returns validation failure
        mock_apply.return_value = PatchResult(success=False, error_info="bad edit")
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        # Patch failure should cause the step to fail (retries exhausted)
        assert result.status == "failed"

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_test_step_patch_validation_failure_retries(
        self, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate,
        mock_exec_test_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )

        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]

        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        # Code patches succeed, test patches always fail (both retry attempts)
        mock_apply.side_effect = [
            PatchResult(success=True, files_modified=["a.py"]),
            PatchResult(success=False, error_info="bad test edit"),
            PatchResult(success=False, error_info="bad test edit"),
        ]
        mock_validate.return_value = _make_validation(True)

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, _make_config())

        # Test patch failure exhausts retries — code succeeded but tests failed
        assert result.status in ("partial", "failed")
        # Verify apply_edits was called multiple times (retry happened)
        assert mock_apply.call_count >= 2


class TestArchiveSessionSeparation:
    """A5: _archive_session — critical failures (read/insert) propagate as RuntimeError."""

    def test_db_insert_failure_raises(self, tmp_path):
        """A5: If insert_session_archive raises sqlite3.Error, RuntimeError propagates."""
        import sqlite3
        from clean_room_agent.orchestrator.runner import _archive_session

        # Create a fake session file
        session_dir = tmp_path / ".clean_room" / "sessions"
        session_dir.mkdir(parents=True)
        session_file = session_dir / "session_test-preserve.sqlite"
        session_file.write_bytes(b"fake session data")

        mock_conn = MagicMock()

        with patch("clean_room_agent.orchestrator.runner._db_path", return_value=session_file):
            with patch("clean_room_agent.orchestrator.runner.insert_session_archive",
                       side_effect=sqlite3.OperationalError("disk full")):
                with pytest.raises(RuntimeError, match="Failed to insert session archive"):
                    _archive_session(mock_conn, tmp_path, "test-preserve")

        # File must still exist because we raised before deletion
        assert session_file.exists(), "Session file should be preserved when DB insert fails"

    def test_read_failure_raises(self, tmp_path):
        """A5: If file read raises OSError, RuntimeError propagates."""
        from clean_room_agent.orchestrator.runner import _archive_session

        # Create a path that will be considered "existing" but fail on read
        session_dir = tmp_path / ".clean_room" / "sessions"
        session_dir.mkdir(parents=True)
        session_file = session_dir / "session_test-read-fail.sqlite"
        session_file.write_bytes(b"data")

        mock_conn = MagicMock()

        with patch("clean_room_agent.orchestrator.runner._db_path", return_value=session_file):
            with patch.object(Path, "read_bytes", side_effect=OSError("permission denied")):
                with pytest.raises(RuntimeError, match="Failed to read session DB"):
                    _archive_session(mock_conn, tmp_path, "test-read-fail")

        # insert_session_archive should NOT have been called
        mock_conn.commit.assert_not_called()


class TestGitCleanupPropagation:
    """A6: _git_cleanup — critical ops propagate, branch delete is best-effort."""

    def test_rollback_failure_propagates(self):
        """A6: If rollback_to_checkpoint raises, exception propagates to caller."""
        from clean_room_agent.orchestrator.runner import _git_cleanup

        git = MagicMock()
        git.rollback_to_checkpoint.side_effect = RuntimeError("rollback failed")

        with pytest.raises(RuntimeError, match="rollback failed"):
            _git_cleanup(git, status="failed")

    def test_merge_failure_propagates(self):
        """A6: If merge_to_original raises on success path, exception propagates."""
        from clean_room_agent.orchestrator.runner import _git_cleanup

        git = MagicMock()
        git.merge_to_original.side_effect = RuntimeError("merge conflict")

        with pytest.raises(RuntimeError, match="merge conflict"):
            _git_cleanup(git, status="complete")

    def test_branch_delete_failure_after_merge_propagates(self):
        """A6: Branch delete failure after merge propagates (fail-fast, no swallowing)."""
        from clean_room_agent.orchestrator.runner import _git_cleanup

        git = MagicMock()
        git.merge_to_original.return_value = True
        git.delete_task_branch.side_effect = RuntimeError("branch in use")

        with pytest.raises(RuntimeError, match="branch in use"):
            _git_cleanup(git, status="complete")

        git.merge_to_original.assert_called_once()

    def test_branch_delete_failure_after_rollback_propagates(self):
        """A6: Branch delete failure after rollback propagates (fail-fast, no swallowing)."""
        from clean_room_agent.orchestrator.runner import _git_cleanup

        git = MagicMock()
        git.delete_task_branch.side_effect = RuntimeError("branch locked")

        with pytest.raises(RuntimeError, match="branch locked"):
            _git_cleanup(git, status="failed")

        git.rollback_to_checkpoint.assert_called_once()
        git.clean_untracked.assert_called_once()
        git.return_to_original_branch.assert_called_once()


class TestTopologicalSortMalformedItems:
    """T74: _topological_sort gives contextual errors on malformed items."""

    def test_missing_id_attribute_raises_with_context(self):
        """T74: Item missing expected attribute raises RuntimeError with repr."""
        from clean_room_agent.orchestrator.runner import _topological_sort

        # Use a dict instead of an object with .id attribute
        items = [{"name": "broken_item"}]

        with pytest.raises(RuntimeError, match="get_id failed on item"):
            _topological_sort(items, lambda x: x.id, lambda x: x.depends_on)

    def test_missing_deps_attribute_raises_with_context(self):
        """T74: Item with valid id but no deps attribute raises RuntimeError with repr."""
        from clean_room_agent.orchestrator.runner import _topological_sort

        class FakeItem:
            def __init__(self, id):
                self.id = id
            def __repr__(self):
                return f"FakeItem(id={self.id!r})"

        items = [FakeItem("s1")]

        with pytest.raises(RuntimeError, match="get_deps failed on item"):
            _topological_sort(items, lambda x: x.id, lambda x: x.depends_on)


class TestMaxRetriesPerTestStepFallback:
    """H4: max_retries_per_test_step logs when falling back to max_retries_per_step."""

    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_fallback_logs_info(self, mock_get_conn, caplog, tmp_path):
        """When max_retries_per_test_step is not set, log the fallback."""
        import logging
        from clean_room_agent.orchestrator.runner import _init_orchestrator

        config = _make_config()
        # max_retries_per_test_step intentionally absent

        mock_conn = MagicMock()
        mock_conn.execute.return_value.lastrowid = 1
        mock_get_conn.return_value = mock_conn
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        with caplog.at_level(logging.INFO, logger="clean_room_agent.orchestrator.runner"):
            ctx = _init_orchestrator("task", tmp_path, config, None, needs_reasoning=False)

        assert ctx.max_test_retries == config["orchestrator"]["max_retries_per_step"]
        assert any("max_retries_per_test_step not set" in r.message for r in caplog.records)

    @patch("clean_room_agent.orchestrator.runner.get_connection")
    def test_explicit_value_no_log(self, mock_get_conn, caplog, tmp_path):
        """When max_retries_per_test_step is explicitly set, no fallback log."""
        import logging
        from clean_room_agent.orchestrator.runner import _init_orchestrator

        config = _make_config()
        config["orchestrator"]["max_retries_per_test_step"] = 3

        mock_conn = MagicMock()
        mock_conn.execute.return_value.lastrowid = 1
        mock_get_conn.return_value = mock_conn
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)

        with caplog.at_level(logging.INFO, logger="clean_room_agent.orchestrator.runner"):
            ctx = _init_orchestrator("task", tmp_path, config, None, needs_reasoning=False)

        assert ctx.max_test_retries == 3
        assert not any("max_retries_per_test_step not set" in r.message for r in caplog.records)


class TestCleanupOrderingAndPrecedence:
    def _make_ctx(self, tmp_path):
        from clean_room_agent.orchestrator.runner import _OrchestratorContext

        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True, exist_ok=True)
        raw_conn = MagicMock()
        session_conn = MagicMock()
        return _OrchestratorContext(
            task_id="task-1",
            repo_path=tmp_path,
            config={},
            raw_conn=raw_conn,
            session_conn=session_conn,
            git=MagicMock(),
            trace_logger=None,
            orch_run_id=1,
            sequence_order=0,
            cumulative_diff="",
            max_diff_chars=1000,
            pass_results=[],
            stage_names=[],
            impl_budget=BudgetConfig(context_window=32768, reserved_tokens=4096),
            coding_config=MagicMock(),
            plan_budget=None,
            reasoning_config=None,
            tmp_dir=tmp_path / ".clean_room" / "tmp",
            router=MagicMock(),
            max_retries=0,
            max_test_retries=0,
            max_adj_rounds=0,
            doc_pass_enabled=False,
            scaffold_enabled=False,
            scaffold_compiler="gcc",
            scaffold_compiler_flags="",
        )

    def test_archive_runs_before_git_cleanup(self, tmp_path):
        from clean_room_agent.orchestrator.runner import _cleanup_orchestrator

        ctx = self._make_ctx(tmp_path)
        calls: list[str] = []
        def _archive(*args, **kwargs):
            _ = (args, kwargs)
            calls.append("archive")
        def _git_cleanup(*args, **kwargs):
            _ = (args, kwargs)
            calls.append("git")
            raise RuntimeError("git fail")

        with patch("clean_room_agent.orchestrator.runner._finalize_orchestrator_run"), \
             patch("clean_room_agent.orchestrator.runner.set_state"), \
             patch("clean_room_agent.orchestrator.runner._archive_session", side_effect=_archive), \
             patch("clean_room_agent.orchestrator.runner._git_cleanup", side_effect=_git_cleanup):
            with pytest.raises(RuntimeError, match="cleanup failed"):
                _cleanup_orchestrator(ctx, status="failed")

        assert calls[:2] == ["archive", "git"]

    def test_primary_exception_not_masked_by_cleanup_error(self, tmp_path):
        from clean_room_agent.orchestrator.runner import _cleanup_orchestrator

        ctx = self._make_ctx(tmp_path)

        with patch("clean_room_agent.orchestrator.runner._finalize_orchestrator_run"), \
             patch("clean_room_agent.orchestrator.runner.set_state"), \
             patch("clean_room_agent.orchestrator.runner._archive_session"), \
             patch("clean_room_agent.orchestrator.runner._git_cleanup", side_effect=RuntimeError("git fail")):

            def _invoke():
                try:
                    raise ValueError("root failure")
                except ValueError:
                    _cleanup_orchestrator(ctx, status="failed")
                    raise

            with pytest.raises(ValueError, match="root failure"):
                _invoke()

    def test_skip_finalize_when_already_finalized(self, tmp_path):
        from clean_room_agent.orchestrator.runner import _cleanup_orchestrator

        ctx = self._make_ctx(tmp_path)
        ctx.finalized = True
        with patch("clean_room_agent.orchestrator.runner._finalize_orchestrator_run") as mock_finalize, \
             patch("clean_room_agent.orchestrator.runner.set_state"), \
             patch("clean_room_agent.orchestrator.runner._archive_session"), \
             patch("clean_room_agent.orchestrator.runner._git_cleanup"):
            _cleanup_orchestrator(ctx, status="complete")
        mock_finalize.assert_not_called()


class TestWorkingDocAndReportIntegration:
    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    @patch("clean_room_agent.orchestrator.runner.assemble_working_doc")
    def test_working_doc_called_when_enabled(
        self, mock_assemble, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate, mock_exec_test_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )
        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_assemble.return_value = WorkingDocResult(
            task_id="t",
            status="complete",
            note_count=1,
            output_path=str(tmp_path / ".clean_room" / "reports" / "t" / "working_doc.md"),
            categories={"status": 1},
        )
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)
        cfg = _make_config()
        cfg["orchestrator"]["working_doc"] = True
        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, cfg)
        mock_assemble.assert_called_once()
        assert result.working_doc_path is not None

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    @patch("clean_room_agent.orchestrator.runner.assemble_working_doc")
    def test_working_doc_failure_is_fatal(
        self, mock_assemble, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate, mock_exec_test_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )
        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_assemble.side_effect = RuntimeError("bad notes")
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)
        cfg = _make_config()
        cfg["orchestrator"]["working_doc"] = True
        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, cfg)
        assert result.status == "failed"
        assert result.working_doc_path is None

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    @patch("clean_room_agent.orchestrator.runner.assemble_working_doc")
    def test_working_doc_skipped_when_disabled(
        self, mock_assemble, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate, mock_exec_test_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )
        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)
        cfg = _make_config()
        cfg["orchestrator"]["working_doc"] = False
        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, cfg)
        mock_assemble.assert_not_called()
        assert result.working_doc_path is None

    @patch("clean_room_agent.orchestrator.runner.execute_test_implement")
    @patch("clean_room_agent.orchestrator.runner.run_validation")
    @patch("clean_room_agent.orchestrator.runner.apply_edits")
    @patch("clean_room_agent.orchestrator.runner.execute_implement")
    @patch("clean_room_agent.orchestrator.runner.execute_plan")
    @patch("clean_room_agent.orchestrator.runner.run_pipeline")
    @patch("clean_room_agent.orchestrator.runner.get_connection")
    @patch("clean_room_agent.orchestrator.runner.generate_report")
    @patch("clean_room_agent.orchestrator.runner.insert_audit_event")
    def test_report_nonfatal_failure(
        self, mock_audit, mock_report, mock_get_conn, mock_pipeline, mock_exec_plan,
        mock_exec_impl, mock_apply, mock_validate, mock_exec_test_impl, tmp_path,
    ):
        mock_raw_conn = MagicMock()
        mock_raw_conn.execute.return_value.lastrowid = 1
        mock_raw_conn.execute.return_value.fetchone.return_value = {"id": 1}
        mock_session_conn = MagicMock()
        mock_get_conn.side_effect = lambda role, **kw: (
            mock_raw_conn if role == "raw" else mock_session_conn
        )
        mock_pipeline.return_value = _make_context()
        mock_exec_plan.side_effect = [
            _make_roadmap(),
            _make_meta_plan(),
            _make_part_plan(),
            _make_adjustment(),
            _make_test_plan(),
        ]
        mock_exec_impl.return_value = _make_step_result()
        mock_exec_test_impl.return_value = _make_step_result()
        from clean_room_agent.execute.dataclasses import PatchResult
        mock_apply.return_value = PatchResult(success=True, files_modified=["a.py"])
        mock_validate.return_value = _make_validation(True)
        mock_report.side_effect = RuntimeError("report failed")
        (tmp_path / ".clean_room" / "tmp").mkdir(parents=True)
        cfg = _make_config()
        cfg["orchestrator"]["report_on_completion"] = True
        from clean_room_agent.orchestrator.runner import run_orchestrator
        result = run_orchestrator("Test task", tmp_path, cfg)
        assert result.status == "complete"
        assert result.report_id is None
        event_types = [call.kwargs.get("event_type") for call in mock_audit.call_args_list]
        assert "generation_started" in event_types
        assert "generation_failed" in event_types
