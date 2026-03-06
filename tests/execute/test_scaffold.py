"""Tests for scaffold helpers (language detection + Python scaffold flow)."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from clean_room_agent.execute.dataclasses import FunctionStub, PartPlan, PlanStep
from clean_room_agent.execute.scaffold import (
    compile_single_python_file,
    execute_function_implement_python,
    extract_python_stubs,
    get_part_language,
    is_c_part,
    is_python_part,
    validate_python_scaffold,
)
from clean_room_agent.llm.client import LLMResponse, ModelConfig


@pytest.fixture
def model_config():
    return ModelConfig(
        model="test-model",
        base_url="http://localhost:11434",
        context_window=32768,
        max_tokens=4096,
    )


def _make_mock_llm(model_config: ModelConfig, response_text: str):
    llm = MagicMock()
    llm.config = model_config
    llm.complete.return_value = LLMResponse(
        text=response_text,
        thinking=None,
        prompt_tokens=100,
        completion_tokens=50,
        latency_ms=100,
    )
    return llm


class TestPartLanguageDetection:
    def test_detect_python_part(self):
        plan = PartPlan(
            part_id="p1",
            task_summary="python part",
            steps=[PlanStep(id="s1", description="x", target_files=["src/a.py"])],
            rationale="r",
        )
        assert get_part_language(plan) == "python"
        assert is_python_part(plan) is True
        assert is_c_part(plan) is False

    def test_detect_c_part(self):
        plan = PartPlan(
            part_id="p1",
            task_summary="c part",
            steps=[PlanStep(id="s1", description="x", target_files=["src/a.h", "src/a.c"])],
            rationale="r",
        )
        assert get_part_language(plan) == "c"
        assert is_c_part(plan) is True
        assert is_python_part(plan) is False

    def test_mixed_or_empty_part_returns_none(self):
        mixed = PartPlan(
            part_id="p1",
            task_summary="mixed part",
            steps=[PlanStep(id="s1", description="x", target_files=["src/a.py", "src/a.c"])],
            rationale="r",
        )
        empty = PartPlan(
            part_id="p2",
            task_summary="empty",
            steps=[PlanStep(id="s1", description="x", target_files=[])],
            rationale="r",
        )
        assert get_part_language(mixed) is None
        assert get_part_language(empty) is None


class TestPythonStubExtraction:
    def test_extract_python_stubs(self, tmp_path: Path):
        module = tmp_path / "module.py"
        module.write_text(
            "class Engine:\n"
            "    def run(self) -> int:\n"
            "        \"\"\"Run once.\"\"\"\n"
            "        pass\n\n"
            "def helper(x: int) -> int:\n"
            "    raise NotImplementedError()\n",
            encoding="utf-8",
        )

        stubs = extract_python_stubs(["module.py"], tmp_path)
        names = sorted(s.name for s in stubs)
        assert names == ["Engine.run", "helper"]
        assert all(s.file_path == "module.py" for s in stubs)


class TestPythonImplement:
    def test_execute_function_implement_python_preserves_signature_and_docstring(self, model_config):
        scaffold_content = {
            "module.py": (
                "class Engine:\n"
                "    def run(self) -> int:\n"
                "        \"\"\"Run once.\"\"\"\n"
                "        pass\n"
            ),
        }
        stub = FunctionStub(
            name="Engine.run",
            file_path="module.py",
            signature="def run(self) -> int:",
            docstring="Run once.",
            start_line=2,
            end_line=4,
        )
        llm = _make_mock_llm(
            model_config,
            "def run(self) -> int:\n    return 42\n",
        )

        result = execute_function_implement_python(stub, scaffold_content, llm)
        assert result.success is True
        assert len(result.edits) == 1
        edit = result.edits[0]
        assert "pass" in edit.search
        assert "return 42" in edit.replacement
        assert "\"\"\"Run once.\"\"\"" in edit.replacement


class TestPythonSyntaxValidation:
    def test_validate_python_scaffold(self, tmp_path: Path):
        (tmp_path / "good.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
        (tmp_path / "bad.py").write_text("def bad(:\n    pass\n", encoding="utf-8")

        success, output = validate_python_scaffold(["good.py", "bad.py"], tmp_path)
        assert success is False
        assert "bad.py" in output

    def test_compile_single_python_file(self, tmp_path: Path):
        (tmp_path / "good.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
        (tmp_path / "bad.py").write_text("def bad(:\n    pass\n", encoding="utf-8")

        ok, ok_err = compile_single_python_file("good.py", tmp_path)
        bad, bad_err = compile_single_python_file("bad.py", tmp_path)

        assert ok is True
        assert ok_err == ""
        assert bad is False
        assert bad_err
