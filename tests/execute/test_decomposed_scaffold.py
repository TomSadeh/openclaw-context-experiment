"""Tests for decomposed scaffold generation."""

import json
import importlib.util
from unittest.mock import MagicMock

import pytest

from clean_room_agent.execute.dataclasses import (
    FunctionStub,
    FunctionSignature,
    InterfaceEnumeration,
    InterfaceFunction,
    InterfaceType,
    PartPlan,
    PlanStep,
    ScaffoldResult,
    TypeField,
)
from clean_room_agent.execute.decomposed_scaffold import (
    _assemble_scaffold_result,
    _extract_type_candidates,
    _generate_deterministic_stubs,
    _resolve_header_system_includes,
    _resolve_stub_system_includes,
    _stub_return_for_type,
    _validate_plan_contract_and_extract_layout,
    decomposed_scaffold,
    decomposed_scaffold_python,
    select_kb_patterns_for_function,
)
from clean_room_agent.execute.parsers import parse_scaffold_response
from clean_room_agent.llm.client import LLMResponse, ModelConfig
from clean_room_agent.retrieval.dataclasses import (
    BudgetConfig,
    ContextPackage,
    FileContent,
    TaskQuery,
)

_HAS_TREE_SITTER_C = importlib.util.find_spec("tree_sitter_c") is not None


@pytest.fixture
def model_config():
    return ModelConfig(
        model="test-model",
        base_url="http://localhost:11434",
        context_window=32768,
        max_tokens=4096,
    )


@pytest.fixture
def context_package():
    task = TaskQuery(
        raw_task="Implement hash table",
        task_id="test-scaffold-001",
        mode="implement",
        repo_id=1,
    )
    return ContextPackage(
        task=task,
        files=[
            FileContent(
                file_id=1,
                path="src/main.c",
                language="c",
                content="int main() { return 0; }",
                token_estimate=10,
                detail_level="primary",
            ),
        ],
        total_token_estimate=10,
        budget=BudgetConfig(context_window=32768, reserved_tokens=4096),
    )


@pytest.fixture
def part_plan():
    return PartPlan(
        part_id="p1",
        task_summary="Implement HashTable",
        steps=[
            PlanStep(
                id="s1",
                description="Create HashTable data structure",
                target_files=["src/hash.h", "src/hash.c"],
                target_symbols=["hash_insert"],
            ),
        ],
        rationale="Hash table implementation",
    )


def _make_mock_llm(model_config, responses):
    """Create a mock LoggedLLMClient that returns responses in order."""
    llm = MagicMock()
    llm.config = model_config
    llm.flush.return_value = []

    response_iter = iter(responses)

    def complete_side_effect(prompt, system=None, *, sub_stage=None, max_tokens=None):
        text = next(response_iter)
        return LLMResponse(
            text=text,
            thinking=None,
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=100,
        )

    llm.complete.side_effect = complete_side_effect
    return llm


class TestInterfaceEnumParser:
    def test_valid_json(self):
        response_json = json.dumps({
            "types": [
                {
                    "name": "HashEntry",
                    "kind": "struct",
                    "fields_description": "key-value pair",
                    "file_path": "hash.h",
                },
            ],
            "functions": [
                {
                    "name": "hash_insert",
                    "return_type": "int",
                    "params": "HashTable *ht, const char *key, void *value",
                    "purpose": "Insert key-value pair",
                    "file_path": "hash.h",
                    "source_file": "hash.c",
                },
            ],
            "includes": ["stdlib.h", "string.h"],
        })
        result = parse_scaffold_response(response_json, "interface_enum")
        assert isinstance(result, InterfaceEnumeration)
        assert len(result.functions) == 1

    def test_python_interface_enum_valid_json(self):
        response_json = json.dumps({
            "types": [],
            "functions": [
                {
                    "name": "build_config",
                    "return_type": "dict",
                    "params": "raw: dict",
                    "purpose": "Normalize configuration",
                    "file_path": "src/config.py",
                    "source_file": "src/config.py",
                },
            ],
            "includes": [],
            "classes": [
                {
                    "name": "Engine",
                    "bases": ["BaseEngine"],
                    "file_path": "src/engine.py",
                    "methods": [
                        {
                            "name": "__init__",
                            "params": "self, cfg: dict",
                            "return_type": "None",
                            "purpose": "Initialize with config",
                        },
                    ],
                },
            ],
            "imports": ["typing"],
        })
        result = parse_scaffold_response(response_json, "interface_enum_python")
        assert isinstance(result, InterfaceEnumeration)
        assert len(result.classes) == 1


class TestPlanContractLayout:
    def test_extracts_function_seeds(self, part_plan):
        seeds = _validate_plan_contract_and_extract_layout(part_plan)
        assert len(seeds) == 1
        assert seeds[0].name == "hash_insert"
        assert seeds[0].file_path == "src/hash.c"
        assert seeds[0].header_path == "src/hash.h"

    def test_missing_target_symbols_raises(self):
        plan = PartPlan(
            part_id="p1",
            task_summary="t",
            steps=[
                PlanStep(
                    id="s1",
                    description="d",
                    target_files=["src/a.c"],
                    target_symbols=[],
                ),
            ],
            rationale="r",
        )
        with pytest.raises(ValueError, match="missing required target_symbols"):
            _validate_plan_contract_and_extract_layout(plan)

    def test_symbol_maps_to_multiple_sources_raises(self):
        plan = PartPlan(
            part_id="p1",
            task_summary="t",
            steps=[
                PlanStep(
                    id="s1",
                    description="d",
                    target_files=["src/a.c"],
                    target_symbols=["foo"],
                ),
                PlanStep(
                    id="s2",
                    description="d2",
                    target_files=["src/b.c"],
                    target_symbols=["foo"],
                ),
            ],
            rationale="r",
        )
        with pytest.raises(ValueError, match="expected exactly one"):
            _validate_plan_contract_and_extract_layout(plan)


class TestTypeNeedExtraction:
    def test_extracts_pascalcase_typedef_and_type_cues(self):
        plan = PartPlan(
            part_id="p1",
            task_summary="Add TestRunner orchestration",
            steps=[
                PlanStep(
                    id="s1",
                    description="Define typedef test_registry_t and struct ResultNode metadata",
                    target_files=["src/test_runner.h", "src/test_runner.c"],
                    target_symbols=["run_suite"],
                ),
            ],
            rationale="Need explicit interface types",
        )
        seeds = _validate_plan_contract_and_extract_layout(plan)

        candidates = _extract_type_candidates(plan, seeds)

        assert candidates == ["TestRunner", "test_registry_t", "ResultNode"]

    def test_filters_function_names_keywords_and_system_types(self):
        plan = PartPlan(
            part_id="p1",
            task_summary="Use size_t and FILE with helper function run_suite",
            steps=[
                PlanStep(
                    id="s1",
                    description="type Config should wrap FILE and size_t for run_suite",
                    target_files=["src/test_runner.h", "src/test_runner.c"],
                    target_symbols=["run_suite"],
                ),
            ],
            rationale="Need custom config type only",
        )
        seeds = _validate_plan_contract_and_extract_layout(plan)

        candidates = _extract_type_candidates(plan, seeds)

        assert candidates == ["Config"]


@pytest.mark.skipif(not _HAS_TREE_SITTER_C, reason="tree_sitter_c not installed")
class TestDeterministicStubs:
    def test_basic_stub_gen(self):
        header = (
            "#ifndef HASH_H\n#define HASH_H\n"
            "int hash_insert(const char *key, int value);\n"
            "#endif\n"
        )
        enum_result = InterfaceEnumeration(
            types=[],
            includes=["stdlib.h"],
            functions=[
                InterfaceFunction(
                    name="hash_insert",
                    return_type="int",
                    params="const char *key, int value",
                    purpose="Insert",
                    file_path="hash.h",
                    source_file="hash.c",
                ),
            ],
        )
        stubs = _generate_deterministic_stubs(enum_result, {"hash.h": header})

        assert len(stubs) == 1
        assert "hash.c" in stubs
        assert "return 0;" in stubs["hash.c"]
        assert '#include "hash.h"' in stubs["hash.c"]
        assert '#include <stdlib.h>' in stubs["hash.c"]


class TestStubReturnForType:
    def test_void(self):
        assert _stub_return_for_type("void") == "return;"

    def test_pointer(self):
        assert _stub_return_for_type("char *") == "return NULL;"
        assert _stub_return_for_type("int *") == "return NULL;"

    def test_float(self):
        assert _stub_return_for_type("float") == "return 0.0;"
        assert _stub_return_for_type("double") == "return 0.0;"

    def test_bool(self):
        assert _stub_return_for_type("bool") == "return false;"
        assert _stub_return_for_type("_Bool") == "return false;"

    def test_int(self):
        assert _stub_return_for_type("int") == "return 0;"
        assert _stub_return_for_type("size_t") == "return 0;"


class TestIncludeResolution:
    def test_header_system_includes_from_type_expressions(self):
        interface_types = [
            InterfaceType(
                name="Config",
                kind="struct",
                fields_description="settings",
                file_path="include/config.h",
                fields=[
                    TypeField(name="enabled", type="bool"),
                    TypeField(name="stream", type="FILE *"),
                ],
            ),
        ]
        signatures = [
            FunctionSignature(
                name="config_open",
                return_type="size_t",
                params="Config *cfg, time_t now",
                purpose="Open config",
                file_path="include/config.h",
                source_file="src/config.c",
            ),
        ]
        param_shapes = {
            "config_open": [
                {"name": "cfg", "type": "Config *"},
                {"name": "now", "type": "time_t"},
            ],
        }

        includes = _resolve_header_system_includes(
            interface_types=interface_types,
            signatures=signatures,
            param_shapes=param_shapes,
        )

        assert includes["include/config.h"] == {
            "stdbool.h",
            "stdio.h",
            "stddef.h",
            "time.h",
        }

    def test_stub_system_includes_from_generated_returns(self):
        signatures = [
            FunctionSignature(
                name="find_name",
                return_type="char *",
                params="void",
                purpose="Find a name",
                file_path="include/name.h",
                source_file="src/name.c",
            ),
            FunctionSignature(
                name="is_ready",
                return_type="bool",
                params="void",
                purpose="Check readiness",
                file_path="include/name.h",
                source_file="src/name.c",
            ),
        ]

        includes = _resolve_stub_system_includes(signatures)

        assert includes == ["stdbool.h", "stddef.h"]


class TestAssembleScaffoldResult:
    def test_correct_file_classification(self):
        header_contents = {"a.h": "header content"}
        stub_contents = {"a.c": "stub content"}
        enum_result = InterfaceEnumeration(
            types=[],
            functions=[
                InterfaceFunction(
                    name="f",
                    return_type="int",
                    params="void",
                    purpose="F",
                    file_path="a.h",
                    source_file="a.c",
                ),
            ],
            includes=[],
        )
        result = _assemble_scaffold_result(header_contents, stub_contents, enum_result)

        assert isinstance(result, ScaffoldResult)
        assert result.success is True
        assert result.header_files == ["a.h"]
        assert result.source_files == ["a.c"]


@pytest.mark.skipif(not _HAS_TREE_SITTER_C, reason="tree_sitter_c not installed")
class TestDecomposedScaffoldEndToEnd:
    def test_full_pipeline_v23(self, context_package, part_plan, model_config, tmp_path):
        # v2.3 for F=1, T=1 => candidate + consumer + type_fields + type_validity
        # + func_return + func_params_shape + func_sig_validity = 7 calls
        responses = [
            "yes",
            "yes",
            json.dumps({
                "name": "HashTable",
                "kind": "struct",
                "fields": [{"name": "count", "type": "int"}],
            }),
            "yes",
            json.dumps({"return_type": "int"}),
            json.dumps({
                "params": [
                    {"name": "ht", "type": "HashTable *"},
                    {"name": "key", "type": "const char *"},
                ],
            }),
            "yes",
        ]

        llm = _make_mock_llm(model_config, responses)
        result = decomposed_scaffold(
            context_package,
            part_plan,
            llm,
            repo_path=tmp_path,
        )

        assert isinstance(result, ScaffoldResult)
        assert result.success is True
        assert "src/hash.h" in result.header_files
        assert "src/hash.c" in result.source_files
        assert llm.complete.call_count == 7

        assert (tmp_path / "src" / "hash.h").exists()
        assert (tmp_path / "src" / "hash.c").exists()

        parsed = json.loads(result.raw_response)
        assert parsed["pipeline"] == "v2.3"
        assert "stage_raw" in parsed
        assert "type_need" in parsed["stage_raw"]
        assert parsed["stage_raw"]["type_need"]["candidate_verdicts"]["HashTable"] is True
        assert parsed["stage_raw"]["type_need"]["consumer_verdicts"]["HashTable::hash_insert"] is True

    def test_type_validity_retry_once(self, context_package, part_plan, model_config, tmp_path):
        responses = [
            "yes",
            "yes",
            json.dumps({
                "name": "HashTable",
                "kind": "struct",
                "fields": [{"name": "count", "type": "int"}],
            }),
            "no",
            json.dumps({
                "name": "HashTable",
                "kind": "struct",
                "fields": [{"name": "size", "type": "int"}],
            }),
            "yes",
            json.dumps({"return_type": "int"}),
            json.dumps({
                "params": [
                    {"name": "ht", "type": "HashTable *"},
                    {"name": "key", "type": "const char *"},
                ],
            }),
            "yes",
        ]
        llm = _make_mock_llm(model_config, responses)
        result = decomposed_scaffold(
            context_package,
            part_plan,
            llm,
            repo_path=tmp_path,
        )
        assert result.success is True
        assert llm.complete.call_count == 9

    def test_signature_validity_retry_once(self, context_package, part_plan, model_config, tmp_path):
        responses = [
            "yes",
            "yes",
            json.dumps({
                "name": "HashTable",
                "kind": "struct",
                "fields": [{"name": "count", "type": "int"}],
            }),
            "yes",
            json.dumps({"return_type": "int"}),
            json.dumps({
                "params": [
                    {"name": "ht", "type": "HashTable *"},
                    {"name": "key", "type": "const char *"},
                ],
            }),
            "no",
            json.dumps({"return_type": "int"}),
            json.dumps({
                "params": [
                    {"name": "ht", "type": "HashTable *"},
                    {"name": "key", "type": "const char *"},
                ],
            }),
            "yes",
        ]
        llm = _make_mock_llm(model_config, responses)
        result = decomposed_scaffold(
            context_package,
            part_plan,
            llm,
            repo_path=tmp_path,
        )
        assert result.success is True
        assert llm.complete.call_count == 10


class TestTypeOwnershipResolution:
    def test_ambiguous_owner_headers_raise(self, context_package, model_config, tmp_path):
        part_plan = PartPlan(
            part_id="p1",
            task_summary="Share type Config across modules",
            steps=[
                PlanStep(
                    id="s1",
                    description="Add type Config handling for alpha",
                    target_files=["src/alpha.h", "src/alpha.c"],
                    target_symbols=["alpha_init"],
                ),
                PlanStep(
                    id="s2",
                    description="Add type Config handling for beta",
                    target_files=["src/beta.h", "src/beta.c"],
                    target_symbols=["beta_init"],
                ),
            ],
            rationale="Two modules use the same type name",
        )
        responses = [
            "yes",
            "yes",
            "yes",
            "yes",
            "yes",
        ]
        llm = _make_mock_llm(model_config, responses)

        with pytest.raises(ValueError, match="exactly one header"):
            decomposed_scaffold(
                context_package,
                part_plan,
                llm,
                repo_path=tmp_path,
            )


class TestDecomposedScaffoldPython:
    def test_full_pipeline_python(self, model_config, tmp_path):
        task = TaskQuery(
            raw_task="Implement python module",
            task_id="test-py-scaffold-001",
            mode="implement",
            repo_id=1,
        )
        context = ContextPackage(
            task=task,
            files=[
                FileContent(
                    file_id=1,
                    path="src/main.py",
                    language="python",
                    content="def existing():\n    return 1\n",
                    token_estimate=12,
                    detail_level="primary",
                ),
            ],
            total_token_estimate=12,
            budget=BudgetConfig(context_window=32768, reserved_tokens=4096),
        )
        plan = PartPlan(
            part_id="p_py",
            task_summary="Add python scaffold",
            steps=[
                PlanStep(
                    id="s1",
                    description="Create module",
                    target_files=["src/service.py"],
                ),
            ],
            rationale="scaffold",
        )
        enum_response = json.dumps({
            "types": [],
            "functions": [
                {
                    "name": "build_service",
                    "return_type": "Service",
                    "params": "config: dict",
                    "purpose": "Construct service instance",
                    "file_path": "src/service.py",
                    "source_file": "src/service.py",
                },
            ],
            "includes": [],
            "classes": [
                {
                    "name": "Service",
                    "bases": [],
                    "file_path": "src/service.py",
                    "methods": [
                        {
                            "name": "__init__",
                            "params": "self, config: dict",
                            "return_type": "None",
                            "purpose": "Store configuration",
                        },
                    ],
                },
            ],
            "imports": ["typing"],
        })
        module_response = (
            "from __future__ import annotations\n\n"
            "class Service:\n"
            "    def __init__(self, config: dict) -> None:\n"
            "        pass\n\n"
            "def build_service(config: dict) -> Service:\n"
            "    pass\n"
        )
        llm = _make_mock_llm(model_config, [enum_response, module_response])

        result = decomposed_scaffold_python(
            context,
            plan,
            llm,
            repo_path=tmp_path,
        )

        assert isinstance(result, ScaffoldResult)
        assert result.success is True
        assert result.header_files == []
        assert result.source_files == ["src/service.py"]
        assert llm.complete.call_count == 2
        assert (tmp_path / "src" / "service.py").exists()


class TestKBPatternSelection:
    @pytest.fixture
    def context_with_kb(self):
        task = TaskQuery(
            raw_task="Implement hash table",
            task_id="test-kb-001",
            mode="implement",
            repo_id=1,
        )
        return ContextPackage(
            task=task,
            files=[
                FileContent(
                    file_id=1,
                    path="src/main.c",
                    language="c",
                    content="int main() { return 0; }",
                    token_estimate=10,
                    detail_level="primary",
                ),
                FileContent(
                    file_id=2,
                    path="kb/knr2/ch6_structures",
                    language="text",
                    content="Hash tables use chaining for collision resolution...",
                    token_estimate=50,
                    detail_level="supporting",
                    origin_kind="kb",
                    origin_key="knr2:ch6_structures",
                ),
                FileContent(
                    file_id=3,
                    path="kb/cert_c/arr32",
                    language="text",
                    content="Ensure buffer sizes are consistent...",
                    token_estimate=30,
                    detail_level="supporting",
                    origin_kind="kb",
                    origin_key="cert_c:arr32",
                ),
            ],
            total_token_estimate=90,
            budget=BudgetConfig(context_window=32768, reserved_tokens=4096),
        )

    @pytest.fixture
    def stub(self):
        return FunctionStub(
            name="hash_insert",
            file_path="hash.c",
            signature="int hash_insert(HashTable *ht, const char *key)",
            docstring="Insert key into hash table",
            start_line=10,
            end_line=15,
        )

    def test_no_kb_files_returns_empty(self, context_package, stub, model_config):
        llm = _make_mock_llm(model_config, [])
        result = select_kb_patterns_for_function(stub, context_package, llm)
        assert result == []
        assert llm.complete.call_count == 0

    def test_mixed_relevance(self, context_with_kb, stub, model_config):
        llm = _make_mock_llm(model_config, ["yes", "no"])
        result = select_kb_patterns_for_function(stub, context_with_kb, llm)
        assert len(result) == 1


class TestEnhancedFunctionImplement:
    @pytest.fixture
    def stub(self):
        return FunctionStub(
            name="hash_insert",
            file_path="hash.c",
            signature="int hash_insert(HashTable *ht, const char *key)",
            docstring="Insert key into hash table",
            start_line=10,
            end_line=15,
            header_file="hash.h",
        )

    def test_kb_patterns_in_prompt(self, stub, model_config):
        from clean_room_agent.execute.prompts import build_function_implement_prompt

        scaffold_content = {
            "hash.h": "#ifndef HASH_H\n#define HASH_H\n#endif",
            "hash.c": "int hash_insert(HashTable *ht, const char *key) { return 0; }",
        }
        _, user = build_function_implement_prompt(
            stub,
            scaffold_content,
            model_config,
            kb_patterns=["Use chaining for collision resolution"],
        )
        assert "<reference_patterns>" in user


class TestDecomposedScaffoldPrompt:
    def test_type_need_pass_is_no_longer_supported(self, context_package, model_config):
        from clean_room_agent.execute.prompts import build_decomposed_scaffold_prompt

        with pytest.raises(ValueError, match="Unknown scaffold pass_type"):
            build_decomposed_scaffold_prompt(
                context_package,
                "Build hash table",
                pass_type="type_need",
                model_config=model_config,
                prior_stage_output='{"function": {"name": "hash_insert"}}',
            )

    def test_unknown_pass_type_raises(self, context_package, model_config):
        from clean_room_agent.execute.prompts import build_decomposed_scaffold_prompt

        with pytest.raises(ValueError, match="Unknown scaffold pass_type"):
            build_decomposed_scaffold_prompt(
                context_package,
                "test",
                pass_type="bogus",
                model_config=model_config,
            )


class TestPerFunctionCompilation:
    def test_compile_success(self, tmp_path):
        from clean_room_agent.execute.scaffold import compile_single_file
        import shutil

        if shutil.which("gcc") is None:
            pytest.skip("gcc not available")

        c_file = tmp_path / "test.c"
        c_file.write_text("int main(void) { return 0; }\n")
        success, _output = compile_single_file("test.c", tmp_path)
        assert success is True


class TestUseDecomposedScaffold:
    def test_default_false(self):
        from clean_room_agent.orchestrator.runner import _use_decomposed_scaffold

        assert _use_decomposed_scaffold({}) is False

    def test_explicit_true(self):
        from clean_room_agent.orchestrator.runner import _use_decomposed_scaffold

        config = {"orchestrator": {"decomposed_scaffold": True}}
        assert _use_decomposed_scaffold(config) is True
