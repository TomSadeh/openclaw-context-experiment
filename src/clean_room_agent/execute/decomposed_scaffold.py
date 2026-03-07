"""Decomposed scaffold execution.

C path uses a v2.2 micro-staged scaffold pipeline:
1. plan contract validation + file layout extraction (deterministic)
2. per-function type need discovery (LLM)
3. per-type field synthesis + validity checks (LLM)
4. per-function signature synthesis + validity checks (LLM)
5. consistency gate + include resolution (deterministic)
6. deterministic header assembly
7. deterministic C stub generation (existing)

Python path remains the existing two-stage decomposed scaffold flow.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from clean_room_agent.execute.dataclasses import (
    FunctionSeed,
    FunctionSignature,
    InterfaceEnumeration,
    InterfaceFunction,
    InterfaceType,
    PartPlan,
    ScaffoldResult,
    TypeField,
)
from clean_room_agent.execute.parsers import (
    parse_func_param_shape_response,
    parse_func_return_response,
    parse_func_signature_validity_response,
    parse_scaffold_response,
    parse_type_fields_response,
    parse_type_need_response,
    parse_type_validity_response,
)
from clean_room_agent.execute.prompts import (
    SYSTEM_PROMPTS,
    build_decomposed_scaffold_prompt,
)
from clean_room_agent.execute.scaffold import (
    extract_function_name,
    get_c_parser,
)
from clean_room_agent.llm.client import LoggedLLMClient
from clean_room_agent.retrieval.batch_judgment import run_binary_judgment
from clean_room_agent.retrieval.dataclasses import ContextPackage

logger = logging.getLogger(__name__)

# Per-stage output caps (tokens).  Scaffold micro-stages need far less output
# than the global max_tokens (typically 4096).  Without caps, a 2B model hits
# token generation cliffs and fills the entire output budget with duplicates
# (e.g. hundreds of {"name": "int"} entries), which truncates mid-JSON and
# causes parse failures.
_SCAFFOLD_STAGE_MAX_TOKENS: dict[str, int] = {
    "type_need": 512,
    "type_fields": 512,
    "type_validity": 128,
    "func_return": 128,
    "func_params_shape": 256,
    "func_sig_validity": 128,
}

_C_FAMILY_SUFFIXES = frozenset({".c", ".h"})
_C_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_C_KEYWORDS = frozenset({
    "void",
    "char",
    "short",
    "int",
    "long",
    "float",
    "double",
    "signed",
    "unsigned",
    "const",
    "volatile",
    "restrict",
    "struct",
    "union",
    "enum",
    "typedef",
    "static",
    "extern",
    "register",
    "auto",
    "inline",
    "_Bool",
    "bool",
    "size_t",
    "ssize_t",
    "FILE",
    "time_t",
    "va_list",
})


# ---------------------------------------------------------------------------
# Decomposed scaffold pipeline
# ---------------------------------------------------------------------------


def decomposed_scaffold(
    context: ContextPackage,
    part_plan: PartPlan,
    llm: LoggedLLMClient,
    *,
    repo_path: Path,
    cumulative_diff: str | None = None,
) -> ScaffoldResult:
    """Generate compilable C scaffold via v2.2 micro-staged decomposition."""
    task_description = f"Part: {part_plan.part_id}\nGoal: {part_plan.task_summary}"

    seeds = _validate_plan_contract_and_extract_layout(part_plan)

    type_inputs, include_by_function, raw_type_need = _run_type_need_stage(
        seeds,
        context,
        task_description,
        llm,
        cumulative_diff,
    )
    interface_types, raw_type_fields = _run_type_fields_stage(
        type_inputs,
        seeds,
        context,
        task_description,
        llm,
        cumulative_diff,
    )
    raw_type_validity = _run_type_validity_stage(
        interface_types,
        type_inputs,
        raw_type_fields,
        seeds,
        context,
        task_description,
        llm,
        cumulative_diff,
    )

    signatures, param_shapes, raw_signature_stages = _run_signature_stage(
        seeds,
        interface_types,
        context,
        task_description,
        llm,
        cumulative_diff,
    )

    dependency_plan = _resolve_header_dependencies(
        interface_types=interface_types,
        signatures=signatures,
        param_shapes=param_shapes,
        include_by_function=include_by_function,
    )

    _run_consistency_gate(
        seeds=seeds,
        interface_types=interface_types,
        signatures=signatures,
        param_shapes=param_shapes,
        dependency_plan=dependency_plan,
    )

    header_contents = _assemble_headers_deterministically(
        interface_types=interface_types,
        signatures=signatures,
        dependency_plan=dependency_plan,
    )

    enum_result = InterfaceEnumeration(
        types=interface_types,
        functions=[
            InterfaceFunction(
                name=sig.name,
                return_type=sig.return_type,
                params=sig.params,
                purpose=sig.purpose,
                file_path=sig.file_path,
                source_file=sig.source_file,
            )
            for sig in signatures
        ],
        includes=sorted({inc for incs in include_by_function.values() for inc in incs}),
    )

    stub_contents = _generate_deterministic_stubs(enum_result, header_contents)

    all_contents = {**header_contents, **stub_contents}
    for rel_path, content in all_contents.items():
        full_path = repo_path / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")

    stage_raw = {
        "type_need": raw_type_need,
        "type_fields": raw_type_fields,
        "type_validity": raw_type_validity,
        "func_return": raw_signature_stages["func_return"],
        "func_params_shape": raw_signature_stages["func_params_shape"],
        "func_sig_validity": raw_signature_stages["func_sig_validity"],
    }

    return _assemble_scaffold_result(
        header_contents,
        stub_contents,
        enum_result,
        raw_stage_responses=stage_raw,
    )


def decomposed_scaffold_python(
    context: ContextPackage,
    part_plan: PartPlan,
    llm: LoggedLLMClient,
    *,
    repo_path: Path,
    cumulative_diff: str | None = None,
) -> ScaffoldResult:
    """Generate Python scaffold via two decomposed stages.

    1. Interface enumeration (classes, methods, functions, imports)
    2. Per-module generation (raw .py scaffold files)

    Writes generated files directly to disk under repo_path.
    """
    task_description = f"Part: {part_plan.part_id}\nGoal: {part_plan.task_summary}"

    enum_result, enum_raw_response = _run_interface_enum(
        context,
        task_description,
        part_plan,
        llm,
        cumulative_diff,
        pass_type="interface_enum_python",
    )
    module_contents, module_raw_responses = _run_module_generation_python(
        enum_result,
        context,
        task_description,
        llm,
        cumulative_diff,
    )

    for rel_path, content in module_contents.items():
        full_path = repo_path / rel_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")

    return _assemble_python_scaffold_result(
        module_contents,
        enum_result,
        enum_raw_response=enum_raw_response,
        module_raw_responses=module_raw_responses,
    )


def _validate_plan_contract_and_extract_layout(part_plan: PartPlan) -> list[FunctionSeed]:
    """Stage 0 + 1: validate plan contract and extract function seeds."""
    if not part_plan.steps:
        raise ValueError("PartPlan has no steps for scaffold generation")

    symbol_to_sources: dict[str, set[str]] = {}
    symbol_to_headers: dict[str, set[str]] = {}
    symbol_descriptions: dict[str, list[str]] = {}

    for step in part_plan.steps:
        if not step.target_files:
            raise ValueError(f"Step {step.id!r} missing required target_files")
        if not step.target_symbols:
            raise ValueError(f"Step {step.id!r} missing required target_symbols")

        invalid_targets = [
            path for path in step.target_files
            if Path(path).suffix not in _C_FAMILY_SUFFIXES
        ]
        if invalid_targets:
            raise ValueError(
                f"Step {step.id!r} has non-C target files: {invalid_targets!r}"
            )

        source_targets = sorted({path for path in step.target_files if path.endswith(".c")})
        if not source_targets:
            raise ValueError(
                f"Step {step.id!r} has target symbols but no .c ownership target"
            )

        explicit_headers = sorted({path for path in step.target_files if path.endswith(".h")})

        for symbol in step.target_symbols:
            if not _C_IDENTIFIER_RE.match(symbol):
                raise ValueError(
                    f"Step {step.id!r} has invalid function symbol: {symbol!r}"
                )

            symbol_to_sources.setdefault(symbol, set()).update(source_targets)
            symbol_to_headers.setdefault(symbol, set()).update(explicit_headers)
            symbol_descriptions.setdefault(symbol, []).append(step.description.strip())

    seeds: list[FunctionSeed] = []
    for symbol in sorted(symbol_to_sources):
        sources = symbol_to_sources[symbol]
        if len(sources) != 1:
            raise ValueError(
                f"Function symbol {symbol!r} maps to {len(sources)} source files: "
                f"{sorted(sources)!r}; expected exactly one"
            )
        source_file = next(iter(sources))
        header_path = _resolve_symbol_header(
            source_file=source_file,
            explicit_headers=symbol_to_headers.get(symbol, set()),
        )
        desc_parts = [d for d in symbol_descriptions.get(symbol, []) if d]
        description = " ".join(dict.fromkeys(desc_parts))
        if not description:
            description = f"Implement {symbol}"

        seeds.append(
            FunctionSeed(
                name=symbol,
                description=description,
                file_path=source_file,
                header_path=header_path,
            )
        )

    if not seeds:
        raise ValueError("Plan validation produced no function seeds")

    return sorted(seeds, key=lambda s: (s.file_path, s.name))


def _resolve_symbol_header(*, source_file: str, explicit_headers: set[str]) -> str:
    default_header = _ensure_header_ext(source_file)
    if not explicit_headers:
        return default_header
    if default_header in explicit_headers:
        return default_header
    if len(explicit_headers) == 1:
        return next(iter(explicit_headers))
    raise ValueError(
        f"Ambiguous header ownership for source {source_file!r}: "
        f"{sorted(explicit_headers)!r}"
    )


def _run_type_need_stage(
    seeds: list[FunctionSeed],
    context: ContextPackage,
    task_description: str,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
) -> tuple[dict[str, dict], dict[str, set[str]], dict[str, str]]:
    """Stage 2A: per-function type need discovery."""
    type_inputs: dict[str, dict] = {}
    include_by_function: dict[str, set[str]] = {}
    raw_by_function: dict[str, str] = {}

    for seed in seeds:
        prior_output = json.dumps(
            {
                "function": seed.to_dict(),
                "objective": seed.description,
            },
            indent=2,
        )
        current_objective = (
            f"{task_description}\n"
            f"Function: {seed.name}\n"
            f"Source: {seed.file_path}\n"
            f"Header: {seed.header_path}"
        )

        system, user = build_decomposed_scaffold_prompt(
            context,
            current_objective,
            pass_type="type_need",
            model_config=llm.config,
            prior_stage_output=prior_output,
            cumulative_diff=cumulative_diff,
        )
        response = llm.complete(user, system=system, sub_stage="type_need", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["type_need"])
        parsed = parse_type_need_response(response.text)

        raw_by_function[seed.name] = response.text
        include_by_function[seed.name] = set(parsed["system_includes"])

        for item in parsed["needed_types"]:
            name = item["name"]
            record = type_inputs.setdefault(
                name,
                {
                    "name": name,
                    "consumers": set(),
                    "candidate_headers": set(),
                },
            )
            record["consumers"].add(seed.name)
            record["candidate_headers"].add(seed.header_path)

    for record in type_inputs.values():
        headers = sorted(record["candidate_headers"])
        if not headers:
            raise ValueError(f"Type {record['name']!r} has no owning header candidates")
        record["owner_header"] = headers[0]

    return type_inputs, include_by_function, raw_by_function


def _run_type_fields_stage(
    type_inputs: dict[str, dict],
    seeds: list[FunctionSeed],
    context: ContextPackage,
    task_description: str,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
) -> tuple[list[InterfaceType], dict[str, str]]:
    """Stage 2B: per-type field synthesis."""
    seed_map = {seed.name: seed for seed in seeds}
    interface_types: list[InterfaceType] = []
    raw_by_type: dict[str, str] = {}

    for type_name in sorted(type_inputs):
        record = type_inputs[type_name]
        consumer_seeds = [
            seed_map[name].to_dict()
            for name in sorted(record["consumers"])
            if name in seed_map
        ]

        prior_output = json.dumps(
            {
                "type": {
                    "name": record["name"],
                    "owner_header": record["owner_header"],
                },
                "consuming_functions": consumer_seeds,
            },
            indent=2,
        )
        current_objective = (
            f"{task_description}\n"
            f"Type: {record['name']}\n"
            f"Owner header: {record['owner_header']}"
        )

        system, user = build_decomposed_scaffold_prompt(
            context,
            current_objective,
            pass_type="type_fields",
            model_config=llm.config,
            prior_stage_output=prior_output,
            cumulative_diff=cumulative_diff,
        )
        response = llm.complete(user, system=system, sub_stage="type_fields", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["type_fields"])
        parsed = parse_type_fields_response(response.text)
        raw_by_type[type_name] = response.text

        if parsed["name"] != record["name"]:
            raise ValueError(
                f"type_fields name mismatch for {record['name']!r}: "
                f"{parsed['name']!r}"
            )

        fields = [TypeField.from_dict(field) for field in parsed["fields"]]
        fields_description = _build_fields_description(fields)

        interface_types.append(
            InterfaceType(
                name=record["name"],
                kind=parsed["kind"],
                fields_description=fields_description,
                file_path=record["owner_header"],
                fields=fields,
            )
        )

    return interface_types, raw_by_type


def _run_type_validity_stage(
    interface_types: list[InterfaceType],
    type_inputs: dict[str, dict],
    raw_type_fields: dict[str, str],
    seeds: list[FunctionSeed],
    context: ContextPackage,
    task_description: str,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
) -> dict[str, str]:
    """Stage 2C: per-type validity check."""
    seed_map = {seed.name: seed for seed in seeds}
    raw_by_type: dict[str, str] = {}

    sorted_indices = sorted(range(len(interface_types)), key=lambda i: interface_types[i].name)
    for idx in sorted_indices:
        interface_type = interface_types[idx]
        record = type_inputs[interface_type.name]
        consumer_seeds = [
            seed_map[name].to_dict()
            for name in sorted(record["consumers"])
            if name in seed_map
        ]

        current_type = interface_type
        for attempt in range(2):
            prior_output = json.dumps(
                {
                    "type": current_type.to_dict(),
                    "consuming_functions": consumer_seeds,
                    "attempt": attempt,
                },
                indent=2,
            )
            current_objective = (
                f"{task_description}\n"
                f"Validate type: {current_type.name}"
            )

            system, user = build_decomposed_scaffold_prompt(
                context,
                current_objective,
                pass_type="type_validity",
                model_config=llm.config,
                prior_stage_output=prior_output,
                cumulative_diff=cumulative_diff,
            )
            response = llm.complete(user, system=system, sub_stage="type_validity", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["type_validity"])
            raw_key = current_type.name if attempt == 0 else f"{current_type.name}#retry{attempt}"
            raw_by_type[raw_key] = response.text

            if parse_type_validity_response(response.text):
                interface_types[idx] = current_type
                break

            if attempt == 0:
                logger.warning(
                    "Type validity returned 'no' for %s. Regenerating type_fields once.",
                    current_type.name,
                )
                current_type, regen_raw = _regenerate_type_fields_once(
                    current_type,
                    record,
                    consumer_seeds,
                    context=context,
                    task_description=task_description,
                    llm=llm,
                    cumulative_diff=cumulative_diff,
                    validity_feedback=response.text,
                )
                raw_type_fields[f"{current_type.name}#retry{attempt + 1}"] = regen_raw
                continue

            raise ValueError(
                f"Type validity check failed for {current_type.name!r} after retry"
            )

    return raw_by_type


def _regenerate_type_fields_once(
    interface_type: InterfaceType,
    type_record: dict,
    consumer_seeds: list[dict],
    *,
    context: ContextPackage,
    task_description: str,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
    validity_feedback: str,
) -> tuple[InterfaceType, str]:
    """Re-run type_fields once after a failed type_validity verdict."""
    prior_output = json.dumps(
        {
            "type": {
                "name": interface_type.name,
                "owner_header": type_record["owner_header"],
            },
            "consuming_functions": consumer_seeds,
            "validity_feedback": validity_feedback,
        },
        indent=2,
    )
    current_objective = (
        f"{task_description}\n"
        f"Regenerate type: {interface_type.name}"
    )
    system, user = build_decomposed_scaffold_prompt(
        context,
        current_objective,
        pass_type="type_fields",
        model_config=llm.config,
        prior_stage_output=prior_output,
        cumulative_diff=cumulative_diff,
    )
    response = llm.complete(user, system=system, sub_stage="type_fields", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["type_fields"])
    parsed = parse_type_fields_response(response.text)
    if parsed["name"] != interface_type.name:
        raise ValueError(
            f"type_fields retry name mismatch for {interface_type.name!r}: "
            f"{parsed['name']!r}"
        )

    fields = [TypeField.from_dict(field) for field in parsed["fields"]]
    regenerated = InterfaceType(
        name=parsed["name"],
        kind=parsed["kind"],
        fields_description=_build_fields_description(fields),
        file_path=type_record["owner_header"],
        fields=fields,
    )
    return regenerated, response.text


def _run_signature_stage(
    seeds: list[FunctionSeed],
    interface_types: list[InterfaceType],
    context: ContextPackage,
    task_description: str,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
) -> tuple[list[FunctionSignature], dict[str, list[dict[str, str]]], dict[str, dict[str, str]]]:
    """Stage 3A/3B1/3C: per-function signature synthesis + validity check."""
    type_catalog = [t.to_dict() for t in sorted(interface_types, key=lambda t: t.name)]
    signatures: list[FunctionSignature] = []
    param_shapes: dict[str, list[dict[str, str]]] = {}

    raw_return: dict[str, str] = {}
    raw_shape: dict[str, str] = {}
    raw_validity: dict[str, str] = {}

    for seed in seeds:
        current_objective = (
            f"{task_description}\n"
            f"Function: {seed.name}\n"
            f"Source: {seed.file_path}\n"
            f"Header: {seed.header_path}"
        )
        validity_feedback: str | None = None

        for attempt in range(2):
            prior_return = json.dumps(
                {
                    "function": seed.to_dict(),
                    "available_types": type_catalog,
                    "attempt": attempt,
                    "validity_feedback": validity_feedback,
                },
                indent=2,
            )
            system, user = build_decomposed_scaffold_prompt(
                context,
                current_objective,
                pass_type="func_return",
                model_config=llm.config,
                prior_stage_output=prior_return,
                cumulative_diff=cumulative_diff,
            )
            return_response = llm.complete(user, system=system, sub_stage="func_return", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["func_return"])
            return_type = parse_func_return_response(return_response.text)
            return_key = seed.name if attempt == 0 else f"{seed.name}#retry{attempt}"
            raw_return[return_key] = return_response.text

            prior_shape = json.dumps(
                {
                    "function": seed.to_dict(),
                    "return_type": return_type,
                    "available_types": type_catalog,
                    "attempt": attempt,
                    "validity_feedback": validity_feedback,
                },
                indent=2,
            )
            system, user = build_decomposed_scaffold_prompt(
                context,
                current_objective,
                pass_type="func_params_shape",
                model_config=llm.config,
                prior_stage_output=prior_shape,
                cumulative_diff=cumulative_diff,
            )
            shape_response = llm.complete(user, system=system, sub_stage="func_params_shape", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["func_params_shape"])
            shape = parse_func_param_shape_response(shape_response.text)
            raw_shape[return_key] = shape_response.text

            params_rendered = _render_params(shape)

            prior_validity = json.dumps(
                {
                    "function": seed.to_dict(),
                    "return_type": return_type,
                    "params_shape": shape,
                    "params": params_rendered,
                    "available_types": type_catalog,
                    "attempt": attempt,
                },
                indent=2,
            )
            system, user = build_decomposed_scaffold_prompt(
                context,
                current_objective,
                pass_type="func_sig_validity",
                model_config=llm.config,
                prior_stage_output=prior_validity,
                cumulative_diff=cumulative_diff,
            )
            valid_response = llm.complete(user, system=system, sub_stage="func_sig_validity", max_tokens=_SCAFFOLD_STAGE_MAX_TOKENS["func_sig_validity"])
            raw_validity[return_key] = valid_response.text

            if parse_func_signature_validity_response(valid_response.text):
                signatures.append(
                    FunctionSignature(
                        name=seed.name,
                        return_type=return_type,
                        params=params_rendered,
                        purpose=seed.description,
                        file_path=seed.header_path,
                        source_file=seed.file_path,
                    )
                )
                param_shapes[seed.name] = shape
                break

            if attempt == 0:
                logger.warning(
                    "Signature validity returned 'no' for %s. Regenerating signature once.",
                    seed.name,
                )
                validity_feedback = valid_response.text
                continue

            raise ValueError(f"Signature validity check failed for {seed.name!r} after retry")

    raw = {
        "func_return": raw_return,
        "func_params_shape": raw_shape,
        "func_sig_validity": raw_validity,
    }
    return signatures, param_shapes, raw


def _run_consistency_gate(
    *,
    seeds: list[FunctionSeed],
    interface_types: list[InterfaceType],
    signatures: list[FunctionSignature],
    param_shapes: dict[str, list[dict[str, str]]],
    dependency_plan: dict | None = None,
) -> None:
    """Stage 4 deterministic consistency checks."""
    seed_map = {seed.name: seed for seed in seeds}
    type_owner: dict[str, str] = {}

    for interface_type in interface_types:
        if not _C_IDENTIFIER_RE.match(interface_type.name):
            raise ValueError(f"Invalid type identifier: {interface_type.name!r}")
        prior_owner = type_owner.get(interface_type.name)
        if prior_owner is None:
            type_owner[interface_type.name] = interface_type.file_path
        elif prior_owner != interface_type.file_path:
            raise ValueError(
                f"Duplicate type ownership drift for {interface_type.name!r}: "
                f"{prior_owner!r} vs {interface_type.file_path!r}"
            )

        for field in interface_type.fields:
            if not _C_IDENTIFIER_RE.match(field.name):
                raise ValueError(
                    f"Invalid field identifier on {interface_type.name!r}: {field.name!r}"
                )

    known_types = set(type_owner)

    for sig in signatures:
        if not _C_IDENTIFIER_RE.match(sig.name):
            raise ValueError(f"Invalid function identifier: {sig.name!r}")

        seed = seed_map.get(sig.name)
        if seed is None:
            raise ValueError(f"Signature produced unknown function seed {sig.name!r}")
        if sig.source_file != seed.file_path or sig.file_path != seed.header_path:
            raise ValueError(
                f"File ownership drift for {sig.name!r}: "
                f"expected ({seed.file_path!r}, {seed.header_path!r}), got "
                f"({sig.source_file!r}, {sig.file_path!r})"
            )

        return_typos, return_unresolved = _classify_unresolved_type_tokens(
            sig.return_type,
            known_types,
        )
        if return_typos:
            raise ValueError(
                f"Potential project type typos in return type for {sig.name!r}: "
                f"{sorted(return_typos)!r}"
            )
        if return_unresolved:
            logger.warning(
                "Function %s has unresolved external return-type tokens: %s",
                sig.name,
                sorted(return_unresolved),
            )

        for param in param_shapes.get(sig.name, []):
            pname = param["name"]
            ptype = param["type"]
            if not _C_IDENTIFIER_RE.match(pname):
                raise ValueError(
                    f"Invalid parameter identifier for {sig.name!r}: {pname!r}"
                )
            param_typos, param_unresolved = _classify_unresolved_type_tokens(
                ptype,
                known_types,
            )
            if param_typos:
                raise ValueError(
                    f"Potential project type typos in parameter type for {sig.name!r}: "
                    f"{sorted(param_typos)!r}"
                )
            if param_unresolved:
                logger.warning(
                    "Function %s has unresolved external parameter-type tokens: %s",
                    sig.name,
                    sorted(param_unresolved),
                )

    if dependency_plan is not None:
        unresolved = dependency_plan.get("unresolved", {})
        if unresolved:
            raise ValueError(f"Unresolved include references: {unresolved!r}")


def _resolve_header_dependencies(
    *,
    interface_types: list[InterfaceType],
    signatures: list[FunctionSignature],
    param_shapes: dict[str, list[dict[str, str]]],
    include_by_function: dict[str, set[str]],
) -> dict:
    """Stage 5: deterministic cross-header dependency resolution."""
    type_map = {t.name: t for t in interface_types}
    type_owner = {t.name: t.file_path for t in interface_types}

    headers = sorted({t.file_path for t in interface_types} | {s.file_path for s in signatures})
    local_includes: dict[str, set[str]] = {h: set() for h in headers}
    system_includes: dict[str, set[str]] = {h: set() for h in headers}
    forward_decls: dict[str, set[tuple[str, str]]] = {h: set() for h in headers}
    unresolved: dict[str, list[str]] = {h: [] for h in headers}

    for sig in signatures:
        for inc in include_by_function.get(sig.name, set()):
            if inc.strip():
                system_includes.setdefault(sig.file_path, set()).add(inc.strip())

    for interface_type in interface_types:
        header = interface_type.file_path
        for field in interface_type.fields:
            refs = _extract_domain_type_refs(field.type, set(type_map))
            for ref in refs:
                owner = type_owner.get(ref)
                if owner is None:
                    unresolved[header].append(ref)
                    continue
                if owner == header:
                    continue
                if _is_pointer_type(field.type) and type_map[ref].kind in {"struct", "union", "enum"}:
                    forward_decls[header].add((type_map[ref].kind, ref))
                else:
                    local_includes[header].add(owner)

    for sig in signatures:
        header = sig.file_path
        exprs = [sig.return_type] + [p["type"] for p in param_shapes.get(sig.name, [])]
        for expr in exprs:
            refs = _extract_domain_type_refs(expr, set(type_map))
            for ref in refs:
                owner = type_owner.get(ref)
                if owner is None:
                    unresolved[header].append(ref)
                    continue
                if owner == header:
                    continue
                if _is_pointer_type(expr) and type_map[ref].kind in {"struct", "union", "enum"}:
                    forward_decls[header].add((type_map[ref].kind, ref))
                else:
                    local_includes[header].add(owner)

    for header in headers:
        if header in local_includes[header]:
            local_includes[header].remove(header)
        unresolved[header] = sorted(set(unresolved[header]))

    _fail_on_include_cycles(local_includes)

    return {
        "headers": headers,
        "local_includes": local_includes,
        "system_includes": system_includes,
        "forward_decls": forward_decls,
        "unresolved": {k: v for k, v in unresolved.items() if v},
    }


def _assemble_headers_deterministically(
    *,
    interface_types: list[InterfaceType],
    signatures: list[FunctionSignature],
    dependency_plan: dict,
) -> dict[str, str]:
    """Stage 6: deterministic header assembly."""
    types_by_header: dict[str, list[InterfaceType]] = {}
    for interface_type in interface_types:
        types_by_header.setdefault(interface_type.file_path, []).append(interface_type)

    sigs_by_header: dict[str, list[FunctionSignature]] = {}
    for sig in signatures:
        sigs_by_header.setdefault(sig.file_path, []).append(sig)

    header_contents: dict[str, str] = {}
    for header in dependency_plan["headers"]:
        lines: list[str] = []
        guard = _include_guard_for_path(header)
        lines.append(f"#ifndef {guard}")
        lines.append(f"#define {guard}")
        lines.append("")

        for inc in sorted(dependency_plan["system_includes"].get(header, set())):
            lines.append(f"#include <{inc}>")
        for inc in sorted(dependency_plan["local_includes"].get(header, set())):
            lines.append(f'#include "{inc}"')
        if dependency_plan["system_includes"].get(header) or dependency_plan["local_includes"].get(header):
            lines.append("")

        fdecls = sorted(dependency_plan["forward_decls"].get(header, set()), key=lambda x: (x[0], x[1]))
        for kind, name in fdecls:
            lines.append(f"{kind} {name};")
        if fdecls:
            lines.append("")

        ordered_types = _topological_type_order(types_by_header.get(header, []))
        for interface_type in ordered_types:
            lines.extend(_render_type_definition(interface_type))
            lines.append("")

        for sig in sorted(sigs_by_header.get(header, []), key=lambda s: (s.source_file, s.name)):
            purpose = sig.purpose.strip() or f"Contract for {sig.name}"
            lines.append(f"/* {purpose} */")
            lines.append(f"{sig.return_type} {sig.name}({sig.params});")
            lines.append("")

        lines.append(f"#endif /* {guard} */")
        lines.append("")

        header_contents[header] = "\n".join(lines)

    return header_contents


def _build_fields_description(fields: list[TypeField]) -> str:
    if not fields:
        return "opaque"
    return ", ".join(f"{field.name}: {field.type}" for field in fields)


def _render_params(shape: list[dict[str, str]]) -> str:
    """Render function params deterministically from structured shape."""
    if not shape:
        return "void"
    return ", ".join(f"{param['type']} {param['name']}" for param in shape)


def _classify_unresolved_type_tokens(
    type_expr: str,
    known_types: set[str],
) -> tuple[set[str], set[str]]:
    """Classify unresolved tokens in a C type expression.

    Returns:
        (likely_project_typos, unresolved_external_tokens)
    """
    known_lower = {name.lower(): name for name in known_types}
    typos: set[str] = set()
    unresolved: set[str] = set()

    for token in _TOKEN_RE.findall(type_expr):
        if token in _C_KEYWORDS:
            continue
        if token in known_types:
            continue
        if token.endswith("_t"):
            continue
        if token.isupper():
            continue
        exact_known = known_lower.get(token.lower())
        if exact_known is not None:
            typos.add(f"{token} (expected {exact_known})")
            continue
        unresolved.add(token)
    return typos, unresolved


def _extract_domain_type_refs(type_expr: str, domain_types: set[str]) -> set[str]:
    refs: set[str] = set()
    tokens = set(_TOKEN_RE.findall(type_expr))
    for token in tokens:
        if token in domain_types:
            refs.add(token)
    return refs


def _is_pointer_type(type_expr: str) -> bool:
    return "*" in type_expr


def _fail_on_include_cycles(include_map: dict[str, set[str]]) -> None:
    visited: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> None:
        state = visited.get(node, 0)
        if state == 1:
            cycle_start = stack.index(node) if node in stack else 0
            cycle = stack[cycle_start:] + [node]
            raise ValueError(f"Unresolved include cycle detected: {' -> '.join(cycle)}")
        if state == 2:
            return

        visited[node] = 1
        stack.append(node)
        for nxt in sorted(include_map.get(node, set())):
            dfs(nxt)
        stack.pop()
        visited[node] = 2

    for node in sorted(include_map):
        dfs(node)


def _topological_type_order(types: list[InterfaceType]) -> list[InterfaceType]:
    by_name = {t.name: t for t in types}
    deps: dict[str, set[str]] = {name: set() for name in by_name}

    for interface_type in types:
        for field in interface_type.fields:
            for ref in _extract_domain_type_refs(field.type, set(by_name)):
                if ref == interface_type.name:
                    continue
                if _is_pointer_type(field.type):
                    continue
                deps[interface_type.name].add(ref)

    ordered: list[InterfaceType] = []
    in_degree = {name: len(deps[name]) for name in deps}
    ready = sorted([name for name, deg in in_degree.items() if deg == 0])

    while ready:
        name = ready.pop(0)
        ordered.append(by_name[name])

        for other in sorted(deps):
            if name in deps[other]:
                deps[other].remove(name)
                in_degree[other] -= 1
                if in_degree[other] == 0 and other not in ready:
                    ready.append(other)
                    ready.sort()

    if len(ordered) != len(types):
        remaining = sorted(name for name, deg in in_degree.items() if deg > 0)
        raise ValueError(f"Type dependency cycle within header: {remaining!r}")

    return ordered


def _render_type_definition(interface_type: InterfaceType) -> list[str]:
    if interface_type.kind in {"struct", "union"}:
        if not interface_type.fields:
            raise ValueError(
                f"{interface_type.kind} {interface_type.name!r} requires at least one field"
            )
        lines = [f"/* {interface_type.fields_description} */"]
        lines.append(f"typedef {interface_type.kind} {interface_type.name} {{")
        for field in interface_type.fields:
            lines.append(f"    {field.type} {field.name};")
        lines.append(f"}} {interface_type.name};")
        return lines

    if interface_type.kind == "enum":
        if not interface_type.fields:
            raise ValueError(f"enum {interface_type.name!r} requires at least one member")
        lines = [f"/* {interface_type.fields_description} */"]
        lines.append(f"typedef enum {interface_type.name} {{")
        for idx, field in enumerate(interface_type.fields):
            suffix = "," if idx < len(interface_type.fields) - 1 else ""
            lines.append(f"    {field.name} = {field.type}{suffix}")
        lines.append(f"}} {interface_type.name};")
        return lines

    if interface_type.kind == "typedef":
        if not interface_type.fields:
            raise ValueError(f"typedef {interface_type.name!r} requires at least one field entry")
        base = interface_type.fields[0].type
        return [
            f"/* {interface_type.fields_description} */",
            f"typedef {base} {interface_type.name};",
        ]

    raise ValueError(f"Unsupported type kind: {interface_type.kind!r}")


def _include_guard_for_path(path: str) -> str:
    guard = re.sub(r"[^A-Za-z0-9]", "_", path).upper()
    guard = re.sub(r"_+", "_", guard).strip("_")
    if not guard:
        guard = "GENERATED_HEADER"
    if not guard.endswith("_H"):
        guard += "_H"
    return guard


def _run_module_generation_python(
    enum_result: InterfaceEnumeration,
    context: ContextPackage,
    task_description: str,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Stage 2 (Python): one LLM call per .py module scaffold."""
    module_specs: dict[str, dict] = {}

    for cls in enum_result.classes:
        module_specs.setdefault(cls.file_path, {"classes": [], "functions": []})
        module_specs[cls.file_path]["classes"].append(cls.to_dict())

    for func in enum_result.functions:
        module_path = func.source_file or func.file_path
        module_specs.setdefault(module_path, {"classes": [], "functions": []})
        module_specs[module_path]["functions"].append({
            "name": func.name,
            "params": func.params,
            "return_type": func.return_type,
            "purpose": func.purpose,
            "file_path": module_path,
        })

    if not module_specs:
        raise ValueError("Python interface enumeration produced no module targets")

    module_contents: dict[str, str] = {}
    module_raw_responses: dict[str, str] = {}

    for module_path in sorted(module_specs):
        spec = module_specs[module_path]
        prior_output = json.dumps({
            "file_path": module_path,
            "imports": enum_result.imports,
            "classes": spec["classes"],
            "functions": spec["functions"],
        }, indent=2)

        system, user = build_decomposed_scaffold_prompt(
            context,
            task_description,
            pass_type="module_gen",
            model_config=llm.config,
            prior_stage_output=prior_output,
            cumulative_diff=cumulative_diff,
        )
        response = llm.complete(user, system=system, sub_stage="module_gen")

        content = response.text
        if content.strip().startswith("```"):
            raise ValueError(
                f"Module generation for {module_path} returned fenced markdown output. "
                "Expected raw Python source."
            )
        if not content.strip():
            raise ValueError(
                f"Module generation for {module_path} produced empty content"
            )
        module_contents[module_path] = content
        module_raw_responses[module_path] = response.text

    return module_contents, module_raw_responses


def _assemble_python_scaffold_result(
    module_contents: dict[str, str],
    enum_result: InterfaceEnumeration,
    *,
    enum_raw_response: str = "",
    module_raw_responses: dict[str, str] | None = None,
) -> ScaffoldResult:
    """Build a ScaffoldResult for Python decomposed scaffold output."""
    source_files = sorted(module_contents.keys())
    raw_response = json.dumps({
        "decomposed": True,
        "language": "python",
        "interface_enum": enum_result.to_dict(),
        "interface_enum_raw": enum_raw_response,
        "module_gen_raw": module_raw_responses or {},
        "source_count": len(source_files),
    })

    return ScaffoldResult(
        success=True,
        edits=[],
        header_files=[],
        source_files=source_files,
        raw_response=raw_response,
    )


def _run_interface_enum(
    context: ContextPackage,
    task_description: str,
    part_plan: PartPlan,
    llm: LoggedLLMClient,
    cumulative_diff: str | None,
    *,
    pass_type: str = "interface_enum",
) -> tuple[InterfaceEnumeration, str]:
    """Python Stage 1 helper: enumerate scaffold targets as structured JSON."""
    steps_info = "\nSteps to scaffold:\n"
    for step in part_plan.steps:
        steps_info += f"  - {step.id}: {step.description}\n"
        if step.target_files:
            steps_info += f"    Target files: {', '.join(step.target_files)}\n"
        if step.target_symbols:
            steps_info += f"    Target symbols: {', '.join(step.target_symbols)}\n"

    full_description = task_description + steps_info

    system, user = build_decomposed_scaffold_prompt(
        context,
        full_description,
        pass_type=pass_type,
        model_config=llm.config,
        cumulative_diff=cumulative_diff,
    )
    response = llm.complete(user, system=system, sub_stage=pass_type)
    result = parse_scaffold_response(response.text, pass_type)
    return result, response.text


def _ensure_header_ext(path: str) -> str:
    """Normalize a file path to a .h extension for scaffold header generation."""
    if path.endswith(".c"):
        return path[:-2] + ".h"
    if not path.endswith(".h"):
        return path + ".h"
    return path


def _generate_deterministic_stubs(
    enum_result: InterfaceEnumeration,
    header_contents: dict[str, str],
) -> dict[str, str]:
    """Stage 7: Generate .c stub files deterministically from headers."""
    parser = get_c_parser()

    func_source_map: dict[str, str] = {}
    for func in enum_result.functions:
        func_source_map[func.name] = func.source_file

    source_stubs: dict[str, list[str]] = {}
    source_includes: dict[str, set[str]] = {}

    for header_path, content in header_contents.items():
        tree = parser.parse(content.encode("utf-8"))
        declarations = _extract_declarations(tree.root_node, content.encode("utf-8"))

        for decl_name, decl_signature, return_type in declarations:
            source_file = func_source_map.get(decl_name)
            if source_file is None:
                source_file = header_path[:-2] + ".c" if header_path.endswith(".h") else header_path + ".c"

            source_stubs.setdefault(source_file, [])
            source_includes.setdefault(source_file, set())

            header_basename = header_path.rsplit("/", 1)[-1] if "/" in header_path else header_path
            source_includes[source_file].add(header_basename)

            stub_return = _stub_return_for_type(return_type)
            stub_body = f"{decl_signature} {{\n    {stub_return}\n}}"
            source_stubs[source_file].append(stub_body)

    system_includes = [f"#include <{inc}>" for inc in sorted(enum_result.includes)]

    stub_contents: dict[str, str] = {}
    for source_path in sorted(source_stubs):
        parts: list[str] = []

        if system_includes:
            parts.extend(system_includes)

        for inc in sorted(source_includes.get(source_path, set())):
            parts.append(f'#include "{inc}"')

        parts.append("")
        parts.append("\n\n".join(source_stubs[source_path]))
        parts.append("")

        stub_contents[source_path] = "\n".join(parts)

    return stub_contents


def _extract_declarations(
    root_node,
    source_bytes: bytes,
) -> list[tuple[str, str, str]]:
    """Extract function declarations from a tree-sitter-c parsed header."""
    declarations: list[tuple[str, str, str]] = []
    _collect_declarations(root_node, source_bytes, declarations)
    return declarations


def _collect_declarations(
    node,
    source_bytes: bytes,
    declarations: list[tuple[str, str, str]],
) -> None:
    """Recursively collect function declarations from all tree nodes."""
    if node.type == "declaration":
        declarator = node.child_by_field_name("declarator")
        if declarator is not None:
            func_declarator = _find_function_declarator(declarator)
            if func_declarator is not None:
                func_name = extract_function_name(func_declarator, source_bytes)
                if func_name is not None:
                    type_node = node.child_by_field_name("type")
                    return_type = ""
                    if type_node is not None:
                        return_type = source_bytes[type_node.start_byte:type_node.end_byte].decode("utf-8")

                    if declarator.type == "pointer_declarator":
                        return_type += " *"

                    full_text = source_bytes[node.start_byte:node.end_byte].decode("utf-8").rstrip()
                    if full_text.endswith(";"):
                        full_text = full_text[:-1].rstrip()

                    declarations.append((func_name, full_text, return_type))
        return

    for child in node.children:
        _collect_declarations(child, source_bytes, declarations)


def _find_function_declarator(node):
    """Recursively find a function_declarator node."""
    if node.type == "function_declarator":
        return node
    for child in node.children:
        result = _find_function_declarator(child)
        if result is not None:
            return result
    return None


def _stub_return_for_type(return_type: str) -> str:
    """Generate appropriate stub return statement for a C return type."""
    rt = return_type.strip()
    if rt == "void":
        return "return;"
    if "*" in rt:
        return "return NULL;"
    if rt in ("float", "double"):
        return "return 0.0;"
    if rt == "bool" or rt == "_Bool":
        return "return false;"
    return "return 0;"


def _assemble_scaffold_result(
    header_contents: dict[str, str],
    stub_contents: dict[str, str],
    enum_result: InterfaceEnumeration,
    *,
    enum_raw_response: str = "",
    header_raw_responses: dict[str, str] | None = None,
    raw_stage_responses: dict[str, dict[str, str]] | None = None,
) -> ScaffoldResult:
    """Combine header and stub info into a ScaffoldResult."""
    header_files = sorted(header_contents.keys())
    source_files = sorted(stub_contents.keys())

    if raw_stage_responses is None:
        raw_response = json.dumps({
            "decomposed": True,
            "language": "c",
            "interface_enum": enum_result.to_dict(),
            "interface_enum_raw": enum_raw_response,
            "header_gen_raw": header_raw_responses or {},
            "header_count": len(header_files),
            "source_count": len(source_files),
        })
    else:
        raw_response = json.dumps({
            "decomposed": True,
            "language": "c",
            "pipeline": "v2.2",
            "interface_enum": enum_result.to_dict(),
            "stage_raw": raw_stage_responses,
            "header_count": len(header_files),
            "source_count": len(source_files),
        })

    return ScaffoldResult(
        success=True,
        edits=[],
        header_files=header_files,
        source_files=source_files,
        raw_response=raw_response,
    )


# ---------------------------------------------------------------------------
# KB pattern selection
# ---------------------------------------------------------------------------


def select_kb_patterns_for_function(
    stub,
    context: ContextPackage,
    llm: LoggedLLMClient,
) -> list[str]:
    """Select relevant KB patterns for implementing a specific function."""
    kb_files = [f for f in context.files if f.path.startswith("kb/")]
    if not kb_files:
        return []

    system_prompt = SYSTEM_PROMPTS["kb_pattern_relevance"]
    task_context = (
        "Function to implement:\n"
        f"Name: {stub.name}\n"
        f"Signature: {stub.signature}\n"
    )
    if stub.docstring:
        task_context += f"Contract: {stub.docstring}\n"

    def format_kb_file(kb_file):
        return (
            f"\nKB Section: {kb_file.path}\n"
            f"Content:\n{kb_file.content}\n"
            "Is this section relevant to implementing the function above?"
        )

    def kb_key(kb_file):
        return kb_file.path

    verdict_map, _kb_omitted = run_binary_judgment(
        kb_files,
        system_prompt=system_prompt,
        task_context=task_context,
        llm=llm,
        format_item=format_kb_file,
        stage_name="kb_pattern_relevance",
        item_key=kb_key,
        default_action="exclude_pattern",
    )

    selected: list[str] = []
    for kb_file in kb_files:
        if verdict_map[kb_file.path]:
            selected.append(kb_file.content)

    return selected
