"""Response parsers for plan JSON and implement XML."""

from __future__ import annotations

import logging
import re
from collections import deque

logger = logging.getLogger(__name__)

from clean_room_agent.execute.dataclasses import (
    ChangePointEnumeration,
    InterfaceEnumeration,
    MetaPlan,
    MetaPlanPart,
    PartGrouping,
    PartPlan,
    PatchEdit,
    PlanAdjustment,
    PlanStep,
    RoadmapPRD,
    SymbolTargetEnumeration,
)
from clean_room_agent.retrieval.utils import parse_json_response

_C_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_TYPE_KINDS = frozenset({"struct", "enum", "typedef", "union"})

# C primitive / builtin types that should never appear in needed_types.
# A 2B model commonly lists these when hitting a repetition loop.
_C_PRIMITIVE_TYPES = frozenset({
    "void", "char", "short", "int", "long", "float", "double",
    "signed", "unsigned", "bool", "_Bool",
    "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
    "int8_t", "int16_t", "int32_t", "int64_t",
    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "FILE", "va_list", "time_t", "clock_t",
})


def _expect_json_object(text: str, context: str) -> dict:
    data = parse_json_response(text, context=context)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object for {context}, got {type(data).__name__}")
    return data


def _parse_yes_no(text: str, *, context: str) -> bool:
    value = text.strip().lower()
    if value == "yes":
        return True
    if value == "no":
        return False
    raise ValueError(f"{context} must be exactly 'yes' or 'no', got {text!r}")


def parse_type_need_response(text: str) -> dict:
    """Parse Stage 2A output: flat two-line type need discovery.

    Expected format:
        types: TestResult, TestRegistry
        includes: stdio.h, stdlib.h

    Or when none needed:
        types: NONE
        includes: stdio.h
    """
    types_line: str | None = None
    includes_line: str | None = None

    for line in text.strip().splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("types:"):
            types_line = stripped[len("types:"):].strip()
        elif lower.startswith("includes:"):
            includes_line = stripped[len("includes:"):].strip()

    if types_line is None:
        raise ValueError(f"type_need: missing 'types:' line in response.\nRaw: {text}")
    if includes_line is None:
        raise ValueError(f"type_need: missing 'includes:' line in response.\nRaw: {text}")

    out_types: list[dict[str, str]] = []
    seen_names: set[str] = set()
    if types_line.upper() != "NONE":
        for name in types_line.split(","):
            name = name.strip()
            if not name:
                continue
            if not _C_IDENTIFIER_RE.match(name):
                raise ValueError(f"type_need: {name!r} is not a valid C identifier")
            if name in seen_names:
                continue
            if name in _C_PRIMITIVE_TYPES:
                logger.warning("type_need: filtered primitive type %r", name)
                continue
            seen_names.add(name)
            out_types.append({"name": name})

    out_includes: list[str] = []
    if includes_line.upper() != "NONE":
        for header in includes_line.split(","):
            header = header.strip()
            if header:
                out_includes.append(header)

    return {"needed_types": out_types, "system_includes": out_includes}


def parse_type_fields_response(text: str) -> dict:
    """Parse Stage 2B output: per-type field synthesis."""
    data = _expect_json_object(text, "type_fields")
    name = data.get("name")
    kind = data.get("kind")
    fields = data.get("fields")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("type_fields.name must be a non-empty string")
    if not _C_IDENTIFIER_RE.match(name):
        raise ValueError(f"type_fields.name is not a valid C identifier: {name!r}")
    if not isinstance(kind, str) or kind not in _ALLOWED_TYPE_KINDS:
        raise ValueError(
            f"type_fields.kind must be one of {sorted(_ALLOWED_TYPE_KINDS)}, got {kind!r}"
        )
    if not isinstance(fields, list):
        raise ValueError("type_fields.fields must be a list")

    out_fields: list[dict[str, str]] = []
    for i, item in enumerate(fields):
        if not isinstance(item, dict):
            raise ValueError(f"type_fields.fields[{i}] must be an object")
        field_name = item.get("name")
        field_type = item.get("type")
        if not isinstance(field_name, str) or not field_name.strip():
            raise ValueError(f"type_fields.fields[{i}].name must be a non-empty string")
        if not _C_IDENTIFIER_RE.match(field_name):
            raise ValueError(
                f"type_fields.fields[{i}].name is not a valid C identifier: {field_name!r}"
            )
        if not isinstance(field_type, str) or not field_type.strip():
            raise ValueError(f"type_fields.fields[{i}].type must be a non-empty string")
        out_fields.append({"name": field_name, "type": field_type.strip()})

    return {"name": name, "kind": kind, "fields": out_fields}


def parse_type_validity_response(text: str) -> bool:
    """Parse Stage 2C binary type validity response."""
    return _parse_yes_no(text, context="type_validity")


def parse_func_return_response(text: str) -> str:
    """Parse Stage 3A output: function return type."""
    data = _expect_json_object(text, "func_return")
    return_type = data.get("return_type")
    if not isinstance(return_type, str) or not return_type.strip():
        raise ValueError("func_return.return_type must be a non-empty string")
    return return_type.strip()


def parse_func_param_shape_response(text: str) -> list[dict[str, str]]:
    """Parse Stage 3B1 output: structured parameter shape."""
    data = _expect_json_object(text, "func_params_shape")
    params = data.get("params")
    if not isinstance(params, list):
        raise ValueError("func_params_shape.params must be a list")
    out: list[dict[str, str]] = []
    for i, item in enumerate(params):
        if not isinstance(item, dict):
            raise ValueError(f"func_params_shape.params[{i}] must be an object")
        name = item.get("name")
        ptype = item.get("type")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"func_params_shape.params[{i}].name must be a non-empty string")
        if not _C_IDENTIFIER_RE.match(name):
            raise ValueError(
                f"func_params_shape.params[{i}].name is not a valid C identifier: {name!r}"
            )
        if not isinstance(ptype, str) or not ptype.strip():
            raise ValueError(f"func_params_shape.params[{i}].type must be a non-empty string")
        out.append({"name": name.strip(), "type": ptype.strip()})
    return out


def parse_func_signature_validity_response(text: str) -> bool:
    """Parse Stage 3C binary signature validity response."""
    return _parse_yes_no(text, context="func_sig_validity")


_MAX_PLAN_STEPS = 20
"""Hard cap on plan steps per part.  A plan with more steps than this is
degenerate (likely a repetition loop from a small model) and is rejected."""


def _deduplicate_steps(steps: list[PlanStep]) -> list[PlanStep]:
    """Remove steps with duplicate descriptions, keeping the first occurrence."""
    seen: set[str] = set()
    unique: list[PlanStep] = []
    for step in steps:
        key = step.description.strip()
        if key in seen:
            continue
        seen.add(key)
        unique.append(step)
    return unique


def parse_plan_response(text: str, pass_type: str) -> MetaPlan | PartPlan | PlanAdjustment | RoadmapPRD:
    """Parse an LLM plan response into a typed dataclass.

    Args:
        text: Raw LLM response text (must be plain JSON, no markdown fencing).
        pass_type: One of "roadmap_prd", "meta_plan", "part_plan", "adjustment".

    Raises:
        ValueError: On malformed JSON or missing required fields.
    """
    data = parse_json_response(text, context=f"{pass_type} plan")
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object for {pass_type}, got {type(data).__name__}")

    if pass_type == "roadmap_prd":
        return RoadmapPRD.from_dict(data)
    elif pass_type == "meta_plan":
        return MetaPlan.from_dict(data)
    elif pass_type == "part_plan":
        result = PartPlan.from_dict(data)
        result = _sanitize_part_plan(result, pass_type)
        return result
    elif pass_type == "test_plan":
        result = PartPlan.from_dict(data)
        result = _sanitize_part_plan(result, pass_type)
        return result
    elif pass_type in ("adjustment", "adjustment_finalize"):
        return PlanAdjustment.from_dict(data)
    elif pass_type == "change_point_enum":
        return ChangePointEnumeration.from_dict(data)
    elif pass_type == "part_grouping":
        return PartGrouping.from_dict(data)
    elif pass_type == "symbol_targeting":
        return SymbolTargetEnumeration.from_dict(data)
    elif pass_type == "step_design":
        result = PartPlan.from_dict(data)
        result = _sanitize_part_plan(result, pass_type)
        return result
    else:
        raise ValueError(f"Unknown pass_type: {pass_type!r}")


def _sanitize_part_plan(plan: PartPlan, pass_type: str) -> PartPlan:
    """Deduplicate and cap steps in a PartPlan.

    Small models hit repetition loops producing dozens of identical steps.
    This is a deterministic guardrail that fires after parsing succeeds.
    """
    original_count = len(plan.steps)
    deduped = _deduplicate_steps(plan.steps)
    if len(deduped) != original_count:
        logger.warning(
            "%s: deduplicated %d → %d steps (removed %d duplicates)",
            pass_type, original_count, len(deduped), original_count - len(deduped),
        )

    if len(deduped) > _MAX_PLAN_STEPS:
        raise ValueError(
            f"{pass_type} produced {len(deduped)} unique steps (max {_MAX_PLAN_STEPS}). "
            f"Plan is likely degenerate."
        )

    if not deduped:
        raise ValueError(f"{pass_type} has no steps after deduplication")

    # Re-assign IDs sequentially since dedup may have removed targets of depends_on
    surviving_ids = {s.id for s in deduped}
    cleaned: list[PlanStep] = []
    for i, step in enumerate(deduped):
        cleaned_deps = [d for d in step.depends_on if d in surviving_ids]
        cleaned.append(PlanStep(
            id=step.id,
            description=step.description,
            target_files=step.target_files,
            target_symbols=step.target_symbols,
            depends_on=cleaned_deps,
        ))

    return PartPlan(
        part_id=plan.part_id,
        task_summary=plan.task_summary,
        steps=cleaned,
        rationale=plan.rationale,
    )


def parse_scaffold_response(text: str, pass_type: str) -> InterfaceEnumeration:
    """Parse a decomposed scaffold LLM response into a typed dataclass.

    Args:
        text: Raw LLM response text (must be plain JSON, no markdown fencing).
        pass_type: "interface_enum" (C) or "interface_enum_python".

    Raises:
        ValueError: On malformed JSON, missing required fields, or unknown pass_type.
    """
    if pass_type not in {"interface_enum", "interface_enum_python"}:
        raise ValueError(f"Unknown scaffold pass_type: {pass_type!r}")

    data = parse_json_response(text, context=f"{pass_type} scaffold")
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object for {pass_type}, got {type(data).__name__}")

    result = InterfaceEnumeration.from_dict(data)
    if pass_type == "interface_enum":
        if not result.functions:
            raise ValueError(
                "InterfaceEnumeration has no functions - scaffold requires at least "
                "one function to generate stubs"
            )
    else:
        if not result.functions and not result.classes:
            raise ValueError(
                "InterfaceEnumeration (python) has no functions or classes - "
                "scaffold requires at least one target symbol"
            )
    return result


# Regex for finding <edit file="...">...</edit> blocks.
# Inner <search>/<replacement> tags are parsed sequentially within each block
# to avoid content injection when code contains literal </search> or
# </replacement> tags (R5).
_EDIT_BLOCK_PATTERN = re.compile(
    r'<edit\s+file="([^"]+)">(.*?)</edit>',
    re.DOTALL,
)


def _strip_one_newline(s: str) -> str:
    """Strip exactly one leading and one trailing newline (formatting only).

    Handles both \\n and \\r\\n line endings. Does not strip multiple
    newlines — those are part of the content.
    """
    if s.startswith("\r\n"):
        s = s[2:]
    elif s.startswith("\n"):
        s = s[1:]
    if s.endswith("\r\n"):
        s = s[:-2]
    elif s.endswith("\n"):
        s = s[:-1]
    return s


def _parse_edit_block(block: str, file_path: str) -> tuple[str, str]:
    """Parse <search> and <replacement> from within an <edit> block.

    Uses rfind for closing tags so that code containing literal </search>
    or </replacement> tags does not break parsing (R5).
    """
    search_open = block.find("<search>")
    search_close = block.rfind("</search>")
    repl_open = block.find("<replacement>")
    repl_close = block.rfind("</replacement>")

    if search_open == -1 or search_close == -1 or search_close <= search_open:
        raise ValueError(f"Missing or malformed <search> block in edit for {file_path!r}")
    if repl_open == -1 or repl_close == -1 or repl_close <= repl_open:
        raise ValueError(f"Missing or malformed <replacement> block in edit for {file_path!r}")

    search = block[search_open + len("<search>"):search_close]
    replacement = block[repl_open + len("<replacement>"):repl_close]

    search = _strip_one_newline(search)
    replacement = _strip_one_newline(replacement)

    return search, replacement


def parse_implement_response(text: str) -> list[PatchEdit]:
    """Parse implementation response XML into PatchEdit list.

    Expected format:
        <edit file="path/to/file.py">
        <search>old code</search>
        <replacement>new code</replacement>
        </edit>

    Uses sequential tag parsing within each block for robustness against
    content injection (R5: code containing literal XML-like tags).

    Raises:
        ValueError: On no valid edit blocks found or malformed structure.
    """
    matches = _EDIT_BLOCK_PATTERN.findall(text)
    if not matches:
        raise ValueError(
            f"No valid <edit> blocks found in implement response.\nRaw: {text}"
        )

    edits = []
    for file_path, block in matches:
        file_path = file_path.strip()
        if not file_path:
            raise ValueError("Empty file path in <edit> block")
        search, replacement = _parse_edit_block(block, file_path)
        edits.append(PatchEdit(file_path=file_path, search=search, replacement=replacement))

    return edits


def validate_plan(plan: MetaPlan | PartPlan) -> list[str]:
    """Validate plan structure. Returns list of warnings (empty = valid).

    Checks:
    - All IDs unique
    - Dependency references point to valid IDs
    - No circular dependencies (Kahn's algorithm)
    - At least one part/step
    """
    warnings = []

    if isinstance(plan, MetaPlan):
        items = plan.parts
        label = "part"
    elif isinstance(plan, PartPlan):
        items = plan.steps
        label = "step"
    else:
        warnings.append(f"validate_plan received unexpected type: {type(plan).__name__}")
        return warnings

    if not items:
        warnings.append(f"Plan has no {label}s")
        return warnings

    # Check ID uniqueness
    ids = [item.id for item in items]
    id_set = set(ids)
    if len(ids) != len(id_set):
        seen = set()
        for i in ids:
            if i in seen:
                warnings.append(f"Duplicate {label} ID: {i!r}")
            seen.add(i)

    # Check dependency references
    for item in items:
        for dep in item.depends_on:
            if dep not in id_set:
                warnings.append(f"{label} {item.id!r} depends on unknown ID {dep!r}")

    # Check for cycles using Kahn's algorithm
    in_degree = {item.id: 0 for item in items}
    adjacency: dict[str, list[str]] = {item.id: [] for item in items}
    for item in items:
        for dep in item.depends_on:
            if dep in id_set:
                adjacency[dep].append(item.id)
                in_degree[item.id] += 1

    queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
    sorted_count = 0
    while queue:
        node = queue.popleft()
        sorted_count += 1
        for neighbor in adjacency[node]:
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)

    if sorted_count != len(id_set):
        warnings.append(f"Circular dependency detected among {label}s")

    return warnings


def validate_part_grouping(grouping: PartGrouping, total_change_points: int) -> list[str]:
    """Validate that a PartGrouping covers all change points exactly once.

    Checks:
    - Every index in [0, total_change_points) assigned to exactly one part
    - No duplicate indices across parts
    - No out-of-range indices
    - Part IDs unique

    Returns list of warnings (empty = valid).
    """
    warnings = []

    # Check part ID uniqueness
    part_ids = [p.id for p in grouping.parts]
    if len(part_ids) != len(set(part_ids)):
        seen: set[str] = set()
        for pid in part_ids:
            if pid in seen:
                warnings.append(f"Duplicate part ID: {pid!r}")
            seen.add(pid)

    # Collect all assigned indices and check for duplicates / out-of-range
    all_indices: list[int] = []
    seen_indices: set[int] = set()
    for part in grouping.parts:
        for idx in part.change_point_indices:
            if idx < 0 or idx >= total_change_points:
                warnings.append(
                    f"Part {part.id!r} references out-of-range index {idx} "
                    f"(valid range: 0-{total_change_points - 1})"
                )
            if idx in seen_indices:
                warnings.append(
                    f"Index {idx} assigned to multiple parts (duplicate in {part.id!r})"
                )
            seen_indices.add(idx)
            all_indices.append(idx)

    # Check coverage: every index must be assigned
    expected = set(range(total_change_points))
    missing = expected - seen_indices
    if missing:
        warnings.append(f"Unassigned change point indices: {sorted(missing)}")

    return warnings
