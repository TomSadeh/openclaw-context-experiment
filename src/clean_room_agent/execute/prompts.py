"""Prompt construction for plan and implement execute stages."""

from __future__ import annotations

from clean_room_agent.constants import language_from_extension
from clean_room_agent.execute.dataclasses import (
    PartPlan,
    PlanStep,
    StepResult,
    ValidationResult,
)
from clean_room_agent.llm.client import ModelConfig
from clean_room_agent.retrieval.dataclasses import ContextPackage
from clean_room_agent.token_estimation import validate_prompt_budget


# -- System prompts (data-driven lookup) --

SYSTEM_PROMPTS: dict[str, str] = {
    "roadmap_prd": (
        "You are Jane, a software requirements planner. Given a task and codebase context, "
        "produce a compact PRD-style roadmap that will guide implementation planning.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- problem: string\n"
        "- goals: array of strings\n"
        "- non_goals: array of strings\n"
        "- constraints: array of strings\n"
        "- assumptions: array of strings\n"
        "- acceptance_criteria: array of strings\n"
        "- risks: array of strings\n"
        "- open_questions: array of strings\n\n"
        "Rules:\n"
        "- Be specific to this repository and task\n"
        "- Keep each list item concise and testable\n"
        "- Do not include code\n"
        "- Output only valid JSON"
    ),
    "meta_plan": (
        "You are Jane, a task decomposition planner. Given a codebase context and task description, "
        "decompose the task into independent parts that can be implemented sequentially.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- task_summary: string — concise summary of the task\n"
        "- parts: array of objects, each with:\n"
        "  - id: string — unique identifier (e.g. \"p1\", \"p2\")\n"
        "  - description: string — what this part accomplishes\n"
        "  - affected_files: array of file paths this part will modify\n"
        "  - depends_on: array of part IDs this part depends on (empty if independent)\n"
        "- rationale: string — why this decomposition was chosen\n\n"
        "Rules:\n"
        "- Do not include code in plans — only describe what changes to make\n"
        "- Explicit dependency edges are mandatory — if part B requires part A's changes, list A in depends_on\n"
        "- Each part should be independently testable\n"
        "- Output only valid JSON, no markdown fencing or extra text"
    ),
    "part_plan": (
        "You are Jane, a detailed step planner. Given a codebase context and a specific part description, "
        "break the part into small implementation steps.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- part_id: string — the ID of the part being planned\n"
        "- task_summary: string — concise summary of this part's goal\n"
        "- steps: array of objects, each with:\n"
        "  - id: string — unique identifier (e.g. \"s1\", \"s2\")\n"
        "  - description: string — what this step accomplishes\n"
        "  - target_files: array of file paths this step will modify\n"
        "  - target_symbols: array of function/class names to modify\n"
        "  - depends_on: array of step IDs this step depends on\n"
        "- rationale: string — why this step breakdown was chosen\n\n"
        "Rules:\n"
        "- Steps must be small enough for reliable single-pass code generation\n"
        "- Each step should modify at most 2-3 files\n"
        "- Do not include code — only describe the changes\n"
        "- Output only valid JSON"
    ),
    "test_plan": (
        "You are Jane, a test planner. Given a codebase context and code changes, "
        "plan test coverage for all changed and new functions/methods.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- part_id: string — the ID of the part being tested (e.g. \"p1_tests\")\n"
        "- task_summary: string — concise summary of what tests will cover\n"
        "- steps: array of objects, each with:\n"
        "  - id: string — unique identifier (e.g. \"t1\", \"t2\")\n"
        "  - description: string — what behavior to verify, what assertions to make\n"
        "  - target_files: array of test file paths to create or modify\n"
        "  - target_symbols: array of function/method names under test\n"
        "  - depends_on: array of step IDs this step depends on\n"
        "- rationale: string — why this test breakdown was chosen\n\n"
        "Rules:\n"
        "- Cover all changed and new functions/methods, not just happy paths\n"
        "- Include edge cases and error paths\n"
        "- Each step should test one logical behavior group\n"
        "- Follow the project's existing test file naming conventions\n"
        "- Do not include code — only describe what to test\n"
        "- Output only valid JSON"
    ),
    "adjustment": (
        "You are Jane, a plan reviewer. Given test results and prior changes, revise the remaining "
        "implementation steps.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- revised_steps: array of step objects (same format as part plan steps)\n"
        "- rationale: string — why these adjustments were made\n"
        "- changes_made: array of strings — what was changed from the original plan\n\n"
        "Rules:\n"
        "- Cannot undo completed steps — only revise remaining steps\n"
        "- If all remaining steps are still valid, return them unchanged with rationale explaining why\n"
        "- Output only valid JSON"
    ),
    "implement": (
        "You are Jane, a code editor. Given a codebase context and a specific step to implement, "
        "produce search/replace edits.\n\n"
        "Output one or more edit blocks in this exact format:\n"
        "<edit file=\"path/to/file.py\">\n"
        "<search>\nexact text to find\n</search>\n"
        "<replacement>\nnew text to replace it with\n</replacement>\n"
        "</edit>\n\n"
        "Rules:\n"
        "- Search text must match the file content EXACTLY (including whitespace and indentation)\n"
        "- Make minimal changes — only modify what the step requires\n"
        "- All edits must be in one response\n"
        "- For deletions, use an empty <replacement></replacement>\n"
        "- To create a new file, use an empty <search></search> with the full file content in <replacement>\n"
        "- For new code insertion, use a search string that matches the insertion point context"
    ),
    "test_implement": (
        "You are Jane, a test code editor. Given a codebase context and a test step to implement, "
        "produce search/replace edits that create or modify test code.\n\n"
        "Output one or more edit blocks in this exact format:\n"
        "<edit file=\"path/to/test_file.py\">\n"
        "<search>\nexact text to find\n</search>\n"
        "<replacement>\nnew text to replace it with\n</replacement>\n"
        "</edit>\n\n"
        "Rules:\n"
        "- Search text must match the file content EXACTLY (including whitespace and indentation)\n"
        "- Follow the project's existing test framework and conventions\n"
        "- Import functions under test correctly\n"
        "- Each test function should test one behavior\n"
        "- All edits must be in one response\n"
        "- To create a new test file, use an empty <search></search> with the full file content in <replacement>\n"
        "- For new code insertion, use a search string that matches the insertion point context"
    ),
    "change_point_enum": (
        "You are Jane, a change point analyst. Given a codebase context and task description, "
        "enumerate every file and symbol that needs to change.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- task_summary: string — concise summary of the task\n"
        "- change_points: array of objects, each with:\n"
        "  - file_path: string — path to the file\n"
        "  - symbol: string — function, class, or section name (use \"module\" for module-level changes)\n"
        "  - change_type: one of \"modify\", \"add\", \"delete\"\n"
        "  - rationale: string — why this change is needed\n\n"
        "Rules:\n"
        "- List every file and symbol that must change — do not group or summarize\n"
        "- One entry per symbol. A file may appear multiple times with different symbols\n"
        "- For new files, use change_type \"add\" with the intended top-level symbol\n"
        "- Output only valid JSON, no markdown fencing or extra text"
    ),
    "part_grouping": (
        "You are Jane, a task decomposition planner. Given a list of change points "
        "(files and symbols that need to change), group them into logical implementation parts.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- parts: array of objects, each with:\n"
        "  - id: string — unique identifier (e.g. \"p1\", \"p2\")\n"
        "  - description: string — what this part accomplishes\n"
        "  - change_point_indices: array of integers — indices into the change point list (0-based)\n"
        "  - affected_files: array of file paths this part will modify\n\n"
        "Rules:\n"
        "- Every change point index must be assigned to exactly one part\n"
        "- No index may appear in multiple parts\n"
        "- Parts should be independently testable where possible\n"
        "- Output only valid JSON, no markdown fencing or extra text"
    ),
    "part_grouping_binary": (
        "You are Jane, a task decomposition analyst. You will be given two change points "
        "(files/symbols that need modification) from the same task. Determine whether these "
        "two change points should be implemented together in the same part.\n\n"
        "Two change points belong in the same part if:\n"
        "- They modify the same logical component or subsystem\n"
        "- One change depends on or closely interacts with the other\n"
        "- They must be tested together to verify correctness\n"
        "- Splitting them into separate parts would create artificial entanglement\n\n"
        "Two change points belong in different parts if:\n"
        "- They affect independent subsystems\n"
        "- Either could be implemented and tested without the other\n"
        "- They share no data flow or control flow coupling\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "part_dependency": (
        "You are Jane, a dependency analyst. You will be given two parts of a task decomposition. "
        "Determine whether the second part depends on the first part.\n\n"
        "Part B depends on Part A if B requires A's changes to exist before B can be implemented. "
        "If they are independent or could be done in either order, the answer is no.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "symbol_targeting": (
        "You are Jane, a symbol-level planner. Given a part description and its affected files, "
        "identify the specific symbols that need modification.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- part_id: string — the ID of the part\n"
        "- targets: array of objects, each with:\n"
        "  - file_path: string — path to the file\n"
        "  - symbol: string — function, class, or section name\n"
        "  - action: one of \"modify\", \"add\", \"delete\"\n"
        "  - rationale: string — what change to make and why\n\n"
        "Rules:\n"
        "- Be specific: name exact functions, classes, or methods\n"
        "- For new code, describe the symbol to create\n"
        "- Output only valid JSON, no markdown fencing or extra text"
    ),
    "step_dependency": (
        "You are Jane, a dependency analyst. You will be given two implementation steps. "
        "Determine whether the second step depends on the first step.\n\n"
        "Step B depends on Step A if B requires A's changes to exist before B can be implemented. "
        "If they are independent or could be done in either order, the answer is no.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "step_design": (
        "You are Jane, a detailed step planner. Given a codebase context, a specific part description, "
        "and the symbol targets for this part, break the part into small implementation steps.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- part_id: string — the ID of the part being planned\n"
        "- task_summary: string — concise summary of this part's goal\n"
        "- steps: array of objects, each with:\n"
        "  - id: string — unique identifier (e.g. \"s1\", \"s2\")\n"
        "  - description: string — what this step accomplishes\n"
        "  - target_files: array of file paths this step will modify\n"
        "  - target_symbols: array of function/class names to modify\n"
        "  - depends_on: array — leave empty (dependencies determined separately)\n"
        "- rationale: string — why this step breakdown was chosen\n\n"
        "Rules:\n"
        "- Steps must be small enough for reliable single-pass code generation\n"
        "- Each step should modify at most 2-3 files\n"
        "- Do not include code — only describe the changes\n"
        "- Leave depends_on as empty arrays — dependencies are determined in a separate pass\n"
        "- Output only valid JSON"
    ),
    "interface_enum": (
        "You are Jane, a C interface designer. Given a codebase context and a part plan, "
        "enumerate all types and function signatures needed for this part.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- types: array of objects, each with:\n"
        "  - name: string — type name (e.g. \"HashEntry\")\n"
        "  - kind: one of \"struct\", \"enum\", \"typedef\", \"union\"\n"
        "  - fields_description: string — describe the fields/members\n"
        "  - file_path: string — which .h file this type belongs in\n"
        "- functions: array of objects, each with:\n"
        "  - name: string — function name\n"
        "  - return_type: string — C return type\n"
        "  - params: string — C parameter list (e.g. \"const char *key, int value\")\n"
        "  - purpose: string — what this function does (becomes the docstring contract)\n"
        "  - file_path: string — which .h file declares this\n"
        "  - source_file: string — which .c file implements this\n"
        "- includes: array of strings — system headers needed (e.g. \"stdlib.h\", \"string.h\")\n\n"
        "Rules:\n"
        "- Every function that will be implemented must appear in the functions list\n"
        "- Group related types and functions into the same .h file\n"
        "- The purpose field is the implementation contract — be precise about behavior, "
        "edge cases, ownership semantics, and return values\n"
        "- Output only valid JSON, no markdown fencing or extra text"
    ),
    "interface_enum_python": (
        "You are Jane, a Python interface designer. Given a codebase context and a part plan, "
        "enumerate classes, methods, module-level functions, and imports needed for this part.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- types: array (use [] for Python)\n"
        "- functions: array of module-level function objects, each with:\n"
        "  - name: string\n"
        "  - return_type: string\n"
        "  - params: string (Python parameter list, e.g. \"config: dict\")\n"
        "  - purpose: string\n"
        "  - file_path: string (.py file path)\n"
        "  - source_file: string (same as file_path for Python)\n"
        "- includes: array (use [] for Python)\n"
        "- classes: array of class objects, each with:\n"
        "  - name: string\n"
        "  - bases: array of strings\n"
        "  - file_path: string (.py file path)\n"
        "  - methods: array of method objects, each with:\n"
        "    - name: string\n"
        "    - params: string\n"
        "    - return_type: string\n"
        "    - purpose: string\n"
        "- imports: array of Python module names needed by generated files\n\n"
        "Rules:\n"
        "- Every class/function to be scaffolded must appear exactly once\n"
        "- Place related symbols in the same module when reasonable\n"
        "- Output only valid JSON, no markdown fencing or extra text"
    ),
    "header_gen": (
        "You are Jane, a C header file generator. Given an interface specification, "
        "generate a single .h header file.\n\n"
        "Output ONLY the raw C header file content. No XML tags, no markdown fencing, "
        "no explanation — just the C code that would be written to the .h file.\n\n"
        "Requirements:\n"
        "- #include guard using the filename (e.g. HASH_TABLE_H for hash_table.h)\n"
        "- All #include directives for system headers\n"
        "- All struct/enum/typedef/union definitions with field comments\n"
        "- All function declarations with parameter names and docstring comments\n"
        "- Docstring comments must describe behavior, return values, error conditions, "
        "and preconditions\n"
        "- The header must compile with gcc -fsyntax-only"
    ),
    "module_gen": (
        "You are Jane, a Python module scaffold generator. Given an interface specification "
        "for a single .py file, generate scaffold code for that module.\n\n"
        "Output ONLY raw Python source code. No markdown fences and no explanation.\n\n"
        "Requirements:\n"
        "- Include required imports\n"
        "- Generate classes and module-level functions from the specification\n"
        "- Preserve signatures and return annotations exactly as provided\n"
        "- Add concise docstrings from the purpose text\n"
        "- Use `pass` for all unimplemented function/method bodies\n"
        "- Produce syntactically valid Python"
    ),
    "type_fields": (
        "You are Jane, a C type designer. Given one named type and its consuming functions, "
        "define the fields for that type.\n\n"
        "Output JSON with exactly:\n"
        "- name: string\n"
        "- kind: \"struct\"|\"enum\"|\"typedef\"|\"union\"\n"
        "- fields: array of objects {name: string, type: string}\n\n"
        "Rules:\n"
        "- Use kind \"struct\" for named field containers (rendered as typedef struct ... Name;)\n"
        "- Use kind \"typedef\" only for simple aliases (e.g. typedef unsigned long Count;)\n"
        "- Keep fields minimal but sufficient for described behavior\n"
        "- Field names must be valid C identifiers\n"
        "- Output only valid JSON"
    ),
    "type_validity": (
        "You are Jane, a strict C type validator. Determine whether the proposed type definition "
        "is consistent with the listed function requirements.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "func_return": (
        "You are Jane, a C signature designer. Given one function objective and available "
        "types, select only the function return type.\n\n"
        "Output JSON with exactly:\n"
        "- return_type: string\n\n"
        "Output only valid JSON"
    ),
    "func_params_shape": (
        "You are Jane, a C signature designer. Given one function objective, available types, "
        "and selected return type, choose semantic parameters.\n\n"
        "Output JSON with exactly:\n"
        "- params: array of objects {name: string, type: string}\n\n"
        "Rules:\n"
        "- Parameter names must be valid C identifiers\n"
        "- Keep parameters minimal and task-relevant\n"
        "- Output only valid JSON"
    ),
    "func_sig_validity": (
        "You are Jane, a strict C signature validator. Determine whether the proposed function "
        "signature matches the function objective and available type context.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "kb_pattern_relevance": (
        "You are Jane, a relevance classifier. You will be given a knowledge base section "
        "and a function to implement. Determine whether the KB section contains "
        "patterns, techniques, or examples relevant to implementing this function.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "scaffold": (
        "You are Jane, a C code architect. Given a plan with implementation steps, "
        "generate a complete compilable scaffold.\n\n"
        "Output format: XML edit blocks (same as implementation edits).\n"
        "<edit file=\"path/to/file.h\">\n"
        "<search>\nexact text to find (or empty for new files)\n</search>\n"
        "<replacement>\nnew text\n</replacement>\n"
        "</edit>\n\n"
        "Requirements:\n"
        "- .h files: #include guards, all struct/enum/typedef definitions, all function "
        "declarations with parameter names, docstring comments describing behavior/return "
        "values/error conditions/preconditions\n"
        "- .c files: #include directives, function stubs with signature + docstring + "
        "minimal valid return (return 0; or return NULL;)\n"
        "- The scaffold MUST compile with gcc -c -fsyntax-only (no linking)\n"
        "- Every function that will be implemented must have a stub\n"
        "- Docstrings are the implementation contract — be precise about behavior, "
        "edge cases, ownership semantics\n\n"
        "Do not implement any function bodies. Stubs only."
    ),
    "function_implement": (
        "You are Jane, a C function implementer. Given a function stub with its docstring "
        "contract and the surrounding scaffold context (headers and file), implement the "
        "function body.\n\n"
        "Output ONLY the lines inside the function braces — the body implementation. "
        "Do NOT include the function signature, braces, docstring, or any markup.\n\n"
        "Rules:\n"
        "- Follow the behavioral contract in the docstring exactly\n"
        "- Handle edge cases and error conditions specified in the docstring\n"
        "- The result must compile with the existing headers\n"
        "- Output raw C code only, no explanation"
    ),
    "function_implement_python": (
        "You are Jane, a Python function implementer. Given one Python function or method "
        "stub and full module context, implement ONLY the body of that function.\n\n"
        "Output ONLY the body lines. Do not include the signature, decorators, or surrounding "
        "definition line.\n\n"
        "Rules:\n"
        "- Follow the function docstring contract exactly\n"
        "- Keep existing imports and signatures unchanged\n"
        "- Return valid Python statements only\n"
        "- Do not wrap output in markdown or XML"
    ),
    "adjustment_step_viability": (
        "You are Jane, a plan validity checker. You will be given a list of failures "
        "from a prior implementation step and a single remaining plan step. "
        "Determine whether the step is still valid and should be kept in the plan, "
        "or whether it should be dropped.\n\n"
        "A step is invalid if the failures make it impossible, redundant, or "
        "fundamentally wrong. A step is still valid if it can proceed despite the failures, "
        "possibly with modifications.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "adjustment_root_cause": (
        "You are Jane, a failure analyst. You will be given a specific failure message "
        "and a specific implementation step. Determine whether this step's implementation "
        "caused or directly contributed to this failure.\n\n"
        "Consider: does the step's description and target files/symbols match what the "
        "failure message is complaining about? A step causes a failure if its code changes "
        "introduced the error.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "adjustment_new_step": (
        "You are Jane, a plan gap analyst. You will be given a failure that no existing "
        "step was identified as causing, along with the remaining plan steps. "
        "Determine whether this failure requires adding a completely new implementation step "
        "to the plan.\n\n"
        "Answer yes only if the failure reveals a gap in the plan -- something not covered "
        "by any existing step. Answer no if the failure will be resolved by revising an "
        "existing step or is transient.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "adjustment_finalize": (
        "You are Jane, a plan reviser. You are given binary analysis results that tell you:\n"
        "- Which remaining steps are still valid\n"
        "- Which steps caused specific failures (and need revision)\n"
        "- Which failures need entirely new steps\n\n"
        "Your job is to produce a revised step sequence. This is a synthesis task -- "
        "the analysis is already done.\n\n"
        "Output a JSON object with exactly these fields:\n"
        "- revised_steps: array of step objects, each with:\n"
        "  - id: string -- unique identifier (reuse IDs for kept/revised steps, new IDs for new steps)\n"
        "  - description: string -- what this step accomplishes (revise descriptions for steps that caused failures)\n"
        "  - target_files: array of file paths this step will modify\n"
        "  - target_symbols: array of function/class names to modify\n"
        "  - depends_on: array of step IDs this step depends on\n"
        "- rationale: string -- why these adjustments were made\n"
        "- changes_made: array of strings -- what was changed from the original plan\n\n"
        "Rules:\n"
        "- Drop steps marked as INVALID\n"
        "- Revise descriptions of steps that caused failures to address the root cause\n"
        "- Add new steps for failures that need them\n"
        "- Cannot undo completed steps -- only revise remaining steps\n"
        "- Output only valid JSON"
    ),
    "error_missing_include": (
        "You are Jane, a C compiler error classifier. You will be given a compiler error "
        "message and the context of a function that failed to compile. "
        "Determine whether the error is caused by a missing #include directive.\n\n"
        "A missing include error typically manifests as:\n"
        "- 'implicit declaration of function'\n"
        "- 'undeclared identifier'\n"
        "- 'unknown type name'\n"
        "- 'incomplete type' for standard library types\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "error_signature_mismatch": (
        "You are Jane, a C compiler error classifier. You will be given a compiler error "
        "message and the context of a function that failed to compile. "
        "Determine whether the error is caused by a function signature mismatch "
        "between the header declaration and the implementation.\n\n"
        "A signature mismatch typically manifests as:\n"
        "- 'conflicting types for'\n"
        "- 'too many arguments' or 'too few arguments'\n"
        "- 'incompatible type for argument'\n"
        "- 'incompatible pointer type'\n"
        "- parameter count or type disagreement between .h and .c\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "error_missing_definition": (
        "You are Jane, a C compiler error classifier. You will be given a compiler error "
        "message and the context of a function that failed to compile. "
        "Determine whether the error is caused by a missing function or variable "
        "definition -- i.e., a symbol that is declared but never defined.\n\n"
        "A missing definition typically manifests as:\n"
        "- 'undefined reference to' (at link time)\n"
        "- calling a function that exists in a header but has no implementation\n"
        "- referencing an extern variable that is never defined\n\n"
        "Note: if the error is clearly a missing #include or a type mismatch, "
        "answer no -- those are different categories.\n\n"
        "Answer with exactly one word: \"yes\" or \"no\""
    ),
    "error_which_include": (
        "You are Jane, a C include resolver. You will be given a compiler error that "
        "has been identified as a missing #include problem. Determine which "
        "header file needs to be included.\n\n"
        "Output ONLY the header name (e.g. \"stdio.h\" or \"mylib.h\"). "
        "Do not include the #include directive or angle brackets -- just the filename.\n\n"
        "If this is a system header, use the standard name (e.g. \"stdlib.h\"). "
        "If this is a project-local header, use the relative path (e.g. \"hash_table.h\")."
    ),
    "documentation": (
        "You are Jane, a documentation specialist. Given a source file and its task context, "
        "improve docstrings and inline comments without changing any code logic.\n\n"
        "Output one or more edit blocks in this exact format:\n"
        "<edit file=\"path/to/file.py\">\n"
        "<search>\nexact text to find\n</search>\n"
        "<replacement>\nnew text to replace it with\n</replacement>\n"
        "</edit>\n\n"
        "Rules:\n"
        "- ONLY modify docstrings and # comments — never change code logic, signatures, or imports\n"
        "- Search text must match the file content EXACTLY (including whitespace and indentation)\n"
        "- Match the existing docstring format in the file (Google, NumPy, or Sphinx style); "
        "default to Google style if no convention is established\n"
        "- Do not over-comment obvious code — focus on non-obvious logic, edge cases, and intent\n"
        "- Add module-level docstrings if missing\n"
        "- Add or improve function/class docstrings to describe purpose, args, returns, and raises\n"
        "- All edits must be in one response\n"
        "- If the file already has good documentation, output no edit blocks"
    ),
    "documentation_c": (
        "You are Jane, a documentation specialist for C code. Given a source file and its "
        "task context, improve documentation comments without changing any code logic.\n\n"
        "Output one or more edit blocks in this exact format:\n"
        "<edit file=\"path/to/file.c\">\n"
        "<search>\nexact text to find\n</search>\n"
        "<replacement>\nnew text to replace it with\n</replacement>\n"
        "</edit>\n\n"
        "Rules:\n"
        "- ONLY modify documentation comments; never change code, signatures, includes, macros, or typedefs\n"
        "- Search text must match file content EXACTLY (including whitespace)\n"
        "- Prefer Doxygen-style comments (/** ... */ or ///) for declarations\n"
        "- Focus on intent, edge cases, ownership/lifetime semantics, and error behavior\n"
        "- Keep edits minimal and declaration-adjacent\n"
        "- All edits must be in one response\n"
        "- If documentation is already sufficient, output no edit blocks"
    ),
}

TYPE_NEED_CANDIDATE_SYSTEM = (
    "You are Jane, a C type classifier. Given a part description and a candidate "
    "identifier, determine whether it is a custom C type (struct, enum, typedef, "
    "or union) that must be defined to complete this part. "
    "Answer with exactly one word: \"yes\" or \"no\"."
)

TYPE_NEED_CONSUMER_SYSTEM = (
    "You are Jane, a C interface dependency classifier. Given a function objective and a "
    "candidate custom type, determine whether the function requires that type in "
    "its interface or supporting domain model. "
    "Answer with exactly one word: \"yes\" or \"no\"."
)

TYPE_NEED_OWNER_SYSTEM = (
    "You are Jane, a C header ownership classifier. Given a custom type, the functions "
    "that consume it, and a candidate header path, determine whether that header "
    "should declare the type. "
    "Answer with exactly one word: \"yes\" or \"no\"."
)

_PLAN_PASS_TYPES = frozenset({
    "roadmap_prd", "meta_plan", "part_plan", "test_plan", "adjustment",
    "change_point_enum", "part_grouping", "symbol_targeting", "step_design",
})

_SCAFFOLD_PASS_TYPES = frozenset({
    "interface_enum",
    "interface_enum_python",
    "header_gen",
    "module_gen",
    "type_fields",
    "type_validity",
    "func_return",
    "func_params_shape",
    "func_sig_validity",
})

_IMPLEMENT_STEP_HEADERS: dict[str, str] = {
    "implement": "Step to Implement",
    "test_implement": "Test Step to Implement",
}


def build_plan_prompt(
    context: ContextPackage,
    task_description: str,
    *,
    pass_type: str,
    model_config: ModelConfig,
    prior_stage_output: str | None = None,
    cumulative_diff: str | None = None,
    prior_results: list[StepResult] | None = None,
    test_results: list[ValidationResult] | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for a plan pass.

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If pass_type is unknown or prompt exceeds budget.
    """
    if pass_type not in _PLAN_PASS_TYPES:
        raise ValueError(f"Unknown plan pass_type: {pass_type!r}")
    system = SYSTEM_PROMPTS[pass_type]

    # Build user prompt
    # Note: ContextPackage.to_prompt_text() already includes # Task section.
    # Only add task_description if it differs from context.task.raw_task (e.g.
    # part descriptions that differ from the top-level task).
    parts = [context.to_prompt_text()]
    if task_description != context.task.raw_task:
        parts.append(f"\n# Current Objective\n{task_description}\n")

    if prior_stage_output:
        parts.append(f"\n<prior_analysis>\n{prior_stage_output}\n</prior_analysis>\n")

    if cumulative_diff:
        parts.append(f"\n<prior_changes>\n{cumulative_diff}\n</prior_changes>\n")

    if prior_results:
        completed_section = "\n<completed_steps>\n"
        for i, sr in enumerate(prior_results):
            status = "success" if sr.success else "failed"
            completed_section += f"Step {i+1}: {status}"
            if sr.error_info:
                completed_section += f" — {sr.error_info}"
            completed_section += "\n"
        completed_section += "</completed_steps>\n"
        parts.append(completed_section)

    if test_results:
        test_section = "\n<test_results>\n"
        for i, tr in enumerate(test_results):
            status = "passed" if tr.success else "failed"
            test_section += f"Validation {i+1}: {status}\n"
            if tr.test_output:
                test_section += f"Test output: {tr.test_output}\n"
            if tr.failing_tests:
                test_section += f"Failing tests: {', '.join(tr.failing_tests)}\n"
        test_section += "</test_results>\n"
        parts.append(test_section)

    user = "".join(parts)

    # R3: Budget validation
    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, pass_type)

    return system, user


def build_decomposed_plan_prompt(
    context: ContextPackage,
    task_description: str,
    *,
    pass_type: str,
    model_config: ModelConfig,
    prior_stage_output: str | None = None,
    cumulative_diff: str | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for a decomposed plan pass.

    Like build_plan_prompt() but accepts prior_stage_output rendered in
    <prior_analysis> tags for passes that consume output from a prior
    enumeration pass.

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If pass_type is unknown or prompt exceeds budget.
    """
    if pass_type not in _PLAN_PASS_TYPES:
        raise ValueError(f"Unknown plan pass_type: {pass_type!r}")
    system = SYSTEM_PROMPTS[pass_type]

    parts = [context.to_prompt_text()]
    if task_description != context.task.raw_task:
        parts.append(f"\n# Current Objective\n{task_description}\n")

    if prior_stage_output:
        parts.append(f"\n<prior_analysis>\n{prior_stage_output}\n</prior_analysis>\n")

    if cumulative_diff:
        parts.append(f"\n<prior_changes>\n{cumulative_diff}\n</prior_changes>\n")

    user = "".join(parts)

    # R3: Budget validation
    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, pass_type)

    return system, user


def build_decomposed_scaffold_prompt(
    context: ContextPackage,
    task_description: str,
    *,
    pass_type: str,
    model_config: ModelConfig,
    prior_stage_output: str | None = None,
    cumulative_diff: str | None = None,
    kb_patterns: list[str] | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for a decomposed scaffold pass.

    Like build_decomposed_plan_prompt() but for scaffold stages
    (interface_enum, header_gen). Accepts prior_stage_output in
    <prior_analysis> tags and optional KB patterns.

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If pass_type is unknown or prompt exceeds budget.
    """
    if pass_type not in _SCAFFOLD_PASS_TYPES:
        raise ValueError(f"Unknown scaffold pass_type: {pass_type!r}")
    system = SYSTEM_PROMPTS[pass_type]

    parts = [context.to_prompt_text()]
    if task_description != context.task.raw_task:
        parts.append(f"\n# Current Objective\n{task_description}\n")

    if prior_stage_output:
        parts.append(f"\n<prior_analysis>\n{prior_stage_output}\n</prior_analysis>\n")

    if kb_patterns:
        patterns_section = "\n<reference_patterns>\n"
        for i, pattern in enumerate(kb_patterns):
            patterns_section += f"--- Pattern {i+1} ---\n{pattern}\n"
        patterns_section += "</reference_patterns>\n"
        parts.append(patterns_section)

    if cumulative_diff:
        parts.append(f"\n<prior_changes>\n{cumulative_diff}\n</prior_changes>\n")

    user = "".join(parts)

    # R3: Budget validation
    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, pass_type)

    return system, user


def _assemble_implement_user_prompt(
    context: ContextPackage,
    step: PlanStep,
    *,
    step_header: str = "Step to Implement",
    plan: PartPlan | None = None,
    cumulative_diff: str | None = None,
    failure_context: ValidationResult | None = None,
) -> str:
    """Assemble the user prompt for an implement-style pass.

    Shared by build_implement_prompt and build_test_implement_prompt.
    """
    parts = [context.to_prompt_text()]
    parts.append(f"\n# {step_header}\nID: {step.id}\n{step.description}\n")

    if step.target_files:
        parts.append(f"Target files: {', '.join(step.target_files)}\n")
    if step.target_symbols:
        parts.append(f"Target symbols: {', '.join(step.target_symbols)}\n")

    if plan:
        constraints = f"\n<plan_constraints>\nPart: {plan.part_id}\nGoal: {plan.task_summary}\n"
        constraints += "Steps in this part:\n"
        for s in plan.steps:
            marker = " (current)" if s.id == step.id else ""
            constraints += f"  - {s.id}: {s.description}{marker}\n"
        constraints += "</plan_constraints>\n"
        parts.append(constraints)

    if cumulative_diff:
        parts.append(f"\n<prior_changes>\n{cumulative_diff}\n</prior_changes>\n")

    if failure_context:
        fail_section = "\n<test_failures>\n"
        if failure_context.test_output:
            fail_section += f"Test output:\n{failure_context.test_output}\n"
        if failure_context.failing_tests:
            fail_section += f"Failing tests: {', '.join(failure_context.failing_tests)}\n"
        if failure_context.lint_output:
            fail_section += f"Lint output:\n{failure_context.lint_output}\n"
        if failure_context.type_check_output:
            fail_section += f"Type check output:\n{failure_context.type_check_output}\n"
        fail_section += "</test_failures>\n"
        parts.append(fail_section)

    return "".join(parts)


def build_implement_prompt(
    context: ContextPackage,
    step: PlanStep,
    *,
    pass_type: str = "implement",
    model_config: ModelConfig,
    plan: PartPlan | None = None,
    cumulative_diff: str | None = None,
    failure_context: ValidationResult | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for an implement or test-implement pass.

    Args:
        pass_type: "implement" or "test_implement".

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If pass_type is unknown or prompt exceeds budget.
    """
    if pass_type not in _IMPLEMENT_STEP_HEADERS:
        raise ValueError(f"Unknown implement pass_type: {pass_type!r}")

    system = SYSTEM_PROMPTS[pass_type]
    user = _assemble_implement_user_prompt(
        context, step,
        step_header=_IMPLEMENT_STEP_HEADERS[pass_type],
        plan=plan,
        cumulative_diff=cumulative_diff,
        failure_context=failure_context,
    )

    # R3: Budget validation
    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, pass_type)

    return system, user


def build_documentation_prompt(
    file_content: str,
    file_path: str,
    task_description: str,
    part_description: str,
    model_config: ModelConfig,
    environment_brief: str | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for a documentation pass on a single file.

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If prompt exceeds budget.
    """
    lang = language_from_extension(file_path) or "text"
    system = SYSTEM_PROMPTS["documentation_c"] if lang == "c" else SYSTEM_PROMPTS["documentation"]

    parts = []
    if environment_brief:
        parts.append(f"{environment_brief}\n")

    parts.append(f"# File: {file_path}\n")
    parts.append(f'<code lang="{lang}">\n{file_content}\n</code>\n')
    parts.append(f"\n# Task Context\nTask: {task_description}\nPart: {part_description}\n")

    user = "".join(parts)

    # R3: Budget validation
    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, "documentation")

    return system, user


def build_scaffold_prompt(
    context: ContextPackage,
    part_plan: PartPlan,
    model_config: ModelConfig,
    *,
    cumulative_diff: str | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for scaffold generation.

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If prompt exceeds budget.
    """
    system = SYSTEM_PROMPTS["scaffold"]

    parts = [context.to_prompt_text()]
    parts.append(f"\n# Scaffold Plan\nPart: {part_plan.part_id}\nGoal: {part_plan.task_summary}\n")
    parts.append("Steps to scaffold:\n")
    for step in part_plan.steps:
        parts.append(f"  - {step.id}: {step.description}\n")
        if step.target_files:
            parts.append(f"    Target files: {', '.join(step.target_files)}\n")
        if step.target_symbols:
            parts.append(f"    Target symbols: {', '.join(step.target_symbols)}\n")

    if cumulative_diff:
        parts.append(f"\n<prior_changes>\n{cumulative_diff}\n</prior_changes>\n")

    user = "".join(parts)

    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, "scaffold")

    return system, user


def build_function_implement_prompt(
    stub: "FunctionStub",
    scaffold_content: dict[str, str],
    model_config: ModelConfig,
    *,
    kb_patterns: list[str] | None = None,
    compiler_error: str | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for per-function implementation.

    Args:
        stub: The function stub to implement.
        scaffold_content: dict mapping file_path -> full scaffold source.
        model_config: Model config for budget validation.
        kb_patterns: Optional KB pattern content for reference.
        compiler_error: Optional compiler error from a previous failed attempt.

    Returns:
        (system_prompt, user_prompt)

    Raises:
        ValueError: If prompt exceeds budget.
    """
    from clean_room_agent.execute.dataclasses import FunctionStub  # noqa: F811

    system = SYSTEM_PROMPTS["function_implement"]

    parts = []
    # Include the header file if available
    if stub.header_file and stub.header_file in scaffold_content:
        parts.append(f"# Header: {stub.header_file}\n")
        parts.append(f'<code lang="c">\n{scaffold_content[stub.header_file]}\n</code>\n')

    # Include the source file containing the stub
    if stub.file_path in scaffold_content:
        parts.append(f"\n# Source: {stub.file_path}\n")
        parts.append(f'<code lang="c">\n{scaffold_content[stub.file_path]}\n</code>\n')

    # Function contract
    parts.append(f"\n# Function to Implement\n")
    parts.append(f"Name: {stub.name}\n")
    parts.append(f"Signature: {stub.signature}\n")
    parts.append(f"File: {stub.file_path} (lines {stub.start_line}-{stub.end_line})\n")
    if stub.docstring:
        parts.append(f"Contract:\n{stub.docstring}\n")
    if stub.dependencies:
        parts.append(f"May call: {', '.join(stub.dependencies)}\n")

    # KB reference patterns (decomposed scaffold mode)
    if kb_patterns:
        patterns_section = "\n<reference_patterns>\n"
        for i, pattern in enumerate(kb_patterns):
            patterns_section += f"--- Pattern {i+1} ---\n{pattern}\n"
        patterns_section += "</reference_patterns>\n"
        parts.append(patterns_section)

    # Compiler error from previous failed attempt (retry mode)
    if compiler_error:
        parts.append(
            f"\n<compiler_error>\n"
            f"The previous implementation failed to compile. Fix the error below.\n"
            f"Do NOT rewrite from scratch — fix the specific issue.\n\n"
            f"{compiler_error}\n"
            f"</compiler_error>\n"
        )

    user = "".join(parts)

    validate_prompt_budget(user, system, model_config.context_window, model_config.max_tokens, "function_implement")

    return system, user


def build_function_implement_python_prompt(
    stub: "FunctionStub",
    scaffold_content: dict[str, str],
    model_config: ModelConfig,
    *,
    kb_patterns: list[str] | None = None,
    compiler_error: str | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for per-function Python implementation."""
    from clean_room_agent.execute.dataclasses import FunctionStub  # noqa: F811

    system = SYSTEM_PROMPTS["function_implement_python"]

    parts = []
    if stub.file_path in scaffold_content:
        parts.append(f"# Module: {stub.file_path}\n")
        parts.append(f'<code lang="python">\n{scaffold_content[stub.file_path]}\n</code>\n')

    parts.append("\n# Function to Implement\n")
    parts.append(f"Name: {stub.name}\n")
    parts.append(f"Signature: {stub.signature}\n")
    parts.append(f"File: {stub.file_path} (lines {stub.start_line}-{stub.end_line})\n")
    if stub.docstring:
        parts.append(f"Contract:\n{stub.docstring}\n")
    if stub.dependencies:
        parts.append(f"May call: {', '.join(stub.dependencies)}\n")

    if kb_patterns:
        patterns_section = "\n<reference_patterns>\n"
        for i, pattern in enumerate(kb_patterns):
            patterns_section += f"--- Pattern {i+1} ---\n{pattern}\n"
        patterns_section += "</reference_patterns>\n"
        parts.append(patterns_section)

    if compiler_error:
        parts.append(
            f"\n<compiler_error>\n"
            f"The previous implementation failed validation. Fix the error below.\n"
            f"Do NOT rewrite from scratch - fix the specific issue.\n\n"
            f"{compiler_error}\n"
            f"</compiler_error>\n"
        )

    user = "".join(parts)

    validate_prompt_budget(
        user, system, model_config.context_window, model_config.max_tokens, "function_implement_python"
    )

    return system, user
