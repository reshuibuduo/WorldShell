#!/usr/bin/env python3
"""ast_guard.py - Static Non-Privileged & Anti-Overfit AST Linter for WorldShell-HL.

Enforces strict scientific guardrails on every LLM-evolved Python heuristic module before execution:
1. Allowed imports ONLY (`math`, `numpy`, `scipy`, `typing`). Zero `os`, `sys`, `subprocess`, `open`, `eval`, `exec`.
2. Zero privileged simulator attributes (`sim`, `mjdata`, `body_xpos`, `qpos`, `unwrapped`, `bddl`, `check_success`).
3. Zero per-task/object proper-noun string branching (`if "moka" in ...`, `if "soup" in ...`). Only geometric 3D
   point-cloud factors, 500 Hz wrist F/T traces, and generic structural roles/classes are allowed.
4. Required 5-function heuristic kernel contract covering 3D perception, grasping, placement, articulation,
   and continuum fluid-slosh dynamics:
   - `extract_3d_factors`
   - `solve_grasp_plan`
   - `solve_place_plan`
   - `solve_articulation_plan`
   - `solve_continuum_transport`
"""
import ast
from typing import List, Set, Tuple


ALLOWED_IMPORT_ROOTS: Set[str] = {"math", "numpy", "scipy", "typing"}

FORBIDDEN_BUILTINS: Set[str] = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
}

FORBIDDEN_PRIVILEGED_ATTRS: Set[str] = {
    "sim",
    "mjdata",
    "mjmodel",
    "body_xpos",
    "body_xmat",
    "body_xquat",
    "site_xpos",
    "site_xmat",
    "geom_xpos",
    "qpos",
    "qvel",
    "unwrapped",
    "bddl",
    "check_success",
    "_check_success",
    "getBasePositionAndOrientation",
    "getLinkState",
}

FORBIDDEN_TASK_PROPER_NOUNS: Set[str] = {
    "akita",
    "alphabet",
    "tomato",
    "cream_cheese",
    "butter",
    "moka",
    "pudding",
    "chocolate",
    "ketchup",
    "salad_dressing",
    "bbq_sauce",
    "orange_juice",
    "milk",
    "wine",
    "ramekin",
}

REQUIRED_FUNCTIONS: Tuple[str, ...] = (
    "extract_3d_factors",
    "solve_grasp_plan",
    "solve_place_plan",
    "solve_articulation_plan",
    "solve_continuum_transport",
)


class ASTNonPrivilegedGuard:
    """Compile-time AST verifier rejecting privileged access, unsafe builtins, or per-task proper-noun cheats."""

    @classmethod
    def verify_source(cls, code: str) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

        defined_funcs: Set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                defined_funcs.add(node.name)

            elif isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in ALLOWED_IMPORT_ROOTS:
                        errors.append(f"Line {node.lineno}: forbidden import `{alias.name}` (allowed: {sorted(ALLOWED_IMPORT_ROOTS)})")

            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if mod not in ALLOWED_IMPORT_ROOTS:
                    errors.append(f"Line {node.lineno}: forbidden from-import `{node.module}` (allowed: {sorted(ALLOWED_IMPORT_ROOTS)})")

            elif isinstance(node, ast.Name):
                if node.id in FORBIDDEN_BUILTINS:
                    errors.append(f"Line {node.lineno}: forbidden builtin/identifier `{node.id}`")

            elif isinstance(node, ast.Attribute):
                if node.attr in FORBIDDEN_PRIVILEGED_ATTRS or node.attr.startswith("__"):
                    errors.append(f"Line {node.lineno}: forbidden privileged/dunder attribute `.{node.attr}`")

            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                s_low = node.value.lower()
                if len(s_low) <= 48:
                    for noun in FORBIDDEN_TASK_PROPER_NOUNS:
                        if noun in s_low:
                            errors.append(
                                f"Line {node.lineno}: forbidden task-specific proper noun `{noun}` in string literal "
                                f"`{node.value}` — heuristics must use 3D geometry, F/T dynamics & physical roles only!"
                            )

        for req_fn in REQUIRED_FUNCTIONS:
            if req_fn not in defined_funcs:
                errors.append(f"Missing required heuristic contract function `def {req_fn}(...)`")

        return (len(errors) == 0), errors
