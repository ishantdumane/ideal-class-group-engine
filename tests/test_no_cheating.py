"""AST-based anti-cheating verification for src/classgroup_engine/core/."""

from __future__ import annotations

import ast
from pathlib import Path


CORE_DIR = Path(__file__).resolve().parent.parent / "src" / "classgroup_engine" / "core"

ALWAYS_FORBIDDEN_ATTRS = {
    "class_group",
    "class_number",
    "S_class_group",
    "primes_above",
    "prime_above",
    "valuation",
    "prime_factors",
}

ALWAYS_FORBIDDEN_NAMES = {
    "class_group",
    "class_number",
    "S_class_group",
}


def test_no_forbidden_sage_shortcuts_in_core() -> None:
    """Parse every .py file in core/ via AST and ensure no high-level ANT shortcuts are called."""
    py_files = sorted(CORE_DIR.rglob("*.py"))
    assert py_files, f"No Python files found under {CORE_DIR}"

    violations: list[str] = []

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr in ALWAYS_FORBIDDEN_ATTRS:
                    violations.append(
                        f"{py_file.name}:{node.lineno}: forbidden attribute '.{node.attr}'"
                    )
                elif node.attr == "factor":
                    # Only univariate GF(p)[x] polynomial factoring (f_mod.factor()) is allowed
                    # in factor_base.py for Dedekind-Kummer splitting; K.factor() and I.factor()
                    # are strictly forbidden.
                    is_allowed_gf_poly = (
                        py_file.name == "factor_base.py"
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "f_mod"
                    )
                    if not is_allowed_gf_poly:
                        violations.append(
                            f"{py_file.name}:{node.lineno}: forbidden '.factor()' call on "
                            f"{ast.dump(node.value)}"
                        )
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ALWAYS_FORBIDDEN_NAMES
            ):
                violations.append(
                    f"{py_file.name}:{node.lineno}: forbidden call '{node.func.id}()'"
                )

    assert not violations, "Anti-cheating AST violations detected:\n" + "\n".join(violations)
