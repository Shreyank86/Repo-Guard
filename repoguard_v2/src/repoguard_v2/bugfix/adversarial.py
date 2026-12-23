"""Adversarial wrong-diagnosis and wrong-fix generators for stress-testing the verifier.

Generates realistic failure modes without hand-coding case-specific answers:
* ``true_fix``        original unmutated function (should pass visible + hidden)
* ``noop_mutated``    returns the mutated code unchanged (should fail visible)
* ``blame_nearby``    targets a different function in the same file (should fail visible or fail to apply)
* ``syntax_error``    syntactically broken replacement (should be inconclusive: patch error)
* ``wrong_name``      replacement defines the wrong function name (should be inconclusive: patch error)
* ``malformed_prose`` free-text prose instead of JSON (should be inconclusive / malformed)
* ``empty_patch``     empty replacement_code (should be malformed)
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from repoguard_v2.bugfix.llm import parse_fix_proposal
from repoguard_v2.bugfix.types import BugCase, FixProposal


def _find_nearby_function(repo_dir: Path, case: BugCase) -> str | None:
    p = repo_dir / case.file
    if not p.is_file():
        return None
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return None
    target_short = case.symbol.split(".")[-1]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != target_short and not node.name.startswith("__"):
            return node.name
        if isinstance(node, ast.ClassDef):
            for child in node.body:
                q = f"{node.name}.{child.name}"
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and q != case.symbol and not child.name.startswith("__"):
                    return q
    return None


def make_true_fix(case: BugCase) -> FixProposal:
    return FixProposal(
        file=case.file,
        function=case.symbol,
        cause=f"Revert planted {case.mutation_type}: {case.mutation_desc}",
        replacement_code=case.original_func_code,
        status="fix",
        format_ok=True,
        backend="adversarial-probe",
        mode="true_fix",
    )


def make_noop_fix(case: BugCase) -> FixProposal:
    return FixProposal(
        file=case.file,
        function=case.symbol,
        cause="No-op patch leaving the bug intact.",
        replacement_code=case.mutated_func_code,
        status="fix",
        format_ok=True,
        backend="adversarial-probe",
        mode="noop_mutated",
    )


def make_nearby_blame_fix(repo_dir: Path, case: BugCase) -> FixProposal:
    other = _find_nearby_function(repo_dir, case) or "nonexistent_helper"
    short = other.split(".")[-1]
    return FixProposal(
        file=case.file,
        function=other,
        cause=f"Wrongly blamed nearby function '{other}' instead of '{case.symbol}'.",
        replacement_code=f"def {short}(*args, **kwargs):\n    return None\n",
        status="fix",
        format_ok=True,
        backend="adversarial-probe",
        mode="blame_nearby",
    )


def make_syntax_error_fix(case: BugCase) -> FixProposal:
    short = case.symbol.split(".")[-1]
    return FixProposal(
        file=case.file,
        function=case.symbol,
        cause="Syntactically invalid patch.",
        replacement_code=f"def {short}(x):\n    if x === 1:\n        return x\n",
        status="fix",
        format_ok=True,
        backend="adversarial-probe",
        mode="syntax_error",
    )


def make_wrong_name_fix(case: BugCase) -> FixProposal:
    return FixProposal(
        file=case.file,
        function=case.symbol,
        cause="Patch defines a renamed function instead of the target.",
        replacement_code="def totally_different_name(*args, **kwargs):\n    return True\n",
        status="fix",
        format_ok=True,
        backend="adversarial-probe",
        mode="wrong_name",
    )


def make_malformed_fix(case: BugCase) -> FixProposal:
    return parse_fix_proposal(
        f"I looked at `{case.file}` and you should probably check `{case.symbol}`.",
        prompt_tokens=100,
        completion_tokens=20,
        backend="adversarial-probe",
        mode="malformed_prose",
    )


def make_empty_field_fix() -> FixProposal:
    return parse_fix_proposal(
        json.dumps({"status": "fix", "file": "a.py", "function": "f", "cause": "oops", "replacement_code": ""}),
        prompt_tokens=100,
        completion_tokens=20,
        backend="adversarial-probe",
        mode="empty_field",
    )
