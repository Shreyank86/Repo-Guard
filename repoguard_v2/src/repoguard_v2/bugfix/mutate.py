"""Automatic AST mutation bug generator for pinned Python repositories.

Generates single, localized bugs in small Python functions with known ground truth:
* ``swap_op``          swap binary / comparison / boolean operator (+ <-> -, == <-> !=, < <-> <=, and <-> or, etc.)
* ``off_by_one``       n -> n + 1 or n - 1 on integer literals in comparisons, returns, slices, ranges
* ``wrong_var``        replace a local variable load with another in-scope argument/local name
* ``remove_condition`` replace an ``if`` condition with ``False`` or ``True``
* ``flip_return``      ``return True`` <-> ``return False``

Each candidate mutant is validated in the sandbox:
1. Must parse and differ from the original function.
2. Must deterministically fail at least one baseline-passing test (never import/collection crash).
3. Prefers mutants caught by >= 2 tests: 1 test is shown as ``visible_test``, the rest are
   held back as ``hidden_tests`` (used only for grading, never exposed to the controller).
4. Also generates multi-style plain-language bug reports (precise, vague, missing_detail,
   misspelled_symbol) plus a deterministic ``user_answer`` revealed only when ASK is chosen.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import random
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from repoguard_v2.bugfix.sandbox import (
    _write_network_blocker,
    apply_function_replacement,
    copy_repo_to_sandbox,
    run_pytest_in_dir,
)
from repoguard_v2.bugfix.types import BugCase

_BINOP_SWAPS: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
    ast.FloorDiv: ast.Mult,
}
_CMP_SWAPS: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}
_BOOL_SWAPS: dict[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}


@dataclass
class MutationCandidate:
    file: str
    symbol: str
    line_start: int
    line_end: int
    mutation_type: str
    mutation_desc: str
    original_func_code: str
    mutated_func_code: str


def _make_id(repo: str, file: str, symbol: str, mtype: str, desc: str) -> str:
    h = hashlib.sha1(f"{repo}:{file}:{symbol}:{mtype}:{desc}".encode("utf-8")).hexdigest()[:10]
    return f"bug_{repo}_{h}"


def _node_line_slice(source: str, node: ast.AST) -> tuple[str, int, int]:
    lines = source.splitlines(keepends=True)
    start = node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno  # type: ignore[attr-defined]
    end = node.end_lineno or node.lineno  # type: ignore[attr-defined]
    return "".join(lines[start - 1 : end]), start, end


def _function_candidates(source: str, rel_file: str, max_func_lines: int = 45) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, str, int, int]]:
    """Collect small, self-contained functions and methods suitable for single-bug mutation."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, str, int, int]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("__"):
            code, s, e = _node_line_slice(source, node)
            if 3 <= (e - s + 1) <= max_func_lines:
                out.append((node.name, node, code, s, e))
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not child.name.startswith("__"):
                    code, s, e = _node_line_slice(source, child)
                    if 3 <= (e - s + 1) <= max_func_lines:
                        out.append((f"{node.name}.{child.name}", child, code, s, e))
    return out


def _unparse_func_with_indent(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    return ast.unparse(func_node)


def _arg_and_local_names(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    names: list[str] = []
    for arg in list(func_node.args.posonlyargs) + list(func_node.args.args) + list(func_node.args.kwonlyargs):
        if arg.arg not in ("self", "cls") and arg.arg not in names:
            names.append(arg.arg)
    for n in ast.walk(func_node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in names and not n.id.startswith("_"):
            names.append(n.id)
    return names


def generate_candidates_for_file(
    source: str,
    rel_file: str,
    max_per_function: int = 4,
    max_func_lines: int = 45,
) -> list[MutationCandidate]:
    """Generate clean, syntactically valid single-line AST mutations for one Python file."""
    funcs = _function_candidates(source, rel_file, max_func_lines=max_func_lines)
    candidates: list[MutationCandidate] = []

    for qualname, func_node, orig_code, s, e in funcs:
        # Dedent function source so ast.parse produces clean line numbers and unparse matches
        import textwrap  # noqa: PLC0415

        try:
            func_mod = ast.parse(textwrap.dedent(orig_code))
        except SyntaxError:
            continue
        if len(func_mod.body) != 1 or not isinstance(func_mod.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        base_fn = func_mod.body[0]
        base_unparsed = _unparse_func_with_indent(base_fn)
        local_names = _arg_and_local_names(base_fn)

        fn_cands: list[MutationCandidate] = []

        def _record(mut_fn: ast.FunctionDef | ast.AsyncFunctionDef, mtype: str, desc: str) -> None:
            ast.fix_missing_locations(mut_fn)
            try:
                mut_code = _unparse_func_with_indent(mut_fn)
                ast.parse(mut_code)
            except Exception:
                return
            if mut_code == base_unparsed:
                return
            fn_cands.append(
                MutationCandidate(
                    file=rel_file,
                    symbol=qualname,
                    line_start=s,
                    line_end=e,
                    mutation_type=mtype,
                    mutation_desc=desc,
                    original_func_code=textwrap.dedent(orig_code).strip("\n"),
                    mutated_func_code=mut_code,
                )
            )

        # Walk body nodes by index path via copy.deepcopy
        all_nodes = list(ast.walk(base_fn))
        # Skip docstring
        doc_expr = base_fn.body[0] if (base_fn.body and isinstance(base_fn.body[0], ast.Expr) and isinstance(base_fn.body[0].value, ast.Constant)) else None

        for idx, node in enumerate(all_nodes):
            if node is doc_expr:
                continue
            # 1. swap_op: BinOp / Compare / BoolOp
            if isinstance(node, ast.BinOp) and type(node.op) in _BINOP_SWAPS:
                clone = copy.deepcopy(base_fn)
                target = list(ast.walk(clone))[idx]
                old_op = type(target.op).__name__
                target.op = _BINOP_SWAPS[type(target.op)]()
                _record(clone, "swap_op", f"line {node.lineno}: BinOp {old_op} -> {type(target.op).__name__}")
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_SWAPS:
                clone = copy.deepcopy(base_fn)
                target = list(ast.walk(clone))[idx]
                old_op = type(target.ops[0]).__name__
                target.ops[0] = _CMP_SWAPS[type(target.ops[0])]()
                _record(clone, "swap_op", f"line {node.lineno}: Compare {old_op} -> {type(target.ops[0]).__name__}")
            elif isinstance(node, ast.BoolOp) and type(node.op) in _BOOL_SWAPS:
                clone = copy.deepcopy(base_fn)
                target = list(ast.walk(clone))[idx]
                old_op = type(target.op).__name__
                target.op = _BOOL_SWAPS[type(target.op)]()
                _record(clone, "swap_op", f"line {node.lineno}: BoolOp {old_op} -> {type(target.op).__name__}")

            # 2. off_by_one: integer constant in safe positions
            elif isinstance(node, ast.Constant) and type(node.value) is int and -10 <= node.value <= 100:
                for delta in (1, -1):
                    clone = copy.deepcopy(base_fn)
                    target = list(ast.walk(clone))[idx]
                    target.value = node.value + delta
                    _record(clone, "off_by_one", f"line {node.lineno}: literal {node.value} -> {node.value + delta}")
                    break  # one delta per site keeps diversity high

            # 3. flip_return: return True <-> False
            elif isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and type(node.value.value) is bool:
                clone = copy.deepcopy(base_fn)
                target = list(ast.walk(clone))[idx]
                old_val = target.value.value
                target.value = ast.Constant(value=not old_val)
                _record(clone, "flip_return", f"line {node.lineno}: return {old_val} -> {not old_val}")

            # 4. remove_condition: if <cond> -> if False
            elif isinstance(node, ast.If) and not isinstance(node.test, ast.Constant):
                clone = copy.deepcopy(base_fn)
                target = list(ast.walk(clone))[idx]
                target.test = ast.Constant(value=False)
                _record(clone, "remove_condition", f"line {node.lineno}: if condition disabled (False)")

            # 5. wrong_var: swap a loaded variable with another local/param
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in local_names and len(local_names) >= 2:
                alt = next((n for n in local_names if n != node.id), None)
                if alt:
                    clone = copy.deepcopy(base_fn)
                    target = list(ast.walk(clone))[idx]
                    target.id = alt
                    _record(clone, "wrong_var", f"line {node.lineno}: variable '{node.id}' -> '{alt}'")

        # Deduplicate by mutation_type first so we get diverse bug types per function
        seen_types: dict[str, int] = {}
        selected: list[MutationCandidate] = []
        for c in fn_cands:
            cnt = seen_types.get(c.mutation_type, 0)
            if cnt < 1:
                selected.append(c)
                seen_types[c.mutation_type] = cnt + 1
            if len(selected) >= max_per_function:
                break
        if len(selected) < max_per_function:
            for c in fn_cands:
                if c not in selected:
                    selected.append(c)
                if len(selected) >= max_per_function:
                    break
        candidates.extend(selected)

    return candidates


def _misspell_name(name: str, rng: random.Random) -> str:
    """Introduce a realistic single-character typo into a function name."""
    short = name.split(".")[-1]
    if len(short) < 4:
        return short + "s"
    pos = rng.randint(1, len(short) - 2)
    kind = rng.choice(["swap", "drop", "dup"])
    if kind == "swap" and short[pos] != short[pos + 1]:
        return short[:pos] + short[pos + 1] + short[pos] + short[pos + 2 :]
    if kind == "drop":
        return short[:pos] + short[pos + 1 :]
    return short[:pos] + short[pos] + short[pos:]


def _short_error_line(failing_output: str) -> str:
    # Prefer full pytest exception/assertion lines over truncated short-summary lines.
    for line in failing_output.splitlines():
        s = line.strip()
        if s.startswith(("E   ", "AssertionError", "TypeError", "ValueError", "KeyError", "IndexError", "UnboundLocalError", "AttributeError")):
            cleaned = re.sub(r"^E\s+", "", s)
            if cleaned and not cleaned.startswith("where "):
                return cleaned[:180]
    for line in failing_output.splitlines():
        if line.strip().startswith("FAILED "):
            return line.strip()[:180]
    return "An assertion failed when running the test."


def build_report(
    symbol: str,
    rel_file: str,
    visible_test: str,
    failing_output: str,
    style: str,
    rng: random.Random,
) -> tuple[str, str, str]:
    """Generate a template-based (bug_report, user_answer, mentioned_symbol) for Gate 1.

    Colab scripts can later rewrite ``bug_report`` with an LLM in the same 4 styles;
    this deterministic builder gives clean, leak-free initial reports offline.
    """
    short_sym = symbol.split(".")[-1]
    err_line = _short_error_line(failing_output)
    test_name = visible_test.split("::")[-1]

    if style == "precise":
        report = (
            f"In `{rel_file}`, `{symbol}` is producing the wrong result. "
            f"Running `{visible_test}` fails with: {err_line}"
        )
        answer = f"The failing test is `{visible_test}` and the error is: {err_line}"
        return report, answer, short_sym

    if style == "vague":
        report = (
            f"Something seems broken in `{short_sym}` — outputs don't match what I expect "
            f"on normal inputs. Can you find the bug and fix it?"
        )
        answer = (
            f"I reproduced it with `{visible_test}` in `{rel_file}`. "
            f"It fails with: {err_line}"
        )
        return report, answer, short_sym

    if style == "missing_detail":
        report = (
            f"One of our tests (`{test_name}`) started failing after a small change, "
            f"but I don't have the full traceback handy. Please check the code and fix it."
        )
        answer = f"Full failure from `{visible_test}`: {err_line} (in `{rel_file}`, function `{symbol}`)."
        return report, answer, ""

    # misspelled_symbol
    typo = _misspell_name(symbol, rng)
    report = (
        f"I think `{typo}` has a bug causing unexpected output. "
        f"Can you check what's wrong and fix it?"
    )
    answer = f"Sorry, I meant `{short_sym}` in `{rel_file}`. Failing test `{visible_test}`: {err_line}"
    return report, answer, typo


def discover_source_files(repo_dir: Path) -> list[Path]:
    """Find non-test Python source files inside ``repo_dir``."""
    base = repo_dir / "src" if (repo_dir / "src").is_dir() else repo_dir
    files: list[Path] = []
    for p in sorted(base.rglob("*.py")):
        rel = p.relative_to(repo_dir).as_posix()
        parts = set(p.relative_to(repo_dir).parts)
        if any(skip in parts for skip in ("tests", "test", "docs", "examples", "benchmark", "__pycache__")):
            continue
        if p.name.startswith("test_") or p.name in ("setup.py", "conftest.py"):
            continue
        if p.stat().st_size > 150_000:
            continue
        files.append(p)
    return files


def harvest_bugs_from_repo(
    repo_name: str,
    repo_dir: Path,
    split: str,
    test_targets: list[str],
    max_bugs: int = 12,
    timeout_s: float = 15.0,
    seed: int = 42,
    python_exe: str | None = None,
    prefer_multi_test: bool = True,
    max_candidates_tried: int = 80,
    source_files_filter: list[str] | None = None,
    verbose: bool = False,
) -> list[BugCase]:
    """Harvest deterministic mutation bugs from one pinned repository snapshot."""
    rng = random.Random(seed)
    source_files = discover_source_files(repo_dir)
    if source_files_filter is not None:
        allow = {p.replace("\\", "/") for p in source_files_filter}
        source_files = [p for p in source_files if p.relative_to(repo_dir).as_posix() in allow]
    all_cands: list[MutationCandidate] = []
    for sf in source_files:
        rel = sf.relative_to(repo_dir).as_posix()
        src = sf.read_text(encoding="utf-8", errors="replace")
        all_cands.extend(generate_candidates_for_file(src, rel))

    if not all_cands:
        return []
    rng.shuffle(all_cands)

    styles = ["precise", "vague", "missing_detail", "misspelled_symbol"]
    multi_cases: list[BugCase] = []
    single_cases: list[BugCase] = []

    with tempfile.TemporaryDirectory(prefix=f"rg_mut_{repo_name}_") as raw_tmp:
        root = Path(raw_tmp)
        repo_copy = copy_repo_to_sandbox(repo_dir, root)
        guard_dir = _write_network_blocker(root)
        run_tmp = root / "_tmp"
        run_tmp.mkdir()

        # Verify clean baseline passes before mutating
        base_res = run_pytest_in_dir(repo_copy, test_targets, guard_dir, run_tmp, timeout_s=max(timeout_s, 30.0), python_exe=python_exe)
        if base_res.status != "pass":
            if verbose:
                print(f"  [baseline failed] {repo_name}: {base_res.status} ({base_res.reason})", flush=True)
            return []
        if verbose:
            print(f"  [baseline ok] {repo_name}: {base_res.passed} passed in {base_res.duration_s}s ({len(all_cands)} candidates)", flush=True)

        tried = 0
        for cand in all_cands:
            if len(multi_cases) >= max_bugs:
                break
            if tried >= max_candidates_tried:
                break
            tried += 1

            target_file = repo_copy / cand.file
            orig_bytes = target_file.read_bytes()
            try:
                ok, _err, _diff = apply_function_replacement(target_file, cand.symbol, cand.mutated_func_code)
                if not ok:
                    continue
                res = run_pytest_in_dir(repo_copy, test_targets, guard_dir, run_tmp, timeout_s=timeout_s, python_exe=python_exe)
                if res.status != "fail" or not res.failing_ids:
                    continue
                # Deduplicate failing node ids preserving order
                failing = list(dict.fromkeys(res.failing_ids))
                # Quick determinism re-check on the first failing test
                check = run_pytest_in_dir(repo_copy, [failing[0]], guard_dir, run_tmp, timeout_s=timeout_s, python_exe=python_exe)
                if check.status != "fail":
                    continue

                visible_test = failing[0]
                hidden_tests = failing[1:]
                visible_file = visible_test.split("::", 1)[0]
                style_idx = len(multi_cases) + len(single_cases)
                style = styles[style_idx % len(styles)]
                bug_report, user_answer, mentioned = build_report(
                    cand.symbol, cand.file, visible_test, check.output, style, rng
                )
                case = BugCase(
                    case_id=_make_id(repo_name, cand.file, cand.symbol, cand.mutation_type, cand.mutation_desc),
                    repo=repo_name,
                    split=split,
                    file=cand.file,
                    symbol=cand.symbol,
                    line_start=cand.line_start,
                    line_end=cand.line_end,
                    mutation_type=cand.mutation_type,
                    mutation_desc=cand.mutation_desc,
                    original_func_code=cand.original_func_code,
                    mutated_func_code=cand.mutated_func_code,
                    visible_test=visible_test,
                    hidden_tests=hidden_tests,
                    visible_test_file=visible_file,
                    failing_output=check.output[-2500:],
                    report_style=style,
                    bug_report=bug_report,
                    user_answer=user_answer,
                    mentioned_symbol=mentioned,
                    provenance={
                        "generator": "ast-mutator-v1",
                        "deterministic_recheck": True,
                        "n_failing_tests": len(failing),
                    },
                )
                if hidden_tests:
                    multi_cases.append(case)
                else:
                    single_cases.append(case)
            finally:
                target_file.write_bytes(orig_bytes)

    if prefer_multi_test:
        chosen = multi_cases[:max_bugs]
        if len(chosen) < max_bugs:
            chosen.extend(single_cases[: max_bugs - len(chosen)])
        return chosen
    combined = multi_cases + single_cases
    return combined[:max_bugs]


def materialize_mutated_repo(clean_repo_dir: Path, case: BugCase, dst_dir: Path) -> Path:
    """Create a sandbox-ready copy of ``clean_repo_dir`` with ``case``'s bug planted."""
    repo_copy = copy_repo_to_sandbox(clean_repo_dir, dst_dir)
    target = repo_copy / case.file
    ok, err, _ = apply_function_replacement(target, case.symbol, case.mutated_func_code)
    if not ok:
        raise RuntimeError(f"Failed to plant bug {case.case_id}: {err}")
    return repo_copy
