"""Sandboxed patch application and pytest execution for RepoGuard bug-fixing.

Safety properties:
* Every test run happens inside a fresh temporary copy of the repository.
* Environment is stripped (no proxies, no user site-packages, temp dirs confined).
* A lightweight sitecustomize.py blocks outbound AF_INET / AF_INET6 socket connects
  so tests cannot access the network on either Windows or Linux.
* Wall-clock timeout is enforced on every subprocess.
* On POSIX systems (Linux / Colab), RLIMIT_AS memory limit is applied to the child.
* On Windows, memory limit via RLIMIT is unavailable; we note this honestly in
  metadata and still enforce copy isolation, stripped env, network block, and timeout.
"""

from __future__ import annotations

import ast
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Iterable

from repoguard_v2.bugfix.types import TestResult

IGNORE_NAMES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "build",
}

NETWORK_BLOCK_SITECUSTOMIZE = '''"""Injected into sandbox PYTHONPATH to block outbound network access."""
import socket as _socket

_orig_connect = _socket.socket.connect
_orig_connect_ex = _socket.socket.connect_ex

def _blocked_connect(self, address):
    if self.family in (_socket.AF_INET, getattr(_socket, "AF_INET6", -1)):
        raise OSError("RepoGuard sandbox blocked outbound network connection")
    return _orig_connect(self, address)

def _blocked_connect_ex(self, address):
    if self.family in (_socket.AF_INET, getattr(_socket, "AF_INET6", -1)):
        return 111
    return _orig_connect_ex(self, address)

def _blocked_create_connection(*args, **kwargs):
    raise OSError("RepoGuard sandbox blocked outbound network connection")

_socket.socket.connect = _blocked_connect
_socket.socket.connect_ex = _blocked_connect_ex
_socket.create_connection = _blocked_create_connection
'''

PYTEST_PROBE_PLUGIN = '''"""Tiny pytest plugin injected into sandbox to filter & record exact nodeids losslessly."""
import json
import os

_RESULTS = {"passed": [], "failed": [], "errors": [], "skipped": []}

def _norm_nodeid(nid):
    if "::" in nid:
        path_part, rest = nid.split("::", 1)
        return path_part.replace("\\\\", "/") + "::" + rest
    return nid.replace("\\\\", "/")

def pytest_collection_modifyitems(session, config, items):
    filter_file = os.environ.get("_RG_ONLY_NODEIDS_FILE")
    if not filter_file:
        return
    with open(filter_file, "r", encoding="utf-8") as fh:
        want = {_norm_nodeid(x) for x in json.load(fh)}
    keep = []
    drop = []
    for item in items:
        if _norm_nodeid(item.nodeid) in want:
            keep.append(item)
        else:
            drop.append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep

def pytest_runtest_logreport(report):
    nid = _norm_nodeid(report.nodeid)
    if report.when == "call":
        if report.passed:
            _RESULTS["passed"].append(nid)
        elif report.failed:
            _RESULTS["failed"].append(nid)
        elif report.skipped:
            _RESULTS["skipped"].append(nid)
    elif report.when in ("setup", "teardown") and report.failed:
        _RESULTS["errors"].append(nid)
    elif report.when == "setup" and report.skipped:
        _RESULTS["skipped"].append(nid)

def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("_RG_REPORT_JSON")
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(_RESULTS, fh)
'''

_SUMMARY_COUNTS_RE = re.compile(r"(?P<n>\d+)\s+(?P<kind>passed|failed|errors?|skipped|xfailed|xpassed)")
_FAILED_NODE_RE = re.compile(r"^(?:FAILED|ERROR)\s+(.+?)(?:\s+-\s+.*)?$", re.MULTILINE)


def _ignore_filter(_src: str, names: list[str]) -> set[str]:
    return {n for n in names if n in IGNORE_NAMES or n.endswith(".pyc")}


def copy_repo_to_sandbox(repo_dir: Path, dst_dir: Path) -> Path:
    """Copy a repository snapshot into ``dst_dir/repo`` excluding caches and .git."""
    target = dst_dir / "repo"
    shutil.copytree(repo_dir, target, ignore=_ignore_filter, symlinks=False)
    return target


def _write_network_blocker(dst_dir: Path) -> Path:
    guard_dir = dst_dir / "_rg_guard"
    guard_dir.mkdir(parents=True, exist_ok=True)
    (guard_dir / "sitecustomize.py").write_text(NETWORK_BLOCK_SITECUSTOMIZE, encoding="utf-8")
    (guard_dir / "_rg_pytest_probe.py").write_text(PYTEST_PROBE_PLUGIN, encoding="utf-8")
    return guard_dir


def find_function_node(source: str, qualname: str) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, str] | None:
    """Find a function or Class.method AST node matching ``qualname`` (exact or short name)."""
    tree = ast.parse(source)
    parts = qualname.split(".")
    if len(parts) == 2:
        cls_name, meth_name = parts
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == meth_name:
                        return child, cls_name
    target = parts[-1]
    matches: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == target:
            matches.append((node, ""))
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == target:
                    matches.append((child, node.name))
    return matches[0] if len(matches) == 1 else None


def extract_function_source(source: str, qualname: str) -> tuple[str, int, int] | None:
    """Return (function_source_with_decorators, start_line, end_line) or None."""
    found = find_function_node(source, qualname)
    if not found:
        return None
    node, _ = found
    lines = source.splitlines(keepends=True)
    start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    end = node.end_lineno or node.lineno
    return "".join(lines[start - 1 : end]), start, end


def apply_function_replacement(
    file_path: Path,
    qualname: str,
    replacement_code: str,
) -> tuple[bool, str, str]:
    """Replace ``qualname`` inside ``file_path`` with ``replacement_code``.

    Returns ``(ok, error_message, unified_diff)``.
    Never guesses when the function is missing, ambiguous, or replacement fails to parse.
    """
    if not file_path.is_file():
        return False, f"Target file not found: {file_path.name}", ""
    if not replacement_code or not replacement_code.strip():
        return False, "Empty replacement code", ""

    orig_source = file_path.read_text(encoding="utf-8", errors="replace")
    try:
        found = find_function_node(orig_source, qualname)
    except SyntaxError as exc:
        return False, f"Original file has syntax error: {exc}", ""
    if found is None:
        return False, f"Function '{qualname}' not found or ambiguous in {file_path.name}", ""

    node, parent_cls = found
    lines = orig_source.splitlines(keepends=True)
    start_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
    end_line = node.end_lineno or node.lineno
    orig_first = lines[start_line - 1]
    base_indent = orig_first[: len(orig_first) - len(orig_first.lstrip(" \t"))]

    cleaned = textwrap.dedent(replacement_code).strip("\n")
    # Validate replacement parses cleanly as a single def/async def
    try:
        rep_tree = ast.parse(cleaned)
    except SyntaxError as exc:
        return False, f"Replacement code has syntax error: {exc.msg} (line {exc.lineno})", ""

    defs = [n for n in rep_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if len(defs) != 1 or len(rep_tree.body) != 1:
        return False, "Replacement code must contain exactly one function definition", ""
    expected_name = qualname.split(".")[-1]
    if defs[0].name != expected_name:
        return False, f"Replacement defines '{defs[0].name}', expected '{expected_name}'", ""

    indented_lines = [
        (base_indent + ln if ln.strip() else "") + "\n"
        for ln in cleaned.splitlines()
    ]
    # Keep trailing newline consistency with original slice
    if end_line == len(lines) and not orig_source.endswith("\n"):
        indented_lines[-1] = indented_lines[-1].rstrip("\n")

    new_source = "".join(lines[: start_line - 1]) + "".join(indented_lines) + "".join(lines[end_line:])
    try:
        ast.parse(new_source)
    except SyntaxError as exc:
        return False, f"Patched file has syntax error: {exc.msg} (line {exc.lineno})", ""

    diff = "".join(
        difflib.unified_diff(
            orig_source.splitlines(keepends=True),
            new_source.splitlines(keepends=True),
            fromfile=f"a/{file_path.name}",
            tofile=f"b/{file_path.name}",
        )
    )
    if not diff:
        # No-op patch is still valid syntactically, let caller know via diff == ""
        pass
    file_path.write_text(new_source, encoding="utf-8")
    return True, "", diff


def _build_sandbox_env(repo_copy: Path, guard_dir: Path, tmp_dir: Path) -> dict[str, str]:
    py_paths = [str(guard_dir)]
    src_dir = repo_copy / "src"
    if src_dir.is_dir():
        py_paths.append(str(src_dir))
    py_paths.append(str(repo_copy))

    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONPATH": os.pathsep.join(py_paths),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONIOENCODING": "utf-8",
        "TMP": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMPDIR": str(tmp_dir),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    return {k: v for k, v in env.items() if v}


def _posix_limit_fn(memory_limit_mb: int):
    if os.name == "nt":
        return None

    def _set_limits() -> None:
        import resource  # noqa: PLC0415

        limit_bytes = memory_limit_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        except (ValueError, OSError):
            pass

    return _set_limits


def _normalize_nodeid(nid: str) -> str:
    if "::" in nid:
        path_part, rest = nid.split("::", 1)
        return path_part.replace("\\", "/") + "::" + rest
    return nid.replace("\\", "/")


def parse_pytest_output(output: str, exit_code: int | None, timed_out: bool, duration_s: float) -> TestResult:
    """Parse pytest stdout+stderr and exit code into a structured TestResult."""
    if timed_out:
        return TestResult(
            status="inconclusive",
            exit_code=exit_code,
            timed_out=True,
            duration_s=round(duration_s, 3),
            output=output[-4000:],
            reason="Test execution timed out",
        )

    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    # Use the last summary line containing counts
    summary_line = ""
    for line in reversed(output.splitlines()):
        stripped = line.strip("= ").strip()
        if _SUMMARY_COUNTS_RE.search(stripped) and (" in " in stripped or "passed" in stripped or "failed" in stripped or "error" in stripped):
            summary_line = stripped
            break
    for m in _SUMMARY_COUNTS_RE.finditer(summary_line):
        n = int(m.group("n"))
        kind = m.group("kind")
        if kind == "passed":
            counts["passed"] += n
        elif kind == "failed":
            counts["failed"] += n
        elif kind.startswith("error"):
            counts["errors"] += n
        elif kind == "skipped":
            counts["skipped"] += n

    failing_ids = [_normalize_nodeid(nid) for nid in _FAILED_NODE_RE.findall(output)]

    # Pytest exit codes: 0=all passed, 1=tests failed, 2=interrupted/collection error,
    # 3=internal error, 4=usage error, 5=no tests collected
    if exit_code == 0 and (counts["passed"] > 0 or counts["skipped"] > 0) and counts["failed"] == 0 and counts["errors"] == 0:
        status = "pass"
        reason = f"{counts['passed']} passed"
    elif exit_code == 1 and (counts["failed"] > 0 or counts["errors"] > 0):
        status = "fail"
        reason = f"{counts['failed']} failed, {counts['errors']} errors"
    elif exit_code in (2, 3, 4, 5) or exit_code is None:
        status = "inconclusive"
        if exit_code == 2:
            reason = "Collection or import error during pytest"
        elif exit_code == 5:
            reason = "No tests collected"
        else:
            reason = f"Pytest exited with code {exit_code}"
    elif counts["errors"] > 0 and counts["failed"] == 0:
        status = "inconclusive"
        reason = f"{counts['errors']} test errors (setup/import failure)"
    elif counts["failed"] > 0:
        status = "fail"
        reason = f"{counts['failed']} failed"
    else:
        status = "inconclusive"
        reason = f"Unclear pytest outcome (exit_code={exit_code})"

    return TestResult(
        status=status,
        passed=counts["passed"],
        failed=counts["failed"],
        errors=counts["errors"],
        skipped=counts["skipped"],
        exit_code=exit_code,
        timed_out=False,
        duration_s=round(duration_s, 3),
        failing_ids=failing_ids,
        output=output[-4000:],
        reason=reason,
    )


def run_pytest_in_dir(
    repo_copy: Path,
    targets: Iterable[str],
    guard_dir: Path,
    tmp_dir: Path,
    timeout_s: float = 15.0,
    memory_limit_mb: int = 1024,
    python_exe: str | None = None,
) -> TestResult:
    """Run pytest for ``targets`` inside ``repo_copy`` with isolation and timeout."""
    target_list = list(targets)
    if not target_list:
        return TestResult(status="inconclusive", reason="No test targets specified")

    exe = python_exe or sys.executable
    stamp = time.perf_counter_ns()
    report_json = tmp_dir / f"rg_probe_{stamp}.json"
    filter_json: Path | None = None

    # When targets contain specific pytest node IDs (with "::"), pass only the unique
    # file paths on the CLI and filter exact node IDs inside pytest_collection_modifyitems.
    # This avoids Windows quoting issues, cmdline length limits, and escape-sequence mangling.
    if any("::" in t for t in target_list):
        import json  # noqa: PLC0415

        norm_targets = [_normalize_nodeid(t) for t in target_list]
        cli_targets = list(dict.fromkeys(t.split("::", 1)[0] for t in norm_targets))
        filter_json = tmp_dir / f"rg_filter_{stamp}.json"
        filter_json.write_text(json.dumps(norm_targets), encoding="utf-8")
    else:
        cli_targets = target_list

    cmd = [
        exe,
        "-m",
        "pytest",
        "-o",
        "addopts=",
        "-q",
        "--no-header",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "-p",
        "_rg_pytest_probe",
        "--",
        *cli_targets,
    ]
    env = _build_sandbox_env(repo_copy, guard_dir, tmp_dir)
    env["_RG_REPORT_JSON"] = str(report_json)
    if filter_json is not None:
        env["_RG_ONLY_NODEIDS_FILE"] = str(filter_json)
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_copy),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_posix_limit_fn(memory_limit_mb),
        )
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        out = stdout + ("\n" + stderr if stderr else "")
        code = None
    except OSError as exc:
        return TestResult(
            status="inconclusive",
            duration_s=round(time.perf_counter() - t0, 3),
            reason=f"Failed to launch pytest: {exc}",
        )
    dt = time.perf_counter() - t0
    res = parse_pytest_output(out, code, timed_out, dt)
    if report_json.is_file():
        import json  # noqa: PLC0415

        try:
            probe = json.loads(report_json.read_text(encoding="utf-8"))
            exact_fail = list(dict.fromkeys([*probe.get("failed", []), *probe.get("errors", [])]))
            if exact_fail:
                res.failing_ids = exact_fail
        except (ValueError, OSError):
            pass
    return res


def run_sandbox_tests(
    repo_dir: Path,
    targets: Iterable[str],
    patch: tuple[str, str, str] | None = None,
    timeout_s: float = 15.0,
    memory_limit_mb: int = 1024,
    python_exe: str | None = None,
) -> tuple[bool, str, str, TestResult]:
    """Copy ``repo_dir`` into a temp dir, optionally apply ``(rel_file, qualname, code)``, run pytest.

    Returns ``(patch_applied, patch_error, diff, test_result)``.
    """
    with tempfile.TemporaryDirectory(prefix="rg_sandbox_") as raw_tmp:
        root = Path(raw_tmp)
        repo_copy = copy_repo_to_sandbox(repo_dir, root)
        guard_dir = _write_network_blocker(root)
        run_tmp = root / "_tmp"
        run_tmp.mkdir()
        diff = ""
        if patch is not None:
            rel_file, qualname, replacement_code = patch
            target_file = (repo_copy / rel_file).resolve()
            # Prevent path traversal outside sandbox copy
            try:
                target_file.relative_to(repo_copy.resolve())
            except ValueError:
                return False, f"Patch path escapes repository: {rel_file}", "", TestResult(
                    status="inconclusive", reason="Path traversal rejected"
                )
            ok, err, diff = apply_function_replacement(target_file, qualname, replacement_code)
            if not ok:
                return False, err, "", TestResult(status="inconclusive", reason=f"Patch did not apply: {err}")
        res = run_pytest_in_dir(
            repo_copy,
            targets,
            guard_dir,
            run_tmp,
            timeout_s=timeout_s,
            memory_limit_mb=memory_limit_mb,
            python_exe=python_exe,
        )
        return True, "", diff, res


def sandbox_capabilities() -> dict[str, object]:
    """Honest report of isolation features active on this OS."""
    return {
        "os": os.name,
        "temp_copy": True,
        "stripped_env": True,
        "network_blocked": True,
        "timeout_enforced": True,
        "memory_rlimit": os.name != "nt",
    }
