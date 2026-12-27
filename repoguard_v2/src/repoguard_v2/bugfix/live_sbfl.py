"""Live Spectrum-Based Fault Localization (SBFL) via lightweight pytest call tracing.

Runs inside the existing temporary-copy sandbox (stripped env, blocked outbound sockets,
wall-clock timeout). Zero extra dependencies (uses stdlib ``sys.settrace`` on ``call``
events ONLY — fast even on 1,000+ test suites).

Does NOT touch recorded benchmark data, ``bugfix-v2``, or the trained DQN checkpoint.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from repoguard_v2.bugfix.sandbox import IGNORE_NAMES, NETWORK_BLOCK_SITECUSTOMIZE
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.types import Symbol

_MISSING_DEP_RE = re.compile(r"(?:ModuleNotFoundError|ImportError):\s*No module named ['\"]([^'\"]+)['\"]")

# Frozen default formula (updated strictly after tuning on the 10-bug tuning split ONLY).
DEFAULT_SBFL_FORMULA = "ochiai"

SBFL_TRACE_PLUGIN = '''"""Pytest plugin: records per-function failing/passing coverage using call-only settrace."""
import json
import os
import sys

_REPO_ROOT = os.path.normcase(os.path.realpath(os.environ.get("_RG_REPO_ROOT", "")))
_IGNORE = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".tox", ".nox", ".venv", "venv", "node_modules", "dist", "build",
}
_RESULTS = {"passed": [], "failed": [], "errors": [], "skipped": []}
_CODE_CACHE = {}  # (filename, firstlineno, co_name) -> (rel_path, firstlineno, co_name) | None
_EF = {}  # "rel|line|name" -> count
_EP = {}  # "rel|line|name" -> count
_CURRENT = set()
_TEST_FAILED = {}  # nodeid -> bool


def _norm_nodeid(nid):
    if "::" in nid:
        p, rest = nid.split("::", 1)
        return p.replace("\\\\", "/") + "::" + rest
    return nid.replace("\\\\", "/")


def _is_test_rel(rel):
    low = rel.replace("\\\\", "/").lower()
    parts = low.split("/")
    name = parts[-1]
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _classify(filename, firstlineno, co_name):
    key = (filename, firstlineno, co_name)
    if key in _CODE_CACHE:
        return _CODE_CACHE[key]
    res = None
    if filename and not filename.startswith("<") and filename.endswith(".py"):
        if co_name not in ("<module>", "<listcomp>", "<genexpr>", "<dictcomp>", "<setcomp>", "<lambda>"):
            norm = os.path.normcase(os.path.realpath(filename))
            if _REPO_ROOT and (norm.startswith(_REPO_ROOT + os.sep) or norm == _REPO_ROOT):
                rel = os.path.relpath(norm, _REPO_ROOT).replace("\\\\", "/")
                parts = rel.split("/")
                if not any(p in _IGNORE for p in parts) and not _is_test_rel(rel):
                    res = (rel, int(firstlineno), co_name)
    _CODE_CACHE[key] = res
    return res


def _trace_calls(frame, event, arg):
    if event == "call":
        code = frame.f_code
        hit = _classify(code.co_filename, code.co_firstlineno, code.co_name)
        if hit is not None:
            _CURRENT.add(hit)
    return None


def pytest_runtest_call(item):
    _CURRENT.clear()
    prev = sys.gettrace()
    sys.settrace(_trace_calls)
    try:
        item.runtest()
    finally:
        sys.settrace(prev)
        nid = _norm_nodeid(item.nodeid)
        _TEST_FAILED[nid] = list(_CURRENT)


def pytest_runtest_logreport(report):
    nid = _norm_nodeid(report.nodeid)
    if report.when == "call":
        touched = _TEST_FAILED.pop(nid, [])
        if report.passed:
            _RESULTS["passed"].append(nid)
            for rel, ln, nm in touched:
                k = f"{rel}|{ln}|{nm}"
                _EP[k] = _EP.get(k, 0) + 1
        elif report.failed:
            _RESULTS["failed"].append(nid)
            for rel, ln, nm in touched:
                k = f"{rel}|{ln}|{nm}"
                _EF[k] = _EF.get(k, 0) + 1
        elif report.skipped:
            _RESULTS["skipped"].append(nid)
    elif report.when in ("setup", "teardown") and report.failed:
        _RESULTS["errors"].append(nid)
        touched = _TEST_FAILED.pop(nid, [])
        for rel, ln, nm in touched:
            k = f"{rel}|{ln}|{nm}"
            _EF[k] = _EF.get(k, 0) + 1
    elif report.when == "setup" and report.skipped:
        _RESULTS["skipped"].append(nid)


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("_RG_SBFL_JSON")
    if not out:
        return
    funcs = []
    for k in set(_EF) | set(_EP):
        rel, ln_s, nm = k.split("|", 2)
        funcs.append({
            "file": rel,
            "firstlineno": int(ln_s),
            "name": nm,
            "ef": int(_EF.get(k, 0)),
            "ep": int(_EP.get(k, 0)),
        })
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({**_RESULTS, "funcs": funcs}, fh)
'''


@dataclass
class TracedFunc:
    file: str
    firstlineno: int
    name: str
    ef: int
    ep: int


@dataclass
class SBFLRunResult:
    ok: bool
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    funcs: list[TracedFunc] = field(default_factory=list)
    output: str = ""
    missing_deps: list[str] = field(default_factory=list)
    timed_out: bool = False


@dataclass
class SuspectFunction:
    qualname: str
    file: str
    start_line: int
    end_line: int
    ef: int
    ep: int
    total_failed: int
    total_passed: int
    score: float
    n_lines: int

    def to_json(self) -> dict[str, Any]:
        return {
            "qualname": self.qualname,
            "file": self.file,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "ef": self.ef,
            "ep": self.ep,
            "total_failed": self.total_failed,
            "total_passed": self.total_passed,
            "score": round(self.score, 4),
            "n_lines": self.n_lines,
        }


def run_project_pytest_sbfl_sandbox(
    project_root: Path,
    *,
    timeout_s: int = 90,
) -> SBFLRunResult:
    """Copy project into temp dir and run pytest with call-level SBFL tracing."""
    tmp = Path(tempfile.mkdtemp(prefix="rg_sbfl_sb_"))
    try:
        repo_copy = tmp / "repo"
        shutil.copytree(project_root, repo_copy, ignore=shutil.ignore_patterns(*IGNORE_NAMES))

        helper = tmp / "helper"
        helper.mkdir()
        (helper / "sitecustomize.py").write_text(NETWORK_BLOCK_SITECUSTOMIZE, encoding="utf-8")
        (helper / "rg_sbfl_plugin.py").write_text(SBFL_TRACE_PLUGIN, encoding="utf-8")
        report_json = tmp / "sbfl.json"

        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": str(tmp),
            "TMP": str(tmp),
            "HOME": str(tmp),
            "USERPROFILE": str(tmp),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join([str(helper), str(repo_copy), str(repo_copy / "src")]),
            "_RG_REPO_ROOT": str(repo_copy),
            "_RG_SBFL_JSON": str(report_json),
        }
        cmd = [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "rg_sbfl_plugin", "--tb=short", "-q", "--no-header"]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_copy),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            return SBFLRunResult(ok=False, output=out + "\n" + err, timed_out=True)

        missing = sorted(set(_MISSING_DEP_RE.findall(combined)))
        data: dict[str, Any] = {"passed": [], "failed": [], "errors": [], "skipped": [], "funcs": []}
        if report_json.is_file():
            try:
                data = json.loads(report_json.read_text(encoding="utf-8"))
            except ValueError:
                pass
        funcs = [
            TracedFunc(
                file=str(f["file"]).replace("\\", "/"),
                firstlineno=int(f["firstlineno"]),
                name=str(f["name"]),
                ef=int(f["ef"]),
                ep=int(f["ep"]),
            )
            for f in data.get("funcs", [])
        ]
        return SBFLRunResult(
            ok=True,
            passed=list(data.get("passed", [])),
            failed=list(data.get("failed", [])),
            errors=list(data.get("errors", [])),
            skipped=list(data.get("skipped", [])),
            funcs=funcs,
            output=combined.strip()[-4000:],
            missing_deps=missing,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compute_sbfl_score(
    ef: int,
    ep: int,
    total_failed: int,
    total_passed: int,
    formula: str = DEFAULT_SBFL_FORMULA,
) -> float:
    """Compute suspiciousness score from failing/passing test execution counts."""
    if ef <= 0 or total_failed <= 0:
        return 0.0
    nf = max(0, total_failed - ef)
    np_ = max(0, total_passed - ep)

    if formula == "ochiai":
        denom = math.sqrt(float(total_failed) * float(ef + ep))
        return ef / denom if denom > 0 else 0.0
    if formula == "tarantula":
        fr = ef / float(total_failed)
        pr = (ep / float(total_passed)) if total_passed > 0 else 0.0
        denom = fr + pr
        return fr / denom if denom > 0 else 0.0
    if formula == "dstar2":
        denom = ep + nf
        return (ef * ef) / float(denom) if denom > 0 else float(ef * ef) * 100.0
    if formula == "dstar3":
        denom = ep + nf
        return (ef ** 3) / float(denom) if denom > 0 else float(ef ** 3) * 100.0
    if formula == "jaccard":
        denom = ef + nf + ep
        return ef / float(denom) if denom > 0 else 0.0
    raise ValueError(f"Unknown SBFL formula: {formula!r}")


def _match_symbol(tf: TracedFunc, by_file: dict[str, list[Symbol]]) -> Symbol | None:
    rel_low = tf.file.replace("\\", "/").lower()
    cands = by_file.get(rel_low, [])
    if not cands:
        return None
    # Prefer innermost function/method enclosing firstlineno
    spanning = [
        s for s in cands
        if s.kind in ("function", "method") and s.start_line <= tf.firstlineno <= s.end_line
    ]
    if spanning:
        return min(spanning, key=lambda s: (s.end_line - s.start_line, 0 if s.name == tf.name else 1))
    exact_name = [s for s in cands if s.kind in ("function", "method") and s.name == tf.name]
    if exact_name:
        return min(exact_name, key=lambda s: abs(s.start_line - tf.firstlineno))
    return None


def rank_suspects(
    sbfl: SBFLRunResult,
    index: RepoIndex,
    *,
    formula: str = DEFAULT_SBFL_FORMULA,
    max_suspects: int = 3,
    size_tiebreak: bool = True,
    bug_report: str = "",
) -> list[SuspectFunction]:
    """Rank project functions executed by failing tests using failing vs passing coverage."""
    total_failed = len(sbfl.failed) + len(sbfl.errors)
    total_passed = len(sbfl.passed)
    if total_failed == 0 or not sbfl.funcs:
        return []

    by_file: dict[str, list[Symbol]] = {}
    for s in index.symbols:
        if s.kind in ("function", "method"):
            key = s.file.replace("\\", "/").lower()
            by_file.setdefault(key, []).append(s)

    agg: dict[str, tuple[Symbol, int, int]] = {}
    for tf in sbfl.funcs:
        if tf.ef <= 0:
            continue
        sym = _match_symbol(tf, by_file)
        if sym is None:
            continue
        prev = agg.get(sym.qualname)
        if prev is None:
            agg[sym.qualname] = (sym, tf.ef, tf.ep)
        else:
            agg[sym.qualname] = (sym, max(prev[1], tf.ef), max(prev[2], tf.ep))

    report_low = bug_report.lower()
    suspects: list[SuspectFunction] = []
    for sym, ef, ep in agg.values():
        score = compute_sbfl_score(ef, ep, total_failed, total_passed, formula=formula)
        n_lines = max(1, sym.end_line - sym.start_line + 1)
        suspects.append(
            SuspectFunction(
                qualname=sym.qualname,
                file=sym.file.replace("\\", "/"),
                start_line=sym.start_line,
                end_line=sym.end_line,
                ef=ef,
                ep=ep,
                total_failed=total_failed,
                total_passed=total_passed,
                score=score,
                n_lines=n_lines,
            )
        )

    def _sort_key(s: SuspectFunction):
        named_bonus = 0 if (report_low and s.qualname.split(".")[-1].lower() in report_low) else 1
        return (
            -round(s.score, 6),
            -s.ef,
            s.ep,
            named_bonus if size_tiebreak else 0,
            s.n_lines if size_tiebreak else 0,
            s.qualname,
        )

    suspects.sort(key=_sort_key)
    return suspects[:max_suspects]
