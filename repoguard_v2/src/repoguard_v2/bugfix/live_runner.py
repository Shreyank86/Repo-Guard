"""Live replacement for recorded BugFixOutcomeTable rows.

Runs the exact same 8-action controller loop, exact 36-feature ``BugFixState`` vector
(via ``to_bugfix_vector``), exact ``analyse`` / ``report_features_from_text`` /
``_build_retrieval_feats`` / ``test_output_features`` / ``DidYouMeanEngine`` functions,
and ``with_verify_safety_gate(..., strict_min_lambda=0.0)`` at EVERY strictness level.

Verification rules (strict, zero false greens):
* **Verified by tests**: requires at least one test that FAILED before the patch,
  PASSED after the patch, and ZERO new failures/errors introduced.
* **Declined (Couldn't fix)**: if tests can run and the patch fails any test,
  or introduces a regression, or the model abstains / emits malformed output.
* **Not verified**: if no failing test is available (no tests in project, all tests
  already pass before patch, missing dependencies [named], or test permission skipped),
  show the syntactically valid patch with a clear warning explaining why.

Streaming safety rule:
* NEVER stream raw ``bugfix-v2`` tagged output (STATUS:/FILE:/FUNCTION:/CAUSE:/code)
  to the user. Buffer it internally while emitting only plain-language status updates.
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from repoguard_v2.analysis import analyse
from repoguard_v2.bugfix.controller_baselines import (
    make_bugfix_rule_based,
    with_verify_safety_gate,
)
from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
from repoguard_v2.bugfix.env import (
    ABSTAIN,
    ANSWER_FIX,
    ASK,
    BUGFIX_ACTIONS,
    DEFAULT_BUGFIX_CFG,
    INSPECT,
    RUN_TEST,
    SEARCH,
    SUGGEST,
    VERIFY_FIX,
    BugFixEnv,
)
from repoguard_v2.bugfix.features import (
    BugFixState,
    report_features_from_text,
    test_output_features,
    to_bugfix_vector,
)
from repoguard_v2.bugfix.llm import build_bugfix_messages, parse_fix_proposal
from repoguard_v2.bugfix.outcomes import _build_retrieval_feats
from repoguard_v2.bugfix.sandbox import (
    IGNORE_NAMES,
    NETWORK_BLOCK_SITECUSTOMIZE,
    PYTEST_PROBE_PLUGIN,
)
from repoguard_v2.bugfix.service import resolve_risk
from repoguard_v2.bugfix.types import FixProposal
from repoguard_v2.config import load_config
from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.llm.host import EVAL_MAX_NEW_TOKENS, ModelHost
from repoguard_v2.retrieval.hybrid import HybridRetriever, inspect_expand

EmitFn = Callable[[str, dict[str, Any]], None]

TEST_PERMISSION_MESSAGE = (
    "Running tests will **execute project code** on your computer using `pytest`. "
    "RepoGuard runs tests on a temporary copy with a stripped environment, blocked "
    "outbound network sockets, and a timeout, **but this sandbox is not full isolation** "
    "(it is not a VM or container, and on Windows OS memory limits via `RLIMIT_AS` are unavailable).\n\n"
    "Only allow this for projects you trust."
)

_MISSING_DEP_RE = re.compile(r"(?:ModuleNotFoundError|ImportError):\s*No module named ['\"]([^'\"]+)['\"]")


def _extract_missing_deps(output: str) -> list[str]:
    return sorted(set(_MISSING_DEP_RE.findall(output or "")))


def _apply_function_patch(source_text: str, func_qualname: str, replacement_code: str) -> tuple[bool, str, str]:
    """Replace a single function or Class.method in Python source using AST line spans."""
    try:
        tree = ast.parse(source_text)
        rep_tree = ast.parse(replacement_code)
    except SyntaxError as exc:
        return False, "", f"Syntax error in patch or source: {exc.msg}"

    rep_funcs = [n for n in rep_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not rep_funcs:
        return False, "", "Patch did not contain a top-level `def` or `async def`."

    short = func_qualname.split(".")[-1]
    class_part = func_qualname.split(".")[0] if "." in func_qualname else None

    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    if class_part:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == class_part:
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == short:
                        target_node = item
                        break
    if target_node is None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == short:
                target_node = node
                break

    if target_node is None:
        return False, "", f"Could not locate function `{func_qualname}` in target file."

    start_line = min(
        [target_node.lineno] + [d.lineno for d in getattr(target_node, "decorator_list", [])]
    )
    end_line = getattr(target_node, "end_lineno", target_node.lineno)

    lines = source_text.splitlines(keepends=True)
    indent = " " * target_node.col_offset
    rep_lines = replacement_code.strip("\r\n").splitlines(keepends=True)
    indented = [
        (indent + ln if ln.strip() else ln) if not ln.startswith(indent) else ln
        for ln in rep_lines
    ]
    if indented and not indented[-1].endswith("\n"):
        indented[-1] += "\n"

    new_text = "".join(lines[: start_line - 1]) + "".join(indented) + "".join(lines[end_line:])
    try:
        ast.parse(new_text)
    except SyntaxError as exc:
        return False, "", f"Patched file failed syntax check: {exc.msg}"
    return True, new_text, ""


@dataclass
class SandboxRunResult:
    ok: bool
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    output: str = ""
    missing_deps: list[str] = field(default_factory=list)
    timed_out: bool = False


def run_project_pytest_sandbox(
    project_root: Path,
    *,
    patch_file: str | None = None,
    patch_text: str | None = None,
    timeout_s: int = 30,
) -> SandboxRunResult:
    """Copy project into temp dir, optionally apply patched file, and run pytest in sandbox."""
    tmp = Path(tempfile.mkdtemp(prefix="rg_live_sb_"))
    try:
        repo_copy = tmp / "repo"
        shutil.copytree(
            project_root,
            repo_copy,
            ignore=shutil.ignore_patterns(*IGNORE_NAMES),
        )
        if patch_file and patch_text is not None:
            dest = (repo_copy / patch_file.replace("\\", "/")).resolve()
            if repo_copy.resolve() in dest.parents:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(patch_text, encoding="utf-8")

        helper = tmp / "helper"
        helper.mkdir()
        (helper / "sitecustomize.py").write_text(NETWORK_BLOCK_SITECUSTOMIZE, encoding="utf-8")
        (helper / "rg_probe_plugin.py").write_text(PYTEST_PROBE_PLUGIN, encoding="utf-8")
        report_json = tmp / "report.json"

        env = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "TEMP": str(tmp),
            "TMP": str(tmp),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join([str(helper), str(repo_copy), str(repo_copy / "src")]),
            "_RG_REPORT_JSON": str(report_json),
        }
        cmd = [sys.executable, "-m", "pytest", "-p", "rg_probe_plugin", "--tb=short", "-q", "--no-header"]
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
            return SandboxRunResult(ok=False, output=out + "\n" + err, timed_out=True)

        missing = _extract_missing_deps(combined)
        data = {"passed": [], "failed": [], "errors": [], "skipped": []}
        if report_json.is_file():
            try:
                data = json.loads(report_json.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return SandboxRunResult(
            ok=True,
            passed=list(data.get("passed", [])),
            failed=list(data.get("failed", [])),
            errors=list(data.get("errors", [])),
            skipped=list(data.get("skipped", [])),
            output=combined.strip()[-4000:],
            missing_deps=missing,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class LiveBugFixRunner:
    """Runs the trained DQN (with safety gate at EVERY strictness level) on live projects."""

    def __init__(
        self,
        demo_dir: Path,
        cfg: dict[str, Any] | None = None,
        retrieval_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or DEFAULT_BUGFIX_CFG
        self.retrieval_cfg = retrieval_cfg or load_config()
        self.max_steps = int(self.cfg["rl"]["max_steps"])
        self.lmin = float(self.cfg["rl"]["lambda_min"])
        self.lmax = float(self.cfg["rl"]["lambda_max"])
        self._dqn_agent: DQNAgent | None = None
        ckpt = demo_dir / "bugfix_dqn.pt"
        meta = demo_dir / "bugfix_dqn.json"
        if ckpt.is_file() and meta.is_file():
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                agent = DQNAgent(BugFixEnv.obs_dim, BugFixEnv.n_actions, m.get("cfg", self.cfg))
                agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                self._dqn_agent = agent
            except Exception:
                self._dqn_agent = None

    @property
    def dqn_loaded(self) -> bool:
        return self._dqn_agent is not None

    def _select_action(self, obs: np.ndarray, mask: np.ndarray, risk_lambda: float, st: BugFixState) -> int:
        class _EnvShim:
            def __init__(self, state: BugFixState) -> None:
                self.st = state

        shim = _EnvShim(st)
        if self._dqn_agent is not None:
            agent = self._dqn_agent
            base = lambda o, m, _e: agent.act(o, m, greedy=True)
        else:
            base = make_bugfix_rule_based(self.cfg)
        # Apply safety gate at EVERY strictness level (strict_min_lambda=0.0)
        gated = with_verify_safety_gate(base, strict_min_lambda=0.0)
        return int(gated(obs, mask, shim))  # type: ignore[arg-type]

    def _valid_mask(self, st: BugFixState, suggest_confirmed: bool, can_run_test: bool) -> np.ndarray:
        m = np.zeros(len(BUGFIX_ACTIONS), dtype=bool)
        last = st.step >= self.max_steps - 1
        rf = st.report_feats
        unresolved_sym = rf.get("has_named_symbol", 0.0) >= 0.5 and rf.get("symbol_resolved", 1.0) < 1.0
        no_sym = rf.get("has_named_symbol", 0.0) < 0.5
        m[SEARCH] = (not st.did_search) and (not suggest_confirmed) and (not last)
        m[INSPECT] = (st.did_search or suggest_confirmed) and (not st.did_inspect) and (not last)
        m[RUN_TEST] = can_run_test and (not st.did_run_test) and (not last)
        m[ASK] = (not st.did_ask) and (not last)
        m[SUGGEST] = (not st.did_suggest) and (unresolved_sym or no_sym) and (not last)
        m[VERIFY_FIX] = (not st.did_verify_fix) and (not last)
        m[ANSWER_FIX] = True
        m[ABSTAIN] = True
        return m

    def run(
        self,
        *,
        bug_report: str,
        project_root: Path,
        index: RepoIndex,
        has_tests: bool,
        test_permission: str,  # "ask" | "allow" | "deny"
        host: ModelHost,
        strictness: str = "balanced",
        history_context: str = "",
        saved_state: dict[str, Any] | None = None,
        user_reply: str = "",
        confirmed_symbol: str | None = None,
        reject_suggestion: bool = False,
        permission_response: str | None = None,
        stop_event: threading.Event | None = None,
        emit: EmitFn = lambda _e, _d: None,
    ) -> dict[str, Any]:
        risk_key, lam = resolve_risk(strictness)
        retriever = HybridRetriever(index, self.retrieval_cfg)
        dym = DidYouMeanEngine(index)
        n_methods = len(retriever.methods)

        # Initialize or restore investigation state
        if saved_state:
            sdict = saved_state
            bug_report = str(sdict.get("bug_report", bug_report))
            steps: list[dict[str, Any]] = list(sdict.get("steps", []))
            st = BugFixState(
                report_feats=dict(sdict["report_feats"]),
                retrieval_feats=dict(sdict.get("retrieval_feats", {})),
                test_feats=dict(sdict.get("test_feats", {})),
                dialog_feats=dict(sdict.get("dialog_feats", {})),
                verify_feats=dict(sdict.get("verify_feats", {})),
                did_search=bool(sdict.get("did_search", False)),
                did_inspect=bool(sdict.get("did_inspect", False)),
                did_run_test=bool(sdict.get("did_run_test", False)),
                did_ask=bool(sdict.get("did_ask", False)),
                did_suggest=bool(sdict.get("did_suggest", False)),
                did_verify_fix=bool(sdict.get("did_verify_fix", False)),
                step=int(sdict.get("step", 0)),
                tokens=int(sdict.get("tokens", 0)),
                risk_lambda=lam,
                mode_is_bugfix=True,
            )
            suggest_confirmed = bool(sdict.get("suggest_confirmed", False))
            confirmed_qualname = str(sdict.get("confirmed_qualname", ""))
            user_answer = str(sdict.get("user_answer", ""))
            code_context = str(sdict.get("code_context", ""))
            related_context = str(sdict.get("related_context", ""))
            failing_output = str(sdict.get("failing_output", ""))
            baseline_failed: list[str] = list(sdict.get("baseline_failed", []))
            baseline_errors: list[str] = list(sdict.get("baseline_errors", []))
            baseline_ran = bool(sdict.get("baseline_ran", False))
            missing_deps: list[str] = list(sdict.get("missing_deps", []))
            suggest_candidates: list[dict[str, Any]] = list(sdict.get("suggest_candidates", []))
            ev1_chunks_data: list[dict[str, Any]] = list(sdict.get("ev1_chunks", []))
            last_proposal_dict: dict[str, Any] | None = sdict.get("last_proposal")
            last_patched_file: str | None = sdict.get("last_patched_file")
            last_patched_code: str | None = sdict.get("last_patched_code")
            last_diff: str = str(sdict.get("last_diff", ""))
            last_verify_reason: str = str(sdict.get("last_verify_reason", ""))
            awaiting = sdict.get("awaiting_kind")
            trimmed_notice = str(sdict.get("trimmed_notice", ""))

            # Apply user's reply to the paused action
            if awaiting == "ask":
                ans = user_reply.strip()
                user_answer = (user_answer + "\n" + ans).strip() if user_answer else ans
                st.dialog_feats["ask_gave_new_info"] = float(bool(ans))
                # If the user pasted a traceback, extract exact test features from it
                if ans and ("traceback" in ans.lower() or "assertionerror" in ans.lower() or "error:" in ans.lower()):
                    st.test_feats = test_output_features(ans)
                    failing_output = (failing_output + "\n" + ans).strip()
                steps.append({
                    "step": len(steps) + 1,
                    "action": "ASK",
                    "title": "Developer provided details",
                    "detail": ans[:200] if ans else "No extra detail provided.",
                })
            elif awaiting == "suggest":
                if confirmed_symbol and not reject_suggestion:
                    suggest_confirmed = True
                    confirmed_qualname = confirmed_symbol
                    st.dialog_feats["suggest_confirmed"] = 1.0
                    hits = index.resolve(confirmed_symbol)
                    if hits:
                        sym = hits[0]
                        p = project_root / sym.file
                        if p.is_file():
                            src = p.read_text(encoding="utf-8", errors="replace")
                            code_context = f"FILE: {sym.file}\n```python\n{src[:3500]}\n```"
                    st.retrieval_feats = {
                        **st.retrieval_feats,
                        "evidence_has_symbol": 1.0,
                        "retr_top1": max(st.retrieval_feats.get("retr_top1", 0.0), 0.75),
                    }
                    steps.append({
                        "step": len(steps) + 1,
                        "action": "SUGGEST",
                        "title": "Confirmed target symbol",
                        "detail": f"Using `{confirmed_symbol}` as the target.",
                    })
                else:
                    suggest_confirmed = False
                    st.dialog_feats["suggest_confirmed"] = 0.0
                    steps.append({
                        "step": len(steps) + 1,
                        "action": "SUGGEST",
                        "title": "Suggestions rejected",
                        "detail": "Continuing without assuming any suggested symbol.",
                    })
            elif awaiting == "test_permission":
                if permission_response:
                    test_permission = permission_response
                steps.append({
                    "step": len(steps) + 1,
                    "action": "RUN_TEST",
                    "title": "Test permission updated",
                    "detail": "Allowed sandbox tests for this project." if test_permission == "allow" else "Skipped running tests; valid patches will be marked Not verified.",
                })
        else:
            # Fresh step-0 computation — EXACTLY matching outcomes.py:extract_index_signals_for_case
            qa = analyse(bug_report)
            resolved = {ref: index.resolve(ref) for ref in qa.symbols}
            n_sym = len(qa.symbols)
            resolved_share = sum(bool(h) for h in resolved.values()) / n_sym if n_sym else 0.0
            ambig = any(len({s.file for s in h}) > 1 for h in resolved.values())
            files_exist = all(
                index.has_file(f) or any(x.path.endswith("/" + f) for x in index.files)
                for f in qa.files
            ) if qa.files else False

            near_score = 0.0
            suggest_found = False
            suggest_candidates = []
            for ref, hits in resolved.items():
                if not hits:
                    sug = dym.lookup(ref, bug_report)
                    if sug.candidates and sug.candidates[0].combined_score > near_score:
                        near_score = sug.candidates[0].combined_score
                        suggest_found = True
                        suggest_candidates = [c.to_json() for c in sug.candidates[:3]]
            if n_sym == 0:
                sug = dym.lookup("", bug_report)
                if sug.candidates:
                    near_score = sug.candidates[0].combined_score
                    suggest_found = True
                    suggest_candidates = [c.to_json() for c in sug.candidates[:3]]

            report_feats = report_features_from_text(
                bug_report, qa.symbols, qa.files, resolved_share, ambig, near_score, files_exist
            )
            st = BugFixState(
                report_feats=report_feats,
                dialog_feats={"suggest_found_match": float(suggest_found)},
                risk_lambda=lam,
                mode_is_bugfix=True,
            )
            steps = []
            suggest_confirmed = False
            confirmed_qualname = ""
            user_answer = history_context.strip()
            code_context = ""
            related_context = ""
            failing_output = bug_report if ("traceback" in bug_report.lower() or "assertionerror" in bug_report.lower()) else ""
            baseline_failed = []
            baseline_errors = []
            baseline_ran = False
            missing_deps = []
            ev1_chunks_data = []
            last_proposal_dict = None
            last_patched_file = None
            last_patched_code = None
            last_diff = ""
            last_verify_reason = ""
            trimmed_notice = ""

        def _serialize_state(awaiting_kind: str | None) -> dict[str, Any]:
            return {
                "bug_report": bug_report,
                "steps": steps,
                "report_feats": st.report_feats,
                "retrieval_feats": st.retrieval_feats,
                "test_feats": st.test_feats,
                "dialog_feats": st.dialog_feats,
                "verify_feats": st.verify_feats,
                "did_search": st.did_search,
                "did_inspect": st.did_inspect,
                "did_run_test": st.did_run_test,
                "did_ask": st.did_ask,
                "did_suggest": st.did_suggest,
                "did_verify_fix": st.did_verify_fix,
                "step": st.step,
                "tokens": st.tokens,
                "suggest_confirmed": suggest_confirmed,
                "confirmed_qualname": confirmed_qualname,
                "user_answer": user_answer,
                "code_context": code_context,
                "related_context": related_context,
                "failing_output": failing_output,
                "baseline_failed": baseline_failed,
                "baseline_errors": baseline_errors,
                "baseline_ran": baseline_ran,
                "missing_deps": missing_deps,
                "suggest_candidates": suggest_candidates,
                "ev1_chunks": ev1_chunks_data,
                "last_proposal": last_proposal_dict,
                "last_patched_file": last_patched_file,
                "last_patched_code": last_patched_code,
                "last_diff": last_diff,
                "last_verify_reason": last_verify_reason,
                "awaiting_kind": awaiting_kind,
                "trimmed_notice": trimmed_notice,
            }

        def _add_step(action: str, title: str, detail: str, evidence_summary: dict[str, Any] | None = None) -> None:
            s = {
                "step": len(steps) + 1,
                "action": action,
                "title": title,
                "detail": detail,
                "evidence_summary": evidence_summary or {},
                "timestamp": time.time(),
            }
            steps.append(s)
            emit("step", s)

        qa = analyse(bug_report)
        ev1_cache = None

        # Main controller loop (bounded by max_steps)
        while True:
            if stop_event is not None and stop_event.is_set():
                return {"status": "stopped", "steps": steps, "content": "Generation stopped.", "route": "bugfix", "trimmed_notice": trimmed_notice}

            obs = to_bugfix_vector(st, self.max_steps, self.lmin, self.lmax)
            can_run_test = has_tests and test_permission != "deny" and not missing_deps
            mask = self._valid_mask(st, suggest_confirmed, can_run_test)
            action = ABSTAIN if st.step >= self.max_steps + 2 else self._select_action(obs, mask, lam, st)

            # -------- SEARCH --------
            if action == SEARCH:
                emit("status", {"label": "Searching your project for relevant code…"})
                ev1 = retriever.search(bug_report, k=4, qa=qa)
                ev1_cache = ev1
                st.retrieval_feats = _build_retrieval_feats(ev1, qa.symbols, index, n_methods)
                st.did_search = True
                st.did_verify_fix = False
                st.step += 1
                ev1_chunks_data = [
                    {"file": e.chunk.file, "symbol": e.chunk.symbol, "text": e.chunk.text, "start_line": e.chunk.start_line}
                    for e in ev1
                ]
                code_context = "\n\n".join(
                    f"FILE: {e.chunk.file}\n```python\n{e.chunk.text}\n```" for e in ev1[:3]
                )
                top1 = round(st.retrieval_feats.get("retr_top1", 0.0), 2)
                _add_step("SEARCH", "Searched project code", f"Found {len(ev1)} relevant chunk(s) (top score {top1}).", {"chunks": len(ev1), "retr_top1": top1})
                continue

            # -------- INSPECT --------
            if action == INSPECT:
                emit("status", {"label": "Reading related functions and context…"})
                if ev1_cache is None:
                    ev1_cache = retriever.search(bug_report, k=4, qa=qa)
                ev2 = inspect_expand(ev1_cache, index)
                st.retrieval_feats = _build_retrieval_feats(ev2, qa.symbols, index, n_methods)
                st.did_inspect = True
                st.did_verify_fix = False
                st.step += 1
                related_context = "\n\n".join(
                    f"FILE: {e.chunk.file}\n```python\n{e.chunk.text}\n```" for e in ev2[:4]
                )
                _add_step("INSPECT", "Inspected surrounding code", f"Expanded context to {len(ev2)} chunk(s).", {"chunks": len(ev2)})
                continue

            # -------- RUN_TEST --------
            if action == RUN_TEST:
                if test_permission == "ask":
                    # Pause ONCE per project with explicit sandbox warning
                    return {
                        "status": "waiting_user",
                        "route": "bugfix",
                        "content": TEST_PERMISSION_MESSAGE,
                        "prompt": {
                            "kind": "test_permission",
                            "message": TEST_PERMISSION_MESSAGE,
                        },
                        "steps": steps,
                        "state": _serialize_state("test_permission"),
                        "trimmed_notice": trimmed_notice,
                    }
                emit("status", {"label": "Running tests in sandbox…"})
                res = run_project_pytest_sandbox(project_root)
                st.did_run_test = True
                st.did_verify_fix = False
                st.step += 1
                baseline_ran = res.ok and not res.missing_deps and not res.timed_out
                if res.missing_deps:
                    missing_deps = res.missing_deps
                    _add_step(
                        "RUN_TEST",
                        "Tests could not run (missing dependencies)",
                        f"Missing package(s): {', '.join(missing_deps)}.",
                        {"missing_deps": missing_deps},
                    )
                elif res.timed_out:
                    _add_step("RUN_TEST", "Test run timed out", "Sandbox test run exceeded timeout limit.")
                else:
                    baseline_failed = list(res.failed)
                    baseline_errors = list(res.errors)
                    if res.failed or res.errors:
                        failing_output = res.output
                        st.test_feats = test_output_features(res.output)
                        _add_step(
                            "RUN_TEST",
                            "Ran tests in sandbox",
                            f"{len(res.failed)} failed, {len(res.errors)} error(s), {len(res.passed)} passed.",
                            {"failed": len(res.failed), "errors": len(res.errors), "passed": len(res.passed)},
                        )
                    else:
                        st.test_feats = {"test_has_traceback": 0.0, "test_is_assertion": 0.0, "test_is_runtime_err": 0.0}
                        _add_step(
                            "RUN_TEST",
                            "Ran tests in sandbox",
                            f"No failing tests found ({len(res.passed)} passed).",
                            {"failed": 0, "passed": len(res.passed)},
                        )
                continue

            # -------- SUGGEST ("did you mean") --------
            if action == SUGGEST:
                st.did_suggest = True
                st.step += 1
                if suggest_candidates:
                    msg = (
                        "I didn't find an exact match for that name in your project. "
                        "Did you mean one of these? Pick one to continue, or reject them."
                    )
                    _add_step("SUGGEST", "Checking similar names", f"Found {len(suggest_candidates)} candidate(s); waiting for confirmation.")
                    return {
                        "status": "waiting_user",
                        "route": "bugfix",
                        "content": msg,
                        "prompt": {
                            "kind": "suggest",
                            "message": msg,
                            "candidates": suggest_candidates,
                        },
                        "steps": steps,
                        "state": _serialize_state("suggest"),
                        "trimmed_notice": trimmed_notice,
                    }
                _add_step("SUGGEST", "Checked similar names", "No close symbol candidates found above threshold.")
                continue

            # -------- ASK --------
            if action == ASK:
                st.did_ask = True
                st.step += 1
                msg = (
                    "I need a bit more detail before proposing a patch. "
                    "Can you share the failing test name, a traceback, or the exact input and expected output?"
                )
                _add_step("ASK", "Asked for more detail", "Waiting for developer clarification.")
                return {
                    "status": "waiting_user",
                    "route": "bugfix",
                    "content": msg,
                    "prompt": {"kind": "ask", "question": msg},
                    "steps": steps,
                    "state": _serialize_state("ask"),
                    "trimmed_notice": trimmed_notice,
                }

            # -------- VERIFY_FIX (NEVER streams raw bugfix-v2 output!) --------
            if action == VERIFY_FIX:
                emit("status", {"label": "Drafting a fix and verifying it…"})
                msgs = build_bugfix_messages(
                    bug_report=bug_report,
                    code_context=code_context,
                    related_context=related_context,
                    test_output=failing_output,
                    user_answer=user_answer,
                )
                raw_parts: list[str] = []
                prompt_tok = comp_tok = 0
                gen_err = ""
                for chunk in host.stream_generate(
                    msgs, stop_event=stop_event, mode="bugfix"
                ):
                    if chunk.stopped:
                        return {
                            "status": "stopped",
                            "route": "bugfix",
                            "content": "Generation stopped.",
                            "steps": steps,
                            "trimmed_notice": chunk.trimmed_notice or trimmed_notice,
                        }
                    if chunk.error:
                        gen_err = chunk.error
                        break
                    if chunk.text:
                        # BUFFER ONLY — never emit raw tagged output to client!
                        raw_parts.append(chunk.text)
                    if chunk.done:
                        prompt_tok = chunk.prompt_tokens
                        comp_tok = chunk.completion_tokens
                        if chunk.trimmed and chunk.trimmed_notice:
                            trimmed_notice = chunk.trimmed_notice
                            emit("notice", {"text": trimmed_notice})

                st.tokens += prompt_tok + comp_tok
                st.did_verify_fix = True
                st.step += 1

                if gen_err:
                    return {
                        "status": "error",
                        "route": "bugfix",
                        "content": gen_err,
                        "error_text": gen_err,
                        "outcome_badge": "declined",
                        "steps": steps,
                        "trimmed_notice": trimmed_notice,
                    }

                raw_text = "".join(raw_parts)
                prop = parse_fix_proposal(raw_text, prompt_tok, comp_tok, host.backend, "bugfix-v2")
                last_proposal_dict = prop.to_json()

                if prop.status == "insufficient_evidence":
                    st.verify_feats = {
                        "draft_abstained": 1.0,
                        "draft_malformed": 0.0,
                        "patch_applied": 0.0,
                        "verify_pass": 0.0,
                        "verify_fail": 0.0,
                        "verify_inconclusive": 1.0,
                    }
                    last_verify_reason = prop.cause or "The model indicated insufficient evidence to propose a safe fix."
                    _add_step("VERIFY_FIX", "Model declined to guess", last_verify_reason)
                    continue

                if prop.status != "fix" or not prop.format_ok:
                    st.verify_feats = {
                        "draft_abstained": 0.0,
                        "draft_malformed": 1.0,
                        "patch_applied": 0.0,
                        "verify_pass": 0.0,
                        "verify_fail": 0.0,
                        "verify_inconclusive": 1.0,
                    }
                    last_verify_reason = f"Model output failed strict format parsing ({prop.format_error})."
                    _add_step("VERIFY_FIX", "Draft format invalid", last_verify_reason)
                    continue

                # Locate target file cleanly
                rel_file = prop.file.replace("\\", "/")
                target_path = (project_root / rel_file).resolve()
                if not target_path.is_file() or project_root.resolve() not in target_path.parents:
                    # Fallback match by basename inside project
                    hits = index.resolve(prop.function)
                    if hits and (project_root / hits[0].file).is_file():
                        rel_file = hits[0].file.replace("\\", "/")
                        target_path = (project_root / rel_file).resolve()

                if not target_path.is_file() or project_root.resolve() not in target_path.parents:
                    st.verify_feats = {
                        "draft_abstained": 0.0,
                        "draft_malformed": 0.0,
                        "patch_applied": 0.0,
                        "verify_pass": 0.0,
                        "verify_fail": 0.0,
                        "verify_inconclusive": 1.0,
                    }
                    last_verify_reason = f"Target file `{prop.file}` could not be matched in this project."
                    _add_step("VERIFY_FIX", "Could not locate target file", last_verify_reason)
                    continue

                orig_text = target_path.read_text(encoding="utf-8", errors="replace")
                applied, patched_text, apply_err = _apply_function_patch(orig_text, prop.function, prop.replacement_code)
                if not applied:
                    st.verify_feats = {
                        "draft_abstained": 0.0,
                        "draft_malformed": 0.0,
                        "patch_applied": 0.0,
                        "verify_pass": 0.0,
                        "verify_fail": 0.0,
                        "verify_inconclusive": 1.0,
                    }
                    last_verify_reason = apply_err
                    _add_step("VERIFY_FIX", "Patch could not be applied", apply_err)
                    continue

                last_patched_file = rel_file
                last_patched_code = patched_text
                last_diff = "".join(
                    difflib.unified_diff(
                        orig_text.splitlines(keepends=True),
                        patched_text.splitlines(keepends=True),
                        fromfile=f"a/{rel_file}",
                        tofile=f"b/{rel_file}",
                    )
                )

                # Strict verification: only mark verify_pass=1 if tests can run AND
                # at least one test FAILED before, PASSED after, and ZERO new failures!
                can_verify_with_tests = has_tests and test_permission == "allow" and not missing_deps
                if can_verify_with_tests and not baseline_ran:
                    base_res = run_project_pytest_sandbox(project_root)
                    if base_res.missing_deps:
                        missing_deps = base_res.missing_deps
                    elif base_res.ok and not base_res.timed_out:
                        baseline_ran = True
                        baseline_failed = list(base_res.failed)
                        baseline_errors = list(base_res.errors)

                if can_verify_with_tests and baseline_ran:
                    emit("status", {"label": "Testing patch in sandbox…"})
                    after = run_project_pytest_sandbox(
                        project_root, patch_file=rel_file, patch_text=patched_text
                    )
                    if after.missing_deps:
                        missing_deps = after.missing_deps
                        st.verify_feats = {
                            "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                            "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                        }
                        last_verify_reason = f"Missing dependencies prevented verification: {', '.join(missing_deps)}."
                        _add_step("VERIFY_FIX", "Verification skipped (missing deps)", last_verify_reason)
                    elif not after.ok or after.timed_out:
                        st.verify_feats = {
                            "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                            "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                        }
                        last_verify_reason = "Post-patch test run timed out or failed to execute."
                        _add_step("VERIFY_FIX", "Verification inconclusive", last_verify_reason)
                    else:
                        before_bad = set(baseline_failed) | set(baseline_errors)
                        after_bad = set(after.failed) | set(after.errors)
                        new_bad = after_bad - before_bad
                        fixed_tests = before_bad - after_bad

                        if before_bad and not after_bad:
                            # STRICT VERIFIED: failed before, passed after, zero new failures!
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 1.0, "verify_fail": 0.0, "verify_inconclusive": 0.0,
                            }
                            last_verify_reason = (
                                f"Fixed {len(fixed_tests)} previously failing test(s) with zero new failures "
                                f"({len(after.passed)} passed)."
                            )
                            _add_step("VERIFY_FIX", "Patch verified by tests", last_verify_reason, {"fixed_tests": sorted(fixed_tests)})
                        elif after_bad:
                            # Tests ran and patch FAILED tests or caused regression -> DECLINE!
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 0.0, "verify_fail": 1.0, "verify_inconclusive": 0.0,
                            }
                            if new_bad:
                                last_verify_reason = f"Patch introduced new test failure(s): {', '.join(sorted(new_bad)[:3])}."
                            else:
                                last_verify_reason = f"Patch did not fix failing test(s): {', '.join(sorted(after_bad)[:3])}."
                            _add_step("VERIFY_FIX", "Patch failed tests", last_verify_reason, {"failed": sorted(after_bad)[:5]})
                        else:
                            # No test failed before AND none failed after -> NOT VERIFIED!
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                            }
                            last_verify_reason = (
                                "All existing tests already passed before the patch, so no failing test could verify this fix. "
                                "Paste a failing test or traceback to verify it."
                            )
                            _add_step("VERIFY_FIX", "Patch not verified (no failing test)", last_verify_reason)
                else:
                    # Cannot run tests: no tests, permission denied, or missing dependencies -> NOT VERIFIED
                    st.verify_feats = {
                        "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                        "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                    }
                    if not has_tests:
                        last_verify_reason = "This project has no tests. Patch checked for syntax only — paste a failing test or traceback to verify."
                    elif test_permission == "deny":
                        last_verify_reason = "Test execution is turned off for this project. Enable it in Settings or Projects to verify fixes."
                    elif missing_deps:
                        last_verify_reason = f"Missing dependencies prevented running tests: {', '.join(missing_deps)}."
                    else:
                        last_verify_reason = "Tests could not be executed to verify this patch."
                    _add_step("VERIFY_FIX", "Patch syntax-checked (Not verified)", last_verify_reason)
                continue

            # -------- ANSWER_FIX --------
            if action == ANSWER_FIX:
                if not st.did_verify_fix:
                    # Never emit an unverified answer without first drafting it via VERIFY_FIX
                    if not mask[VERIFY_FIX]:
                        action = ABSTAIN
                    else:
                        continue
                if st.verify_feats.get("draft_abstained") or st.verify_feats.get("draft_malformed") or not st.verify_feats.get("patch_applied"):
                    action = ABSTAIN
                elif st.verify_feats.get("verify_fail"):
                    # Strict policy: if tests can run and patch fails them, DECLINE!
                    action = ABSTAIN
                else:
                    is_verified = st.verify_feats.get("verify_pass", 0.0) >= 0.5
                    badge = "verified" if is_verified else "not_verified"
                    cause = (last_proposal_dict or {}).get("cause", "Applied candidate patch.")
                    fn = (last_proposal_dict or {}).get("function", "")
                    loc = f"`{fn}` in `{last_patched_file}`" if fn else f"`{last_patched_file}`"
                    warning = "" if is_verified else last_verify_reason
                    content = (
                        f"{cause}\n\n"
                        f"**Location:** {loc}\n\n"
                        + (f"{last_verify_reason}" if is_verified else f"**Warning — Not verified:** {last_verify_reason}")
                    )
                    _add_step(
                        "ANSWER_FIX",
                        "Proposed verified fix" if is_verified else "Proposed unverified fix",
                        last_verify_reason,
                    )
                    return {
                        "status": "answered",
                        "route": "bugfix",
                        "content": content,
                        "outcome_badge": badge,
                        "warning_text": warning,
                        "diff_text": last_diff,
                        "patched_file_path": last_patched_file,
                        "patched_file_code": last_patched_code,
                        "steps": steps,
                        "tokens_in": st.tokens,
                        "tokens_out": 0,
                        "trimmed_notice": trimmed_notice,
                    }

            # -------- ABSTAIN (Couldn't fix) --------
            if action == ABSTAIN:
                reason = last_verify_reason or (
                    "There isn't enough verified evidence to propose a safe patch right now. "
                    "Try pasting a failing test or traceback, or narrowing the file and function name."
                )
                _add_step("ABSTAIN", "Declined to propose a patch", reason)
                return {
                    "status": "abstained",
                    "route": "bugfix",
                    "content": f"I couldn't propose a safe fix for this.\n\n{reason}",
                    "outcome_badge": "declined",
                    "warning_text": "",
                    "steps": steps,
                    "tokens_in": st.tokens,
                    "tokens_out": 0,
                    "trimmed_notice": trimmed_notice,
                }
