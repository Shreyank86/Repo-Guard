"""Live replacement for recorded BugFixOutcomeTable rows.

Controller parity:
* Runs the exact same 8-action controller loop, exact 36-feature ``BugFixState`` vector
  (via ``to_bugfix_vector``), exact ``analyse`` / ``report_features_from_text`` /
  ``_build_retrieval_feats`` / ``test_output_features`` / ``DidYouMeanEngine`` functions,
  and ``with_verify_safety_gate(..., strict_min_lambda=0.0)`` at EVERY strictness level.

Live model-context improvements (do NOT affect recorded benchmark data, ``bugfix-v2``,
the DQN checkpoint, or controller feature computation):
1. Always expand chunk fragments (``#part1``, ``#part2``) to full function source.
2. Recognise bare ``name()`` references, rank source above tests/docs/markdown, and trace
   failing tests to the source functions they call.
3. Put ONLY non-primary neighbour chunks in ``Related code:``, with callees first.
4. Structured prompt trimming (``llm/host.py``) keeps bug report & target function whole.
5. Never leak earlier unrelated chat messages into ``Developer clarification:``.
6. Use ``bugfix-live-edit-v1`` exact SEARCH/REPLACE blocks (each SEARCH must match once).
7. One repair attempt on test failure with rejected diff + new failure output.
8. Keep rejected CAUSE & diff in step evidence on ``Couldn't fix``; optional prompt debug dump.
9. Partial fix with 0 new failures while unrelated tests still fail -> ``Not verified`` with counts.
"""

from __future__ import annotations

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

from repoguard_v2.analysis import QuestionAnalysis, analyse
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
from repoguard_v2.bugfix.live_edit import (
    LIVE_EDIT_PROMPT_VERSION,
    apply_search_replace_blocks,
    build_live_edit_messages,
    parse_live_edit_proposal,
)
from repoguard_v2.bugfix.live_sbfl import (
    DEFAULT_SBFL_FORMULA,
    SBFLRunResult,
    SuspectFunction,
    rank_suspects,
    run_project_pytest_sbfl_sandbox,
)
from repoguard_v2.bugfix.outcomes import _build_retrieval_feats
from repoguard_v2.bugfix.sandbox import (
    IGNORE_NAMES,
    NETWORK_BLOCK_SITECUSTOMIZE,
    PYTEST_PROBE_PLUGIN,
)
from repoguard_v2.bugfix.service import resolve_risk
from repoguard_v2.chat.router import extract_live_symbols
from repoguard_v2.config import load_config
from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.indexing.chunker import full_symbol_source
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.llm.host import ModelHost, estimate_tokens
from repoguard_v2.retrieval.hybrid import HybridRetriever, base_id, inspect_expand
from repoguard_v2.types import Chunk, Evidence

EmitFn = Callable[[str, dict[str, Any]], None]

TEST_PERMISSION_MESSAGE = (
    "Running tests will **execute project code** on your computer using `pytest`. "
    "RepoGuard runs tests on a temporary copy with a stripped environment, blocked "
    "outbound network sockets, and a timeout, **but this sandbox is not full isolation** "
    "(it is not a VM or container, and on Windows OS memory limits via `RLIMIT_AS` are unavailable).\n\n"
    "Only allow this for projects you trust."
)

_MISSING_DEP_RE = re.compile(r"(?:ModuleNotFoundError|ImportError):\s*No module named ['\"]([^'\"]+)['\"]")
_DOC_EXTS = {".md", ".rst", ".txt", ".adoc"}


def _extract_missing_deps(output: str) -> list[str]:
    return sorted(set(_MISSING_DEP_RE.findall(output or "")))


def _is_test_path(path: str) -> bool:
    norm = path.replace("\\", "/").lower()
    parts = norm.split("/")
    name = parts[-1]
    return (
        any(p in ("tests", "test", "testing") for p in parts[:-1])
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _source_tier(path: str) -> int:
    """Rank project source (0) > tests (1) > docs/markdown/config (2)."""
    norm = path.replace("\\", "/").lower()
    ext = Path(norm).suffix
    parts = norm.split("/")
    if ext in _DOC_EXTS or any(p in ("docs", "doc") for p in parts[:-1]):
        return 2
    if ext not in (".py", ".pyi"):
        return 2
    if _is_test_path(norm):
        return 1
    return 0


def expand_chunk_to_full_symbol(
    chunk: Chunk,
    index: RepoIndex,
    project_root: Path,
) -> tuple[str, int, int, bool]:
    """Replace a chunk (including ``#part1``/``#part2`` fragments) with complete function source.

    Returns ``(text, start_line, end_line, expanded)``.
    """
    if chunk.symbol and chunk.kind in ("function", "method"):
        hits = [
            s for s in index.resolve(chunk.symbol)
            if s.file.replace("\\", "/") == chunk.file.replace("\\", "/")
        ]
        if hits:
            sym = hits[0]
            fpath = (project_root / sym.file).resolve()
            if fpath.is_file() and project_root.resolve() in fpath.parents:
                full_src = fpath.read_text(encoding="utf-8", errors="replace")
                fn_text = full_symbol_source(full_src, sym)
                if fn_text:
                    was_fragment = "#part" in chunk.chunk_id or sym.start_line < chunk.start_line or sym.end_line > chunk.end_line
                    return fn_text, sym.start_line, sym.end_line, was_fragment
    return chunk.text, chunk.start_line, chunk.end_line, False


def _format_full_chunk(
    chunk: Chunk,
    index: RepoIndex,
    project_root: Path,
    *,
    max_single_chars: int | None = None,
) -> tuple[str, str, bool]:
    """Format a chunk with complete function source. Never slices inside a function!

    Returns ``(block_text, warning_notice, over_budget)``.
    """
    text, start, end, _ = expand_chunk_to_full_symbol(chunk, index, project_root)
    rel = chunk.file.replace("\\", "/")
    header = f"# File: {rel} (lines {start}-{end}, symbol: {chunk.symbol or '<module>'})\n"
    lang = "python" if rel.endswith((".py", ".pyi")) else ""
    block = f"{header}```{lang}\n{text}\n```"
    if max_single_chars is not None and len(block) > max_single_chars:
        warn = (
            f"Complete function `{chunk.symbol or rel}` ({end - start + 1} lines, ~{estimate_tokens(block)} tokens) "
            "exceeds the preferred context chunk budget and was omitted rather than sending a partial fragment."
        )
        return "", warn, True
    return block, "", False


def _chunk_for_symbol(qualname: str, index: RepoIndex) -> Chunk | None:
    """Prefer the canonical non-fragment chunk for a symbol, falling back to first part."""
    non_part = [c for c in index.chunks if c.symbol == qualname and "#part" not in c.chunk_id]
    if non_part:
        return non_part[0]
    any_part = [c for c in index.chunks if c.symbol == qualname]
    return any_part[0] if any_part else None


def live_retrieve_primary(
    bug_report: str,
    index: RepoIndex,
    retriever: HybridRetriever,
    *,
    k: int = 4,
) -> list[Evidence]:
    """Source-first live retrieval recognising bare ``name()`` references.

    Used ONLY to pick what the model is shown — never alters controller retrieval features.
    """
    qa_base = analyse(bug_report)
    live_syms = extract_live_symbols(bug_report)
    qa_live = QuestionAnalysis(
        symbols=live_syms,
        files=qa_base.files,
        intent=qa_base.intent,
        runtime_cue=qa_base.runtime_cue,
        mentions_tests=qa_base.mentions_tests,
    )

    pool: list[Evidence] = []
    seen_sym_key: set[tuple[str, str]] = set()

    def _add(ev: Evidence) -> None:
        key = (ev.chunk.file.replace("\\", "/"), ev.chunk.symbol or base_id(ev.chunk.chunk_id))
        if key in seen_sym_key:
            return
        seen_sym_key.add(key)
        pool.append(ev)

    # 1. Direct symbol resolution for live symbols (incl. bare `email()`, `domain()`)
    for ref in live_syms:
        for sym in index.resolve(ref):
            if _source_tier(sym.file) == 0:
                c = _chunk_for_symbol(sym.qualname, index)
                if c is not None:
                    _add(Evidence(evidence_id=f"S{len(pool) + 1}", chunk=c, score=1.0, method_scores={"live_symbol": 1.0}))

    # 2. Direct file hits when user names a source file
    for fref in qa_base.files:
        norm = fref.replace("\\", "/")
        for c in index.chunks:
            cf = c.file.replace("\\", "/")
            if (cf == norm or cf.endswith("/" + norm)) and c.symbol and _source_tier(cf) == 0:
                _add(Evidence(evidence_id=f"F{len(pool) + 1}", chunk=c, score=0.95, method_scores={"live_file": 1.0}))

    # 3. Hybrid retrieval wider pool (source ranked above tests and docs/markdown)
    for ev in retriever.search(bug_report, k=max(16, k * 4), qa=qa_live):
        _add(ev)

    # Stable sort: tier (source=0 < tests=1 < docs=2), preserving original score order within tier
    ranked = sorted(
        enumerate(pool),
        key=lambda item: (_source_tier(item[1].chunk.file), -item[1].score, item[0]),
    )
    return [ev for _, ev in ranked[:k]]


def trace_failing_test_sources(failing_nodeids: list[str], index: RepoIndex, *, max_funcs: int = 4) -> list[Chunk]:
    """Use failing pytest nodeids to find the project source functions they call."""
    out: list[Chunk] = []
    seen: set[str] = set()
    for nodeid in failing_nodeids:
        # Strip parametrize suffix `[...]`
        clean = nodeid.split("[", 1)[0].replace("\\", "/")
        if "::" not in clean:
            continue
        file_part, func_part = clean.split("::", 1)
        func_name = func_part.split("::")[-1]
        matched_syms = [
            s for s in index.symbols
            if s.file.replace("\\", "/").endswith(file_part) and s.name == func_name
        ]
        for tsym in matched_syms:
            for edge in index.callees_of(tsym.qualname):
                if not edge.callee or edge.callee in seen:
                    continue
                targets = [s for s in index.resolve(edge.callee) if _source_tier(s.file) == 0]
                if not targets:
                    continue
                c = _chunk_for_symbol(edge.callee, index)
                if c is not None and c.symbol:
                    seen.add(c.symbol)
                    out.append(c)
                    if len(out) >= max_funcs:
                        return out
    return out


def build_related_callees_first(
    primary_chunks: list[Chunk],
    index: RepoIndex,
    *,
    extra_chunks: list[Chunk] | None = None,
    max_related: int = 4,
) -> list[Chunk]:
    """Return ONLY non-primary neighbour chunks, with callees FIRST (matching training)."""
    primary_keys = {
        (c.file.replace("\\", "/"), c.symbol or base_id(c.chunk_id))
        for c in primary_chunks
    }
    ordered_quals: list[str] = []
    callees: list[str] = []
    parents: list[str] = []
    callers: list[str] = []

    for c in primary_chunks:
        if not c.symbol:
            continue
        for edge in index.callees_of(c.symbol):
            if edge.callee:
                callees.append(edge.callee)
        for s in index.resolve(c.symbol):
            if s.parent:
                parents.append(s.parent)
        for edge in index.callers_of(c.symbol):
            callers.append(edge.caller)

    ordered_quals = list(dict.fromkeys([*callees, *parents, *callers]))

    out: list[Chunk] = []
    seen_keys = set(primary_keys)

    def _push(c: Chunk | None) -> None:
        if c is None or _source_tier(c.file) != 0:
            return
        key = (c.file.replace("\\", "/"), c.symbol or base_id(c.chunk_id))
        if key in seen_keys:
            return
        seen_keys.add(key)
        out.append(c)

    for q in ordered_quals:
        _push(_chunk_for_symbol(q, index))
        if len(out) >= max_related:
            return out

    if extra_chunks:
        for ec in extra_chunks:
            _push(ec)
            if len(out) >= max_related:
                return out

    return out


def assemble_live_contexts(
    *,
    primary_chunks: list[Chunk],
    failing_nodeids: list[str],
    index: RepoIndex,
    project_root: Path,
    ev2_extra: list[Chunk] | None = None,
    max_single_chunk_chars: int = 8000,
) -> tuple[str, str, list[str], list[str], list[str]]:
    """Build complete-function ``code_context`` and callee-first ``related_context``.

    Returns ``(code_context, related_context, primary_labels, related_labels, warnings)``.
    """
    # Merge failing-test source callees into primary list (keeping unique source functions)
    merged_primary: list[Chunk] = []
    seen_p: set[tuple[str, str]] = set()
    for c in [*primary_chunks, *trace_failing_test_sources(failing_nodeids, index)]:
        key = (c.file.replace("\\", "/"), c.symbol or base_id(c.chunk_id))
        if key in seen_p:
            continue
        seen_p.add(key)
        merged_primary.append(c)

    # Re-sort so source files always appear before tests/docs
    merged_primary.sort(key=lambda c: _source_tier(c.file))
    merged_primary = merged_primary[:4]

    related_chunks = build_related_callees_first(
        merged_primary,
        index,
        extra_chunks=ev2_extra,
        max_related=4,
    )

    warnings: list[str] = []
    primary_blocks: list[str] = []
    primary_labels: list[str] = []
    for c in merged_primary:
        blk, warn, over = _format_full_chunk(c, index, project_root, max_single_chars=max_single_chunk_chars)
        if warn:
            warnings.append(warn)
        if not over and blk:
            primary_blocks.append(blk)
            primary_labels.append(f"{c.file.replace(chr(92), '/')}::{c.symbol or base_id(c.chunk_id)}")

    related_blocks: list[str] = []
    related_labels: list[str] = []
    for c in related_chunks:
        blk, warn, over = _format_full_chunk(c, index, project_root, max_single_chars=max_single_chunk_chars)
        if warn:
            warnings.append(warn)
        if not over and blk:
            related_blocks.append(blk)
            related_labels.append(f"{c.file.replace(chr(92), '/')}::{c.symbol or base_id(c.chunk_id)}")

    return (
        "\n\n".join(primary_blocks),
        "\n\n".join(related_blocks),
        primary_labels,
        related_labels,
        warnings,
    )


def _save_debug_call(
    debug_dir: Path | None,
    *,
    attempt: int,
    messages: list[dict[str, str]],
    raw_output: str,
    parsed_status: str,
    parsed_cause: str,
    error: str = "",
) -> None:
    if debug_dir is None:
        return
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        ms = int((time.time() % 1) * 1000)
        path = debug_dir / f"{ts}_{ms:03d}_attempt{attempt}.json"
        path.write_text(
            json.dumps(
                {
                    "timestamp": time.time(),
                    "prompt_version": LIVE_EDIT_PROMPT_VERSION,
                    "attempt": attempt,
                    "messages": messages,
                    "raw_output": raw_output,
                    "parsed_status": parsed_status,
                    "parsed_cause": parsed_cause,
                    "error": error,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass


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
    patched_files: dict[str, str] | None = None,
    patch_file: str | None = None,
    patch_text: str | None = None,
    timeout_s: int = 45,
) -> SandboxRunResult:
    """Copy project into temp dir, apply patched files, and run pytest in sandbox."""
    tmp = Path(tempfile.mkdtemp(prefix="rg_live_sb_"))
    try:
        repo_copy = tmp / "repo"
        shutil.copytree(
            project_root,
            repo_copy,
            ignore=shutil.ignore_patterns(*IGNORE_NAMES),
        )
        files_to_write: dict[str, str] = {}
        if patched_files:
            files_to_write.update(patched_files)
        elif patch_file and patch_text is not None:
            files_to_write[patch_file] = patch_text

        for rel, content in files_to_write.items():
            dest = (repo_copy / rel.replace("\\", "/")).resolve()
            if repo_copy.resolve() in dest.parents:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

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
            "HOME": str(tmp),
            "USERPROFILE": str(tmp),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join([str(helper), str(repo_copy), str(repo_copy / "src")]),
            "_RG_REPORT_JSON": str(report_json),
        }
        cmd = [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "rg_probe_plugin", "--tb=short", "-q", "--no-header"]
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


def _chunk_to_dict(c: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": c.chunk_id,
        "file": c.file,
        "symbol": c.symbol,
        "start_line": c.start_line,
        "end_line": c.end_line,
    }


def _restore_chunks(data: list[dict[str, Any]], index: RepoIndex) -> list[Chunk]:
    out: list[Chunk] = []
    for d in data:
        cid = d.get("chunk_id")
        if cid and index.chunk(cid) is not None:
            out.append(index.chunk(cid))  # type: ignore[arg-type]
        elif d.get("symbol"):
            c = _chunk_for_symbol(str(d["symbol"]), index)
            if c is not None:
                out.append(c)
    return out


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

    def _run_sbfl_first(
        self,
        *,
        bug_report: str,
        project_root: Path,
        index: RepoIndex,
        host: ModelHost,
        formula: str,
        size_tiebreak: bool,
        max_suspects: int,
        debug_dir: Path | None,
        stop_event: threading.Event | None,
        emit: EmitFn,
    ) -> dict[str, Any] | None:
        """Run tests first with SBFL tracing; try up to ``max_suspects`` complete functions (1 retry each).

        Returns a final response dict when failing tests are found and localized;
        returns ``None`` to fall through to the unchanged DQN flow when tests all pass,
        time out, or have missing dependencies.
        """
        emit("status", {"label": "Running tests and tracing executed functions…"})
        sbfl: SBFLRunResult = run_project_pytest_sbfl_sandbox(project_root)
        if not sbfl.ok or sbfl.timed_out or sbfl.missing_deps:
            return None
        before_bad = set(sbfl.failed) | set(sbfl.errors)
        if not before_bad:
            return None

        steps: list[dict[str, Any]] = []

        def _add(action: str, title: str, detail: str, ev: dict[str, Any] | None = None) -> None:
            s = {
                "step": len(steps) + 1,
                "action": action,
                "title": title,
                "detail": detail,
                "evidence_summary": ev or {},
                "timestamp": time.time(),
            }
            steps.append(s)
            emit("step", s)

        _add(
            "RUN_TEST",
            "Ran tests and traced coverage",
            f"{len(sbfl.failed)} failed, {len(sbfl.errors)} error(s), {len(sbfl.passed)} passed.",
            {"failed": len(sbfl.failed), "errors": len(sbfl.errors), "passed": len(sbfl.passed)},
        )

        suspects: list[SuspectFunction] = rank_suspects(
            sbfl,
            index,
            formula=formula,
            max_suspects=max_suspects,
            size_tiebreak=size_tiebreak,
            bug_report=bug_report,
        )
        if not suspects:
            return None

        _add(
            "SBFL",
            f"Ranked {len(suspects)} suspect function(s) ({formula})",
            ", ".join(f"{s.qualname.split('.')[-1]} ({s.ef}F/{s.ep}P, {s.score:.2f})" for s in suspects),
            {"formula": formula, "suspects": [s.to_json() for s in suspects]},
        )

        total_tokens = 0
        trimmed_notice = ""
        last_rejected_diff = ""
        last_rejected_cause = ""
        last_rejected_file = ""
        last_reason = ""
        best_partial: dict[str, Any] | None = None
        best_partial_fixed = 0

        for rank_idx, suspect in enumerate(suspects, start=1):
            if stop_event is not None and stop_event.is_set():
                return {
                    "status": "stopped",
                    "route": "bugfix",
                    "content": "Generation stopped.",
                    "steps": steps,
                    "trimmed_notice": trimmed_notice,
                }

            target_chunk = _chunk_for_symbol(suspect.qualname, index)
            if target_chunk is None:
                continue

            # Expand ONLY complete function source for this suspect (+ non-primary callees first)
            code_ctx, related_ctx, primary_labels, related_labels, ctx_warnings = assemble_live_contexts(
                primary_chunks=[target_chunk],
                failing_nodeids=[],  # Keep this suspect as the sole primary target block
                index=index,
                project_root=project_root,
            )
            for w in ctx_warnings:
                emit("notice", {"text": w})
                trimmed_notice = (trimmed_notice + "\n" + w).strip() if trimmed_notice else w
            if not code_ctx.strip():
                _add(
                    "VERIFY_FIX",
                    f"Suspect {rank_idx}/{len(suspects)} skipped (exceeds chunk budget)",
                    suspect.qualname,
                    {"suspect": suspect.to_json()},
                )
                continue

            cov_header = (
                f"# Coverage: executed by {suspect.ef}/{suspect.total_failed} failing test(s) "
                f"and {suspect.ep}/{suspect.total_passed} passing test(s) (SBFL={suspect.score:.3f})\n"
            )
            code_ctx = cov_header + code_ctx
            previous_attempt_text = ""

            for attempt in (1, 2):
                emit(
                    "status",
                    {
                        "label": (
                            f"Trying suspect {rank_idx}/{len(suspects)}: {suspect.qualname.split('.')[-1]}…"
                            if attempt == 1
                            else f"Retrying suspect {rank_idx}/{len(suspects)}: {suspect.qualname.split('.')[-1]}…"
                        )
                    },
                )
                msgs = build_live_edit_messages(
                    bug_report=bug_report,
                    code_context=code_ctx,
                    related_context=related_ctx,
                    test_output=sbfl.output,
                    user_answer="",
                    previous_attempt=previous_attempt_text,
                )
                raw_parts: list[str] = []
                pt = ct = 0
                gen_err = ""
                stopped = False
                for chunk in host.stream_generate(msgs, stop_event=stop_event, mode="bugfix"):
                    if chunk.stopped:
                        stopped = True
                        break
                    if chunk.error:
                        gen_err = chunk.error
                        break
                    if chunk.text:
                        raw_parts.append(chunk.text)
                    if chunk.done:
                        pt = chunk.prompt_tokens
                        ct = chunk.completion_tokens
                        if chunk.trimmed and chunk.trimmed_notice:
                            trimmed_notice = chunk.trimmed_notice
                            emit("notice", {"text": trimmed_notice})

                total_tokens += pt + ct
                if stopped:
                    return {
                        "status": "stopped",
                        "route": "bugfix",
                        "content": "Generation stopped.",
                        "steps": steps,
                        "trimmed_notice": trimmed_notice,
                    }
                if gen_err:
                    _save_debug_call(
                        debug_dir,
                        attempt=attempt,
                        messages=msgs,
                        raw_output="".join(raw_parts),
                        parsed_status="error",
                        parsed_cause="",
                        error=gen_err,
                    )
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
                prop = parse_live_edit_proposal(raw_text, pt, ct, host.backend)
                _save_debug_call(
                    debug_dir,
                    attempt=(rank_idx * 10 + attempt),
                    messages=msgs,
                    raw_output=raw_text,
                    parsed_status=prop.status,
                    parsed_cause=prop.cause,
                    error=prop.format_error,
                )

                if prop.status == "insufficient_evidence":
                    last_reason = prop.cause or f"Model declined on `{suspect.qualname}`."
                    _add(
                        "VERIFY_FIX",
                        f"Suspect {rank_idx}/{len(suspects)} ({suspect.qualname.split('.')[-1]}): declined",
                        last_reason,
                        {"suspect": suspect.to_json(), "attempt": attempt, "primary": primary_labels, "related": related_labels},
                    )
                    break  # Move to next suspect

                if prop.status != "fix" or not prop.format_ok:
                    last_reason = f"Edit format invalid ({prop.format_error})."
                    _add(
                        "VERIFY_FIX",
                        f"Suspect {rank_idx}/{len(suspects)} attempt {attempt}: format invalid",
                        last_reason,
                        {"suspect": suspect.to_json(), "attempt": attempt},
                    )
                    if attempt == 1:
                        previous_attempt_text = f"Format error: {prop.format_error}. Respond using exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks."
                        continue
                    break

                applied, patched_files, diff_text, apply_err = apply_search_replace_blocks(project_root, prop.edits)
                if not applied:
                    last_reason = apply_err
                    last_rejected_cause = prop.cause
                    _add(
                        "VERIFY_FIX",
                        f"Suspect {rank_idx}/{len(suspects)} attempt {attempt}: edit failed to apply",
                        apply_err,
                        {"suspect": suspect.to_json(), "attempt": attempt, "rejected": True, "rejected_cause": prop.cause},
                    )
                    if attempt == 1:
                        previous_attempt_text = f"Previous edit failed to apply: {apply_err}\nCopy exact verbatim SEARCH lines matching once."
                        continue
                    break

                first_file = next(iter(patched_files.keys()))
                emit("status", {"label": f"Testing patch on {first_file} in sandbox…"})
                after = run_project_pytest_sandbox(project_root, patched_files=patched_files)
                if after.missing_deps or not after.ok or after.timed_out:
                    last_reason = (
                        f"Missing dependencies: {', '.join(after.missing_deps)}."
                        if after.missing_deps
                        else "Post-patch test run timed out or failed to execute."
                    )
                    _add("VERIFY_FIX", f"Suspect {rank_idx}/{len(suspects)}: verification inconclusive", last_reason)
                    break

                after_bad = set(after.failed) | set(after.errors)
                new_bad = after_bad - before_bad
                fixed_tests = before_bad - after_bad

                # Safety gate: ALL previously failing tests pass, ZERO new failures -> Verified by tests!
                if before_bad and not after_bad:
                    reason = (
                        f"Fixed all {len(fixed_tests)} previously failing test(s) with zero new failures "
                        f"({len(after.passed)} passed, 0 failed)."
                    )
                    _add(
                        "VERIFY_FIX",
                        f"Suspect {rank_idx}/{len(suspects)} ({suspect.qualname.split('.')[-1]}): verified by tests",
                        reason,
                        {
                            "suspect": suspect.to_json(),
                            "attempt": attempt,
                            "primary": primary_labels,
                            "related": related_labels,
                            "before_failed": len(before_bad),
                            "after_failed": 0,
                            "after_passed": len(after.passed),
                        },
                    )
                    _add("ANSWER_FIX", "Proposed verified fix", reason)
                    return {
                        "status": "answered",
                        "route": "bugfix",
                        "content": f"{prop.cause}\n\n**File:** `{first_file}`\n\n{reason}",
                        "outcome_badge": "verified",
                        "warning_text": "",
                        "diff_text": diff_text,
                        "patched_file_path": first_file,
                        "patched_file_code": patched_files[first_file],
                        "steps": steps,
                        "tokens_in": total_tokens,
                        "tokens_out": 0,
                        "trimmed_notice": trimmed_notice,
                    }

                # Fix 9: partial fix with 0 new failures while unrelated tests remain -> keep best partial
                if fixed_tests and not new_bad and after_bad:
                    reason = (
                        f"Fixed {len(fixed_tests)} of {len(before_bad)} previously failing test(s) with 0 new failures; "
                        f"{len(after_bad)} unrelated test(s) still fail ({len(after.passed)} passed)."
                    )
                    _add(
                        "VERIFY_FIX",
                        f"Suspect {rank_idx}/{len(suspects)} ({suspect.qualname.split('.')[-1]}): partial fix (0 regressions)",
                        reason,
                        {
                            "suspect": suspect.to_json(),
                            "attempt": attempt,
                            "primary": primary_labels,
                            "related": related_labels,
                            "before_failed": len(before_bad),
                            "after_failed": len(after_bad),
                            "fixed_count": len(fixed_tests),
                        },
                    )
                    if len(fixed_tests) > best_partial_fixed:
                        best_partial_fixed = len(fixed_tests)
                        best_partial = {
                            "cause": prop.cause,
                            "file": first_file,
                            "code": patched_files[first_file],
                            "diff": diff_text,
                            "reason": reason,
                        }
                    if attempt == 1:
                        previous_attempt_text = (
                            f"Previous patch fixed {len(fixed_tests)} test(s) with 0 regressions, "
                            f"but {len(after_bad)} still fail:\n{diff_text}\n\n"
                            f"Remaining failures:\n{after.output[-1500:]}"
                        )
                        continue
                    break

                # Failed tests or introduced regressions -> save rejected evidence & retry once!
                if new_bad:
                    last_reason = f"Patch introduced {len(new_bad)} new test failure(s): {', '.join(sorted(new_bad)[:3])}."
                else:
                    last_reason = f"Patch did not fix failing test(s): {', '.join(sorted(after_bad)[:3])}."
                last_rejected_diff = diff_text
                last_rejected_cause = prop.cause
                last_rejected_file = first_file
                _add(
                    "VERIFY_FIX",
                    f"Suspect {rank_idx}/{len(suspects)} attempt {attempt} failed tests (rejected)",
                    last_reason,
                    {
                        "suspect": suspect.to_json(),
                        "attempt": attempt,
                        "rejected": True,
                        "rejected_cause": prop.cause,
                        "rejected_diff": diff_text,
                        "rejected_file": first_file,
                        "before_failed": len(before_bad),
                        "after_failed": len(after_bad),
                        "new_failures": sorted(new_bad)[:5],
                        "primary": primary_labels,
                        "related": related_labels,
                    },
                )
                if attempt == 1:
                    previous_attempt_text = (
                        f"Rejected diff (caused failures):\n{diff_text}\n\n"
                        f"Failure summary:\n{last_reason}\n\n"
                        f"New test output:\n{after.output[-1500:]}"
                    )
                    continue
                break

        # If a zero-regression partial fix was found across the 3 suspects, return Not verified with counts
        if best_partial is not None:
            _add("ANSWER_FIX", "Proposed partially verified fix", best_partial["reason"])
            return {
                "status": "answered",
                "route": "bugfix",
                "content": f"{best_partial['cause']}\n\n**File:** `{best_partial['file']}`\n\n**Warning — Not verified:** {best_partial['reason']}",
                "outcome_badge": "not_verified",
                "warning_text": best_partial["reason"],
                "diff_text": best_partial["diff"],
                "patched_file_path": best_partial["file"],
                "patched_file_code": best_partial["code"],
                "steps": steps,
                "tokens_in": total_tokens,
                "tokens_out": 0,
                "trimmed_notice": trimmed_notice,
            }

        reason = last_reason or "None of the top suspect functions produced a patch that passed the test suite."
        ev_sum: dict[str, Any] = {}
        if last_rejected_diff:
            ev_sum = {
                "rejected": True,
                "rejected_cause": last_rejected_cause,
                "rejected_diff": last_rejected_diff,
                "rejected_file": last_rejected_file,
            }
        _add("ABSTAIN", "Declined to propose a patch", reason, ev_sum)
        return {
            "status": "abstained",
            "route": "bugfix",
            "content": f"I couldn't propose a safe fix for this.\n\n{reason}",
            "outcome_badge": "declined",
            "warning_text": "",
            "steps": steps,
            "tokens_in": total_tokens,
            "tokens_out": 0,
            "trimmed_notice": trimmed_notice,
        }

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
        history_context: str = "",  # Kept for signature compat; NEVER fed from unrelated earlier turns
        saved_state: dict[str, Any] | None = None,
        user_reply: str = "",
        confirmed_symbol: str | None = None,
        reject_suggestion: bool = False,
        permission_response: str | None = None,
        debug_dir: Path | None = None,
        stop_event: threading.Event | None = None,
        emit: EmitFn = lambda _e, _d: None,
        enable_sbfl_first: bool = True,
        sbfl_formula: str = DEFAULT_SBFL_FORMULA,
        sbfl_size_tiebreak: bool = True,
        sbfl_max_suspects: int = 3,
    ) -> dict[str, Any]:
        del history_context  # Explicitly ignored: only current-investigation replies enter user_answer
        risk_key, lam = resolve_risk(strictness)
        retriever = HybridRetriever(index, self.retrieval_cfg)
        dym = DidYouMeanEngine(index)
        n_methods = len(retriever.methods)
        if debug_dir is None and os.getenv("RG_DEBUG_PROMPTS") == "1":
            debug_dir = project_root.parents[2] / "debug_prompts"

        # SBFL-first fast path: when tests are allowed on a fresh bug-fix request,
        # run tests first, trace executed project functions, rank suspects by failing
        # vs passing coverage, and try up to 3 complete functions (with 1 retry each).
        if enable_sbfl_first and has_tests and test_permission == "allow" and not saved_state:
            sbfl_res = self._run_sbfl_first(
                bug_report=bug_report,
                project_root=project_root,
                index=index,
                host=host,
                formula=sbfl_formula,
                size_tiebreak=sbfl_size_tiebreak,
                max_suspects=sbfl_max_suspects,
                debug_dir=debug_dir,
                stop_event=stop_event,
                emit=emit,
            )
            if sbfl_res is not None:
                return sbfl_res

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
            failing_output = str(sdict.get("failing_output", ""))
            baseline_failed: list[str] = list(sdict.get("baseline_failed", []))
            baseline_errors: list[str] = list(sdict.get("baseline_errors", []))
            baseline_ran = bool(sdict.get("baseline_ran", False))
            missing_deps: list[str] = list(sdict.get("missing_deps", []))
            suggest_candidates: list[dict[str, Any]] = list(sdict.get("suggest_candidates", []))
            live_primary_chunks: list[Chunk] = _restore_chunks(sdict.get("live_primary_chunks", []), index)
            ev2_extra_chunks: list[Chunk] = _restore_chunks(sdict.get("ev2_extra_chunks", []), index)
            last_cause = str(sdict.get("last_cause", ""))
            last_patched_file: str | None = sdict.get("last_patched_file")
            last_patched_code: str | None = sdict.get("last_patched_code")
            last_diff = str(sdict.get("last_diff", ""))
            last_verify_reason = str(sdict.get("last_verify_reason", ""))
            partial_fix_no_regression = bool(sdict.get("partial_fix_no_regression", False))
            awaiting = sdict.get("awaiting_kind")
            trimmed_notice = str(sdict.get("trimmed_notice", ""))

            # Apply user's reply to the paused action (belongs strictly to THIS investigation)
            if awaiting == "ask":
                ans = user_reply.strip()
                user_answer = (user_answer + "\n" + ans).strip() if user_answer else ans
                st.dialog_feats["ask_gave_new_info"] = float(bool(ans))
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
                    c = _chunk_for_symbol(confirmed_symbol, index)
                    if c is not None:
                        live_primary_chunks = [c]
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
                    "detail": (
                        "Allowed sandbox tests for this project."
                        if test_permission == "allow"
                        else "Skipped running tests; valid patches will be marked Not verified."
                    ),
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
            user_answer = ""  # Fix 5: NEVER seed with earlier chat history!
            failing_output = bug_report if ("traceback" in bug_report.lower() or "assertionerror" in bug_report.lower()) else ""
            baseline_failed = []
            baseline_errors = []
            baseline_ran = False
            missing_deps = []
            live_primary_chunks = []
            ev2_extra_chunks = []
            last_cause = ""
            last_patched_file = None
            last_patched_code = None
            last_diff = ""
            last_verify_reason = ""
            partial_fix_no_regression = False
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
                "failing_output": failing_output,
                "baseline_failed": baseline_failed,
                "baseline_errors": baseline_errors,
                "baseline_ran": baseline_ran,
                "missing_deps": missing_deps,
                "suggest_candidates": suggest_candidates,
                "live_primary_chunks": [_chunk_to_dict(c) for c in live_primary_chunks],
                "ev2_extra_chunks": [_chunk_to_dict(c) for c in ev2_extra_chunks],
                "last_cause": last_cause,
                "last_patched_file": last_patched_file,
                "last_patched_code": last_patched_code,
                "last_diff": last_diff,
                "last_verify_reason": last_verify_reason,
                "partial_fix_no_regression": partial_fix_no_regression,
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

        def _call_model(
            messages: list[dict[str, str]],
            *,
            attempt: int,
        ) -> tuple[str, int, int, bool, str, str]:
            """Buffer model response internally (NEVER stream raw edit blocks to UI)."""
            nonlocal trimmed_notice
            raw_parts: list[str] = []
            pt = ct = 0
            err = ""
            stopped = False
            for chunk in host.stream_generate(messages, stop_event=stop_event, mode="bugfix"):
                if chunk.stopped:
                    stopped = True
                    trimmed_notice = chunk.trimmed_notice or trimmed_notice
                    break
                if chunk.error:
                    err = chunk.error
                    break
                if chunk.text:
                    raw_parts.append(chunk.text)
                if chunk.done:
                    pt = chunk.prompt_tokens
                    ct = chunk.completion_tokens
                    if chunk.trimmed and chunk.trimmed_notice:
                        trimmed_notice = chunk.trimmed_notice
                        emit("notice", {"text": trimmed_notice})
            raw_text = "".join(raw_parts)
            return raw_text, pt, ct, stopped, err, trimmed_notice

        qa = analyse(bug_report)
        ev1_cache: list[Evidence] | None = None
        last_rejected_diff = ""
        last_rejected_cause = ""
        last_rejected_file = ""

        # Main controller loop (bounded by max_steps)
        while True:
            if stop_event is not None and stop_event.is_set():
                return {
                    "status": "stopped",
                    "steps": steps,
                    "content": "Generation stopped.",
                    "route": "bugfix",
                    "trimmed_notice": trimmed_notice,
                }

            obs = to_bugfix_vector(st, self.max_steps, self.lmin, self.lmax)
            can_run_test = has_tests and test_permission != "deny" and not missing_deps
            mask = self._valid_mask(st, suggest_confirmed, can_run_test)
            action = ABSTAIN if st.step >= self.max_steps + 2 else self._select_action(obs, mask, lam, st)

            # -------- SEARCH --------
            if action == SEARCH:
                emit("status", {"label": "Searching your project for relevant code…"})
                # Training-exact retrieval features (unchanged!)
                ev1 = retriever.search(bug_report, k=4, qa=qa)
                ev1_cache = ev1
                st.retrieval_feats = _build_retrieval_feats(ev1, qa.symbols, index, n_methods)
                st.did_search = True
                st.did_verify_fix = False
                st.step += 1

                # Live model context: source-first + bare name() recognition
                live_ev = live_retrieve_primary(bug_report, index, retriever, k=4)
                live_primary_chunks = [e.chunk for e in live_ev]
                top1 = round(st.retrieval_feats.get("retr_top1", 0.0), 2)
                labels = [f"{c.file}::{c.symbol or base_id(c.chunk_id)}" for c in live_primary_chunks]
                _add_step(
                    "SEARCH",
                    "Searched project code",
                    f"Found {len(live_primary_chunks)} source chunk(s) (top score {top1}).",
                    {"chunks": len(live_primary_chunks), "retr_top1": top1, "retrieved": labels},
                )
                continue

            # -------- INSPECT --------
            if action == INSPECT:
                emit("status", {"label": "Reading related functions and context…"})
                if ev1_cache is None:
                    ev1_cache = retriever.search(bug_report, k=4, qa=qa)
                ev2 = inspect_expand(ev1_cache, index)
                ev1_ids = {base_id(e.chunk.chunk_id) for e in ev1_cache}
                # Only NEW neighbours go into ev2_extra (Fix 3!)
                ev2_extra_chunks = [e.chunk for e in ev2 if base_id(e.chunk.chunk_id) not in ev1_ids]
                st.retrieval_feats = _build_retrieval_feats(ev2, qa.symbols, index, n_methods)
                st.did_inspect = True
                st.did_verify_fix = False
                st.step += 1
                _add_step(
                    "INSPECT",
                    "Inspected surrounding code",
                    f"Added {len(ev2_extra_chunks)} related neighbour chunk(s).",
                    {"chunks": len(ev2_extra_chunks)},
                )
                continue

            # -------- RUN_TEST --------
            if action == RUN_TEST:
                if test_permission == "ask":
                    return {
                        "status": "waiting_user",
                        "route": "bugfix",
                        "content": TEST_PERMISSION_MESSAGE,
                        "prompt": {"kind": "test_permission", "message": TEST_PERMISSION_MESSAGE},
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
                        "prompt": {"kind": "suggest", "message": msg, "candidates": suggest_candidates},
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

            # -------- VERIFY_FIX (bugfix-live-edit-v1, NEVER streams raw output!) --------
            if action == VERIFY_FIX:
                if not live_primary_chunks:
                    live_primary_chunks = [e.chunk for e in live_retrieve_primary(bug_report, index, retriever, k=4)]

                failing_all = [*baseline_failed, *baseline_errors]
                code_context, related_context, primary_labels, related_labels, ctx_warnings = assemble_live_contexts(
                    primary_chunks=live_primary_chunks,
                    failing_nodeids=failing_all,
                    index=index,
                    project_root=project_root,
                    ev2_extra=ev2_extra_chunks,
                )
                for w in ctx_warnings:
                    emit("notice", {"text": w})
                    trimmed_notice = (trimmed_notice + "\n" + w).strip() if trimmed_notice else w

                partial_fix_no_regression = False
                previous_attempt_text = ""
                attempt_done = False

                for attempt in (1, 2):
                    emit(
                        "status",
                        {"label": "Drafting a targeted edit…" if attempt == 1 else "Retrying edit with test failure feedback…"},
                    )
                    msgs = build_live_edit_messages(
                        bug_report=bug_report,
                        code_context=code_context,
                        related_context=related_context,
                        test_output=failing_output,
                        user_answer=user_answer,
                        previous_attempt=previous_attempt_text,
                    )
                    raw_text, prompt_tok, comp_tok, stopped, gen_err, _ = _call_model(msgs, attempt=attempt)
                    st.tokens += prompt_tok + comp_tok
                    if stopped:
                        return {
                            "status": "stopped",
                            "route": "bugfix",
                            "content": "Generation stopped.",
                            "steps": steps,
                            "trimmed_notice": trimmed_notice,
                        }
                    if gen_err:
                        _save_debug_call(debug_dir, attempt=attempt, messages=msgs, raw_output=raw_text, parsed_status="error", parsed_cause="", error=gen_err)
                        return {
                            "status": "error",
                            "route": "bugfix",
                            "content": gen_err,
                            "error_text": gen_err,
                            "outcome_badge": "declined",
                            "steps": steps,
                            "trimmed_notice": trimmed_notice,
                        }

                    prop = parse_live_edit_proposal(raw_text, prompt_tok, comp_tok, host.backend)
                    _save_debug_call(
                        debug_dir,
                        attempt=attempt,
                        messages=msgs,
                        raw_output=raw_text,
                        parsed_status=prop.status,
                        parsed_cause=prop.cause,
                        error=prop.format_error,
                    )
                    last_cause = prop.cause

                    if prop.status == "insufficient_evidence":
                        st.verify_feats = {
                            "draft_abstained": 1.0, "draft_malformed": 0.0, "patch_applied": 0.0,
                            "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                        }
                        last_verify_reason = prop.cause or "The model indicated insufficient evidence to propose a safe fix."
                        _add_step(
                            "VERIFY_FIX",
                            "Model declined to guess",
                            last_verify_reason,
                            {"attempt": attempt, "primary": primary_labels, "related": related_labels},
                        )
                        attempt_done = True
                        break

                    if prop.status != "fix" or not prop.format_ok:
                        st.verify_feats = {
                            "draft_abstained": 0.0, "draft_malformed": 1.0, "patch_applied": 0.0,
                            "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                        }
                        last_verify_reason = f"Model output failed edit format parsing ({prop.format_error})."
                        _add_step("VERIFY_FIX", "Edit format invalid", last_verify_reason, {"attempt": attempt})
                        if attempt == 1:
                            previous_attempt_text = f"Format error: {prop.format_error}. Respond using exact <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks."
                            continue
                        attempt_done = True
                        break

                    applied, patched_files, diff_text, apply_err = apply_search_replace_blocks(project_root, prop.edits)
                    if not applied:
                        st.verify_feats = {
                            "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 0.0,
                            "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                        }
                        last_verify_reason = apply_err
                        last_rejected_cause = prop.cause
                        _add_step(
                            "VERIFY_FIX",
                            "Edit could not be applied",
                            apply_err,
                            {"attempt": attempt, "rejected": True, "rejected_cause": prop.cause},
                        )
                        if attempt == 1:
                            previous_attempt_text = f"Previous edit failed to apply: {apply_err}\nCopy exact verbatim SEARCH lines matching once."
                            continue
                        attempt_done = True
                        break

                    first_file = next(iter(patched_files.keys()))
                    last_patched_file = first_file
                    last_patched_code = patched_files[first_file]
                    last_diff = diff_text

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
                        after = run_project_pytest_sandbox(project_root, patched_files=patched_files)
                        if after.missing_deps:
                            missing_deps = after.missing_deps
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                            }
                            last_verify_reason = f"Missing dependencies prevented verification: {', '.join(missing_deps)}."
                            _add_step("VERIFY_FIX", "Verification skipped (missing deps)", last_verify_reason, {"attempt": attempt})
                            attempt_done = True
                            break
                        if not after.ok or after.timed_out:
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                            }
                            last_verify_reason = "Post-patch test run timed out or failed to execute."
                            _add_step("VERIFY_FIX", "Verification inconclusive", last_verify_reason, {"attempt": attempt})
                            attempt_done = True
                            break

                        before_bad = set(baseline_failed) | set(baseline_errors)
                        after_bad = set(after.failed) | set(after.errors)
                        new_bad = after_bad - before_bad
                        fixed_tests = before_bad - after_bad

                        if before_bad and not after_bad:
                            # Verified by tests: ALL previously failing tests now pass, 0 new failures!
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 1.0, "verify_fail": 0.0, "verify_inconclusive": 0.0,
                            }
                            last_verify_reason = (
                                f"Fixed all {len(fixed_tests)} previously failing test(s) with zero new failures "
                                f"({len(after.passed)} passed, 0 failed)."
                            )
                            _add_step(
                                "VERIFY_FIX",
                                "Patch verified by tests",
                                last_verify_reason,
                                {
                                    "attempt": attempt,
                                    "primary": primary_labels,
                                    "related": related_labels,
                                    "before_failed": len(before_bad),
                                    "after_failed": 0,
                                    "after_passed": len(after.passed),
                                },
                            )
                            attempt_done = True
                            break

                        if fixed_tests and not new_bad and after_bad:
                            # Fix 9: unrelated failing tests still remain, 0 new failures -> Not verified with counts!
                            partial_fix_no_regression = True
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                            }
                            last_verify_reason = (
                                f"Fixed {len(fixed_tests)} of {len(before_bad)} previously failing test(s) with 0 new failures; "
                                f"{len(after_bad)} unrelated test(s) still fail ({len(after.passed)} passed)."
                            )
                            _add_step(
                                "VERIFY_FIX",
                                "Partial verification (unrelated failures remain)",
                                last_verify_reason,
                                {
                                    "attempt": attempt,
                                    "primary": primary_labels,
                                    "related": related_labels,
                                    "before_failed": len(before_bad),
                                    "after_failed": len(after_bad),
                                    "fixed_count": len(fixed_tests),
                                    "remaining": sorted(after_bad)[:5],
                                },
                            )
                            attempt_done = True
                            break

                        if after_bad:
                            # Patch failed tests or introduced regressions -> save evidence & retry once!
                            st.verify_feats = {
                                "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                                "verify_pass": 0.0, "verify_fail": 1.0, "verify_inconclusive": 0.0,
                            }
                            if new_bad:
                                last_verify_reason = f"Patch introduced {len(new_bad)} new test failure(s): {', '.join(sorted(new_bad)[:3])}."
                            else:
                                last_verify_reason = f"Patch did not fix failing test(s): {', '.join(sorted(after_bad)[:3])}."
                            last_rejected_diff = diff_text
                            last_rejected_cause = prop.cause
                            last_rejected_file = first_file
                            _add_step(
                                "VERIFY_FIX",
                                f"Attempt {attempt} failed tests (rejected)",
                                last_verify_reason,
                                {
                                    "attempt": attempt,
                                    "rejected": True,
                                    "rejected_cause": prop.cause,
                                    "rejected_diff": diff_text,
                                    "rejected_file": first_file,
                                    "before_failed": len(before_bad),
                                    "after_failed": len(after_bad),
                                    "new_failures": sorted(new_bad)[:5],
                                    "primary": primary_labels,
                                    "related": related_labels,
                                },
                            )
                            if attempt == 1:
                                previous_attempt_text = (
                                    f"Rejected diff (caused failures):\n{diff_text}\n\n"
                                    f"Failure summary:\n{last_verify_reason}\n\n"
                                    f"New test output:\n{after.output[-1500:]}"
                                )
                                continue
                            attempt_done = True
                            break

                        # No failing test before AND none after -> Not verified
                        st.verify_feats = {
                            "draft_abstained": 0.0, "draft_malformed": 0.0, "patch_applied": 1.0,
                            "verify_pass": 0.0, "verify_fail": 0.0, "verify_inconclusive": 1.0,
                        }
                        last_verify_reason = (
                            "All existing tests already passed before the patch, so no failing test could verify this fix. "
                            "Paste a failing test or traceback to verify it."
                        )
                        _add_step("VERIFY_FIX", "Patch not verified (no failing test)", last_verify_reason, {"attempt": attempt})
                        attempt_done = True
                        break
                    else:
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
                        _add_step("VERIFY_FIX", "Patch syntax-checked (Not verified)", last_verify_reason, {"attempt": attempt})
                        attempt_done = True
                        break

                del attempt_done
                st.did_verify_fix = True
                st.step += 1
                continue

            # -------- ANSWER_FIX --------
            if action == ANSWER_FIX:
                if not st.did_verify_fix:
                    if not mask[VERIFY_FIX]:
                        action = ABSTAIN
                    else:
                        continue
                if st.verify_feats.get("draft_abstained") or st.verify_feats.get("draft_malformed") or not st.verify_feats.get("patch_applied"):
                    action = ABSTAIN
                elif st.verify_feats.get("verify_fail"):
                    action = ABSTAIN
                else:
                    is_verified = st.verify_feats.get("verify_pass", 0.0) >= 0.5
                    badge = "verified" if is_verified else "not_verified"
                    cause = last_cause or "Applied targeted edit."
                    warning = "" if is_verified else last_verify_reason
                    content = (
                        f"{cause}\n\n"
                        f"**File:** `{last_patched_file}`\n\n"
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

            # -------- ABSTAIN (Couldn't fix — or Not verified for Fix 9 partial fix!) --------
            if action == ABSTAIN:
                if (
                    partial_fix_no_regression
                    and st.verify_feats.get("patch_applied", 0.0) >= 0.5
                    and st.verify_feats.get("verify_fail", 0.0) < 0.5
                    and last_diff
                ):
                    cause = last_cause or "Applied targeted edit."
                    content = (
                        f"{cause}\n\n"
                        f"**File:** `{last_patched_file}`\n\n"
                        f"**Warning — Not verified:** {last_verify_reason}"
                    )
                    _add_step("ANSWER_FIX", "Proposed partially verified fix", last_verify_reason)
                    return {
                        "status": "answered",
                        "route": "bugfix",
                        "content": content,
                        "outcome_badge": "not_verified",
                        "warning_text": last_verify_reason,
                        "diff_text": last_diff,
                        "patched_file_path": last_patched_file,
                        "patched_file_code": last_patched_code,
                        "steps": steps,
                        "tokens_in": st.tokens,
                        "tokens_out": 0,
                        "trimmed_notice": trimmed_notice,
                    }

                reason = last_verify_reason or (
                    "There isn't enough verified evidence to propose a safe patch right now. "
                    "Try pasting a failing test or traceback, or narrowing the file and function name."
                )
                ev_sum: dict[str, Any] = {}
                if last_rejected_diff:
                    ev_sum = {
                        "rejected": True,
                        "rejected_cause": last_rejected_cause,
                        "rejected_diff": last_rejected_diff,
                        "rejected_file": last_rejected_file,
                    }
                _add_step("ABSTAIN", "Declined to propose a patch", reason, ev_sum)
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
