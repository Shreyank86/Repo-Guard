"""Optional Gate 4b: Resumable SBFL vs. Hybrid Retrieval Fault-Localization Benchmark.

Runs on the exact same frozen ``dataset/cases.jsonl`` harvested in Gate 4 (CPU-only, zero GPU cost).
For every case it measures:
- Does **SBFL (Ochiai, failing vs. passing test coverage)** rank the true buggy function in Top-1 / Top-3 / Top-5?
- Does **Hybrid text retrieval (BM25 + embeddings)** rank the true buggy function in Top-1 / Top-3 / Top-5?
- Flushes every case immediately to ``<save-dir>/sbfl_eval/localization_cache.jsonl`` so disconnects lose nothing.
- Saves ``sbfl_localization_report.json`` and ``plots/07_sbfl_vs_retrieval_localization.png`` directly to Drive.

Usage:
    python repoguard_v2/scripts/run_gate4b_sbfl_eval.py \\
        --cases /content/drive/MyDrive/RepoGuard_Gate4_450/dataset/cases.jsonl \\
        --repos-dir /content/Repo-Guard/data/repos \\
        --save-dir /content/drive/MyDrive/RepoGuard_Gate4_450
"""

from __future__ import annotations

import argparse
import collections
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from repoguard_v2.bugfix.io import load_cases
from repoguard_v2.bugfix.live_sbfl import rank_suspects, run_project_pytest_sbfl_sandbox
from repoguard_v2.bugfix.mutate import materialize_mutated_repo
from repoguard_v2.config import load_config
from repoguard_v2.indexing.index_store import build_index
from repoguard_v2.retrieval.hybrid import HybridRetriever


def _matches_target(file_path: str, name_or_qual: str, target_file: str, target_symbol: str) -> bool:
    fp = file_path.replace("\\", "/")
    tf = target_file.replace("\\", "/")
    if fp != tf:
        return False
    short = target_symbol.split(".")[-1]
    cand_short = name_or_qual.split(".")[-1]
    return name_or_qual == target_symbol or name_or_qual.endswith("." + target_symbol) or cand_short == short


def _hit_rank(cands: list[tuple[str, str]], target_file: str, target_symbol: str) -> int | None:
    for idx, (fp, qn) in enumerate(cands, 1):
        if _matches_target(fp, qn, target_file, target_symbol):
            return idx
    return None


def _save_plot(report: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfd",
        "grid.color": "#dde3ea",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })

    labels = ["Top-1", "Top-3", "Top-5"]
    x = np.arange(len(labels))
    w = 0.34
    n = max(1, report["n_evaluated"])
    sbfl_vals = [report["sbfl"][f"top{k}_rate"] * 100 for k in (1, 3, 5)]
    retr_vals = [report["hybrid_retrieval"][f"top{k}_rate"] * 100 for k in (1, 3, 5)]

    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=300)
    b1 = ax.bar(x - w / 2, sbfl_vals, width=w, color="#0f766e", label="SBFL (Ochiai coverage tracing)")
    b2 = ax.bar(x + w / 2, retr_vals, width=w, color="#64748b", label="Hybrid text retrieval")
    for bars, grp in [(b1, report["sbfl"]), (b2, report["hybrid_retrieval"])]:
        for bar, k in zip(bars, (1, 3, 5)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{grp[f'top{k}_hits']}/{n}\n({bar.get_height():.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Localization hit rate (%)")
    ax.set_title(f"Fault Localization: SBFL (Ochiai) vs. Hybrid Retrieval ({n} cases, {report['n_repos']} repos)")
    ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--repos-dir", type=Path, required=True)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--max-cases", type=int, default=0, help="0 = all cases")
    ap.add_argument("--timeout-s", type=int, default=60)
    args = ap.parse_args()

    out_dir = args.save_dir / "sbfl_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "localization_cache.jsonl"
    plots_dir = args.save_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    raw = load_cases(args.cases)
    seen: set[str] = set()
    cases = []
    for c in raw:
        if c.case_id not in seen:
            seen.add(c.case_id)
            cases.append(c)
    if args.max_cases > 0:
        cases = cases[: args.max_cases]

    done: dict[str, dict[str, Any]] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["case_id"]] = r
    print(f"[SBFL eval] {len(cases)} cases | resumed {len(done)} cached", flush=True)

    cfg = load_config()
    indexes, retrievers = {}, {}
    t0 = time.perf_counter()

    with cache_path.open("a", encoding="utf-8") as fh:
        for i, c in enumerate(cases, 1):
            if c.case_id in done:
                continue
            rdir = args.repos_dir / c.repo
            if not rdir.is_dir():
                continue
            if c.repo not in indexes:
                idx = build_index(rdir, c.repo, cfg)
                indexes[c.repo] = idx
                retrievers[c.repo] = HybridRetriever(idx, cfg)

            # 1. Hybrid text retrieval baseline (top 5)
            ev = retrievers[c.repo].search(c.report, k=5)
            retr_cands = [(e.chunk.file, e.chunk.symbol or "") for e in ev]
            retr_rank = _hit_rank(retr_cands, c.file, c.symbol)

            # 2. SBFL (Ochiai) on sandboxed mutated repo copy
            sbfl_rank: int | None = None
            status = "ok"
            n_failed = 0
            n_passed = 0
            with tempfile.TemporaryDirectory(prefix="rg_sbfl_eval_") as tmp:
                mut_dir = materialize_mutated_repo(rdir, c, Path(tmp))
                res = run_project_pytest_sbfl_sandbox(mut_dir, timeout_s=args.timeout_s)
                if res.timed_out:
                    status = "timeout"
                elif res.missing_deps:
                    status = "missing_deps"
                elif not res.ok:
                    status = "error"
                else:
                    n_failed = len(res.failed) + len(res.errors)
                    n_passed = len(res.passed)
                    if n_failed == 0:
                        status = "no_failures"
                    else:
                        suspects = rank_suspects(
                            res,
                            indexes[c.repo],
                            formula="ochiai",
                            max_suspects=5,
                            bug_report=c.report,
                        )
                        sbfl_cands = [(s.file, s.qualname) for s in suspects]
                        sbfl_rank = _hit_rank(sbfl_cands, c.file, c.symbol)

            rec = {
                "case_id": c.case_id,
                "repo": c.repo,
                "status": status,
                "n_failed": n_failed,
                "n_passed": n_passed,
                "sbfl_rank": sbfl_rank,
                "retr_rank": retr_rank,
            }
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            done[c.case_id] = rec
            if i % 10 == 0 or i == len(cases):
                el = (time.perf_counter() - t0) / 60.0
                print(f"  [SBFL eval] {i}/{len(cases)} ({el:.1f}m) last={c.repo} status={status} sbfl_rank={sbfl_rank} retr_rank={retr_rank}", flush=True)

    rows = [r for r in done.values() if r["status"] == "ok"]
    n_ok = len(rows)

    def _stats(field: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in (1, 3, 5):
            hits = sum(1 for r in rows if r[field] is not None and int(r[field]) <= k)
            out[f"top{k}_hits"] = hits
            out[f"top{k}_rate"] = round(hits / n_ok, 4) if n_ok else 0.0
        return out

    report = {
        "evaluated_date": time.strftime("%Y-%m-%d"),
        "n_total_cached": len(done),
        "n_evaluated": n_ok,
        "status_counts": dict(collections.Counter(r["status"] for r in done.values())),
        "n_repos": len({r["repo"] for r in rows}),
        "sbfl": _stats("sbfl_rank"),
        "hybrid_retrieval": _stats("retr_rank"),
        "note": "SBFL ran on the full mutated repo test suite inside the sandbox (CPU-only, no LLM calls). Does not affect Gate 4 DQN numbers.",
    }
    rep_path = out_dir / "sbfl_localization_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    plot_path = plots_dir / "07_sbfl_vs_retrieval_localization.png"
    if n_ok > 0:
        _save_plot(report, plot_path)

    print("\n[DONE] SBFL report:", rep_path)
    print(json.dumps({k: report[k] for k in ("n_evaluated", "status_counts", "sbfl", "hybrid_retrieval")}, indent=2))
    if n_ok > 0:
        print("[DONE] Plot saved to:", plot_path)


if __name__ == "__main__":
    main()
