"""Build the Gate 1 bug-fixing pilot (~30 real mutated bugs) and verifier audit report.

Usage (from repo root, with PYTHONPATH=repoguard_v2/src):
    python repoguard_v2/scripts/build_bugfix_pilot.py

Outputs under repoguard_v2/data/bugfix_pilot/ and repoguard_v2/outputs/bugfix_pilot/:
* cases.jsonl            ~30 deterministic mutation bugs across pinned repos (project split)
* verifier_audit.json    >= 40 runtime + hidden verifier judgements (true fix, noop, nearby blame,
                         syntax error, wrong name, malformed prose)
* verifier_audit.md      human-readable hand-check sheet for Gate 1
* simulated_smoke.json   end-to-end smoke check using SimulatedBugFixLLM (NOT real LLM results!)
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from repoguard_v2.bugfix.adversarial import (
    make_malformed_fix,
    make_nearby_blame_fix,
    make_noop_fix,
    make_syntax_error_fix,
    make_true_fix,
    make_wrong_name_fix,
)
from repoguard_v2.bugfix.baselines import run_llm_only_case, summarize_eval
from repoguard_v2.bugfix.io import save_cases, save_jsonl
from repoguard_v2.bugfix.llm import SimulatedBugFixLLM
from repoguard_v2.bugfix.mutate import harvest_bugs_from_repo, materialize_mutated_repo
from repoguard_v2.bugfix.sandbox import sandbox_capabilities
from repoguard_v2.bugfix.types import BugCase
from repoguard_v2.bugfix.verifier import grade_proposal_hidden, verify_patch_runtime

ROOT = Path(__file__).resolve().parents[2]
REPOS_DIR = ROOT / "data" / "repos"
DATA_OUT = Path(__file__).resolve().parents[1] / "data" / "bugfix_pilot"
REPORT_OUT = Path(__file__).resolve().parents[1] / "outputs" / "bugfix_pilot"

# Respects repoguard_v2/configs/repos.yaml project-level splits!
# Only fast, Windows-compatible test targets are listed here; on Linux/Colab
# `schedule` and additional repos can be added seamlessly.
PILOT_TARGETS: list[dict[str, object]] = [
    {
        "repo": "python-dotenv",
        "split": "train",
        "targets": ["tests/test_parser.py", "tests/test_variables.py"],
        "sources": ["src/dotenv/parser.py", "src/dotenv/variables.py"],
        "max_bugs": 12,
        "timeout_s": 6.0,
    },
    {
        "repo": "requests",
        "split": "test",
        "targets": ["tests/test_utils.py"],
        "sources": ["src/requests/utils.py"],
        "max_bugs": 10,
        "timeout_s": 6.0,
    },
    {
        "repo": "python-tabulate",
        "split": "test",
        "targets": ["test/test_textwrapper.py", "test/test_regression.py", "test/test_api.py"],
        "sources": ["tabulate/__init__.py"],
        "max_bugs": 10,
        "timeout_s": 8.0,
    },
]


def _expected_outcome(probe: str) -> set[str]:
    if probe == "true_fix":
        return {"fixed"}
    if probe == "noop_mutated":
        return {"wrong_fix"}
    if probe == "blame_nearby":
        return {"wrong_fix", "inconclusive"}
    if probe in ("syntax_error", "wrong_name"):
        return {"inconclusive"}
    if probe == "malformed_prose":
        return {"malformed"}
    return set()


def run_verifier_audit(cases: list[BugCase], repos_dir: Path) -> list[dict[str, object]]:
    """Run 40+ structured verifier checks covering true fixes and adversarial failures."""
    records: list[dict[str, object]] = []
    # Every case gets a true_fix and noop_mutated check? Keep fast (~42 checks):
    # - First 15 cases: true_fix + noop_mutated (30 checks)
    # - Next 4 cases: blame_nearby (4)
    # - Next 4 cases: syntax_error (4)
    # - Next 3 cases: wrong_name (3)
    # - Next 3 cases: malformed_prose (3) -> total 44 checks!
    selected = cases[:15]
    for i, c in enumerate(selected):
        clean_dir = repos_dir / c.repo
        probes = [("true_fix", make_true_fix(c)), ("noop_mutated", make_noop_fix(c))]
        if i < 4:
            probes.append(("blame_nearby", make_nearby_blame_fix(clean_dir, c)))
        elif i < 8:
            probes.append(("syntax_error", make_syntax_error_fix(c)))
        elif i < 11:
            probes.append(("wrong_name", make_wrong_name_fix(c)))
        elif i < 14:
            probes.append(("malformed_prose", make_malformed_fix(c)))

        with tempfile.TemporaryDirectory(prefix=f"rg_aud_{c.case_id}_") as raw_tmp:
            mutated = materialize_mutated_repo(clean_dir, c, Path(raw_tmp))
            for probe_name, prop in probes:
                ver = verify_patch_runtime(
                    mutated, prop, c.visible_test, c.visible_test_file, timeout_s=8.0
                )
                grade = grade_proposal_hidden(mutated, c, prop, ver, timeout_s=8.0)
                ok = grade.outcome in _expected_outcome(probe_name)
                records.append({
                    "case_id": c.case_id,
                    "repo": c.repo,
                    "symbol": c.symbol,
                    "mutation_type": c.mutation_type,
                    "n_hidden_tests": len(c.hidden_tests),
                    "probe": probe_name,
                    "visible_verdict": ver.verdict,
                    "patch_applied": ver.patch_applied,
                    "hidden_passed": grade.hidden_passed,
                    "outcome": grade.outcome,
                    "matches_expected": ok,
                    "reason": grade.reason,
                    "hand_check": "[ ] Agree  [ ] Disagree  Notes: ",
                })
        print(f"  [audit] case {i+1}/{len(selected)} done ({len(records)} checks)", flush=True)
    return records


def write_audit_markdown(cases: list[BugCase], audit: list[dict[str, object]], smoke_summary: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_repo: dict[str, int] = {}
    by_type: dict[str, int] = {}
    by_style: dict[str, int] = {}
    multi_count = sum(1 for c in cases if c.hidden_tests)
    for c in cases:
        by_repo[c.repo] = by_repo.get(c.repo, 0) + 1
        by_type[c.mutation_type] = by_type.get(c.mutation_type, 0) + 1
        by_style[c.report_style] = by_style.get(c.report_style, 0) + 1
    agree = sum(1 for r in audit if r["matches_expected"])

    lines = [
        "# Gate 1 Pilot Report & Verifier Audit Sheet",
        "",
        f"* Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"* Total mutated bug cases: **{len(cases)}** ({multi_count} caught by >=2 tests with held-back hidden tests)",
        f"* By repo (project split preserved): `{by_repo}`",
        f"* By mutation type: `{by_type}`",
        f"* By report style: `{by_style}`",
        f"* Sandbox capabilities: `{sandbox_capabilities()}`",
        "",
        "## Offline Smoke Check (Simulated LLM — NOT real LLM results)",
        "",
        "```json",
        json.dumps(smoke_summary, indent=2),
        "```",
        "",
        "Real LLM selection runs on Colab via `repoguard_v2/notebooks/colab_select_and_generate.ipynb`.",
        "",
        f"## Verifier Judgement Audit ({agree}/{len(audit)} matched automated expectation)",
        "",
        "| # | case_id | repo | symbol | probe | visible_verdict | hidden_passed | outcome | ok | reason | hand check |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(audit, 1):
        lines.append(
            f"| {idx} | `{r['case_id']}` | {r['repo']} | `{r['symbol']}` | `{r['probe']}` "
            f"| `{r['visible_verdict']}` | `{r['hidden_passed']}` | `{r['outcome']}` "
            f"| {'PASS' if r['matches_expected'] else 'MISMATCH'} | {str(r['reason']).replace('|', '/')} | {r['hand_check']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    all_cases: list[BugCase] = []
    for cfg in PILOT_TARGETS:
        repo = str(cfg["repo"])
        repo_dir = REPOS_DIR / repo
        if not repo_dir.is_dir():
            print(f"[skip] {repo}: not found at {repo_dir}")
            continue
        print(f"[harvest] {repo} ({cfg['split']}) ...", flush=True)
        found = harvest_bugs_from_repo(
            repo_name=repo,
            repo_dir=repo_dir,
            split=str(cfg["split"]),
            test_targets=list(cfg["targets"]),  # type: ignore[arg-type]
            max_bugs=int(cfg["max_bugs"]),  # type: ignore[arg-type]
            timeout_s=float(cfg["timeout_s"]),  # type: ignore[arg-type]
            seed=42,
            prefer_multi_test=True,
            max_candidates_tried=45,
            source_files_filter=list(cfg["sources"]),  # type: ignore[arg-type]
            verbose=True,
        )
        multi = sum(1 for c in found if c.hidden_tests)
        print(f"  -> {len(found)} deterministic bugs ({multi} multi-test with hidden tests)", flush=True)
        all_cases.extend(found)

    cases_path = DATA_OUT / "cases.jsonl"
    save_cases(all_cases, cases_path)
    print(f"[saved] {len(all_cases)} cases -> {cases_path}")

    print("[audit] running verifier audit probes ...")
    audit = run_verifier_audit(all_cases, REPOS_DIR)
    save_jsonl(audit, REPORT_OUT / "verifier_audit.jsonl")
    agree = sum(1 for r in audit if r["matches_expected"])
    print(f"[audit] {agree}/{len(audit)} matched automated expectation")

    print("[smoke] running LLM-only baseline with SimulatedBugFixLLM (NOT real LLM) ...")
    sim = SimulatedBugFixLLM(seed=0)
    smoke_results = [
        run_llm_only_case(c, REPOS_DIR / c.repo, sim, level=1, timeout_s=12.0)
        for c in all_cases[:10]
    ]
    smoke_summary = summarize_eval(smoke_results, sim.model_id, sim.revision)
    smoke_summary["provenance"] = "OFFLINE_SIMULATED_SMOKE_CHECK_ONLY"
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    (REPORT_OUT / "simulated_smoke.json").write_text(
        json.dumps({"summary": smoke_summary, "results": [r.to_json() for r in smoke_results]}, indent=2),
        encoding="utf-8",
    )

    write_audit_markdown(all_cases, audit, smoke_summary, REPORT_OUT / "verifier_audit.md")
    print(f"[done] elapsed {time.perf_counter() - t0:.1f}s -> {REPORT_OUT / 'verifier_audit.md'}")


if __name__ == "__main__":
    main()
