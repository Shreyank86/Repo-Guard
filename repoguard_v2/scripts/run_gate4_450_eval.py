"""Resumable Gate 4 (~450-case) evaluation with Correct-vs-Expected metrics & Drive-saved plots.

Safeguards:
1. REFUSES to run unless the exact zero-fallback outcomes JSONL exists and passes
   exhaustive completeness verification (zero missing reachable slots).
2. Caches EVERY stage to ``<save-dir>/cache/``:
   - Each trained DQN seed (``std_seed_{s}.pt`` + ``std_seed_{s}.json``)
   - Standard split summary (``std_split_summary.json``)
   - Every LOPO fold individually (``lopo_fold_{repo}.json``)
   Re-running after a disconnect resumes instantly from the exact last finished step.
3. Computes clear evaluator-friendly metrics (correct/proposed precision, fixed/solvable
   recall, abstentions got vs. expected unsolvable, wrong/total, 95% CIs) alongside raw rates.
4. Saves 6 publication-ready 300-DPI PNG plots directly to ``<save-dir>/plots/`` (Google Drive).
5. Leaves all Gate 3 benchmark reports and ``outputs/demo/bugfix_dqn.pt`` untouched unless
   ``--export-demo`` is passed explicitly.

Usage:
    python repoguard_v2/scripts/run_gate4_450_eval.py \\
        --outcomes /content/drive/MyDrive/RepoGuard_Gate4_450/real_outcomes_exact_gate4_450_qwen7b.jsonl \\
        --save-dir /content/drive/MyDrive/RepoGuard_Gate4_450
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gate3_real_eval import _dedup_tables, balanced_val_score, train_dqn

from repoguard_v2.bugfix.controller_baselines import (
    always_abstain,
    fit_supervised_mlp_policy,
    llm_only,
    make_bugfix_rule_based,
    search_and_fix,
    search_test_verify,
    with_verify_safety_gate,
)
from repoguard_v2.bugfix.diversity import (
    analyze_oracle_diversity,
    bootstrap_ci,
    check_lambda_monotonicity,
    evaluate_bugfix_policy,
    leave_projects_out_folds,
    summarize_records,
)
from repoguard_v2.bugfix.env import BUGFIX_ACTIONS, DEFAULT_BUGFIX_CFG, BugFixEnv, BugFixEpisodeRecord
from repoguard_v2.bugfix.io import load_cases
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable, all_exact_slot_keys, load_outcome_tables
from repoguard_v2.controller.dqn import DQNAgent

GATE_CANDIDATES: dict[str, float | None] = {
    "none": None,
    "strict_only": 4.0,
    "bal_str": 1.0,
    "all": 0.0,
}

POL_NAMES = [
    "llm_only",
    "search_and_fix",
    "search_test_verify",
    "rule_based",
    "rule_based_gated_all",
    "mlp_weighted",
    "dqn_ungated_5seed",
    "dqn_val_selected_gate",
    "always_abstain",
]

POL_LABELS = {
    "dqn_val_selected_gate": "DQN (val-selected gate)",
    "rule_based_gated_all": "Rule-based (safety gate all)",
    "rule_based": "Rule-based (original)",
    "dqn_ungated_5seed": "DQN (ungated)",
    "search_test_verify": "Search + Test + Verify",
    "search_and_fix": "Search + Fix (no verify)",
    "mlp_weighted": "Supervised MLP",
    "llm_only": "LLM only",
    "always_abstain": "Always abstain",
}


def _wrap_gate(policy, min_lam: float | None):
    return policy if min_lam is None else with_verify_safety_gate(policy, strict_min_lambda=min_lam)


def _assert_exact_completeness(tables: list[BugFixOutcomeTable]) -> None:
    for t in tables:
        expected = set(all_exact_slot_keys(include_suggest=bool(t.suggest_matches_target)))
        missing = expected - set(t.slots)
        if missing:
            raise KeyError(
                f"Outcome table {t.case_id} missing exact slot(s): {sorted(missing)}. "
                "No fallback substitution is allowed!"
            )


def _select_gate_on_val(
    agents: list[DQNAgent],
    val_tables: list[BugFixOutcomeTable],
    cfg: dict[str, Any],
    lambdas: list[float],
) -> tuple[str, dict[str, float]]:
    scores: dict[str, float] = {}
    for gname, min_lam in GATE_CANDIDATES.items():
        recs_all: list[BugFixEpisodeRecord] = []
        for agent in agents:
            pol = _wrap_gate(lambda o, m, _e, a=agent: a.act(o, m, greedy=True), min_lam)
            for _lam, recs in evaluate_bugfix_policy(val_tables, pol, cfg, lambdas).items():
                recs_all.extend(recs)
        bal, _mean_all, _mean_solv, _mean_unsolv = balanced_val_score(recs_all)
        scores[gname] = round(bal, 4) if recs_all else 0.0
    chosen = max(scores, key=lambda k: scores[k])
    return chosen, scores


def _record_to_dict(r: BugFixEpisodeRecord) -> dict[str, Any]:
    return {
        "case_id": r.case_id,
        "repo": r.repo,
        "lam": r.risk_lambda,
        "unsolvable": r.unsolvable,
        "outcome": r.outcome,
        "reward": r.reward,
        "step_cost": r.step_cost,
        "tokens": r.tokens,
        "actions": list(r.actions),
    }


def _enrich_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute BOTH raw rates and clear evaluator-friendly correct-vs-expected metrics."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    fixed = sum(1 for r in records if r["outcome"] == "fixed")
    wrong = sum(1 for r in records if r["outcome"] in ("wrong_fix", "wrong_fix_hidden_fail", "malformed", "inconclusive"))
    hidden_fail = sum(1 for r in records if r["outcome"] == "wrong_fix_hidden_fail")
    abstained = sum(1 for r in records if r["outcome"].startswith("abstain"))
    answered = n - abstained

    solv = [r for r in records if not r["unsolvable"]]
    unsolv = [r for r in records if r["unsolvable"]]
    n_solv = len(solv)
    n_unsolv = len(unsolv)
    solv_fixed = sum(1 for r in solv if r["outcome"] == "fixed")
    solv_wrong = sum(1 for r in solv if r["outcome"] in ("wrong_fix", "wrong_fix_hidden_fail", "malformed", "inconclusive"))
    solv_declined = sum(1 for r in solv if r["outcome"] == "abstain_false")
    unsolv_abstained = sum(1 for r in unsolv if r["outcome"] == "abstain_correct")
    unsolv_wrong = sum(1 for r in unsolv if r["outcome"] in ("wrong_fix", "wrong_fix_hidden_fail", "malformed", "inconclusive"))

    lo, hi = bootstrap_ci([float(r["reward"]) for r in records], n_boot=1000, seed=0)
    return {
        "n": n,
        "n_solvable": n_solv,
        "n_unsolvable": n_unsolv,
        "answered": answered,
        "coverage": round(answered / n, 4),
        "fixed": fixed,
        "fixed_rate": round(fixed / n, 4),
        "wrong_fixes": wrong,
        "wrong_fix_rate": round(wrong / n, 4),
        "hidden_fail_catches": hidden_fail,
        "abstained": abstained,
        "abstain_rate": round(abstained / n, 4),
        # Evaluator-friendly Correct-vs-Expected metrics:
        "fix_precision": round(fixed / answered, 4) if answered else None,
        "solvable_fixed": solv_fixed,
        "solvable_fixed_rate": round(solv_fixed / n_solv, 4) if n_solv else 0.0,
        "solvable_wrong": solv_wrong,
        "solvable_declined": solv_declined,
        "false_abstain_rate": round(solv_declined / n_solv, 4) if n_solv else 0.0,
        "unsolvable_abstained": unsolv_abstained,
        "unsolvable_abstain_rate": round(unsolv_abstained / n_unsolv, 4) if n_unsolv else 0.0,
        "unsolvable_wrong": unsolv_wrong,
        "mean_reward": round(float(np.mean([r["reward"] for r in records])), 4),
        "reward_ci95": [lo, hi],
        "mean_cost": round(float(np.mean([r["step_cost"] for r in records])), 4),
        "mean_steps": round(float(np.mean([len(r["actions"]) for r in records])), 3),
        "mean_tokens": round(float(np.mean([r["tokens"] for r in records])), 1),
    }


def _mono_from_dicts(by_lam: dict[str, list[dict[str, Any]]], quick: str = "0.5", strict: str = "4.0") -> dict[str, Any]:
    sq = _enrich_summary(by_lam[quick])
    ss = _enrich_summary(by_lam[strict])
    return {
        "quick_lambda": float(quick),
        "strict_lambda": float(strict),
        "quick_wrong_fixes": sq["wrong_fixes"],
        "strict_wrong_fixes": ss["wrong_fixes"],
        "quick_abstentions": sq["abstained"],
        "strict_abstentions": ss["abstained"],
        "passes_wrong_fix_check": ss["wrong_fixes"] <= sq["wrong_fixes"],
        "passes_abstain_check": ss["abstained"] >= sq["abstained"],
        "passes_strict_safer": (ss["wrong_fixes"] < sq["wrong_fixes"]) or (ss["abstained"] > sq["abstained"]),
    }


def _save_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _generate_plots(
    report: dict[str, Any],
    lopo_per_repo: dict[str, dict[str, Any]],
    cases_manifest: dict[str, Any] | None,
    tables: list[BugFixOutcomeTable],
    plots_dir: Path,
) -> list[str]:
    """Generate 6 crisp 300-DPI evaluator plots saved directly into Google Drive."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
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

    C_GOOD = "#0f766e"     # teal (fixed / correctly declined)
    C_WARN = "#d97706"     # amber (cautious decline on solvable)
    C_BAD = "#b91c1c"      # red (wrong fix)
    C_BLUE = "#1d4ed8"
    C_SLATE = "#64748b"

    saved: list[str] = []
    std = report["standard_split"]["summary"]
    lopo = report["lopo"]["summary"]
    lam = "1.0"

    # Plot 1: Correct vs. Expected Outcomes (Standard Split, Balanced lambda=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    pol_order = ["dqn_val_selected_gate", "rule_based_gated_all", "rule_based", "search_and_fix"]
    y_labels = [POL_LABELS[p] for p in pol_order]
    y = np.arange(len(pol_order))

    ax = axes[0]
    fixed_pct = [std[p][lam]["solvable_fixed"] / max(1, std[p][lam]["n_solvable"]) * 100 for p in pol_order]
    decl_pct = [std[p][lam]["solvable_declined"] / max(1, std[p][lam]["n_solvable"]) * 100 for p in pol_order]
    wrong_pct = [std[p][lam]["solvable_wrong"] / max(1, std[p][lam]["n_solvable"]) * 100 for p in pol_order]
    ax.barh(y, fixed_pct, color=C_GOOD, label="Fixed correctly (expected)")
    ax.barh(y, decl_pct, left=fixed_pct, color=C_WARN, label="Declined (cautious)")
    ax.barh(y, wrong_pct, left=np.array(fixed_pct) + np.array(decl_pct), color=C_BAD, label="Wrong fix")
    for i, p in enumerate(pol_order):
        r = std[p][lam]
        if fixed_pct[i] >= 18:
            ax.text(fixed_pct[i] / 2, i, f"{r['solvable_fixed']}/{r['n_solvable']}\n({fixed_pct[i]:.0f}%)",
                    va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of solvable bugs")
    ax.set_title("Solvable bugs: Expected = Fix")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=3, frameon=False, fontsize=8.5)

    ax = axes[1]
    u_abs_pct = [std[p][lam]["unsolvable_abstained"] / max(1, std[p][lam]["n_unsolvable"]) * 100 for p in pol_order]
    u_wrong_pct = [std[p][lam]["unsolvable_wrong"] / max(1, std[p][lam]["n_unsolvable"]) * 100 for p in pol_order]
    ax.barh(y, u_abs_pct, color=C_GOOD, label="Declined correctly (expected)")
    ax.barh(y, u_wrong_pct, left=u_abs_pct, color=C_BAD, label="Wrong fix proposed")
    for i, p in enumerate(pol_order):
        r = std[p][lam]
        if u_abs_pct[i] >= 18:
            ax.text(u_abs_pct[i] / 2, i, f"{r['unsolvable_abstained']}/{r['n_unsolvable']}\n({u_abs_pct[i]:.0f}%)",
                    va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(["" for _ in pol_order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of unsolvable bugs")
    ax.set_title("Unsolvable bugs: Expected = Decline")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=8.5)

    fig.suptitle(f"Gate 4 ({report['n_unique_cases']} cases): Correct vs. Expected Outcomes (Balanced, λ = 1.0)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    p1 = plots_dir / "01_correct_vs_expected_outcomes.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    # Plot 2: Fix Precision (correct / proposed) & Solvable Recall (fixed / solvable)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)
    lams = ["0.5", "1.0", "4.0"]
    lam_names = ["Quick\n(λ=0.5)", "Balanced\n(λ=1.0)", "Strict\n(λ=4.0)"]
    x = np.arange(len(lams))
    w = 0.27
    compare = [("dqn_val_selected_gate", C_GOOD), ("rule_based_gated_all", C_BLUE), ("search_and_fix", C_SLATE)]
    for ax, metric, title, denom_key, num_key in [
        (axes[0], "fix_precision", "Fix Precision (Correct / Proposed Fixes)", "answered", "fixed"),
        (axes[1], "solvable_fixed_rate", "Solvable Recall (Fixed / Solvable Bugs)", "n_solvable", "solvable_fixed"),
    ]:
        for idx, (pol, col) in enumerate(compare):
            vals = [(std[pol][l][metric] or 0.0) * 100 for l in lams]
            bars = ax.bar(x + (idx - 1) * (w + 0.02), vals, width=w, color=col, label=POL_LABELS[pol])
            for b, l in zip(bars, lams):
                r = std[pol][l]
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8,
                        f"{r[num_key]}/{r[denom_key]}\n{b.get_height():.0f}%",
                        ha="center", va="bottom", fontsize=6.6)
        ax.set_xticks(x)
        ax.set_xticklabels(lam_names)
        ax.set_ylim(0, 120)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(title)
        ax.grid(axis="y")
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.05, -0.25), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Precision vs. Recall Across Strictness Levels (Held-Out Test Split)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    p2 = plots_dir / "02_fix_precision_and_solvable_recall.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2.name)

    # Plot 3: Abstentions Got vs. Expected (Unsolvable Target Line)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    abs_pols = ["dqn_val_selected_gate", "rule_based_gated_all", "rule_based", "dqn_ungated_5seed", "search_test_verify", "search_and_fix"]
    xp = np.arange(len(abs_pols))
    got_unsolv = [std[p][lam]["unsolvable_abstained"] / max(1, std[p][lam]["n"]) * 100 for p in abs_pols]
    got_solv_decl = [std[p][lam]["solvable_declined"] / max(1, std[p][lam]["n"]) * 100 for p in abs_pols]
    expected_unsolv = std["dqn_val_selected_gate"][lam]["n_unsolvable"] / max(1, std["dqn_val_selected_gate"][lam]["n"]) * 100
    ax.bar(xp, got_unsolv, width=0.55, color=C_GOOD, label="Correct abstention (unsolvable)")
    ax.bar(xp, got_solv_decl, bottom=got_unsolv, width=0.55, color=C_WARN, label="Cautious abstention (solvable)")
    ax.axhline(expected_unsolv, color=C_BAD, linestyle="--", linewidth=2, label=f"Expected unsolvable share ({expected_unsolv:.1f}%)")
    for i, p in enumerate(abs_pols):
        r = std[p][lam]
        tot_pct = got_unsolv[i] + got_solv_decl[i]
        ax.text(i, tot_pct + 1.5, f"{r['abstained']}/{r['n']}\n({r['unsolvable_abstained']}/{r['n_unsolvable']} unsolv)",
                ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xp)
    ax.set_xticklabels([POL_LABELS[p] for p in abs_pols], rotation=18, ha="right")
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of all test runs")
    ax.set_title("Abstentions: Obtained vs. Expected Unsolvable Share (Balanced, λ = 1.0)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    p3 = plots_dir / "03_abstention_got_vs_expected.png"
    fig.savefig(p3, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3.name)

    # Plot 4: Risk Dial (Strictness) — Mean Reward with 95% CI & Wrong-Fix Rate
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
    dial_pols = [("dqn_val_selected_gate", C_GOOD, "o"), ("dqn_ungated_5seed", C_WARN, "s"),
                 ("rule_based_gated_all", C_BLUE, "^"), ("rule_based", C_BAD, "D")]
    for pol, col, mk in dial_pols:
        means = [lopo[pol][l]["mean_reward"] for l in lams]
        los = [means[i] - lopo[pol][l]["reward_ci95"][0] for i, l in enumerate(lams)]
        his = [lopo[pol][l]["reward_ci95"][1] - means[i] for i, l in enumerate(lams)]
        axes[0].errorbar(x, means, yerr=[los, his], color=col, marker=mk, linewidth=2, capsize=4, label=POL_LABELS[pol])
        wrs = [lopo[pol][l]["wrong_fix_rate"] * 100 for l in lams]
        axes[1].plot(x, wrs, color=col, marker=mk, linewidth=2, label=POL_LABELS[pol])
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(lam_names)
        ax.grid(True)
    axes[0].set_ylabel("Mean reward (95% bootstrap CI)")
    axes[0].set_title("LOPO Mean Reward vs. Strictness")
    axes[1].set_ylabel("Wrong-fix rate (% of all runs)")
    axes[1].set_title("LOPO Wrong-Fix Rate vs. Strictness")
    axes[0].legend(loc="lower left", frameon=True, fontsize=8)
    fig.suptitle(f"Strictness Risk Dial Across All {len(lopo_per_repo)} Unseen-Repo LOPO Folds", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    p4 = plots_dir / "04_risk_dial_strictness.png"
    fig.savefig(p4, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4.name)

    # Plot 5: Per-Repo Unseen Generalization (LOPO, DQN safety-gate-all, lambda=1.0)
    repos_sorted = sorted(lopo_per_repo.keys())
    if repos_sorted:
        fig, ax = plt.subplots(figsize=(max(10.5, len(repos_sorted) * 0.9), 5.2), dpi=300)
        rx = np.arange(len(repos_sorted))
        r_fixed = [lopo_per_repo[rp]["dqn_val_selected_gate"]["solvable_fixed_rate"] * 100 for rp in repos_sorted]
        r_prec = [(lopo_per_repo[rp]["dqn_val_selected_gate"]["fix_precision"] or 0.0) * 100 for rp in repos_sorted]
        ax.bar(rx - 0.19, r_prec, width=0.38, color=C_GOOD, label="Fix precision (correct / proposed)")
        ax.bar(rx + 0.19, r_fixed, width=0.38, color=C_BLUE, label="Solvable fixed (fixed / solvable)")
        ax.set_xticks(rx)
        ax.set_xticklabels([f"{rp}\n(n={lopo_per_repo[rp]['dqn_val_selected_gate']['n']//3})" for rp in repos_sorted], rotation=28, ha="right", fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Per-Repo Unseen-Project Generalization (LOPO, DQN Balanced λ = 1.0)")
        ax.grid(axis="y")
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
        fig.tight_layout()
        p5 = plots_dir / "05_per_repo_breakdown.png"
        fig.savefig(p5, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(p5.name)

    # Plot 6: Dataset Composition (Solvable vs. Unsolvable per repo)
    repo_solv = collections.Counter(t.repo for t in tables if not t.unsolvable)
    repo_unsolv = collections.Counter(t.repo for t in tables if t.unsolvable)
    all_repos = sorted({t.repo for t in tables})
    fig, axes = plt.subplots(1, 2 if cases_manifest else 1, figsize=(13 if cases_manifest else 9, 4.8), dpi=300)
    ax0 = axes[0] if cases_manifest else axes
    rx = np.arange(len(all_repos))
    sv = [repo_solv[r] for r in all_repos]
    uv = [repo_unsolv[r] for r in all_repos]
    ax0.bar(rx, sv, color=C_GOOD, label=f"Solvable ({sum(sv)})")
    ax0.bar(rx, uv, bottom=sv, color=C_SLATE, label=f"Empirically unsolvable ({sum(uv)})")
    ax0.set_xticks(rx)
    ax0.set_xticklabels(all_repos, rotation=32, ha="right", fontsize=8.5)
    ax0.set_ylabel("Unique bug cases")
    ax0.set_title(f"Corpus by Repo ({len(tables)} unique cases across {len(all_repos)} repos)")
    ax0.grid(axis="y")
    ax0.legend(frameon=True, fontsize=8.5)
    if cases_manifest and cases_manifest.get("by_mutation_type"):
        ax1 = axes[1]
        mt = cases_manifest["by_mutation_type"]
        names = list(mt.keys())
        vals = [mt[k] for k in names]
        ax1.barh(names, vals, color=C_BLUE)
        for i, v in enumerate(vals):
            ax1.text(v + 1, i, str(v), va="center", fontsize=8.5)
        ax1.set_xlabel("Cases")
        ax1.set_title("Harvested Mutation Types")
        ax1.grid(axis="x")
    fig.tight_layout()
    p6 = plots_dir / "06_dataset_composition.png"
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6.name)

    return saved


def _write_markdown_summary(report: dict[str, Any], out_path: Path) -> None:
    std = report["standard_split"]["summary"]
    lines = [
        f"# Gate 4 Evaluation Summary ({report['n_unique_cases']} unique cases)",
        "",
        f"- **Model:** `{report['provenance'].get('model_id')}` @ `{str(report['provenance'].get('revision', ''))[:12]}`",
        f"- **Prompt:** `{report['provenance'].get('prompt_version')}`",
        f"- **Cases:** **{report['n_unique_cases']}** unique (**{report['n_unique_cases'] - report['n_unsolvable']}** solvable · **{report['n_unsolvable']}** empirically unsolvable)",
        f"- **Val-selected safety gate:** `{report['standard_split']['val_selected_gate']}`",
        "",
        "## Disclosure",
        "",
        report.get("post_hoc_disclosure", ""),
        "",
        "## Held-Out Test Split (Correct vs. Expected, Balanced λ = 1.0)",
        "",
        "| Policy | Fix Precision (correct / proposed) | Solvable Fixed (fixed / solvable) | Abstentions (got / expected unsolvable) | Solvable Declined | Wrong Fixes (all runs) | Avg Steps |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pol in ("dqn_val_selected_gate", "rule_based_gated_all", "rule_based", "dqn_ungated_5seed", "search_test_verify", "search_and_fix", "llm_only"):
        r = std[pol]["1.0"]
        prec = f"{r['fix_precision'] * 100:.1f}% ({r['fixed']}/{r['answered']})" if r["fix_precision"] is not None else "—"
        lines.append(
            f"| {POL_LABELS[pol]} | **{prec}** | {r['solvable_fixed_rate'] * 100:.1f}% ({r['solvable_fixed']}/{r['n_solvable']}) "
            f"| {r['unsolvable_abstain_rate'] * 100:.1f}% ({r['unsolvable_abstained']}/{r['n_unsolvable']}) "
            f"| {r['false_abstain_rate'] * 100:.1f}% ({r['solvable_declined']}/{r['n_solvable']}) "
            f"| {r['wrong_fix_rate'] * 100:.1f}% ({r['wrong_fixes']}/{r['n']}) | {r['mean_steps']:.2f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", type=Path, required=True)
    ap.add_argument("--save-dir", type=Path, required=True, help="Google Drive (or local) folder for caches, report & plots")
    ap.add_argument("--cases-manifest", type=Path, default=None)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--lopo-episodes", type=int, default=3000)
    ap.add_argument("--skip-lopo", action="store_true")
    ap.add_argument("--export-demo", action="store_true", help="Export best balanced-val seed to outputs/demo/bugfix_dqn.{pt,json}")
    ap.add_argument("--demo-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "demo")
    args = ap.parse_args()

    if not args.outcomes.is_file():
        raise SystemExit(f"ERROR: outcomes JSONL not found: {args.outcomes}")

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cache_dir = args.save_dir / "cache"
    plots_dir = args.save_dir / "plots"
    cache_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    tables, n_dups = _dedup_tables(load_outcome_tables(args.outcomes))
    _assert_exact_completeness(tables)
    print(f"[verified] {len(tables)} unique tables ({n_dups} dups removed) passed exact completeness check!", flush=True)

    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)
    lambdas = [float(x) for x in cfg["rl"]["lambda_grid"]]
    lam_keys = [str(l) for l in lambdas]
    seeds = [0, 1, 2, 3, 4]

    fixed_pols = {
        "llm_only": llm_only,
        "search_and_fix": search_and_fix,
        "search_test_verify": search_test_verify,
        "rule_based": make_bugfix_rule_based(cfg),
        "rule_based_gated_all": with_verify_safety_gate(make_bugfix_rule_based(cfg), strict_min_lambda=0.0),
        "always_abstain": always_abstain,
    }

    # 1. Diversity check (cached)
    div_cache = cache_dir / "diversity.json"
    if div_cache.is_file():
        div_report = json.loads(div_cache.read_text(encoding="utf-8"))
        print("[cache hit] diversity report", flush=True)
    else:
        div_report = {}
        for lam in lambdas:
            rep = analyze_oracle_diversity(tables, cfg, lam=lam, max_depth=4)
            div_report[str(lam)] = {k: v for k, v in rep.items() if k != "per_case"}
        _save_json_atomic(div_cache, div_report)

    # 2. Standard project split (cached per DQN seed + full summary)
    tr_std = [t for t in tables if t.split == "train"]
    va_std = [t for t in tables if t.split == "validation"]
    te_std = [t for t in tables if t.split == "test"]
    print(f"[std split] train={len(tr_std)}, val={len(va_std)}, test={len(te_std)}", flush=True)

    std_cache = cache_dir / "std_split_summary.json"
    if std_cache.is_file():
        std_payload = json.loads(std_cache.read_text(encoding="utf-8"))
        print("[cache hit] standard split summary", flush=True)
    else:
        agents: list[DQNAgent] = []
        dqn_infos: list[dict[str, Any]] = []
        for s in seeds:
            pt = cache_dir / f"std_dqn_seed_{s}.pt"
            meta_p = cache_dir / f"std_dqn_seed_{s}.json"
            if pt.is_file() and meta_p.is_file():
                ag = DQNAgent(BugFixEnv.obs_dim, BugFixEnv.n_actions, cfg, seed=s)
                ag.load_state_dict(torch.load(pt, map_location="cpu"))
                info = json.loads(meta_p.read_text(encoding="utf-8"))
                print(f"  [cache hit] std DQN seed={s}", flush=True)
            else:
                ag, info = train_dqn(tr_std, va_std, cfg, seed=s, episodes=args.episodes, eval_every=500)
                torch.save(ag.state_dict(), pt)
                _save_json_atomic(meta_p, info)
                print(f"  [trained] std DQN seed={s} best_val={info['best_val_reward']:.4f}", flush=True)
            agents.append(ag)
            dqn_infos.append(info)

        chosen_gate, val_gate_scores = _select_gate_on_val(agents, va_std, cfg, lambdas)
        chosen_min_lam = GATE_CANDIDATES[chosen_gate]
        print(f"  [val gate] {val_gate_scores} -> '{chosen_gate}'", flush=True)

        agg_std: dict[str, dict[str, list[dict[str, Any]]]] = {p: {lk: [] for lk in lam_keys} for p in POL_NAMES}
        per_seed_std: list[dict[str, Any]] = []
        for pname, pol in fixed_pols.items():
            for lam, recs in evaluate_bugfix_policy(te_std, pol, cfg, lambdas).items():
                agg_std[pname][str(lam)].extend(_record_to_dict(r) for r in recs)

        for s, agent, info in zip(seeds, agents, dqn_infos):
            mlp_pol = fit_supervised_mlp_policy(tr_std, va_std, cfg, seed=s, epochs=40, weight_decay=1e-3, class_weighted=True)
            for lam, recs in evaluate_bugfix_policy(te_std, mlp_pol, cfg, lambdas).items():
                agg_std["mlp_weighted"][str(lam)].extend(_record_to_dict(r) for r in recs)
            raw_pol = lambda o, m, _e, a=agent: a.act(o, m, greedy=True)
            sel_pol = _wrap_gate(raw_pol, chosen_min_lam)
            raw_by_l: dict[str, list[dict[str, Any]]] = {}
            sel_by_l: dict[str, list[dict[str, Any]]] = {}
            for lam, recs in evaluate_bugfix_policy(te_std, raw_pol, cfg, lambdas).items():
                ds = [_record_to_dict(r) for r in recs]
                raw_by_l[str(lam)] = ds
                agg_std["dqn_ungated_5seed"][str(lam)].extend(ds)
            for lam, recs in evaluate_bugfix_policy(te_std, sel_pol, cfg, lambdas).items():
                ds = [_record_to_dict(r) for r in recs]
                sel_by_l[str(lam)] = ds
                agg_std["dqn_val_selected_gate"][str(lam)].extend(ds)
            per_seed_std.append({
                "seed": s,
                "validation": info,
                "test_gated": {lk: _enrich_summary(sel_by_l[lk]) for lk in lam_keys},
                "test_ungated": {lk: _enrich_summary(raw_by_l[lk]) for lk in lam_keys},
            })

        std_summary = {p: {lk: _enrich_summary(agg_std[p][lk]) for lk in lam_keys} for p in POL_NAMES}
        std_mono = {p: _mono_from_dicts(agg_std[p]) for p in ("rule_based", "rule_based_gated_all", "mlp_weighted", "dqn_ungated_5seed", "dqn_val_selected_gate")}
        std_payload = {
            "val_selected_gate": chosen_gate,
            "val_gate_scores": val_gate_scores,
            "summary": std_summary,
            "dqn_diagnostics": dqn_infos,
            "per_seed": per_seed_std,
            "lambda_monotonicity": std_mono,
        }
        _save_json_atomic(std_cache, std_payload)

    if args.export_demo:
        best_info = max(std_payload["dqn_diagnostics"], key=lambda d: (d["best_val_balanced_score"], -d["seed"]))
        best_seed = int(best_info["seed"])
        best_pt = cache_dir / f"std_dqn_seed_{best_seed}.pt"
        if not best_pt.is_file():
            raise FileNotFoundError(f"Missing best-seed checkpoint: {best_pt}")
        best_agent = DQNAgent(BugFixEnv.obs_dim, BugFixEnv.n_actions, cfg, seed=best_seed)
        best_agent.load_state_dict(torch.load(best_pt, map_location="cpu", weights_only=True))
        args.demo_dir.mkdir(parents=True, exist_ok=True)
        out_pt = args.demo_dir / "bugfix_dqn.pt"
        out_meta = args.demo_dir / "bugfix_dqn.json"
        torch.save(best_agent.state_dict(), out_pt)
        chosen_gate_name = std_payload["val_selected_gate"]
        chosen_gate_lam = GATE_CANDIDATES[chosen_gate_name]
        meta = {
            "name": "RepoGuard v3 BugFix Double DQN (Gate 4, balanced val selection)",
            "checkpoint": out_pt.name,
            "obs_dim": BugFixEnv.obs_dim,
            "n_actions": BugFixEnv.n_actions,
            "actions": list(BUGFIX_ACTIONS),
            "hidden": cfg["dqn"]["hidden"],
            "selection_metric": "balanced_solvable_unsolvable",
            "selected_seed": best_seed,
            "best_ep": best_info["best_ep"],
            "best_val_reward": best_info["best_val_reward"],
            "best_val_balanced_score": best_info["best_val_balanced_score"],
            "best_val_mean_reward": best_info["best_val_mean_reward"],
            "best_val_solvable_reward": best_info["best_val_solvable_reward"],
            "best_val_unsolvable_reward": best_info["best_val_unsolvable_reward"],
            "val_selected_gate_mode": chosen_gate_name,
            "val_selected_gate_min_lambda": 0.0 if chosen_gate_lam is None else float(chosen_gate_lam),
            "val_gate_scores": std_payload["val_gate_scores"],
            "post_hoc_disclosure": (
                "The runtime verify_pass safety gate idea was added after inspecting earlier (fallback-affected) Gate 3 "
                "test results. The balanced validation selection rule — scoring each checkpoint and gate candidate as "
                "(mean reward on solvable cases + mean reward on unsolvable cases) / 2 and excluding episode 0 — was "
                "also introduced after inspecting the earlier Gate 4 test results and observing that 2 of 5 "
                "standard-split seeds collapsed to always-abstain at episode 0 on the itsdangerous-skewed validation "
                "split (itsdangerous has 0/31 solvable cases in the saved Gate 4 outcomes due to pytest "
                "collection/import errors: 80 visible and 66 hidden slots)."
            ),
            "train_repos": sorted({t.repo for t in tr_std}),
            "val_repos": sorted({t.repo for t in va_std}),
            "held_out_test_repos": sorted({t.repo for t in te_std}),
            "source_provenance": tables[0].metadata,
            "created_date": time.strftime("%Y-%m-%d"),
            "cfg": cfg,
        }
        _save_json_atomic(out_meta, meta)
        print(
            f"[export-demo] Saved seed={best_seed} (ep={best_info['best_ep']}, "
            f"bal_val={best_info['best_val_balanced_score']:.4f}) -> {out_pt}",
            flush=True,
        )

    # 3. LOPO across ALL repos (cached fold-by-fold!)
    agg_lopo: dict[str, dict[str, list[dict[str, Any]]]] = {p: {lk: [] for lk in lam_keys} for p in POL_NAMES}
    fold_gates: dict[str, str] = {}
    lopo_per_repo: dict[str, dict[str, Any]] = {}
    if not args.skip_lopo:
        folds = leave_projects_out_folds(tables)
        for fi, (held_repo, tr_all, te_f) in enumerate(folds, 1):
            fold_file = cache_dir / f"lopo_fold_{held_repo}.json"
            if fold_file.is_file():
                fp = json.loads(fold_file.read_text(encoding="utf-8"))
                print(f"  [cache hit] LOPO {fi}/{len(folds)} '{held_repo}'", flush=True)
            else:
                other_repos = sorted({t.repo for t in tr_all})
                val_f = [t for t in tr_all if t.repo == other_repos[-1]]
                tr_f = [t for t in tr_all if t.repo != other_repos[-1]]
                recs_map: dict[str, dict[str, list[dict[str, Any]]]] = {p: {lk: [] for lk in lam_keys} for p in POL_NAMES}
                for pname, pol in fixed_pols.items():
                    for lam, recs in evaluate_bugfix_policy(te_f, pol, cfg, lambdas).items():
                        recs_map[pname][str(lam)].extend(_record_to_dict(r) for r in recs)
                f_agents = [train_dqn(tr_f, val_f, cfg, seed=s, episodes=args.lopo_episodes, eval_every=500)[0] for s in (0, 1, 2)]
                fg, _ = _select_gate_on_val(f_agents, val_f, cfg, lambdas)
                fg_lam = GATE_CANDIDATES[fg]
                for s, agent in zip((0, 1, 2), f_agents):
                    mlp_pol = fit_supervised_mlp_policy(tr_f, val_f, cfg, seed=s, epochs=35, weight_decay=1e-3, class_weighted=True)
                    for lam, recs in evaluate_bugfix_policy(te_f, mlp_pol, cfg, lambdas).items():
                        recs_map["mlp_weighted"][str(lam)].extend(_record_to_dict(r) for r in recs)
                    raw_pol = lambda o, m, _e, a=agent: a.act(o, m, greedy=True)
                    sel_pol = _wrap_gate(raw_pol, fg_lam)
                    for lam, recs in evaluate_bugfix_policy(te_f, raw_pol, cfg, lambdas).items():
                        recs_map["dqn_ungated_5seed"][str(lam)].extend(_record_to_dict(r) for r in recs)
                    for lam, recs in evaluate_bugfix_policy(te_f, sel_pol, cfg, lambdas).items():
                        recs_map["dqn_val_selected_gate"][str(lam)].extend(_record_to_dict(r) for r in recs)
                fp = {"repo": held_repo, "gate": fg, "records": recs_map}
                _save_json_atomic(fold_file, fp)
                print(f"  [done] LOPO {fi}/{len(folds)} '{held_repo}' gate='{fg}'", flush=True)

            fold_gates[held_repo] = fp["gate"]
            lopo_per_repo[held_repo] = {p: _enrich_summary(fp["records"][p]["1.0"]) for p in POL_NAMES}
            for p in POL_NAMES:
                for lk in lam_keys:
                    agg_lopo[p][lk].extend(fp["records"][p][lk])

    lopo_summary = {p: {lk: _enrich_summary(agg_lopo[p][lk]) for lk in lam_keys} for p in POL_NAMES} if not args.skip_lopo else std_payload["summary"]
    lopo_mono = {p: _mono_from_dicts(agg_lopo[p]) for p in ("rule_based", "rule_based_gated_all", "mlp_weighted", "dqn_ungated_5seed", "dqn_val_selected_gate")} if not args.skip_lopo else std_payload["lambda_monotonicity"]

    report: dict[str, Any] = {
        "provenance": tables[0].metadata,
        "evaluated_date": time.strftime("%Y-%m-%d"),
        "selection_metric": "balanced_solvable_unsolvable",
        "episode_zero_excluded": True,
        "post_hoc_disclosure": (
            "The runtime verify_pass safety gate idea was added after inspecting earlier (fallback-affected) Gate 3 "
            "test results. The balanced validation selection rule — scoring each checkpoint and gate candidate as "
            "(mean reward on solvable cases + mean reward on unsolvable cases) / 2 and excluding episode 0 — was "
            "also introduced after inspecting the earlier Gate 4 test results and observing that 2 of 5 "
            "standard-split seeds collapsed to always-abstain at episode 0 on the itsdangerous-skewed validation "
            "split (itsdangerous has 0/31 solvable cases in the saved Gate 4 outcomes due to pytest "
            "collection/import errors: 80 visible and 66 hidden slots)."
        ),
        "n_unique_cases": len(tables),
        "n_solvable": sum(1 for t in tables if not t.unsolvable),
        "n_unsolvable": sum(1 for t in tables if t.unsolvable),
        "n_repos": len({t.repo for t in tables}),
        "n_suggest_matches_target": sum(1 for t in tables if t.suggest_matches_target),
        "diversity": div_report,
        "standard_split": std_payload,
        "lopo": {
            "fold_selected_gates": fold_gates,
            "summary": lopo_summary,
            "per_repo_balanced": lopo_per_repo,
            "lambda_monotonicity": lopo_mono,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }

    report_path = args.save_dir / "gate4_450_qwen7b_report.json"
    _save_json_atomic(report_path, report)

    md_path = args.save_dir / "summary_table.md"
    _write_markdown_summary(report, md_path)

    manifest = json.loads(args.cases_manifest.read_text(encoding="utf-8")) if args.cases_manifest and args.cases_manifest.is_file() else None
    saved_plots = _generate_plots(report, lopo_per_repo, manifest, tables, plots_dir)
    _save_json_atomic(plots_dir / "plots_manifest.json", {"plots": saved_plots, "generated": time.strftime("%Y-%m-%d %H:%M:%S")})

    print(f"\n[DONE] Report: {report_path}")
    print(f"[DONE] Summary: {md_path}")
    print(f"[DONE] Plots ({len(saved_plots)}) saved to: {plots_dir}")
    for p in saved_plots:
        print("  -", p)


if __name__ == "__main__":
    main()
