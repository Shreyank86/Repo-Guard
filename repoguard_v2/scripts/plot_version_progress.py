"""Generate the cross-version RepoGuard progression figure (00_version_progress.png).

Reads actual recorded JSON artifacts from Gate 1, Gate 3 (legacy & exact), and
Gate 4 (initial & balanced) before older artifacts are archived via .gitignore.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "repoguard_v2" / "outputs" / "bugfix_gate4_450_balanced" / "plots" / "00_version_progress.png"

C_TEAL = "#0f766e"
C_BLUE = "#1d4ed8"
C_AMBER = "#d97706"
C_RED = "#b91c1c"
C_SLATE = "#64748b"
C_DARK = "#0f172a"
C_MUTED = "#475569"


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafc",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.8,
        "savefig.facecolor": "white",
    })

    g1_v1 = json.loads((ROOT / "repoguard_v2/data/bugfix_generations/gate1_leaderboard.json").read_text(encoding="utf-8"))
    g1_v2 = json.loads((ROOT / "repoguard_v2/data/bugfix_generations/gate1_leaderboard_bugfix-v2.json").read_text(encoding="utf-8"))
    g3_old = json.loads((ROOT / "repoguard_v2/outputs/bugfix_gate3/gate3_real_qwen7b_report.json").read_text(encoding="utf-8"))
    g3_ex = json.loads((ROOT / "repoguard_v2/outputs/bugfix_gate3_exact/gate3_exact_qwen7b_report.json").read_text(encoding="utf-8"))
    g3_supp = json.loads((ROOT / "repoguard_v2/outputs/bugfix_gate3_exact/gate3_exact_rule_gated_supp.json").read_text(encoding="utf-8"))
    g4_old = json.loads((ROOT / "repoguard_v2/outputs/bugfix_gate4_450/gate4_450_qwen7b_report.json").read_text(encoding="utf-8"))
    g4_new = json.loads((ROOT / "repoguard_v2/outputs/bugfix_gate4_450_balanced/gate4_450_qwen7b_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.28, 1.12]})
    fig.subplots_adjust(wspace=0.26)

    # Panel A: Gate 1 — Base LLM & Prompt Engineering (n=32 pilot bugs)
    ax = axes[0]
    g1_labels = ["Qwen-3B\n(v1 prompt)", "Qwen-7B\n(v1 prompt)", "Qwen-7B\n(bugfix-v2)"]
    g1_rows = [g1_v1[0], g1_v1[1], g1_v2[0]]
    fixed_pct = [r["fixed_rate"] * 100 for r in g1_rows]
    malf_pct = [r["malformed"] / r["n"] * 100 for r in g1_rows]
    x = np.arange(len(g1_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, fixed_pct, width=w, color=C_TEAL, label="Fixed (%)")
    b2 = ax.bar(x + w / 2, malf_pct, width=w, color=C_RED, label="Malformed (%)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%",
                ha="center", va="bottom", fontsize=8.3, color=C_RED)
    ax.set_xticks(x)
    ax.set_xticklabels(g1_labels, fontsize=8.8)
    ax.set_ylim(0, 68)
    ax.set_ylabel("Percentage of 32 pilot bugs (%)")
    ax.set_title("A. Generator & Prompt Scaling\n(Gate 1, n = 32 bugs)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True, fontsize=8.2)

    # Panel B: Standard Held-Out Test Split — DQN Mean Reward & Wrong-Fix Rate (Balanced lambda=1.0)
    ax = axes[1]
    stages = [
        ("Gate 3\n(legacy*)", g3_old["standard_split"]["summary"]["dqn_5seed"]["1.0"], C_SLATE, "//"),
        ("Gate 3\nExact\n(5 repos)", g3_ex["standard_split"]["summary"]["dqn_val_selected_gate"]["1.0"], "#0284c7", ""),
        ("Gate 4\nInitial\n(raw val)", g4_old["standard_split"]["summary"]["dqn_val_selected_gate"]["1.0"], C_AMBER, ""),
        ("Gate 4\nBalanced\n(latest)", g4_new["standard_split"]["summary"]["dqn_val_selected_gate"]["1.0"], C_TEAL, ""),
    ]
    sx = np.arange(len(stages))
    rews = [r["mean_reward"] for _, r, _, _ in stages]
    bars = []
    for i, (lbl, r, col, hatch) in enumerate(stages):
        bar = ax.bar(i, r["mean_reward"], width=0.58, color=col, hatch=hatch,
                     edgecolor=C_DARK if i == 3 else ("#475569" if hatch else "none"),
                     linewidth=1.3 if i == 3 else 0.7)
        bars.append(bar[0])
        wf = r["wrong_fix_rate"] * 100
        ax.text(
            i, r["mean_reward"] + 0.012,
            f"{r['mean_reward']:+.3f}\nwrong: {wf:.1f}%\n{r['mean_steps']:.1f} steps",
            ha="center", va="bottom", fontsize=7.9, color=C_DARK,
            fontweight="bold" if i == 3 else "normal",
        )
    ax.set_xticks(sx)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.5)
    ax.set_ylim(0, 0.39)
    ax.set_ylabel("Mean episode reward (λ = 1.0)")
    ax.set_title("B. DQN Controller Progression\n(Held-Out Test Split, Balanced λ = 1.0)")
    ax.grid(axis="y")

    # Panel C: Unseen-Repo LOPO — DQN vs Rule-based (gate=all) across corpus scale (lambda=1.0)
    ax = axes[2]
    lopo_stages = [
        ("Gate 3 Exact\n(5 repos,\n139 cases)",
         g3_ex["lopo_5fold"]["summary"]["dqn_val_selected_gate"]["1.0"]["mean_reward"],
         g3_supp["lopo_5fold"]["summary"]["1.0"]["mean_reward"]),
        ("Gate 4 Initial\n(14 repos,\n411 cases)",
         g4_old["lopo"]["summary"]["dqn_val_selected_gate"]["1.0"]["mean_reward"],
         g4_old["lopo"]["summary"]["rule_based_gated_all"]["1.0"]["mean_reward"]),
        ("Gate 4 Balanced\n(14 repos,\n411 cases)",
         g4_new["lopo"]["summary"]["dqn_val_selected_gate"]["1.0"]["mean_reward"],
         g4_new["lopo"]["summary"]["rule_based_gated_all"]["1.0"]["mean_reward"]),
    ]
    lx = np.arange(len(lopo_stages))
    lw = 0.35
    dqn_r = [s[1] for s in lopo_stages]
    rb_r = [s[2] for s in lopo_stages]
    ld = ax.bar(lx - lw / 2, dqn_r, width=lw, color=C_TEAL, label="DQN (val-selected gate)")
    lr = ax.bar(lx + lw / 2, rb_r, width=lw, color=C_BLUE, label="Rule-based (gate=all)")
    for b in ld:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():+.3f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)
    for b in lr:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():+.3f}",
                ha="center", va="bottom", fontsize=8.0, color=C_BLUE)
    ax.set_xticks(lx)
    ax.set_xticklabels([s[0] for s in lopo_stages], fontsize=8.4)
    ax.set_ylim(0, 0.34)
    ax.set_ylabel("Mean episode reward (λ = 1.0)")
    ax.set_title("C. Unseen-Repo LOPO vs. Rule-Based\n(Scaling 5 → 14 Repos, Balanced λ = 1.0)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=True, fontsize=7.9)

    fig.suptitle("RepoGuard v3 Evolution Across Benchmarks (Measured Real Qwen2.5-Coder Results)",
                 fontsize=14.2, fontweight="bold", y=1.01)
    fig.text(
        0.5, -0.03,
        "*Gate 3 (legacy) used replay fallback substitution and is superseded (shown for historical trace only; do not cite as headline). "
        "Note: verify_pass safety gate (Gate 3 Exact) and balanced val selection + ep-0 exclusion (Gate 4 Balanced) were introduced post-hoc after inspecting prior test failures.",
        ha="center", fontsize=8.1, color=C_MUTED,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
