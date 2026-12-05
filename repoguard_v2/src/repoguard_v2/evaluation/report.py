"""Turn results_test.csv + training histories into report.md and figures."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from repoguard_v2.evaluation.metrics import aurc  # noqa: E402

KEY = ["coverage", "accuracy_answered", "answer_accuracy", "hallucination_rate", "unsupported_rate",
       "false_abstention_rate", "appropriate_abstention_rate", "evidence_faithfulness", "claim_verification_rate",
       "refuted_claim_rate", "mean_reward", "mean_tokens", "mean_steps"]


def _f(x: str) -> float | None:
    return None if x in ("", "None") else float(x)


def _agg(rows: list[dict]) -> dict[str, tuple[float | None, float | None]]:
    """mean and std over seeds for each metric (std None for single-seed policies)."""
    out = {}
    for k in KEY:
        vals = [_f(r[k]) for r in rows if _f(r[k]) is not None]
        out[k] = (statistics.fmean(vals) if vals else None, statistics.stdev(vals) if len(vals) > 1 else None)
    return out


def _cell(mean_std: tuple[float | None, float | None], pct: bool) -> str:
    m, s = mean_std
    if m is None:
        return "N/A"
    if pct:
        return f"{100 * m:.1f}" + (f" ± {100 * s:.1f}" if s is not None else "")
    return f"{m:.3f}" + (f" ± {s:.3f}" if s is not None else "")


def write_report(run: Path) -> Path:
    rows = list(csv.DictReader((run / "results_test.csv").open(encoding="utf-8")))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    by = defaultdict(list)
    for r in rows:
        by[(r["policy"], float(r["lambda"]))].append(r)
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    lambdas = sorted({float(r["lambda"]) for r in rows})
    gen = manifest.get("generator")
    sim = manifest.get("generator_is_simulated")
    md = [f"# Results: {manifest['experiment_id']}", "",
          f"* Generator: `{gen}`" + ("  **(SIMULATED generator, not a real LLM — see docs/limitations.md)**" if sim else ""),
          f"* Splits (questions): {manifest.get('splits')}; test repositories never used for training or selection.",
          f"* RL seeds: {manifest.get('seeds')}; ablation seeds: {manifest.get('ablation_seeds')}. "
          "RL cells show mean ± std over seeds; percentages are of the stated denominators (see `*_den` columns in results_test.csv).",
          f"* Git: {manifest['git']}", ""]
    for lam in lambdas:
        md += [f"## Test split, lambda = {lam}", "",
               "| policy | coverage % | acc. answered % | answer acc. % | halluc. % | unsupported % | false abst. % | approp. abst. % | faithfulness % | reward | tokens | steps |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in policies:
            a = _agg(by[(p, lam)])
            md.append(f"| {p} | " + " | ".join([
                _cell(a["coverage"], True), _cell(a["accuracy_answered"], True), _cell(a["answer_accuracy"], True),
                _cell(a["hallucination_rate"], True), _cell(a["unsupported_rate"], True),
                _cell(a["false_abstention_rate"], True), _cell(a["appropriate_abstention_rate"], True),
                _cell(a["evidence_faithfulness"], True), _cell(a["mean_reward"], False),
                _cell(a["mean_tokens"], False), _cell(a["mean_steps"], False)]) + " |")
        md.append("")

    # risk-coverage curves and AURC
    fig, ax = plt.subplots(figsize=(7, 5))
    md += ["## Risk–coverage summary (AURC over the lambda grid; lower is better)", "",
           "AURC is N/A for policies whose coverage does not change with lambda (single operating point); "
           "it is only comparable between policies spanning similar coverage ranges.", "",
           "| policy | AURC | coverage range | hallucination range |", "|---|---|---|---|"]
    for p in policies:
        pts = []
        for lam in lambdas:
            a = _agg(by[(p, lam)])
            pts.append((a["coverage"][0], a["hallucination_rate"][0]))
        area = aurc(pts)
        cov = [c for c, _ in pts if c is not None]
        hal = [h for _, h in pts if h is not None]
        md.append(f"| {p} | {'N/A' if area is None else f'{area:.4f}'} | "
                  f"{min(cov):.2f}–{max(cov):.2f} | " + (f"{min(hal):.2f}–{max(hal):.2f}" if hal else "N/A") + " |")
        if not p.startswith("ablation"):
            ok = [(c, h) for c, h in pts if c is not None and h is not None]
            if ok:
                ax.plot([c for c, _ in ok], [h for _, h in ok], marker="o", label=p)
    ax.set_xlabel("coverage (answered / questions)")
    ax.set_ylabel("hallucination rate (of answered)")
    ax.set_title("Risk–coverage on test (points = lambda grid)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run / "risk_coverage.png", dpi=130)
    plt.close(fig)
    md += ["", "![risk-coverage](risk_coverage.png)", ""]

    hist_path = run / "training_histories.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        md += ["## Training (validation split, greedy policy)", "",
               "| run | untrained ctrl-ABSTAIN share | final ctrl-ABSTAIN share | best val reward | collapse flagged at any eval |",
               "|---|---|---|---|---|"]
        for name, h in hist.items():
            md.append(f"| {name} | {h[0]['controller_abstain_share']:.2f} | {h[-1]['controller_abstain_share']:.2f} | "
                      f"{max(x['mean_reward'] for x in h):.3f} | {any(x['always_abstain_collapse'] for x in h[1:])} |")
            if not name.startswith("ablation"):
                axes[0].plot([x["episode"] for x in h], [x["mean_reward"] for x in h], label=name, lw=1)
                axes[1].plot([x["episode"] for x in h], [x["controller_abstain_share"] for x in h], label=name, lw=1)
        axes[0].set_title("validation mean reward")
        axes[1].set_title("validation share of controller ABSTAIN")
        for a in axes:
            a.set_xlabel("training episode")
        axes[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(run / "training_curves.png", dpi=130)
        plt.close(fig)
        md += ["", "![training](training_curves.png)", ""]
    out = run / "report.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return out
