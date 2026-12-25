"""Compute supplementary benchmark JSON for rule_based with the verify_pass safety gate.

Reads ``real_outcomes_exact_bugfix-v2_qwen7b.jsonl`` without modifying the committed
``gate3_exact_qwen7b_report.json`` file, and writes ``gate3_exact_rule_gated_supp.json``
under ``repoguard_v2/outputs/bugfix_gate3_exact/``.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from repoguard_v2.bugfix.controller_baselines import make_bugfix_rule_based, with_verify_safety_gate
from repoguard_v2.bugfix.diversity import bootstrap_ci, check_lambda_monotonicity, evaluate_bugfix_policy, summarize_records
from repoguard_v2.bugfix.env import DEFAULT_BUGFIX_CFG
from repoguard_v2.bugfix.outcomes import load_outcome_tables

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3" / "real_outcomes_exact_bugfix-v2_qwen7b.jsonl"
OUT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "bugfix_gate3_exact" / "gate3_exact_rule_gated_supp.json"


def _eval_subset(tables, pol, cfg, lambdas):
    by_l = evaluate_bugfix_policy(tables, pol, cfg, lambdas)
    summary = {}
    for lam, recs in by_l.items():
        s = summarize_records(recs)
        s["reward_ci95"] = list(bootstrap_ci([r.reward for r in recs]))
        summary[str(lam)] = s
    mono = check_lambda_monotonicity(by_l, quick=0.5, strict=4.0)
    return summary, mono


def main() -> None:
    tables = load_outcome_tables(DATA_PATH)
    # Deterministic dedup matching run_gate3_exact_eval.py
    seen = set()
    unique = []
    for t in tables:
        if t.case_id not in seen:
            seen.add(t.case_id)
            unique.append(t)

    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)
    lambdas = [float(x) for x in cfg["rl"]["lambda_grid"]]
    pol = with_verify_safety_gate(make_bugfix_rule_based(cfg), strict_min_lambda=0.0)

    te_std = [t for t in unique if t.split == "test"]
    std_sum, std_mono = _eval_subset(te_std, pol, cfg, lambdas)
    # Rule-based is deterministic & untrained, so LOPO pooled over all 5 repos == evaluating on all 139 tables
    lopo_sum, lopo_mono = _eval_subset(unique, pol, cfg, lambdas)

    payload = {
        "policy": "rule_based_gated_all",
        "description": "Rule-based controller wrapped with verify_pass safety gate at every risk level (min_lambda=0.0), matching the evaluated DQN gate.",
        "generated_date": time.strftime("%Y-%m-%d"),
        "source_provenance": unique[0].metadata,
        "standard_split": {"summary": std_sum, "lambda_monotonicity": std_mono},
        "lopo_5fold": {"summary": lopo_sum, "lambda_monotonicity": lopo_mono},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved supplementary gated rule-based metrics -> {OUT_PATH}")


if __name__ == "__main__":
    main()
