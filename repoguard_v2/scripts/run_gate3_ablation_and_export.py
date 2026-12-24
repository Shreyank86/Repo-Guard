"""Gate 3 follow-up: DQN + hard verify_pass safety gate, class-weighted MLP, and checkpoint export.

Trains ONLY on train/validation projects — test projects (requests, python-tabulate) are
strictly held out for final evaluation and Demo replay.

Exports:
* repoguard_v2/outputs/demo/bugfix_dqn.pt
* repoguard_v2/outputs/demo/bugfix_dqn.json
* repoguard_v2/outputs/bugfix_gate3/gate3_ablation_report.json
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Allow importing sibling script helper cleanly
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_gate3_real_eval import _dedup_tables, _print_table, _summarize_all_lambdas, train_dqn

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
    check_lambda_monotonicity,
    evaluate_bugfix_policy,
    leave_projects_out_folds,
    summarize_records,
)
from repoguard_v2.bugfix.env import BUGFIX_ACTIONS, DEFAULT_BUGFIX_CFG, BugFixEnv
from repoguard_v2.bugfix.outcomes import load_outcome_tables

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3"
OUTCOMES_PATH = DATA_DIR / "real_outcomes_bugfix-v2_qwen7b.jsonl"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "bugfix_gate3"
DEMO_DIR = Path(__file__).resolve().parents[1] / "outputs" / "demo"


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    raw = load_outcome_tables(OUTCOMES_PATH)
    tables, n_dups = _dedup_tables(raw)
    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)
    lambdas = [float(x) for x in cfg["rl"]["lambda_grid"]]
    seeds = [0, 1, 2, 3, 4]

    print(f"[load] {len(tables)} unique real Qwen-7B tables ({n_dups} dup removed)", flush=True)

    # ---------- 1. Standard project split ----------
    tr_std = [t for t in tables if t.split == "train"]
    va_std = [t for t in tables if t.split == "validation"]
    te_std = [t for t in tables if t.split == "test"]

    pol_names = [
        "search_test_verify",
        "rule_based",
        "rule_gated_bal_str",
        "mlp_weighted",
        "dqn_5seed",
        "dqn_gated_all",
        "dqn_gated_bal_str",
        "always_abstain",
    ]
    agg_std: dict[str, dict[float, list]] = {p: {l: [] for l in lambdas} for p in pol_names}

    fixed_pols = {
        "search_test_verify": search_test_verify,
        "rule_based": make_bugfix_rule_based(cfg),
        "rule_gated_bal_str": with_verify_safety_gate(make_bugfix_rule_based(cfg), strict_min_lambda=1.0),
        "always_abstain": always_abstain,
    }
    for pname, pol in fixed_pols.items():
        for lam, recs in evaluate_bugfix_policy(te_std, pol, cfg, lambdas).items():
            agg_std[pname][lam].extend(recs)

    best_agent = None
    best_info: dict[str, Any] = {"best_val_reward": -1e18}
    dqn_infos = []

    for s in seeds:
        mlp_pol = fit_supervised_mlp_policy(tr_std, va_std, cfg, seed=s, epochs=40, weight_decay=1e-3, class_weighted=True)
        for lam, recs in evaluate_bugfix_policy(te_std, mlp_pol, cfg, lambdas).items():
            agg_std["mlp_weighted"][lam].extend(recs)

        agent, info = train_dqn(tr_std, va_std, cfg, seed=s, episodes=4000, eval_every=500)
        dqn_infos.append(info)
        if info["best_val_reward"] > best_info["best_val_reward"]:
            best_info = info
            best_agent = agent

        raw_pol = lambda o, m, _e, a=agent: a.act(o, m, greedy=True)
        gated_all = with_verify_safety_gate(raw_pol, strict_min_lambda=0.0)
        gated_bs = with_verify_safety_gate(raw_pol, strict_min_lambda=1.0)
        for pname, pol in (("dqn_5seed", raw_pol), ("dqn_gated_all", gated_all), ("dqn_gated_bal_str", gated_bs)):
            for lam, recs in evaluate_bugfix_policy(te_std, pol, cfg, lambdas).items():
                agg_std[pname][lam].extend(recs)

    # Save best validation-selected real Qwen-7B DQN checkpoint (never saw test repos!)
    assert best_agent is not None
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = DEMO_DIR / "bugfix_dqn.pt"
    torch.save(best_agent.state_dict(), ckpt_path)
    meta = {
        "name": "RepoGuard v3 BugFix Double DQN",
        "checkpoint": ckpt_path.name,
        "obs_dim": BugFixEnv.obs_dim,
        "n_actions": BugFixEnv.n_actions,
        "actions": list(BUGFIX_ACTIONS),
        "hidden": cfg["dqn"]["hidden"],
        "selected_seed": best_info["seed"],
        "best_val_reward": best_info["best_val_reward"],
        "best_ep": best_info["best_ep"],
        "train_repos": sorted({t.repo for t in tr_std}),
        "val_repos": sorted({t.repo for t in va_std}),
        "held_out_test_repos": sorted({t.repo for t in te_std}),
        "source_provenance": tables[0].metadata,
        "created_date": time.strftime("%Y-%m-%d"),
        "default_gate_min_lambda": 1.0,
        "cfg": cfg,
    }
    (DEMO_DIR / "bugfix_dqn.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[saved] best val DQN (seed={best_info['seed']}, val={best_info['best_val_reward']}) -> {ckpt_path}", flush=True)

    std_summary = _summarize_all_lambdas(agg_std, lambdas)
    for lam_s in ("0.5", "1.0", "4.0"):
        _print_table("STANDARD TEST (unseen: requests + python-tabulate)", std_summary, lam_s)

    std_mono = {
        p: check_lambda_monotonicity(agg_std[p], quick=0.5, strict=4.0)
        for p in ("rule_based", "mlp_weighted", "dqn_5seed", "dqn_gated_all", "dqn_gated_bal_str")
    }
    print("\n=== STANDARD SPLIT RISK DIAL (Quick 0.5 vs Strict 4.0) ===")
    for p, m in std_mono.items():
        print(f"  {p:20s}: wrong {m['quick_wrong_fixes']}->{m['strict_wrong_fixes']}, abstain {m['quick_abstentions']}->{m['strict_abstentions']} | safer={m['passes_strict_safer']}")

    # ---------- 2. 5-fold Leave-One-Project-Out ----------
    print("\n=== 5-FOLD LOPO (3 seeds/fold) ===", flush=True)
    folds = leave_projects_out_folds(tables)
    agg_lopo: dict[str, dict[float, list]] = {p: {l: [] for l in lambdas} for p in pol_names}

    for held_repo, tr_all, te_f in folds:
        other_repos = sorted({t.repo for t in tr_all})
        val_f = [t for t in tr_all if t.repo == other_repos[-1]]
        tr_f = [t for t in tr_all if t.repo != other_repos[-1]]
        print(f"  Fold holdout='{held_repo}' (train={len(tr_f)}, val={len(val_f)}, test={len(te_f)})", flush=True)

        for pname, pol in fixed_pols.items():
            for lam, recs in evaluate_bugfix_policy(te_f, pol, cfg, lambdas).items():
                agg_lopo[pname][lam].extend(recs)

        for s in (0, 1, 2):
            mlp_pol = fit_supervised_mlp_policy(tr_f, val_f, cfg, seed=s, epochs=35, weight_decay=1e-3, class_weighted=True)
            for lam, recs in evaluate_bugfix_policy(te_f, mlp_pol, cfg, lambdas).items():
                agg_lopo["mlp_weighted"][lam].extend(recs)

            agent, _info = train_dqn(tr_f, val_f, cfg, seed=s, episodes=3000, eval_every=500)
            raw_pol = lambda o, m, _e, a=agent: a.act(o, m, greedy=True)
            gated_all = with_verify_safety_gate(raw_pol, strict_min_lambda=0.0)
            gated_bs = with_verify_safety_gate(raw_pol, strict_min_lambda=1.0)
            for pname, pol in (("dqn_5seed", raw_pol), ("dqn_gated_all", gated_all), ("dqn_gated_bal_str", gated_bs)):
                for lam, recs in evaluate_bugfix_policy(te_f, pol, cfg, lambdas).items():
                    agg_lopo[pname][lam].extend(recs)

    lopo_summary = _summarize_all_lambdas(agg_lopo, lambdas)
    for lam_s in ("0.5", "1.0", "4.0"):
        _print_table("5-FOLD LOPO POOLED UNSEEN-REPO RESULTS", lopo_summary, lam_s)

    lopo_mono = {
        p: check_lambda_monotonicity(agg_lopo[p], quick=0.5, strict=4.0)
        for p in ("rule_based", "mlp_weighted", "dqn_5seed", "dqn_gated_all", "dqn_gated_bal_str")
    }
    print("\n=== LOPO RISK DIAL (Quick 0.5 vs Strict 4.0) ===")
    for p, m in lopo_mono.items():
        print(f"  {p:20s}: wrong {m['quick_wrong_fixes']}->{m['strict_wrong_fixes']}, abstain {m['quick_abstentions']}->{m['strict_abstentions']} | safer={m['passes_strict_safer']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "provenance": tables[0].metadata,
        "evaluated_date": time.strftime("%Y-%m-%d"),
        "n_unique_cases": len(tables),
        "exported_checkpoint": str(ckpt_path.relative_to(Path(__file__).resolve().parents[1])),
        "checkpoint_meta": {k: v for k, v in meta.items() if k != "cfg"},
        "standard_split": {
            "summary": std_summary,
            "dqn_diagnostics": dqn_infos,
            "lambda_monotonicity": std_mono,
        },
        "lopo_5fold": {
            "summary": lopo_summary,
            "lambda_monotonicity": lopo_mono,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_file = OUT_DIR / "gate3_ablation_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] saved -> {out_file} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
