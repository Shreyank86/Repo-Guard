"""Strict Gate 3 evaluation on EXACT ZERO-FALLBACK real Qwen-7B outcomes.

Safeguards:
1. REFUSES to run unless ``real_outcomes_exact_bugfix-v2_qwen7b.jsonl`` exists.
2. Runs an exhaustive completeness check verifying every exact reachable slot exists
   with zero fallbacks before training or evaluating anything.
3. Selects safety-gate threshold (none / strict_only / bal_str / all) STRICTLY on
   ``train`` + ``validation`` projects — NEVER peeking at test projects!
4. Explicitly discloses that the runtime ``verify_pass`` safety gate idea was motivated
   after seeing earlier Gate 3 test results.
5. Saves validation-selected ``bugfix_dqn.pt`` + ``bugfix_dqn.json`` + honest report JSON.
"""

from __future__ import annotations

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
    analyze_oracle_diversity,
    check_lambda_monotonicity,
    evaluate_bugfix_policy,
    leave_projects_out_folds,
    summarize_records,
)
from repoguard_v2.bugfix.env import BUGFIX_ACTIONS, DEFAULT_BUGFIX_CFG, BugFixEnv
from repoguard_v2.bugfix.outcomes import (
    BugFixOutcomeTable,
    all_exact_slot_keys,
    load_outcome_tables,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3"
EXACT_OUTCOMES = DATA_DIR / "real_outcomes_exact_bugfix-v2_qwen7b.jsonl"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "bugfix_gate3_exact"
DEMO_DIR = Path(__file__).resolve().parents[1] / "outputs" / "demo"

GATE_CANDIDATES: dict[str, float | None] = {
    "none": None,
    "strict_only": 4.0,
    "bal_str": 1.0,
    "all": 0.0,
}


def _wrap_gate(policy, min_lam: float | None):
    return policy if min_lam is None else with_verify_safety_gate(policy, strict_min_lambda=min_lam)


def _assert_exact_completeness(tables: list[BugFixOutcomeTable]) -> None:
    for t in tables:
        expected = set(all_exact_slot_keys(include_suggest=bool(t.suggest_matches_target)))
        missing = expected - set(t.slots)
        if missing:
            raise KeyError(
                f"Outcome table {t.case_id} is missing exact slot(s): {sorted(missing)}. "
                "Run colab_step4_backfill_exact.ipynb first — no fallback allowed!"
            )


def _select_gate_on_train_val(
    agents: list,
    val_tables: list[BugFixOutcomeTable],
    cfg: dict[str, Any],
    lambdas: list[float],
) -> tuple[str, dict[str, float]]:
    """Choose safety-gate mode strictly on validation projects (never test!)."""
    scores: dict[str, float] = {}
    for gname, min_lam in GATE_CANDIDATES.items():
        rewards = []
        for agent in agents:
            pol = _wrap_gate(lambda o, m, _e, a=agent: a.act(o, m, greedy=True), min_lam)
            for lam, recs in evaluate_bugfix_policy(val_tables, pol, cfg, lambdas).items():
                rewards.extend(r.reward for r in recs)
        scores[gname] = round(float(np.mean(rewards)), 4)
    chosen = max(scores, key=lambda k: scores[k])
    return chosen, scores


def main() -> None:
    if not EXACT_OUTCOMES.is_file():
        raise SystemExit(
            f"ERROR: Exact zero-fallback outcomes file not found:\n  {EXACT_OUTCOMES}\n"
            "Run repoguard_v2/notebooks/colab_step4_backfill_exact.ipynb on Colab first "
            "and place the downloaded file in repoguard_v2/data/bugfix_v3/."
        )

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    tables, n_dups = _dedup_tables(load_outcome_tables(EXACT_OUTCOMES))
    _assert_exact_completeness(tables)
    print(f"[verified] {len(tables)} unique tables ({n_dups} dup removed) passed exact completeness check!")
    print(f"[provenance] {tables[0].metadata}")

    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)
    lambdas = [float(x) for x in cfg["rl"]["lambda_grid"]]
    seeds = [0, 1, 2, 3, 4]

    # 1. Exact diversity check
    print("\n=== EXACT ZERO-FALLBACK DIVERSITY ===")
    div_report = {}
    for lam in lambdas:
        rep = analyze_oracle_diversity(tables, cfg, lam=lam, max_depth=4)
        div_report[str(lam)] = {k: v for k, v in rep.items() if k != "per_case"}
        print(
            f"  lambda={lam}: distinct={rep['n_distinct_oracle_sequences']}, "
            f"top_share={rep['top_sequence_share']:.1%}, "
            f"oracle={rep['oracle_mean_reward']:.3f} vs best_fixed={rep['best_fixed_reward']:.3f} "
            f"(gap=+{rep['oracle_minus_best_fixed']:.3f}) | diverse={rep['gate2_diverse']}"
        )
        print(f"    top sequences: {list(rep['sequence_counts'].items())[:5]}")

    # 2. Standard project split (test untouched during gate selection!)
    tr_std = [t for t in tables if t.split == "train"]
    va_std = [t for t in tables if t.split == "validation"]
    te_std = [t for t in tables if t.split == "test"]
    print(f"\n=== STANDARD SPLIT (train={len(tr_std)}, val={len(va_std)}, test={len(te_std)}) ===")

    agents = []
    dqn_infos = []
    best_agent = None
    best_info: dict[str, Any] = {"best_val_reward": -1e18}
    for s in seeds:
        agent, info = train_dqn(tr_std, va_std, cfg, seed=s, episodes=4000, eval_every=500)
        agents.append(agent)
        dqn_infos.append(info)
        if info["best_val_reward"] > best_info["best_val_reward"]:
            best_info = info
            best_agent = agent

    chosen_gate, val_gate_scores = _select_gate_on_train_val(agents, va_std, cfg, lambdas)
    chosen_min_lam = GATE_CANDIDATES[chosen_gate]
    print(f"[gate selection on VAL only] scores={val_gate_scores} -> LOCKED '{chosen_gate}' (min_lambda={chosen_min_lam})")

    pol_names = [
        "llm_only", "search_and_fix", "search_test_verify", "rule_based",
        "mlp_weighted", "dqn_ungated_5seed", "dqn_val_selected_gate", "always_abstain",
    ]
    agg_std: dict[str, dict[float, list]] = {p: {l: [] for l in lambdas} for p in pol_names}
    fixed_pols = {
        "llm_only": llm_only,
        "search_and_fix": search_and_fix,
        "search_test_verify": search_test_verify,
        "rule_based": make_bugfix_rule_based(cfg),
        "always_abstain": always_abstain,
    }
    for pname, pol in fixed_pols.items():
        for lam, recs in evaluate_bugfix_policy(te_std, pol, cfg, lambdas).items():
            agg_std[pname][lam].extend(recs)

    for s, agent in zip(seeds, agents):
        mlp_pol = fit_supervised_mlp_policy(tr_std, va_std, cfg, seed=s, epochs=40, weight_decay=1e-3, class_weighted=True)
        for lam, recs in evaluate_bugfix_policy(te_std, mlp_pol, cfg, lambdas).items():
            agg_std["mlp_weighted"][lam].extend(recs)

        raw_pol = lambda o, m, _e, a=agent: a.act(o, m, greedy=True)
        sel_pol = _wrap_gate(raw_pol, chosen_min_lam)
        for lam, recs in evaluate_bugfix_policy(te_std, raw_pol, cfg, lambdas).items():
            agg_std["dqn_ungated_5seed"][lam].extend(recs)
        for lam, recs in evaluate_bugfix_policy(te_std, sel_pol, cfg, lambdas).items():
            agg_std["dqn_val_selected_gate"][lam].extend(recs)

    std_summary = _summarize_all_lambdas(agg_std, lambdas)
    for lam_s in ("0.5", "1.0", "4.0"):
        _print_table("EXACT STANDARD TEST SPLIT (unseen: requests + python-tabulate)", std_summary, lam_s)

    std_mono = {
        p: check_lambda_monotonicity(agg_std[p], quick=0.5, strict=4.0)
        for p in ("rule_based", "mlp_weighted", "dqn_ungated_5seed", "dqn_val_selected_gate")
    }
    print("\n=== STANDARD RISK DIAL (Quick 0.5 vs Strict 4.0) ===")
    for p, m in std_mono.items():
        print(f"  {p:22s}: wrong {m['quick_wrong_fixes']}->{m['strict_wrong_fixes']}, abstain {m['quick_abstentions']}->{m['strict_abstentions']} | safer={m['passes_strict_safer']}")

    # 3. 5-fold LOPO (gate chosen strictly inside each fold's val repo!)
    print("\n=== 5-FOLD LOPO (exact zero-fallback, inner-val gate selection) ===", flush=True)
    folds = leave_projects_out_folds(tables)
    agg_lopo: dict[str, dict[float, list]] = {p: {l: [] for l in lambdas} for p in pol_names}
    fold_gates: dict[str, str] = {}
    for held_repo, tr_all, te_f in folds:
        other_repos = sorted({t.repo for t in tr_all})
        val_f = [t for t in tr_all if t.repo == other_repos[-1]]
        tr_f = [t for t in tr_all if t.repo != other_repos[-1]]
        for pname, pol in fixed_pols.items():
            for lam, recs in evaluate_bugfix_policy(te_f, pol, cfg, lambdas).items():
                agg_lopo[pname][lam].extend(recs)

        f_agents = [train_dqn(tr_f, val_f, cfg, seed=s, episodes=3000, eval_every=500)[0] for s in (0, 1, 2)]
        fg, _ = _select_gate_on_train_val(f_agents, val_f, cfg, lambdas)
        fold_gates[held_repo] = fg
        fg_lam = GATE_CANDIDATES[fg]
        print(f"  Fold holdout='{held_repo}': val-selected gate='{fg}'", flush=True)

        for s, agent in zip((0, 1, 2), f_agents):
            mlp_pol = fit_supervised_mlp_policy(tr_f, val_f, cfg, seed=s, epochs=35, weight_decay=1e-3, class_weighted=True)
            for lam, recs in evaluate_bugfix_policy(te_f, mlp_pol, cfg, lambdas).items():
                agg_lopo["mlp_weighted"][lam].extend(recs)
            raw_pol = lambda o, m, _e, a=agent: a.act(o, m, greedy=True)
            sel_pol = _wrap_gate(raw_pol, fg_lam)
            for lam, recs in evaluate_bugfix_policy(te_f, raw_pol, cfg, lambdas).items():
                agg_lopo["dqn_ungated_5seed"][lam].extend(recs)
            for lam, recs in evaluate_bugfix_policy(te_f, sel_pol, cfg, lambdas).items():
                agg_lopo["dqn_val_selected_gate"][lam].extend(recs)

    lopo_summary = _summarize_all_lambdas(agg_lopo, lambdas)
    for lam_s in ("0.5", "1.0", "4.0"):
        _print_table("EXACT 5-FOLD LOPO POOLED UNSEEN-REPO RESULTS", lopo_summary, lam_s)

    lopo_mono = {
        p: check_lambda_monotonicity(agg_lopo[p], quick=0.5, strict=4.0)
        for p in ("rule_based", "mlp_weighted", "dqn_ungated_5seed", "dqn_val_selected_gate")
    }

    # Export updated val-selected DQN checkpoint
    assert best_agent is not None
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = DEMO_DIR / "bugfix_dqn.pt"
    torch.save(best_agent.state_dict(), ckpt_path)
    meta = {
        "name": "RepoGuard v3 BugFix Double DQN (exact zero-fallback)",
        "checkpoint": ckpt_path.name,
        "obs_dim": BugFixEnv.obs_dim,
        "n_actions": BugFixEnv.n_actions,
        "actions": list(BUGFIX_ACTIONS),
        "hidden": cfg["dqn"]["hidden"],
        "selected_seed": best_info["seed"],
        "best_val_reward": best_info["best_val_reward"],
        "val_selected_gate_mode": chosen_gate,
        "val_selected_gate_min_lambda": chosen_min_lam,
        "val_gate_scores": val_gate_scores,
        "post_hoc_disclosure": "The runtime verify_pass safety gate idea was added after inspecting earlier (fallback-affected) Gate 3 test results; in this exact rerun its mode/threshold was selected strictly on train+validation projects.",
        "source_provenance": tables[0].metadata,
        "created_date": time.strftime("%Y-%m-%d"),
        "cfg": cfg,
    }
    (DEMO_DIR / "bugfix_dqn.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "provenance": tables[0].metadata,
        "evaluated_date": time.strftime("%Y-%m-%d"),
        "post_hoc_disclosure": meta["post_hoc_disclosure"],
        "n_unique_cases": len(tables),
        "n_unsolvable": sum(1 for t in tables if t.unsolvable),
        "n_suggest_matches_target": sum(1 for t in tables if t.suggest_matches_target),
        "diversity": div_report,
        "standard_split": {
            "val_selected_gate": chosen_gate,
            "val_gate_scores": val_gate_scores,
            "summary": std_summary,
            "dqn_diagnostics": dqn_infos,
            "lambda_monotonicity": std_mono,
        },
        "lopo_5fold": {
            "fold_selected_gates": fold_gates,
            "summary": lopo_summary,
            "lambda_monotonicity": lopo_mono,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_file = OUT_DIR / "gate3_exact_qwen7b_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] saved EXACT Gate 3 report -> {out_file} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
