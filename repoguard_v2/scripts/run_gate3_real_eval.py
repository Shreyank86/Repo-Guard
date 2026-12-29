"""Gate 3: REAL Qwen2.5-Coder-7B-Instruct (bugfix-v2) evaluation.

Evaluates on the 140 real deterministic bugs across 5 pinned repositories:
  * Standard project-level split (train=56 [schedule, python-dotenv], val=28 [tomli],
    test=56 [python-tabulate, requests])
  * Leave-One-Project-Out (5 folds, every repo held out completely as unseen test!)

Policies (all share identical obs vector, action mask, budget, costs, and lambda):
  * llm_only
  * search_and_fix
  * search_test_verify
  * rule_based (strengthened hand-written controller)
  * supervised_mlp (5 seeds, weight decay + val-only selection)
  * dqn (Double DQN, 5 seeds, weight decay + val-only selection)
  * always_abstain

Honest reporting: bootstrap 95% CIs, exact provenance (model, SHA, prompt_version, date),
risk-dial monotonicity (Quick 0.5 vs Strict 4.0), and real oracle sequence diversity.
"""

from __future__ import annotations

import collections
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from repoguard_v2.bugfix.controller_baselines import (
    always_abstain,
    fit_supervised_mlp_policy,
    llm_only,
    make_bugfix_rule_based,
    search_and_fix,
    search_test_verify,
)
from repoguard_v2.bugfix.diversity import (
    analyze_oracle_diversity,
    bootstrap_ci,
    check_lambda_monotonicity,
    evaluate_bugfix_policy,
    leave_projects_out_folds,
    summarize_records,
)
from repoguard_v2.bugfix.env import DEFAULT_BUGFIX_CFG, BugFixEnv, run_bugfix_episode
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable, load_outcome_tables
from repoguard_v2.controller.dqn import DQNAgent

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3"
OUTCOMES_PATH = DATA_DIR / "real_outcomes_bugfix-v2_qwen7b.jsonl"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "bugfix_gate3"


def balanced_val_score(recs: list) -> tuple[float, float, float, float]:
    """Return ``(balanced_score, mean_all, mean_solvable, mean_unsolvable)``.

    Scores each checkpoint as ``0.5 * (mean_solvable + mean_unsolvable)`` when
    both classes are present, preventing validation splits skewed toward
    unsolvable cases from rewarding an always-abstain policy.
    """
    if not recs:
        return 0.0, 0.0, 0.0, 0.0
    all_r = [float(r.reward) for r in recs]
    solv_r = [float(r.reward) for r in recs if not r.unsolvable]
    unsolv_r = [float(r.reward) for r in recs if r.unsolvable]
    mean_all = float(np.mean(all_r))
    mean_solv = float(np.mean(solv_r)) if solv_r else mean_all
    mean_unsolv = float(np.mean(unsolv_r)) if unsolv_r else mean_all
    bal = 0.5 * (mean_solv + mean_unsolv) if (solv_r and unsolv_r) else mean_all
    return bal, mean_all, mean_solv, mean_unsolv


def train_dqn(
    train_tables: list[BugFixOutcomeTable],
    val_tables: list[BugFixOutcomeTable],
    cfg: dict[str, Any],
    seed: int,
    episodes: int = 4000,
    eval_every: int = 500,
) -> tuple[DQNAgent, dict[str, Any]]:
    local_cfg = copy.deepcopy(cfg)
    local_cfg["dqn"]["episodes"] = episodes
    local_cfg["dqn"]["eps_decay_steps"] = max(4000, episodes * 2)
    tr_env = BugFixEnv(train_tables, local_cfg, seed=seed)
    va_env = BugFixEnv(val_tables, local_cfg, seed=seed + 1000)
    agent = DQNAgent(tr_env.obs_dim, tr_env.n_actions, local_cfg, seed=seed)
    lambdas = local_cfg["rl"]["lambda_grid"]

    def _eval_val() -> tuple[float, float, float, float, float]:
        recs = [
            run_bugfix_episode(va_env, lambda o, m, _e: agent.act(o, m, greedy=True), vt, lam)
            for vt in val_tables
            for lam in lambdas
        ]
        bal, mean_all, mean_solv, mean_unsolv = balanced_val_score(recs)
        abs_share = sum(1 for r in recs if r.outcome.startswith("abstain")) / len(recs) if recs else 0.0
        return bal, mean_all, mean_solv, mean_unsolv, abs_share

    # Evaluate untrained episode 0 for diagnostics only — NEVER select it.
    init_score, init_mean_all, _init_solv, _init_unsolv, init_abs = _eval_val()
    best_score = -float("inf")
    best_metrics = (0.0, 0.0, 0.0, 0.0)
    best_state: dict[str, Any] | None = None
    best_ep = 0
    collapse_any = False

    for ep in range(1, episodes + 1):
        obs = tr_env.reset()
        done = False
        while not done:
            mask = tr_env.valid_mask()
            a = agent.act(obs, mask, greedy=False)
            obs2, r, done, info = tr_env.step(a)
            agent.remember(obs, a, r, obs2, done, info["mask"])
            agent.update()
            obs = obs2
        if ep % eval_every == 0 or ep == episodes:
            score, mean_all, mean_solv, mean_unsolv, abs_s = _eval_val()
            if abs_s >= 0.95:
                collapse_any = True
            if score > best_score:
                best_score = score
                best_metrics = (score, mean_all, mean_solv, mean_unsolv)
                best_state = copy.deepcopy(agent.state_dict())
                best_ep = ep

    if best_state is None:
        raise RuntimeError(f"train_dqn produced no trained checkpoint (episodes={episodes})")
    agent.load_state_dict(best_state)
    final_bal, final_mean_all, final_solv, final_unsolv, final_abs = _eval_val()
    return agent, {
        "seed": seed,
        "selection_metric": "balanced_solvable_unsolvable",
        "best_val_reward": round(final_bal, 4),
        "best_val_balanced_score": round(final_bal, 4),
        "best_val_mean_reward": round(final_mean_all, 4),
        "best_val_solvable_reward": round(final_solv, 4),
        "best_val_unsolvable_reward": round(final_unsolv, 4),
        "best_ep": best_ep,
        "init_val_reward": round(init_score, 4),
        "init_val_mean_reward": round(init_mean_all, 4),
        "init_abstain_share": round(init_abs, 3),
        "final_abstain_share": round(final_abs, 3),
        "collapse_flagged": bool(collapse_any or final_abs >= 0.95),
        "selected_collapsed": bool(final_abs >= 0.95),
    }


def _dedup_tables(tables: list[BugFixOutcomeTable]) -> tuple[list[BugFixOutcomeTable], int]:
    seen: set[str] = set()
    out: list[BugFixOutcomeTable] = []
    dups = 0
    for t in tables:
        if t.case_id in seen:
            dups += 1
            continue
        seen.add(t.case_id)
        out.append(t)
    return out, dups


def _print_table(title: str, summary: dict[str, dict[str, Any]], lam_s: str = "1.0") -> None:
    print(f"\n--- {title} (lambda = {lam_s}) ---")
    print(f"{'policy':20s} {'fixed%':>8s} {'wrong%':>8s} {'abst%':>8s} {'cost':>8s} {'reward':>9s} {'CI95':>20s}")
    for pname, by_l in summary.items():
        s = by_l[lam_s]
        print(
            f"{pname:20s} {s['fixed_rate']*100:7.1f}% {s['wrong_fix_rate']*100:7.1f}% "
            f"{s['abstain_rate']*100:7.1f}% {s['mean_cost']:8.3f} {s['mean_reward']:9.3f} "
            f"{str(s['reward_ci95']):>20s}"
        )


def _summarize_all_lambdas(agg: dict[str, dict[float, list]], lambdas: list[float]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pname, by_l in agg.items():
        out[pname] = {}
        for lam in lambdas:
            recs = by_l[lam]
            s = summarize_records(recs)
            s["reward_ci95"] = list(bootstrap_ci([r.reward for r in recs]))
            out[pname][str(lam)] = s
    return out


def _action_freq(records: list) -> dict[str, float]:
    cnt: collections.Counter[str] = collections.Counter()
    for r in records:
        for a in r.actions:
            cnt[a] += 1
    n = max(1, len(records))
    return {k: round(v / n, 3) for k, v in cnt.most_common()}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    raw_tables = load_outcome_tables(OUTCOMES_PATH)
    tables, n_dups = _dedup_tables(raw_tables)
    print(f"[load] {len(raw_tables)} outcome tables ({len(tables)} unique, {n_dups} duplicate case_id removed)")
    print(f"[provenance] {tables[0].metadata}")

    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)
    lambdas = [float(x) for x in cfg["rl"]["lambda_grid"]]
    seeds = [0, 1, 2, 3, 4]

    # 1. REAL Gate 2 Diversity Check (on real Qwen-7B outcomes!)
    print("\n=== REAL QWEN-7B ACTION-SEQUENCE DIVERSITY ===")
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

    # 2. Standard project-level split (train=56, val=28, test=56)
    tr_std = [t for t in tables if t.split == "train"]
    va_std = [t for t in tables if t.split == "validation"]
    te_std = [t for t in tables if t.split == "test"]
    print(f"\n=== STANDARD PROJECT SPLIT (train={len(tr_std)}, val={len(va_std)}, test={len(te_std)}) ===")

    policy_names = ["llm_only", "search_and_fix", "search_test_verify", "rule_based", "supervised_mlp", "dqn_5seed", "always_abstain"]
    agg_std: dict[str, dict[float, list]] = {p: {l: [] for l in lambdas} for p in policy_names}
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

    mlp_std_info = []
    dqn_std_info = []
    for s in seeds:
        mlp_pol = fit_supervised_mlp_policy(tr_std, va_std, cfg, seed=s, epochs=40, weight_decay=1e-3)
        for lam, recs in evaluate_bugfix_policy(te_std, mlp_pol, cfg, lambdas).items():
            agg_std["supervised_mlp"][lam].extend(recs)
        mlp_std_info.append({"seed": s})

        agent, info = train_dqn(tr_std, va_std, cfg, seed=s, episodes=4000, eval_every=500)
        dqn_std_info.append(info)
        for lam, recs in evaluate_bugfix_policy(te_std, lambda o, m, _e, a=agent: a.act(o, m, greedy=True), cfg, lambdas).items():
            agg_std["dqn_5seed"][lam].extend(recs)

    std_summary = _summarize_all_lambdas(agg_std, lambdas)
    for lam_s in ("0.5", "1.0", "4.0"):
        _print_table("STANDARD TEST SPLIT (unseen repos: requests + python-tabulate)", std_summary, lam_s)

    print("\n--- DQN training diagnostics (standard split) ---")
    for info in dqn_std_info:
        print(" ", info)

    print("\n--- Mean actions per episode (standard test, lambda=1.0) ---")
    for pname in ("rule_based", "supervised_mlp", "dqn_5seed"):
        print(f"  {pname:16s}: {_action_freq(agg_std[pname][1.0])}")

    std_mono = {
        pname: check_lambda_monotonicity(agg_std[pname], quick=0.5, strict=4.0)
        for pname in ("rule_based", "supervised_mlp", "dqn_5seed")
    }
    print("\n=== STANDARD SPLIT RISK DIAL (Quick 0.5 vs Strict 4.0) ===")
    for pname, m in std_mono.items():
        print(
            f"  {pname:16s}: wrong {m['quick_wrong_fixes']}->{m['strict_wrong_fixes']}, "
            f"abstain {m['quick_abstentions']}->{m['strict_abstentions']} | safer={m['passes_strict_safer']}"
        )

    # 3. Leave-One-Project-Out (5 folds — EVERY repo tested completely unseen!)
    print("\n=== 5-FOLD LEAVE-ONE-PROJECT-OUT (all 5 repos held out in turn, 3 seeds/fold) ===")
    folds = leave_projects_out_folds(tables)
    agg_lopo: dict[str, dict[float, list]] = {p: {l: [] for l in lambdas} for p in policy_names}
    per_fold_reward: dict[str, dict[str, float]] = {}

    for held_repo, tr_all, te_f in folds:
        other_repos = sorted({t.repo for t in tr_all})
        val_f = [t for t in tr_all if t.repo == other_repos[-1]]
        tr_f = [t for t in tr_all if t.repo != other_repos[-1]]
        print(f"  Fold holdout='{held_repo}' (train={len(tr_f)}, val={len(val_f)}, test={len(te_f)})", flush=True)
        per_fold_reward[held_repo] = {}

        for pname, pol in fixed_pols.items():
            by_l = evaluate_bugfix_policy(te_f, pol, cfg, lambdas)
            for lam, recs in by_l.items():
                agg_lopo[pname][lam].extend(recs)
            per_fold_reward[held_repo][pname] = summarize_records(by_l[1.0])["mean_reward"]

        mlp_r1 = []
        dqn_r1 = []
        for s in (0, 1, 2):
            mlp_pol = fit_supervised_mlp_policy(tr_f, val_f, cfg, seed=s, epochs=35, weight_decay=1e-3)
            by_l = evaluate_bugfix_policy(te_f, mlp_pol, cfg, lambdas)
            for lam, recs in by_l.items():
                agg_lopo["supervised_mlp"][lam].extend(recs)
            mlp_r1.append(summarize_records(by_l[1.0])["mean_reward"])

            agent, _info = train_dqn(tr_f, val_f, cfg, seed=s, episodes=3000, eval_every=500)
            by_l = evaluate_bugfix_policy(te_f, lambda o, m, _e, a=agent: a.act(o, m, greedy=True), cfg, lambdas)
            for lam, recs in by_l.items():
                agg_lopo["dqn_5seed"][lam].extend(recs)
            dqn_r1.append(summarize_records(by_l[1.0])["mean_reward"])
        per_fold_reward[held_repo]["supervised_mlp"] = round(float(np.mean(mlp_r1)), 4)
        per_fold_reward[held_repo]["dqn_5seed"] = round(float(np.mean(dqn_r1)), 4)

    lopo_summary = _summarize_all_lambdas(agg_lopo, lambdas)
    for lam_s in ("0.5", "1.0", "4.0"):
        _print_table("5-FOLD LOPO POOLED UNSEEN-REPO RESULTS", lopo_summary, lam_s)

    print("\n--- Per-fold mean reward at lambda = 1.0 ---")
    for repo, scores in per_fold_reward.items():
        print(f"  {repo:16s}: rule={scores['rule_based']:+.3f} | mlp={scores['supervised_mlp']:+.3f} | dqn={scores['dqn_5seed']:+.3f} | stv={scores['search_test_verify']:+.3f}")

    lopo_mono = {
        pname: check_lambda_monotonicity(agg_lopo[pname], quick=0.5, strict=4.0)
        for pname in ("rule_based", "supervised_mlp", "dqn_5seed")
    }
    print("\n=== LOPO RISK DIAL (Quick 0.5 vs Strict 4.0) ===")
    for pname, m in lopo_mono.items():
        print(
            f"  {pname:16s}: wrong {m['quick_wrong_fixes']}->{m['strict_wrong_fixes']}, "
            f"abstain {m['quick_abstentions']}->{m['strict_abstentions']} | safer={m['passes_strict_safer']}"
        )

    # Save JSON + Markdown report
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "provenance": tables[0].metadata,
        "evaluated_date": time.strftime("%Y-%m-%d"),
        "n_unique_cases": len(tables),
        "n_duplicates_removed": n_dups,
        "n_unsolvable": sum(1 for t in tables if t.unsolvable),
        "diversity": div_report,
        "standard_split": {
            "summary": std_summary,
            "dqn_diagnostics": dqn_std_info,
            "lambda_monotonicity": std_mono,
            "action_freq_lam1": {p: _action_freq(agg_std[p][1.0]) for p in ("rule_based", "supervised_mlp", "dqn_5seed")},
        },
        "lopo_5fold": {
            "summary": lopo_summary,
            "per_fold_reward_lam1": per_fold_reward,
            "lambda_monotonicity": lopo_mono,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "gate3_real_qwen7b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] saved Gate 3 report -> {OUT_DIR / 'gate3_real_qwen7b_report.json'} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
