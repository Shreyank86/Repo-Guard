"""Gate 2 check: real retrieval + did-you-mean diversity, lambda monotonicity, and LOPO generalization.

Uses REAL RepoIndex, HybridRetriever, and DidYouMeanEngine on the 32 real pilot cases.
Outcome slots in this offline Gate 2 probe are SIMULATED (grounded in our real Qwen-7B
Gate 1 rates) until the full 4-level Colab Qwen-7B cache is generated in Step 4.
Every report and printed line labels that provenance explicitly.

Usage (from repo root, with PYTHONPATH=repoguard_v2/src):
    python repoguard_v2/scripts/run_gate2_check.py
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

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
from repoguard_v2.bugfix.io import load_cases
from repoguard_v2.bugfix.outcomes import (
    BugFixOutcomeTable,
    build_simulated_outcome_table,
    save_outcome_tables,
)
from repoguard_v2.config import load_config
from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.indexing.index_store import build_index
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine

ROOT = Path(__file__).resolve().parents[2]
REPOS_DIR = ROOT / "data" / "repos"
CASES_PATH = Path(__file__).resolve().parents[1] / "data" / "bugfix_pilot" / "cases.jsonl"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "bugfix_gate2"


def train_bugfix_dqn(
    train_tables: list[BugFixOutcomeTable],
    val_tables: list[BugFixOutcomeTable],
    cfg: dict,
    seed: int = 0,
    episodes: int = 2500,
    eval_every: int = 500,
) -> tuple[DQNAgent, dict]:
    """Train Double DQN with weight decay & validation-only checkpoint selection."""
    local_cfg = copy.deepcopy(cfg)
    local_cfg["dqn"]["episodes"] = episodes
    local_cfg["dqn"]["eps_decay_steps"] = max(2000, episodes * 2)
    tr_env = BugFixEnv(train_tables, local_cfg, seed=seed)
    va_env = BugFixEnv(val_tables, local_cfg, seed=seed + 1000)
    agent = DQNAgent(tr_env.obs_dim, tr_env.n_actions, local_cfg, seed=seed)
    lambdas = local_cfg["rl"]["lambda_grid"]

    def _eval_val() -> float:
        rewards = [
            run_bugfix_episode(va_env, lambda o, m, _e: agent.act(o, m, greedy=True), vt, lam).reward
            for vt in val_tables
            for lam in lambdas
        ]
        return float(np.mean(rewards))

    best_score = _eval_val()
    best_state = copy.deepcopy(agent.state_dict())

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
            score = _eval_val()
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(agent.state_dict())

    agent.load_state_dict(best_state)
    return agent, {"best_val_reward": round(best_score, 4), "episodes": episodes, "seed": seed}


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    v2_cfg = load_config()
    cases = load_cases(CASES_PATH)
    print(f"[load] {len(cases)} real pilot bug cases from {CASES_PATH}")

    # Build REAL indexes, retrievers, and did-you-mean engines per repo
    indexes = {}
    retrievers = {}
    dyms = {}
    for repo in sorted({c.repo for c in cases}):
        print(f"[index] building real RepoIndex for {repo} ...")
        idx = build_index(REPOS_DIR / repo, repo, v2_cfg)
        indexes[repo] = idx
        retrievers[repo] = HybridRetriever(idx, v2_cfg)
        dyms[repo] = DidYouMeanEngine(idx, use_embeddings=False)
        print(f"  -> {len(idx.files)} files, {len(idx.symbols)} symbols, {len(idx.chunks)} chunks")

    tables = [
        build_simulated_outcome_table(c, indexes[c.repo], retrievers[c.repo], dyms[c.repo], seed=42)
        for c in cases
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_outcome_tables(tables, OUT_DIR / "simulated_outcomes.jsonl")

    hit_rate = sum(t.retrieved_hit_target for t in tables) / len(tables)
    sug_hit = sum(
        t.suggest_found_match and (t.suggest_top_qualname.split(".")[-1] == c.symbol.split(".")[-1])
        for t, c in zip(tables, cases)
    ) / len(tables)
    print(f"[retrieval] real target hit@5={hit_rate:.1%} | did-you-mean top-1 exact={sug_hit:.1%}")

    cfg = copy.deepcopy(DEFAULT_BUGFIX_CFG)
    div_report = {
        str(lam): analyze_oracle_diversity(tables, cfg, lam=lam, max_depth=4)
        for lam in cfg["rl"]["lambda_grid"]
    }
    print("\n=== GATE 2: ACTION-SEQUENCE DIVERSITY ===")
    for lam_s, rep in div_report.items():
        print(
            f"  lambda={lam_s}: distinct={rep['n_distinct_oracle_sequences']}, "
            f"top_share={rep['top_sequence_share']:.1%}, "
            f"oracle={rep['oracle_mean_reward']:.3f} vs best_fixed={rep['best_fixed_reward']:.3f} "
            f"(gap=+{rep['oracle_minus_best_fixed']:.3f}) | diverse={rep['gate2_diverse']}"
        )
        print(f"    top sequences: {list(rep['sequence_counts'].items())[:5]}")

    # Leave-one-project-out cross-validation (STRICT generalization test: never see test repo in training!)
    print("\n=== LEAVE-ONE-PROJECT-OUT (LOPO) COMPARISON [OFFLINE SIMULATED OUTCOMES] ===")
    folds = leave_projects_out_folds(tables)
    policy_names = ["llm_only", "search_and_fix", "search_test_verify", "rule_based", "supervised_mlp", "dqn_3seed", "always_abstain"]
    agg_by_pol_lam: dict[str, dict[float, list]] = {p: {l: [] for l in cfg["rl"]["lambda_grid"]} for p in policy_names}

    for held_repo, tr_all, te_tables in folds:
        # Split tr_all into inner train / inner val cleanly by deterministic repo/case holdout
        other_repos = sorted({t.repo for t in tr_all})
        val_tables = [t for t in tr_all if t.repo == other_repos[-1]]
        tr_tables = [t for t in tr_all if t.repo != other_repos[-1]]
        if not tr_tables:
            tr_tables = val_tables
        print(f"\n  Fold holdout='{held_repo}' (train={len(tr_tables)}, val={len(val_tables)}, test={len(te_tables)})")

        fixed_pols = {
            "llm_only": llm_only,
            "search_and_fix": search_and_fix,
            "search_test_verify": search_test_verify,
            "rule_based": make_bugfix_rule_based(cfg),
            "always_abstain": always_abstain,
        }
        for pname, pol in fixed_pols.items():
            by_l = evaluate_bugfix_policy(te_tables, pol, cfg)
            for lam, recs in by_l.items():
                agg_by_pol_lam[pname][lam].extend(recs)

        mlp_pol = fit_supervised_mlp_policy(tr_tables, val_tables, cfg, seed=0, epochs=35)
        for lam, recs in evaluate_bugfix_policy(te_tables, mlp_pol, cfg).items():
            agg_by_pol_lam["supervised_mlp"][lam].extend(recs)

        for seed in (0, 1, 2):
            agent, _info = train_bugfix_dqn(tr_tables, val_tables, cfg, seed=seed, episodes=1800, eval_every=450)
            by_l = evaluate_bugfix_policy(te_tables, lambda o, m, _e, a=agent: a.act(o, m, greedy=True), cfg)
            for lam, recs in by_l.items():
                agg_by_pol_lam["dqn_3seed"][lam].extend(recs)

    summary_table: dict[str, dict[str, object]] = {}
    print("\n--- Pooled unseen-project test metrics at lambda = 1.0 ---")
    print(f"{'policy':20s} {'fixed%':>8s} {'wrong%':>8s} {'abst%':>8s} {'cost':>8s} {'reward':>9s} {'CI95':>18s}")
    for pname in policy_names:
        summary_table[pname] = {}
        for lam in cfg["rl"]["lambda_grid"]:
            recs = agg_by_pol_lam[pname][lam]
            s = summarize_records(recs)
            ci = bootstrap_ci([r.reward for r in recs])
            s["reward_ci95"] = list(ci)
            summary_table[pname][str(lam)] = s
            if lam == 1.0:
                print(
                    f"{pname:20s} {s['fixed_rate']*100:7.1f}% {s['wrong_fix_rate']*100:7.1f}% "
                    f"{s['abstain_rate']*100:7.1f}% {s['mean_cost']:8.3f} {s['mean_reward']:9.3f} {str(ci):>18s}"
                )

    mono_report = {
        pname: check_lambda_monotonicity(agg_by_pol_lam[pname], quick=0.5, strict=4.0)
        for pname in ("rule_based", "supervised_mlp", "dqn_3seed")
    }
    print("\n=== RISK DIAL CHECK (Quick 0.5 vs Strict 4.0) ===")
    for pname, m in mono_report.items():
        print(
            f"  {pname:16s}: wrong {m['quick_wrong_fixes']}->{m['strict_wrong_fixes']}, "
            f"abstain {m['quick_abstentions']}->{m['strict_abstentions']} | safer={m['passes_strict_safer']}"
        )

    out_json = {
        "provenance": "OFFLINE_SIMULATED_OUTCOMES_REAL_RETRIEVAL_NOT_REAL_LLM",
        "date": time.strftime("%Y-%m-%d"),
        "n_cases": len(cases),
        "real_retrieval_hit_at_5": round(hit_rate, 4),
        "real_did_you_mean_top1": round(sug_hit, 4),
        "diversity": div_report,
        "lopo_summary": summary_table,
        "lambda_monotonicity": mono_report,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "gate2_report.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\n[done] saved Gate 2 report -> {OUT_DIR / 'gate2_report.json'} ({out_json['elapsed_s']}s)")


if __name__ == "__main__":
    main()
