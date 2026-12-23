"""Gate 2 action-sequence diversity, lambda monotonicity, and honest policy metrics."""

from __future__ import annotations

import collections
import statistics
from typing import Any

import numpy as np

from repoguard_v2.bugfix.controller_baselines import BugFixPolicy, oracle_best_action
from repoguard_v2.bugfix.env import BUGFIX_ACTIONS, BugFixEnv, BugFixEpisodeRecord, run_bugfix_episode
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable


def evaluate_bugfix_policy(
    tables: list[BugFixOutcomeTable],
    policy: BugFixPolicy,
    cfg: dict[str, Any],
    lambdas: list[float] | None = None,
) -> dict[float, list[BugFixEpisodeRecord]]:
    env = BugFixEnv(tables, cfg, seed=0)
    grid = lambdas or list(cfg["rl"]["lambda_grid"])
    return {
        float(lam): [run_bugfix_episode(env, policy, t, float(lam)) for t in tables]
        for lam in grid
    }


def summarize_records(records: list[BugFixEpisodeRecord]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    fixed = sum(1 for r in records if r.outcome == "fixed")
    wrong = sum(1 for r in records if r.outcome in ("wrong_fix", "wrong_fix_hidden_fail", "malformed", "inconclusive"))
    hidden_fail = sum(1 for r in records if r.outcome == "wrong_fix_hidden_fail")
    abstained = sum(1 for r in records if r.outcome.startswith("abstain"))
    solvable = [r for r in records if not r.unsolvable]
    false_abs = sum(1 for r in solvable if r.outcome == "abstain_false")
    answered = n - abstained
    return {
        "n": n,
        "answered": answered,
        "coverage": round(answered / n, 4),
        "fixed": fixed,
        "fixed_rate": round(fixed / n, 4),
        "wrong_fixes": wrong,
        "wrong_fix_rate": round(wrong / n, 4),
        "hidden_fail_catches": hidden_fail,
        "abstained": abstained,
        "abstain_rate": round(abstained / n, 4),
        "false_abstain_rate": round(false_abs / len(solvable), 4) if solvable else 0.0,
        "mean_reward": round(statistics.fmean(r.reward for r in records), 4),
        "mean_cost": round(statistics.fmean(r.step_cost for r in records), 4),
        "mean_steps": round(statistics.fmean(len(r.actions) for r in records), 3),
        "mean_tokens": round(statistics.fmean(r.tokens for r in records), 1),
    }


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def analyze_oracle_diversity(
    tables: list[BugFixOutcomeTable],
    cfg: dict[str, Any],
    lam: float = 1.0,
    max_depth: int = 4,
) -> dict[str, Any]:
    """Check Gate 2: do different bug cases actually need different action sequences?"""
    env = BugFixEnv(tables, cfg, seed=0)
    seq_counts: collections.Counter[str] = collections.Counter()
    oracle_rewards: list[float] = []
    per_case: list[dict[str, Any]] = []
    for t in tables:
        env.reset(t, lam)
        val, seq = oracle_best_action(env, max_depth=max_depth)
        key = " -> ".join(BUGFIX_ACTIONS[a] for a in seq)
        seq_counts[key] += 1
        oracle_rewards.append(val)
        per_case.append({"case_id": t.case_id, "repo": t.repo, "seq": key, "oracle_reward": round(val, 4)})

    # Compare against the single best FIXED action sequence (ignoring state completely)
    def _run_fixed(seq_str: str) -> float:
        names = seq_str.split(" -> ")
        rewards: list[float] = []
        for t in tables:
            env.reset(t, lam)
            done = False
            for nm in names:
                if done:
                    break
                a = BUGFIX_ACTIONS.index(nm)
                mask = env.valid_mask()
                if not mask[a]:
                    a = int(np.flatnonzero(mask)[-1])  # fall back to ABSTAIN
                _, _, done, _ = env.step(a)
            if not done:
                env.step(BUGFIX_ACTIONS.index("ABSTAIN"))
            rewards.append(env.record.reward)  # type: ignore[union-attr]
        return float(np.mean(rewards))

    fixed_scores = {seq_str: round(_run_fixed(seq_str), 4) for seq_str in seq_counts}
    best_fixed_seq = max(fixed_scores, key=lambda k: fixed_scores[k]) if fixed_scores else ""
    best_fixed_reward = fixed_scores[best_fixed_seq] if best_fixed_seq else 0.0
    oracle_mean = float(np.mean(oracle_rewards)) if oracle_rewards else 0.0
    top_share = (seq_counts.most_common(1)[0][1] / len(tables)) if seq_counts else 1.0

    # Gate 2 passes if at least 3 distinct oracle sequences appear and no single sequence > 75%
    gate2_diverse = len(seq_counts) >= 3 and top_share <= 0.75
    return {
        "lambda": lam,
        "n_cases": len(tables),
        "n_distinct_oracle_sequences": len(seq_counts),
        "top_sequence_share": round(top_share, 4),
        "sequence_counts": dict(seq_counts.most_common()),
        "oracle_mean_reward": round(oracle_mean, 4),
        "best_fixed_sequence": best_fixed_seq,
        "best_fixed_reward": round(best_fixed_reward, 4),
        "oracle_minus_best_fixed": round(oracle_mean - best_fixed_reward, 4),
        "gate2_diverse": gate2_diverse,
        "per_case": per_case,
    }


def check_lambda_monotonicity(
    recs_by_lam: dict[float, list[BugFixEpisodeRecord]],
    quick: float = 0.5,
    strict: float = 4.0,
) -> dict[str, Any]:
    """Verify Strict (4.0) produces fewer/equal wrong fixes and more/equal abstentions than Quick (0.5)."""
    sq = summarize_records(recs_by_lam[quick])
    ss = summarize_records(recs_by_lam[strict])
    return {
        "quick_lambda": quick,
        "strict_lambda": strict,
        "quick_wrong_fixes": sq["wrong_fixes"],
        "strict_wrong_fixes": ss["wrong_fixes"],
        "quick_abstentions": sq["abstained"],
        "strict_abstentions": ss["abstained"],
        "passes_wrong_fix_check": ss["wrong_fixes"] <= sq["wrong_fixes"],
        "passes_abstain_check": ss["abstained"] >= sq["abstained"],
        "passes_strict_safer": (ss["wrong_fixes"] < sq["wrong_fixes"]) or (ss["abstained"] > sq["abstained"]),
    }


def leave_projects_out_folds(tables: list[BugFixOutcomeTable]) -> list[tuple[str, list[BugFixOutcomeTable], list[BugFixOutcomeTable]]]:
    """Build project-level leave-one-repo-out folds (zero project overlap between train & test)."""
    repos = sorted({t.repo for t in tables})
    folds: list[tuple[str, list[BugFixOutcomeTable], list[BugFixOutcomeTable]]] = []
    for held_out in repos:
        tr = [t for t in tables if t.repo != held_out]
        te = [t for t in tables if t.repo == held_out]
        if tr and te:
            folds.append((held_out, tr, te))
    return folds
