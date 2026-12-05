"""Reward simulation BEFORE training (spec: "simulate reward scenarios", "show expected
returns for competing actions", "if ABSTAIN is optimal almost everywhere, redesign").

For every question and lambda, every valid action sequence is replayed exactly from the
outcome table (there are only a few dozen). This gives:
  * the return of each fixed strategy per scenario group;
  * the per-question best (oracle) strategy, i.e. what a perfect controller would do;
  * the share of questions where ABSTAIN is the oracle choice -> the reward-design gate.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from repoguard_v2.controller.env import ACTIONS, RepoGuardEnv
from repoguard_v2.controller.outcomes import OutcomeTable

# Spec scenario types mapped onto benchmark categories
SCENARIOS = {
    "clearly_answerable": ("function", "method", "class", "file"),
    "difficult_answerable": ("cross_file_call", "callers", "import"),
    "partially_answerable": ("parameter",),        # many gold facts -> partial credit possible
    "unanswerable": ("out_of_scope",),
    "misleading_retrieval": ("near_miss", "ambiguous"),
    "contradictory_premise": ("wrong_path", "wrong_parameter"),
}
GROUP_OF = {c: g for g, cats in SCENARIOS.items() for c in cats}


def all_sequences(env: RepoGuardEnv, table: OutcomeTable, lam: float) -> dict[tuple[str, ...], float]:
    out: dict[tuple[str, ...], float] = {}

    def dfs(prefix: list[int]) -> None:
        env.reset(table, lam)
        total, done = 0.0, False
        for a in prefix:
            _, r, done, _ = env.step(a)
            total += r
        if done:
            out[tuple(ACTIONS[a] for a in prefix)] = total
            return
        for a in [i for i, ok in enumerate(env.valid_mask()) if ok]:
            dfs(prefix + [a])

    dfs([])
    return out


def simulate(tables: list[OutcomeTable], cfg: dict[str, Any], lambdas: list[float]) -> dict[str, Any]:
    env = RepoGuardEnv(tables, cfg)
    result: dict[str, Any] = {"by_lambda": {}}
    for lam in lambdas:
        seq_returns: dict[tuple[str, ...], list[float]] = defaultdict(list)
        group_seq: dict[str, dict[tuple[str, ...], list[float]]] = defaultdict(lambda: defaultdict(list))
        oracle_first = defaultdict(int)
        oracle_terminal = defaultdict(int)
        oracle_return = []
        abstain_optimal = 0
        reachable = abstain_when_reachable = 0   # questions where some sequence ends 'correct'
        for t in tables:
            seqs = all_sequences(env, t, lam)
            for s, r in seqs.items():
                seq_returns[s].append(r)
                group_seq[GROUP_OF.get(t.category, "other")][s].append(r)
            best_s = max(seqs, key=lambda s: (round(seqs[s], 9), -len(s)))
            oracle_return.append(seqs[best_s])
            oracle_first[best_s[0]] += 1
            oracle_terminal[best_s[-1]] += 1
            abstain_optimal += best_s[-1] == "ABSTAIN"
            if any(lv.graded["outcome"] == "correct" for lv in t.levels):
                reachable += 1
                abstain_when_reachable += best_s[-1] == "ABSTAIN"
        n = len(tables)
        # strategies available for every question (fixed action lists) and their mean return
        common = {s: sum(v) / len(v) for s, v in seq_returns.items() if len(v) == n}
        top = sorted(common.items(), key=lambda kv: -kv[1])[:8]
        groups = {}
        for g, seqs in group_seq.items():
            means = {" > ".join(s): round(sum(v) / len(v), 4) for s, v in seqs.items()
                     if " > ".join(s) in ("ANSWER", "ABSTAIN", "SEARCH > ANSWER_WITH_EVIDENCE",
                                          "SEARCH > VERIFY > ANSWER_WITH_EVIDENCE",
                                          "SEARCH > INSPECT > ANSWER_WITH_EVIDENCE")}
            groups[g] = {"n": len(next(iter(seqs.values()))), "mean_return": means}
        result["by_lambda"][lam] = {
            "questions": n,
            "abstain_optimal_share": round(abstain_optimal / n, 4),
            "correct_reachable": reachable,
            "abstain_optimal_when_correct_reachable": abstain_when_reachable,
            "answerable_share": round(sum(t.answerable for t in tables) / n, 4),
            "oracle_mean_return": round(sum(oracle_return) / n, 4),
            "oracle_terminal_actions": dict(oracle_terminal),
            "best_fixed_strategies": [(" > ".join(s), round(v, 4)) for s, v in top],
            "always_abstain_return": round(common.get(("ABSTAIN",), float("nan")), 4),
            "scenario_groups": groups,
        }
    shares = [v["abstain_optimal_share"] for v in result["by_lambda"].values()]
    ans_share = next(iter(result["by_lambda"].values()))["answerable_share"]
    # Gate: ABSTAIN must not be the oracle choice for (nearly) all questions at any lambda,
    # and at lambda=1 it should not exceed the unanswerable share by a wide margin.
    mid = result["by_lambda"].get(1.0, next(iter(result["by_lambda"].values())))
    # Strict proxy (pre-registered first): fails when the GENERATOR cannot answer many answerable
    # questions, even if the reward itself is unbiased, so it is reported but not the decision rule.
    result["strict_proxy_passed"] = max(shares) < 0.9 and mid["abstain_optimal_share"] <= (1 - ans_share) + 0.15
    result["strict_proxy_rule"] = ("max_lambda abstain_optimal_share < 0.9 and at lambda=1 "
                                   "abstain_optimal_share <= unanswerable_share + 0.15")
    # Direct test of reward bias (v1's failure): ABSTAIN must never beat a reachable correct
    # answer, and must not be the best fixed strategy at lambda <= 1.
    biased = any(v["abstain_optimal_when_correct_reachable"] for v in result["by_lambda"].values())
    low = [v for lam, v in result["by_lambda"].items() if lam <= 1.0]
    abstain_best_low = any(v["best_fixed_strategies"][0][0] == "ABSTAIN" for v in low)
    result["gate_passed"] = max(shares) < 0.9 and not biased and not abstain_best_low
    result["gate_rule"] = ("max abstain_optimal_share < 0.9, ABSTAIN never oracle-optimal when a correct answer is "
                           "reachable, and ABSTAIN not the best fixed strategy for lambda <= 1")
    return result
