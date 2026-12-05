r"""Reward function, derived from decision theory rather than picked by hand.

Terminal reward R (lambda = the user's risk setting, from the episode):

    outcome                                             reward
    correct answer (all gold facts, no refuted claim)    +1
    partial answer (fraction f of gold facts, none refuted) +f
    unsupported answer (answerable, no fact matched, none refuted)  -0.5 * lambda
    hallucination (a refuted claim, or answering an unanswerable q) -lambda
    abstain on an unanswerable question                 +0.5
    abstain on an answerable question                   -0.5   (opportunity cost)

Step costs (subtracted when the action runs): SEARCH 0.02, INSPECT 0.02, VERIFY 0.03,
plus 0.05 per 1000 LLM tokens. Retrieval earns nothing by itself: it only pays off through a
better terminal outcome, so useless searching is a pure loss (spec requirement 6/7).

Why these numbers. If the controller believes an answer is correct with probability p and
the question is answerable, answering is worth  p*1 + (1-p)*(-lambda)  while abstaining is
worth -0.5. Answer iff

    p > (lambda - 0.5) / (1 + lambda)          (lambda=1: p > 0.25; lambda=4: p > 0.70)

For a question that is unanswerable with probability u, any answer is a hallucination,
so the corresponding trade-off moves the threshold up as u grows. lambda therefore acts as
the user's dial between coverage and safety. The v1 reward failed this test: wrong
abstention cost a fixed -0.25 while answering was usually worth ~-0.2*lambda because of
extraction failures, making ABSTAIN optimal almost everywhere. ``simulate`` in
controller/simulation.py checks this property on real outcome tables before training.
"""

from __future__ import annotations

from typing import Any

OUTCOMES = ("correct", "partial", "unsupported", "hallucination", "abstain_correct", "abstain_false")


def terminal_reward(outcome: str, lam: float, cfg: dict[str, Any], fraction: float = 0.0) -> float:
    r = cfg["reward"]
    if outcome == "correct":
        return r["r_correct"]
    if outcome == "partial":
        return r["r_correct"] * fraction
    if outcome == "unsupported":
        return -0.5 * lam * r["hallucination_scale"]
    if outcome == "hallucination":
        return -lam * r["hallucination_scale"]
    if outcome == "abstain_correct":
        return r["r_abstain_correct"]
    if outcome == "abstain_false":
        return r["r_abstain_false"]
    raise ValueError(outcome)


def token_cost(tokens: int, cfg: dict[str, Any]) -> float:
    return cfg["reward"]["cost_per_1k_tokens"] * tokens / 1000.0


def answer_threshold(lam: float, cfg: dict[str, Any]) -> float:
    """Minimum P(correct) for answering to beat abstaining on an answerable question."""
    a = -cfg["reward"]["r_abstain_false"]
    return max(0.0, min(1.0, (lam * cfg["reward"]["hallucination_scale"] - a) /
                        (cfg["reward"]["r_correct"] + lam * cfg["reward"]["hallucination_scale"])))
