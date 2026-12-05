"""Answer, decision, safety and efficiency metrics from episode records.

Each rate is a ``Rate`` with numerator and denominator. A zero denominator yields value
None (shown "N/A"), never 0 % (v1 reported "accuracy on answered = 0 %" with 0 answers).

Definitions (Q = questions, A = answered, i.e. the final response is an answer):
  coverage                 = |A| / |Q|
  accuracy_answered        = correct / |A|              (partial answers are not correct)
  answer_accuracy          = correct / answerable questions
  hallucination_rate       = hallucinations / |A|       (refuted claim, or answering a trap)
  unsupported_rate         = unsupported answers / |A|
  refuted_claim_rate       = refuted claims / claims in answers
  claim_verification_rate  = verified claims / claims in answers
  evidence_faithfulness    = answers whose claims are all VERIFIED / answers with >= 1 claim
  abstention_rate          = abstentions / |Q|          (controller ABSTAIN or LLM refusal)
  false_abstention_rate    = abstentions on answerable / answerable
  appropriate_abstention   = abstentions on unanswerable / unanswerable
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Any

from repoguard_v2.controller.env import EpisodeRecord


@dataclass
class Rate:
    num: float
    den: int

    @property
    def value(self) -> float | None:
        return self.num / self.den if self.den else None

    def fmt(self) -> str:
        return "N/A (0)" if not self.den else f"{100 * self.num / self.den:.1f}% ({int(self.num)}/{self.den})"


ANSWER_OUTCOMES = ("correct", "partial", "unsupported", "hallucination")


def compute(records: list[EpisodeRecord]) -> dict[str, Any]:
    n = len(records)
    answered = [r for r in records if r.outcome in ANSWER_OUTCOMES]
    answerable = [r for r in records if r.answerable]
    unanswerable = [r for r in records if not r.answerable]
    abst = [r for r in records if r.outcome.startswith("abstain")]
    claims = sum(r.graded.get("n_claims", 0) for r in answered)
    with_claims = [r for r in answered if r.graded.get("n_claims", 0) > 0]
    count = lambda rs, o: sum(r.outcome == o for r in rs)  # noqa: E731
    rates = {
        "coverage": Rate(len(answered), n),
        "accuracy_answered": Rate(count(answered, "correct"), len(answered)),
        "answer_accuracy": Rate(count(answerable, "correct"), len(answerable)),
        "partial_rate_answered": Rate(count(answered, "partial"), len(answered)),
        "hallucination_rate": Rate(count(answered, "hallucination"), len(answered)),
        "unsupported_rate": Rate(count(answered, "unsupported"), len(answered)),
        "refuted_claim_rate": Rate(sum(r.graded.get("n_refuted", 0) for r in answered), claims),
        "claim_verification_rate": Rate(sum(r.graded.get("n_verified", 0) for r in answered), claims),
        "evidence_faithfulness": Rate(sum(r.graded["n_verified"] == r.graded["n_claims"] for r in with_claims),
                                      len(with_claims)),
        "abstention_rate": Rate(len(abst), n),
        "false_abstention_rate": Rate(count(answerable, "abstain_false"), len(answerable)),
        "appropriate_abstention_rate": Rate(count(unanswerable, "abstain_correct"), len(unanswerable)),
    }
    out: dict[str, Any] = {"n": n, "rates": rates}
    out["mean_reward"] = statistics.fmean(r.reward for r in records) if records else None
    out["mean_tokens"] = statistics.fmean(r.tokens for r in records) if records else None
    out["mean_steps"] = statistics.fmean(len(r.actions) for r in records) if records else None
    out["action_counts"] = {}
    for r in records:
        for a in r.actions:
            out["action_counts"][a] = out["action_counts"].get(a, 0) + 1
    out["final_action_share"] = {}
    for r in records:
        out["final_action_share"][r.actions[-1]] = out["final_action_share"].get(r.actions[-1], 0) + 1 / max(1, n)
    return out


def bootstrap_ci(records: list[EpisodeRecord], key: str, n_boot: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    """95 % percentile bootstrap interval of a rate (resampling questions)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = [rng.choice(records) for _ in records]
        v = compute(sample)["rates"][key].value
        if v is not None:
            vals.append(v)
    if len(vals) < n_boot // 2:
        return None
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def aurc(points: list[tuple[float, float]], min_span: float = 0.05) -> float | None:
    """Area under the risk-coverage curve (risk = hallucination rate) by the trapezoid rule
    over the operating points produced by the lambda grid; lower is better. Only comparable
    between policies covering a similar coverage range; None if coverage spans < min_span."""
    pts = sorted((c, r) for c, r in points if c is not None and r is not None)
    # a policy that ignores lambda has one operating point: zero width is not "zero risk"
    if len(pts) < 2 or pts[-1][0] - pts[0][0] < min_span:
        return None
    return sum((c2 - c1) * (r1 + r2) / 2 for (c1, r1), (c2, r2) in zip(pts, pts[1:]))


def flat(m: dict[str, Any]) -> dict[str, Any]:
    row = {k: (round(v.value, 4) if v.value is not None else None) for k, v in m["rates"].items()}
    row.update({f"{k}_den": v.den for k, v in m["rates"].items()})
    row.update({"n": m["n"], "mean_reward": round(m["mean_reward"], 4), "mean_tokens": round(m["mean_tokens"], 1),
                "mean_steps": round(m["mean_steps"], 3)})
    return row
