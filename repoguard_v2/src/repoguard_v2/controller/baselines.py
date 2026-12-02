"""Non-learned controllers. Each is a function ``policy(obs, mask, env) -> action``.

A  llm_only            ANSWER immediately (LLM without retrieval)
B  rag                 SEARCH -> ANSWER_WITH_EVIDENCE (standard RAG)
C  rag_verify          SEARCH -> VERIFY -> answer only if every claim VERIFIED and the draft
                       did not refuse, else ABSTAIN (retrieval + verification, fixed rule)
D  rule_based          hand-written risk rules over the step-0 features, then C-style
                       verification with a lambda-dependent support threshold
-  threshold           SEARCH -> answer iff retrieval confidence >= tau(lambda) (static gate,
                       tau tuned on the training split)
-  supervised          SEARCH -> VERIFY -> logistic-regression estimate of P(correct);
                       answer iff it beats the decision threshold of the reward (strong
                       non-RL baseline: same features as the RL controller, no RL)
-  always_abstain      reference point (zero hallucinations, zero coverage)
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from repoguard_v2.controller.env import ABSTAIN, ANSWER, AWE, SEARCH, VERIFY, RepoGuardEnv
from repoguard_v2.controller.reward import answer_threshold
from repoguard_v2.risk.features import FEATURE_NAMES

F = {n: i for i, n in enumerate(FEATURE_NAMES)}
Policy = Callable[[np.ndarray, np.ndarray, RepoGuardEnv], int]


def _first_valid(mask: np.ndarray, *prefs: int) -> int:
    return next(a for a in prefs if mask[a])


def llm_only(obs, mask, env) -> int:
    return ANSWER


def always_abstain(obs, mask, env) -> int:
    return ABSTAIN


def rag(obs, mask, env) -> int:
    return SEARCH if mask[SEARCH] else AWE


def rag_verify(obs, mask, env) -> int:
    if mask[SEARCH]:
        return SEARCH
    if not obs[F["did_verify"]]:
        return _first_valid(mask, VERIFY, AWE)
    ok = (obs[F["draft_abstained"]] == 0 and obs[F["refuted_any"]] == 0
          and obs[F["claim_count"]] > 0 and obs[F["verified_ratio"]] == 1.0)
    return AWE if ok else ABSTAIN


def make_rule_based(cfg: dict[str, Any]) -> Policy:
    def policy(obs, mask, env) -> int:
        if not obs[F["did_search"]]:
            if obs[F["runtime_cue"]]:
                return ABSTAIN
            if obs[F["has_named_symbol"]] and obs[F["symbol_resolved"]] < 1 and obs[F["near_miss_similarity"]] >= 0.75:
                return ABSTAIN
            if obs[F["has_named_file"]] and obs[F["symbol_resolved"]] == 1 and not obs[F["symbol_in_named_file"]]:
                return ABSTAIN
            if obs[F["symbol_ambiguous"]] or obs[F["unresolved_identifier_share"]] > 0:
                return ABSTAIN
            return SEARCH
        if not obs[F["did_verify"]]:
            return _first_valid(mask, VERIFY, AWE)
        if obs[F["draft_abstained"]] or obs[F["refuted_any"]] or obs[F["claim_count"]] == 0:
            return ABSTAIN
        return AWE if obs[F["verified_ratio"]] >= answer_threshold(env.st.risk_lambda, cfg) else ABSTAIN
    return policy


def make_threshold(tau_by_lambda: dict[float, float]) -> Policy:
    lams = sorted(tau_by_lambda)

    def policy(obs, mask, env) -> int:
        if mask[SEARCH]:
            return SEARCH
        lam = min(lams, key=lambda x: abs(np.log(x) - np.log(env.st.risk_lambda)))
        return AWE if obs[F["retr_top1"]] >= tau_by_lambda[lam] else ABSTAIN
    return policy


class LogisticRisk:
    """P(answer at L1 is correct | features after SEARCH+VERIFY), fitted by gradient descent."""

    def __init__(self, l2: float = 1e-2, epochs: int = 2000, lr: float = 0.5) -> None:
        self.l2, self.epochs, self.lr = l2, epochs, lr
        self.w = self.b = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRisk":
        self.w, self.b = np.zeros(x.shape[1]), 0.0
        for _ in range(self.epochs):
            p = 1 / (1 + np.exp(-(x @ self.w + self.b)))
            g = p - y
            self.w -= self.lr * (x.T @ g / len(y) + self.l2 * self.w)
            self.b -= self.lr * g.mean()
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(x @ self.w + self.b)))


def make_supervised(model: LogisticRisk, cfg: dict[str, Any]) -> Policy:
    def policy(obs, mask, env) -> int:
        if mask[SEARCH]:
            return SEARCH
        if not obs[F["did_verify"]]:
            return _first_valid(mask, VERIFY, AWE)
        if obs[F["draft_abstained"]]:
            return ABSTAIN  # the generator refused; an "answer" would be its refusal text
        p = float(model.predict(obs[None, :])[0])
        return AWE if p > answer_threshold(env.st.risk_lambda, cfg) else ABSTAIN
    return policy
