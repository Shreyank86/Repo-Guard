"""RepoGuardEnv: a small episodic MDP replayed from outcome tables.

State   s_t = 32 risk features (risk/features.py), including the risk setting lambda.
Actions 0 SEARCH  1 INSPECT  2 VERIFY  3 ANSWER  4 ANSWER_WITH_EVIDENCE  5 ABSTAIN
Episode ends on ANSWER / ANSWER_WITH_EVIDENCE / ABSTAIN; at the last allowed step only these
terminal actions are valid, so every episode ends within ``max_steps``.

Action semantics
  SEARCH   L0 -> L1: hybrid retrieval (once).
  INSPECT  L1 -> L2: add the structural neighbourhood of the top chunk (once).
  VERIFY   generate a draft for the current context (direct at L0, evidence at L1/L2), extract
           claims and verify them; the verification features become visible. Changing the
           evidence level afterwards hides them again (they described the old draft).
  ANSWER   answer without evidence (direct-mode draft).
  ANSWER_WITH_EVIDENCE   answer from the current evidence (needs L >= 1).
  ABSTAIN  refuse.
A draft is generated (and its tokens charged) at most once per level; VERIFY followed by an
answer at the same level reuses it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from repoguard_v2.controller.outcomes import OutcomeTable
from repoguard_v2.controller.reward import terminal_reward, token_cost
from repoguard_v2.risk.features import N_FEATURES, EpisodeState, to_vector

ACTIONS = ("SEARCH", "INSPECT", "VERIFY", "ANSWER", "ANSWER_WITH_EVIDENCE", "ABSTAIN")
SEARCH, INSPECT, VERIFY, ANSWER, AWE, ABSTAIN = range(6)
TERMINAL = (ANSWER, AWE, ABSTAIN)


@dataclass
class EpisodeRecord:
    qid: str
    category: str
    answerable: bool
    risk_lambda: float
    actions: list[str] = field(default_factory=list)
    reward: float = 0.0
    outcome: str = ""
    fraction: float = 0.0
    tokens: int = 0
    answered_level: int | None = None
    graded: dict[str, Any] = field(default_factory=dict)


class RepoGuardEnv:
    n_actions = 6
    obs_dim = N_FEATURES

    def __init__(self, tables: list[OutcomeTable], cfg: dict[str, Any], feature_mask: np.ndarray | None = None,
                 disabled_actions: tuple[int, ...] = (), seed: int = 0) -> None:
        if not tables:
            raise ValueError("no outcome tables")
        self.tables, self.cfg = tables, cfg
        self.max_steps = cfg["rl"]["max_steps"]
        self.lmin, self.lmax = cfg["rl"]["lambda_min"], cfg["rl"]["lambda_max"]
        self.rc = cfg["reward"]
        self.feature_mask = feature_mask          # ablations zero out feature groups
        self.disabled = set(disabled_actions)     # ablations remove actions
        self.rng = random.Random(seed)
        self.table: OutcomeTable | None = None

    # ------------------------------------------------------------------ helpers
    def sample_lambda(self) -> float:
        return math.exp(self.rng.uniform(math.log(self.lmin), math.log(self.lmax)))

    def obs(self) -> np.ndarray:
        v = to_vector(self.st, self.max_steps, self.lmin, self.lmax)
        return v * self.feature_mask if self.feature_mask is not None else v

    def valid_mask(self) -> np.ndarray:
        m = np.zeros(6, dtype=bool)
        last = self.st.step >= self.max_steps - 1
        m[SEARCH] = self.level == 0 and not last
        m[INSPECT] = self.level == 1 and not last
        m[VERIFY] = not self.st.did_verify and not last
        m[ANSWER] = True
        m[AWE] = self.level >= 1
        m[ABSTAIN] = True
        for a in self.disabled:
            m[a] = False
        return m

    def _charge_draft(self, level: int) -> float:
        if level in self.generated:
            return 0.0
        self.generated.add(level)
        tok = self.table.levels[level].graded["tokens"]
        self.st.tokens += tok
        return token_cost(tok, self.cfg)

    # ------------------------------------------------------------------ API
    def reset(self, table: OutcomeTable | None = None, risk_lambda: float | None = None) -> np.ndarray:
        self.table = table or self.rng.choice(self.tables)
        lam = risk_lambda if risk_lambda is not None else self.sample_lambda()
        self.level = 0
        self.generated: set[int] = set()
        self.st = EpisodeState(question_feats=dict(self.table.question_feats), risk_lambda=lam)
        self.record = EpisodeRecord(self.table.qid, self.table.category, self.table.answerable, lam)
        return self.obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if not self.valid_mask()[action]:
            raise ValueError(f"invalid action {ACTIONS[action]} in this state")
        self.record.actions.append(ACTIONS[action])
        self.st.step += 1
        reward, done = 0.0, False
        if action == SEARCH:
            self.level, self.st.did_search = 1, True
            self.st.retrieval_feats = self.table.levels[1].retrieval
            self.st.did_verify = False
            reward -= self.rc["cost_search"]
        elif action == INSPECT:
            self.level, self.st.did_inspect = 2, True
            self.st.retrieval_feats = self.table.levels[2].retrieval
            self.st.did_verify = False
            reward -= self.rc["cost_inspect"]
        elif action == VERIFY:
            reward -= self.rc["cost_verify"] + self._charge_draft(self.level)
            self.st.verification_feats = self.table.levels[self.level].verification
            self.st.did_verify = True
        else:
            done = True
            if action == ABSTAIN:
                outcome = "abstain_correct" if not self.table.answerable else "abstain_false"
                frac, graded, lvl = 0.0, {}, None
            else:
                lvl = 0 if action == ANSWER else self.level
                reward -= self._charge_draft(lvl)
                graded = self.table.levels[lvl].graded
                outcome, frac = graded["outcome"], graded["fraction"]
            reward += terminal_reward(outcome, self.st.risk_lambda, self.cfg, frac)
            self.record.outcome, self.record.fraction = outcome, frac
            self.record.answered_level, self.record.graded = lvl, graded
        self.record.reward += reward
        self.record.tokens = self.st.tokens
        return self.obs(), reward, done, {"mask": self.valid_mask() if not done else np.zeros(6, bool)}


def run_episode(env: RepoGuardEnv, policy, table: OutcomeTable | None = None, risk_lambda: float | None = None) -> EpisodeRecord:
    """Roll out ``policy(obs, mask, env) -> action`` for one episode."""
    obs, done = env.reset(table, risk_lambda), False
    while not done:
        obs, _, done, _ = env.step(policy(obs, env.valid_mask(), env))
    return env.record
