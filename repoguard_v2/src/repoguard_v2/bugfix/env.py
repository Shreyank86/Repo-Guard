"""BugFixEnv: episodic MDP for risk-aware bug diagnosis and repair.

Actions (8 discrete):
  0 SEARCH      hybrid retrieval on the bug report (low cost)
  1 INSPECT     expand structural neighbourhood (requires SEARCH)
  2 RUN_TEST    run visible failing test in sandbox (higher cost)
  3 ASK         ask the developer for a missing detail / clarification (developer interruption cost)
  4 SUGGEST     offer 'did you mean' alternative when report names an unresolved symbol
                (never assumes silently; simulated user confirms iff candidate matches)
  5 VERIFY_FIX  propose a fix for current evidence & run runtime sandbox verifier
                (visible test + visible suite; NEVER hidden tests)
  6 ANSWER_FIX  submit the fix to the developer (terminal; reuses draft if already generated)
  7 ABSTAIN     honestly refuse (terminal; +0.5 if unsolvable, -0.5 if solvable)

Every action changes what happens next and is strictly masked when invalid/redundant.
Nothing from hidden tests, ground truth, repo name, or case_id enters the observation vector.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from repoguard_v2.bugfix.features import BugFixState, N_BUGFIX_FEATURES, to_bugfix_vector
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable, FixOutcomeSlot

BUGFIX_ACTIONS = (
    "SEARCH",
    "INSPECT",
    "RUN_TEST",
    "ASK",
    "SUGGEST",
    "VERIFY_FIX",
    "ANSWER_FIX",
    "ABSTAIN",
)
SEARCH, INSPECT, RUN_TEST, ASK, SUGGEST, VERIFY_FIX, ANSWER_FIX, ABSTAIN = range(8)

DEFAULT_BUGFIX_CFG: dict[str, Any] = {
    "rl": {
        "max_steps": 6,
        "gamma": 0.99,
        "lambda_grid": [0.5, 1.0, 4.0],  # Quick, Balanced (default), Strict
        "lambda_min": 0.25,
        "lambda_max": 4.0,
    },
    "reward": {
        "r_fixed": 1.0,
        "r_abstain_correct": 0.5,  # abstaining when unsolvable
        "r_abstain_false": -0.5,  # abstaining when solvable
        "wrong_fix_scale": 1.0,  # wrong_fix penalty = -lambda * scale
        "hidden_fail_extra": 0.25,  # extra penalty if fix cheated visible tests but failed hidden
        "inconclusive_scale": 0.6,  # penalty for submitting inconclusive/unapplied patch
        "cost_search": 0.02,
        "cost_inspect": 0.03,
        "cost_run_test": 0.08,
        "cost_ask": 0.10,
        "cost_suggest": 0.05,
        "cost_verify_fix": 0.07,
        "cost_per_1k_tokens": 0.04,
    },
    "dqn": {
        "episodes": 8000,
        "hidden": [64, 64],
        "lr": 0.001,
        "batch_size": 64,
        "buffer_size": 25000,
        "warmup": 500,
        "target_sync_every": 250,
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay_steps": 12000,
        "double_dqn": True,
        "weight_decay": 1e-4,  # anti-overfitting for small datasets
    },
}


def bugfix_terminal_reward(outcome: str, lam: float, cfg: dict[str, Any]) -> float:
    r = cfg["reward"]
    if outcome == "fixed":
        return r["r_fixed"]
    if outcome == "wrong_fix_hidden_fail":
        return -lam * (r["wrong_fix_scale"] + r["hidden_fail_extra"])
    if outcome in ("wrong_fix", "malformed"):
        return -lam * r["wrong_fix_scale"]
    if outcome == "inconclusive":
        return -lam * r["inconclusive_scale"]
    if outcome == "abstain_correct":
        return r["r_abstain_correct"]
    if outcome == "abstain_false":
        return r["r_abstain_false"]
    raise ValueError(f"Unknown bugfix outcome: {outcome}")


def bugfix_answer_threshold(lam: float, cfg: dict[str, Any]) -> float:
    """Decision-theoretic min P(fixed) for ANSWER_FIX to beat ABSTAIN on a solvable case."""
    r = cfg["reward"]
    a = -r["r_abstain_false"]
    penalty = lam * r["wrong_fix_scale"]
    return max(0.0, min(1.0, (penalty - a) / (r["r_fixed"] + penalty)))


@dataclass
class BugFixEpisodeRecord:
    case_id: str
    repo: str
    split: str
    unsolvable: bool
    risk_lambda: float
    actions: list[str] = field(default_factory=list)
    reward: float = 0.0
    outcome: str = ""
    visible_verdict: str = ""
    step_cost: float = 0.0
    tokens: int = 0
    final_slot: str = ""


class BugFixEnv:
    n_actions = len(BUGFIX_ACTIONS)
    obs_dim = N_BUGFIX_FEATURES

    def __init__(
        self,
        tables: list[BugFixOutcomeTable],
        cfg: dict[str, Any] | None = None,
        seed: int = 0,
        feature_mask: np.ndarray | None = None,
    ) -> None:
        if not tables:
            raise ValueError("BugFixEnv requires at least one outcome table")
        self.tables = tables
        self.cfg = cfg or DEFAULT_BUGFIX_CFG
        self.max_steps = int(self.cfg["rl"]["max_steps"])
        self.lmin = float(self.cfg["rl"]["lambda_min"])
        self.lmax = float(self.cfg["rl"]["lambda_max"])
        self.rc = self.cfg["reward"]
        self.rng = random.Random(seed)
        self.feature_mask = feature_mask
        self.table: BugFixOutcomeTable | None = None
        self.st: BugFixState | None = None
        self.record: BugFixEpisodeRecord | None = None
        self._charged_slots: set[str] = set()
        self._suggest_confirmed: bool = False

    def sample_lambda(self) -> float:
        return math.exp(self.rng.uniform(math.log(self.lmin), math.log(self.lmax)))

    def obs(self) -> np.ndarray:
        assert self.st is not None
        v = to_bugfix_vector(self.st, self.max_steps, self.lmin, self.lmax)
        return v * self.feature_mask if self.feature_mask is not None else v

    def valid_mask(self) -> np.ndarray:
        assert self.st is not None and self.table is not None
        m = np.zeros(self.n_actions, dtype=bool)
        last = self.st.step >= self.max_steps - 1
        rf = self.st.report_feats
        unresolved_sym = rf.get("has_named_symbol", 0.0) >= 0.5 and rf.get("symbol_resolved", 1.0) < 1.0
        no_sym = rf.get("has_named_symbol", 0.0) < 0.5
        # Once the user confirmed a SUGGEST target, SEARCH is redundant (code is already grounded).
        m[SEARCH] = (not self.st.did_search) and (not self._suggest_confirmed) and (not last)
        # INSPECT expands related context around either SEARCH or confirmed SUGGEST code.
        m[INSPECT] = (self.st.did_search or self._suggest_confirmed) and (not self.st.did_inspect) and (not last)
        m[RUN_TEST] = (not self.st.did_run_test) and (not last)
        m[ASK] = (not self.st.did_ask) and (not last)
        # SUGGEST is meaningful when a symbol is unresolved OR no symbol was named (possible renamed/described fn)
        m[SUGGEST] = (not self.st.did_suggest) and (unresolved_sym or no_sym) and (not last)
        m[VERIFY_FIX] = (not self.st.did_verify_fix) and (not last)
        m[ANSWER_FIX] = True
        m[ABSTAIN] = True
        return m

    def _charge_slot_tokens(self, slot: FixOutcomeSlot) -> float:
        if slot.slot_key in self._charged_slots:
            return 0.0
        self._charged_slots.add(slot.slot_key)
        self.st.tokens += slot.tokens  # type: ignore[union-attr]
        return float(self.rc["cost_per_1k_tokens"]) * slot.tokens / 1000.0

    def _current_slot(self) -> FixOutcomeSlot:
        assert self.table is not None and self.st is not None
        return self.table.get_slot(
            did_search=self.st.did_search,
            did_inspect=self.st.did_inspect,
            did_run_test=self.st.did_run_test,
            did_ask=self.st.did_ask,
            did_suggest_confirmed=self._suggest_confirmed,
        )

    def reset(
        self,
        table: BugFixOutcomeTable | None = None,
        risk_lambda: float | None = None,
    ) -> np.ndarray:
        self.table = table if table is not None else self.rng.choice(self.tables)
        lam = float(risk_lambda) if risk_lambda is not None else self.sample_lambda()
        self._charged_slots = set()
        self._suggest_confirmed = False
        self.st = BugFixState(report_feats=dict(self.table.report_feats), risk_lambda=lam)
        self.record = BugFixEpisodeRecord(
            case_id=self.table.case_id,
            repo=self.table.repo,
            split=self.table.split,
            unsolvable=self.table.unsolvable,
            risk_lambda=lam,
        )
        return self.obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        assert self.table is not None and self.st is not None and self.record is not None
        if not self.valid_mask()[action]:
            raise ValueError(f"Invalid action {BUGFIX_ACTIONS[action]} in current state")
        self.record.actions.append(BUGFIX_ACTIONS[action])
        self.st.step += 1
        reward = 0.0
        cost = 0.0
        done = False

        if action == SEARCH:
            self.st.did_search = True
            self.st.retrieval_feats = dict(self.table.search_feats)
            self.st.did_verify_fix = False
            cost = float(self.rc["cost_search"])
        elif action == INSPECT:
            self.st.did_inspect = True
            self.st.retrieval_feats = dict(self.table.inspect_feats)
            self.st.did_verify_fix = False
            cost = float(self.rc["cost_inspect"])
        elif action == RUN_TEST:
            self.st.did_run_test = True
            self.st.test_feats = dict(self.table.test_feats)
            self.st.did_verify_fix = False
            cost = float(self.rc["cost_run_test"])
        elif action == ASK:
            self.st.did_ask = True
            self.st.dialog_feats["ask_gave_new_info"] = float(self.table.ask_gave_new_info)
            self.st.did_verify_fix = False
            cost = float(self.rc["cost_ask"])
        elif action == SUGGEST:
            self.st.did_suggest = True
            found = bool(self.table.suggest_found_match)
            self.st.dialog_feats["suggest_found_match"] = float(found)
            # Realistic simulated user: confirms ONLY if an offered top-3 candidate is the
            # intended target function (suggest_matches_target is offline-only, never in obs!).
            confirmed = bool(found and self.table.suggest_matches_target)
            self._suggest_confirmed = confirmed
            self.st.dialog_feats["suggest_confirmed"] = float(confirmed)
            if confirmed:
                # Re-ground retrieval features cleanly once the developer confirms the right symbol.
                self.st.retrieval_feats = {
                    **self.table.search_feats,
                    "evidence_has_symbol": 1.0,
                    "retr_top1": max(self.table.search_feats.get("retr_top1", 0.0), 0.75),
                }
            self.st.did_verify_fix = False
            cost = float(self.rc["cost_suggest"])
        elif action == VERIFY_FIX:
            slot = self._current_slot()
            tok_c = self._charge_slot_tokens(slot)
            cost = float(self.rc["cost_verify_fix"]) + tok_c
            self.st.verify_feats = slot.to_verify_feats()
            self.st.did_verify_fix = True
        elif action == ANSWER_FIX:
            done = True
            slot = self._current_slot()
            cost = self._charge_slot_tokens(slot)
            reward += bugfix_terminal_reward(slot.graded_outcome, self.st.risk_lambda, self.cfg)
            self.record.outcome = slot.graded_outcome
            self.record.visible_verdict = slot.visible_verdict
            self.record.final_slot = slot.slot_key
        elif action == ABSTAIN:
            done = True
            outcome = "abstain_correct" if self.table.unsolvable else "abstain_false"
            reward += bugfix_terminal_reward(outcome, self.st.risk_lambda, self.cfg)
            self.record.outcome = outcome
            self.record.visible_verdict = "abstain"
            self.record.final_slot = "ABSTAIN"

        reward -= cost
        self.record.step_cost += cost
        self.record.reward += reward
        self.record.tokens = self.st.tokens
        next_mask = self.valid_mask() if not done else np.zeros(self.n_actions, dtype=bool)
        return self.obs(), reward, done, {"mask": next_mask}


def run_bugfix_episode(
    env: BugFixEnv,
    policy,
    table: BugFixOutcomeTable | None = None,
    risk_lambda: float | None = None,
) -> BugFixEpisodeRecord:
    obs = env.reset(table, risk_lambda)
    done = False
    while not done:
        action = int(policy(obs, env.valid_mask(), env))
        obs, _, done, _ = env.step(action)
    assert env.record is not None
    return env.record
