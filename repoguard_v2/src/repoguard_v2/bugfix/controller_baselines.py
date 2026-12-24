"""Non-RL controllers and supervised next-action MLP baseline for BugFixEnv.

All baselines operate on the exact same observation vector, valid-action masks,
step budget, costs, and risk setting ``lambda`` as the RL controller.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from repoguard_v2.bugfix.env import (
    ABSTAIN,
    ANSWER_FIX,
    ASK,
    INSPECT,
    RUN_TEST,
    SEARCH,
    SUGGEST,
    VERIFY_FIX,
    BugFixEnv,
    run_bugfix_episode,
)
from repoguard_v2.bugfix.features import BUGFIX_FEATURE_NAMES
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable

F = {n: i for i, n in enumerate(BUGFIX_FEATURE_NAMES)}
BugFixPolicy = Callable[[np.ndarray, np.ndarray, BugFixEnv], int]


def _first_valid(mask: np.ndarray, *prefs: int) -> int:
    for a in prefs:
        if mask[a]:
            return a
    return int(np.flatnonzero(mask)[0])


def llm_only(obs: np.ndarray, mask: np.ndarray, env: BugFixEnv) -> int:
    return ANSWER_FIX


def always_abstain(obs: np.ndarray, mask: np.ndarray, env: BugFixEnv) -> int:
    return ABSTAIN


def search_and_fix(obs: np.ndarray, mask: np.ndarray, env: BugFixEnv) -> int:
    return SEARCH if mask[SEARCH] else ANSWER_FIX


def search_test_verify(obs: np.ndarray, mask: np.ndarray, env: BugFixEnv) -> int:
    if mask[SEARCH]:
        return SEARCH
    if mask[RUN_TEST]:
        return RUN_TEST
    if mask[VERIFY_FIX]:
        return VERIFY_FIX
    if obs[F["verify_pass"]] >= 0.5:
        return ANSWER_FIX
    return ABSTAIN


def make_bugfix_rule_based(cfg: dict[str, Any]) -> BugFixPolicy:
    """Strong hand-written risk-aware controller over runtime-only features.

    Designed to be a serious, fair opponent for DQN across Quick (0.5), Balanced (1.0),
    and Strict (4.0) risk settings:
    1. If a named symbol is unresolved/missing and SUGGEST has a match -> SUGGEST.
    2. Gather code via SEARCH if neither searched nor confirmed.
    3. Gather missing traceback via RUN_TEST when no traceback cue exists.
    4. Escalate with INSPECT when retrieval is weak or unclear before verifying.
    5. Verify draft via VERIFY_FIX; if pass -> ANSWER_FIX.
    6. On Quick (lambda <= 0.5): tolerate inconclusive/unverified draft without extra ASK
       cost when not explicitly refused.
    7. On Balanced/Strict: escalate systematically through remaining high-signal actions
       (RUN_TEST -> ASK -> INSPECT), re-verifying after new evidence, and ABSTAIN only
       when evidence is exhausted and verification still fails/is inconclusive.
    """

    def policy(obs: np.ndarray, mask: np.ndarray, env: BugFixEnv) -> int:
        lam = env.st.risk_lambda if env.st is not None else 1.0
        unresolved = obs[F["has_named_symbol"]] >= 0.5 and obs[F["symbol_resolved"]] < 1.0
        no_sym = obs[F["has_named_symbol"]] < 0.5
        has_tb = obs[F["has_traceback_cue"]] >= 0.5 or obs[F["test_has_traceback"]] >= 0.5
        weak_retr = obs[F["retr_top1"]] < 0.45
        did_search = obs[F["did_search"]] >= 0.5
        confirmed = obs[F["suggest_confirmed"]] >= 0.5
        did_verify = obs[F["did_verify_fix"]] >= 0.5

        # 1. Resolve typo / renamed / unmentioned symbol via user confirmation first
        if (unresolved or no_sym) and mask[SUGGEST] and obs[F["near_miss_score"]] >= 0.48:
            return SUGGEST

        # 2. Gather code if not yet searched or confirmed
        if not did_search and not confirmed and mask[SEARCH]:
            return SEARCH

        # 3. Gather failing test output if no traceback cue yet (skip on ultra-quick if retrieval is strong)
        if not has_tb and mask[RUN_TEST] and (lam > 0.5 or weak_retr):
            return RUN_TEST

        # 4. If retrieval is weak and we haven't verified yet, pull structural context before asking user
        if weak_retr and not confirmed and mask[INSPECT] and not did_verify:
            return INSPECT

        # 5. Quick shortcut: if evidence looks strong and we haven't run test, verify directly
        if not did_verify and mask[VERIFY_FIX]:
            return VERIFY_FIX

        # 6. Already verified: act on verdict + risk setting
        if did_verify:
            if obs[F["verify_pass"]] >= 0.5:
                return ANSWER_FIX
            # Quick mode preserves coverage on inconclusive (non-abstained, non-failed) patches
            if (
                lam <= 0.5
                and obs[F["verify_inconclusive"]] >= 0.5
                and obs[F["draft_abstained"]] < 0.5
                and obs[F["draft_malformed"]] < 0.5
            ):
                return ANSWER_FIX
            # Escalate systematically before giving up (more willing to pay cost when risk is higher)
            if mask[RUN_TEST]:
                return RUN_TEST
            if mask[ASK] and (lam >= 1.0 or not has_tb or weak_retr):
                return ASK
            if mask[INSPECT]:
                return INSPECT
            if lam <= 0.5 and obs[F["verify_fail"]] < 0.5 and obs[F["draft_abstained"]] < 0.5:
                return ANSWER_FIX
            return ABSTAIN

        # Step limit reached (only ANSWER_FIX / ABSTAIN valid)
        if lam <= 0.5 and (did_search or confirmed) and not weak_retr:
            return ANSWER_FIX
        return ABSTAIN

    return policy


def oracle_best_action(env: BugFixEnv, max_depth: int = 5) -> tuple[float, list[int]]:
    """Exhaustive best legal continuation from current state (for oracle diagnostics & MLP labels)."""
    mask = env.valid_mask()
    gamma = float(env.cfg["rl"]["gamma"])
    best_val = -1e18
    best_seq: list[int] = [ABSTAIN]

    # Save lightweight snapshot
    st_orig = copy.deepcopy(env.st)
    rec_orig = copy.deepcopy(env.record)
    ch_orig = set(env._charged_slots)
    sc_orig = env._suggest_confirmed

    for a in np.flatnonzero(mask):
        # Restore before trying action a
        env.st = copy.deepcopy(st_orig)
        env.record = copy.deepcopy(rec_orig)
        env._charged_slots = set(ch_orig)
        env._suggest_confirmed = sc_orig

        _, r, done, _ = env.step(int(a))
        if done or max_depth <= 1:
            val, seq = r, [int(a)]
        else:
            sub_val, sub_seq = oracle_best_action(env, max_depth=max_depth - 1)
            val, seq = r + gamma * sub_val, [int(a), *sub_seq]
        if val > best_val:
            best_val, best_seq = val, seq

    # Restore exact caller state
    env.st = st_orig
    env.record = rec_orig
    env._charged_slots = ch_orig
    env._suggest_confirmed = sc_orig
    return best_val, best_seq


def with_verify_safety_gate(
    policy: BugFixPolicy,
    strict_min_lambda: float = 0.0,
) -> BugFixPolicy:
    """Wrap any controller with a runtime-only ``verify_pass`` safety gate.

    When ``risk_lambda >= strict_min_lambda`` and the policy tries to emit ``ANSWER_FIX``:
    * if ``VERIFY_FIX`` has not been run yet and is valid, force ``VERIFY_FIX`` first;
    * if ``VERIFY_FIX`` ran and did not return ``pass``, force ``ABSTAIN`` instead.

    Never reads any hidden test or grading field — strictly runtime verification state!
    """

    def gated(obs: np.ndarray, mask: np.ndarray, env: BugFixEnv) -> int:
        action = int(policy(obs, mask, env))
        lam = env.st.risk_lambda if env.st is not None else 1.0
        if action == ANSWER_FIX and lam >= strict_min_lambda:
            did_verify = obs[F["did_verify_fix"]] >= 0.5
            ver_pass = obs[F["verify_pass"]] >= 0.5
            if not did_verify:
                if mask[VERIFY_FIX]:
                    return VERIFY_FIX
                return ABSTAIN
            if not ver_pass:
                return ABSTAIN
        return action

    return gated


def fit_supervised_mlp_policy(
    train_tables: list[BugFixOutcomeTable],
    val_tables: list[BugFixOutcomeTable],
    cfg: dict[str, Any],
    seed: int = 0,
    epochs: int = 40,
    weight_decay: float = 1e-3,
    class_weighted: bool = True,
) -> BugFixPolicy:
    """Supervised next-action MLP trained on oracle best continuations from TRAIN projects only.

    Uses inverse-frequency class weights (so majority ABSTAIN labels don't collapse the model),
    weight decay, and validation-only checkpoint selection.
    """
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415

    from repoguard_v2.controller.dqn import mlp  # noqa: PLC0415

    torch.manual_seed(seed)
    tr_env = BugFixEnv(train_tables, cfg, seed=seed)
    va_env = BugFixEnv(val_tables, cfg, seed=seed + 100)
    lambdas = cfg["rl"]["lambda_grid"]

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for t in train_tables:
        for lam in lambdas:
            obs = tr_env.reset(t, lam)
            done = False
            depth = 0
            while not done and depth < 5:
                _, seq = oracle_best_action(tr_env, max_depth=min(4, tr_env.max_steps - tr_env.st.step))  # type: ignore[union-attr]
                best_a = seq[0]
                xs.append(obs.copy())
                ys.append(best_a)
                obs, _, done, _ = tr_env.step(best_a)
                depth += 1

    x = torch.from_numpy(np.stack(xs)).float()
    y = torch.tensor(ys, dtype=torch.long)

    weights = None
    if class_weighted:
        counts = torch.bincount(y, minlength=tr_env.n_actions).float()
        w = torch.zeros(tr_env.n_actions, dtype=torch.float32)
        present = counts > 0
        w[present] = counts[present].sum() / (present.sum().float() * counts[present])
        # Damp extreme weights so rare actions don't explode gradients
        weights = torch.clamp(w, min=0.25, max=4.0)

    net = mlp(tr_env.obs_dim, cfg["dqn"]["hidden"], tr_env.n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=weight_decay)

    def make_pol(model: nn.Module) -> BugFixPolicy:
        def policy(obs: np.ndarray, mask: np.ndarray, _env: BugFixEnv) -> int:
            with torch.no_grad():
                logits = model(torch.from_numpy(obs).float()).numpy()
            logits = np.where(mask, logits, -np.inf)
            return int(np.argmax(logits))

        return policy

    best_val = -1e18
    best_state = copy.deepcopy(net.state_dict())
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx], weight=weights)
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == epochs:
            pol = make_pol(net)
            rewards = [
                run_bugfix_episode(va_env, pol, vt, lam).reward
                for vt in val_tables
                for lam in lambdas
            ]
            score = float(np.mean(rewards))
            if score > best_val:
                best_val = score
                best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    return make_pol(net)
