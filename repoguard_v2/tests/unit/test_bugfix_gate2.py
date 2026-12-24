"""Unit tests for Gate 2: zero leakage, exact zero-fallback replay, realistic SUGGEST, and LOPO."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from repoguard_v2.bugfix.controller_baselines import (
    always_abstain,
    llm_only,
    make_bugfix_rule_based,
)
from repoguard_v2.bugfix.diversity import (
    analyze_oracle_diversity,
    check_lambda_monotonicity,
    evaluate_bugfix_policy,
    leave_projects_out_folds,
)
from repoguard_v2.bugfix.env import (
    ABSTAIN,
    ANSWER_FIX,
    ASK,
    DEFAULT_BUGFIX_CFG,
    RUN_TEST,
    SEARCH,
    SUGGEST,
    VERIFY_FIX,
    BugFixEnv,
    bugfix_answer_threshold,
    bugfix_terminal_reward,
    run_bugfix_episode,
)
from repoguard_v2.bugfix.features import BUGFIX_FEATURE_NAMES, N_BUGFIX_FEATURES
from repoguard_v2.bugfix.outcomes import (
    BugFixOutcomeTable,
    FixOutcomeSlot,
    all_exact_slot_keys,
    parse_slot_key,
)


def _make_table(
    case_id: str,
    repo: str,
    split: str,
    *,
    resolved: float = 1.0,
    has_sym: float = 1.0,
    has_tb: float = 1.0,
    near_miss: float = 0.0,
    suggest_found: bool = False,
    suggest_matches_target: bool = False,
    unsolvable: bool = False,
    l1_out: str = "wrong_fix",
    l2_out: str = "fixed",
    l3_out: str = "fixed",
    suggest_out: str = "fixed",
) -> BugFixOutcomeTable:
    def slot(k: str, out: str, toks: int = 500) -> FixOutcomeSlot:
        vis = "pass" if out == "fixed" else ("inconclusive" if out.startswith("abstain") else "fail")
        return FixOutcomeSlot(k, toks, out.startswith("abstain"), False, vis != "inconclusive", vis, out, out == "fixed")

    slots: dict[str, FixOutcomeSlot] = {}
    for k in all_exact_slot_keys(include_suggest=suggest_matches_target):
        c_src, has_i, has_t, has_a = parse_slot_key(k)
        if unsolvable:
            out = "wrong_fix"
        elif c_src == "suggest":
            out = suggest_out
        elif c_src == "search" and has_t and has_a:
            out = l3_out
        elif c_src == "search" and has_t:
            out = l2_out
        elif c_src == "search":
            out = l1_out
        elif has_t and has_a:
            out = l3_out
        else:
            out = "wrong_fix"
        slots[k] = slot(k, out, 300 + 200 * (c_src != "none") + 150 * has_i + 150 * has_t + 100 * has_a)

    return BugFixOutcomeTable(
        case_id=case_id,
        repo=repo,
        split=split,
        unsolvable=unsolvable,
        report_feats={
            "has_named_symbol": has_sym,
            "symbol_resolved": resolved,
            "symbol_ambiguous": 0.0,
            "near_miss_score": near_miss,
            "has_named_file": 1.0,
            "named_file_exists": 1.0,
            "has_traceback_cue": has_tb,
            "has_test_name_cue": 1.0,
            "report_length_norm": 0.4,
        },
        search_feats={"retr_top1": 0.8 if resolved else 0.2, "retr_margin": 0.3, "method_agreement": 0.75, "evidence_has_symbol": resolved, "evidence_count_norm": 0.5},
        inspect_feats={"retr_top1": 0.85 if resolved else 0.3, "retr_margin": 0.3, "method_agreement": 0.75, "evidence_has_symbol": resolved, "evidence_count_norm": 0.75},
        test_feats={"test_has_traceback": 1.0, "test_is_assertion": 1.0, "test_is_runtime_err": 0.0},
        suggest_found_match=suggest_found,
        suggest_top_qualname="mod.real_fn" if suggest_found else "",
        suggest_candidates=[{"qualname": "mod.real_fn" if suggest_matches_target else "mod.wrong_fn", "file": "mod.py", "name": "real_fn" if suggest_matches_target else "wrong_fn"}] if suggest_found else [],
        ask_gave_new_info=True,
        retrieved_hit_target=bool(resolved),
        suggest_matches_target=suggest_matches_target,
        suggest_confirmed_qualname="mod.real_fn" if suggest_matches_target else "",
        slots=slots,
    )


def test_no_truth_or_identity_features_in_observation():
    forbidden_tokens = {"case", "id", "repo", "mutation", "style", "hidden", "unsolvable", "original", "gold", "truth", "target"}
    for name in BUGFIX_FEATURE_NAMES:
        tokens = set(name.lower().split("_"))
        bad = tokens & forbidden_tokens
        assert not bad, f"Forbidden feature token(s) {bad} in feature name: {name}"
    t1 = _make_table("c1", "repoA", "train", unsolvable=False, suggest_found=True, suggest_matches_target=True)
    t2 = _make_table("c2", "repoB", "test", unsolvable=True, suggest_found=True, suggest_matches_target=False)
    env = BugFixEnv([t1, t2], DEFAULT_BUGFIX_CFG)
    o1 = env.reset(t1, risk_lambda=1.0)
    o2 = env.reset(t2, risk_lambda=1.0)
    assert o1.shape == (N_BUGFIX_FEATURES,)
    assert np.allclose(o1, o2), "Hidden/truth/repo/id/suggest_matches_target leaked into step-0 observation!"


def test_exact_replay_raises_keyerror_instead_of_fallback():
    t = _make_table("c1", "r1", "train")
    # Delete ONLY c=none|i=0|t=0|a=1 (ASK only) — must raise KeyError, NOT fall back to search/full!
    del t.slots["c=none|i=0|t=0|a=1"]
    env = BugFixEnv([t], DEFAULT_BUGFIX_CFG)
    env.reset(t, risk_lambda=1.0)
    env.step(ASK)
    with pytest.raises(KeyError, match="no fallback allowed"):
        env.step(VERIFY_FIX)


def test_suggest_only_confirms_when_candidate_matches_intended_target():
    # Wrong candidate offered -> simulated user MUST reject!
    wrong_sug = _make_table("wrong", "r1", "train", resolved=0.0, near_miss=0.82, suggest_found=True, suggest_matches_target=False, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed")
    env = BugFixEnv([wrong_sug], DEFAULT_BUGFIX_CFG)
    env.reset(wrong_sug, risk_lambda=1.0)
    obs, _, _, _ = env.step(SUGGEST)
    assert obs[BUGFIX_FEATURE_NAMES.index("suggest_found_match")] == 1.0
    assert obs[BUGFIX_FEATURE_NAMES.index("suggest_confirmed")] == 0.0
    # And SEARCH must STILL be valid because user rejected the wrong suggestion
    assert env.valid_mask()[SEARCH]
    env.step(ANSWER_FIX)
    assert env.record.final_slot == "c=none|i=0|t=0|a=0"

    # Right candidate offered -> simulated user confirms and SEARCH becomes masked (redundant)
    right_sug = _make_table("right", "r1", "train", resolved=0.0, near_miss=0.82, suggest_found=True, suggest_matches_target=True, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed")
    env2 = BugFixEnv([right_sug], DEFAULT_BUGFIX_CFG)
    env2.reset(right_sug, risk_lambda=1.0)
    obs2, _, _, _ = env2.step(SUGGEST)
    assert obs2[BUGFIX_FEATURE_NAMES.index("suggest_confirmed")] == 1.0
    assert not env2.valid_mask()[SEARCH]
    env2.step(VERIFY_FIX)
    env2.step(ANSWER_FIX)
    assert env2.record.outcome == "fixed"
    assert env2.record.final_slot == "c=suggest|i=0|t=0|a=0"


def test_exhaustive_every_reachable_sequence_maps_to_exact_slot():
    """Walk EVERY reachable valid action sequence up to max_steps and verify zero missing slots."""
    visited_slots: set[str] = set()
    n_terminal = 0

    for sug_match in (False, True):
        t = _make_table(
            f"ex_{sug_match}",
            "r1",
            "train",
            resolved=0.0,
            near_miss=0.8,
            suggest_found=True,
            suggest_matches_target=sug_match,
        )
        env = BugFixEnv([t], DEFAULT_BUGFIX_CFG)
        env.reset(t, risk_lambda=1.0)

        def dfs(state_env: BugFixEnv) -> None:
            nonlocal n_terminal
            mask = state_env.valid_mask()
            snap_st = copy.deepcopy(state_env.st)
            snap_rec = copy.deepcopy(state_env.record)
            snap_ch = set(state_env._charged_slots)
            snap_sc = state_env._suggest_confirmed
            for a in np.flatnonzero(mask):
                state_env.st = copy.deepcopy(snap_st)
                state_env.record = copy.deepcopy(snap_rec)
                state_env._charged_slots = set(snap_ch)
                state_env._suggest_confirmed = snap_sc
                # Avoid combinatorial blowup from repeating VERIFY_FIX only — still tests every evidence bit combo!
                if a == VERIFY_FIX and state_env.st.step >= 3:
                    continue
                _, _, done, _ = state_env.step(int(a))
                if done:
                    n_terminal += 1
                    if a == ANSWER_FIX:
                        visited_slots.add(state_env.record.final_slot)
                else:
                    dfs(state_env)

        dfs(env)

    assert n_terminal > 100
    assert visited_slots == set(all_exact_slot_keys(include_suggest=True))


def test_reward_threshold_increases_with_lambda():
    t_quick = bugfix_answer_threshold(0.5, DEFAULT_BUGFIX_CFG)
    t_bal = bugfix_answer_threshold(1.0, DEFAULT_BUGFIX_CFG)
    t_strict = bugfix_answer_threshold(4.0, DEFAULT_BUGFIX_CFG)
    assert t_quick < t_bal < t_strict
    assert bugfix_terminal_reward("wrong_fix_hidden_fail", 1.0, DEFAULT_BUGFIX_CFG) < bugfix_terminal_reward("wrong_fix", 1.0, DEFAULT_BUGFIX_CFG)


def test_rule_based_handles_typo_missing_and_unsolvable():
    tables = [
        _make_table("precise", "r1", "train", l1_out="fixed", l2_out="fixed"),
        _make_table("typo", "r1", "train", resolved=0.0, near_miss=0.82, suggest_found=True, suggest_matches_target=True, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed"),
        _make_table("missing", "r2", "val", has_tb=False, l1_out="wrong_fix", l2_out="fixed", l3_out="fixed"),
        _make_table("unsolv", "r3", "test", unsolvable=True, l1_out="wrong_fix", l2_out="wrong_fix", l3_out="wrong_fix"),
    ]
    env = BugFixEnv(tables, DEFAULT_BUGFIX_CFG)
    rule = make_bugfix_rule_based(DEFAULT_BUGFIX_CFG)

    r_prec = run_bugfix_episode(env, rule, tables[0], 1.0)
    assert r_prec.outcome == "fixed" and r_prec.actions[0] == "SEARCH"

    r_typo = run_bugfix_episode(env, rule, tables[1], 1.0)
    assert r_typo.outcome == "fixed" and r_typo.actions[0] == "SUGGEST"

    r_miss = run_bugfix_episode(env, rule, tables[2], 1.0)
    assert r_miss.outcome == "fixed" and "RUN_TEST" in r_miss.actions

    r_uns = run_bugfix_episode(env, rule, tables[3], 4.0)
    assert r_uns.outcome == "abstain_correct"


def test_diversity_and_leave_projects_out_folds():
    tables = [
        _make_table("a", "repo1", "train", l1_out="fixed", l2_out="fixed"),
        _make_table("b", "repo2", "val", resolved=0.0, near_miss=0.8, suggest_found=True, suggest_matches_target=True, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed"),
        _make_table("c", "repo3", "test", has_tb=False, l1_out="wrong_fix", l2_out="wrong_fix", l3_out="fixed"),
        _make_table("d", "repo3", "test", unsolvable=True, l1_out="wrong_fix", l2_out="wrong_fix", l3_out="wrong_fix"),
    ]
    div = analyze_oracle_diversity(tables, DEFAULT_BUGFIX_CFG, lam=1.0, max_depth=4)
    assert div["n_distinct_oracle_sequences"] >= 3
    assert div["gate2_diverse"] is True

    folds = leave_projects_out_folds(tables)
    assert len(folds) == 3
    for held, tr, te in folds:
        assert all(t.repo != held for t in tr)
        assert all(t.repo == held for t in te)

    by_lam = evaluate_bugfix_policy(tables, make_bugfix_rule_based(DEFAULT_BUGFIX_CFG), DEFAULT_BUGFIX_CFG, [0.5, 4.0])
    mono = check_lambda_monotonicity(by_lam, quick=0.5, strict=4.0)
    assert mono["passes_wrong_fix_check"] and mono["passes_abstain_check"]
    assert llm_only(np.zeros(N_BUGFIX_FEATURES), np.ones(8, bool), BugFixEnv(tables)) == ANSWER_FIX
    assert always_abstain(np.zeros(N_BUGFIX_FEATURES), np.ones(8, bool), BugFixEnv(tables)) == ABSTAIN


def test_evidence_prompts_exact_isolation_and_no_original_leak():
    from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
    from repoguard_v2.bugfix.evidence_prompts import build_real_evidence_slots
    from repoguard_v2.bugfix.io import load_cases
    from repoguard_v2.config import load_config
    from repoguard_v2.indexing.index_store import build_index
    from repoguard_v2.retrieval.hybrid import HybridRetriever

    cases_path = Path(__file__).resolve().parents[2] / "data" / "bugfix_pilot" / "cases.jsonl"
    repo_dir = Path(__file__).resolve().parents[3] / "data" / "repos" / "python-dotenv"
    if not cases_path.is_file() or not repo_dir.is_dir():
        return
    cases = [c for c in load_cases(cases_path) if c.repo == "python-dotenv"][:5]
    cfg = load_config()
    idx = build_index(repo_dir, "python-dotenv", cfg)
    ret = HybridRetriever(idx, cfg)
    dym = DidYouMeanEngine(idx, use_embeddings=False)
    for c in cases:
        orig = c.original_func_code.strip()
        slots = build_real_evidence_slots(c, idx, ret, dym, top_k=4)
        for skey, msgs in slots.items():
            user_txt = msgs[1]["content"]
            c_src, has_i, has_t, has_a = parse_slot_key(skey)
            assert orig not in user_txt, f"LEAKED original_func_code in slot {skey} of {c.case_id}!"
            assert ("Primary code:\n" in user_txt) == (c_src != "none"), f"primary mismatch in {skey}"
            assert ("Failing test output:\n" in user_txt) == has_t, f"test mismatch in {skey}"
            if not has_a and c_src != "suggest":
                assert "Developer clarification:\n" not in user_txt, f"user_answer leaked in {skey}"
            if not has_i:
                assert "Related code:\n" not in user_txt, f"related_code leaked in {skey}"
