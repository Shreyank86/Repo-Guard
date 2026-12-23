"""Unit tests for Gate 2: leakage prevention, BugFixEnv, actions, baselines, and project splits."""

from __future__ import annotations

import numpy as np

from repoguard_v2.bugfix.controller_baselines import (
    always_abstain,
    llm_only,
    make_bugfix_rule_based,
    oracle_best_action,
    search_test_verify,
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
    BUGFIX_ACTIONS,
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
from repoguard_v2.bugfix.outcomes import BugFixOutcomeTable, FixOutcomeSlot


def _make_table(
    case_id: str,
    repo: str,
    split: str,
    *,
    resolved: float = 1.0,
    has_sym: float = 1.0,
    has_tb: float = 1.0,
    near_miss: float = 0.0,
    suggest_match: bool = False,
    unsolvable: bool = False,
    l1_out: str = "wrong_fix",
    l2_out: str = "fixed",
    l3_out: str = "fixed",
    suggest_out: str = "fixed",
) -> BugFixOutcomeTable:
    def slot(k: str, out: str, toks: int = 500) -> FixOutcomeSlot:
        vis = "pass" if out == "fixed" else ("inconclusive" if out.startswith("abstain") else "fail")
        return FixOutcomeSlot(k, toks, out.startswith("abstain"), False, vis != "inconclusive", vis, out, out == "fixed")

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
        suggest_found_match=suggest_match,
        suggest_top_qualname="mod.real_fn" if suggest_match else "",
        suggest_candidates=[{"qualname": "mod.real_fn"}] if suggest_match else [],
        ask_gave_new_info=True,
        retrieved_hit_target=bool(resolved),
        slots={
            "L0": slot("L0", "wrong_fix", 200),
            "L1_search": slot("L1_search", l1_out, 500),
            "L1_inspect": slot("L1_inspect", l1_out, 700),
            "L1_suggest": slot("L1_suggest", suggest_out, 520),
            "L1_test": slot("L1_test", "wrong_fix", 450),
            "L1_ask": slot("L1_ask", "wrong_fix", 450),
            "L2_search_test": slot("L2_search_test", l2_out, 700),
            "L2_inspect_test": slot("L2_inspect_test", l2_out, 850),
            "L2_suggest_test": slot("L2_suggest_test", suggest_out, 750),
            "L2_search_ask": slot("L2_search_ask", l3_out, 680),
            "L3_full": slot("L3_full", l3_out, 900),
        },
    )


def test_no_truth_or_identity_features_in_observation():
    forbidden_tokens = {"case", "id", "repo", "mutation", "style", "hidden", "unsolvable", "original", "gold", "truth"}
    for name in BUGFIX_FEATURE_NAMES:
        tokens = set(name.lower().split("_"))
        bad = tokens & forbidden_tokens
        assert not bad, f"Forbidden feature token(s) {bad} in feature name: {name}"
    # Changing hidden/truth metadata must NOT change step-0 observation vector
    t1 = _make_table("c1", "repoA", "train", unsolvable=False, l1_out="fixed", l2_out="fixed", l3_out="fixed")
    t2 = _make_table("c2", "repoB", "test", unsolvable=True, l1_out="wrong_fix", l2_out="wrong_fix", l3_out="wrong_fix")
    env = BugFixEnv([t1, t2], DEFAULT_BUGFIX_CFG)
    o1 = env.reset(t1, risk_lambda=1.0)
    o2 = env.reset(t2, risk_lambda=1.0)
    assert o1.shape == (N_BUGFIX_FEATURES,)
    assert np.allclose(o1, o2), "Hidden/truth/repo/id fields leaked into step-0 observation!"


def test_suggest_ask_run_test_and_verify_actions():
    typo_case = _make_table("typo", "r1", "train", resolved=0.0, near_miss=0.82, suggest_match=True, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed")
    env = BugFixEnv([typo_case], DEFAULT_BUGFIX_CFG)
    env.reset(typo_case, risk_lambda=1.0)
    mask = env.valid_mask()
    assert mask[SUGGEST] and mask[SEARCH] and mask[RUN_TEST] and mask[ASK]
    obs, _, done, _ = env.step(SUGGEST)
    assert not done
    assert obs[BUGFIX_FEATURE_NAMES.index("suggest_confirmed")] == 1.0
    obs, _, done, _ = env.step(VERIFY_FIX)
    assert not done
    assert obs[BUGFIX_FEATURE_NAMES.index("verify_pass")] == 1.0
    _, _, done, _ = env.step(ANSWER_FIX)
    assert done and env.record.outcome == "fixed"


def test_reward_threshold_increases_with_lambda():
    t_quick = bugfix_answer_threshold(0.5, DEFAULT_BUGFIX_CFG)
    t_bal = bugfix_answer_threshold(1.0, DEFAULT_BUGFIX_CFG)
    t_strict = bugfix_answer_threshold(4.0, DEFAULT_BUGFIX_CFG)
    assert t_quick < t_bal < t_strict
    assert bugfix_terminal_reward("wrong_fix_hidden_fail", 1.0, DEFAULT_BUGFIX_CFG) < bugfix_terminal_reward("wrong_fix", 1.0, DEFAULT_BUGFIX_CFG)


def test_rule_based_handles_typo_missing_and_unsolvable():
    tables = [
        _make_table("precise", "r1", "train", l1_out="fixed", l2_out="fixed"),
        _make_table("typo", "r1", "train", resolved=0.0, near_miss=0.82, suggest_match=True, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed"),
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
        _make_table("b", "repo2", "val", resolved=0.0, near_miss=0.8, suggest_match=True, l1_out="wrong_fix", l2_out="wrong_fix", suggest_out="fixed"),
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

    # Strict vs Quick check on rule baseline
    by_lam = evaluate_bugfix_policy(tables, make_bugfix_rule_based(DEFAULT_BUGFIX_CFG), DEFAULT_BUGFIX_CFG, [0.5, 4.0])
    mono = check_lambda_monotonicity(by_lam, quick=0.5, strict=4.0)
    assert mono["passes_wrong_fix_check"] and mono["passes_abstain_check"]
    assert llm_only(np.zeros(N_BUGFIX_FEATURES), np.ones(8, bool), BugFixEnv(tables)) == ANSWER_FIX
    assert always_abstain(np.zeros(N_BUGFIX_FEATURES), np.ones(8, bool), BugFixEnv(tables)) == ABSTAIN


def test_evidence_prompts_never_leak_original_unmutated_code():
    from pathlib import Path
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
            full_text = "\n".join(m["content"] for m in msgs)
            assert orig not in full_text, f"LEAKED original_func_code in slot {skey} of {c.case_id}!"

