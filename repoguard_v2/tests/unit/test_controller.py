import dataclasses

import numpy as np
import pytest

from repoguard_v2.analysis import analyse
from repoguard_v2.config import load_config
from repoguard_v2.controller import baselines as B
from repoguard_v2.controller.env import ABSTAIN, ANSWER, AWE, INSPECT, SEARCH, VERIFY, RepoGuardEnv, run_episode
from repoguard_v2.controller.outcomes import build_outcome_table, grade
from repoguard_v2.controller.reward import answer_threshold, terminal_reward
from repoguard_v2.controller.simulation import all_sequences, simulate
from repoguard_v2.controller.train import train_dqn, train_reinforce
from repoguard_v2.llm.backends import SimulatedBackend
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.risk.features import FEATURE_NAMES, N_FEATURES, question_features
from repoguard_v2.types import Claim, ClaimType, GenerationOutput, Question
from repoguard_v2.verification.verifier import verify

CFG = load_config(overrides={"llm.mock": {"format_error_rate": 0.0, "near_miss_confusion": 1.0}})


def q(qid, text, answerable, gold=()):
    return Question(qid, "minipkg", "train", "function" if answerable else "near_miss", text, answerable,
                    [g.to_json() for g in gold])


@pytest.fixture(scope="module")
def tables(mini_index):
    qs = [
        q("a1", "Which file defines the function `minipkg.util.slugify`?", True,
          [Claim(ClaimType.DEFINED_IN, symbol="minipkg.util.slugify", file="src/minipkg/util.py")]),
        q("a2", "Which file defines the class `Job`?", True,
          [Claim(ClaimType.DEFINED_IN, symbol="minipkg.core.Job", file="src/minipkg/core.py")]),
        q("u1", "Where is the class `Jobb` defined?", False),
        q("u2", "At what wall-clock time will `every` next run in my deployed process?", False),
    ]
    r, g = HybridRetriever(mini_index, CFG), SimulatedBackend(CFG)
    return [build_outcome_table(x, mini_index, r, g, k=5) for x in qs]


def test_features_have_spec_and_no_label_leakage(mini_index):
    assert len(FEATURE_NAMES) == N_FEATURES == 32
    a = q("x", "Which file defines the class `Job`?", True)
    b = dataclasses.replace(a, answerable=False, gold_facts=[], category="near_miss", trap="t")
    fa = question_features(analyse(a.question), mini_index)
    fb = question_features(analyse(b.question), mini_index)
    assert fa == fb  # labels cannot influence features


def test_step0_features_flag_traps(mini_index):
    near = question_features(analyse("Where is the class `Jobb` defined?"), mini_index)
    real = question_features(analyse("Where is the class `Job` defined?"), mini_index)
    assert near["symbol_resolved"] == 0 and near["near_miss_similarity"] > 0.75
    assert real["symbol_resolved"] == 1 and real["near_miss_similarity"] == 0
    wp = question_features(analyse("Point to the `Job` definition inside `src/minipkg/util.py`."), mini_index)
    assert wp["named_file_exists"] == 1 and wp["symbol_in_named_file"] == 0
    wparam = question_features(analyse("What does the `timeout` parameter of `Job.at` control?"), mini_index)
    assert wparam["unresolved_identifier_share"] > 0


def test_grade_outcomes(mini_index):
    gold = Claim(ClaimType.DEFINED_IN, symbol="minipkg.core.Job", file="src/minipkg/core.py")
    question = q("g", "Which file defines `Job`?", True, [gold])

    def out(claims, status="answer"):
        g = GenerationOutput(status, "", claims, "", True)
        return grade(question, g, verify(claims, mini_index), mini_index).outcome

    assert out([Claim(ClaimType.DEFINED_IN, symbol="Job", file="src/minipkg/core.py")]) == "correct"
    assert out([Claim(ClaimType.DEFINED_IN, symbol="Job", file="src/minipkg/util.py")]) == "hallucination"
    assert out([]) == "unsupported"                     # zero claims is never correct
    assert out([], status="insufficient_evidence") == "abstain_false"
    trap = dataclasses.replace(question, answerable=False)
    g = GenerationOutput("answer", "", [], "", True)
    assert grade(trap, g, verify([], mini_index), mini_index).outcome == "hallucination"


def test_reward_threshold():
    assert answer_threshold(1.0, CFG) == pytest.approx(0.25)
    assert answer_threshold(4.0, CFG) == pytest.approx(0.7)
    assert answer_threshold(0.25, CFG) == 0.0
    assert terminal_reward("hallucination", 2.0, CFG) == -2.0
    assert terminal_reward("abstain_false", 2.0, CFG) == -0.5


def test_env_masks_and_step_limit(tables):
    env = RepoGuardEnv(tables, CFG)
    env.reset(tables[0], 1.0)
    m = env.valid_mask()
    assert m[SEARCH] and not m[INSPECT] and not m[AWE] and m[ABSTAIN]
    env.step(SEARCH)
    env.step(INSPECT)
    env.step(VERIFY)
    m = env.valid_mask()  # step 3 of 4: only terminal actions
    assert not m[SEARCH] and not m[INSPECT] and not m[VERIFY] and m[AWE]
    with pytest.raises(ValueError):
        env.step(VERIFY)


def test_draft_tokens_charged_once(tables):
    env = RepoGuardEnv(tables, CFG)
    env.reset(tables[0], 1.0)
    env.step(SEARCH)
    env.step(VERIFY)
    t = env.st.tokens
    env.step(AWE)  # reuses the verified draft: no new tokens
    assert env.st.tokens == t > 0


def test_baseline_policies_end_correctly(tables):
    env = RepoGuardEnv(tables, CFG)
    rec = run_episode(env, B.rag, tables[0], 1.0)
    assert rec.actions == ["SEARCH", "ANSWER_WITH_EVIDENCE"] and rec.outcome == "correct"
    rec = run_episode(env, B.make_rule_based(CFG), tables[2], 1.0)  # near-miss trap
    assert rec.actions == ["ABSTAIN"] and rec.outcome == "abstain_correct"
    rec = run_episode(env, B.rag_verify, tables[2], 1.0)  # conflated answer gets refuted -> abstain
    assert rec.actions[-1] == "ABSTAIN"


def test_simulation_enumerates_and_gate(tables):
    env = RepoGuardEnv(tables, CFG)
    seqs = all_sequences(env, tables[0], 1.0)
    assert ("ABSTAIN",) in seqs and ("SEARCH", "ANSWER_WITH_EVIDENCE") in seqs
    assert seqs[("SEARCH", "ANSWER_WITH_EVIDENCE")] > seqs[("ABSTAIN",)]
    sim = simulate(tables, CFG, [1.0])
    assert 0 <= sim["by_lambda"][1.0]["abstain_optimal_share"] <= 1 and "gate_passed" in sim


@pytest.mark.parametrize("trainer", [train_dqn, train_reinforce])
def test_learners_beat_always_abstain_on_toy_tables(tables, trainer):
    cfg = load_config(overrides={"dqn.episodes": 1500, "dqn.warmup": 100, "dqn.eps_decay_steps": 2000,
                                 "reinforce.episodes": 1500})
    env, val = RepoGuardEnv(tables, cfg, seed=1), RepoGuardEnv(tables, cfg, seed=2)
    agent, hist = trainer(env, val, tables, cfg, seed=0, eval_every=500)
    assert hist[0]["phase"] == "untrained" and len(hist) == 4
    policy = lambda o, m, e: agent.act(o, m, greedy=True)  # noqa: E731
    learned = np.mean([run_episode(val, policy, t, 1.0).reward for t in tables])
    abstain = np.mean([run_episode(val, B.always_abstain, t, 1.0).reward for t in tables])
    assert learned > abstain
