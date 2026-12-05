from repoguard_v2.benchmark.generate import audit, generate_for_repo
from repoguard_v2.config import load_config
from repoguard_v2.controller import baselines as B
from repoguard_v2.controller.env import EpisodeRecord, RepoGuardEnv, run_episode
from repoguard_v2.controller.outcomes import OutcomeTable, build_outcome_table
from repoguard_v2.controller.simulation import simulate
from repoguard_v2.controller.train import greedy, train_dqn
from repoguard_v2.evaluation import metrics as M
from repoguard_v2.llm.backends import SimulatedBackend
from repoguard_v2.retrieval.hybrid import HybridRetriever


def rec(outcome, answerable, n_claims=1, n_verified=1, n_refuted=0):
    r = EpisodeRecord("q", "c", answerable, 1.0, ["ANSWER"], 0.0, outcome)
    r.graded = {"n_claims": n_claims, "n_verified": n_verified, "n_refuted": n_refuted}
    return r


def test_rates_and_zero_denominators():
    m = M.compute([rec("abstain_false", True), rec("abstain_correct", False)])
    assert m["rates"]["coverage"].value == 0
    assert m["rates"]["accuracy_answered"].value is None          # 0 answered -> N/A, not 0 %
    assert m["rates"]["accuracy_answered"].fmt() == "N/A (0)"
    assert m["rates"]["false_abstention_rate"].value == 1.0
    m = M.compute([rec("correct", True), rec("hallucination", False, 1, 0, 1), rec("partial", True, 2, 1)])
    r = m["rates"]
    assert (r["coverage"].num, r["coverage"].den) == (3, 3)
    assert r["accuracy_answered"].value == 1 / 3 and r["hallucination_rate"].value == 1 / 3
    assert (r["refuted_claim_rate"].num, r["refuted_claim_rate"].den) == (1, 4)
    assert r["evidence_faithfulness"].value == 1 / 3


def test_aurc_and_bootstrap():
    assert M.aurc([(0.0, 0.0), (1.0, 1.0)]) == 0.5
    assert M.aurc([(0.5, 0.2)]) is None
    assert M.aurc([(0.62, 0.16), (0.62, 0.16)]) is None   # fixed policy: not 0
    lo, hi = M.bootstrap_ci([rec("correct", True)] * 5 + [rec("hallucination", True, 1, 0, 1)] * 5,
                            "hallucination_rate", 200)
    assert 0 <= lo <= 0.5 <= hi <= 1


def test_end_to_end_mini_pipeline(mini_index):
    """benchmark -> audit -> outcome tables (JSON round trip) -> simulation -> DQN -> metrics."""
    cfg = load_config(overrides={"dqn.episodes": 300, "dqn.warmup": 64, "rl.lambda_grid": [1.0]})
    qs = generate_for_repo(mini_index, "train", per_category=2, seed=0)
    assert qs and not audit(qs, {mini_index.repo: mini_index})["failures"]
    r, g = HybridRetriever(mini_index, cfg), SimulatedBackend(cfg)
    tables = [OutcomeTable.from_json(build_outcome_table(q, mini_index, r, g, 5).to_json()) for q in qs]
    assert simulate(tables, cfg, [1.0])["by_lambda"][1.0]["questions"] == len(qs)
    env = RepoGuardEnv(tables, cfg)
    agent, hist = train_dqn(env, RepoGuardEnv(tables, cfg, seed=3), tables, cfg, seed=0, eval_every=150)
    m = M.compute([run_episode(env, greedy(agent), t, 1.0) for t in tables])
    assert m["n"] == len(qs) and m["mean_steps"] <= cfg["rl"]["max_steps"]
    base = M.compute([run_episode(env, B.rag, t, 1.0) for t in tables])
    assert base["rates"]["coverage"].den == len(qs)


def test_cached_replay_reproduces_and_stays_labelled_simulated(mini_index, tmp_path):
    from repoguard_v2.llm.backends import is_simulated, make_generator, resolve_model_id
    cfg = load_config()
    mid = resolve_model_id(cfg)
    q = "Which file defines the class `Job`?"
    ev = HybridRetriever(mini_index, cfg).search(q, k=5)
    live = make_generator(cfg, tmp_path / "g.jsonl").generate(q, "minipkg", ev)
    cached_cfg = load_config(overrides={"llm.backend": "cached", "llm.cached_model_id": mid})
    assert resolve_model_id(cached_cfg) == mid and is_simulated(mid)
    replay = make_generator(cached_cfg, tmp_path / "g.jsonl")
    assert replay.generate(q, "minipkg", ev).raw_text == live.raw_text and replay.hits == 1
