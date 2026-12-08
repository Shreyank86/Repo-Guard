"""Replay controller decisions over saved real-Qwen test outputs without a GPU."""

from functools import lru_cache

import torch
from fastapi import APIRouter, HTTPException

from repoguard_v2.benchmark.io import load_split
from repoguard_v2.config import load_config, resolve_path
from repoguard_v2.controller.baselines import make_rule_based
from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.controller.env import RepoGuardEnv, run_episode
from repoguard_v2.controller.justify import build_comparison_and_justification, summarize_level
from repoguard_v2.controller.train import greedy
from repoguard_v2.pipeline import outcome_tables

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4"


@lru_cache(maxsize=1)
def dataset():
    cfg = load_config(overrides={"llm.backend": "cached", "llm.cached_model_id": MODEL})
    questions = load_split(resolve_path(cfg, "benchmark_dir"), "test")
    return cfg, {q.qid: q for q in questions}, {t.qid: t for t in outcome_tables(cfg, "test")}


def replay_router(checkpoint):
    router = APIRouter(prefix="/api/replay")

    @router.get("")
    def questions():
        _, qs, _ = dataset()
        return [{"id": q.qid, "text": q.question, "repo": q.repo} for q in qs.values()]

    @router.get("/{qid}")
    def compare(qid: str, risk: float = 1):
        cfg, qs, tables = dataset()
        if qid not in tables or risk not in cfg["rl"]["lambda_grid"]:
            raise HTTPException(422, "Unknown question or risk setting.")
        t = tables[qid]
        env = RepoGuardEnv([t], cfg)
        policies = {"Rule-based": make_rule_based(cfg)}
        if checkpoint.is_file():
            agent = DQNAgent(env.obs_dim, env.n_actions, cfg)
            agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            policies["DQN"] = greedy(agent)
        direct_summary = summarize_level(t.levels[0])
        rows = []
        for name, policy in policies.items():
            rec = run_episode(env, policy, t, risk)
            lv = t.levels[rec.answered_level] if rec.answered_level is not None else None
            comparison, justification = build_comparison_and_justification(t, rec, name, risk)
            rows.append(
                {
                    "name": name,
                    "actions": rec.actions,
                    "answer": lv.answer if lv else "Abstained",
                    "outcome": rec.outcome,
                    "verdicts": lv.verdicts if lv else [],
                    "comparison": comparison,
                    "justification": justification,
                }
            )
        return {
            "model": MODEL,
            "direct": t.levels[0].answer,
            "direct_summary": direct_summary,
            "answerable": t.answerable,
            "rows": rows,
        }

    return router
