"""Experiment runners. Each writes into a fresh outputs/runs/<id>/ with a manifest.

Results produced with the simulated generator are labelled as such in every file
(``generator`` field) so they cannot be mistaken for live-LLM results.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from repoguard_v2.benchmark.io import load_split
from repoguard_v2.config import PROJECT_ROOT, resolve_path
from repoguard_v2.controller import baselines as B
from repoguard_v2.controller.env import ACTIONS, AWE, VERIFY, RepoGuardEnv
from repoguard_v2.controller.outcomes import OutcomeTable
from repoguard_v2.controller.simulation import simulate
from repoguard_v2.controller.train import (evaluate_policy, greedy, summarise, supervised_dataset,
                                           train_dqn, train_reinforce, tune_threshold)
from repoguard_v2.evaluation import metrics as M
from repoguard_v2.evaluation.retrieval_eval import evaluate as eval_retrieval
from repoguard_v2.evaluation.retrieval_eval import load_cases, to_markdown
from repoguard_v2.experiments.manifest import file_sha256, new_run_dir, write_manifest
from repoguard_v2.llm.backends import is_simulated, resolve_model_id
from repoguard_v2.logging_utils import get_logger
from repoguard_v2.pipeline import load_indexes, outcome_tables
from repoguard_v2.risk.features import FEATURE_NAMES, FEATURE_SPEC
from repoguard_v2.seeding import set_seed

log = get_logger()
V1_RETRIEVAL_BENCH = PROJECT_ROOT.parent / "data" / "retrieval" / "retrieval_benchmark_v1.jsonl"


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _bench_info(cfg: dict[str, Any]) -> dict[str, Any]:
    p = resolve_path(cfg, "benchmark_dir") / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _common_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    model_id = resolve_model_id(cfg)
    return {"generator": model_id, "generator_is_simulated": is_simulated(model_id),
            "benchmark": _bench_info(cfg)}


# ------------------------------------------------------------------ M4 retrieval
def run_retrieval(cfg: dict[str, Any], experiment_id: str = "m4_retrieval") -> Path:
    run = new_run_dir(cfg, experiment_id)
    indexes = load_indexes(cfg)
    cases = load_cases(V1_RETRIEVAL_BENCH)
    rows = eval_retrieval(cases, indexes, cfg)
    with (run / "retrieval_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Retrieval evaluation (v1 retrieval benchmark, independent labels)", ""]
    for split in ("dev", "test"):
        md += [f"## {split} split — all case types", "", to_markdown(rows, split), ""]
        for g in sorted({r["case_type"] for r in rows if r["split"] == split and r["case_type"] != "all"}):
            md += [f"### {split} — {g}", "", to_markdown(rows, split, g), ""]
    (run / "retrieval_report.md").write_text("\n".join(md), encoding="utf-8")
    write_manifest(run, cfg, experiment_id, dataset=str(V1_RETRIEVAL_BENCH), dataset_sha256=file_sha256(V1_RETRIEVAL_BENCH),
                   cases=len(cases), note="dev split used for design decisions; test split reported")
    return run


# ------------------------------------------------------------------ M7 features
def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Probability a random positive scores higher than a random negative (ties = 0.5)."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))


def run_features(cfg: dict[str, Any], experiment_id: str = "m7_features") -> Path:
    run = new_run_dir(cfg, experiment_id)
    tables = outcome_tables(cfg, "train")
    env = RepoGuardEnv(tables, cfg)
    x, y_ans = [], []
    for t in tables:
        env.reset(t, 1.0)
        env.step(0)                # SEARCH
        obs, *_ = env.step(VERIFY)  # full information
        x.append(obs)
        y_ans.append(float(t.answerable))
    x, y_ans = np.array(x), np.array(y_ans)
    _, y_cor = supervised_dataset(env, tables)
    rows = []
    for i, name in enumerate(FEATURE_NAMES):
        g, avail, definition, why = FEATURE_SPEC[name]
        a1, a2 = auroc(x[:, i], y_ans), auroc(x[:, i], y_cor)
        rows.append({"feature": name, "group": g, "available_after": avail,
                     "auroc_answerable": None if a1 is None else round(a1, 3),
                     "auroc_correct_answer": None if a2 is None else round(a2, 3),
                     "mean_answerable": round(float(x[y_ans == 1, i].mean()), 3),
                     "mean_unanswerable": round(float(x[y_ans == 0, i].mean()), 3),
                     "definition": definition, "why": why})
    _write_json(run / "feature_report.json", rows)
    md = ["# Risk features (train split, after SEARCH + VERIFY, lambda = 1)", "",
          f"Questions: {len(tables)} ({int(y_ans.sum())} answerable). AUROC 0.5 = uninformative; "
          "values far from 0.5 in either direction are informative.", "",
          "| feature | group | available | AUROC answerable | AUROC correct L1 answer | mean ans. | mean unans. |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {r['feature']} | {r['group']} | {r['available_after']} | {r['auroc_answerable']} | "
           f"{r['auroc_correct_answer']} | {r['mean_answerable']} | {r['mean_unanswerable']} |" for r in rows]
    (run / "feature_report.md").write_text("\n".join(md), encoding="utf-8")
    write_manifest(run, cfg, experiment_id, **_common_manifest(cfg), split="train", questions=len(tables))
    return run


# ------------------------------------------------------------------ M8 simulation
def run_simulation(cfg: dict[str, Any], experiment_id: str = "m8_reward_simulation") -> tuple[Path, dict]:
    run = new_run_dir(cfg, experiment_id)
    tables = outcome_tables(cfg, "train")
    sim = simulate(tables, cfg, cfg["rl"]["lambda_grid"])
    _write_json(run / "reward_simulation.json", sim)
    md = ["# Reward simulation on the training split (exact replay, before any training)", "",
          f"Gate rule: {sim['gate_rule']} -> **{'PASSED' if sim['gate_passed'] else 'FAILED'}**", "",
          f"Strict proxy rule (first version): {sim['strict_proxy_rule']} -> "
          f"**{'PASSED' if sim['strict_proxy_passed'] else 'FAILED'}** (see docs/reward.md for why it was replaced)", "",
          "| lambda | correct reachable | ABSTAIN optimal although correct reachable |", "|---|---|---|",
          *[f"| {lam} | {v['correct_reachable']} | {v['abstain_optimal_when_correct_reachable']} |" for lam, v in sim['by_lambda'].items()], "",
          "| lambda | ABSTAIN-optimal share | answerable share | oracle mean return | always-ABSTAIN return | best fixed strategy |",
          "|---|---|---|---|---|---|"]
    for lam, v in sim["by_lambda"].items():
        md.append(f"| {lam} | {v['abstain_optimal_share']} | {v['answerable_share']} | {v['oracle_mean_return']} | "
                  f"{v['always_abstain_return']} | {v['best_fixed_strategies'][0][0]} ({v['best_fixed_strategies'][0][1]}) |")
    md += ["", "## Mean return of competing strategies per scenario group", ""]
    for lam, v in sim["by_lambda"].items():
        md += [f"### lambda = {lam}", "", "| scenario | n | " + " | ".join(
            ["ANSWER", "ABSTAIN", "SEARCH>AWE", "SEARCH>VERIFY>AWE", "SEARCH>INSPECT>AWE"]) + " |", "|---|---|---|---|---|---|---|"]
        for g, gv in sorted(v["scenario_groups"].items()):
            mr = gv["mean_return"]
            md.append(f"| {g} | {gv['n']} | " + " | ".join(str(mr.get(k, "")) for k in (
                "ANSWER", "ABSTAIN", "SEARCH > ANSWER_WITH_EVIDENCE", "SEARCH > VERIFY > ANSWER_WITH_EVIDENCE",
                "SEARCH > INSPECT > ANSWER_WITH_EVIDENCE")) + " |")
        md.append("")
    (run / "reward_simulation.md").write_text("\n".join(md), encoding="utf-8")
    write_manifest(run, cfg, experiment_id, **_common_manifest(cfg), split="train", questions=len(tables))
    return run, sim


# ------------------------------------------------------------------ M9/M10 main experiment
ABLATIONS = {
    "no_dense": {"methods": ("bm25", "symbol", "structural")},
    "no_symbol": {"methods": ("bm25", "dense", "structural")},
    "no_ast_verification": {"mask_groups": ("verification",), "disable": (VERIFY,)},
    "no_risk_signals": {"mask_groups": ("question", "retrieval", "verification")},
    "no_evidence_answering": {"disable": (AWE,)},
}


def feature_mask(groups: tuple[str, ...]) -> np.ndarray:
    return np.array([0.0 if FEATURE_SPEC[n][0] in groups else 1.0 for n in FEATURE_NAMES], dtype=np.float32)


def _eval_rows(name: str, recs_by_lam: dict, seed: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for lam, recs in recs_by_lam.items():
        m = M.compute(recs)
        cis = {f"{k}_ci95": json.dumps([round(x, 3) for x in ci]) if (ci := M.bootstrap_ci(recs, k, 300)) else None
               for k in ("coverage", "accuracy_answered", "hallucination_rate")}
        rows.append({"policy": name, "seed": seed, "lambda": lam, **M.flat(m), **cis,
                     "final_actions": json.dumps({k: round(v, 3) for k, v in m["final_action_share"].items()})})
    return rows


def run_main(cfg: dict[str, Any], seeds: list[int], experiment_id: str = "m9_m10_main",
             ablation_seeds: list[int] | None = None) -> Path:
    set_seed(cfg["seed"])
    run = new_run_dir(cfg, experiment_id)
    log_file = run / "train_log.jsonl"
    lambdas = cfg["rl"]["lambda_grid"]
    train_t, val_t, test_t = (outcome_tables(cfg, s) for s in ("train", "validation", "test"))
    train_env, val_env, test_env = (RepoGuardEnv(t, cfg, seed=i) for i, t in enumerate((train_t, val_t, test_t)))
    rows: list[dict[str, Any]] = []
    histories: dict[str, Any] = {}

    def logrow(tag: str):
        def f(row: dict) -> None:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"run": tag, **row}, default=str) + "\n")
        return f

    # ---- baselines (no learning, or fitted on TRAIN only)
    taus = tune_threshold(train_env, train_t, lambdas)
    xs, ys = supervised_dataset(train_env, train_t)
    sup = B.LogisticRisk().fit(xs, ys)
    baselines = {"A_llm_only": B.llm_only, "B_rag": B.rag, "C_rag_verify": B.rag_verify,
                 "D_rule_based": B.make_rule_based(cfg), "threshold_gate": B.make_threshold(taus),
                 "supervised_risk": B.make_supervised(sup, cfg), "always_abstain": B.always_abstain}
    for name, pol in baselines.items():
        rows += _eval_rows(name, evaluate_policy(test_env, pol, test_t, lambdas))
    _write_json(run / "baseline_params.json", {"threshold_tau_by_lambda": taus,
                                               "supervised_weights": dict(zip(FEATURE_NAMES, sup.w.round(4).tolist())),
                                               "supervised_bias": round(float(sup.b), 4)})

    # ---- RL controllers, several seeds; model selection on validation only
    for algo, trainer in (("E_dqn", train_dqn), ("E_reinforce", train_reinforce)):
        for seed in seeds:
            t0 = time.time()
            agent, hist = trainer(train_env, val_env, val_t, cfg, seed, logrow(f"{algo}_s{seed}"))
            histories[f"{algo}_s{seed}"] = hist
            torch.save(agent.state_dict(), run / f"{algo}_seed{seed}.pt")
            rows += _eval_rows(algo, evaluate_policy(test_env, greedy(agent), test_t, lambdas), seed)
            log.info(f"{algo} seed {seed}: {time.time() - t0:.0f}s, untrained val abstain share "
                     f"{hist[0]['controller_abstain_share']:.2f}, best val reward {max(h['mean_reward'] for h in hist):.3f}")

    # ---- ablations (DQN, fewer seeds)
    for abl, spec in ABLATIONS.items():
        methods = spec.get("methods")
        tr = outcome_tables(cfg, "train", methods) if methods else train_t
        va = outcome_tables(cfg, "validation", methods) if methods else val_t
        te = outcome_tables(cfg, "test", methods) if methods else test_t
        mask = feature_mask(spec.get("mask_groups", ())) if spec.get("mask_groups") else None
        dis = spec.get("disable", ())
        envs = [RepoGuardEnv(t, cfg, mask, dis, seed=i) for i, t in enumerate((tr, va, te))]
        for seed in ablation_seeds or seeds[:3]:
            agent, hist = train_dqn(envs[0], envs[1], va, cfg, seed, logrow(f"ablation_{abl}_s{seed}"))
            histories[f"ablation_{abl}_s{seed}"] = hist
            rows += _eval_rows(f"ablation_{abl}", evaluate_policy(envs[2], greedy(agent), te, lambdas), seed)

    with (run / "results_test.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _write_json(run / "training_histories.json", histories)
    write_manifest(run, cfg, experiment_id, **_common_manifest(cfg), seeds=seeds,
                   ablation_seeds=ablation_seeds or seeds[:3], ablations=ABLATIONS,
                   splits={"train": len(train_t), "validation": len(val_t), "test": len(test_t)},
                   model_selection="best mean validation reward over lambda grid (non-collapsed)")
    from repoguard_v2.evaluation.report import write_report  # noqa: PLC0415
    write_report(run)
    return run
