"""Command-line entry point:  repoguard2 <command> [options]

  fetch           fetch pinned repository snapshots (shallow, one commit each)
  index           build AST indexes for all repositories
  benchmark       generate + audit the benchmark from the indexes
  outcomes        build outcome tables (runs the generator) for all splits
  retrieval-eval  M4: retrieval methods on the independent v1 retrieval benchmark
  features        M7: per-feature AUROC report
  simulate        M8: reward simulation + design gate (before training)
  experiment      M9/M10: train RL (seeds), evaluate all baselines + ablations on test
  report          rebuild report.md/figures for an existing run directory
  ask             end-to-end: answer one question about an indexed repository
  all             everything above in order (except ask)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from repoguard_v2.config import load_config, load_repos, resolve_path


def _cfg(args) -> dict:
    overrides = {}
    for item in args.set or []:
        key, _, raw = item.partition("=")
        try:
            overrides[key] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key] = raw
    return load_config(args.config, overrides)


def cmd_fetch(cfg, args) -> None:
    from repoguard_v2.ingestion.repo_loader import fetch_repository
    for r in load_repos():
        sha = fetch_repository(r["url"], resolve_path(cfg, "repos_dir") / r["name"], r["commit"])
        print(f"{r['name']:16s} {sha} ({r['split']})")


def cmd_index(cfg, args) -> None:
    from repoguard_v2.pipeline import load_indexes
    for name, idx in load_indexes(cfg, rebuild=True).items():
        print(json.dumps(idx.stats()))


def cmd_benchmark(cfg, args) -> None:
    from repoguard_v2.benchmark.generate import audit, generate_for_repo
    from repoguard_v2.benchmark.io import save_benchmark
    from repoguard_v2.pipeline import load_indexes
    indexes = load_indexes(cfg)
    qs = [q for r in load_repos() for q in generate_for_repo(indexes[r["name"]], r["split"], args.per_category, cfg["seed"])]
    result = audit(qs, indexes)
    if result["failures"]:
        print(json.dumps(result["failures"][:20], indent=1))
        sys.exit(f"benchmark audit failed: {len(result['failures'])} problems; nothing saved")
    manifest = save_benchmark(qs, resolve_path(cfg, "benchmark_dir"))
    print(json.dumps(manifest, indent=1))


def cmd_outcomes(cfg, args) -> None:
    from repoguard_v2.pipeline import load_indexes, outcome_tables
    idx = load_indexes(cfg)
    for split in ("train", "validation", "test"):
        outcome_tables(cfg, split, indexes=idx, rebuild=args.rebuild)


def cmd_ask(cfg, args) -> None:
    import torch

    from repoguard_v2.controller import baselines as B
    from repoguard_v2.controller.dqn import DQNAgent
    from repoguard_v2.controller.env import RepoGuardEnv, run_episode
    from repoguard_v2.controller.outcomes import build_outcome_table
    from repoguard_v2.llm.backends import make_generator, resolve_model_id
    from repoguard_v2.pipeline import generations_path, load_indexes
    from repoguard_v2.retrieval.hybrid import HybridRetriever
    from repoguard_v2.retrieval.structured import best_near_match
    from repoguard_v2.types import Question

    idx = load_indexes(cfg)[args.repo]
    gen = make_generator(cfg, generations_path(cfg, resolve_model_id(cfg)))
    q = Question("ask", args.repo, "demo", "demo", args.question, True)  # labels unknown: reward not meaningful
    table = build_outcome_table(q, idx, HybridRetriever(idx, cfg), gen, cfg["retrieval"]["top_k"])
    env = RepoGuardEnv([table], cfg)
    if args.policy == "rule_based":
        policy = B.make_rule_based(cfg)
    else:
        agent = DQNAgent(env.obs_dim, env.n_actions, cfg)
        agent.load_state_dict(torch.load(args.policy, weights_only=False))
        policy = lambda o, m, e: agent.act(o, m, greedy=True)  # noqa: E731
    rec = run_episode(env, policy, table, args.risk_lambda)
    print(f"Question : {args.question}\nRepo     : {args.repo} @ {idx.commit[:12] if idx.commit else '?'}")
    print(f"Lambda   : {args.risk_lambda}   Generator: {gen.model_id}\nActions  : {' -> '.join(rec.actions)}")
    if rec.actions[-1] == "ABSTAIN" or rec.answered_level is None:
        from repoguard_v2.analysis import analyse
        # suggest alternatives only for names that do not exist (near-miss), with qualified names
        near = {q.qualname for s in analyse(args.question).symbols if not idx.resolve(s)
                for name, sim in [best_near_match(idx, s)] if name and sim >= 0.75 for q in idx.resolve(name)}
        print("Answer   : I can't answer this reliably from the repository." +
              (f" Did you mean: {', '.join(sorted(near)[:5])}?" if near else ""))
        return
    lv = table.levels[rec.answered_level]
    print(f"Answer   : {lv.answer}" if lv.graded["status"] == "answer" else f"Answer   : (generator declined) {lv.answer}")
    for c, v in zip(lv.claims, lv.verdicts):
        print(f"  claim  : {json.dumps(c)}\n  verdict: {v}")
    if lv.evidence_ids:
        print("Evidence : " + ", ".join(lv.evidence_ids[:5]))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="repoguard2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["fetch", "index", "benchmark", "outcomes", "retrieval-eval", "features",
                                       "simulate", "experiment", "report", "ask", "all"])
    p.add_argument("--config", help="experiment YAML merged over configs/default.yaml")
    p.add_argument("--set", action="append", help="override, e.g. --set dqn.episodes=2000")
    p.add_argument("--per-category", type=int, default=4)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--ablation-seeds", default="0,1,2")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--repo")
    p.add_argument("--question")
    p.add_argument("--risk-lambda", type=float, default=1.0)
    p.add_argument("--policy", default="rule_based", help="rule_based or path to a DQN .pt checkpoint")
    args = p.parse_args(argv)
    cfg = _cfg(args)
    from repoguard_v2.experiments import run as R

    seeds = [int(s) for s in args.seeds.split(",")]
    abl = [int(s) for s in args.ablation_seeds.split(",")]
    steps = {
        "fetch": lambda: cmd_fetch(cfg, args), "index": lambda: cmd_index(cfg, args),
        "benchmark": lambda: cmd_benchmark(cfg, args), "outcomes": lambda: cmd_outcomes(cfg, args),
        "retrieval-eval": lambda: print(R.run_retrieval(cfg)),
        "features": lambda: print(R.run_features(cfg)),
        "simulate": lambda: print(R.run_simulation(cfg)[0]),
        "experiment": lambda: print(R.run_main(cfg, seeds, ablation_seeds=abl)),
    }
    if args.command == "all":
        for name in ("fetch", "index", "benchmark", "outcomes", "retrieval-eval", "features", "simulate"):
            steps[name]()
        _, sim = R.run_simulation(cfg)
        if not sim["gate_passed"]:
            sys.exit("Reward gate FAILED: ABSTAIN is optimal almost everywhere. Redesign the reward before training.")
        steps["experiment"]()
    elif args.command == "report":
        from repoguard_v2.evaluation.report import write_report
        print(write_report(args.run_dir))
    elif args.command == "ask":
        if not (args.repo and args.question):
            sys.exit("ask needs --repo and --question")
        cmd_ask(cfg, args)
    else:
        steps[args.command]()


if __name__ == "__main__":
    main()
