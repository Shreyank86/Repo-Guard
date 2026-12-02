"""Evaluation Runner for Trained RepoGuard RL Policies.

Owner: Member 3 (RL Environment, Training & Model Integration)

Evaluates trained policy across risk levels (lambda in [0.25, 5.0]), splits, and metrics:
- Coverage (%)
- Hallucination Rate (%)
- Accuracy on Answered (%)
- Correct Abstention Rate (%)
- Mean Tokens & Steps per Query
Saves comparative evaluation table to reports/rl_evaluation_results.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from repoguard.agent.action_executor import PROMPT_VERSION
from repoguard.agent.cache import DEFAULT_DB_FILE, OperationCache
from repoguard.agent.config_loader import (
    build_env_kwargs,
    build_llm_service,
    load_runtime_configs,
)
from repoguard.agent.environment import ACTION_LOOKUP, RepoGuardEnv
from repoguard.agent.policy import RepoGuardPolicy
from repoguard.evaluation.benchmark import load_benchmark
from repoguard.evaluation.generation_metrics import (
    GenerationCaseInput,
    HumanReviewedRelevanceEvaluator,
    build_reproducibility_metadata,
    evaluate_generation,
)
from repoguard.evaluation.outcome_alignment import classify_evaluation_outcome
from repoguard.repository.indexer import load_index
from repoguard.schemas import IndexArtifacts, RLAction

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s]: %(message)s")
logger = logging.getLogger("evaluate_rl")

LAMBDA_LEVELS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]


def _fmt_metric(val: float | None) -> str | float:
    return round(val, 4) if val is not None else "N/A"


def evaluate() -> None:
    rl_cfg, model_cfg = load_runtime_configs(ROOT / "configs")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        type=Path,
        required=True,
        help="Path to trained policy checkpoint (.pt)",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=ROOT / "data/questions/phase2_benchmark_v1.jsonl",
        help="Benchmark questions JSONL",
    )
    parser.add_argument(
        "--indexes",
        type=Path,
        default=ROOT / "data/indexes",
        help="Repository indexes directory",
    )
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
        help="Benchmark split to evaluate on (validation for tuning, test for final held-out)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "reports/rl_evaluation_results.csv",
        help="Path to output summary CSV",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to structured generation metrics JSON (defaults beside output-csv)",
    )
    parser.add_argument(
        "--relevance-reviews",
        type=Path,
        default=None,
        help="Optional human-reviewed Answer Relevance JSONL under 0-4 rubric",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of cases evaluated per lambda (default: full split)",
    )
    parser.add_argument(
        "--cache-db",
        type=Path,
        default=ROOT / DEFAULT_DB_FILE,
        help="Path to SQLite operation cache file",
    )
    parser.add_argument(
        "--mock",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use MockLLM for unit tests/CI (defaults to live LLM; pass --mock for mock mode)",
    )

    args = parser.parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.output_csv.with_suffix(".generation_metrics.json")
    output_json.parent.mkdir(parents=True, exist_ok=True)

    rel_evaluator = (
        HumanReviewedRelevanceEvaluator.from_jsonl(args.relevance_reviews)
        if args.relevance_reviews is not None
        else None
    )

    logger.info("Loading policy checkpoint from %s", args.policy)
    policy = RepoGuardPolicy(args.policy)

    logger.info("Loading benchmark from %s (split: %s)", args.benchmark, args.split)
    all_cases = load_benchmark(args.benchmark)
    cases = [c for c in all_cases if getattr(c, "split", "") == args.split]

    assert len(cases) > 0, f"No cases found for split '{args.split}' in {args.benchmark}!"
    if len(all_cases) == 60:
        if args.split in ("validation", "test"):
            assert len(cases) == 12, f"Expected 12 cases for split '{args.split}', got {len(cases)}"
        elif args.split == "train":
            assert len(cases) == 36, f"Expected 36 cases for split 'train', got {len(cases)}"
    assert all(c.split == args.split for c in cases), f"All cases must belong to split '{args.split}'!"
    if args.limit is not None:
        cases = cases[: max(1, args.limit)]
    logger.info("[VERIFIED] Evaluating exclusively on %d %s cases (isolated split).", len(cases), args.split)

    repo_names = {c.repository_id for c in cases}
    indexes: dict[str, IndexArtifacts] = {name: load_index(args.indexes / name) for name in repo_names}

    cache = OperationCache(db_path=args.cache_db)
    llm = build_llm_service(model_cfg, mock_mode=args.mock, logger_obj=logger)
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=llm,
        cache=cache,
        **build_env_kwargs(rl_cfg, model_cfg),
    )

    results_rows: list[dict[str, Any]] = []
    json_by_lambda: list[dict[str, Any]] = []
    llm_info = llm.runtime_info()
    repro_base = build_reproducibility_metadata(
        dataset_name=args.benchmark.name,
        dataset_version=getattr(all_cases[0], "benchmark_version", None),
        repository_commits={k: v.repository.commit for k, v in indexes.items()},
        model_name=llm_info.get("model_name"),
        model_revision=llm_info.get("model_revision"),
        prompt_version=PROMPT_VERSION,
        index_ids={k: v.index_id for k, v in indexes.items()},
        evaluated_cases=len(cases),
        root=ROOT,
    )

    for lam in LAMBDA_LEVELS:
        total = len(cases)
        answered = 0
        correct_answers = 0
        hallucinations = 0
        correct_abstentions = 0
        controller_abstained_count = 0
        llm_abstained_count = 0
        abstained_count = 0
        total_traps = sum(1 for c in cases if not c.answerable)
        tokens_list = []
        steps_list = []
        rewards_list = []
        latencies_list = []
        gen_inputs: list[GenerationCaseInput] = []

        for idx, case in enumerate(cases):
            t0 = time.perf_counter()
            obs, _ = env.reset(case_index=idx, risk_lambda=lam)
            done = False
            ep_steps = 0
            ep_tokens = 0
            ep_reward = 0.0
            final_action = None
            final_step_info: dict[str, Any] = {}

            while not done:
                mask = env.valid_action_mask()
                action_enum = policy.select_action(obs, valid_mask=mask)
                action_idx = ACTION_LOOKUP.index(action_enum)

                next_obs, reward, done, _, step_info = env.step(action_idx)
                ep_steps += 1
                ep_tokens = step_info.get("tokens_spent", 0)
                ep_reward += reward
                final_action = action_enum
                final_step_info = step_info
                obs = next_obs

            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies_list.append(latency_ms)
            rewards_list.append(ep_reward)
            tokens_list.append(ep_tokens)
            steps_list.append(ep_steps)

            v_res = (
                env.last_verification
                if final_action in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE)
                else None
            )
            matched_facts = final_step_info.get("matched_facts")
            required_facts = final_step_info.get("required_facts", len(case.expected_facts))
            raw_answer = (
                env.last_draft_text
                if final_action in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE)
                else ""
            )
            outcome = classify_evaluation_outcome(
                final_action=final_action,
                answer_text=raw_answer,
                answerable=case.answerable,
                verdict=final_step_info.get("verdict"),
                claims=v_res.claims if v_res is not None else None,
                matched_facts=matched_facts,
                required_facts=required_facts,
                generation_outcome=final_step_info.get("generation_outcome"),
                semantic_outcome=final_step_info.get("semantic_outcome"),
                zero_expected_facts=final_step_info.get("zero_expected_facts"),
                insufficient_annotation=final_step_info.get("insufficient_annotation"),
            )

            if outcome.controller_abstained:
                controller_abstained_count += 1
            if outcome.llm_abstained:
                llm_abstained_count += 1
            if outcome.abstained:
                abstained_count += 1
                if not case.answerable:
                    correct_abstentions += 1
            elif final_action in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE):
                answered += 1
                if outcome.hallucination_outcome:
                    hallucinations += 1
                elif outcome.correctness_outcome == "full":
                    correct_answers += 1

            if final_action in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE, RLAction.ABSTAIN):
                gen_inputs.append(
                    GenerationCaseInput(
                        case_id=case.case_id,
                        repository_id=case.repository_id,
                        question=case.question,
                        answer="" if outcome.controller_abstained else raw_answer,
                        abstained=outcome.abstained,
                        answerable=case.answerable,
                        expected_facts=list(case.expected_facts),
                        verification=v_res if not outcome.abstained else None,
                        has_evidence=bool(env.evidence_pool),
                        system=policy.algo,
                    )
                )

        gen_report = evaluate_generation(
            gen_inputs,
            indexes,
            relevance_evaluator=rel_evaluator,
            metadata={**repro_base, "risk_lambda": lam, "split": args.split, "policy": policy.algo},
        )
        json_by_lambda.append({"lambda": lam, "generation_metrics": gen_report})

        coverage = round(answered / total * 100.0, 1) if total else 0.0
        halluc_rate = round(hallucinations / total * 100.0, 1) if total else 0.0
        acc_answered = round(correct_answers / answered * 100.0, 1) if answered else 0.0
        corr_abst = round(correct_abstentions / total_traps * 100.0, 1) if total_traps else 0.0
        mean_tok = round(sum(tokens_list) / len(tokens_list), 1) if tokens_list else 0.0
        mean_step = round(sum(steps_list) / len(steps_list), 2) if steps_list else 0.0
        mean_reward = round(sum(rewards_list) / len(rewards_list), 4) if rewards_list else 0.0
        mean_latency = round(sum(latencies_list) / len(latencies_list), 2) if latencies_list else 0.0

        row = {
            "Policy": policy.algo.upper(),
            "Split": args.split,
            "Lambda": lam,
            "Cases": total,
            "Coverage (%)": coverage,
            "Hallucination Rate (%)": halluc_rate,
            "Accuracy on Answered (%)": acc_answered,
            "Correct Abstention (%)": corr_abst,
            "Faithfulness": _fmt_metric(gen_report["faithfulness"]),
            "Answer Relevance": _fmt_metric(gen_report["answer_relevance"]),
            "Answer Correctness": _fmt_metric(gen_report["answer_correctness"]),
            "Claim Extraction Coverage": _fmt_metric(gen_report["claim_extraction_coverage"]),
            "Total Answers": gen_report["total_answers"],
            "Evaluated Answers": gen_report["evaluated_answers"],
            "Abstained Answers": gen_report["abstained_answers"],
            "Controller Abstained": controller_abstained_count,
            "LLM Abstained": llm_abstained_count,
            "Unanswerable Answers": gen_report["unanswerable_answers"],
            "Mean Reward": mean_reward,
            "Mean Latency (ms)": mean_latency,
            "Mean Tokens / Query": mean_tok,
            "Mean Steps": mean_step,
            # Lowercase aliases to avoid KeyError in plotting scripts
            "policy": policy.algo.upper(),
            "split": args.split,
            "lambda": lam,
            "cases": total,
            "coverage_pct": coverage,
            "hallucination_rate_pct": halluc_rate,
            "accuracy_answered_pct": acc_answered,
            "correct_abstention_pct": corr_abst,
            "faithfulness": gen_report["faithfulness"],
            "answer_relevance": gen_report["answer_relevance"],
            "answer_correctness": gen_report["answer_correctness"],
            "claim_extraction_coverage": gen_report["claim_extraction_coverage"],
            "total_answers": gen_report["total_answers"],
            "evaluated_answers": gen_report["evaluated_answers"],
            "abstained_answers": gen_report["abstained_answers"],
            "controller_abstained": controller_abstained_count,
            "llm_abstained": llm_abstained_count,
            "abstained_total": abstained_count,
            "unanswerable_answers": gen_report["unanswerable_answers"],
            "mean_reward": mean_reward,
            "mean_latency_ms": mean_latency,
            "mean_tokens": mean_tok,
            "mean_steps": mean_step,
        }
        results_rows.append(row)
        logger.info(
            "Lambda %4.2f | Coverage: %5.1f%% | Faithfulness: %s | Correctness: %s | Relevance: %s | Acc: %5.1f%% | Abstain: %5.1f%% | Mean Reward: %6.3f",
            lam,
            coverage,
            row["Faithfulness"],
            row["Answer Correctness"],
            row["Answer Relevance"],
            acc_answered,
            corr_abst,
            mean_reward,
        )

    # Write CSV summary
    fieldnames = list(results_rows[0].keys())
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    output_json.write_text(
        json.dumps(
            {
                "metadata": repro_base,
                "policy_checkpoint": str(args.policy),
                "split": args.split,
                "llm_mode": "mock" if args.mock else "live",
                "results_by_lambda": json_by_lambda,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    logger.info("Saved evaluation report to %s and %s", args.output_csv, output_json)


if __name__ == "__main__":
    evaluate()
