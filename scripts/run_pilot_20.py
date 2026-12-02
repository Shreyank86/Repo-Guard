"""Controlled 20-Question Live Qwen + DQN Pilot Runner for RepoGuard.

Implements Stage A (fresh/existing v2 DQN frozen evaluation), Stage B (20-episode
controlled DQN training validation), and Stage C (post-training in-sample diagnostic
evaluation) with full question-level & step-level JSONL traceability and atomic
crash recovery.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from repoguard.agent.action_executor import (
    PROMPT_VERSION,
    GenerationOutcome,
    classify_generation_outcome,
)
from repoguard.agent.cache import OperationCache
from repoguard.agent.config_loader import (
    build_env_kwargs,
    build_llm_service,
    load_runtime_configs,
)
from repoguard.agent.dqn import STATE_SCHEMA_VERSION, DQNAgent, validate_checkpoint_schema
from repoguard.agent.environment import ACTION_LOOKUP, RepoGuardEnv
from repoguard.agent.policy import RepoGuardPolicy
from repoguard.evaluation.benchmark import BenchmarkCase, load_benchmark
from repoguard.evaluation.benchmark_scoring import _matches_fact
from repoguard.evaluation.generation_metrics import (
    GenerationCaseInput,
    build_reproducibility_metadata,
    evaluate_generation,
)
from repoguard.evaluation.outcome_alignment import (
    classify_evaluation_outcome,
    normalize_historical_question_record,
)
from repoguard.repository.indexer import load_index
from repoguard.schemas import IndexArtifacts, RLAction

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s]: %(message)s")
logger = logging.getLogger("run_pilot_20")


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{random.randint(10000, 99999)}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def _mirror_file(src: Path, drive_dir: Path | None, rel_path: str) -> None:
    if drive_dir is None or not src.exists():
        return
    dst = drive_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f"{dst.suffix}.tmp.{random.randint(10000, 99999)}")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    if not dst.exists() or dst.stat().st_size == 0:
        raise OSError(f"Drive persistence verification failed for {dst} (missing or empty).")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def _prune_incomplete_step_traces(
    step_trace_path: Path, pilot_run_id: str, stage: str, interrupted_ids: list[str]
) -> None:
    """Remove partial step traces from interrupted attempts before resuming."""
    if not step_trace_path.exists() or not interrupted_ids:
        return
    interrupted_set = set(interrupted_ids)
    kept: list[str] = []
    for line in step_trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if (
            rec.get("pilot_run_id") == pilot_run_id
            and rec.get("stage") == stage
            and rec.get("case_id") in interrupted_set
        ):
            continue
        kept.append(line)
    _atomic_write_text(step_trace_path, ("\n".join(kept) + "\n") if kept else "")


def _collect_gpu_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": None,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
        }
    return {
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
    }


def _detect_textual_abstain(text: str | None) -> bool:
    return classify_generation_outcome(text) == GenerationOutcome.EXPLICIT_LLM_ABSTAIN


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_or_init_run_state(
    state_path: Path,
    pilot_run_id: str,
    stages: list[str],
    case_ids: list[str],
    manifest_sha256: str,
    checkpoint_dir: Path,
    resume: bool,
) -> dict[str, Any]:
    if resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        saved_hash = state.get("manifest_sha256")
        if saved_hash and saved_hash != manifest_sha256:
            raise ValueError(
                f"Manifest hash mismatch on resume: saved={saved_hash}, current={manifest_sha256}."
            )
        # Mark any previously in_progress case as interrupted
        for _st_name, st_data in state.get("stages", {}).items():
            in_prog = st_data.get("in_progress")
            if in_prog and in_prog not in st_data["interrupted"]:
                st_data["interrupted"].append(in_prog)
            st_data["in_progress"] = None
        _atomic_write_text(state_path, json.dumps(state, indent=2))
        return state

    if state_path.exists() and not resume:
        raise FileExistsError(
            f"Run state {state_path} already exists. Pass --resume or a new --run-id."
        )

    state = {
        "pilot_run_id": pilot_run_id,
        "created_at": _utc_now(),
        "git_commit": _safe_git_commit(),
        "manifest_sha256": manifest_sha256,
        "checkpoint_dir": str(checkpoint_dir),
        "stages": {
            st: {
                "completed": [],
                "failed": [],
                "interrupted": [],
                "pending": list(case_ids),
                "in_progress": None,
            }
            for st in stages
        },
    }
    _atomic_write_text(state_path, json.dumps(state, indent=2))
    return state


def _save_run_state(state_path: Path, state: dict[str, Any], drive_dir: Path | None) -> None:
    _atomic_write_text(state_path, json.dumps(state, indent=2))
    _mirror_file(state_path, drive_dir, f"logs/{state_path.name}")


def _prepare_initial_checkpoint(
    ckpt_dir: Path,
    initial_checkpoint: Path | None,
    state_dim: int,
    action_dim: int,
    learning_rate: float,
    gamma: float,
    replay_capacity: int,
    device: str,
    seed: int,
) -> tuple[Path, str]:
    """Validate an existing v2 checkpoint or initialize a fresh v2 DQN baseline checkpoint."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if initial_checkpoint is not None and initial_checkpoint.exists():
        raw = torch.load(str(initial_checkpoint), map_location="cpu", weights_only=False)
        validate_checkpoint_schema(
            raw, expected_state_dim=state_dim, expected_action_dim=action_dim, expected_algo="dqn"
        )
        origin = str((raw.get("metadata") or {}).get("checkpoint_origin", "existing_v2_checkpoint"))
        logger.info("Validated compatible v2 checkpoint: %s (origin=%s)", initial_checkpoint, origin)
        return initial_checkpoint, origin

    init_path = ckpt_dir / "dqn_v2_init.pt"
    if not init_path.exists():
        agent = DQNAgent(
            state_dim=state_dim,
            action_dim=action_dim,
            learning_rate=learning_rate,
            gamma=gamma,
            buffer_capacity=replay_capacity,
            device=device,
        )
        agent.save(
            init_path,
            metadata={
                "algo": "dqn",
                "episode": 0,
                "seed": seed,
                "checkpoint_origin": "fresh_initialization",
                "state_schema_version": STATE_SCHEMA_VERSION,
                "note": "Freshly initialized 18-dim DQN weights for 20-question pilot Stage A.",
            },
        )
        logger.info("Initialized fresh v2 DQN checkpoint at %s", init_path)
    return init_path, "fresh_initialization"


def _run_episode(
    *,
    pilot_run_id: str,
    stage: str,
    episode_id: str,
    case: BenchmarkCase,
    case_idx: int,
    env: RepoGuardEnv,
    index_obj: IndexArtifacts,
    llm_info: dict[str, Any],
    cache: OperationCache,
    checkpoint_id: str,
    checkpoint_origin: str,
    select_fn: Any,
    on_step_fn: Any | None,
    step_trace_path: Path,
    question_trace_path: Path,
    drive_dir: Path | None,
    risk_lambda: float | None,
    episode_seed: int | None,
) -> dict[str, Any]:
    t_ep0 = time.perf_counter()
    obs, reset_info = env.reset(case_index=case_idx, risk_lambda=risk_lambda, seed=episode_seed)
    initial_state = [float(x) for x in obs.tolist()]
    done = False
    step_num = 0
    total_reward = 0.0
    total_inf_latency_ms = 0.0
    final_action_name = "NONE"
    final_step_info: dict[str, Any] = {}
    terminal_reason = "incomplete"

    while not done:
        mask = env.valid_action_mask()
        q_values, action_idx, sel_info = select_fn(obs, mask)
        action_enum = ACTION_LOOKUP[action_idx]
        hits_before = cache._hits
        misses_before = cache._misses

        t_act0 = time.perf_counter()
        next_obs, reward, done, _, step_info = env.step(action_idx)
        action_latency_ms = round((time.perf_counter() - t_act0) * 1000.0, 2)

        step_update_info: dict[str, Any] = {}
        if on_step_fn is not None:
            next_mask = env.valid_action_mask()
            step_update_info = on_step_fn(obs, action_idx, reward, next_obs, done, next_mask) or {}

        step_num += 1
        total_reward += float(reward)
        final_action_name = action_enum.value
        final_step_info = step_info

        # Gather retrieval/generation/verification provenance for step trace
        ev_pool = list(env.evidence_pool)
        retrieval_candidates = [e.passage_id for e in ev_pool] if ev_pool else []
        retrieval_scores = [round(float(e.similarity_score), 4) for e in ev_pool] if ev_pool else []
        selected_evidence = (
            [
                {
                    "evidence_id": e.evidence_id,
                    "passage_id": e.passage_id,
                    "file_path": e.file_path,
                    "start_line": e.start_line,
                    "end_line": e.end_line,
                    "similarity_score": round(float(e.similarity_score), 4),
                }
                for e in ev_pool
            ]
            if ev_pool
            else []
        )

        raw_qwen_response: str | None = None
        input_tokens: int | None = 0
        output_tokens: int | None = 0
        if action_enum in (RLAction.VERIFY, RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE):
            raw_qwen_response = env.last_draft_text or None
            if action_enum in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE):
                total_inf_latency_ms += action_latency_ms
            gen_res = getattr(env, "last_generation_result", None)
            if gen_res is not None:
                input_tokens = int(getattr(gen_res, "prompt_tokens", 0))
                output_tokens = int(getattr(gen_res, "completion_tokens", 0))
            else:
                step_tokens = int(step_info.get("step_llm_tokens", 0))
                input_tokens = None
                output_tokens = step_tokens

        extracted_claims: list[dict[str, Any]] | None = None
        verification_verdicts: list[dict[str, Any]] | None = None
        matched_expected_facts: list[str] | None = None
        if env.last_verification is not None and action_enum in (
            RLAction.VERIFY,
            RLAction.ANSWER,
            RLAction.ANSWER_WITH_EVIDENCE,
        ):
            extracted_claims = [
                c.claim.model_dump() for c in env.last_verification.claims if c.claim is not None
            ]
            verification_verdicts = [
                {
                    "status": c.status.value,
                    "reason": c.reason_code.value if hasattr(c, "reason_code") and c.reason_code else None,
                }
                for c in env.last_verification.claims
            ]
            if action_enum in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE):
                matched_expected_facts = []
                for f in case.expected_facts:
                    if any(_matches_fact(f, cv, index_obj) for cv in env.last_verification.claims):
                        matched_expected_facts.append(f.raw_text or f.type.value)

        cache_hit = (cache._hits > hits_before) and (cache._misses == misses_before)
        step_gen_outcome = step_info.get("generation_outcome")
        if step_gen_outcome is None and action_enum == RLAction.VERIFY and raw_qwen_response is not None:
            step_gen_outcome = classify_generation_outcome(raw_qwen_response).value
        step_sem_outcome = step_info.get("semantic_outcome")
        step_ctrl_abs = action_enum == RLAction.ABSTAIN
        step_llm_abs = (
            not step_ctrl_abs
            and step_gen_outcome == GenerationOutcome.EXPLICIT_LLM_ABSTAIN.value
        )

        step_record = {
            "pilot_run_id": pilot_run_id,
            "episode_id": episode_id,
            "episode_number": int(case_idx) + 1,
            "case_id": case.case_id,
            "stage": stage,
            "step_number": step_num,
            "current_state": [float(x) for x in obs.tolist()],
            "action_mask": mask,
            "q_values": [round(float(q), 6) for q in q_values] if q_values is not None else None,
            "epsilon": sel_info.get("epsilon"),
            "is_exploratory": sel_info.get("is_exploratory"),
            "is_greedy": sel_info.get("is_greedy"),
            "selected_action": action_enum.value,
            "generation_outcome": step_gen_outcome,
            "semantic_outcome": step_sem_outcome,
            "controller_abstained": step_ctrl_abs,
            "llm_abstained": step_llm_abs,
            "abstained": bool(step_ctrl_abs or step_llm_abs),
            "zero_expected_facts": step_info.get("zero_expected_facts"),
            "insufficient_annotation": step_info.get("insufficient_annotation"),
            "update_count": step_update_info.get("update_count"),
            "target_sync_count": step_update_info.get("target_sync_count"),
            "last_target_sync_update": step_update_info.get("last_target_sync_update"),
            "target_update_interval": step_update_info.get("target_update_interval"),
            "policy_target_param_diff": step_update_info.get("policy_target_param_diff"),
            "loss": step_update_info.get("loss"),
            "action_input": {
                "question": case.question,
                "evidence_count": len(ev_pool),
            },
            "action_output": step_info.get("verdict") or step_info.get("abstain_text") or (
                f"evidence_count={len(ev_pool)}" if action_enum in (RLAction.SEARCH, RLAction.INSPECT) else None
            ),
            "retrieval_candidates": retrieval_candidates,
            "retrieval_scores": retrieval_scores,
            "selected_evidence": selected_evidence,
            "evidence_identifiers": [e.evidence_id for e in ev_pool],
            "prompt_version": PROMPT_VERSION,
            "raw_qwen_response": raw_qwen_response,
            "extracted_claims": extracted_claims,
            "verification_verdicts": verification_verdicts,
            "matched_expected_facts": matched_expected_facts,
            "reward_components": {
                "step_reward": round(float(reward), 6),
                "final_outcome_reward": step_info.get("final_outcome_reward"),
                "token_penalty": step_info.get("token_penalty"),
                "step_penalty": step_info.get("step_penalty"),
                "cumulative_step_penalty": step_info.get("cumulative_step_penalty"),
            },
            "next_state": [float(x) for x in next_obs.tolist()],
            "terminal_flag": bool(done),
            "action_latency_ms": action_latency_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_hit": cache_hit,
            "timestamp": _utc_now(),
        }
        _append_jsonl(step_trace_path, step_record)
        obs = next_obs

    episode_latency_ms = round((time.perf_counter() - t_ep0) * 1000.0, 2)
    final_answer = (
        env.last_draft_text
        if final_action_name in (RLAction.ANSWER.value, RLAction.ANSWER_WITH_EVIDENCE.value)
        else final_step_info.get("abstain_text")
    )
    if done:
        terminal_reason = final_step_info.get("error") or f"terminal_{final_action_name}"

    matched_facts = final_step_info.get("matched_facts")
    required_facts = final_step_info.get("required_facts", len(case.expected_facts))
    verdict = final_step_info.get("verdict")
    v_claims = (
        env.last_verification.claims
        if env.last_verification is not None
        and final_action_name in (RLAction.ANSWER.value, RLAction.ANSWER_WITH_EVIDENCE.value)
        else None
    )
    outcome_summary = classify_evaluation_outcome(
        final_action=final_action_name,
        answer_text=final_answer,
        answerable=case.answerable,
        verdict=verdict,
        claims=v_claims,
        matched_facts=matched_facts,
        required_facts=required_facts,
        generation_outcome=final_step_info.get("generation_outcome"),
        semantic_outcome=final_step_info.get("semantic_outcome"),
        zero_expected_facts=final_step_info.get("zero_expected_facts"),
        insufficient_annotation=final_step_info.get("insufficient_annotation"),
    )

    q_record = {
        "pilot_run_id": pilot_run_id,
        "episode_id": episode_id,
        "case_id": case.case_id,
        "question": case.question,
        "question_type": case.question_type,
        "answerability": case.answerable,
        "expected_facts": [f.model_dump() for f in case.expected_facts],
        "repository_id": case.repository_id,
        "repository_commit": case.commit,
        "index_id": index_obj.index_id,
        "model_id": llm_info.get("model_name"),
        "model_revision": llm_info.get("model_revision"),
        "quantization": llm_info.get("active_quantization") or llm_info.get("quantization"),
        "prompt_version": PROMPT_VERSION,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "checkpoint_id": checkpoint_id,
        "checkpoint_origin": checkpoint_origin,
        "stage": stage,
        "initial_state": initial_state,
        "final_state": [float(x) for x in obs.tolist()],
        "final_answer": final_answer,
        "final_action": final_action_name,
        "generation_outcome": outcome_summary.generation_outcome,
        "semantic_outcome": outcome_summary.semantic_outcome,
        "controller_abstained": outcome_summary.controller_abstained,
        "llm_abstained": outcome_summary.llm_abstained,
        "abstained": outcome_summary.abstained,
        "zero_expected_facts": outcome_summary.zero_expected_facts,
        "insufficient_annotation": outcome_summary.insufficient_annotation,
        "terminal_reason": terminal_reason,
        "textual_abstain_detected": outcome_summary.llm_abstained,
        "correctness_outcome": outcome_summary.correctness_outcome,
        "hallucination_outcome": outcome_summary.hallucination_outcome,
        "total_reward": round(total_reward, 6),
        "total_steps": step_num,
        "total_tokens": int(env.tokens_spent),
        "inference_latency": round(total_inf_latency_ms, 2),
        "episode_latency": episode_latency_ms,
        "gpu_info": _collect_gpu_info(),
        "cache_stats": cache.stats(),
        "risk_lambda": reset_info.get("risk_lambda"),
        "verdict": verdict,
        "matched_facts": matched_facts,
        "required_facts": required_facts,
        "timestamp": _utc_now(),
    }
    _append_jsonl(question_trace_path, q_record)
    _mirror_file(step_trace_path, drive_dir, "traces/step_traces.jsonl")
    _mirror_file(question_trace_path, drive_dir, "traces/question_traces.jsonl")
    return q_record


def run_pilot(argv: list[str] | None = None) -> dict[str, Any]:
    rl_cfg, model_cfg = load_runtime_configs(ROOT / "configs")
    rl_section = rl_cfg.get("rl", {})

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/pilot/pilot_20_questions.jsonl")
    parser.add_argument("--indexes", type=Path, default=ROOT / "data/indexes")
    parser.add_argument("--repos-dir", type=Path, default=ROOT / "data/repos")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "artifacts/checkpoints/pilot_20")
    parser.add_argument("--initial-checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/pilot_20")
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--cache-db", type=Path, default=ROOT / "data/cache/operations_live_v2.db")
    parser.add_argument("--stage", choices=["stage_a", "stage_b", "stage_c", "all"], default="all")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--risk-lambda", type=float, default=1.0)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--interrupt-after", type=int, default=None, help="Testing hook: stop cleanly after N cases")
    parser.add_argument("--strict-gpu-nf4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mock", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args(argv)

    _set_seed(args.seed)
    strict_nf4 = False if args.mock else bool(args.strict_gpu_nf4)

    cases = load_benchmark(args.manifest)
    if args.max_cases is not None:
        cases = cases[: max(1, args.max_cases)]
    case_ids = [c.case_id for c in cases]
    repo_names = {c.repository_id for c in cases}
    indexes: dict[str, IndexArtifacts] = {name: load_index(args.indexes / name) for name in repo_names}

    cache = OperationCache(db_path=args.cache_db)
    llm = build_llm_service(
        model_cfg,
        mock_mode=args.mock,
        device_override="cpu" if args.mock else None,
        strict_gpu_nf4_override=strict_nf4,
        logger_obj=logger,
    )
    llm_info = llm.runtime_info()

    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=args.repos_dir,
        llm_service=llm,
        cache=cache,
        **build_env_kwargs(rl_cfg, model_cfg),
    )

    stages = ["stage_a", "stage_b", "stage_c"] if args.stage == "all" else [args.stage]
    pilot_run_id = args.run_id or f"pilot20_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = args.output_dir
    trace_dir = out_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    question_trace_path = trace_dir / "question_traces.jsonl"
    step_trace_path = trace_dir / "step_traces.jsonl"
    state_path = out_dir / f"run_state_{pilot_run_id}.json"

    manifest_sha256 = _sha256_file(args.manifest)
    run_state = _load_or_init_run_state(
        state_path=state_path,
        pilot_run_id=pilot_run_id,
        stages=stages,
        case_ids=case_ids,
        manifest_sha256=manifest_sha256,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
    )

    state_dim = int(rl_section.get("state_dim", 18))
    action_dim = int(rl_section.get("action_dim", 6))
    lr = float(rl_section.get("learning_rate", 0.0005))
    gamma = float(rl_section.get("gamma", 0.99))
    replay_cap = int(rl_section.get("replay_buffer_capacity", 20000))
    batch_size = int(rl_section.get("batch_size", 32))
    eps = float(rl_section.get("epsilon_start", 1.0))
    eps_min = float(rl_section.get("epsilon_end", 0.05))
    eps_decay = float(rl_section.get("epsilon_decay", 0.995))
    target_update_interval = int(rl_section.get("target_update_interval", 100))

    init_ckpt_path, init_origin = _prepare_initial_checkpoint(
        ckpt_dir=args.checkpoint_dir,
        initial_checkpoint=args.initial_checkpoint,
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=lr,
        gamma=gamma,
        replay_capacity=replay_cap,
        device="cpu" if args.mock else str(llm.device),
        seed=args.seed,
    )
    trained_ckpt_path = args.checkpoint_dir / "dqn_pilot_trained.pt"
    run_state["stage_a_checkpoint"] = str(init_ckpt_path)
    run_state["stage_b_checkpoint"] = str(trained_ckpt_path)
    _save_run_state(state_path, run_state, args.drive_dir)

    all_question_records: list[dict[str, Any]] = []
    if question_trace_path.exists():
        for line in question_trace_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("pilot_run_id") == pilot_run_id:
                    all_question_records.append(normalize_historical_question_record(rec))

    executed_count = 0
    for stage in stages:
        if stage not in run_state["stages"]:
            run_state["stages"][stage] = {
                "completed": [],
                "failed": [],
                "interrupted": [],
                "pending": list(case_ids),
                "in_progress": None,
            }
        st_state = run_state["stages"][stage]
        if args.resume and st_state.get("interrupted"):
            _prune_incomplete_step_traces(
                step_trace_path, pilot_run_id, stage, st_state["interrupted"]
            )
        completed_set = set(st_state["completed"])

        if stage == "stage_a":
            policy = RepoGuardPolicy(init_ckpt_path, device="cpu")
            ckpt_id = init_ckpt_path.name
            ckpt_origin = init_origin

            def _select(
                obs_arr: np.ndarray, mask: list[bool], _pol: RepoGuardPolicy = policy
            ) -> tuple[list[float], int, dict[str, Any]]:
                qv = _pol.get_q_values(obs_arr, valid_mask=mask)
                act = _pol.select_action(obs_arr, valid_mask=mask)
                return qv, ACTION_LOOKUP.index(act), {
                    "epsilon": 0.0,
                    "is_exploratory": False,
                    "is_greedy": True,
                }

            on_step = None
            eval_lambda: float | None = args.risk_lambda

        elif stage == "stage_b":
            agent = DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                learning_rate=lr,
                gamma=gamma,
                buffer_capacity=replay_cap,
                target_update_interval=target_update_interval,
                device="cpu",
            )
            eps_state = {"value": eps}
            if trained_ckpt_path.exists() and args.resume:
                meta = agent.load(trained_ckpt_path, restore_rng=True)
                eps_state["value"] = float(meta.get("epsilon", eps_state["value"]))
                ckpt_origin = "resumed_stage_b_pilot"
            else:
                agent.load(init_ckpt_path, restore_rng=False)
                agent.update_count = 0
                agent.target_sync_count = 0
                agent.last_target_sync_update = 0
                ckpt_origin = f"stage_b_from_{init_origin}"
            ckpt_id = trained_ckpt_path.name

            def _select(
                obs_arr: np.ndarray,
                mask: list[bool],
                _ag: DQNAgent = agent,
                _eps_ref: dict[str, float] = eps_state,
            ) -> tuple[list[float], int, dict[str, Any]]:
                act, sel_info = _ag.select_action_with_info(
                    obs_arr, epsilon=_eps_ref["value"], valid_mask=mask
                )
                return sel_info["q_values"], act, sel_info

            def on_step(
                obs_arr: np.ndarray,
                act_idx: int,
                rew: float,
                next_obs_arr: np.ndarray,
                done_flag: bool,
                next_mask: list[bool],
                _ag: DQNAgent = agent,
            ) -> dict[str, Any]:
                _ag.replay_buffer.push(obs_arr, act_idx, rew, next_obs_arr, done_flag, next_mask)
                loss_val = _ag.update(batch_size=batch_size)
                return {
                    "loss": loss_val,
                    "update_count": _ag.update_count,
                    "target_sync_count": _ag.target_sync_count,
                    "last_target_sync_update": _ag.last_target_sync_update,
                    "target_update_interval": _ag.target_update_interval,
                    "policy_target_param_diff": round(_ag.policy_target_param_diff(), 6),
                }

            eval_lambda = None  # Sample log-uniform risk_lambda in Stage B

        else:  # stage_c
            if not trained_ckpt_path.exists():
                raise FileNotFoundError(
                    f"Stage C requires trained Stage B checkpoint at {trained_ckpt_path}, "
                    "but it does not exist. Run Stage B before Stage C."
                )
            eval_ckpt = trained_ckpt_path
            policy = RepoGuardPolicy(eval_ckpt, device="cpu")
            ckpt_id = eval_ckpt.name
            ckpt_origin = "in_sample_post_training_diagnostic"

            def _select(
                obs_arr: np.ndarray, mask: list[bool], _pol: RepoGuardPolicy = policy
            ) -> tuple[list[float], int, dict[str, Any]]:
                qv = _pol.get_q_values(obs_arr, valid_mask=mask)
                act = _pol.select_action(obs_arr, valid_mask=mask)
                return qv, ACTION_LOOKUP.index(act), {
                    "epsilon": 0.0,
                    "is_exploratory": False,
                    "is_greedy": True,
                }

            on_step = None
            eval_lambda = args.risk_lambda

        for idx, case in enumerate(cases):
            if case.case_id in completed_set:
                continue
            if args.interrupt_after is not None and executed_count >= args.interrupt_after:
                st_state["interrupted"].append(case.case_id)
                _save_run_state(state_path, run_state, args.drive_dir)
                logger.warning("Controlled interruption triggered after %d episodes.", executed_count)
                return {"pilot_run_id": pilot_run_id, "status": "interrupted", "executed": executed_count}

            st_state["in_progress"] = case.case_id
            _save_run_state(state_path, run_state, args.drive_dir)

            try:
                ep_id = f"{pilot_run_id}_{stage}_{case.case_id}"
                rec = _run_episode(
                    pilot_run_id=pilot_run_id,
                    stage=stage,
                    episode_id=ep_id,
                    case=case,
                    case_idx=idx,
                    env=env,
                    index_obj=indexes[case.repository_id],
                    llm_info=llm_info,
                    cache=cache,
                    checkpoint_id=ckpt_id,
                    checkpoint_origin=ckpt_origin,
                    select_fn=_select,
                    on_step_fn=on_step,
                    step_trace_path=step_trace_path,
                    question_trace_path=question_trace_path,
                    drive_dir=args.drive_dir,
                    risk_lambda=eval_lambda,
                    episode_seed=None if args.resume else (args.seed + idx),
                )
                all_question_records.append(rec)
                executed_count += 1

                if stage == "stage_b":
                    eps_state["value"] = max(eps_min, eps_state["value"] * eps_decay)
                    agent.save(
                        trained_ckpt_path,
                        metadata={
                            "algo": "dqn",
                            "episode": len(st_state["completed"]) + 1,
                            "epsilon": eps_state["value"],
                            "update_count": agent.update_count,
                            "target_sync_count": agent.target_sync_count,
                            "last_target_sync_update": agent.last_target_sync_update,
                            "target_update_interval": agent.target_update_interval,
                            "seed": args.seed,
                            "checkpoint_origin": ckpt_origin,
                            "state_schema_version": STATE_SCHEMA_VERSION,
                        },
                    )
                    _mirror_file(trained_ckpt_path, args.drive_dir, f"checkpoints/{trained_ckpt_path.name}")

                st_state["completed"].append(case.case_id)
                if case.case_id in st_state["pending"]:
                    st_state["pending"].remove(case.case_id)
                if case.case_id in st_state["interrupted"]:
                    st_state["interrupted"].remove(case.case_id)
                st_state["in_progress"] = None
                _save_run_state(state_path, run_state, args.drive_dir)
            except Exception as exc:
                logger.error("Case %s (%s) failed: %s", case.case_id, stage, exc)
                st_state["failed"].append({"case_id": case.case_id, "error": str(exc)})
                st_state["in_progress"] = None
                _save_run_state(state_path, run_state, args.drive_dir)
                raise

    # Export question_results.csv and generation evaluation JSON
    csv_path = out_dir / "question_results.csv"
    if all_question_records:
        fieldnames = [
            "pilot_run_id", "stage", "case_id", "repository_id", "answerability",
            "final_action", "generation_outcome", "semantic_outcome",
            "controller_abstained", "llm_abstained", "abstained",
            "correctness_outcome", "hallucination_outcome",
            "zero_expected_facts", "insufficient_annotation",
            "verdict", "matched_facts", "required_facts",
            "total_reward", "total_steps", "total_tokens", "inference_latency",
            "episode_latency", "textual_abstain_detected", "terminal_reason",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_question_records:
                writer.writerow({k: r.get(k) for k in fieldnames})
        _mirror_file(csv_path, args.drive_dir, "evaluation/question_results.csv")

    summary: dict[str, Any] = {"pilot_run_id": pilot_run_id, "status": "completed", "stages": {}}
    case_map = {c.case_id: c for c in cases}
    for st in stages:
        st_recs = [
            normalize_historical_question_record(r)
            for r in all_question_records
            if r.get("stage") == st
        ]
        gen_inputs = [
            GenerationCaseInput(
                case_id=r["case_id"],
                repository_id=r["repository_id"],
                question=r["question"],
                answer="" if r.get("controller_abstained") else (r["final_answer"] or ""),
                abstained=bool(r.get("abstained", False)),
                answerable=bool(r["answerability"]),
                expected_facts=list(case_map[r["case_id"]].expected_facts),
            )
            for r in st_recs
            if r["case_id"] in case_map
        ]
        if gen_inputs:
            repro = build_reproducibility_metadata(
                dataset_name=args.manifest.name,
                dataset_version="1.0",
                repository_commits={k: v.repository.commit for k, v in indexes.items()},
                model_name=llm_info.get("model_name"),
                model_revision=llm_info.get("model_revision"),
                prompt_version=PROMPT_VERSION,
                index_ids={k: v.index_id for k, v in indexes.items()},
                evaluated_cases=len(gen_inputs),
                root=ROOT,
            )
            stage_eval = evaluate_generation(gen_inputs, indexes=indexes, metadata=repro)
            stage_eval["outcome_breakdown"] = {
                "controller_abstained": sum(1 for r in st_recs if r.get("controller_abstained")),
                "llm_abstained": sum(1 for r in st_recs if r.get("llm_abstained")),
                "abstained": sum(1 for r in st_recs if r.get("abstained")),
                "hallucinations": sum(1 for r in st_recs if r.get("hallucination_outcome")),
                "zero_expected_facts": sum(1 for r in st_recs if r.get("zero_expected_facts")),
                "insufficient_annotation": sum(1 for r in st_recs if r.get("insufficient_annotation")),
                "generation_outcomes": {
                    k: sum(1 for r in st_recs if r.get("generation_outcome") == k)
                    for k in sorted({str(r.get("generation_outcome")) for r in st_recs})
                },
                "semantic_outcomes": {
                    k: sum(1 for r in st_recs if r.get("semantic_outcome") == k)
                    for k in sorted({str(r.get("semantic_outcome")) for r in st_recs})
                },
                "correctness_outcomes": {
                    k: sum(1 for r in st_recs if r.get("correctness_outcome") == k)
                    for k in sorted({str(r.get("correctness_outcome")) for r in st_recs})
                },
            }
            summary["stages"][st] = stage_eval

    summary_path = out_dir / "pilot_evaluation_summary.json"
    _atomic_write_text(summary_path, json.dumps(summary, indent=2))
    _mirror_file(summary_path, args.drive_dir, "evaluation/pilot_evaluation_summary.json")
    return summary


if __name__ == "__main__":
    run_pilot()
