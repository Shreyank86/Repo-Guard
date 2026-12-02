"""Focused offline unit tests for 20-question pilot readiness remediation."""

from __future__ import annotations

import builtins
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from repoguard.agent.config_loader import (
    build_env_kwargs,
    load_runtime_configs,
    validate_model_config,
)
from repoguard.agent.dqn import STATE_SCHEMA_VERSION, DQNAgent
from repoguard.agent.environment import RepoGuardEnv
from repoguard.agent.policy import RepoGuardPolicy
from repoguard.agent.reinforce import REINFORCEAgent
from repoguard.evaluation.benchmark import load_benchmark
from repoguard.exceptions import ModelInferenceError
from repoguard.llm import LLMService
from repoguard.schemas import RLAction

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


# ---------------------------------------------------------------------------
# 1. Configuration tests
# ---------------------------------------------------------------------------


def test_model_config_generation_section_and_validation():
    rl_cfg, model_cfg = load_runtime_configs(ROOT / "configs")
    env_kwargs = build_env_kwargs(rl_cfg, model_cfg)
    assert model_cfg["generation"]["temperature"] == 0.1
    assert model_cfg["generation"]["max_new_tokens"] == 128
    assert model_cfg["model"]["strict_gpu_nf4"] is False
    assert env_kwargs["temperature"] == 0.1
    assert env_kwargs["max_new_tokens"] == 128

    bad_cfg = {
        "model": {"name": "Qwen/Qwen2.5-Coder-3B-Instruct", "temperature": 0.7},
        "generation": {"temperature": 0.1},
    }
    with pytest.raises(ValueError, match="must be placed under 'generation:'"):
        validate_model_config(bad_cfg)

    unknown_cfg = {"model": {"name": "x", "bogus_key": 1}, "generation": {}}
    with pytest.raises(ValueError, match="Unknown keys under 'model:'"):
        validate_model_config(unknown_cfg)


# ---------------------------------------------------------------------------
# 2. Strict LLM GPU/NF4 & OOM tests
# ---------------------------------------------------------------------------


def test_strict_gpu_nf4_prohibits_cpu_and_fp16_fallbacks():
    with (
        patch("repoguard.llm.torch.cuda.is_available", return_value=False),
        pytest.raises(ModelInferenceError, match="Refusing CPU fallback"),
    ):
        LLMService(strict_gpu_nf4=True, mock_mode=False)

    with (
        patch("repoguard.llm.torch.cuda.is_available", return_value=True),
        pytest.raises(ModelInferenceError, match="Refusing CPU fallback"),
    ):
        LLMService(device="cpu", strict_gpu_nf4=True, mock_mode=False)

    with (
        patch("repoguard.llm.torch.cuda.is_available", return_value=True),
        pytest.raises(ModelInferenceError, match="quantization_bits=4"),
    ):
        LLMService(device="cuda", quantization_bits=8, strict_gpu_nf4=True, mock_mode=False)


def test_strict_gpu_nf4_rejects_missing_bnb_and_nf4_init_failure():
    with patch("repoguard.llm.torch.cuda.is_available", return_value=True):
        llm = LLMService(device="cuda", quantization_bits=4, strict_gpu_nf4=True, mock_mode=False)
        info = llm.runtime_info()
        assert info["strict_gpu_nf4"] is True
        assert info["model_loaded"] is False
        assert info["cuda_available"] is True

        real_import = builtins.__import__

        def _fail_bnb(name, *args, **kwargs):
            if name == "bitsandbytes":
                raise ImportError("no bitsandbytes")
            return real_import(name, *args, **kwargs)

        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=SimpleNamespace(eos_token_id=0)),
            patch("builtins.__import__", side_effect=_fail_bnb),
            pytest.raises(ModelInferenceError, match="Refusing FP16/CPU fallback"),
        ):
            llm._init_model()


def test_llm_oom_cleanup_raises_model_inference_error():
    llm = LLMService(device="cpu", mock_mode=False)
    llm._tokenizer = lambda _prompt, **_kw: SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        eos_token_id=0,
    )
    llm._tokenizer.eos_token_id = 0  # type: ignore[attr-defined]

    class _OOMModel:
        device = torch.device("cpu")

        def generate(self, **_kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    llm._model = _OOMModel()
    with (
        patch("repoguard.llm.torch.cuda.is_available", return_value=True),
        patch("repoguard.llm.torch.cuda.reset_peak_memory_stats"),
        patch("repoguard.llm.torch.cuda.empty_cache") as mock_empty_cache,
        pytest.raises(ModelInferenceError, match="CUDA out of memory") as exc_info,
    ):
        llm.generate("test prompt")
    assert isinstance(exc_info.value.__cause__, torch.cuda.OutOfMemoryError)
    assert mock_empty_cache.called

    # Failure during tokenization before tensors are created must not mask original exception
    def _bad_tokenizer(_prompt, **_kw):
        raise ValueError("tokenizer failure")

    llm._tokenizer = _bad_tokenizer
    with (
        patch("repoguard.llm.torch.cuda.is_available", return_value=True),
        patch("repoguard.llm.torch.cuda.empty_cache") as mock_empty_cache_tok,
        pytest.raises(ValueError, match="tokenizer failure"),
    ):
        llm.generate("test prompt")
    assert mock_empty_cache_tok.called


# ---------------------------------------------------------------------------
# 3. RL environment step-limit, single step-penalty, and did_verify tests
# ---------------------------------------------------------------------------


def test_env_single_step_penalty_and_max_steps_enforcement(ci_benchmark_workspace):
    cases, indexes, _, _ = ci_benchmark_workspace
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=LLMService(mock_mode=True),
        c_step=0.01,
        max_steps=4,
    )

    # 1-step episode (ABSTAIN on trap -> 0.0 reward)
    trap_idx = next(i for i, c in enumerate(cases) if not c.answerable)
    env.reset(case_index=trap_idx, risk_lambda=2.0)
    _, r1, done1, _, info1 = env.step(RLAction.ABSTAIN)
    assert done1 is True
    assert r1 == 0.0
    assert info1["step"] == 1
    with pytest.raises(RuntimeError, match="already terminated"):
        env.step(RLAction.ABSTAIN)

    # 2-step episode (SEARCH -> ABSTAIN): exactly one -0.01 step penalty total
    env.reset(case_index=trap_idx, risk_lambda=2.0)
    _, r_search, done_s, _, _ = env.step(RLAction.SEARCH)
    assert done_s is False
    assert r_search == -0.01
    _, r_term, done_t, _, info_t = env.step(RLAction.ABSTAIN)
    assert done_t is True
    assert r_term == 0.0
    assert info_t["step_penalty"] == 0.0
    assert info_t["cumulative_step_penalty"] == 0.01

    # Max-length 4-step episode: step 4 (after 3 non-terminal steps) masks non-terminal actions
    env.reset(case_index=0, risk_lambda=1.0)
    env.step(RLAction.SEARCH)
    env.step(RLAction.INSPECT)
    env.step(RLAction.VERIFY)
    mask_at_3 = env.valid_action_mask()
    assert mask_at_3[:3] == [False, False, False]
    assert mask_at_3[3] is True
    assert mask_at_3[5] is True
    _, _, done_4, _, info_4 = env.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done_4 is True
    assert info_4["step"] == 4


def test_env_did_verify_only_set_on_successful_verify(ci_benchmark_workspace):
    cases, indexes, _, _ = ci_benchmark_workspace

    class _EmptyLLM(LLMService):
        def __init__(self):
            super().__init__(mock_mode=True)

        def generate(self, prompt: str, **kwargs):
            res = super().generate(prompt, **kwargs)
            return res.model_copy(update={"text": ""})

    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=_EmptyLLM(),
    )
    env.reset(case_index=0)
    _, _, done, _, info = env.step(RLAction.VERIFY)
    assert done is False
    assert info["verify_success"] is False
    assert env.state.did_verify == 0.0


# ---------------------------------------------------------------------------
# 4. Checkpoint schema safety tests
# ---------------------------------------------------------------------------


def test_checkpoint_schema_version_and_legacy_rejection(tmp_path: Path):
    legacy_path = ROOT / "artifacts/checkpoints/dqn/dqn_checkpoint_ep30.pt"
    if legacy_path.exists():
        before_bytes = legacy_path.read_bytes()
        agent = DQNAgent(state_dim=18, action_dim=6, device="cpu")
        with pytest.raises(ValueError, match="missing 'state_schema_version'"):
            agent.load(legacy_path)
        with pytest.raises(ValueError, match="missing 'state_schema_version'"):
            RepoGuardPolicy(legacy_path, device="cpu")
        assert legacy_path.read_bytes() == before_bytes

    # Valid v2 save/load
    agent = DQNAgent(state_dim=18, action_dim=6, device="cpu")
    v2_path = tmp_path / "dqn_v2.pt"
    agent.save(v2_path, metadata={"episode": 0, "checkpoint_origin": "fresh_initialization"})
    meta = agent.load(v2_path)
    assert meta["checkpoint_origin"] == "fresh_initialization"
    pol = RepoGuardPolicy(v2_path, device="cpu")
    assert len(pol.get_q_values(np.zeros(18, dtype=np.float32))) == 6

    # Wrong state_dim rejected
    bad_dim_path = tmp_path / "bad_dim.pt"
    raw = torch.load(str(v2_path), map_location="cpu", weights_only=False)
    raw["state_dim"] = 12
    torch.save(raw, str(bad_dim_path))
    with pytest.raises(ValueError, match="state_dim=12"):
        agent.load(bad_dim_path)

    # Corrupted checkpoint rejected
    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_text("not a torch checkpoint", encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError, OSError, EOFError, pickle.UnpicklingError)):
        agent.load(corrupt_path)

    # Algorithm identity enforcement (DQN vs REINFORCE vs missing algo)
    rf_agent = REINFORCEAgent(state_dim=18, action_dim=6, device="cpu")
    rf_path = tmp_path / "rf_v2.pt"
    rf_agent.save(rf_path, metadata={"episode": 1})

    with pytest.raises(ValueError, match="Incompatible checkpoint algo"):
        agent.load(rf_path)
    with pytest.raises(ValueError, match="Incompatible checkpoint algo"):
        rf_agent.load(v2_path)

    no_algo_path = tmp_path / "no_algo.pt"
    raw_no_algo = torch.load(str(v2_path), map_location="cpu", weights_only=False)
    raw_no_algo.pop("algo", None)
    if isinstance(raw_no_algo.get("metadata"), dict):
        raw_no_algo["metadata"].pop("algo", None)
    torch.save(raw_no_algo, str(no_algo_path))
    with pytest.raises(ValueError, match="missing required algorithm identity"):
        agent.load(no_algo_path)
    with pytest.raises(ValueError, match="missing or unsupported algorithm identity"):
        RepoGuardPolicy(no_algo_path, device="cpu")


# ---------------------------------------------------------------------------
# 5. Manifest & Pilot Runner / Recovery tests
# ---------------------------------------------------------------------------


def test_pilot_20_manifest_integrity():
    manifest_path = ROOT / "data/pilot/pilot_20_questions.jsonl"
    if not manifest_path.exists():
        pytest.skip("data/pilot/pilot_20_questions.jsonl not present in CI container")
    cases = load_benchmark(manifest_path)
    assert len(cases) == 20
    assert len({c.case_id for c in cases}) == 20
    assert sum(1 for c in cases if c.answerable) == 10
    assert sum(1 for c in cases if not c.answerable) == 10

    source_path = ROOT / "data/questions/phase2_benchmark_v1.jsonl"
    if source_path.exists():
        source_cases = {c.case_id for c in load_benchmark(source_path)}
        assert all(c.case_id in source_cases for c in cases)


def test_pilot_runner_traces_and_controlled_interruption_recovery(ci_benchmark_workspace, tmp_path: Path):
    import run_pilot_20  # noqa: E402

    cases, _indexes, _benchmark_path, indexes_dir = ci_benchmark_workspace
    repos_dir = tmp_path / "repos"
    repos_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_path / "mini_manifest.jsonl"
    manifest_path.write_text(
        "\n".join(c.model_dump_json() for c in cases) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "pilot_out"
    ckpt_dir = tmp_path / "pilot_ckpts"
    cache_db = tmp_path / "cache.db"
    drive_dir = tmp_path / "drive_mirror"

    # Controlled interruption after 2 cases in Stage A
    res1 = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_a",
        "--run-id", "test_run_1",
        "--max-cases", "4",
        "--interrupt-after", "2",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--drive-dir", str(drive_dir),
        "--mock",
    ])
    assert res1["status"] == "interrupted"
    assert res1["executed"] == 2

    # Resume same run: completes remaining 2 cases without rerunning first 2
    res2 = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_a",
        "--run-id", "test_run_1",
        "--max-cases", "4",
        "--resume",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--drive-dir", str(drive_dir),
        "--mock",
    ])
    assert res2["status"] == "completed"

    q_lines = [
        json.loads(line)
        for line in (out_dir / "traces/question_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(q_lines) == 4
    assert len({r["case_id"] for r in q_lines}) == 4
    assert all(r["state_schema_version"] == STATE_SCHEMA_VERSION for r in q_lines)
    assert all(r["checkpoint_origin"] == "fresh_initialization" for r in q_lines)
    assert all("question_type" in r and "correctness_outcome" in r and "hallucination_outcome" in r for r in q_lines)
    assert (drive_dir / "traces/question_traces.jsonl").stat().st_size > 0
    assert (drive_dir / "evaluation/question_results.csv").stat().st_size > 0

    # Stage C must fail explicitly if Stage B checkpoint does not exist
    with pytest.raises(FileNotFoundError, match="Stage C requires trained Stage B checkpoint"):
        run_pilot_20.run_pilot([
            "--manifest", str(manifest_path),
            "--indexes", str(indexes_dir),
            "--repos-dir", str(repos_dir),
            "--stage", "stage_c",
            "--run-id", "test_run_1",
            "--max-cases", "4",
            "--resume",
            "--output-dir", str(out_dir),
            "--checkpoint-dir", str(ckpt_dir),
            "--cache-db", str(cache_db),
            "--mock",
        ])

    # Run Stage B then Stage C across separate invocations with --resume
    res_b = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_b",
        "--run-id", "test_run_1",
        "--max-cases", "4",
        "--resume",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--drive-dir", str(drive_dir),
        "--mock",
    ])
    assert res_b["status"] == "completed"
    assert (ckpt_dir / "dqn_v2_init.pt").exists()
    assert (ckpt_dir / "dqn_pilot_trained.pt").exists()

    res_c = run_pilot_20.run_pilot([
        "--manifest", str(manifest_path),
        "--indexes", str(indexes_dir),
        "--repos-dir", str(repos_dir),
        "--stage", "stage_c",
        "--run-id", "test_run_1",
        "--max-cases", "4",
        "--resume",
        "--output-dir", str(out_dir),
        "--checkpoint-dir", str(ckpt_dir),
        "--cache-db", str(cache_db),
        "--drive-dir", str(drive_dir),
        "--mock",
    ])
    assert res_c["status"] == "completed"
    all_q = [
        json.loads(line)
        for line in (out_dir / "traces/question_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stage_c_rows = [r for r in all_q if r["stage"] == "stage_c"]
    assert len(stage_c_rows) == 4
    assert all(r["checkpoint_origin"] == "in_sample_post_training_diagnostic" for r in stage_c_rows)


def test_reward_components_sum_matches_env_step_reward(ci_benchmark_workspace):
    cases, indexes, _, _ = ci_benchmark_workspace
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=LLMService(mock_mode=True),
        c_token=0.2,
        c_step=0.01,
    )
    env.reset(case_index=0, risk_lambda=1.0)
    _, r_search, _, _, _ = env.step(RLAction.SEARCH)
    assert r_search == pytest.approx(-0.01, abs=1e-6)
    _, r_term, done, _, info = env.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done is True
    expected_term = (
        float(info["final_outcome_reward"])
        - float(info["token_penalty"])
        - float(info["step_penalty"])
    )
    assert r_term == pytest.approx(expected_term, abs=1e-6)


@pytest.mark.parametrize(
    "actions,expected_cum_step",
    [
        ([RLAction.SEARCH, RLAction.ANSWER], 0.01),
        ([RLAction.SEARCH, RLAction.INSPECT, RLAction.ANSWER], 0.02),
        ([RLAction.VERIFY, RLAction.ANSWER], 0.01),
        ([RLAction.ABSTAIN], 0.0),
        ([RLAction.SEARCH, RLAction.INSPECT, RLAction.VERIFY, RLAction.ANSWER_WITH_EVIDENCE], 0.03),
    ],
)
def test_environment_reward_accounting_all_trajectories(
    ci_benchmark_workspace, actions: list[RLAction], expected_cum_step: float
):
    cases, indexes, _, _ = ci_benchmark_workspace
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        llm_service=LLMService(mock_mode=True),
        c_token=0.2,
        c_step=0.01,
        max_steps=4,
    )
    env.reset(case_index=0, risk_lambda=1.0)
    non_term_sum = 0.0
    term_reward = 0.0
    last_info = {}
    for act in actions:
        _, rew, done, _, info = env.step(act)
        last_info = info
        if not done:
            assert rew == pytest.approx(-0.01, abs=1e-6)
            non_term_sum += rew
        else:
            term_reward = rew
    assert done is True
    assert last_info["step"] == len(actions)
    assert last_info["cumulative_step_penalty"] == pytest.approx(expected_cum_step, abs=1e-6)
    assert non_term_sum == pytest.approx(-expected_cum_step, abs=1e-6)
    reconciled = (
        float(last_info["final_outcome_reward"])
        - float(last_info["token_penalty"])
        - float(last_info["cumulative_step_penalty"])
    )
    assert (non_term_sum + term_reward) == pytest.approx(reconciled, abs=1e-6)
