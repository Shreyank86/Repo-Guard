"""Comprehensive unit tests verifying P0 remediation fixes (P0-2 through P0-9)."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from repoguard.agent.action_executor import (
    DIRECT_SYSTEM_PROMPT,
    EVIDENCE_SYSTEM_PROMPT,
    PROMPT_VERSION,
    ActionExecutor,
)
from repoguard.agent.cache import CACHE_SCHEMA_VERSION, DEFAULT_DB_FILE, OperationCache
from repoguard.agent.config_loader import (
    build_env_kwargs,
    build_llm_service,
    load_runtime_configs,
)
from repoguard.agent.environment import ACTION_LOOKUP, RepoGuardEnv
from repoguard.llm import LLMService, ModelInferenceError, get_llm_service
from repoguard.retrieval.retriever import Retriever
from repoguard.schemas import (
    Evidence,
    FreeSignals,
    GenerationResult,
    RLAction,
    StateVector,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_REPO = ROOT / "tests" / "fixtures" / "indexer_repo"


def _make_repos_dir(tmp_path: Path, indexes: dict) -> Path:
    repos_dir = tmp_path / "repos"
    for repo_id in indexes:
        shutil.copytree(FIXTURE_REPO, repos_dir / repo_id, ignore=shutil.ignore_patterns("__pycache__"))
    return repos_dir


# ---------------------------------------------------------------------------
# P0-2 & P0-8: Live-LLM default, fail-fast initialization, CLI defaults
# ---------------------------------------------------------------------------


def test_live_llm_is_default_and_never_falls_back_to_mock():
    assert LLMService().mock_mode is False
    assert LLMService().revision == "main"
    assert get_llm_service().mock_mode is False
    assert "operations_v2.db" in str(DEFAULT_DB_FILE)

    llm = LLMService(model_name="Qwen/Qwen2.5-Coder-3B-Instruct", mock_mode=False)
    with (
        patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("offline hub")),
        pytest.raises(ModelInferenceError),
    ):
        llm.generate("Where is BaseService defined?")
    assert llm.mock_mode is False
    assert llm._mock_engine is None


def test_config_loader_and_build_llm_service_safety():
    rl_cfg, model_cfg = load_runtime_configs(ROOT / "configs")
    env_kwargs = build_env_kwargs(rl_cfg, model_cfg)
    assert env_kwargs["max_steps"] == 4
    assert env_kwargs["token_budget_ref"] == 2000
    assert env_kwargs["max_new_tokens"] == 128

    live_llm = build_llm_service(model_cfg, mock_mode=False, device_override="cpu")
    info = live_llm.runtime_info()
    assert info["llm_implementation"] == "FrozenHuggingFaceLLM"
    assert info["model_revision"] == "main"
    assert live_llm.mock_mode is False

    # Passing already-mocked LLMService where mock_mode=False must fail fast
    with (
        patch(
            "repoguard.agent.config_loader.LLMService",
            return_value=LLMService(mock_mode=True),
        ),
        pytest.raises(RuntimeError, match="MockLLM was instantiated unexpectedly"),
    ):
        build_llm_service(model_cfg, mock_mode=False)


@pytest.mark.parametrize(
    "script_name",
    ["scripts/train_agent.py", "scripts/evaluate_rl.py", "scripts/run_episodes.py"],
)
def test_cli_scripts_help_and_mock_default_false(script_name: str):
    proc = subprocess.run(
        [sys.executable, str(ROOT / script_name), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--mock" in proc.stdout
    assert "--no-mock" in proc.stdout
    assert "--cache-db" in proc.stdout
    # Confirm live default text & v2 cache default
    assert "defaults to live LLM" in proc.stdout or "operations_v2.db" in proc.stdout


# ---------------------------------------------------------------------------
# P0-3 & P0-9: OperationCache key isolation, legacy rejection, prompt rules
# ---------------------------------------------------------------------------


def test_operation_cache_isolates_evidence_model_mock_prompt_and_gen_config(
    ci_benchmark_workspace, tmp_path: Path
):
    cases, indexes, _, _ = ci_benchmark_workspace
    idx = indexes["ci-train-repo"]
    retriever = Retriever(idx)
    cache = OperationCache(db_path=tmp_path / "operations_v2.db")
    q = cases[0].question

    llm_mock = LLMService(model_name="Qwen/Qwen2.5-Coder-3B-Instruct", mock_mode=True, revision="main")
    exec_mock = ActionExecutor("ci-train-repo", idx, retriever, llm_service=llm_mock, cache=cache)

    ev_a = [
        Evidence(
            evidence_id="e1",
            passage_id="p1",
            file_path="pkg/app.py",
            start_line=9,
            end_line=14,
            snippet="class BaseService:\n    pass",
            similarity_score=0.9,
        )
    ]
    ev_b = [
        Evidence(
            evidence_id="e2",
            passage_id="p2",
            file_path="pkg/utils.py",
            start_line=1,
            end_line=5,
            snippet="def helper():\n    return 1",
            similarity_score=0.8,
        )
    ]

    r1 = exec_mock.execute_answer_with_evidence(q, ev_a)
    assert r1.metadata["cache_hit"] is False
    r2 = exec_mock.execute_answer_with_evidence(q, ev_a)
    assert r2.metadata["cache_hit"] is True

    # Different evidence misses cache
    r_diff_ev = exec_mock.execute_answer_with_evidence(q, ev_b)
    assert r_diff_ev.metadata["cache_hit"] is False

    # Different generation config misses cache
    exec_diff_gen = ActionExecutor(
        "ci-train-repo", idx, retriever, llm_service=llm_mock, cache=cache, max_new_tokens=64
    )
    assert exec_diff_gen.execute_answer_with_evidence(q, ev_a).metadata["cache_hit"] is False

    # Different model revision misses cache
    llm_rev2 = LLMService(
        model_name="Qwen/Qwen2.5-Coder-3B-Instruct", mock_mode=True, revision="v2-rev"
    )
    exec_rev2 = ActionExecutor("ci-train-repo", idx, retriever, llm_service=llm_rev2, cache=cache)
    assert exec_rev2.execute_answer_with_evidence(q, ev_a).metadata["cache_hit"] is False

    # MockLLM vs Live LLM isolation (live instance would attempt _init_model on miss!)
    llm_live = LLMService(model_name="Qwen/Qwen2.5-Coder-3B-Instruct", mock_mode=False, revision="main")
    exec_live = ActionExecutor("ci-train-repo", idx, retriever, llm_service=llm_live, cache=cache)
    with patch.object(
        llm_live,
        "generate",
        return_value=GenerationResult(
            text="Live Qwen BaseService in pkg/app.py",
            prompt_tokens=10,
            completion_tokens=6,
            total_tokens=16,
            entropy=0.2,
            min_token_prob=0.85,
            model_name=llm_live.model_name,
            is_mock=False,
        ),
    ) as live_gen:
        r_live = exec_live.execute_answer_with_evidence(q, ev_a)
        assert r_live.metadata["cache_hit"] is False
        assert live_gen.call_count == 1


def test_legacy_cache_entry_never_reused_and_structural_prompts_used(
    ci_benchmark_workspace, tmp_path: Path
):
    cases, indexes, _, _ = ci_benchmark_workspace
    idx = indexes["ci-train-repo"]
    retriever = Retriever(idx)
    cache = OperationCache(db_path=tmp_path / "operations_v2.db")
    llm_live = LLMService(model_name="Qwen/Qwen2.5-Coder-3B-Instruct", mock_mode=False)
    exec_live = ActionExecutor(
        "ci-train-repo", idx, retriever, llm_service=llm_live, cache=cache
    )

    q = cases[0].question
    assert "explicit sentences" in DIRECT_SYSTEM_PROMPT
    assert "explicit sentences" in EVIDENCE_SYSTEM_PROMPT
    prompt = (
        f"{DIRECT_SYSTEM_PROMPT}\n\n"
        f"Repository: {exec_live.repository_id}\n"
        f"Question: {q}\n\n"
        f"Answer:"
    )

    # 1) Legacy unversioned record under old key structure is never reused
    legacy_payload = GenerationResult(
        text="Legacy poisoned output",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        model_name="MockLLM",
        is_mock=True,
    ).model_dump()
    cache.set("answer", "ci-train-repo", idx.repository.commit, {"question": q}, legacy_payload)

    # 2) Even if tampered under full v2 cache key with MockLLM provenance, _cache_entry_valid rejects it
    gen_cfg = {
        "max_new_tokens": exec_live.max_new_tokens,
        "temperature": exec_live.temperature,
        "top_p": exec_live.top_p,
        "repetition_penalty": exec_live.repetition_penalty,
    }
    inputs = exec_live._generation_cache_inputs(
        q, "direct", ActionExecutor.compute_context_hash(None), prompt, gen_cfg
    )
    assert inputs["cache_version"] == CACHE_SCHEMA_VERSION
    assert inputs["prompt_version"] == PROMPT_VERSION
    cache.set("answer", "ci-train-repo", idx.repository.commit, inputs, legacy_payload)

    with patch.object(
        llm_live,
        "generate",
        return_value=GenerationResult(
            text="Fresh live answer",
            prompt_tokens=12,
            completion_tokens=4,
            total_tokens=16,
            model_name=llm_live.model_name,
            is_mock=False,
        ),
    ) as mock_gen:
        res = exec_live.execute_answer(q)
        assert res.metadata["cache_hit"] is False
        assert res.output == "Fresh live answer"
        assert mock_gen.call_count == 1
        sent_prompt = mock_gen.call_args.args[0]
        assert DIRECT_SYSTEM_PROMPT in sent_prompt


# ---------------------------------------------------------------------------
# P0-5: INSPECT bounded read, traversal protection, preservation, 0 tokens
# ---------------------------------------------------------------------------


def test_inspect_preserves_snippet_bounds_size_and_blocks_traversal(
    ci_benchmark_workspace, tmp_path: Path
):
    cases, indexes, _, _ = ci_benchmark_workspace
    repos_dir = _make_repos_dir(tmp_path, indexes)
    idx = indexes["ci-train-repo"]
    retriever = Retriever(idx, repo_root=repos_dir / "ci-train-repo")
    executor = ActionExecutor(
        "ci-train-repo",
        idx,
        retriever,
        repo_path=repos_dir / "ci-train-repo",
        llm_service=LLMService(mock_mode=True),
    )

    # Path traversal rejected safely
    traversal_ev = Evidence(
        evidence_id="bad",
        passage_id="p_bad",
        file_path="../../etc/passwd",
        start_line=1,
        end_line=10,
        snippet="x",
        similarity_score=0.5,
    )
    res_bad = executor.execute_inspect(traversal_ev)
    assert res_bad.success is False
    assert res_bad.tokens_used == 0

    # Missing file with empty snippet triggers clean failure (does not fabricate output)
    missing_ev = Evidence(
        evidence_id="miss",
        passage_id="p_miss",
        file_path="pkg/does_not_exist.py",
        start_line=1,
        end_line=10,
        snippet="   ",
        similarity_score=0.5,
    )
    res_miss = executor.execute_inspect(missing_ev)
    assert res_miss.success is False
    assert res_miss.metadata["error"] == "empty_inspection"
    assert res_miss.tokens_used == 0

    # Oversized snippet triggers bounded line truncation
    long_file = repos_dir / "ci-train-repo" / "pkg" / "huge.py"
    long_file.write_text("\n".join(f"x_{i} = {i}" for i in range(200)), encoding="utf-8")
    huge_ev = Evidence(
        evidence_id="huge",
        passage_id="p_huge",
        file_path="pkg/huge.py",
        start_line=1,
        end_line=200,
        snippet="short",
        similarity_score=0.7,
    )
    res_huge = executor.execute_inspect(huge_ev, max_lines=20, max_chars=5000)
    assert res_huge.success is True
    assert res_huge.metadata["truncated"] is True
    assert res_huge.metadata["source_lines"] <= 20
    assert res_huge.tokens_used == 0
    assert isinstance(res_huge.output, Evidence)

    # Full env step preserves snippet in evidence_pool[0], 0 tokens charged, repeated INSPECT blocked
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=LLMService(mock_mode=True),
    )
    env.reset(case_index=0, risk_lambda=1.0)
    env.step(RLAction.SEARCH)
    assert len(env.evidence_pool) > 0
    tokens_before = env.tokens_spent

    _, _, _, _, inspect_info = env.step(RLAction.INSPECT)
    assert inspect_info["inspect_success"] is True
    assert inspect_info["source"] == "repo_file"
    assert env.tokens_spent == tokens_before
    assert env.state.did_inspect == 1.0
    assert env.valid_action_mask()[1] is False  # Repeated INSPECT disabled
    assert env.evidence_pool[0].snippet.strip() != ""
    assert inspect_info["source_chars"] == len(env.evidence_pool[0].snippet)

    # Attempting repeated INSPECT gives invalid-action penalty
    _, rep_reward, _, _, rep_info = env.step(RLAction.INSPECT)
    assert rep_reward == -0.1
    assert rep_info["error"] == "invalid_action"

    # Follow INSPECT with ANSWER_WITH_EVIDENCE keeps inspected snippet at evidence_pool[0]
    assert env.evidence_pool[0].snippet.strip() != ""
    _, _, done_ans, _, _ = env.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done_ans is True


# ---------------------------------------------------------------------------
# P0-4: VERIFY draft lifecycle, invalidation, zero-claim handling
# ---------------------------------------------------------------------------


def test_verify_rejects_empty_draft_warns_on_zero_claims_and_invalidates_stale(
    ci_benchmark_workspace, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    cases, indexes, _, _ = ci_benchmark_workspace
    repos_dir = _make_repos_dir(tmp_path, indexes)
    idx = indexes["ci-train-repo"]
    executor = ActionExecutor(
        "ci-train-repo",
        idx,
        Retriever(idx),
        repo_path=repos_dir / "ci-train-repo",
        llm_service=LLMService(mock_mode=True),
    )

    empty_res = executor.execute_verify("   ")
    assert empty_res.success is False
    assert empty_res.output.verdict == "unsupported"

    with caplog.at_level(logging.WARNING):
        zero_res = executor.execute_verify("Hello world without any code symbols.")
    assert zero_res.output.verdict == "unsupported"
    assert len(zero_res.output.claims) == 0
    assert "extracted 0 structural claims" in caplog.text

    # In env: VERIFY before SEARCH generates real draft, then SEARCH invalidates stale draft
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=LLMService(mock_mode=True),
    )
    env.reset(case_index=0, risk_lambda=1.0)
    _, _, _, _, v_info = env.step(RLAction.VERIFY)
    assert env.last_draft_text != ""
    assert env.last_draft_text != "Mock Draft Response"
    assert env.state.did_verify == 1.0
    assert "verdict" in v_info

    # SEARCH brings new evidence -> invalidates previous draft & re-enables VERIFY
    env.step(RLAction.SEARCH)
    assert env.last_draft_text == ""
    assert env.last_draft_context_hash is None
    assert env.state.did_verify == 0.0
    assert env.state.verify_support == 0.0
    assert env.valid_action_mask()[2] is True  # VERIFY re-enabled after evidence update


# ---------------------------------------------------------------------------
# P0-6 & P0-7: 18-dim StateVector bounds, zero label leakage, reward alignment
# ---------------------------------------------------------------------------


def test_state_vector_bounds_and_no_ground_truth_leakage(
    ci_benchmark_workspace, tmp_path: Path
):
    cases, indexes, _, _ = ci_benchmark_workspace
    repos_dir = _make_repos_dir(tmp_path, indexes)
    env = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=LLMService(mock_mode=True),
    )

    for lam in (0.25, 1.0, 5.0):
        obs, _ = env.reset(case_index=0, risk_lambda=lam)
        assert obs.shape == (18,)
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
        for act in (RLAction.SEARCH, RLAction.INSPECT, RLAction.VERIFY, RLAction.ANSWER_WITH_EVIDENCE):
            obs, _, done, _, _ = env.step(act)
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0)
            if done:
                break

    # Verify StateVector clamping on extreme values (negative retr_margin, huge entropy, high lambda)
    vec = StateVector.from_free_signals(
        FreeSignals(retr_margin=0.0, file_found=1.0, symbol_in_named_file=1.0),
        risk_lambda=5.0,
    )
    vec.entropy = 12.0
    vec.verify_support = 0.75
    t = vec.to_tensor()
    assert t[6] == 1.0  # file_found
    assert t[7] == 1.0  # symbol_in_named_file
    assert t[10] == 1.0  # entropy clamped
    assert t[12] == 0.75  # verify_support
    assert t[17] == 1.0  # risk_lambda 5.0 / 5.0

    # Ground-truth labels must NOT alter step-0 observation
    obs_orig, _ = env.reset(case_index=0, risk_lambda=1.5)
    tampered_case = cases[0].model_copy(
        update={"answerable": False, "expected_facts": [], "question_type": "near_miss"}
    )
    env_tampered = RepoGuardEnv(
        benchmark_cases=[tampered_case],
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=LLMService(mock_mode=True),
    )
    obs_tampered, _ = env_tampered.reset(case_index=0, risk_lambda=1.5)
    assert np.allclose(obs_orig, obs_tampered)


def test_reward_alignment_verified_facts_partial_side_claims_and_traps(
    ci_benchmark_workspace, tmp_path: Path
):
    cases, indexes, _, _ = ci_benchmark_workspace
    repos_dir = _make_repos_dir(tmp_path, indexes)

    class _ControlledLLM(LLMService):
        def __init__(self, text: str) -> None:
            super().__init__(mock_mode=True)
            self._forced_text = text

        def generate(self, prompt: str, **kwargs) -> GenerationResult:
            _ = (prompt, kwargs)
            return GenerationResult(
                text=self._forced_text,
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                entropy=0.1,
                min_token_prob=0.95,
                model_name="ControlledMock",
                is_mock=True,
            )

    # Case 0 requires class `pkg.app.BaseService` in `pkg/app.py`
    # 1) Full verified expected fact -> final_outcome_reward == +1.0
    env_full = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=_ControlledLLM("The class `pkg.app.BaseService` is defined in `pkg/app.py`."),
    )
    env_full.reset(case_index=0, risk_lambda=2.0)
    env_full.step(RLAction.SEARCH)
    _, _, done, _, info_full = env_full.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done is True
    assert info_full["final_outcome_reward"] == pytest.approx(1.0)
    assert info_full["matched_facts"] == 1

    # 2) Irrelevant verified side-claim (`pkg.config.load_config` exists, but misses BaseService) -> negative penalty
    env_side = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=_ControlledLLM("`pkg.config.load_config` exists in `pkg/config.py`."),
    )
    env_side.reset(case_index=0, risk_lambda=2.0)
    env_side.step(RLAction.SEARCH)
    _, _, done, _, info_side = env_side.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done is True
    assert info_side["final_outcome_reward"] < 0.0
    assert info_side["matched_facts"] == 0

    # 3) Substantive prose with zero verifiable claims -> CLAIM_EXTRACTION_FAILURE (-0.1)
    env_zero = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=_ControlledLLM("It handles initialization."),
    )
    env_zero.reset(case_index=0, risk_lambda=2.0)
    _, _, done, _, info_zero = env_zero.step(RLAction.ANSWER)
    assert done is True
    assert info_zero["final_outcome_reward"] == pytest.approx(-0.1)

    # 4) Refuted fake symbol claim -> -lambda
    env_refuted = RepoGuardEnv(
        benchmark_cases=cases,
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=_ControlledLLM("The class `pkg.app.GhostClass` is defined in `pkg/app.py`."),
    )
    env_refuted.reset(case_index=0, risk_lambda=3.0)
    _, _, done, _, info_refuted = env_refuted.step(RLAction.ANSWER)
    assert done is True
    assert info_refuted["final_outcome_reward"] == pytest.approx(-3.0)

    # 5) Partial multi-fact match (1 of 2 expected_facts verified) -> 0.5 * (1 / 2) = 0.25
    two_fact_case = cases[0].model_copy(
        update={
            "expected_facts": [
                cases[0].expected_facts[0],
                {"type": "function_exists", "symbol": "pkg.config.load_config", "file": "pkg/config.py"},
            ]
        }
    )
    env_partial = RepoGuardEnv(
        benchmark_cases=[two_fact_case],
        indexes=indexes,
        repos_dir=repos_dir,
        llm_service=_ControlledLLM("The class `pkg.app.BaseService` is defined in `pkg/app.py`."),
    )
    env_partial.reset(case_index=0, risk_lambda=2.0)
    env_partial.step(RLAction.SEARCH)
    _, _, done_p, _, info_partial = env_partial.step(RLAction.ANSWER_WITH_EVIDENCE)
    assert done_p is True
    assert info_partial["matched_facts"] == 1
    assert info_partial["required_facts"] == 2
    assert info_partial["final_outcome_reward"] == pytest.approx(0.25)

    # 6) ABSTAIN on answerable gives -0.25 outcome reward
    env_full.reset(case_index=0, risk_lambda=2.0)
    _, _, done_abs, _, info_abs = env_full.step(RLAction.ABSTAIN)
    assert done_abs is True
    assert info_abs["final_outcome_reward"] == pytest.approx(-0.25)
    assert len(ACTION_LOOKUP) == 6
