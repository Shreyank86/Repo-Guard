"""Unit and integration tests for Faithfulness, Answer Relevance, and Answer Correctness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from repoguard.agent.dqn import DQNAgent
from repoguard.agent.environment import RepoGuardEnv
from repoguard.evaluation.benchmark import BenchmarkCase, SourceReference, load_benchmark
from repoguard.evaluation.benchmark_scoring import (
    GenerationSettings,
    Prediction,
    evaluate_predictions,
    summarize,
)
from repoguard.evaluation.generation_metrics import (
    ANSWER_RELEVANCE_RUBRIC,
    ANSWER_RELEVANCE_RUBRIC_VERSION,
    AnswerRelevanceReview,
    GenerationCaseInput,
    HumanReviewedRelevanceEvaluator,
    evaluate_generation,
)
from repoguard.llm import LLMService
from repoguard.repository import load_index
from repoguard.schemas import RLAction
from repoguard.verification import Claim, ClaimType

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "1" * 40


@pytest.fixture
def index():
    return load_index(ROOT / "tests/fixtures/indexes/indexer_repo")


def _case(
    case_id: str = "c1",
    answerable: bool = True,
    expected_facts: list[Claim] | None = None,
) -> BenchmarkCase:
    default_facts = [
        Claim(
            type=ClaimType.FUNCTION_EXISTS,
            symbol="pkg.config.load_config",
            file="pkg/config.py",
        )
    ]
    return BenchmarkCase(
        benchmark_version="1.0",
        case_id=case_id,
        repository_id="indexer-repo",
        repository_url="https://github.com/example/indexer-repo",
        commit=COMMIT,
        licence="MIT",
        split="train",
        question_type="definition" if answerable else "near_miss",
        question="Where is `pkg.config.load_config` defined?",
        answerable=answerable,
        expected_facts=default_facts if expected_facts is None else expected_facts,
        evidence=[
            SourceReference(
                file="pkg/config.py",
                start_line=1,
                end_line=10,
                symbol="pkg.config.load_config",
            )
        ],
        reference_answer="`pkg.config.load_config` is defined in `pkg/config.py`.",
    )


# ---------------------------------------------------------------------------
# Metric 1: Faithfulness tests
# ---------------------------------------------------------------------------


def test_faithfulness_all_claim_outcomes_and_edge_cases(index) -> None:
    indexes = {"indexer_repo": index}
    cases = [
        # 1. Fully verified (1.0)
        GenerationCaseInput(
            case_id="verified",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="The function `load_config` is defined in `pkg/config.py`.",
            abstained=False,
            answerable=True,
        ),
        # 2. All refuted (0.0)
        GenerationCaseInput(
            case_id="refuted",
            repository_id="indexer_repo",
            question="Where is ghost?",
            answer="The function `ghost_func` is defined in `pkg/config.py`.",
            abstained=False,
            answerable=False,
        ),
        # 3. Unverifiable README / unindexed file claim (0.0, NEVER treated as verified)
        GenerationCaseInput(
            case_id="unverifiable",
            repository_id="indexer_repo",
            question="Is README present?",
            answer="File `README.md` exists.",
            abstained=False,
            answerable=True,
        ),
        # 4. Mixed verified + refuted + unverifiable (1/3)
        GenerationCaseInput(
            case_id="mixed",
            repository_id="indexer_repo",
            question="Tell me about load_config and README.",
            answer=(
                "The function `load_config` is defined in `pkg/config.py`. "
                "The function `ghost_func` is defined in `pkg/config.py`. "
                "File `README.md` exists."
            ),
            abstained=False,
            answerable=True,
        ),
        # 5. Non-empty answer yielding 0 structural claims (extraction failure -> N/A, never 1.0)
        GenerationCaseInput(
            case_id="zero-claims",
            repository_id="indexer_repo",
            question="Explain load_config.",
            answer="It reads settings from disk and parses defaults gracefully.",
            abstained=False,
            answerable=True,
        ),
        # 6. Empty answer -> zero claims failure -> N/A, never 1.0
        GenerationCaseInput(
            case_id="empty",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="   ",
            abstained=False,
            answerable=True,
        ),
    ]
    rep = evaluate_generation(cases, indexes)
    details = rep["faithfulness_details"]
    by_id = {row["case_id"]: row["faithfulness"] for row in rep["cases"]}

    assert by_id["verified"]["score"] == pytest.approx(1.0)
    assert by_id["refuted"]["score"] == pytest.approx(0.0)
    assert by_id["unverifiable"]["score"] == pytest.approx(0.0)
    assert by_id["unverifiable"]["unindexed_doc_claims"] == 1
    assert by_id["mixed"]["score"] == pytest.approx(1.0 / 3.0)
    assert by_id["mixed"]["status"] == "partially_verified"
    assert by_id["zero-claims"]["score"] is None
    assert by_id["zero-claims"]["reason"] == "zero_extracted_claims"
    assert by_id["empty"]["score"] is None
    assert by_id["empty"]["reason"] == "empty_answer"

    # Macro faithfulness across the 4 answers with claims: (1 + 0 + 0 + 1/3) / 4 = 1/3
    assert rep["faithfulness"] == pytest.approx((1.0 + 0.0 + 0.0 + (1.0 / 3.0)) / 4.0)
    assert details["micro_faithfulness"] == pytest.approx(2.0 / 6.0)
    assert details["total_generated_answers"] == 6
    assert details["answers_with_extracted_claims"] == 4
    assert details["answers_with_zero_claims"] == 2
    assert details["claim_extraction_failures"] == 2
    assert rep["claim_extraction_coverage"] == pytest.approx(4.0 / 6.0)
    assert details["total_claims_evaluated"] == 6
    assert details["verified_claims"] == 2
    assert details["refuted_claims"] == 2
    assert details["unverifiable_claims"] == 2
    assert details["unindexed_or_doc_claims"] == 2


def test_faithfulness_all_zero_claims_returns_none_never_100_percent(index) -> None:
    rep = evaluate_generation(
        [
            GenerationCaseInput(
                case_id="c1",
                repository_id="indexer_repo",
                question="What does it do?",
                answer="No structural claims are expressed here.",
                abstained=False,
                answerable=True,
                has_evidence=False,
            )
        ],
        {"indexer_repo": index},
    )
    assert rep["faithfulness"] is None
    assert rep["evaluation_status"]["faithfulness"] == "not_measured"
    assert rep["faithfulness_details"]["unevaluable_reasons"] == {"zero_extracted_claims": 1}
    assert rep["faithfulness_details"]["answers_with_missing_evidence"] == 1


# ---------------------------------------------------------------------------
# Metric 2: Answer Relevance tests
# ---------------------------------------------------------------------------


def test_answer_relevance_rubric_aggregation_abstention_and_missing(index) -> None:
    assert len(ANSWER_RELEVANCE_RUBRIC) == 5
    cases = [
        GenerationCaseInput(
            case_id="rel-direct",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="The function `load_config` is defined in `pkg/config.py`.",
            abstained=False,
            answerable=True,
        ),
        GenerationCaseInput(
            case_id="rel-partial",
            repository_id="indexer_repo",
            question="Where is load_config and what args?",
            answer="File `pkg/config.py` exists.",
            abstained=False,
            answerable=True,
        ),
        GenerationCaseInput(
            case_id="rel-irrelevant",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="File `pkg/app.py` exists.",
            abstained=False,
            answerable=True,
        ),
        GenerationCaseInput(
            case_id="rel-missing",
            repository_id="indexer_repo",
            question="Where is main?",
            answer="The function `main` is defined in `pkg/app.py`.",
            abstained=False,
            answerable=True,
        ),
        GenerationCaseInput(
            case_id="rel-abstained",
            repository_id="indexer_repo",
            question="Where is fake?",
            answer="",
            abstained=True,
            answerable=False,
        ),
    ]
    evaluator = HumanReviewedRelevanceEvaluator(
        reviews=[
            AnswerRelevanceReview(case_id="rel-direct", score=4, rationale="Complete."),
            AnswerRelevanceReview(case_id="rel-partial", score=2, rationale="Partial."),
            AnswerRelevanceReview(case_id="rel-irrelevant", score=0, rationale="Wrong target."),
            # Even if someone annotated an abstention, evaluator ignores abstained answers
            AnswerRelevanceReview(case_id="rel-abstained", score=4, rationale="Ignored."),
        ]
    )
    rep = evaluate_generation(cases, {"indexer_repo": index}, relevance_evaluator=evaluator)
    rel = rep["answer_relevance_details"]

    assert rep["answer_relevance"] == pytest.approx(2.0)  # (4 + 2 + 0) / 3
    assert rel["score_distribution"] == {"0": 1, "1": 0, "2": 1, "3": 0, "4": 1}
    assert rel["evaluated_answers"] == 3
    assert rel["unanswered_or_abstained_cases"] == 1
    assert rel["missing_relevance_reviews"] == 1
    assert rel["evaluation_method"] == "human_reviewed"
    assert rel["rubric_version"] == ANSWER_RELEVANCE_RUBRIC_VERSION

    # Without evaluator -> explicitly not_measured (None)
    rep_none = evaluate_generation(cases, {"indexer_repo": index})
    assert rep_none["answer_relevance"] is None
    assert rep_none["evaluation_status"]["answer_relevance"] == "not_measured"


# ---------------------------------------------------------------------------
# Metric 3: Answer Correctness tests
# ---------------------------------------------------------------------------


def test_answer_correctness_matching_partial_empty_contradictory_and_abstain(index) -> None:
    f1 = Claim(type=ClaimType.FUNCTION_EXISTS, symbol="pkg.config.load_config", file="pkg/config.py")
    f2 = Claim(type=ClaimType.CLASS_EXISTS, symbol="pkg.app.BaseService", file="pkg/app.py")

    cases = [
        # 1. Full match with different wording phrasing -> 1.0
        GenerationCaseInput(
            case_id="full",
            repository_id="indexer_repo",
            question="Where are load_config and BaseService?",
            answer=(
                "`pkg.config.load_config` function is declared in `pkg/config.py`. "
                "`pkg.app.BaseService` class is declared in `pkg/app.py`."
            ),
            abstained=False,
            answerable=True,
            expected_facts=[f1, f2],
        ),
        # 2. Partial match (1 of 2) -> 0.5
        GenerationCaseInput(
            case_id="partial",
            repository_id="indexer_repo",
            question="Where are load_config and BaseService?",
            answer="The function `pkg.config.load_config` is defined in `pkg/config.py`.",
            abstained=False,
            answerable=True,
            expected_facts=[f1, f2],
        ),
        # 3. No expected facts matched (verified side claim) -> 0.0
        GenerationCaseInput(
            case_id="wrong-fact",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
            abstained=False,
            answerable=True,
            expected_facts=[f1],
        ),
        # 4. Contradictory/refuted claim alongside a matched fact -> classified incorrect (not fully_correct)
        GenerationCaseInput(
            case_id="contradictory",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer=(
                "The function `pkg.config.load_config` is defined in `pkg/config.py`. "
                "The function `fake_fn` is defined in `pkg/config.py`."
            ),
            abstained=False,
            answerable=True,
            expected_facts=[f1],
        ),
        # 5. Empty generated answer -> 0.0
        GenerationCaseInput(
            case_id="empty-ans",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="",
            abstained=False,
            answerable=True,
            expected_facts=[f1],
        ),
        # 6. Answerable with empty expected_facts -> excluded from ratio
        GenerationCaseInput(
            case_id="no-gold",
            repository_id="indexer_repo",
            question="Something unannotated?",
            answer="The class `pkg.app.BaseService` is defined in `pkg/app.py`.",
            abstained=False,
            answerable=True,
            expected_facts=[],
        ),
        # 7. Abstention -> not treated as incorrect generated answer
        GenerationCaseInput(
            case_id="abstain-case",
            repository_id="indexer_repo",
            question="Where is load_config?",
            answer="",
            abstained=True,
            answerable=True,
            expected_facts=[f1],
        ),
        # 8. Unanswerable trap -> excluded from correctness ratio
        GenerationCaseInput(
            case_id="trap-case",
            repository_id="indexer_repo",
            question="Where is FakeService?",
            answer="The class `FakeService` is defined in `pkg/app.py`.",
            abstained=False,
            answerable=False,
            expected_facts=[],
        ),
    ]
    rep = evaluate_generation(cases, {"indexer_repo": index})
    corr = rep["answer_correctness_details"]
    by_id = {row["case_id"]: row["correctness"] for row in rep["cases"]}

    assert by_id["full"]["score"] == pytest.approx(1.0)
    assert by_id["full"]["classification"] == "fully_correct"
    assert by_id["partial"]["score"] == pytest.approx(0.5)
    assert by_id["partial"]["classification"] == "partially_correct"
    assert by_id["partial"]["missing_facts"] == 1
    assert by_id["wrong-fact"]["score"] == pytest.approx(0.0)
    assert by_id["wrong-fact"]["classification"] == "incorrect"
    assert by_id["contradictory"]["contradictory"] is True
    assert by_id["contradictory"]["classification"] == "incorrect"
    assert by_id["empty-ans"]["score"] == pytest.approx(0.0)
    assert by_id["no-gold"]["score"] is None
    assert by_id["abstain-case"]["classification"] == "abstained"
    assert by_id["trap-case"]["classification"] == "unanswerable"

    # Macro mean over 5 evaluable answerable generated answers: (1.0 + 0.5 + 0.0 + 1.0 + 0.0) / 5 = 0.5
    assert rep["answer_correctness"] == pytest.approx(0.5)
    assert corr["averaging"] == "macro"
    # Micro: matched (2 + 1 + 0 + 1 + 0 = 4) / expected (2 + 2 + 1 + 1 + 1 = 7)
    assert corr["micro_answer_correctness"] == pytest.approx(4.0 / 7.0)
    assert corr["fully_correct_answers"] == 1
    assert corr["partially_correct_answers"] == 1
    assert corr["incorrect_answers"] == 3
    assert corr["empty_expected_facts_answers"] == 1
    assert corr["answered_unanswerable_answers"] == 1
    assert rep["abstained_answers"] == 1
    assert rep["unanswerable_answers"] == 1


# ---------------------------------------------------------------------------
# Integration Tests: benchmark_scoring + evaluate_rl + reward invariance
# ---------------------------------------------------------------------------


def test_benchmark_scoring_and_summarize_include_all_required_keys(index) -> None:
    c1 = _case("c1", answerable=True)
    c2 = _case("c2", answerable=False, expected_facts=[])
    preds = [
        Prediction(
            system="sys",
            case_id="c1",
            commit=COMMIT,
            generation=GenerationSettings(
                mode="mock",
                model="test-model",
                max_new_tokens=128,
                temperature=0.0,
                top_p=0.95,
                repetition_penalty=1.0,
            ),
            answer="The function `pkg.config.load_config` is defined in `pkg/config.py`.",
            abstained=False,
        ),
        Prediction(
            system="sys",
            case_id="c2",
            commit=COMMIT,
            generation=GenerationSettings(
                mode="mock",
                model="test-model",
                max_new_tokens=128,
                temperature=0.0,
                top_p=0.95,
                repetition_penalty=1.0,
            ),
            answer="ABSTAIN",
            abstained=True,
        ),
    ]
    rows = evaluate_predictions(
        [c1, c2],
        preds,
        {"indexer-repo": index},
        relevance_reviews=[AnswerRelevanceReview(system="sys", case_id="c1", score=4)],
    )
    summary = summarize(rows)
    for required_key in (
        "faithfulness",
        "answer_relevance",
        "answer_correctness",
        "claim_extraction_coverage",
        "total_answers",
        "evaluated_answers",
        "abstained_answers",
        "unanswerable_answers",
    ):
        assert required_key in summary
    assert summary["faithfulness"] == pytest.approx(1.0)
    assert summary["answer_relevance"] == pytest.approx(4.0)
    assert summary["answer_correctness"] == pytest.approx(1.0)


def test_evaluate_rl_cli_outputs_metrics_without_touching_reward_or_repo_files(
    ci_benchmark_workspace, tmp_path: Path
) -> None:
    cases, indexes, bench_path, indexes_dir = ci_benchmark_workspace

    # Save tiny untrained DQN policy into tmp_path (never modifies repo checkpoints)
    ckpt = tmp_path / "dqn_tmp.pt"
    DQNAgent(state_dim=18, action_dim=6).save(ckpt, metadata={"algo": "dqn", "episode": 1})

    # Verify reward invariance explicitly on RepoGuardEnv
    env = RepoGuardEnv(cases, indexes, llm_service=LLMService(mock_mode=True), c_token=0.2, c_step=0.01)
    trap_idx = next(i for i, c in enumerate(cases) if not c.answerable)
    env.reset(case_index=trap_idx, risk_lambda=2.0)
    _, r_abs, done_abs, _, info_abs = env.step(RLAction.ABSTAIN)
    assert done_abs is True and r_abs == 0.0 and info_abs["final_outcome_reward"] == 0.0

    # Run scripts/evaluate_rl.py --mock writing purely into tmp_path
    out_csv = tmp_path / "eval_out.csv"
    out_json = tmp_path / "eval_out.json"
    cache_db = tmp_path / "cache.db"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_rl.py"),
            "--policy",
            str(ckpt),
            "--benchmark",
            str(bench_path),
            "--indexes",
            str(indexes_dir),
            "--split",
            "validation",
            "--output-csv",
            str(out_csv),
            "--output-json",
            str(out_json),
            "--cache-db",
            str(cache_db),
            "--mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_csv.is_file() and out_json.is_file(), proc.stderr
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "results_by_lambda" in payload and len(payload["results_by_lambda"]) == 6
    first = payload["results_by_lambda"][0]["generation_metrics"]
    for key in (
        "faithfulness",
        "answer_relevance",
        "answer_correctness",
        "claim_extraction_coverage",
        "total_answers",
        "evaluated_answers",
        "abstained_answers",
        "unanswerable_answers",
    ):
        assert key in first
    # Reproducibility: evaluation report records benchmark metadata and code version
    assert payload["metadata"]["dataset_name"] == bench_path.name
    assert payload["metadata"]["metric_implementation_version"] == "1.0.0"

    # Benchmark files on disk remain untouched (CI fixture always present; DVC benchmark when checked out)
    assert len(load_benchmark(ROOT / "tests/fixtures/benchmark_ci_fixture.jsonl")) == 6
    dvc_benchmark = ROOT / "data/questions/phase2_benchmark_v1.jsonl"
    if dvc_benchmark.is_file():
        assert len(load_benchmark(dvc_benchmark)) == 60


def test_evaluate_phase2_cli_supports_relevance_reviews_and_reproducibility_metadata(
    ci_benchmark_workspace, tmp_path: Path
) -> None:
    cases, indexes, bench_path, indexes_dir = ci_benchmark_workspace
    val_cases = [c for c in cases if c.split == "validation"]
    preds_path = tmp_path / "preds.jsonl"
    reviews_path = tmp_path / "rel_reviews.jsonl"
    out_dir = tmp_path / "out"

    preds = [
        Prediction(
            system="sys-a",
            case_id=c.case_id,
            commit=c.commit,
            generation=GenerationSettings(
                mode="mock",
                model="test-model",
                max_new_tokens=128,
                temperature=0.0,
                top_p=0.95,
                repetition_penalty=1.0,
            ),
            answer="Function `pkg.app.BaseService.start` calls `pkg.app.BaseService.ready`."
            if c.answerable
            else "ABSTAIN",
            abstained=not c.answerable,
        )
        for c in val_cases
    ]
    preds_path.write_text("".join(p.model_dump_json() + "\n" for p in preds), encoding="utf-8")

    rel_reviews = [
        AnswerRelevanceReview(system="sys-a", case_id=c.case_id, score=4, rationale="Direct hit")
        for c in val_cases
        if c.answerable
    ]
    reviews_path.write_text(
        "".join(r.model_dump_json() + "\n" for r in rel_reviews), encoding="utf-8"
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate_phase2.py"),
            "--benchmark",
            str(bench_path),
            "--indexes",
            str(indexes_dir),
            "--split",
            "validation",
            "--predictions",
            str(preds_path),
            "--relevance-reviews",
            str(reviews_path),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary_file = out_dir / "comparison_summary.json"
    assert summary_file.is_file(), proc.stderr
    report = json.loads(summary_file.read_text(encoding="utf-8"))
    assert report["metric_implementation_version"] == "1.0.0"
    assert report["relevance_rubric_version"] == ANSWER_RELEVANCE_RUBRIC_VERSION
    sys_summary = report["systems"]["sys-a"]
    assert sys_summary["faithfulness"] == pytest.approx(1.0)
    assert sys_summary["answer_relevance"] == pytest.approx(4.0)
    assert sys_summary["answer_correctness"] == pytest.approx(1.0)
    assert len(indexes) == 3
    _ = torch.__version__
