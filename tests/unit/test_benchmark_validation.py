"""Deterministic CI unit tests for Benchmark JSONL schema & split leakage rules."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from repoguard.evaluation.benchmark import (
    BenchmarkCase,
    load_benchmark,
    validate_indexes,
)

CI_BENCHMARK = Path(__file__).resolve().parents[1] / "fixtures" / "benchmark_ci_fixture.jsonl"


def _write(path: Path, cases: list[BenchmarkCase]) -> None:
    path.write_text("".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8")


def test_ci_benchmark_schema_and_split_isolation() -> None:
    cases = load_benchmark(CI_BENCHMARK)
    assert len(cases) == 6
    assert Counter(case.split for case in cases) == {"train": 2, "validation": 2, "test": 2}
    assert {c.repository_id for c in cases if c.split == "train"} == {"ci-train-repo"}
    assert {c.repository_id for c in cases if c.split == "validation"} == {"ci-val-repo"}
    assert {c.repository_id for c in cases if c.split == "test"} == {"ci-test-repo"}


def test_ci_benchmark_validates_against_fixture_indexes(ci_benchmark_workspace) -> None:
    cases, _, _, indexes_dir = ci_benchmark_workspace
    loaded = validate_indexes(cases, indexes_dir)
    assert set(loaded.keys()) == {"ci-train-repo", "ci-val-repo", "ci-test-repo"}


def test_rejects_repository_split_leakage(tmp_path: Path) -> None:
    cases = load_benchmark(CI_BENCHMARK)
    cases[0] = cases[0].model_copy(update={"split": "test"})
    path = tmp_path / "leaked_split.jsonl"
    _write(path, cases)

    with pytest.raises(ValueError, match="different snapshots or splits"):
        load_benchmark(path)


def test_rejects_duplicate_case_ids_and_questions(tmp_path: Path) -> None:
    cases = load_benchmark(CI_BENCHMARK)
    dup_q = list(cases)
    dup_q[1] = dup_q[1].model_copy(update={"question": f"  {dup_q[0].question.upper()}  "})
    q_path = tmp_path / "dup_questions.jsonl"
    _write(q_path, dup_q)
    with pytest.raises(ValueError, match="Duplicate benchmark question"):
        load_benchmark(q_path)

    dup_id = list(cases)
    dup_id[1] = dup_id[1].model_copy(update={"case_id": dup_id[0].case_id})
    id_path = tmp_path / "dup_ids.jsonl"
    _write(id_path, dup_id)
    with pytest.raises(ValueError, match="Duplicate benchmark case ID"):
        load_benchmark(id_path)


def test_rejects_commit_reuse_across_repositories(tmp_path: Path) -> None:
    cases = load_benchmark(CI_BENCHMARK)
    reused = [
        c.model_copy(update={"commit": cases[0].commit}) if c.repository_id == "ci-val-repo" else c
        for c in cases
    ]
    path = tmp_path / "reused_commit.jsonl"
    _write(path, reused)
    with pytest.raises(ValueError, match="appears under multiple repository IDs"):
        load_benchmark(path)


def test_rejects_answerable_case_without_facts_or_trap_with_facts() -> None:
    cases = load_benchmark(CI_BENCHMARK)
    with pytest.raises(ValueError, match="require facts and source evidence"):
        BenchmarkCase.model_validate(
            {**cases[0].model_dump(mode="json"), "expected_facts": []}
        )
    with pytest.raises(ValueError, match="cannot require affirmative facts"):
        BenchmarkCase.model_validate(
            {
                **cases[1].model_dump(mode="json"),
                "expected_facts": [cases[0].expected_facts[0].model_dump(mode="json")],
            }
        )
