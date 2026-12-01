from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from repoguard.evaluation.benchmark import BenchmarkCase, load_benchmark
from repoguard.repository.indexer import load_index
from repoguard.schemas import IndexArtifacts

FIXTURES = Path(__file__).parent / "fixtures"
INDEXER_REPO = FIXTURES / "indexer_repo"
FIXTURE_INDEX = FIXTURES / "indexes" / "indexer_repo"
CI_BENCHMARK = FIXTURES / "benchmark_ci_fixture.jsonl"


@pytest.fixture
def fixture_repo() -> Path:
    """Read-only path to the hand-written indexer fixture repository."""
    return INDEXER_REPO


@pytest.fixture
def tmp_repo(tmp_path: Path) -> Path:
    """A writable copy of the fixture repository (for adding broken/excluded files)."""
    dest = tmp_path / "repo"
    shutil.copytree(INDEXER_REPO, dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


@pytest.fixture
def ci_benchmark_workspace(
    tmp_path: Path,
) -> tuple[list[BenchmarkCase], dict[str, IndexArtifacts], Path, Path]:
    """Build an isolated, deterministic 3-split benchmark & hashing index workspace in tmp_path."""
    indexes_dir = tmp_path / "indexes"
    repo_commits = {
        "ci-train-repo": "a" * 40,
        "ci-val-repo": "b" * 40,
        "ci-test-repo": "c" * 40,
    }
    for repo_id, commit in repo_commits.items():
        dst = indexes_dir / repo_id
        shutil.copytree(FIXTURE_INDEX, dst)
        for fname in ("symbols.json", "manifest.json"):
            fpath = dst / fname
            data = json.loads(fpath.read_text(encoding="utf-8"))
            if "repository" in data:
                data["repository"]["repository_id"] = repo_id
                data["repository"]["commit"] = commit
                data["repository"]["licence"] = "MIT"
                data["repository"]["source_url"] = f"https://github.com/example/{repo_id}"
            fpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
        cg_path = dst / "callgraph.json"
        cg = json.loads(cg_path.read_text(encoding="utf-8"))
        cg["repository_id"] = repo_id
        cg_path.write_text(json.dumps(cg, indent=2), encoding="utf-8")

    bench_copy = tmp_path / "benchmark_ci_fixture.jsonl"
    shutil.copy(CI_BENCHMARK, bench_copy)
    cases = load_benchmark(bench_copy)
    indexes = {repo_id: load_index(indexes_dir / repo_id) for repo_id in repo_commits}
    return cases, indexes, bench_copy, indexes_dir
