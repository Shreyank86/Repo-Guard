"""Scalable multi-repo bug harvester for Step 4 (~180-240+ deterministic bugs).

Respects the project-level split defined in ``repoguard_v2/configs/repos.yaml``.
On Colab/Linux, pass ``--fetch-missing`` to clone any pinned repo not yet present
at its exact commit SHA.

Usage:
    python repoguard_v2/scripts/harvest_bugfix_dataset.py --per-repo 35 --fetch-missing
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from repoguard_v2.bugfix.io import save_cases
from repoguard_v2.bugfix.mutate import harvest_bugs_from_repo
from repoguard_v2.bugfix.types import BugCase

ROOT = Path(__file__).resolve().parents[2]
REPOS_YAML = Path(__file__).resolve().parents[1] / "configs" / "repos.yaml"
DEFAULT_REPOS_DIR = ROOT / "data" / "repos"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3"

# Fast, reliable test/source filters per pinned repo (fallback: auto-discover).
REPO_RECIPES: dict[str, dict[str, Any]] = {
    "python-dotenv": {
        "targets": ["tests/test_parser.py", "tests/test_variables.py"],
        "sources": ["src/dotenv/parser.py", "src/dotenv/variables.py"],
        "timeout_s": 8.0,
    },
    "requests": {
        "targets": ["tests/test_utils.py"],
        "sources": ["src/requests/utils.py"],
        "timeout_s": 8.0,
    },
    "python-tabulate": {
        "targets": ["test/test_textwrapper.py", "test/test_regression.py", "test/test_api.py"],
        "sources": ["tabulate/__init__.py"],
        "timeout_s": 10.0,
    },
    "schedule": {
        "targets": ["test_schedule.py"],
        "sources": ["schedule/__init__.py"],
        "timeout_s": 10.0,
        "posix_only": True,  # test_schedule.py calls time.tzset()
    },
    "cachetools": {
        "targets": ["tests/test_lru.py", "tests/test_lfu.py", "tests/test_fifo.py", "tests/test_rr.py"],
        "sources": ["src/cachetools/__init__.py"],
        "timeout_s": 10.0,
    },
    "toolz": {
        "targets": ["toolz/tests/test_itertoolz.py", "toolz/tests/test_dicttoolz.py"],
        "sources": ["toolz/itertoolz.py", "toolz/dicttoolz.py"],
        "timeout_s": 10.0,
    },
    "humanize": {
        "targets": ["tests/test_number.py", "tests/test_filesize.py"],
        "sources": ["src/humanize/number.py", "src/humanize/filesize.py"],
        "timeout_s": 10.0,
    },
    "python-slugify": {
        "targets": ["test.py"],
        "sources": ["slugify/slugify.py"],
        "timeout_s": 10.0,
    },
    "itsdangerous": {
        "targets": ["tests/test_itsdangerous"],
        "sources": ["src/itsdangerous/signer.py", "src/itsdangerous/serializer.py", "src/itsdangerous/url_safe.py", "src/itsdangerous/timed.py"],
        "timeout_s": 10.0,
    },
    "tomli": {
        "targets": ["tests/test_misc.py"],
        "sources": ["src/tomli/_parser.py"],
        "timeout_s": 10.0,
    },
}


def fetch_pinned_repo(entry: dict[str, Any], repos_dir: Path) -> bool:
    dest = repos_dir / entry["name"]
    if dest.is_dir():
        return True
    repos_dir.mkdir(parents=True, exist_ok=True)
    print(f"[clone] {entry['name']} @ {entry['commit'][:10]} ...", flush=True)
    try:
        subprocess.run(["git", "clone", "--no-checkout", entry["url"], str(dest)], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", entry["commit"]], check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"  [clone failed] {entry['name']}: {exc}", flush=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--per-repo", type=int, default=35)
    ap.add_argument("--max-candidates", type=int, default=140)
    ap.add_argument("--fetch-missing", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of repo names")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = yaml.safe_load(REPOS_YAML.read_text(encoding="utf-8"))
    entries = data["repositories"]
    if args.only:
        allow = set(args.only)
        entries = [e for e in entries if e["name"] in allow]

    t0 = time.perf_counter()
    all_cases: list[BugCase] = []
    repo_stats: dict[str, Any] = {}

    for entry in entries:
        name = entry["name"]
        split = entry["split"]
        recipe = REPO_RECIPES.get(name)
        if not recipe:
            print(f"[skip] {name}: no recipe configured", flush=True)
            continue
        if recipe.get("posix_only") and os.name == "nt":
            print(f"[skip] {name}: unix-only test suite (time.tzset) on Windows", flush=True)
            continue
        repo_dir = args.repos_dir / name
        if not repo_dir.is_dir():
            if args.fetch_missing:
                if not fetch_pinned_repo(entry, args.repos_dir):
                    continue
            else:
                print(f"[skip] {name}: not present in {args.repos_dir}", flush=True)
                continue

        targets = [t for t in recipe["targets"] if (repo_dir / t).exists()]
        sources = [s for s in recipe["sources"] if (repo_dir / s).exists()]
        if not targets or not sources:
            print(f"[skip] {name}: missing target/source path in checkout", flush=True)
            continue

        print(f"[harvest] {name} (split={split}, max={args.per_repo}) ...", flush=True)
        found = harvest_bugs_from_repo(
            repo_name=name,
            repo_dir=repo_dir,
            split=split,
            test_targets=targets,
            max_bugs=args.per_repo,
            timeout_s=float(recipe["timeout_s"]),
            seed=args.seed,
            prefer_multi_test=True,
            max_candidates_tried=args.max_candidates,
            source_files_filter=sources,
            verbose=True,
        )
        multi = sum(1 for c in found if c.hidden_tests)
        print(f"  -> {len(found)} deterministic bugs ({multi} multi-test with hidden tests)", flush=True)
        repo_stats[name] = {
            "split": split,
            "commit": entry["commit"],
            "n_bugs": len(found),
            "n_multi_test": multi,
        }
        all_cases.extend(found)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.out_dir / "cases.jsonl"
    save_cases(all_cases, cases_path)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "total_cases": len(all_cases),
        "total_multi_test": sum(1 for c in all_cases if c.hidden_tests),
        "by_split": dict(collections.Counter(c.split for c in all_cases)),
        "by_repo": dict(collections.Counter(c.repo for c in all_cases)),
        "by_mutation_type": dict(collections.Counter(c.mutation_type for c in all_cases)),
        "by_report_style": dict(collections.Counter(c.report_style for c in all_cases)),
        "repos": repo_stats,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[done] saved {len(all_cases)} cases -> {cases_path} ({manifest['elapsed_s']}s)", flush=True)
    print(json.dumps({k: manifest[k] for k in ("total_cases", "total_multi_test", "by_split", "by_repo")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
