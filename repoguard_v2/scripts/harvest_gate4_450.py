"""Resumable ~450-case multi-repo bug harvester for Gate 4 evaluation.

Features:
- Reuses all existing unique Gate 3 cases from ``repoguard_v2/data/bugfix_v3/dataset/cases.jsonl``
  so nothing already generated on Colab is re-harvested or wasted.
- Caches each repo individually to ``<out-dir>/per_repo/<repo>.jsonl`` immediately after
  finishing that repo. If Colab disconnects mid-harvest, re-running resumes instantly.
- Leaves ``repoguard_v2/configs/repos.yaml`` and all Gate 3 files untouched.

Usage (Colab / Linux recommended):
    python repoguard_v2/scripts/harvest_gate4_450.py \\
        --out-dir /content/drive/MyDrive/RepoGuard_Gate4_450/dataset \\
        --target-total 450 --per-repo 35 --fetch-missing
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

from repoguard_v2.bugfix.io import load_cases, save_cases
from repoguard_v2.bugfix.mutate import harvest_bugs_from_repo
from repoguard_v2.bugfix.types import BugCase

ROOT = Path(__file__).resolve().parents[2]
REPOS_YAML = Path(__file__).resolve().parents[1] / "configs" / "repos_gate4_450.yaml"
GATE3_CASES = Path(__file__).resolve().parents[1] / "data" / "bugfix_v3" / "dataset" / "cases.jsonl"
DEFAULT_REPOS_DIR = ROOT / "data" / "repos"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "bugfix_gate4_450"

# Fast, reliable test/source recipes per pinned repo (auto-discovery fallback if omitted/missing).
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
        "posix_only": True,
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
        "sources": [
            "src/itsdangerous/signer.py",
            "src/itsdangerous/serializer.py",
            "src/itsdangerous/url_safe.py",
            "src/itsdangerous/timed.py",
        ],
        "timeout_s": 10.0,
    },
    "tomli": {
        "targets": ["tests/test_misc.py"],
        "sources": ["src/tomli/_parser.py"],
        "timeout_s": 10.0,
    },
    # --- 5 brand-new unseen test repos ---
    "validators": {
        "targets": ["tests/test_domain.py", "tests/test_email.py", "tests/test_url.py", "tests/test_ipv4.py"],
        "sources": [
            "src/validators/domain.py",
            "src/validators/email.py",
            "src/validators/url.py",
            "src/validators/ip_address.py",
        ],
        "timeout_s": 10.0,
    },
    "python-semver": {
        "targets": ["tests/test_version.py", "tests/test_compare.py", "tests/test_bump.py"],
        "sources": ["src/semver/version.py"],
        "timeout_s": 10.0,
    },
    "packaging": {
        "targets": ["tests/test_version.py", "tests/test_specifiers.py", "tests/test_utils.py"],
        "sources": [
            "src/packaging/version.py",
            "src/packaging/specifiers.py",
            "src/packaging/utils.py",
        ],
        "timeout_s": 12.0,
    },
    "more-itertools": {
        "targets": ["tests/test_more.py", "tests/test_recipes.py"],
        "sources": ["more_itertools/more.py", "more_itertools/recipes.py"],
        "timeout_s": 12.0,
    },
    "click": {
        "targets": ["tests/test_utils.py", "tests/test_types.py", "tests/test_formatting.py"],
        "sources": ["src/click/utils.py", "src/click/types.py", "src/click/formatting.py"],
        "timeout_s": 12.0,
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


def _discover_targets(repo_dir: Path) -> tuple[list[str], list[str]]:
    tests = [p.relative_to(repo_dir).as_posix() for p in sorted(repo_dir.glob("test*.py"))]
    if not tests and (repo_dir / "tests").is_dir():
        tests = ["tests"]
    src_root = repo_dir / "src" if (repo_dir / "src").is_dir() else repo_dir
    sources = [
        p.relative_to(repo_dir).as_posix()
        for p in sorted(src_root.rglob("*.py"))
        if "test" not in p.parts and not p.name.startswith("test_")
    ][:8]
    return tests, sources


def _dedup_cases(cases: list[BugCase]) -> list[BugCase]:
    seen: set[str] = set()
    out: list[BugCase] = []
    for c in cases:
        if c.case_id not in seen:
            seen.add(c.case_id)
            out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-config", type=Path, default=REPOS_YAML)
    ap.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--reuse-gate3", type=Path, default=GATE3_CASES, help="Existing Gate 3 cases.jsonl to reuse verbatim")
    ap.add_argument("--per-repo", type=int, default=35)
    ap.add_argument("--target-total", type=int, default=450)
    ap.add_argument("--max-candidates", type=int, default=180)
    ap.add_argument("--fetch-missing", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    per_repo_dir = args.out_dir / "per_repo"
    per_repo_dir.mkdir(parents=True, exist_ok=True)

    # Seed per-repo cache with existing Gate 3 cases so they are reused verbatim!
    gate3_by_repo: dict[str, list[BugCase]] = collections.defaultdict(list)
    if args.reuse_gate3 and args.reuse_gate3.is_file():
        for c in _dedup_cases(load_cases(args.reuse_gate3)):
            gate3_by_repo[c.repo].append(c)
        print(f"[reuse] loaded {sum(len(v) for v in gate3_by_repo.values())} unique Gate 3 cases from {args.reuse_gate3}", flush=True)

    entries = yaml.safe_load(args.repos_config.read_text(encoding="utf-8"))["repositories"]
    if args.only:
        allow = set(args.only)
        entries = [e for e in entries if e["name"] in allow]

    all_cases: list[BugCase] = []
    repo_stats: dict[str, Any] = {}

    for entry in entries:
        name = entry["name"]
        split = entry["split"]
        cache_file = per_repo_dir / f"{name}.jsonl"

        # 1. Resume from per-repo cache if already harvested
        if cache_file.is_file():
            cached = _dedup_cases(load_cases(cache_file))
            all_cases.extend(cached)
            repo_stats[name] = {
                "split": split,
                "commit": entry["commit"],
                "n_bugs": len(cached),
                "n_multi_test": sum(1 for c in cached if c.hidden_tests),
                "source": "per_repo_cache",
            }
            print(f"[cache hit] {name}: {len(cached)} cases (total so far: {len(all_cases)})", flush=True)
            continue

        # 2. Seed from existing Gate 3 cases (never re-harvest those 5 repos)
        if name in gate3_by_repo:
            seeded = _dedup_cases(gate3_by_repo[name])
            save_cases(seeded, cache_file)
            all_cases.extend(seeded)
            repo_stats[name] = {
                "split": split,
                "commit": entry["commit"],
                "n_bugs": len(seeded),
                "n_multi_test": sum(1 for c in seeded if c.hidden_tests),
                "source": "reused_gate3",
            }
            print(f"[seeded Gate 3] {name}: {len(seeded)} cases (total so far: {len(all_cases)})", flush=True)
            continue

        if len(all_cases) >= args.target_total:
            print(f"[target reached] {len(all_cases)} >= {args.target_total}; skipping {name}", flush=True)
            continue

        recipe = REPO_RECIPES.get(name, {})
        if recipe.get("posix_only") and os.name == "nt":
            print(f"[skip] {name}: unix-only test suite on Windows", flush=True)
            continue

        repo_dir = args.repos_dir / name
        if not repo_dir.is_dir():
            if args.fetch_missing:
                if not fetch_pinned_repo(entry, args.repos_dir):
                    continue
            else:
                print(f"[skip] {name}: not present in {args.repos_dir}", flush=True)
                continue

        if recipe:
            targets = [t for t in recipe["targets"] if (repo_dir / t).exists()]
            sources = [s for s in recipe["sources"] if (repo_dir / s).exists()]
            timeout_s = float(recipe.get("timeout_s", 12.0))
        else:
            targets, sources = _discover_targets(repo_dir)
            timeout_s = 12.0
        if not targets or not sources:
            targets, sources = _discover_targets(repo_dir)
        if not targets or not sources:
            print(f"[skip] {name}: no usable test/source paths found", flush=True)
            continue

        need = max(1, min(args.per_repo, args.target_total - len(all_cases)))
        print(f"[harvest] {name} (split={split}, max={need}) ...", flush=True)
        try:
            found = harvest_bugs_from_repo(
                repo_name=name,
                repo_dir=repo_dir,
                split=split,
                test_targets=targets,
                max_bugs=need,
                timeout_s=timeout_s,
                seed=args.seed,
                prefer_multi_test=True,
                max_candidates_tried=args.max_candidates,
                source_files_filter=sources,
                verbose=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [harvest error] {name}: {type(exc).__name__}: {exc}", flush=True)
            continue

        found = _dedup_cases(found)
        save_cases(found, cache_file)
        multi = sum(1 for c in found if c.hidden_tests)
        all_cases.extend(found)
        repo_stats[name] = {
            "split": split,
            "commit": entry["commit"],
            "n_bugs": len(found),
            "n_multi_test": multi,
            "source": "harvested",
        }
        print(f"  -> cached {len(found)} bugs ({multi} multi-test) | total={len(all_cases)}", flush=True)

    all_cases = _dedup_cases(all_cases)
    cases_path = args.out_dir / "cases.jsonl"
    save_cases(all_cases, cases_path)
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "target_total": args.target_total,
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
    print(f"\n[done] saved {len(all_cases)} unique cases -> {cases_path} ({manifest['elapsed_s']}s)", flush=True)
    print(json.dumps({k: manifest[k] for k in ("total_cases", "total_multi_test", "by_split", "by_repo")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
