"""Shared fixture: a tiny repository written to a temp dir and indexed (no network)."""

from pathlib import Path

import pytest

from repoguard_v2.config import load_config
from repoguard_v2.indexing.index_store import build_index

FILES = {
    "src/minipkg/__init__.py": "from .core import Scheduler, every\nfrom .util import slugify\n",
    "src/minipkg/core.py": '''"""Core scheduling."""
import datetime
from collections.abc import Hashable

from .util import slugify


class Scheduler:
    """Holds jobs and runs them."""

    def __init__(self):
        self.jobs = []

    def every(self, interval=1):
        """Create a job."""
        return Job(interval, self)

    def run_pending(self):
        for job in self.jobs:
            self._run_job(job)

    def _run_job(self, job):
        job.run()


class Job:
    def __init__(self, interval, scheduler=None):
        self.interval = interval
        self.scheduler = scheduler

    def at(self, time_str, tz=None):
        """Schedule at a time."""
        self.at_time = time_str
        return self

    def run(self):
        return slugify(str(self.interval))


default_scheduler = Scheduler()


def every(interval=1):
    return default_scheduler.every(interval)
''',
    "src/minipkg/util.py": '''import re


def slugify(text, separator="-"):
    """Make a slug."""
    return re.sub(r"\\W+", separator, text).strip(separator).lower()


def parse_duration(value, unit="seconds"):
    return float(value)
''',
    "tests/test_core.py": "from minipkg import every\n\ndef test_every():\n    assert every(2)\n",
    "README.md": "# minipkg\n\nA tiny scheduler used in RepoGuard 2.0 tests.\n",
}


@pytest.fixture(scope="session")
def mini_repo(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("minipkg")
    for rel, text in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def mini_index(mini_repo, cfg):
    return build_index(mini_repo, "minipkg", cfg)
