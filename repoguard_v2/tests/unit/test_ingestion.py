from pathlib import Path

from repoguard_v2.config import load_config
from repoguard_v2.ingestion.python_parser import module_name, parse_python, resolve_relative
from repoguard_v2.ingestion.repo_loader import scan_repository

SAMPLE = '''
import os
from .helpers import util as u
from collections.abc import Hashable

class Scheduler:
    """Runs jobs."""
    def run_pending(self, now=None, *args, **kw):
        self._run_job(now)
        u()

    def _run_job(self, job):
        return job

default_scheduler = Scheduler()

def run_pending():
    default_scheduler.run_pending()

@decorator
async def fetch(url, *, timeout: float = 1.0):
    return os.path.join(url)
'''


def test_module_names():
    assert module_name("src/pkg/mod.py") == "pkg.mod"
    assert module_name("pkg/__init__.py") == "pkg"
    assert module_name("setup.py") == "setup"
    assert resolve_relative("helpers", 1, "pkg.mod", False) == "pkg.helpers"
    assert resolve_relative(None, 1, "pkg", True) == "pkg"
    assert resolve_relative("x", 2, "pkg.sub.mod", False) == "pkg.x"


def test_parse_symbols_params_and_lines():
    p = parse_python("pkg/mod.py", SAMPLE)
    assert p.error is None
    by_q = {s.qualname: s for s in p.symbols}
    assert by_q["pkg.mod.Scheduler"].kind == "class"
    assert by_q["pkg.mod.Scheduler"].doc == "Runs jobs."
    m = by_q["pkg.mod.Scheduler.run_pending"]
    assert m.kind == "method" and m.params == ["self", "now", "args", "kw"]
    assert m.parent == "pkg.mod.Scheduler"
    f = by_q["pkg.mod.fetch"]
    assert f.params == ["url", "timeout"] and f.decorators == ["decorator"]
    assert f.start_line < f.end_line  # decorator line included


def test_imports_and_call_resolution():
    p = parse_python("pkg/mod.py", SAMPLE)
    imports = {(i.module, i.name) for i in p.imports}
    assert ("collections.abc", "Hashable") in imports and ("pkg.helpers", "util") in imports
    calls = {(c.caller, c.callee) for c in p.calls}
    assert ("pkg.mod.Scheduler.run_pending", "pkg.mod.Scheduler._run_job") in calls
    assert ("pkg.mod.Scheduler.run_pending", "pkg.helpers.util") in calls
    # module-level instance: default_scheduler.run_pending() -> Scheduler.run_pending
    assert ("pkg.mod.run_pending", "pkg.mod.Scheduler.run_pending") in calls


def test_syntax_error_is_reported_not_raised():
    p = parse_python("bad.py", "def (:\n")
    assert p.error and not p.symbols


def test_scan_records_skipped_files(tmp_path: Path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("# hi\n")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\x00\x00")
    (tmp_path / "main.js").write_text("let a;\n")
    (tmp_path / "blob.py").write_bytes(b"\x00\x01binary")
    (tmp_path / "__pycache__").mkdir()
    snap = scan_repository(tmp_path, "t", load_config())
    kept = {f.path: f.language for f in snap.files}
    assert kept == {"pkg/a.py": "python", "README.md": "markdown"}
    reasons = {s["path"]: s["reason"] for s in snap.skipped}
    assert reasons["logo.png"] == "excluded_glob"
    assert reasons["main.js"].startswith("unsupported_language")
    assert reasons["blob.py"] == "binary"
    assert reasons["__pycache__/"] == "excluded_dir"
