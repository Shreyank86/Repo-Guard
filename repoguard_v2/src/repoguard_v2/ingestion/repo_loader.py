"""Load a Git repository snapshot and list its files with provenance.

Design rules (from the spec):
* repository code is read as text and never imported or executed;
* every excluded file is recorded with a reason, so nothing is skipped silently;
* paths are POSIX and relative to the repository root, so results are portable.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from repoguard_v2.types import SourceFile

LANGUAGE_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".md": "markdown", ".rst": "text", ".txt": "text",
    ".toml": "config", ".cfg": "config", ".ini": "config", ".yaml": "config", ".yml": "config",
    ".js": "javascript", ".ts": "typescript", ".java": "java", ".c": "c", ".h": "c",
    ".cpp": "cpp", ".go": "go", ".rs": "rust", ".rb": "ruby", ".sh": "shell",
}


@dataclass
class RepoSnapshot:
    name: str
    root: Path
    commit: str | None
    files: list[SourceFile] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)  # {"path", "reason"}

    def python_files(self) -> list[SourceFile]:
        return [f for f in self.files if f.language == "python"]


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def fetch_repository(url: str, dest: Path, commit: str | None) -> str:
    """Fetch exactly one commit (shallow) into ``dest``; return the checked-out commit SHA.

    With ``commit=None`` the default branch head is fetched and its SHA returned so the
    caller can pin it.
    """
    if (dest / ".git").exists():
        head = _git(dest, "rev-parse", "HEAD")
        if commit is None or head == commit:
            return head
        raise RuntimeError(f"{dest} is at {head}, expected {commit}; remove it to refetch")
    dest.mkdir(parents=True, exist_ok=True)
    _git(dest, "init", "-q")
    _git(dest, "remote", "add", "origin", url)
    _git(dest, "fetch", "-q", "--depth", "1", "origin", commit or "HEAD")
    _git(dest, "checkout", "-q", "FETCH_HEAD")
    return _git(dest, "rev-parse", "HEAD")


def detect_language(path: str) -> str:
    return LANGUAGE_BY_EXT.get(PurePosixPath(path).suffix.lower(), "unknown")


def _looks_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def scan_repository(root: Path, name: str, cfg: dict[str, Any]) -> RepoSnapshot:
    """Walk ``root`` and return all kept files plus an explicit list of skipped ones."""
    ing = cfg["ingestion"]
    exclude_dirs = set(ing["exclude_dirs"])
    keep_text = set(ing["text_extensions"])
    commit = None
    if (root / ".git").exists():
        try:
            commit = _git(root, "rev-parse", "HEAD")
        except (subprocess.CalledProcessError, FileNotFoundError):
            commit = None
    snap = RepoSnapshot(name=name, root=root, commit=commit)

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        kept_dirs = []
        for d in sorted(dirnames):
            if d in exclude_dirs or d.endswith(".egg-info"):
                snap.skipped.append({"path": (rel_dir / d).as_posix() + "/", "reason": "excluded_dir"})
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs  # prune the walk in place
        for fn in sorted(filenames):
            rel = (rel_dir / fn).as_posix()
            reason = _skip_reason(root / rel, rel, ing, keep_text)
            if reason:
                snap.skipped.append({"path": rel, "reason": reason})
                continue
            data = (root / rel).read_bytes()
            text = data.decode("utf-8", errors="replace")
            snap.files.append(SourceFile(
                path=rel,
                language=detect_language(rel),
                n_lines=text.count("\n") + (0 if text.endswith("\n") or not text else 1),
                sha256=hashlib.sha256(data).hexdigest(),
                size_bytes=len(data),
            ))
    return snap


def _skip_reason(abs_path: Path, rel: str, ing: dict[str, Any], keep_text: set[str]) -> str | None:
    if any(fnmatch.fnmatch(PurePosixPath(rel).name, g) for g in ing["exclude_globs"]):
        return "excluded_glob"
    lang = detect_language(rel)
    suffix = PurePosixPath(rel).suffix.lower()
    if lang != "python" and suffix not in keep_text:
        return f"unsupported_language:{lang}"
    try:
        size = abs_path.stat().st_size
    except OSError as exc:
        return f"unreadable:{exc.__class__.__name__}"
    if size > ing["max_file_bytes"]:
        return "too_large"
    with abs_path.open("rb") as fh:
        if _looks_binary(fh.read(8192)):
            return "binary"
    return None
