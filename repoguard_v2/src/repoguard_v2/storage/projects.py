"""Project upload, validation, safe extraction, Python indexing, and read-only browsing."""

from __future__ import annotations

import io
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath
from typing import Any
from uuid import uuid4

from repoguard_v2.indexing.index_store import RepoIndex, build_index
from repoguard_v2.storage.db import RepoGuardDB

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    "node_modules",
    "dist",
    "build",
    "vendor",
}
ALLOWED_EXTS = {
    ".py",
    ".pyi",
    ".md",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".cfg",
    ".ini",
}
MAX_ZIP_BYTES = 10 * 1024 * 1024
MAX_SOURCE_BYTES = 5 * 1024 * 1024
MAX_FILE_BYTES = 256 * 1024
MAX_ENTRIES = 3000


class ProjectUploadError(ValueError):
    """Raised when an uploaded project fails validation or size limits."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _validate_rel_parts(raw_path: str) -> list[str]:
    norm = raw_path.replace("\\", "/").strip("/")
    if not norm:
        raise ProjectUploadError("Empty file path.")
    if norm.startswith("/") or re.match(r"^[a-zA-Z]:", norm):
        raise ProjectUploadError(f"Absolute path rejected: {raw_path}")
    parts = norm.split("/")
    for p in parts:
        if (
            p in ("", ".", "..")
            or p.endswith((" ", "."))
            or PureWindowsPath(p).is_reserved()
            or re.search(r'[\\:<>"|?*\x00-\x1f]', p)
        ):
            raise ProjectUploadError(f"Unsafe or invalid path segment: {raw_path}")
    return parts


def _should_skip(parts: list[str]) -> bool:
    return any(p in SKIP_DIRS or (p.startswith(".") and p not in (".",)) for p in parts[:-1]) or (
        parts[-1] in SKIP_DIRS
    )


def _is_binary(content: bytes) -> bool:
    return b"\x00" in content[:4096]


def _detect_has_tests(files: list[str]) -> bool:
    for rel in files:
        norm = rel.replace("\\", "/").lower()
        name = norm.rsplit("/", 1)[-1]
        if name.endswith(".py") and (
            name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{norm}" or name == "tests.py"
        ):
            return True
    return False


class ProjectStore:
    """Manages immutable project uploads and RepoIndex artifacts on disk."""

    def __init__(self, root_dir: Path, db: RepoGuardDB, cfg: dict[str, Any]) -> None:
        self.root_dir = root_dir / "projects"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db = db
        self.cfg = cfg

    def _finalize_stage(
        self,
        *,
        stage: Path,
        source: Path,
        project_id: str,
        name: str,
        file_count: int,
        size_bytes: int,
    ) -> dict[str, Any]:
        # Unwrap single top-level directory unless it's a Python package
        children = list(source.iterdir())
        base = (
            children[0]
            if len(children) == 1 and children[0].is_dir() and not (children[0] / "__init__.py").exists()
            else source
        )
        idx = build_index(base, project_id, self.cfg)
        if not idx.chunks:
            raise ProjectUploadError("No indexable Python source files found in this project.")

        idx.save(stage / "index")
        files = sorted(f.path.replace("\\", "/") for f in idx.files)
        has_tests = _detect_has_tests(files)
        meta = {
            "id": project_id,
            "name": name,
            "base": str(base.relative_to(stage)).replace("\\", "/"),
            "files": files,
            "stats": idx.stats(),
            "has_tests": has_tests,
            "size_bytes": size_bytes,
            "file_count": len(files),
        }
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        dest = self.root_dir / project_id
        if dest.exists():
            shutil.rmtree(dest)
        stage.rename(dest)

        return self.db.upsert_project(
            project_id=project_id,
            name=name,
            root_path=str(dest),
            stats=meta["stats"],
            size_bytes=size_bytes,
            file_count=len(files),
            has_tests=has_tests,
        )

    def import_zip(self, data: bytes, name: str, *, project_id: str | None = None) -> dict[str, Any]:
        if len(data) > MAX_ZIP_BYTES:
            raise ProjectUploadError("ZIP archive exceeds the 10 MB limit.", status_code=413)
        pid = project_id or str(uuid4())
        clean_name = re.sub(r"\.zip$", "", name.strip(), flags=re.IGNORECASE) or "project"
        stage = Path(tempfile.mkdtemp(prefix=".upload-", dir=self.root_dir))
        try:
            source = stage / "source"
            source.mkdir()
            total_bytes = 0
            file_count = 0
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ENTRIES:
                    raise ProjectUploadError("Archive contains too many entries (limit: 3,000).", status_code=413)
                for info in infos:
                    if info.is_dir():
                        continue
                    parts = _validate_rel_parts(info.filename)
                    if _should_skip(parts):
                        continue
                    dest = source.joinpath(*parts)
                    if dest.suffix.lower() not in ALLOWED_EXTS:
                        continue
                    if info.file_size > MAX_FILE_BYTES:
                        continue
                    raw = zf.read(info)
                    if _is_binary(raw):
                        continue
                    total_bytes += len(raw)
                    if total_bytes > MAX_SOURCE_BYTES:
                        raise ProjectUploadError("Source text exceeds the 5 MB project limit.", status_code=413)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("wb") as fh:
                        fh.write(raw)
                    file_count += 1
            if file_count == 0:
                raise ProjectUploadError("No supported text/Python files found in the archive.")
            return self._finalize_stage(
                stage=stage,
                source=source,
                project_id=pid,
                name=clean_name,
                file_count=file_count,
                size_bytes=total_bytes,
            )
        except zipfile.BadZipFile as exc:
            raise ProjectUploadError("File is not a valid ZIP archive.") from exc
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)

    def import_files(self, files: list[tuple[str, bytes]], name: str, *, project_id: str | None = None) -> dict[str, Any]:
        """Import a list of (relative_path, bytes) pairs (from folder picker or drag-and-drop)."""
        if len(files) > MAX_ENTRIES:
            raise ProjectUploadError("Too many files uploaded (limit: 3,000).", status_code=413)
        pid = project_id or str(uuid4())
        clean_name = name.strip() or "project"
        stage = Path(tempfile.mkdtemp(prefix=".upload-", dir=self.root_dir))
        try:
            source = stage / "source"
            source.mkdir()
            total_bytes = 0
            file_count = 0
            for rel_path, raw in files:
                parts = _validate_rel_parts(rel_path)
                if _should_skip(parts):
                    continue
                dest = source.joinpath(*parts)
                if dest.suffix.lower() not in ALLOWED_EXTS:
                    continue
                if len(raw) > MAX_FILE_BYTES or _is_binary(raw):
                    continue
                total_bytes += len(raw)
                if total_bytes > MAX_SOURCE_BYTES:
                    raise ProjectUploadError("Source text exceeds the 5 MB project limit.", status_code=413)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("wb") as fh:
                    fh.write(raw)
                file_count += 1
            if file_count == 0:
                raise ProjectUploadError("No supported text/Python files found in the folder.")
            return self._finalize_stage(
                stage=stage,
                source=source,
                project_id=pid,
                name=clean_name,
                file_count=file_count,
                size_bytes=total_bytes,
            )
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)

    def get_source_root(self, project_id: str) -> Path:
        folder = self.root_dir / project_id
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        return (folder / manifest["base"]).resolve()

    def load_index(self, project_id: str) -> RepoIndex:
        folder = self.root_dir / project_id
        return RepoIndex.load(folder / "index")

    def list_files(self, project_id: str) -> list[str]:
        folder = self.root_dir / project_id
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        return list(manifest["files"])

    def read_file(self, project_id: str, rel_path: str) -> str:
        files = set(self.list_files(project_id))
        norm = rel_path.replace("\\", "/")
        if norm not in files:
            raise FileNotFoundError(f"File not found in project: {rel_path}")
        root = self.get_source_root(project_id)
        target = (root / norm).resolve()
        if root not in target.parents and target != root:
            raise PermissionError("Path escapes project directory.")
        return target.read_text(encoding="utf-8", errors="replace")

    def delete_project(self, project_id: str) -> bool:
        folder = self.root_dir / project_id
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        return self.db.delete_project(project_id)
