"""Index a local folder: .txt/.md/.py through RepoGuard's build_index (AST index for .py),
.pdf/.docx extracted to text and chunked with RepoGuard's line-window chunker.

The index is saved in <folder>/.foldguard/ in RepoGuard's own format.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from repoguard_v2.config import load_config
from repoguard_v2.indexing.chunker import chunk_text_file
from repoguard_v2.indexing.index_store import RepoIndex, build_index
from repoguard_v2.types import SourceFile

INDEX_DIR = ".foldguard"
BINARY_DOCS = (".pdf", ".docx")


def config() -> dict:
    return load_config(overrides={
        "ingestion.text_extensions": [".md", ".txt"],  # .py is always kept (AST-parsed)
        "ingestion.exclude_dirs": load_config()["ingestion"]["exclude_dirs"] + [INDEX_DIR],
        "retrieval.exclude_tests_by_default": False,   # a test_*.py in a folder is an ordinary file
    })


def read_text(path: Path) -> str:
    """Plain text of a supported file; the verifier checks quotes against exactly this."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader  # noqa: PLC0415
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        import docx  # noqa: PLC0415
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="replace")


def build(folder: Path) -> RepoIndex:
    cfg = config()
    idx = build_index(folder, folder.name, cfg)
    files, chunks, skipped = list(idx.files), list(idx.chunks), list(idx.skipped)
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder).as_posix()
        if p.suffix.lower() not in BINARY_DOCS or INDEX_DIR in p.relative_to(folder).parts:
            continue
        skipped = [s for s in skipped if s["path"] != rel]
        try:
            text = read_text(p)
        except Exception as exc:  # corrupt/encrypted document: record it, keep indexing the rest
            skipped.append({"path": rel, "reason": f"unreadable:{exc.__class__.__name__}"})
            continue
        data = p.read_bytes()
        files.append(SourceFile(rel, p.suffix.lower()[1:], text.count("\n") + 1,
                                hashlib.sha256(data).hexdigest(), len(data)))
        chunks += chunk_text_file(idx.repo, rel, text, p.suffix.lower()[1:], cfg)
    return RepoIndex(idx.repo, idx.commit, files, idx.symbols, idx.imports, idx.calls, chunks,
                     skipped, idx.aliases)


def index_folder(folder: Path) -> RepoIndex:
    idx = build(folder)
    idx.save(folder / INDEX_DIR)
    return idx


def load_or_build(folder: Path) -> RepoIndex:
    try:
        return RepoIndex.load(folder / INDEX_DIR)
    except (FileNotFoundError, ValueError):
        return index_folder(folder)
