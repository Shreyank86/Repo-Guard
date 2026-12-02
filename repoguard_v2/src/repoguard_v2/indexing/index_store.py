"""Per-repository index: files, symbols, imports, resolved call graph and chunks.

Persisted as two files under ``data/indexes/<repo>/``:
``index.json`` (everything except chunk text) and ``chunks.jsonl``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from repoguard_v2.indexing.chunker import chunk_python_file, chunk_text_file
from repoguard_v2.ingestion.python_parser import module_name, parse_python
from repoguard_v2.ingestion.repo_loader import scan_repository
from repoguard_v2.types import CallEdge, Chunk, ImportRecord, SourceFile, Symbol, from_dict

INDEX_VERSION = "v2.0"


@dataclass
class RepoIndex:
    repo: str
    commit: str | None
    files: list[SourceFile]
    symbols: list[Symbol]
    imports: list[ImportRecord]
    calls: list[CallEdge]
    chunks: list[Chunk]
    skipped: list[dict[str, str]] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)  # re-export name -> real qualname

    def __post_init__(self) -> None:
        # a qualname can have several definitions (x.py and its x.pyi stub, conditional defs)
        self._by_qual: dict[str, list[Symbol]] = defaultdict(list)
        self._by_name: dict[str, list[Symbol]] = defaultdict(list)
        for s in self.symbols:
            self._by_qual[s.qualname].append(s)
            self._by_name[s.name].append(s)
        self._file_set = {f.path for f in self.files}
        self._chunk_by_id = {c.chunk_id: c for c in self.chunks}

    # ---- lookups used by retrieval, risk features and the verifier -----------------
    def has_file(self, path: str) -> bool:
        return path.strip("/") in self._file_set

    def chunk(self, chunk_id: str) -> Chunk | None:
        return self._chunk_by_id.get(chunk_id)

    def all_names(self) -> list[str]:
        return list(self._by_name)

    def resolve(self, ref: str) -> list[Symbol]:
        """All symbols a reference could mean.

        ``ref`` may be a short name (``at``), a partly qualified name (``Job.at``), a full
        qualname (``schedule.Job.at``) or a re-exported name (``dotenv.load_dotenv``).
        """
        ref = ref.strip().strip("`").removesuffix("()")
        if not ref:
            return []
        if ref in self.aliases:
            ref = self.aliases[ref]
        if ref in self._by_qual:
            return list(self._by_qual[ref])
        if "." not in ref:
            return list(self._by_name.get(ref, []))
        tail = ref.rsplit(".", 1)[1]
        return [s for s in self._by_name.get(tail, []) if s.qualname.endswith("." + ref)]

    def symbols_in_file(self, path: str) -> list[Symbol]:
        return [s for s in self.symbols if s.file == path]

    def callees_of(self, qualname: str) -> list[CallEdge]:
        return [c for c in self.calls if c.caller == qualname and c.callee]

    def callers_of(self, qualname: str) -> list[CallEdge]:
        return [c for c in self.calls if c.callee == qualname]

    # ---- persistence -------------------------------------------------------------
    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "index_version": INDEX_VERSION, "repo": self.repo, "commit": self.commit,
            "files": [asdict(f) for f in self.files],
            "symbols": [asdict(s) for s in self.symbols],
            "imports": [asdict(i) for i in self.imports],
            "calls": [asdict(c) for c in self.calls],
            "skipped": self.skipped, "aliases": self.aliases,
        }
        (out_dir / "index.json").write_text(json.dumps(meta), encoding="utf-8")
        with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(asdict(c)) + "\n")

    @classmethod
    def load(cls, out_dir: Path) -> "RepoIndex":
        meta = json.loads((out_dir / "index.json").read_text(encoding="utf-8"))
        if meta.get("index_version") != INDEX_VERSION:
            raise ValueError(f"{out_dir}: index version {meta.get('index_version')} != {INDEX_VERSION}")
        chunks = [from_dict(Chunk, json.loads(line))
                  for line in (out_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        return cls(
            repo=meta["repo"], commit=meta["commit"],
            files=[from_dict(SourceFile, d) for d in meta["files"]],
            symbols=[from_dict(Symbol, d) for d in meta["symbols"]],
            imports=[from_dict(ImportRecord, d) for d in meta["imports"]],
            calls=[from_dict(CallEdge, d) for d in meta["calls"]],
            chunks=chunks, skipped=meta["skipped"], aliases=meta["aliases"],
        )

    def stats(self) -> dict[str, Any]:
        return {
            "repo": self.repo, "commit": self.commit, "files": len(self.files),
            "python_files": sum(f.language == "python" for f in self.files),
            "parse_errors": sum(bool(f.error) for f in self.files),
            "skipped": len(self.skipped), "symbols": len(self.symbols),
            "imports": len(self.imports), "call_edges": len(self.calls),
            "resolved_calls": sum(c.callee is not None for c in self.calls), "chunks": len(self.chunks),
        }


def _build_aliases(imports: list[ImportRecord], quals: set[str]) -> dict[str, str]:
    """``pkg/__init__.py: from .main import f`` makes ``pkg.f`` an alias of ``pkg.main.f``."""
    aliases = {}
    for imp in imports:
        if PurePosixPath(imp.file).name != "__init__.py" or not imp.module or imp.name == "*":
            continue
        target = f"{imp.module}.{imp.name}"
        alias = f"{module_name(imp.file)}.{imp.name}"
        if target in quals and alias != target and alias not in quals:
            aliases[alias] = target
    return aliases


def build_index(root: Path, repo: str, cfg: dict[str, Any]) -> RepoIndex:
    snap = scan_repository(root, repo, cfg)
    symbols: list[Symbol] = []
    imports: list[ImportRecord] = []
    raw_calls: list[CallEdge] = []
    chunks: list[Chunk] = []
    for f in snap.files:
        source = (root / f.path).read_text(encoding="utf-8", errors="replace")
        if f.language == "python":
            parsed = parse_python(f.path, source)
            f.parsed, f.error = parsed.error is None, parsed.error
            symbols += parsed.symbols
            imports += parsed.imports
            raw_calls += parsed.calls
            chunks += chunk_python_file(repo, f.path, source, parsed.symbols, cfg)
            if parsed.error:  # unparseable Python is still searchable as text windows
                chunks += chunk_text_file(repo, f.path, source, "python", cfg)
        else:
            chunks += chunk_text_file(repo, f.path, source, f.language, cfg)

    quals = {s.qualname for s in symbols}
    aliases = _build_aliases(imports, quals)
    calls = []
    for c in raw_calls:
        target = aliases.get(c.callee or "", c.callee)
        calls.append(CallEdge(c.caller, c.callee_text, target if target in quals else None, c.file, c.line))
    return RepoIndex(repo, snap.commit, snap.files, symbols, imports, calls, chunks,
                     snap.skipped, aliases)
