"""Export RepoGuard's pre-computed file-based passage vectors into a separate ChromaDB store.

Reads each repository index under ``data/indexes/<repo>/`` (``passages.npy``,
``vector_meta.json``, and ``passages.jsonl``) without modifying the original
RepoGuard indexes, and persists each repository as a cosine-space collection in
``data/chroma_db/``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import chromadb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEXES_DIR = ROOT / "data" / "indexes"
DEFAULT_CHROMA_DIR = ROOT / "data" / "chroma_db"


def _sanitize_collection_name(repo_name: str) -> str:
    """Build a valid Chroma collection name (3-63 chars, [a-zA-Z0-9._-])."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", f"repoguard_{repo_name}")
    return cleaned[:63].strip("._-")


def _load_passages(passages_path: Path) -> dict[str, dict[str, Any]]:
    passages: dict[str, dict[str, Any]] = {}
    with passages_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                passages[record["passage_id"]] = record
    return passages


def _build_metadata(repo_name: str, index_id: str, passage: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "repository_id": repo_name,
        "index_id": index_id,
        "file_path": str(passage.get("file_path", "")),
        "start_line": int(passage.get("start_line", 0)),
        "end_line": int(passage.get("end_line", 0)),
        "passage_type": str(passage.get("passage_type", "")),
        "part": int(passage.get("part", 1)),
        "total_parts": int(passage.get("total_parts", 1)),
        "header": str(passage.get("header", "")),
        "content_sha256": str(passage.get("content_sha256", "")),
    }
    if passage.get("symbol") is not None:
        meta["symbol"] = str(passage["symbol"])
    if passage.get("symbol_id") is not None:
        meta["symbol_id"] = str(passage["symbol_id"])
    return meta


def export_repo_to_chroma(
    client: chromadb.ClientAPI,
    repo_dir: Path,
    batch_size: int = 250,
) -> tuple[str, int]:
    """Load vectors and passage metadata from ``repo_dir`` and upsert into ChromaDB."""
    meta = json.loads((repo_dir / "vector_meta.json").read_text(encoding="utf-8"))
    vectors = np.load(repo_dir / "passages.npy")
    passages = _load_passages(repo_dir / "passages.jsonl")

    ids: list[str] = meta["ids"]
    if len(ids) != vectors.shape[0]:
        raise ValueError(
            f"{repo_dir.name}: id count ({len(ids)}) != vector rows ({vectors.shape[0]})"
        )

    collection_name = _sanitize_collection_name(repo_dir.name)
    # Recreate the collection cleanly on each export so repeated runs never hit
    # ChromaDB 1.3.x HNSW segment drift when upserting existing IDs.
    if any(c.name == collection_name for c in client.list_collections()):
        client.delete_collection(name=collection_name)
    collection = client.create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "repository_id": repo_dir.name,
            "index_id": str(meta.get("index_id", "")),
            "embedding_model": str(meta.get("model", "")),
            "dim": int(meta.get("dim", vectors.shape[1])),
        },
    )

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for pid in ids:
        p = passages.get(pid, {})
        doc = str(p.get("content") or p.get("header") or pid)
        documents.append(doc)
        metadatas.append(_build_metadata(repo_dir.name, str(meta.get("index_id", "")), p))

    embeddings = vectors.astype(np.float32).tolist()
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            embeddings=embeddings[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    # Verify stored count and self-query retrieval
    stored = collection.count()
    if stored != len(ids):
        raise RuntimeError(f"{collection_name}: expected {len(ids)} vectors, found {stored}")
    if ids:
        res = collection.query(query_embeddings=[embeddings[0]], n_results=1)
        top_id = res["ids"][0][0]
        if top_id != ids[0]:
            raise RuntimeError(
                f"{collection_name}: self-query expected {ids[0]!r}, got {top_id!r}"
            )
    return collection_name, stored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indexes-dir",
        type=Path,
        default=DEFAULT_INDEXES_DIR,
        help="Source directory containing RepoGuard per-repo indexes",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Target directory for persistent ChromaDB storage",
    )
    args = parser.parse_args()

    args.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(args.chroma_dir))

    repo_dirs = sorted(
        d for d in args.indexes_dir.iterdir()
        if d.is_dir() and (d / "passages.npy").exists() and (d / "vector_meta.json").exists()
    )
    if not repo_dirs:
        raise FileNotFoundError(f"No vector indexes found under {args.indexes_dir}")

    total_vectors = 0
    for repo_dir in repo_dirs:
        name, count = export_repo_to_chroma(client, repo_dir)
        total_vectors += count
        print(f"Exported {repo_dir.name} -> collection '{name}' ({count} vectors)")

    print(f"ChromaDB export complete: {len(repo_dirs)} collections, {total_vectors} vectors in {args.chroma_dir}")


if __name__ == "__main__":
    main()
