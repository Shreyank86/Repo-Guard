"""Retrieve -> generate -> verify -> decide. Answer only if every claim is VERIFIED."""

from __future__ import annotations

from pathlib import Path

from repoguard_v2.retrieval.hybrid import HybridRetriever

from foldguard import generator, verifier
from foldguard.index import config, load_or_build

DECLINE = "I couldn't find this in your files."
TOP_K = 5


class FolderGuard:
    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder).resolve()
        if not self.folder.is_dir():
            raise NotADirectoryError(self.folder)
        self.index = load_or_build(self.folder)
        # BM25 + LSA fused with RRF, as in RepoGuard
        self.retriever = HybridRetriever(self.index, config(), methods=("bm25", "dense")) if self.index.chunks else None

    def ask(self, question: str) -> dict:
        """Return {"answered", "text", "answer", "claims": [{quote, file, statement, status, verified, reason}], "raw"}."""
        evidence = self.retriever.search(question, k=TOP_K) if self.retriever else []
        if not evidence:
            return {"answered": False, "text": DECLINE, "answer": "", "claims": [], "raw": ""}
        out = generator.generate(question, evidence)
        claims = out.get("claims") if isinstance(out.get("claims"), list) else []
        cache: dict = {}
        checked = []
        for c in claims:
            status, reason = (verifier.verify(c, self.folder, self.index, question, str(out.get("answer", "")), cache)
                              if isinstance(c, dict) else ("MALFORMED", "not an object"))
            checked.append({"quote": c.get("quote") if isinstance(c, dict) else None,
                            "file": c.get("file") if isinstance(c, dict) else None,
                            "statement": c.get("statement") if isinstance(c, dict) else None,
                            "status": status, "verified": status == "VERIFIED", "reason": reason})
        answered = (out.get("status") == "answer" and bool(checked) and all(c["verified"] for c in checked)
                    and bool(str(out.get("answer", "")).strip()))
        return {"answered": answered, "text": format_answer(str(out.get("answer", "")), checked) if answered else DECLINE,
                "answer": str(out.get("answer", "")), "claims": checked, "raw": out.get("raw", "")}


def format_answer(answer: str, claims: list[dict]) -> str:
    lines = [answer.strip(), "", "Sources:"]
    lines += [f'- {c["file"]}: "{verifier.normalise_ws(c["quote"])}"' for c in claims]
    return "\n".join(lines)
