"""A claim is VERIFIED only if its quote appears verbatim (whitespace-normalised) in the file
it names. Claims about .py files that also carry a RepoGuard structural claim (type, symbol...)
must additionally pass RepoGuard's AST verifier."""

from __future__ import annotations

import re
from pathlib import Path

from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.types import Claim, VerdictStatus
from repoguard_v2.verification.verifier import normalise_path, verify_claim

from foldguard.index import read_text


def normalise_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str) -> bool:
    q = normalise_ws(quote)
    return bool(q) and q in normalise_ws(text)


def verify(claim: dict, folder: Path, index: RepoIndex, _cache: dict | None = None) -> tuple[bool, str]:
    """Return (verified, reason) for one generator claim {"quote", "file", [ast fields]}."""
    quote, file = claim.get("quote"), claim.get("file")
    if not isinstance(quote, str) or not isinstance(file, str):
        return False, "claim needs a string quote and file"
    rel = normalise_path(index, file)
    if rel is None:
        return False, f"no file {file!r} in the folder"
    cache = {} if _cache is None else _cache
    if rel not in cache:
        cache[rel] = read_text(folder / rel)
    if not quote_in_text(quote, cache[rel]):
        return False, f"quote not found in {rel}"
    if rel.endswith((".py", ".pyi")) and claim.get("type"):
        fields = {k: v for k, v in claim.items() if k not in ("quote",) and v not in (None, "")}
        fields["file"] = rel
        try:
            verdict = verify_claim(Claim.from_json(fields), index)
        except (KeyError, ValueError, TypeError):
            return False, "malformed structural claim"
        if verdict.status != VerdictStatus.VERIFIED:
            return False, f"AST verifier: {verdict.status.value} ({verdict.reason})"
    return True, f"quote found in {rel}"
