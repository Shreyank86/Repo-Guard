"""A claim is VERIFIED only if its quote appears verbatim (whitespace-normalised) in the file
it names AND the quote is relevant: it shares a content word (number, name, noun) with the
question and with the claim's statement (or the answer when the claim has none). Claims about
.py files that also carry a RepoGuard structural claim (type, symbol...) must additionally pass
RepoGuard's AST verifier.

Statuses: VERIFIED, NOT_FOUND (file or quote absent), UNSUPPORTED (real quote, but it does not
share content with the question/claim), REFUTED (AST verifier disagrees), MALFORMED."""

from __future__ import annotations

import re
from pathlib import Path

from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.text import tokenize
from repoguard_v2.types import Claim, VerdictStatus
from repoguard_v2.verification.verifier import normalise_path, verify_claim

from foldguard.index import read_text


def normalise_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def quote_in_text(quote: str, text: str) -> bool:
    q = normalise_ws(quote)
    return bool(q) and q in normalise_ws(text)


# question/filler words that carry no content (RepoGuard's tokenize already drops the basic ones)
_FILLER = frozenset(
    "about after all also any are been before but can could did does each get gets got had has have "
    "her his how many more most much not one only other per than then there these they those was "
    "were what when where which while who whom whose why will would yes you your".split()
)


def content_words(text: str) -> set[str]:
    """Numbers and content words, crudely stemmed to 6 chars so harvest ~ harvested."""
    out = set()
    for t in tokenize(text):
        if t.isdigit():
            out.add(t)
        elif len(t) >= 3 and t not in _FILLER:
            out.add(t[:6])
    return out


def is_relevant(quote: str, question: str, statement: str) -> tuple[bool, str]:
    q = content_words(quote)
    if not q & content_words(question):
        return False, "quote shares no content word with the question"
    if not q & content_words(statement):
        return False, "quote shares no content word with the claim"
    return True, ""


def verify(claim: dict, folder: Path, index: RepoIndex, question: str, answer: str = "",
           _cache: dict | None = None) -> tuple[str, str]:
    """Return (status, reason) for one generator claim {"quote", "file", ["statement"], [ast fields]}."""
    quote, file = claim.get("quote"), claim.get("file")
    if not isinstance(quote, str) or not isinstance(file, str):
        return "MALFORMED", "claim needs a string quote and file"
    rel = normalise_path(index, file)
    if rel is None:
        return "NOT_FOUND", f"no file {file!r} in the folder"
    cache = {} if _cache is None else _cache
    if rel not in cache:
        cache[rel] = read_text(folder / rel)
    if not quote_in_text(quote, cache[rel]):
        return "NOT_FOUND", f"quote not found in {rel}"
    statement = claim.get("statement") if isinstance(claim.get("statement"), str) else answer
    ok, why = is_relevant(quote, question, statement)
    if not ok:
        return "UNSUPPORTED", why
    if rel.endswith((".py", ".pyi")) and claim.get("type"):
        fields = {k: v for k, v in claim.items() if k not in ("quote", "statement") and v not in (None, "")}
        fields["file"] = rel
        try:
            verdict = verify_claim(Claim.from_json(fields), index)
        except (KeyError, ValueError, TypeError):
            return "MALFORMED", "malformed structural claim"
        if verdict.status != VerdictStatus.VERIFIED:
            return "REFUTED", f"AST verifier: {verdict.status.value} ({verdict.reason})"
    return "VERIFIED", f"quote found in {rel}"
