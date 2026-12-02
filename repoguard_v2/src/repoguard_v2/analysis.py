"""Question analysis: what does the question name, and what kind of fact does it ask for?

Uses only the question text (no repository access, no labels), so its output is available
to the controller at step 0 without leakage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BACKTICK = re.compile(r"`([^`]+)`")
_FILE = re.compile(r"\b((?:[\w.-]+/)*[\w.-]+\.(?:py|pyi|md|rst|txt|toml|cfg|ini|ya?ml))\b")
_DOTTED = re.compile(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b")
_CODEY = re.compile(r"\b([A-Za-z_]*_[A-Za-z_\d]+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*)\b")

INTENT_CUES = [
    ("callers", ("who calls", "which functions call", "what calls", "callers of", "called by", "call sites")),
    ("calls", ("does", "call")),          # both words required, checked below
    ("parameter", ("parameter", "argument", "accept", "signature", "keyword")),
    ("import", ("import",)),
    ("file", ("which file", "what file", "path", "located", "location", "where is", "defined",
              "declared", "define", "declare", "source file", "implemented")),
    ("behaviour", ("what does", "how does", "return", "purpose", "behaviour", "behavior", "why")),
]
RUNTIME_CUES = ("deployed", "in production", "my process", "at runtime", "wall-clock", "right now",
                "my machine", "my server", "currently running", "will the next")


@dataclass
class QuestionAnalysis:
    symbols: list[str] = field(default_factory=list)   # code identifiers named in the question
    files: list[str] = field(default_factory=list)
    intent: str = "other"
    runtime_cue: bool = False      # asks about runtime state the repository cannot contain
    mentions_tests: bool = False


def analyse(question: str) -> QuestionAnalysis:
    q = question.strip()
    low = q.lower()
    files = list(dict.fromkeys(m for m in _FILE.findall(q)))
    symbols: list[str] = []
    for tok in _BACKTICK.findall(q):
        tok = tok.strip().removesuffix("()")
        if tok and tok not in files and not _FILE.fullmatch(tok):
            symbols.append(tok)
    if not symbols:  # fall back to identifier-looking words outside backticks
        for m in [*_DOTTED.findall(q), *_CODEY.findall(q)]:
            if m not in files and not any(m in f for f in files):
                symbols.append(m)
    intent = "other"
    for name, cues in INTENT_CUES:
        if name == "calls":
            if re.search(r"\bcall(s|ed)?\b", low) and ("does" in low or "which" in low or "what" in low):
                intent = "calls"
                break
            continue
        if any(c in low for c in cues):
            intent = name
            break
    return QuestionAnalysis(
        symbols=list(dict.fromkeys(symbols)),
        files=files,
        intent=intent,
        runtime_cue=any(c in low for c in RUNTIME_CUES),
        mentions_tests="test" in low,
    )
