"""Deterministic intent router for RepoGuard chat messages."""

from __future__ import annotations

import re

from repoguard_v2.analysis import analyse

_BUGFIX_RE = re.compile(
    r"\b(fix|bug|broken|crash|crashes|crashed|failing|failed|fail|error|exception|"
    r"traceback|assertionerror|typeerror|valueerror|keyerror|indexerror|attributeerror|"
    r"zerodivisionerror|unboundlocalerror|nameerror|importerror|pytest|regression|wrong output|"
    r"returns? wrong|doesn't work|not working|debug|patch|accepts?|rejects?|should not|should return)\b",
    re.IGNORECASE,
)

_EXPLAIN_RE = re.compile(
    r"\b(explain|how does|what does|where is|show me|walk me through|summarize|overview|"
    r"understand|what is|which file|list functions|architecture|purpose of|defined)\b",
    re.IGNORECASE,
)

# Bare `func_name()` calls in natural language (e.g. `email()`, `domain()`)
_CALL_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(\)")
_NON_SYMBOL_CALLS = {
    "if", "for", "while", "return", "print", "len", "str", "int", "float",
    "list", "dict", "set", "tuple", "bool", "range", "type", "super", "open",
    "isinstance", "issubclass", "getattr", "setattr", "hasattr", "any", "all",
    "min", "max", "sum", "map", "filter", "zip", "enumerate", "sorted",
}

_NEW_REQUEST_RE = re.compile(
    r"^\s*(?:please\s+)?(?:fix|debug|explain|how\s+does|what\s+does|where\s+is|show\s+me|"
    r"check|look\s+at|why\s+does|can\s+you\s+(?:fix|explain|check))\b",
    re.IGNORECASE,
)


def extract_live_symbols(text: str) -> list[str]:
    """Extract symbols for live retrieval: ``analyse(text)`` plus bare ``name()`` references.

    Does NOT alter ``analysis.analyse()`` so controller training features remain identical.
    """
    qa = analyse(text)
    found = list(qa.symbols)
    for name in _CALL_NAME_RE.findall(text):
        if name.lower() not in _NON_SYMBOL_CALLS and len(name) >= 2:
            found.append(name)
    return list(dict.fromkeys(found))


def is_new_request(new_text: str, *, prev_bug_report: str = "", awaiting_kind: str | None = None) -> bool:
    """Return True if ``new_text`` starts a different request instead of answering a waiting prompt."""
    t = new_text.strip()
    if not t:
        return False
    low = t.lower()
    # Tracebacks or pytest outputs are always evidence for the active investigation
    if "traceback (most recent call last)" in low or "failed " in low or "assertionerror" in low:
        return False

    prev_qa = analyse(prev_bug_report)
    prev_syms = {s.lower() for s in extract_live_symbols(prev_bug_report)}
    prev_files = {f.lower() for f in prev_qa.files}

    new_qa = analyse(t)
    new_syms = {s.lower() for s in extract_live_symbols(t)}
    new_files = {f.lower() for f in new_qa.files}

    # If the user explicitly names a different file or symbol NOT in the paused bug report,
    # treat it as a new request when it also looks like a command/question OR names another target
    # while no shared target exists.
    other_files = new_files - prev_files
    other_syms = new_syms - prev_syms
    shares_target = bool((new_files & prev_files) or (new_syms & prev_syms))

    if awaiting_kind == "ask":
        # If the user pasted a fresh question/command mentioning a different file/symbol, switch.
        if (other_files or other_syms) and not shares_target and _NEW_REQUEST_RE.search(t):
            return True
        if other_files and not shares_target and len(t.split()) >= 4:
            return True
        return False

    if awaiting_kind in ("suggest", "test_permission"):
        if (other_files or other_syms) and not shares_target:
            return True
        if _NEW_REQUEST_RE.search(t) and not shares_target and len(t.split()) >= 5:
            return True
        return False

    return False


def route_message(
    text: str,
    *,
    has_project: bool,
    has_active_investigation: bool = False,
) -> str:
    """Route a user message to 'bugfix', 'explain', or 'general'."""
    if has_active_investigation and has_project:
        return "bugfix"
    if not has_project:
        return "general"

    t = text.strip()
    if "Traceback (most recent call last)" in t or "FAILED " in t or "AssertionError" in t:
        return "bugfix"
    if _BUGFIX_RE.search(t):
        return "bugfix"
    if _EXPLAIN_RE.search(t) or ".py" in t or "`" in t or _CALL_NAME_RE.search(t):
        return "explain"
    return "general"
