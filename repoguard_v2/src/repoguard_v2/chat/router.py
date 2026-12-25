"""Deterministic intent router for RepoGuard chat messages."""

from __future__ import annotations

import re

_BUGFIX_RE = re.compile(
    r"\b(fix|bug|broken|crash|crashes|crashed|failing|failed|fail|error|exception|"
    r"traceback|assertionerror|typeerror|valueerror|keyerror|indexerror|attributeerror|"
    r"zerodivisionerror|unboundlocalerror|nameerror|importerror|pytest|regression|wrong output|"
    r"returns? wrong|doesn't work|not working|debug|patch)\b",
    re.IGNORECASE,
)

_EXPLAIN_RE = re.compile(
    r"\b(explain|how does|what does|where is|show me|walk me through|summarize|overview|"
    r"understand|what is|which file|list functions|architecture|purpose of|defined)\b",
    re.IGNORECASE,
)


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
    if _EXPLAIN_RE.search(t) or ".py" in t or "`" in t:
        return "explain"
    return "general"
