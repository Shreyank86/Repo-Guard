"""Live-only SEARCH/REPLACE edit prompt, strict parser, and exact-once applier.

Prompt version: ``bugfix-live-edit-v1``.
Leaves the evaluated ``bugfix-v2`` prompt/parser in ``bugfix/llm.py`` completely untouched.

Expected format:

    STATUS: fix
    FILE: relative/path.py
    CAUSE: concise one-line explanation of the root cause
    <<<<<<< SEARCH
    exact existing lines from the file
    =======
    replacement lines
    >>>>>>> REPLACE

Multiple SEARCH/REPLACE blocks may be returned (optionally preceded by ``FILE: <path>``
for multi-file fixes). Each SEARCH block must match the target file EXACTLY ONCE.
For declines:

    STATUS: insufficient_evidence
    CAUSE: concise one-line reason
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

LIVE_EDIT_PROMPT_VERSION = "bugfix-live-edit-v1"

_HEADER_RE = re.compile(r"^(STATUS|FILE|FUNCTION|CAUSE)\s*:\s*(.*)$", re.IGNORECASE)
_SR_BLOCK_RE = re.compile(
    r"(?:FILE\s*:\s*([^\r\n]+)\r?\n)?<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)
_SR_EMPTY_REPLACE_RE = re.compile(
    r"(?:FILE\s*:\s*([^\r\n]+)\r?\n)?<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)


@dataclass
class SearchReplaceEdit:
    file: str
    search: str
    replace: str


@dataclass
class LiveEditProposal:
    status: str  # "fix" | "insufficient_evidence" | "malformed"
    file: str = ""
    cause: str = ""
    edits: list[SearchReplaceEdit] = field(default_factory=list)
    raw_text: str = ""
    format_ok: bool = False
    format_error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    backend: str = ""
    prompt_version: str = LIVE_EDIT_PROMPT_VERSION


def build_live_edit_messages(
    bug_report: str,
    code_context: str,
    related_context: str = "",
    test_output: str = "",
    user_answer: str = "",
    previous_attempt: str = "",
) -> list[dict[str, str]]:
    """Build chat messages for live bug-fixing using exact SEARCH/REPLACE edit blocks."""
    system = (
        "You are RepoGuard, a careful Python bug-fixing assistant.\n"
        "Respond ONLY with a header and exact SEARCH/REPLACE edit block(s). "
        "NEVER rewrite full functions and NEVER wrap output in ```python fences.\n\n"
        "Example output format:\n"
        "STATUS: fix\n"
        "FILE: src/example.py\n"
        "CAUSE: Wrong comparison operator allowed boundary value.\n"
        "<<<<<<< SEARCH\n"
        "    if count > 100:\n"
        "        return False\n"
        "=======\n"
        "    if count > 50:\n"
        "        return False\n"
        ">>>>>>> REPLACE\n\n"
        "Rules:\n"
        "1. Make the SMALLEST edit needed. Leave all unrelated lines untouched.\n"
        "2. Copy SEARCH lines verbatim from the provided code so each SEARCH block matches EXACTLY ONCE.\n"
        "   Keep exact indentation and include 1-2 surrounding lines if needed to be unique.\n"
        "3. Multiple SEARCH/REPLACE blocks are allowed. To edit a different file, put "
        "`FILE: <relative path>` immediately before that block's `<<<<<<< SEARCH`.\n"
        "4. If evidence is NOT enough to fix the bug safely, respond ONLY with:\n"
        "STATUS: insufficient_evidence\n"
        "CAUSE: <one-line reason>\n"
        "5. Output NO prose before STATUS and NO ```python code fences anywhere."
    )
    parts = [f"Bug report:\n{bug_report.strip()}"]
    if code_context.strip():
        parts.append(f"Primary code:\n{code_context.strip()}")
    if related_context.strip():
        parts.append(f"Related code:\n{related_context.strip()}")
    if test_output.strip():
        parts.append(f"Failing test output:\n{test_output.strip()}")
    if previous_attempt.strip():
        parts.append(f"Previous failed attempt:\n{previous_attempt.strip()}")
    if user_answer.strip():
        parts.append(f"Developer clarification:\n{user_answer.strip()}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def _normalize_file(raw: str) -> str:
    cleaned = raw.strip().strip("`").strip('"').strip("'").replace("\\", "/")
    # Strip any trailing "(lines ...)" annotation if the model copied it from a prompt header
    cleaned = re.sub(r"\s+\(.*$", "", cleaned).strip()
    return cleaned


def parse_live_edit_proposal(
    raw_text: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    backend: str = "",
) -> LiveEditProposal:
    """Strictly parse a ``bugfix-live-edit-v1`` SEARCH/REPLACE response."""
    if not raw_text or not raw_text.strip():
        return LiveEditProposal(
            status="malformed",
            raw_text=raw_text,
            format_ok=False,
            format_error="Empty model output",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
        )

    text = raw_text.strip()
    headers: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("<<<<<<<") or s.startswith("```"):
            break
        m = _HEADER_RE.match(s)
        if m:
            key = m.group(1).lower()
            if key not in headers:
                headers[key] = m.group(2).strip().strip("`")

    status = headers.get("status", "").lower()
    if not status:
        return LiveEditProposal(
            status="malformed",
            raw_text=raw_text,
            format_ok=False,
            format_error="Missing STATUS header",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
        )

    if status == "insufficient_evidence":
        return LiveEditProposal(
            status="insufficient_evidence",
            file=_normalize_file(headers.get("file", "")),
            cause=headers.get("cause", ""),
            raw_text=raw_text,
            format_ok=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
        )

    if status != "fix":
        return LiveEditProposal(
            status="malformed",
            raw_text=raw_text,
            format_ok=False,
            format_error=f"Unknown STATUS '{status}'",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
        )

    default_file = _normalize_file(headers.get("file", ""))
    cause = headers.get("cause", "").strip()

    # Collect SEARCH/REPLACE blocks in order (supporting both non-empty and empty REPLACE)
    edits: list[SearchReplaceEdit] = []
    pos = 0
    while True:
        m1 = _SR_BLOCK_RE.search(text, pos)
        m2 = _SR_EMPTY_REPLACE_RE.search(text, pos)
        candidates = [m for m in (m1, m2) if m is not None]
        if not candidates:
            break
        best = min(candidates, key=lambda m: m.start())
        blk_file = _normalize_file(best.group(1) or "") or default_file
        search_txt = best.group(2)
        replace_txt = "" if best is m2 and (m1 is None or m2.start() < m1.start()) else best.group(3)
        if not search_txt.strip():
            return LiveEditProposal(
                status="malformed",
                file=default_file,
                cause=cause,
                raw_text=raw_text,
                format_ok=False,
                format_error="SEARCH block must not be empty",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                backend=backend,
            )
        edits.append(SearchReplaceEdit(file=blk_file, search=search_txt, replace=replace_txt))
        pos = best.end()

    if not edits:
        return LiveEditProposal(
            status="malformed",
            file=default_file,
            cause=cause,
            raw_text=raw_text,
            format_ok=False,
            format_error="No valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE block found",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
        )

    if any(not e.file for e in edits):
        return LiveEditProposal(
            status="malformed",
            file=default_file,
            cause=cause,
            raw_text=raw_text,
            format_ok=False,
            format_error="Missing FILE header for one or more SEARCH/REPLACE blocks",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
        )

    return LiveEditProposal(
        status="fix",
        file=default_file or edits[0].file,
        cause=cause or "Applied targeted edit.",
        edits=edits,
        raw_text=raw_text,
        format_ok=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        backend=backend,
    )


def _match_whole_line_block(source: str, search: str, replace: str) -> tuple[int, int, int, str]:
    """Return (match_count, start_line_idx, end_line_idx, adjusted_replace).

    Matches WHOLE CONTIGUOUS LINES ONLY (never partial-line substrings).
    1. First checks exact whole-line matches (normalising CRLF -> LF).
    2. If zero exact matches are found, checks a STRICT constant-indentation
       whole-line match: every non-empty line must match verbatim after stripping
       one uniform leading-space offset from the source window.
    Always requires EXACTLY ONE match.
    """
    s_norm = search.replace("\r\n", "\n")
    r_norm = replace.replace("\r\n", "\n")
    src_lines = source.splitlines(keepends=True)
    s_lines = s_norm.splitlines()
    if not s_lines or len(s_lines) > len(src_lines):
        return 0, 0, 0, r_norm

    n = len(s_lines)
    # 1. Exact whole-line match
    exact_matches = [
        i for i in range(len(src_lines) - n + 1)
        if [ln.rstrip("\n") for ln in src_lines[i : i + n]] == s_lines
    ]
    if len(exact_matches) == 1:
        start_idx = exact_matches[0]
        matched_block = "".join(src_lines[start_idx : start_idx + n])
        adj_replace = r_norm
        if matched_block.endswith("\n") and not adj_replace.endswith("\n"):
            adj_replace += "\n"
        elif not matched_block.endswith("\n") and adj_replace.endswith("\n"):
            adj_replace = adj_replace[:-1]
        return 1, start_idx, start_idx + n, adj_replace
    if len(exact_matches) > 1:
        return len(exact_matches), 0, 0, r_norm

    # 2. Strict constant-indentation whole-line match
    def _min_indent(lines: list[str]) -> int:
        indents = [len(ln) - len(ln.lstrip(" \t")) for ln in lines if ln.strip()]
        return min(indents) if indents else 0

    s_base = _min_indent(s_lines)
    s_dedent = [ln[s_base:] if ln.strip() else "" for ln in s_lines]

    indent_matches: list[tuple[int, str]] = []
    for i in range(len(src_lines) - n + 1):
        win = [ln.rstrip("\n") for ln in src_lines[i : i + n]]
        w_base = _min_indent(win)
        w_dedent = [ln[w_base:] if ln.strip() else "" for ln in win]
        if w_dedent == s_dedent:
            first_ne = next((idx for idx, x in enumerate(win) if x.strip()), None)
            prefix = win[first_ne][:w_base] if first_ne is not None else ""
            indent_matches.append((i, prefix))

    if len(indent_matches) != 1:
        return len(indent_matches), 0, 0, r_norm

    start_idx, win_prefix = indent_matches[0]
    matched_block = "".join(src_lines[start_idx : start_idx + n])
    r_lines = r_norm.splitlines()
    r_base = _min_indent(r_lines)
    reindented_lines = [
        (win_prefix + ln[r_base:]) if ln.strip() else ""
        for ln in r_lines
    ]
    adjusted_replace = "\n".join(reindented_lines)
    if matched_block.endswith("\n"):
        adjusted_replace += "\n"
    return 1, start_idx, start_idx + n, adjusted_replace


def apply_search_replace_blocks(
    project_root: Path,
    edits: list[SearchReplaceEdit],
) -> tuple[bool, dict[str, str], str, str]:
    """Apply exact-once whole-line SEARCH/REPLACE blocks to copies of files in memory, then AST-check.

    Returns ``(ok, patched_files, unified_diff, error_message)``.
    Original files on disk are NEVER modified.
    """
    root_resolved = project_root.resolve()
    originals: dict[str, str] = {}
    working: dict[str, str] = {}

    for idx, edit in enumerate(edits, start=1):
        rel = _normalize_file(edit.file)
        if not rel or rel.startswith("/") or ".." in rel.split("/"):
            return False, {}, "", f"Edit #{idx} targets an invalid path: `{edit.file}`."
        target = (root_resolved / rel).resolve()
        if not target.is_file() or root_resolved not in target.parents:
            return False, {}, "", f"Edit #{idx} target file `{rel}` not found in project."

        if rel not in working:
            raw = target.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
            originals[rel] = raw
            working[rel] = raw

        current = working[rel]
        count, s_idx, e_idx, r_norm = _match_whole_line_block(current, edit.search, edit.replace)
        preview = edit.search.splitlines()[0][:80] if edit.search.splitlines() else edit.search[:80]
        if count == 0:
            return False, {}, "", f"Edit #{idx} SEARCH block did not match whole line(s) in `{rel}` (starting with `{preview}`)."
        if count > 1:
            return False, {}, "", f"Edit #{idx} SEARCH block matched {count} times in `{rel}` (must match exactly once: `{preview}`)."

        src_lines = current.splitlines(keepends=True)
        working[rel] = "".join(src_lines[:s_idx]) + r_norm + "".join(src_lines[e_idx:])

    diffs: list[str] = []
    for rel, new_text in working.items():
        if rel.endswith(".py"):
            try:
                ast.parse(new_text)
            except SyntaxError as exc:
                return False, {}, "", f"Patched `{rel}` failed syntax check: {exc.msg} (line {exc.lineno})."
        diff = "".join(
            difflib.unified_diff(
                originals[rel].splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        if diff:
            diffs.append(diff)

    if not diffs:
        return False, {}, "", "The proposed edit made no changes to the file."

    return True, working, "".join(diffs), ""
