"""Turn generator output into checkable claims.

Primary path: the LLM is asked for JSON with an explicit ``claims`` list (see llm/prompts.py),
so claims do not depend on phrasing. Fallback path: when the output is not valid JSON, prose
is scanned with patterns covering common phrasings (v1 missed "can be found in", "is located
in", "the path is", "imports X from Y", parameter lists ...).

Bookkeeping required by the spec is returned in ``ExtractionStats``: how many statements the
answer had, how many claims were extracted, and by which path. Zero claims is reported as
zero claims; it is never treated as evidence of correctness.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from repoguard_v2.types import Claim, ClaimType

_ID = r"`?([A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*)`?"
_PATH = r"`?((?:[\w.-]+/)*[\w.-]+\.(?:py|pyi))`?"
_LOC = r"(?:is\s+|are\s+)?(?:defined|declared|implemented|located|found|lives?|can\s+be\s+found)\s+(?:in|inside|within|at)\s+(?:the\s+)?(?:file\s+|module\s+)?"
_ROLE_WORD = r"(?:class|function|method|module-level\s+function|helper|decorator)"
_ROLE = rf"(?:(?:the\s+)?{_ROLE_WORD}\s+)?"      # optional role before the name
_ROLE_AFTER = rf"(?:\s+{_ROLE_WORD})?"           # optional role after the name

DEF_PATTERNS = [
    re.compile(rf"{_ROLE}{_ID}{_ROLE_AFTER}\s+{_LOC}{_PATH}", re.I),
    re.compile(rf"{_PATH}\s+(?:defines|declares|contains)\s+{_ROLE}{_ID}", re.I),
    re.compile(rf"(?:definition|declaration)\s+of\s+{_ROLE}{_ID}\s+is\s+in\s+{_PATH}", re.I),
]
PATH_ONLY = re.compile(rf"(?:relative\s+)?(?:path|file)\s+is\s+{_PATH}", re.I)
IMPORT_PATTERNS = [
    re.compile(rf"{_PATH}\s+imports\s+{_ID}\s+from\s+{_ID}", re.I),
    re.compile(rf"{_PATH}\s+imports\s+{_ID}", re.I),
]
PARAM_PATTERNS = [
    re.compile(rf"{_ROLE}{_ID}\s+(?:accepts|takes|has|declares)\s+(?:an?\s+|the\s+)?(?:optional\s+|required\s+|keyword\s+)?(?:parameters?|arguments?)\s+((?:`?\*{{0,2}}\w+`?(?:,\s*|\s+and\s+|\s*$)?)+)", re.I),
    re.compile(rf"{_ROLE}{_ID}\s+(?:accepts|takes|has)\s+(?:an?\s+)?`(\*{{0,2}}\w+)`\s+(?:parameter|argument)", re.I),
    re.compile(rf"(?:parameter|argument)\s+(?:declared\s+by|of)\s+{_ROLE}{_ID}\s+is\s+`?(\*{{0,2}}\w+)`?", re.I),
]
CALL_PATTERNS = [
    re.compile(rf"{_ROLE}{_ID}\s+calls\s+{_ID}", re.I),
    re.compile(rf"{_ID}\s+is\s+called\s+by\s+{_ROLE}{_ID}", re.I),
]
ABSTAIN_MARKERS = ("abstain", "insufficient evidence", "insufficient_evidence", "cannot determine",
                   "not enough information", "does not contain", "no such", "not found in the provided")


@dataclass
class ExtractionStats:
    statements: int
    claims: int
    path: str  # "structured" | "prose_fallback" | "none"


def count_statements(text: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return sum(1 for p in parts if len(p.strip()) > 3)


def _clean(tok: str) -> str:
    return tok.strip().strip("`").lstrip("*")


def extract_from_prose(text: str) -> list[Claim]:
    claims: list[Claim] = []
    body = re.sub(r"```.*?```", " ", text, flags=re.S)  # code blocks are quotes, not claims
    for pat in DEF_PATTERNS:
        for m in pat.finditer(body):
            sym, path = (m.group(1), m.group(2)) if pat is not DEF_PATTERNS[1] else (m.group(2), m.group(1))
            if not sym.endswith((".py", ".pyi")):
                claims.append(Claim(ClaimType.DEFINED_IN, symbol=_clean(sym), file=_clean(path)))
    for m in PATH_ONLY.finditer(body):
        claims.append(Claim(ClaimType.FILE_EXISTS, file=_clean(m.group(1))))
    for m in IMPORT_PATTERNS[0].finditer(body):
        claims.append(Claim(ClaimType.IMPORTS, file=_clean(m.group(1)), name=_clean(m.group(2)),
                            module=_clean(m.group(3))))
    if not claims or not any(c.type == ClaimType.IMPORTS for c in claims):
        for m in IMPORT_PATTERNS[1].finditer(body):
            name = _clean(m.group(2))
            if not any(c.type == ClaimType.IMPORTS and c.name == name for c in claims):
                claims.append(Claim(ClaimType.IMPORTS, file=_clean(m.group(1)), name=name))
    for i, pat in enumerate(PARAM_PATTERNS):
        for m in pat.finditer(body):
            sym = _clean(m.group(1))
            names = re.findall(r"\*{0,2}\w+", m.group(2)) if i == 0 else [m.group(2)]
            for n in names:
                n = _clean(n)
                if n.lower() not in {"and", "the", "parameters", "parameter", "arguments", "argument"}:
                    claims.append(Claim(ClaimType.HAS_PARAMETER, symbol=sym, parameter=n))
    for i, pat in enumerate(CALL_PATTERNS):
        for m in pat.finditer(body):
            caller, callee = (m.group(1), m.group(2)) if i == 0 else (m.group(2), m.group(1))
            claims.append(Claim(ClaimType.CALLS, symbol=_clean(caller), callee=_clean(callee)))
    return list(dict.fromkeys(claims))


def _json_block(text: str) -> dict | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def parse_generation(text: str) -> tuple[str, str, list[Claim], bool, ExtractionStats]:
    """Return (status, answer, claims, format_ok, stats) for raw generator text."""
    obj = _json_block(text)
    if obj is not None and "status" in obj:
        status = "insufficient_evidence" if str(obj.get("status")).lower().startswith("insufficient") else "answer"
        answer = str(obj.get("answer", ""))
        claims: list[Claim] = []
        for raw in obj.get("claims") or []:
            try:
                claims.append(Claim.from_json({k: v for k, v in raw.items() if v not in (None, "")}))
            except (KeyError, ValueError, TypeError):
                continue  # malformed claim: dropped, but counted via statements below
        if status == "insufficient_evidence":
            claims = []
        return status, answer, list(dict.fromkeys(claims)), True, ExtractionStats(
            count_statements(answer), len(claims), "structured")
    first = text.strip().splitlines()[0].lower() if text.strip() else ""
    status = "insufficient_evidence" if any(m in first for m in ABSTAIN_MARKERS) else "answer"
    claims = [] if status == "insufficient_evidence" else extract_from_prose(text)
    return status, text.strip(), claims, False, ExtractionStats(
        count_statements(text), len(claims), "prose_fallback" if claims else "none")
