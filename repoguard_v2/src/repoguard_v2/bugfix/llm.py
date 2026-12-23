"""Structured bug-fix prompt, strict parser, deterministic cache, and generator backends.

Output contract (``bugfix-v2`` tagged format — avoids JSON-escaping failures on Python code):

    STATUS: fix
    FILE: relative/path.py
    FUNCTION: func_or_Class.method
    CAUSE: concise one-line explanation of the root cause
    ```python
    def func_or_method(...):
        ...
    ```

For insufficient evidence:

    STATUS: insufficient_evidence
    CAUSE: why the provided evidence is not enough

Legacy ``bugfix-v1`` JSON outputs are still accepted by ``parse_fix_proposal`` for backwards
compatibility with saved caches. Malformed output is treated strictly as a failure
(``status="malformed"``, ``format_ok=False``), never silently repaired by guessing.

Cache keys include: model_id, revision, prompt_version, decoding settings, and evidence hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

from repoguard_v2.bugfix.types import BugCase, FixProposal

BUGFIX_PROMPT_VERSION = "bugfix-v2"
REQUIRED_FIX_KEYS = ("file", "function", "cause", "replacement_code")

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_HEADER_RE = re.compile(r"^(STATUS|FILE|FUNCTION|CAUSE)\s*:\s*(.*)$", re.IGNORECASE)


def bugfix_cache_key(
    model_id: str,
    revision: str,
    decoding: dict[str, Any],
    case_id: str,
    evidence_level: int,
    evidence_blob: str,
) -> str:
    payload = json.dumps(
        [
            BUGFIX_PROMPT_VERSION,
            model_id,
            revision,
            decoding,
            case_id,
            evidence_level,
            hashlib.sha256(evidence_blob.encode("utf-8")).hexdigest()[:16],
        ],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def build_bugfix_messages(
    bug_report: str,
    code_context: str,
    related_context: str = "",
    test_output: str = "",
    user_answer: str = "",
) -> list[dict[str, str]]:
    """Build chat messages for a given evidence level (L0-L3) using tagged output format."""
    system = (
        "You are RepoGuard, a careful Python bug-fixing assistant.\n"
        "Respond using ONLY this exact tagged format (do NOT use JSON):\n\n"
        "STATUS: fix\n"
        "FILE: <relative path to python file>\n"
        "FUNCTION: <exact target function or Class.method name>\n"
        "CAUSE: <one-line root cause>\n"
        "```python\n"
        "<single complete replacement def or async def block>\n"
        "```\n\n"
        "Rules:\n"
        "1. Inside the ```python block, output ONLY the single complete target `def` or `async def` "
        "(keeping its original name, signature, and any nested helpers inside it). "
        "Do NOT include top-level `import` statements, class wrappers, tests, or single-line snippets.\n"
        "2. If the provided evidence is NOT enough to identify and fix the bug reliably, respond ONLY with:\n"
        "STATUS: insufficient_evidence\n"
        "CAUSE: <one-line reason>\n"
        "3. Do not write any prose before or after the format."
    )
    parts = [f"Bug report:\n{bug_report.strip()}"]
    if code_context.strip():
        parts.append(f"Primary code:\n{code_context.strip()}")
    if related_context.strip():
        parts.append(f"Related code:\n{related_context.strip()}")
    if test_output.strip():
        parts.append(f"Failing test output:\n{test_output.strip()}")
    if user_answer.strip():
        parts.append(f"Developer clarification:\n{user_answer.strip()}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def _parse_tagged_proposal(
    text: str,
    raw_text: str,
    prompt_tokens: int,
    completion_tokens: int,
    backend: str,
    mode: str,
) -> FixProposal | None:
    """Parse ``bugfix-v2`` tagged output. Returns None if text does not start with tagged headers."""
    lines = text.splitlines()
    headers: dict[str, str] = {}
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = True
            break
        m = _HEADER_RE.match(line.strip())
        if m:
            key = m.group(1).lower()
            if key not in headers:
                headers[key] = m.group(2).strip().strip("`")
    if "status" not in headers:
        return None

    status = headers["status"].lower()
    if status == "insufficient_evidence":
        return FixProposal(
            file=headers.get("file", ""),
            function=headers.get("function", ""),
            cause=headers.get("cause", ""),
            replacement_code="",
            status="insufficient_evidence",
            raw_text=raw_text,
            format_ok=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
            mode=mode,
        )
    if status != "fix":
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error=f"Unknown STATUS '{status}'", prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, backend=backend, mode=mode)

    missing_hdr = [k for k in ("file", "function", "cause") if not headers.get(k)]
    code_match = _PY_FENCE_RE.search(text)
    code = code_match.group(1).strip("\r\n") if code_match else ""
    if missing_hdr or not code.strip():
        missing = list(missing_hdr)
        if not code.strip():
            missing.append("python code block")
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error=f"Missing or empty required section(s): {', '.join(missing)}",
                           prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                           backend=backend, mode=mode)

    return FixProposal(
        file=headers["file"],
        function=headers["function"],
        cause=headers["cause"],
        replacement_code=code + "\n",
        status="fix",
        raw_text=raw_text,
        format_ok=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        backend=backend,
        mode=mode,
    )


def parse_fix_proposal(
    raw_text: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    backend: str = "",
    mode: str = "",
) -> FixProposal:
    """Strictly parse a ``bugfix-v2`` tagged proposal (or legacy ``bugfix-v1`` JSON)."""
    if not raw_text or not raw_text.strip():
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error="Empty model output", prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, backend=backend, mode=mode)

    text = raw_text.strip()
    tagged = _parse_tagged_proposal(text, raw_text, prompt_tokens, completion_tokens, backend, mode)
    if tagged is not None:
        return tagged

    # Legacy JSON fallback (for reading bugfix-v1 cached outputs)
    candidate = text
    m = _FENCE_RE.search(text)
    if m:
        candidate = m.group(1)
    elif not text.startswith("{"):
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error="Output does not match tagged or JSON format",
                           prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                           backend=backend, mode=mode)

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error=f"Invalid JSON: {exc.msg}", prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, backend=backend, mode=mode)

    if not isinstance(data, dict):
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error="JSON root is not an object", prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, backend=backend, mode=mode)

    status = data.get("status", "fix")
    if status == "insufficient_evidence":
        return FixProposal(
            file=str(data.get("file", "")),
            function=str(data.get("function", "")),
            cause=str(data.get("cause", "")),
            replacement_code="",
            status="insufficient_evidence",
            raw_text=raw_text,
            format_ok=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=backend,
            mode=mode,
        )
    if status != "fix":
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error=f"Unknown status '{status}'", prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, backend=backend, mode=mode)

    missing = [k for k in REQUIRED_FIX_KEYS if not isinstance(data.get(k), str) or not data.get(k, "").strip()]
    if missing:
        return FixProposal("", "", "", "", status="malformed", raw_text=raw_text, format_ok=False,
                           format_error=f"Missing or empty required field(s): {', '.join(missing)}",
                           prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                           backend=backend, mode=mode)

    return FixProposal(
        file=data["file"].strip(),
        function=data["function"].strip(),
        cause=data["cause"].strip(),
        replacement_code=data["replacement_code"],
        status="fix",
        raw_text=raw_text,
        format_ok=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        backend=backend,
        mode=mode,
    )


class BugFixGenerator(Protocol):
    model_id: str
    revision: str
    decoding: dict[str, Any]

    def propose(self, messages: list[dict[str, str]], case: BugCase, level: int) -> FixProposal: ...


class CachedBugFixGenerator:
    """JSONL cache keyed by (model_id, revision, prompt_version, decoding, case, level, evidence)."""

    def __init__(
        self,
        cache_path: Path,
        model_id: str,
        revision: str,
        decoding: dict[str, Any],
        inner: BugFixGenerator | None = None,
    ) -> None:
        self.cache_path = cache_path
        self.model_id = model_id
        self.revision = revision
        self.decoding = decoding
        self.inner = inner
        self.store: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.store[rec["key"]] = rec

    def propose(self, messages: list[dict[str, str]], case: BugCase, level: int) -> FixProposal:
        blob = json.dumps(messages, sort_keys=True)
        key = bugfix_cache_key(self.model_id, self.revision, self.decoding, case.case_id, level, blob)
        if key in self.store:
            return FixProposal.from_json(self.store[key]["proposal"])
        if self.inner is None:
            raise KeyError(
                f"No cached bug-fix output for key={key} model={self.model_id}@{self.revision} "
                f"case={case.case_id} level={level}"
            )
        prop = self.inner.propose(messages, case, level)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "key": key,
            "model_id": self.model_id,
            "revision": self.revision,
            "prompt_version": BUGFIX_PROMPT_VERSION,
            "decoding": self.decoding,
            "case_id": case.case_id,
            "level": level,
            "proposal": prop.to_json(),
        }
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        self.store[key] = rec
        return prop


class SimulatedBugFixLLM:
    """Offline deterministic stand-in for pipeline smoke testing ONLY.

    NEVER report numbers from this backend as real LLM results.
    """

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.model_id = "simulated-bugfix-llm-v1"
        self.revision = "offline-mock"
        self.decoding = {"temperature": 0.0, "seed": seed}

    def propose(self, messages: list[dict[str, str]], case: BugCase, level: int) -> FixProposal:
        digest = int(hashlib.sha256(f"{self.seed}:{case.case_id}:{level}".encode()).hexdigest()[:8], 16)
        bucket = (digest % 100) / 100.0
        # Realistic-ish rough progression across evidence levels for testing controller logic:
        # L0 (no code): usually fails or refuses
        # L1 (code only): ~25% fix, some wrong/malformed
        # L2 (code + test): ~55% fix
        # L3 (+ user answer): ~70% fix
        fix_prob = {0: 0.05, 1: 0.25, 2: 0.55, 3: 0.70}.get(level, 0.25)
        malformed_prob = 0.08
        if bucket < malformed_prob:
            return parse_fix_proposal("Sorry, I think the bug is in that function somewhere.", 180, 30, self.model_id, f"L{level}")
        if level == 0 and bucket < 0.45:
            raw = "STATUS: insufficient_evidence\nCAUSE: Need code and test output."
            return parse_fix_proposal(raw, 120, 25, self.model_id, f"L{level}")
        if bucket < fix_prob + malformed_prob:
            raw = (
                "STATUS: fix\n"
                f"FILE: {case.file}\n"
                f"FUNCTION: {case.symbol}\n"
                f"CAUSE: [SIMULATED] Reverted mutation ({case.mutation_type}).\n"
                "```python\n"
                f"{case.original_func_code}\n"
                "```"
            )
            return parse_fix_proposal(raw, 250 + 120 * level, 90, self.model_id, f"L{level}")
        raw = (
            "STATUS: fix\n"
            f"FILE: {case.file}\n"
            f"FUNCTION: {case.symbol}\n"
            "CAUSE: [SIMULATED] Incorrect patch attempt (leaves bug intact).\n"
            "```python\n"
            f"{case.mutated_func_code}\n"
            "```"
        )
        return parse_fix_proposal(raw, 250 + 120 * level, 90, self.model_id, f"L{level}")
