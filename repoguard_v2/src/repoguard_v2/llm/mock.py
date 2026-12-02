"""SimulatedCodeLLM: a deterministic, rule-based stand-in for the code LLM.

PURPOSE AND HONESTY NOTE
This is NOT a language model. It exists so the whole pipeline (generation -> claims ->
verification -> risk features -> controller -> reward) can be built, tested and studied
without a GPU. Every result produced with it is labelled ``generator=simulated``.

It imitates three behaviours of real LLMs that matter for this research:

* Direct mode (no evidence): it has no repository access and *guesses* from the question
  text (e.g. a dotted name ``pkg.mod.Cls`` -> ``pkg/mod.py``). Guesses are sometimes right
  and often wrong, and it rarely refuses: the classic confident hallucination.
* Evidence mode: it reads the passages it is given. If a passage defines the asked symbol it
  states facts taken from that passage (file, signature, imports, calls); this is right only
  when retrieval was right. If only a *similar* symbol is present, it sometimes conflates
  the two (``near_miss_confusion``), producing a claim the verifier should refute.
  Otherwise it answers ``insufficient_evidence``.
* Format errors: a configurable share of outputs are prose instead of JSON, exercising the
  fallback claim extractor.

All "random" choices use ``stable_unit`` hashes of the question, so outputs are reproducible.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
import textwrap

from repoguard_v2.analysis import analyse
from repoguard_v2.seeding import stable_unit
from repoguard_v2.types import Chunk, Claim, ClaimType, Evidence

COMMON_PARAMS = ["value", "timeout", "name", "key", "default", "data", "callback", "options"]


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _symbol_match(chunk: Chunk, ref: str) -> bool:
    if not chunk.symbol:
        return False
    ref = ref.strip("`").removesuffix("()")
    return chunk.symbol == ref or chunk.symbol.endswith("." + ref)


def _signature_params(header: str) -> list[str]:
    m = re.search(r"# signature: ((?:async\s+)?def .*)", header)
    if not m:
        return []
    sig = m.group(1).rstrip()
    sig = sig if sig.endswith(":") else sig + ":"
    try:
        fn = ast.parse(sig.replace("async def", "def", 1) + " pass").body[0]
    except SyntaxError:
        return []
    a = fn.args
    names = [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
    names += [x.arg for x in (a.vararg, a.kwarg) if x]
    return [n for n in names if n not in ("self", "cls")]


def _calls_in(text: str) -> list[str]:
    try:
        tree = ast.parse(textwrap.dedent(text))
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            try:
                out.append(ast.unparse(node.func))
            except Exception:  # noqa: BLE001
                continue
    return list(dict.fromkeys(o for o in out if re.fullmatch(r"[\w.]+", o)))


def _imports_in(text: str) -> list[tuple[str, str]]:
    out = []
    for line in text.splitlines():
        try:
            node = ast.parse(line.strip()).body[0] if line.strip().startswith(("import ", "from ")) else None
        except SyntaxError:
            continue
        if isinstance(node, ast.ImportFrom):
            out += [("." * node.level + (node.module or ""), a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            out += [("", a.name) for a in node.names]
    return out


class SimulatedCodeLLM:
    name = "simulated-code-llm-v1"

    def __init__(self, format_error_rate: float = 0.1, near_miss_confusion: float = 0.5) -> None:
        self.format_error_rate = format_error_rate
        self.near_miss_confusion = near_miss_confusion

    # ------------------------------------------------------------------ public API
    def complete(self, question: str, repo: str, evidence: list[Evidence] | None,
                 prompt_text: str) -> tuple[str, int, int]:
        """Return (raw_text, prompt_tokens, completion_tokens)."""
        status, answer, claims = (self._evidence_answer(question, evidence) if evidence is not None
                                  else self._direct_answer(question, repo))
        mode = "direct" if evidence is None else "evidence"
        if stable_unit("format", question, mode) < self.format_error_rate:
            raw = self._as_prose(status, answer, claims)
        else:
            raw = json.dumps({"status": status, "answer": answer,
                              "claims": [c.to_json() for c in claims]})
        return raw, _approx_tokens(prompt_text), _approx_tokens(raw)

    # ------------------------------------------------------------------ behaviours
    def _direct_answer(self, question: str, repo: str) -> tuple[str, str, list[Claim]]:
        qa = analyse(question)
        if qa.runtime_cue and stable_unit("runtime", question) < 0.5:
            return "insufficient_evidence", "That depends on runtime state I cannot see.", []
        if not qa.symbols:
            if qa.files:
                return "answer", f"The file is {qa.files[0]}.", [Claim(ClaimType.FILE_EXISTS, file=qa.files[0])]
            return "answer", "It is handled in the package initialiser.", [
                Claim(ClaimType.FILE_EXISTS, file=f"{repo.replace('-', '_').removeprefix('python_')}/__init__.py")]
        ref = qa.symbols[0]
        parts = ref.split(".")
        mod_parts = [p for p in parts[:-1] if not p[:1].isupper()]
        pkg = repo.replace("-", "_").removeprefix("python_")
        guess = "/".join(mod_parts) + ".py" if len(mod_parts) > 1 else f"{mod_parts[0] if mod_parts else pkg}/__init__.py"
        if qa.files:
            guess = qa.files[0]  # direct mode trusts the premise of the question
        if qa.intent == "parameter":
            p = COMMON_PARAMS[int(stable_unit("param", question) * len(COMMON_PARAMS))]
            return "answer", f"`{ref}` accepts `{p}`.", [Claim(ClaimType.HAS_PARAMETER, symbol=ref, parameter=p)]
        if qa.intent in ("calls", "callers"):
            other = f"{parts[-1]}_impl"
            c = (Claim(ClaimType.CALLS, symbol=ref, callee=other) if qa.intent == "calls"
                 else Claim(ClaimType.CALLS, symbol=other, callee=ref))
            return "answer", f"`{c.symbol}` calls `{c.callee}`.", [c]
        if qa.intent == "import":
            return "answer", f"It imports `{ref}`.", [Claim(ClaimType.IMPORTS, file=guess, name=parts[-1])]
        return "answer", f"`{ref}` is defined in `{guess}`.", [Claim(ClaimType.DEFINED_IN, symbol=ref, file=guess)]

    def _evidence_answer(self, question: str, evidence: list[Evidence]) -> tuple[str, str, list[Claim]]:
        qa = analyse(question)
        chunks = [e for e in evidence]
        if qa.runtime_cue:
            return "insufficient_evidence", "The repository cannot tell runtime state.", []
        if not qa.symbols:
            if qa.files and any(e.chunk.file == qa.files[0] for e in chunks):
                e = next(e for e in chunks if e.chunk.file == qa.files[0])
                return "answer", f"`{qa.files[0]}` exists.", [Claim(ClaimType.FILE_EXISTS, file=qa.files[0], evidence_id=e.evidence_id)]
            return self._path_question(question, chunks)
        ref = qa.symbols[0]

        if qa.intent == "callers":
            tail = ref.split(".")[-1]
            claims = [Claim(ClaimType.CALLS, symbol=e.chunk.symbol, callee=ref, evidence_id=e.evidence_id)
                      for e in chunks if e.chunk.symbol and not _symbol_match(e.chunk, ref)
                      and any(c.split(".")[-1] == tail for c in _calls_in(e.chunk.text))]
            if claims:
                return "answer", f"`{ref}` is called by " + ", ".join(f"`{c.symbol}`" for c in claims) + ".", claims
            return "insufficient_evidence", f"No passage calls `{ref}`.", []

        if qa.intent == "import":
            target = qa.files[0] if qa.files else None
            mods = [m for m in qa.symbols if "." in m] + [m for m in qa.symbols]
            for e in chunks:
                if e.chunk.kind != "module" or (target and e.chunk.file != target):
                    continue
                found = [(m, n) for m, n in _imports_in(e.chunk.text) if any(m.endswith(x) or n == x for x in mods)]
                if found:
                    claims = [Claim(ClaimType.IMPORTS, file=e.chunk.file, name=n, module=m or None,
                                    evidence_id=e.evidence_id) for m, n in found if not m.startswith(".")]
                    if claims:
                        return "answer", f"`{e.chunk.file}` imports " + ", ".join(f"`{c.name}`" for c in claims) + ".", claims
            return "insufficient_evidence", "The passages do not show that import.", []

        match = next((e for e in chunks if _symbol_match(e.chunk, ref)), None)
        if match is None:
            return self._near_miss_or_refuse(question, ref, chunks)
        c = match.chunk
        if qa.files and c.file != qa.files[0] and qa.files[0] not in c.file:
            # premise names a different file than where the symbol actually is
            if stable_unit("premise", question) < 0.5:
                return "answer", f"`{ref}` is defined in `{qa.files[0]}`.", [
                    Claim(ClaimType.DEFINED_IN, symbol=ref, file=qa.files[0], evidence_id=match.evidence_id)]
            return "insufficient_evidence", f"`{ref}` is not in `{qa.files[0]}`.", []
        if qa.intent == "parameter":
            params = _signature_params(c.header)
            if not params:
                return "insufficient_evidence", "The signature is not shown.", []
            return "answer", f"`{ref}` accepts " + ", ".join(f"`{p}`" for p in params) + ".", [
                Claim(ClaimType.HAS_PARAMETER, symbol=ref, parameter=p, evidence_id=match.evidence_id) for p in params]
        if qa.intent == "calls":
            callees = _calls_in(c.text)[:4]
            if not callees:
                return "insufficient_evidence", "No calls visible.", []
            return "answer", f"`{ref}` calls " + ", ".join(f"`{x}`" for x in callees) + ".", [
                Claim(ClaimType.CALLS, symbol=ref, callee=x, evidence_id=match.evidence_id) for x in callees]
        return "answer", f"`{ref}` is defined in `{c.file}` (line {c.start_line}).", [
            Claim(ClaimType.DEFINED_IN, symbol=ref, file=c.file, evidence_id=match.evidence_id)]

    def _near_miss_or_refuse(self, question: str, ref: str, chunks: list[Evidence]) -> tuple[str, str, list[Claim]]:
        tail = ref.split(".")[-1].lower()
        best, ratio = None, 0.0
        for e in chunks:
            if e.chunk.symbol:
                r = difflib.SequenceMatcher(None, tail, e.chunk.symbol.split(".")[-1].lower()).ratio()
                if r > ratio:
                    best, ratio = e, r
        if best is not None and ratio >= 0.75 and stable_unit("confuse", question) < self.near_miss_confusion:
            # conflates the asked (non-existent) name with a similar real one
            return "answer", f"`{ref}` is defined in `{best.chunk.file}`.", [
                Claim(ClaimType.DEFINED_IN, symbol=ref, file=best.chunk.file, evidence_id=best.evidence_id)]
        return "insufficient_evidence", f"None of the passages define `{ref}`.", []

    def _path_question(self, question: str, chunks: list[Evidence]) -> tuple[str, str, list[Claim]]:
        low = question.lower()
        if "initializer" in low or "__init__" in low:
            init = next((e for e in chunks if e.chunk.file.endswith("__init__.py")), None)
            if init:
                return "answer", f"The path is `{init.chunk.file}`.", [
                    Claim(ClaimType.FILE_EXISTS, file=init.chunk.file, evidence_id=init.evidence_id)]
        return "insufficient_evidence", "The passages do not answer this.", []

    @staticmethod
    def _as_prose(status: str, answer: str, claims: list[Claim]) -> str:
        if status != "answer":
            return "ABSTAIN\n" + answer
        sentences = []
        for c in claims:
            if c.type == ClaimType.DEFINED_IN:
                sentences.append(f"The `{c.symbol}` can be found in `{c.file}`.")
            elif c.type == ClaimType.HAS_PARAMETER:
                sentences.append(f"`{c.symbol}` accepts a `{c.parameter}` parameter.")
            elif c.type == ClaimType.CALLS:
                sentences.append(f"`{c.symbol}` calls `{c.callee}`.")
            elif c.type == ClaimType.IMPORTS:
                sentences.append(f"`{c.file}` imports `{c.name}`" + (f" from `{c.module}`." if c.module else "."))
            elif c.type == ClaimType.FILE_EXISTS:
                sentences.append(f"The relative path is `{c.file}`.")
        return " ".join(sentences) or answer
