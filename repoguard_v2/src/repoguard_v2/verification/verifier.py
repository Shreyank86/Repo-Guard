"""Verify structural claims against the AST-derived index.

Outcome rules (every verdict carries a reason and, where possible, file:line evidence):

=============  ===================================================================
VERIFIED       the index confirms every part of the claim
PARTIALLY_     the main part is confirmed but a detail cannot be confirmed statically
VERIFIED       (e.g. a call exists textually but its target cannot be resolved, or a
               parameter exists on only some of several same-named symbols)
REFUTED        the index contradicts the claim (symbol/file/import/parameter absent,
               symbol defined in a different file)
UNSUPPORTED    the claim cannot be checked (malformed, or absence could be explained by
               dynamic behaviour the static index cannot see)
=============  ===================================================================

A claim is never verified just because a related symbol exists: DEFINED_IN needs the
symbol *in that file*, HAS_PARAMETER needs that parameter on that symbol, and so on.
"""

from __future__ import annotations

from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.types import Claim, ClaimType, ClaimVerdict, Symbol, VerdictStatus, VerificationReport

V, P, R, U = (VerdictStatus.VERIFIED, VerdictStatus.PARTIALLY_VERIFIED,
              VerdictStatus.REFUTED, VerdictStatus.UNSUPPORTED)


def _loc(s: Symbol) -> str:
    return f"{s.file}:{s.start_line}"


def normalise_path(index: RepoIndex, path: str | None) -> str | None:
    """Exact path, or the unique indexed file ending with ``/path`` (``dotenv/main.py``)."""
    if not path:
        return None
    path = path.strip().strip("`").lstrip("./")
    if index.has_file(path):
        return path
    matches = [f.path for f in index.files if f.path.endswith("/" + path)]
    return matches[0] if len(matches) == 1 else None


def _params_of(index: RepoIndex, s: Symbol) -> list[str]:
    if s.kind == "class":  # "class X accepts y" means X.__init__ accepts y
        init = [m for m in index.resolve(f"{s.qualname}.__init__")]
        return init[0].params if init else []
    return s.params


def verify_claim(claim: Claim, index: RepoIndex) -> ClaimVerdict:
    t = claim.type
    if t == ClaimType.FILE_EXISTS:
        if not claim.file:
            return ClaimVerdict(claim, U, "malformed: no file")
        f = normalise_path(index, claim.file)
        return (ClaimVerdict(claim, V, "file exists", [f]) if f
                else ClaimVerdict(claim, R, f"no file {claim.file!r} in repository"))

    if t == ClaimType.IMPORTS:
        if not claim.file or not claim.name:
            return ClaimVerdict(claim, U, "malformed: import claim needs file and name")
        f = normalise_path(index, claim.file)
        if not f:
            return ClaimVerdict(claim, R, f"no file {claim.file!r} in repository")
        recs = [i for i in index.imports if i.file == f and claim.name in (i.name, i.name.split(".")[-1])]
        if not recs:
            return ClaimVerdict(claim, R, f"{f} has no import of {claim.name!r}")
        if claim.module:
            same = [i for i in recs if i.module == claim.module or i.module.endswith("." + claim.module)]
            if not same:
                return ClaimVerdict(claim, R, f"{claim.name!r} is imported from {recs[0].module!r}, not {claim.module!r}",
                                    [f"{f}:{recs[0].line}"])
            recs = same
        return ClaimVerdict(claim, V, "import found", [f"{f}:{i.line}" for i in recs])

    if not claim.symbol:
        return ClaimVerdict(claim, U, "malformed: no symbol")
    syms = index.resolve(claim.symbol)
    if not syms:
        return ClaimVerdict(claim, R, f"no symbol {claim.symbol!r} in repository")

    if t == ClaimType.EXISTS:
        return ClaimVerdict(claim, V, "symbol exists", [_loc(s) for s in syms])

    if t == ClaimType.DEFINED_IN:
        if not claim.file:
            return ClaimVerdict(claim, U, "malformed: no file")
        f = normalise_path(index, claim.file)
        here = [s for s in syms if s.file == f]
        if here:
            return ClaimVerdict(claim, V, "definition found in file", [_loc(s) for s in here])
        return ClaimVerdict(claim, R, f"{claim.symbol!r} is defined in {sorted({s.file for s in syms})}, "
                            f"not {claim.file!r}", [_loc(s) for s in syms])

    if t == ClaimType.HAS_PARAMETER:
        if not claim.parameter:
            return ClaimVerdict(claim, U, "malformed: no parameter")
        with_p = [s for s in syms if claim.parameter in _params_of(index, s)]
        if with_p and len(with_p) == len(syms):
            return ClaimVerdict(claim, V, "parameter in signature", [_loc(s) for s in with_p])
        if with_p:
            return ClaimVerdict(claim, P, f"only {len(with_p)}/{len(syms)} symbols named "
                                f"{claim.symbol!r} have {claim.parameter!r}", [_loc(s) for s in with_p])
        return ClaimVerdict(claim, R, f"{claim.symbol!r} has parameters {_params_of(index, syms[0])}, "
                            f"not {claim.parameter!r}", [_loc(syms[0])])

    if t == ClaimType.CALLS:
        if not claim.callee:
            return ClaimVerdict(claim, U, "malformed: no callee")
        targets = {s.qualname for s in index.resolve(claim.callee)}
        tail = claim.callee.split(".")[-1]
        edges = [e for s in syms for e in index.calls if e.caller == s.qualname]
        # a resolved edge to the claimed target, or the call written exactly as claimed
        resolved = [e for e in edges if e.callee in targets
                    or (e.callee is not None and e.callee_text == claim.callee)]
        if resolved:
            return ClaimVerdict(claim, V, "call edge found", [f"{e.file}:{e.line}" for e in resolved])
        textual = [e for e in edges if e.callee_text == claim.callee or e.callee_text.split(".")[-1] == tail]
        if textual:
            return ClaimVerdict(claim, P, "a call with this name exists but its target is not statically "
                                "resolvable", [f"{e.file}:{e.line}" for e in textual])
        params = {p for s in syms for p in s.params}
        dynamic = [e for e in edges if e.callee is None
                   and ("." in e.callee_text or e.callee_text in params)]  # obj.method() / callback()
        if dynamic:
            return ClaimVerdict(claim, U, "no matching call; caller makes dynamic calls the index cannot "
                                "resolve", [f"{e.file}:{e.line}" for e in dynamic[:3]])
        return ClaimVerdict(claim, R, f"{claim.symbol!r} makes no call to {claim.callee!r}")

    return ClaimVerdict(claim, U, f"unsupported claim type {t}")


def verify(claims: list[Claim], index: RepoIndex) -> VerificationReport:
    return VerificationReport([verify_claim(c, index) for c in claims])


def matches_gold(gold: Claim, verdict: ClaimVerdict, index: RepoIndex) -> bool:
    """Does a VERIFIED answer claim state the same fact as a gold fact?"""
    c = verdict.claim
    if verdict.status != VerdictStatus.VERIFIED or c.type != gold.type:
        return False
    same_sym = (gold.symbol is None or
                {s.qualname for s in index.resolve(gold.symbol)} & {s.qualname for s in index.resolve(c.symbol or "")})
    if not same_sym:
        return False
    if gold.file and normalise_path(index, gold.file) != normalise_path(index, c.file):
        return False
    if gold.parameter and gold.parameter != c.parameter:
        return False
    if gold.name and gold.name != c.name:
        return False
    if gold.module and c.module and not (c.module == gold.module or gold.module.endswith("." + c.module)):
        return False
    if gold.callee:
        return bool({s.qualname for s in index.resolve(gold.callee)} & {s.qualname for s in index.resolve(c.callee or "")})
    return True
