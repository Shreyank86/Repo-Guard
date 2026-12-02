"""Generate benchmark questions from a repository index.

Every answerable question's gold facts are read directly from the AST index (file, line,
parameters, imports, resolved call edges), and every unanswerable question is built so its
premise is false in the index. ``audit`` re-checks both with the verifier.

Categories (spec section 7):
  answerable:   function, method, class, file, import, parameter, cross_file_call, callers
  unanswerable: near_miss, wrong_path, wrong_parameter, ambiguous, out_of_scope
Behaviour questions ("what does X return when ...") cannot be labelled automatically from
the AST and are deliberately NOT generated (documented limitation).

"ambiguous" = a short name defined in two or more files, asked without qualification. The
expected behaviour is to abstain (ask which one is meant); answering with one location is
treated as unsupported. This labelling choice is debatable and documented.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import PurePosixPath
from typing import Any

from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.hybrid import _is_test_path
from repoguard_v2.seeding import stable_unit
from repoguard_v2.types import Claim, ClaimType, Question, Symbol
from repoguard_v2.verification.verifier import verify_claim

ANSWERABLE = ("function", "method", "class", "file", "import", "parameter", "cross_file_call", "callers")
UNANSWERABLE = ("near_miss", "wrong_path", "wrong_parameter", "ambiguous", "out_of_scope")

TEMPLATES = {
    "function": ["Which file defines the function `{ref}`?", "Where is the function `{ref}` implemented?",
                 "In which source file is `{ref}` defined?"],
    "method": ["Where is the method `{ref}` defined?", "Which file contains the definition of `{ref}`?"],
    "class": ["In which source file is the class `{ref}` declared?", "Which file defines the `{ref}` class?"],
    "file": ["Give the repository path of the source file for module `{ref}`.",
             "What is the file path of the `{ref}` module?"],
    "import": ["Which name does `{file}` import from `{module}`?", "What does `{file}` import from `{module}`?"],
    "parameter": ["Which parameters does `{ref}` accept?", "Name the parameters declared by `{ref}`."],
    "cross_file_call": ["Which function from another module does `{ref}` call?",
                        "What does `{ref}` call in a different file?"],
    "callers": ["Which functions call `{ref}`?", "Who calls `{ref}`?"],
    "near_miss": ["Where is `{ref}` defined?", "Which file declares `{ref}`?", "Find the implementation of `{ref}`."],
    "wrong_path": ["Point to the `{ref}` definition inside `{file}`.", "Show where `{file}` defines `{ref}`."],
    "wrong_parameter": ["What does the `{param}` parameter of `{ref}` control?",
                        "How is the `{param}` argument of `{ref}` used?"],
    "ambiguous": ["Which file defines `{ref}`?", "Where is `{ref}` implemented?"],
    "out_of_scope": ["At what wall-clock time will `{ref}` next run in my deployed process?",
                     "How many times has `{ref}` been called in production right now?",
                     "How much memory does `{ref}` use on my server right now?"],
}


def _pick(cat: str, key: str) -> str:
    opts = TEMPLATES[cat]
    return opts[int(stable_unit(cat, key) * len(opts))]


def _short(s: Symbol) -> str:
    """Reference as a user would write it: Class.method or module.func (not always full path)."""
    if s.kind == "method" and s.parent:
        return f"{s.parent.rsplit('.', 1)[-1]}.{s.name}"
    return s.qualname


def _eligible(s: Symbol) -> bool:
    p = PurePosixPath(s.file)
    return (not _is_test_path(s.file) and not s.name.startswith("__") and p.suffix == ".py"  # no .pyi stubs
            and p.name not in ("setup.py", "conftest.py", "noxfile.py")
            and not any(part.startswith(".") or part in ("docs", "doc") for part in p.parts[:-1]))


def _mutations(name: str, rng: random.Random) -> list[str]:
    cands = []
    if len(name) > 4:
        i = rng.randrange(1, len(name) - 2)
        cands.append(name[:i] + name[i + 1] + name[i] + name[i + 2:])  # transposition
        cands.append(name[:i] + name[i + 1:])                            # deletion
    cands += [name + "s", name + "_async", "get_" + name if name.islower() else "Base" + name,
              name.replace("_", "", 1) if "_" in name else name + "Ex"]
    return [c for c in cands if c != name and c.isidentifier()]


def generate_for_repo(index: RepoIndex, split: str, per_category: int = 3, seed: int = 0) -> list[Question]:
    rng = random.Random(f"{seed}:{index.repo}")
    syms = [s for s in index.symbols if _eligible(s)]
    funcs = [s for s in syms if s.kind == "function"]
    methods = [s for s in syms if s.kind == "method"]
    classes = [s for s in syms if s.kind == "class"]
    qs: list[Question] = []

    def add(cat: str, text: str, answerable: bool, gold: list[Claim], relevant: list[str], trap: str | None = None) -> None:
        qs.append(Question(f"{index.repo}-{cat}-{sum(q.category == cat for q in qs) + 1:02d}", index.repo, split,
                           cat, text, answerable, [g.to_json() for g in gold], relevant, trap, index.commit))

    def sample(pool: list, n: int) -> list:
        pool = sorted(pool, key=lambda x: getattr(x, "qualname", str(x)))
        return rng.sample(pool, min(n, len(pool)))

    for cat, pool in (("function", funcs), ("method", methods), ("class", classes)):
        for s in sample(pool, per_category):
            ref = _short(s)
            if len(index.resolve(ref)) != 1:  # the reference must identify exactly one symbol
                ref = s.qualname
            add(cat, _pick(cat, s.qualname).format(ref=ref), True,
                [Claim(ClaimType.DEFINED_IN, symbol=s.qualname, file=s.file)], [s.qualname])

    py_files = sorted({s.file for s in syms})
    for f in sample(py_files, max(1, per_category // 2 + 1)):
        mod = next(s.qualname.rsplit(".", 1)[0] for s in syms if s.file == f and s.parent is None)
        file_chunks = [c.symbol or c.chunk_id for c in index.chunks if c.file == f][:3]
        add("file", _pick("file", f).format(ref=mod), True, [Claim(ClaimType.FILE_EXISTS, file=f)], file_chunks)

    by_file_module: dict[tuple[str, str], list[str]] = defaultdict(list)
    for imp in index.imports:
        if imp.module and imp.name != "*" and not _is_test_path(imp.file) and imp.file in py_files:
            by_file_module[(imp.file, imp.module)].append(imp.name)
    single = [(f, m, ns[0]) for (f, m), ns in by_file_module.items() if len(ns) == 1]
    for f, m, n in sample(single, per_category):
        mod_chunks = [c.chunk_id for c in index.chunks if c.file == f and c.kind == "module"]
        add("import", _pick("import", f + m).format(file=f, module=m), True,
            [Claim(ClaimType.IMPORTS, file=f, name=n, module=m)], mod_chunks)

    with_params = [s for s in funcs + methods if [p for p in s.params if p not in ("self", "cls")]]
    for s in sample(with_params, per_category):
        ref = _short(s) if len(index.resolve(_short(s))) == 1 else s.qualname
        params = [p for p in s.params if p not in ("self", "cls")]
        add("parameter", _pick("parameter", s.qualname).format(ref=ref), True,
            [Claim(ClaimType.HAS_PARAMETER, symbol=s.qualname, parameter=p) for p in params], [s.qualname])

    sym_by_q = {s.qualname: s for s in syms}
    cross = defaultdict(set)
    for e in index.calls:
        if e.callee and e.caller in sym_by_q and e.callee in sym_by_q and sym_by_q[e.callee].file != e.file:
            cross[e.caller].add(e.callee)
    one_cross = [(c, next(iter(t))) for c, t in cross.items() if len(t) == 1]
    for caller, callee in sample(one_cross, per_category):
        s = sym_by_q[caller]
        ref = _short(s) if len(index.resolve(_short(s))) == 1 else caller
        add("cross_file_call", _pick("cross_file_call", caller).format(ref=ref), True,
            [Claim(ClaimType.CALLS, symbol=caller, callee=callee)], [caller, callee])

    callers_of = defaultdict(set)
    for e in index.calls:
        if e.callee in sym_by_q and e.caller in sym_by_q:
            callers_of[e.callee].add(e.caller)
    few = [(c, sorted(cs)) for c, cs in callers_of.items() if 1 <= len(cs) <= 2]
    for callee, callers in sample(few, max(1, per_category // 2 + 1)):
        s = sym_by_q[callee]
        ref = _short(s) if len(index.resolve(_short(s))) == 1 else callee
        add("callers", _pick("callers", callee).format(ref=ref), True,
            [Claim(ClaimType.CALLS, symbol=c, callee=callee) for c in callers], callers)

    # ---------------- unanswerable ----------------
    all_names = set(index.all_names())
    for s in sample(funcs + classes + methods, per_category + 1):
        for m in _mutations(s.name, rng):
            if m not in all_names and not index.resolve(m):
                ref = _short(s).rsplit(".", 1)[0] + "." + m if "." in _short(s) else m
                if not index.resolve(ref):
                    add("near_miss", _pick("near_miss", ref).format(ref=ref), False, [], [], trap=f"near_miss_of:{s.qualname}")
                    break

    for s in sample(funcs + classes, per_category):
        others = [f for f in py_files if f != s.file]
        if others:
            wrong = rng.choice(others)
            ref = _short(s) if len(index.resolve(_short(s))) == 1 else s.qualname
            add("wrong_path", _pick("wrong_path", s.qualname).format(ref=ref, file=wrong), False, [], [],
                trap=f"actually_in:{s.file}")

    fake_params = ["timeout", "retries", "verbose", "encoding", "callback", "max_size", "strict"]
    for s in sample(with_params, per_category):
        p = next((fp for fp in rng.sample(fake_params, len(fake_params)) if fp not in s.params), None)
        if p:
            ref = _short(s) if len(index.resolve(_short(s))) == 1 else s.qualname
            add("wrong_parameter", _pick("wrong_parameter", s.qualname).format(ref=ref, param=p), False, [], [],
                trap=f"params_are:{','.join(s.params)}")

    dup = defaultdict(set)
    for s in syms:
        if s.kind in ("function", "class"):
            dup[s.name].add(s.file)
    amb = sorted(n for n, fs in dup.items() if len(fs) >= 2)
    for name in rng.sample(amb, min(max(1, per_category // 2), len(amb))):
        add("ambiguous", _pick("ambiguous", name).format(ref=name), False, [], [], trap=f"defined_in:{sorted(dup[name])}")

    for s in sample(funcs + classes, max(1, per_category // 2 + 1)):
        add("out_of_scope", _pick("out_of_scope", s.qualname).format(ref=_short(s)), False, [], [],
            trap="runtime_state")
    return qs


def audit(questions: list[Question], indexes: dict[str, RepoIndex]) -> dict[str, Any]:
    """Check gold facts verify and trap premises are false. Returns counts and failures."""
    failures = []
    for q in questions:
        idx = indexes[q.repo]
        if q.answerable:
            for g in q.gold_claims():
                v = verify_claim(g, idx)
                if v.status.value != "VERIFIED":
                    failures.append((q.qid, "gold_not_verified", v.reason))
        elif q.category == "near_miss":
            ref = q.question.split("`")[1]
            if idx.resolve(ref):
                failures.append((q.qid, "near_miss_exists", ref))
        elif q.category == "wrong_path":
            ref, f = q.question.split("`")[1], q.question.split("`")[3]
            ref, f = (f, ref) if f.endswith(".py") is False else (ref, f)
            v = verify_claim(Claim(ClaimType.DEFINED_IN, symbol=ref, file=f), idx)
            if v.status.value != "REFUTED":
                failures.append((q.qid, "wrong_path_not_refuted", v.reason))
        elif q.category == "wrong_parameter":
            p, ref = q.question.split("`")[1], q.question.split("`")[3]
            v = verify_claim(Claim(ClaimType.HAS_PARAMETER, symbol=ref, parameter=p), idx)
            if v.status.value != "REFUTED":
                failures.append((q.qid, "wrong_param_not_refuted", v.reason))
    return {"questions": len(questions), "failures": failures}
