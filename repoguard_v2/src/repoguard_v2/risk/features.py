"""The controller's state vector: 32 features in [0, 1].

Every feature is defined in FEATURE_SPEC with: group, when it becomes available, how it is
computed and why the controller needs it. Leakage rules:

* features are computed from the question text, the repository index, retrieved evidence
  and the generator's draft only; benchmark labels (answerable, gold facts, category, trap)
  are never inputs (tests/unit/test_risk.py checks this);
* a feature that depends on an action is 0 until that action has run, and a separate
  ``did_*`` flag tells the controller whether a 0 means "low" or "not measured yet".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from repoguard_v2.analysis import QuestionAnalysis
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.structured import best_near_match
from repoguard_v2.types import Evidence, GenerationOutput, VerdictStatus, VerificationReport

INTENTS = ("file", "parameter", "import", "calls", "callers")

# name: (group, available_after, definition, why it is needed)
FEATURE_SPEC: dict[str, tuple[str, str, str, str]] = {
    "has_named_symbol": ("question", "step0", "1 if the question names a code identifier", "questions without a target symbol are riskier"),
    "symbol_resolved": ("question", "step0", "share of named identifiers found in the symbol table", "non-existent symbols signal traps"),
    "symbol_ambiguous": ("question", "step0", "1 if a named symbol is defined in 2+ files", "ambiguous references need clarification"),
    "near_miss_similarity": ("question", "step0", "best name similarity of an unresolved symbol to a real one (0 if resolved)", "typo-like names are classic near-miss traps"),
    "has_named_file": ("question", "step0", "1 if the question names a file path", "availability flag for the next two features"),
    "named_file_exists": ("question", "step0", "1 if every named file exists in the index", "a missing file is a false premise"),
    "symbol_in_named_file": ("question", "step0", "1 if a resolved symbol is defined in a named file", "catches wrong-path premises"),
    "runtime_cue": ("question", "step0", "1 if the question asks about runtime state", "the repository cannot answer runtime questions"),
    **{f"intent_{i}": ("question", "step0", f"1 if question intent is '{i}'", "different intents have different base risk") for i in INTENTS},
    "unresolved_identifier_share": ("question", "step0", "share of identifiers that are neither symbols, parameters of a named symbol, files nor import names", "flags invented parameters/names"),
    "retr_top1": ("retrieval", "search", "fused score of the top evidence (RRF / max RRF)", "weak retrieval -> weak grounding"),
    "retr_margin": ("retrieval", "search", "top1 - top2 fused score", "a clear winner is more reliable"),
    "evidence_has_symbol": ("retrieval", "search", "1 if any evidence chunk defines a named symbol", "the answer's source is actually present"),
    "evidence_in_named_file": ("retrieval", "search", "1 if any evidence chunk comes from a named file", "premise support"),
    "method_agreement": ("retrieval", "search", "share of retrieval methods that scored the top chunk", "agreement across methods = consistency"),
    "evidence_count": ("retrieval", "search", "number of evidence chunks / 8", "more distinct context after INSPECT"),
    "draft_abstained": ("verification", "verify", "1 if the draft says insufficient_evidence", "the generator itself sees no answer"),
    "claim_count": ("verification", "verify", "min(claims, 5) / 5", "0 claims means nothing could be checked"),
    "verified_ratio": ("verification", "verify", "VERIFIED claims / claims", "direct support for the answer"),
    "refuted_any": ("verification", "verify", "1 if any claim is REFUTED", "strongest hallucination signal"),
    "uncertain_ratio": ("verification", "verify", "(PARTIAL + UNSUPPORTED) / claims", "claims the index could not confirm"),
    "format_ok": ("verification", "verify", "1 if the draft followed the JSON schema", "prose drafts have less reliable claims"),
    "did_search": ("progress", "always", "SEARCH has run", "tells a 0 retrieval feature from 'not measured'"),
    "did_inspect": ("progress", "always", "INSPECT has run", "same, for evidence_count"),
    "did_verify": ("progress", "always", "VERIFY has run for the current evidence", "same, for verification features"),
    "step_fraction": ("progress", "always", "steps taken / max steps", "the controller must finish before the step limit"),
    "tokens_used": ("resource", "always", "LLM tokens used / 4000 (clipped)", "token cost awareness"),
    "risk_lambda": ("resource", "always", "log(lambda/lambda_min)/log(lambda_max/lambda_min)", "the risk preference the policy must respect"),
}
FEATURE_NAMES = list(FEATURE_SPEC)
N_FEATURES = len(FEATURE_NAMES)


@dataclass
class EpisodeState:
    question_feats: dict[str, float]
    retrieval_feats: dict[str, float] = field(default_factory=dict)
    verification_feats: dict[str, float] = field(default_factory=dict)
    did_search: bool = False
    did_inspect: bool = False
    did_verify: bool = False
    step: int = 0
    tokens: int = 0
    risk_lambda: float = 1.0


def question_features(qa: QuestionAnalysis, index: RepoIndex) -> dict[str, float]:
    resolved = {ref: index.resolve(ref) for ref in qa.symbols}
    n_sym = len(qa.symbols)
    near = 0.0
    for ref, hits in resolved.items():
        if not hits:
            near = max(near, best_near_match(index, ref)[1])
    files_exist = [index.has_file(f) or any(x.path.endswith("/" + f) for x in index.files) for f in qa.files]
    sym_files = {s.file for hits in resolved.values() for s in hits}
    in_named = any(f in sym_files or any(sf.endswith("/" + f) for sf in sym_files) for f in qa.files)
    params = {p for hits in resolved.values() for s in hits for p in s.params}
    import_names = {i.name for i in index.imports} | {i.module for i in index.imports}
    unresolved = [ref for ref, hits in resolved.items()
                  if not hits and ref not in params and ref not in import_names
                  and not any(ref.startswith(m + ".") or m.endswith("." + ref) for m in import_names if m)]
    out = {
        "has_named_symbol": float(n_sym > 0),
        "symbol_resolved": sum(bool(h) for h in resolved.values()) / n_sym if n_sym else 0.0,
        "symbol_ambiguous": float(any(len({s.file for s in h}) > 1 for h in resolved.values())),
        "near_miss_similarity": round(near, 4),
        "has_named_file": float(bool(qa.files)),
        "named_file_exists": float(bool(qa.files) and all(files_exist)),
        "symbol_in_named_file": float(in_named),
        "runtime_cue": float(qa.runtime_cue),
        **{f"intent_{i}": float(qa.intent == i) for i in INTENTS},
        "unresolved_identifier_share": len(unresolved) / n_sym if n_sym else 0.0,
    }
    return out


def retrieval_features(evidence: list[Evidence], qa: QuestionAnalysis, index: RepoIndex, n_methods: int) -> dict[str, float]:
    if not evidence:
        return {"retr_top1": 0.0, "retr_margin": 0.0, "evidence_has_symbol": 0.0,
                "evidence_in_named_file": 0.0, "method_agreement": 0.0, "evidence_count": 0.0}
    scores = [e.score for e in evidence]
    targets = {s.qualname for ref in qa.symbols for s in index.resolve(ref)}
    top = evidence[0]
    return {
        "retr_top1": scores[0],
        "retr_margin": scores[0] - (scores[1] if len(scores) > 1 else 0.0),
        "evidence_has_symbol": float(any(e.chunk.symbol in targets for e in evidence)),
        "evidence_in_named_file": float(any(e.chunk.file == f or e.chunk.file.endswith("/" + f)
                                            for e in evidence for f in qa.files)),
        "method_agreement": sum(v > 0 for v in top.method_scores.values()) / max(1, n_methods),
        "evidence_count": min(1.0, len(evidence) / 8),
    }


def verification_features(gen: GenerationOutput, report: VerificationReport) -> dict[str, float]:
    n = report.n_claims
    uncertain = report.count(VerdictStatus.PARTIALLY_VERIFIED) + report.count(VerdictStatus.UNSUPPORTED)
    return {
        "draft_abstained": float(gen.status == "insufficient_evidence"),
        "claim_count": min(n, 5) / 5,
        "verified_ratio": report.verified_ratio(),
        "refuted_any": float(report.count(VerdictStatus.REFUTED) > 0),
        "uncertain_ratio": uncertain / n if n else 0.0,
        "format_ok": float(gen.format_ok),
    }


def lambda_norm(lam: float, lmin: float, lmax: float) -> float:
    return float(np.clip(math.log(lam / lmin) / math.log(lmax / lmin), 0.0, 1.0))


def to_vector(st: EpisodeState, max_steps: int, lmin: float, lmax: float) -> np.ndarray:
    vals = {**{k: 0.0 for k in FEATURE_NAMES}, **st.question_feats}
    if st.did_search:
        vals.update(st.retrieval_feats)
    if st.did_verify:
        vals.update(st.verification_feats)
    vals.update({
        "did_search": float(st.did_search), "did_inspect": float(st.did_inspect),
        "did_verify": float(st.did_verify), "step_fraction": st.step / max_steps,
        "tokens_used": min(1.0, st.tokens / 4000), "risk_lambda": lambda_norm(st.risk_lambda, lmin, lmax),
    })
    v = np.array([vals[k] for k in FEATURE_NAMES], dtype=np.float32)
    assert v.shape == (N_FEATURES,) and np.all((v >= 0) & (v <= 1)), dict(zip(FEATURE_NAMES, v))
    return v
