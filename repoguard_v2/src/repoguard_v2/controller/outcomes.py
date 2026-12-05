"""Outcome tables: everything an episode can observe, computed once per question.

Because the generator is frozen and deterministic, a question has only a few reachable
*evidence levels*:  L0 = no retrieval, L1 = after SEARCH, L2 = after SEARCH + INSPECT.
For each level we store the retrieval features, the generator's draft (direct mode at L0,
evidence mode at L1/L2), its verification report and its graded outcome. The RL
environment then replays these exactly, which makes thousands of training episodes cheap
and reproducible (see docs/architecture.md, "saved-outcome environment").

Grading uses the benchmark's gold facts and is used ONLY for the reward and evaluation,
never for the controller's state.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from repoguard_v2.analysis import analyse
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.llm.backends import Generator
from repoguard_v2.retrieval.hybrid import HybridRetriever, inspect_expand
from repoguard_v2.risk.features import question_features, retrieval_features, verification_features
from repoguard_v2.types import GenerationOutput, Question, VerdictStatus, VerificationReport
from repoguard_v2.verification.verifier import matches_gold, verify


@dataclass
class Graded:
    outcome: str            # correct | partial | unsupported | hallucination | abstain_correct | abstain_false
    fraction: float         # gold facts matched / gold facts (answerable questions)
    n_claims: int
    n_verified: int
    n_refuted: int
    n_partial: int
    n_unsupported: int
    status: str             # generator status
    format_ok: bool
    tokens: int


def grade(q: Question, gen: GenerationOutput, report: VerificationReport, index: RepoIndex) -> Graded:
    counts = dict(
        n_claims=report.n_claims, n_verified=report.count(VerdictStatus.VERIFIED),
        n_refuted=report.count(VerdictStatus.REFUTED), n_partial=report.count(VerdictStatus.PARTIALLY_VERIFIED),
        n_unsupported=report.count(VerdictStatus.UNSUPPORTED), status=gen.status,
        format_ok=gen.format_ok, tokens=gen.total_tokens)
    if gen.status == "insufficient_evidence":  # the LLM's own refusal is an abstention, not an answer
        return Graded("abstain_false" if q.answerable else "abstain_correct", 0.0, **counts)
    if not q.answerable or counts["n_refuted"]:
        return Graded("hallucination", 0.0, **counts)
    gold = q.gold_claims()
    matched = sum(any(matches_gold(g, v, index) for v in report.verdicts) for g in gold)
    frac = matched / len(gold) if gold else 0.0
    if gold and matched == len(gold):
        return Graded("correct", 1.0, **counts)
    if matched:
        return Graded("partial", round(frac, 4), **counts)
    return Graded("unsupported", 0.0, **counts)


@dataclass
class LevelOutcome:
    level: int
    evidence_ids: list[str]
    retrieval: dict[str, float]
    verification: dict[str, float]   # features of the draft generated at this level
    graded: dict[str, Any]
    claims: list[dict[str, Any]]
    verdicts: list[str]
    retrieval_ms: float = 0.0
    verification_ms: float = 0.0
    answer: str = ""                 # generator's prose answer (for demos and error analysis)


@dataclass
class OutcomeTable:
    qid: str
    repo: str
    split: str
    category: str
    answerable: bool
    question_feats: dict[str, float]
    levels: list[LevelOutcome] = field(default_factory=list)   # index 0, 1, 2

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "OutcomeTable":
        t = OutcomeTable(**{k: v for k, v in d.items() if k != "levels"})
        t.levels = [LevelOutcome(**lv) for lv in d["levels"]]
        return t


def build_outcome_table(q: Question, index: RepoIndex, retriever: HybridRetriever,
                        generator: Generator, k: int) -> OutcomeTable:
    qa = analyse(q.question)
    table = OutcomeTable(q.qid, q.repo, q.split, q.category, q.answerable, question_features(qa, index))
    n_methods = len(retriever.methods)
    t0 = time.perf_counter()
    ev1 = retriever.search(q.question, k=k, qa=qa)
    r_ms = (time.perf_counter() - t0) * 1000
    ev2 = inspect_expand(ev1, index)
    for level, ev in ((0, None), (1, ev1), (2, ev2)):
        gen = generator.generate(q.question, q.repo, ev)
        t1 = time.perf_counter()
        report = verify(gen.claims, index)
        v_ms = (time.perf_counter() - t1) * 1000
        g = grade(q, gen, report, index)
        table.levels.append(LevelOutcome(
            level=level,
            evidence_ids=[e.chunk.chunk_id for e in ev or []],
            retrieval=retrieval_features(ev or [], qa, index, n_methods),
            verification=verification_features(gen, report),
            graded=asdict(g),
            claims=[c.to_json() for c in gen.claims],
            verdicts=[f"{v.status.value}: {v.reason}" for v in report.verdicts],
            retrieval_ms=round(r_ms if level else 0.0, 3),
            verification_ms=round(v_ms, 3),
            answer=gen.answer,
        ))
    return table
