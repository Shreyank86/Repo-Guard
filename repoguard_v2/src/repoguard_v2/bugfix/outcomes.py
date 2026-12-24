"""Exact saved-outcome tables for bug-fixing RL episodes (ZERO fallback substitution).

STRICT REPLAY GUARANTEE:
Every reachable evidence combination ``(code_src, has_inspect, has_test, has_ask)`` maps
deterministically to ONE exact canonical key:

    c={none|search|suggest}|i={0|1}|t={0|1}|a={0|1}

where:
* ``c=none``    no code gathered (neither SEARCH nor confirmed SUGGEST)
* ``c=search``  real hybrid-retrieved code (NO oracle!)
* ``c=suggest`` developer-confirmed intended symbol code (only when SUGGEST matched target)
* ``i=1``       structural neighbourhood (callers/callees/enclosing class) gathered via INSPECT
* ``t=1``       real failing test output gathered via RUN_TEST
* ``a=1``       developer clarification gathered via ASK

``BugFixOutcomeTable.get_slot(...)`` NEVER falls back to a richer or different slot.
If the exact slot is missing, it raises ``KeyError`` loudly.

Leakage separation:
* ``suggest_matches_target`` and ``suggest_confirmed_qualname`` are OFFLINE simulation fields
  used ONLY to model whether the simulated developer confirms or rejects a suggestion.
  They NEVER enter ``BugFixState`` or the controller's observation vector.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from repoguard_v2.analysis import analyse
from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
from repoguard_v2.bugfix.features import report_features_from_text, test_output_features
from repoguard_v2.bugfix.types import BugCase
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.hybrid import HybridRetriever, inspect_expand


def format_slot_key(code_src: str, has_inspect: bool, has_test: bool, has_ask: bool) -> str:
    if code_src not in ("none", "search", "suggest"):
        raise ValueError(f"Invalid code_src: {code_src}")
    if code_src == "none" and has_inspect:
        raise ValueError("Cannot have has_inspect=True when code_src='none'")
    return f"c={code_src}|i={int(has_inspect)}|t={int(has_test)}|a={int(has_ask)}"


def parse_slot_key(key: str) -> tuple[str, bool, bool, bool]:
    parts = dict(item.split("=", 1) for item in key.split("|"))
    return parts["c"], parts["i"] == "1", parts["t"] == "1", parts["a"] == "1"


def all_exact_slot_keys(include_suggest: bool = False) -> list[str]:
    """Return every exact canonical evidence slot key reachable by BugFixEnv."""
    keys: list[str] = []
    # c=none (no code, so i is always 0)
    for t in (False, True):
        for a in (False, True):
            keys.append(format_slot_key("none", False, t, a))
    # c=search
    for i in (False, True):
        for t in (False, True):
            for a in (False, True):
                keys.append(format_slot_key("search", i, t, a))
    # c=suggest (only reachable when simulated developer confirms the intended target)
    if include_suggest:
        for i in (False, True):
            for t in (False, True):
                for a in (False, True):
                    keys.append(format_slot_key("suggest", i, t, a))
    return keys


def resolve_slot_key(
    did_search: bool,
    did_inspect: bool,
    did_run_test: bool,
    did_ask: bool,
    did_suggest_confirmed: bool,
) -> str:
    """Map exact gathered runtime evidence flags to the ONE exact canonical slot key."""
    if did_suggest_confirmed:
        code_src = "suggest"
    elif did_search:
        code_src = "search"
    else:
        code_src = "none"
    has_inspect = bool(did_inspect and code_src != "none")
    return format_slot_key(code_src, has_inspect, bool(did_run_test), bool(did_ask))


def match_suggested_candidate(
    candidates: list[dict[str, Any]],
    target_file: str,
    target_symbol: str,
) -> dict[str, Any] | None:
    """Return the candidate matching the intended (file, symbol), or None if no candidate matches."""
    target_norm = target_file.replace("\\", "/")
    target_short = target_symbol.split(".")[-1]
    for c in candidates[:3]:
        c_file = str(c.get("file", "")).replace("\\", "/")
        c_name = str(c.get("name", "") or str(c.get("qualname", "")).split(".")[-1])
        c_qual = str(c.get("qualname", ""))
        if c_file == target_norm and (c_name == target_short or c_qual.endswith("." + target_symbol) or c_qual == target_symbol):
            return c
    return None


@dataclass
class FixOutcomeSlot:
    """Recorded runtime + graded outcome for one exact evidence combination."""

    slot_key: str
    tokens: int
    draft_abstained: bool
    draft_malformed: bool
    patch_applied: bool
    visible_verdict: str  # "pass" | "fail" | "inconclusive"
    graded_outcome: str  # "fixed" | "wrong_fix" | "wrong_fix_hidden_fail" | "inconclusive" | "malformed" | "abstain_false" | "abstain_correct"
    hidden_passed: bool | None = None
    reason: str = ""

    def to_verify_feats(self) -> dict[str, float]:
        """Return ONLY runtime-safe features (never graded_outcome or hidden_passed!)."""
        return {
            "draft_abstained": float(self.draft_abstained),
            "draft_malformed": float(self.draft_malformed),
            "patch_applied": float(self.patch_applied),
            "verify_pass": float(self.visible_verdict == "pass"),
            "verify_fail": float(self.visible_verdict == "fail"),
            "verify_inconclusive": float(self.visible_verdict == "inconclusive"),
        }


@dataclass
class BugFixOutcomeTable:
    case_id: str
    repo: str
    split: str
    unsolvable: bool
    report_feats: dict[str, float]
    search_feats: dict[str, float]
    inspect_feats: dict[str, float]
    test_feats: dict[str, float]
    suggest_found_match: bool
    suggest_top_qualname: str
    suggest_candidates: list[dict[str, Any]]
    ask_gave_new_info: bool
    retrieved_hit_target: bool  # eval-only diagnostic; NEVER exposed to controller state!
    # OFFLINE simulation fields (never exposed to controller observation vector!):
    suggest_matches_target: bool = False
    suggest_confirmed_qualname: str = ""
    slots: dict[str, FixOutcomeSlot] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_json(d: dict[str, Any]) -> "BugFixOutcomeTable":
        slots = {k: FixOutcomeSlot(**v) for k, v in d.get("slots", {}).items()}
        return BugFixOutcomeTable(
            case_id=d["case_id"],
            repo=d["repo"],
            split=d["split"],
            unsolvable=bool(d.get("unsolvable", False)),
            report_feats=d["report_feats"],
            search_feats=d["search_feats"],
            inspect_feats=d["inspect_feats"],
            test_feats=d["test_feats"],
            suggest_found_match=bool(d.get("suggest_found_match", False)),
            suggest_top_qualname=d.get("suggest_top_qualname", ""),
            suggest_candidates=d.get("suggest_candidates", []),
            ask_gave_new_info=bool(d.get("ask_gave_new_info", False)),
            retrieved_hit_target=bool(d.get("retrieved_hit_target", False)),
            suggest_matches_target=bool(d.get("suggest_matches_target", False)),
            suggest_confirmed_qualname=d.get("suggest_confirmed_qualname", ""),
            slots=slots,
            metadata=d.get("metadata", {}),
        )

    def get_slot(
        self,
        did_search: bool,
        did_inspect: bool,
        did_run_test: bool,
        did_ask: bool,
        did_suggest_confirmed: bool,
    ) -> FixOutcomeSlot:
        """Strictly return the EXACT outcome slot for the gathered evidence. ZERO fallbacks."""
        key = resolve_slot_key(did_search, did_inspect, did_run_test, did_ask, did_suggest_confirmed)
        if key not in self.slots:
            raise KeyError(
                f"Exact outcome slot '{key}' missing for case {self.case_id} "
                f"(no fallback allowed; available: {sorted(self.slots)})"
            )
        return self.slots[key]


def _build_retrieval_feats(evidence, qa_symbols: list[str], index: RepoIndex, n_methods: int) -> dict[str, float]:
    if not evidence:
        return {
            "retr_top1": 0.0,
            "retr_margin": 0.0,
            "method_agreement": 0.0,
            "evidence_has_symbol": 0.0,
            "evidence_count_norm": 0.0,
        }
    scores = [float(e.score) for e in evidence]
    targets = {s.qualname for ref in qa_symbols for s in index.resolve(ref)}
    top = evidence[0]
    return {
        "retr_top1": max(0.0, min(1.0, scores[0])),
        "retr_margin": max(0.0, min(1.0, scores[0] - (scores[1] if len(scores) > 1 else 0.0))),
        "method_agreement": max(0.0, min(1.0, sum(v > 0 for v in top.method_scores.values()) / max(1, n_methods))),
        "evidence_has_symbol": float(any(e.chunk.symbol in targets for e in evidence)),
        "evidence_count_norm": min(1.0, len(evidence) / 8.0),
    }


def extract_index_signals_for_case(
    case: BugCase,
    index: RepoIndex,
    retriever: HybridRetriever,
    dym: DidYouMeanEngine,
    top_k: int = 4,
) -> dict[str, Any]:
    """Run REAL retrieval + production-only did-you-mean on ``case.bug_report`` (no oracle!)."""
    qa = analyse(case.bug_report)
    resolved = {ref: index.resolve(ref) for ref in qa.symbols}
    n_sym = len(qa.symbols)
    resolved_share = sum(bool(h) for h in resolved.values()) / n_sym if n_sym else 0.0
    ambig = any(len({s.file for s in h}) > 1 for h in resolved.values())
    files_exist = all(
        index.has_file(f) or any(x.path.endswith("/" + f) for x in index.files)
        for f in qa.files
    ) if qa.files else False

    near_score = 0.0
    suggest_found = False
    suggest_top = ""
    suggest_cands: list[dict[str, Any]] = []
    for ref, hits in resolved.items():
        if not hits:
            sug = dym.lookup(ref, case.bug_report)
            if sug.candidates:
                top_c = sug.candidates[0]
                if top_c.combined_score > near_score:
                    near_score = top_c.combined_score
                    suggest_found = True
                    suggest_top = top_c.qualname
                    suggest_cands = [c.to_json() for c in sug.candidates]

    # Also check semantic description when report named no symbol at all (missing_detail!)
    if n_sym == 0:
        sug = dym.lookup("", case.bug_report)
        if sug.candidates:
            top_c = sug.candidates[0]
            near_score = top_c.combined_score
            suggest_found = True
            suggest_top = top_c.qualname
            suggest_cands = [c.to_json() for c in sug.candidates]

    matched_cand = match_suggested_candidate(suggest_cands, case.file, case.symbol) if suggest_cands else None

    ev1 = retriever.search(case.bug_report, k=top_k, qa=qa)
    ev2 = inspect_expand(ev1, index)
    n_methods = len(retriever.methods)
    target_short = case.symbol.split(".")[-1]
    hit_target = any(
        e.chunk.file == case.file and (not e.chunk.symbol or e.chunk.symbol.split(".")[-1] == target_short)
        for e in ev1
    )

    return {
        "report_feats": report_features_from_text(
            case.bug_report, qa.symbols, qa.files, resolved_share, ambig, near_score, files_exist
        ),
        "search_feats": _build_retrieval_feats(ev1, qa.symbols, index, n_methods),
        "inspect_feats": _build_retrieval_feats(ev2, qa.symbols, index, n_methods),
        "test_feats": test_output_features(case.failing_output),
        "suggest_found_match": suggest_found,
        "suggest_top_qualname": suggest_top,
        "suggest_candidates": suggest_cands,
        "suggest_matches_target": matched_cand is not None,
        "suggest_confirmed_qualname": str(matched_cand["qualname"]) if matched_cand else "",
        "ask_gave_new_info": bool(case.user_answer and case.user_answer.strip()),
        "retrieved_hit_target": hit_target,
        "ev1_ids": [e.chunk.chunk_id for e in ev1],
        "ev2_ids": [e.chunk.chunk_id for e in ev2],
    }


def _det_float(seed: int, key: str) -> float:
    return (int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) % 10000) / 10000.0


def build_simulated_outcome_table(
    case: BugCase,
    index: RepoIndex,
    retriever: HybridRetriever,
    dym: DidYouMeanEngine,
    seed: int = 0,
    top_k: int = 4,
) -> BugFixOutcomeTable:
    """Build an OFFLINE SIMULATED outcome table with ALL exact slot keys populated.

    STRICTLY for unit/smoke testing BEFORE real Colab outcomes exist.
    NEVER report numbers from this function as real LLM results!
    """
    sig = extract_index_signals_for_case(case, index, retriever, dym, top_k=top_k)
    rf = sig["report_feats"]
    hit = sig["retrieved_hit_target"]
    has_tb = rf["has_traceback_cue"] >= 0.5
    sym_ok = rf["symbol_resolved"] >= 0.99
    sug_ok = bool(sig["suggest_matches_target"])

    unsolvable = _det_float(seed, f"unsolv:{case.case_id}") < 0.12

    def _slot(slot_key: str, p_fix: float, p_hidden: float, p_abs: float, p_mal: float, tokens: int) -> FixOutcomeSlot:
        u = _det_float(seed, f"{case.case_id}:{slot_key}")
        if unsolvable:
            p_fix = 0.0
        if u < p_mal:
            return FixOutcomeSlot(slot_key, tokens, False, True, False, "inconclusive", "malformed", False, "simulated malformed")
        if u < p_mal + p_abs:
            return FixOutcomeSlot(slot_key, tokens, True, False, False, "inconclusive", "abstain_correct" if unsolvable else "abstain_false", None, "simulated abstain")
        if u < p_mal + p_abs + p_fix:
            return FixOutcomeSlot(slot_key, tokens, False, False, True, "pass", "fixed", True, "simulated fix")
        if u < p_mal + p_abs + p_fix + p_hidden:
            return FixOutcomeSlot(slot_key, tokens, False, False, True, "pass", "wrong_fix_hidden_fail", False, "simulated hidden fail")
        return FixOutcomeSlot(slot_key, tokens, False, False, True, "fail", "wrong_fix", False, "simulated wrong fix")

    slots: dict[str, FixOutcomeSlot] = {}
    for key in all_exact_slot_keys(include_suggest=sug_ok):
        c_src, has_i, has_t, has_a = parse_slot_key(key)
        base = 0.02
        if c_src == "search":
            base += (0.30 if hit else 0.04) + (0.08 if has_i else 0.0)
        elif c_src == "suggest":
            base += 0.36 + (0.08 if has_i else 0.0)
        if has_t:
            base += 0.18 if not has_tb else 0.10
        if has_a:
            base += 0.16 if not has_tb else 0.08
        if c_src == "search" and hit and sym_ok:
            base += 0.05
        p_fix = min(0.80, base)
        p_abs = 0.35 if c_src == "none" and not has_t and not has_a else (0.12 if not has_t else 0.04)
        tokens = 260 + (360 if c_src != "none" else 0) + (200 if has_i else 0) + (180 if has_t else 0) + (120 if has_a else 0)
        slots[key] = _slot(key, p_fix, 0.03 if c_src != "none" else 0.01, p_abs, 0.02, tokens)

    return BugFixOutcomeTable(
        case_id=case.case_id,
        repo=case.repo,
        split=case.split,
        unsolvable=unsolvable,
        report_feats=sig["report_feats"],
        search_feats=sig["search_feats"],
        inspect_feats=sig["inspect_feats"],
        test_feats=sig["test_feats"],
        suggest_found_match=sig["suggest_found_match"],
        suggest_top_qualname=sig["suggest_top_qualname"],
        suggest_candidates=sig["suggest_candidates"],
        ask_gave_new_info=sig["ask_gave_new_info"],
        retrieved_hit_target=hit,
        suggest_matches_target=sug_ok,
        suggest_confirmed_qualname=sig["suggest_confirmed_qualname"],
        slots=slots,
        metadata={"provenance": "OFFLINE_SIMULATED_EXACT_OUTCOMES_NOT_REAL_LLM", "seed": seed},
    )


def save_outcome_tables(tables: list[BugFixOutcomeTable], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in tables:
            fh.write(json.dumps(t.to_json()) + "\n")


def load_outcome_tables(path: Path) -> list[BugFixOutcomeTable]:
    return [
        BugFixOutcomeTable.from_json(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
