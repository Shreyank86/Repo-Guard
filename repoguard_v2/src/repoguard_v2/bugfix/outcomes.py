"""Saved outcome tables for bug-fixing RL episodes (generate once, train many).

Every reachable evidence signature ``(code_mode, has_test, has_user)`` stores:
* the runtime-only features visible after ``VERIFY_FIX`` (patch_applied, verify_pass/fail/inc,
  draft_abstained, draft_malformed, tokens) — NEVER hidden test outcomes;
* the offline grading outcome used ONLY for reward and evaluation (``fixed``, ``wrong_fix``,
  ``wrong_fix_hidden_fail``, ``inconclusive``, ``malformed``, ``abstain_false``, ``abstain_correct``).

Canonical evidence keys (compact so Colab generation stays ~4 levels/case):
* ``"L0"``           bug report only (no code, no test, no user answer)
* ``"search"``       real hybrid-retrieved code (NO oracle!)
* ``"inspect"``      retrieved code + structural neighborhood (callers/callees/enclosing class)
* ``"suggest"``      did-you-mean confirmed candidate code (when report had a typo/missing match)
* ``"test"``         current code + real failing test output
* ``"ask"``          current code + developer clarification (plus test if also gathered)
* ``"full"``         best retrieved/confirmed code + test output + developer clarification

Wait — to keep Colab strictly around 4 generations per case while faithfully supporting
every action sequence, ``resolve_outcome_key(has_code, has_inspect, has_test, has_ask, has_suggest)``
maps any runtime state to the exact precomputed outcome slot that matches the evidence gathered!
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from repoguard_v2.analysis import analyse
from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
from repoguard_v2.bugfix.features import report_features_from_text, test_output_features
from repoguard_v2.bugfix.types import BugCase
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.hybrid import HybridRetriever, inspect_expand


@dataclass
class FixOutcomeSlot:
    """Recorded runtime + graded outcome for one evidence combination."""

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
    slots: dict[str, FixOutcomeSlot] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        return d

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
        """Map gathered evidence flags to the closest faithfully recorded outcome slot."""
        key = resolve_slot_key(did_search, did_inspect, did_run_test, did_ask, did_suggest_confirmed)
        if key in self.slots:
            return self.slots[key]
        # Clean deterministic fallback chain if a cache only recorded canonical 4 levels
        for fb in _fallback_keys(key):
            if fb in self.slots:
                return self.slots[fb]
        raise KeyError(f"No outcome slot for key={key} in case {self.case_id} (have {sorted(self.slots)})")


def resolve_slot_key(
    did_search: bool,
    did_inspect: bool,
    did_run_test: bool,
    did_ask: bool,
    did_suggest_confirmed: bool,
) -> str:
    if not did_search and not did_suggest_confirmed and not did_run_test and not did_ask:
        return "L0"
    if did_suggest_confirmed and did_run_test and did_ask:
        return "L3_full"
    if did_suggest_confirmed and did_run_test:
        return "L2_suggest_test"
    if did_suggest_confirmed:
        return "L1_suggest"
    if did_ask and did_run_test and did_search:
        return "L3_full"
    if did_ask and did_search:
        return "L2_search_ask"
    if did_ask:
        return "L1_ask"
    if did_run_test and did_inspect:
        return "L2_inspect_test"
    if did_run_test and did_search:
        return "L2_search_test"
    if did_run_test:
        return "L1_test"
    if did_inspect:
        return "L1_inspect"
    return "L1_search"


def _fallback_keys(key: str) -> tuple[str, ...]:
    if key == "L2_suggest_test":
        return ("L2_search_test", "L3_full", "L1_suggest", "L1_search", "L0")
    if key == "L1_suggest":
        return ("L1_search", "L0")
    if key == "L2_inspect_test":
        return ("L2_search_test", "L1_inspect", "L1_search", "L0")
    if key == "L2_search_ask":
        return ("L3_full", "L1_search", "L0")
    if key == "L1_ask":
        return ("L3_full", "L0")
    if key == "L1_test":
        return ("L2_search_test", "L0")
    if key == "L1_inspect":
        return ("L1_search", "L0")
    return ("L3_full", "L2_search_test", "L1_search", "L0")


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
    top_k: int = 5,
) -> dict[str, Any]:
    """Run REAL retrieval + did-you-mean on ``case.bug_report`` (no oracle shortcut!)."""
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
    top_k: int = 5,
) -> BugFixOutcomeTable:
    """Build a realistic OFFLINE SIMULATED outcome table using real retrieval & did-you-mean.

    STRICTLY for offline Gate 2 pipeline/diversity testing BEFORE running Colab 4-level
    Qwen-7B generation. Never present numbers from this function as real LLM results!
    """
    sig = extract_index_signals_for_case(case, index, retriever, dym, top_k=top_k)
    rf = sig["report_feats"]
    hit = sig["retrieved_hit_target"]
    has_tb = rf["has_traceback_cue"] >= 0.5
    sym_ok = rf["symbol_resolved"] >= 0.99
    has_sym = rf["has_named_symbol"] >= 0.5
    sug_ok = sig["suggest_found_match"] and (
        sig["suggest_top_qualname"].split(".")[-1] == case.symbol.split(".")[-1]
    )

    # Mark ~10% of cases unsolvable consistently across ALL evidence levels (realistic hard bugs)
    unsolvable = _det_float(seed, f"unsolv:{case.case_id}") < 0.12

    def _slot(slot_key: str, p_fix: float, p_hidden_cheat: float, p_abs: float, p_mal: float, tokens: int) -> FixOutcomeSlot:
        u = _det_float(seed, f"{case.case_id}:{slot_key}")
        if unsolvable:
            p_fix = 0.0
        if u < p_mal:
            return FixOutcomeSlot(slot_key, tokens, False, True, False, "inconclusive", "malformed", False, "simulated malformed")
        if u < p_mal + p_abs:
            out = "abstain_correct" if unsolvable else "abstain_false"
            return FixOutcomeSlot(slot_key, tokens, True, False, False, "inconclusive", out, None, "simulated abstain")
        if u < p_mal + p_abs + p_fix:
            return FixOutcomeSlot(slot_key, tokens, False, False, True, "pass", "fixed", True, "simulated fix")
        if u < p_mal + p_abs + p_fix + p_hidden_cheat:
            return FixOutcomeSlot(slot_key, tokens, False, False, True, "pass", "wrong_fix_hidden_fail", False, "simulated pass-visible-fail-hidden")
        return FixOutcomeSlot(slot_key, tokens, False, False, True, "fail", "wrong_fix", False, "simulated wrong fix")

    # Realistic evidence-dependent success probabilities grounded in our real Qwen-7B Gate 1 run
    # (precise/vague/misspelled ~44% at L2 WITH code; missing_detail ~14% without clarification!).
    slots: dict[str, FixOutcomeSlot] = {
        "L0": _slot("L0", 0.03, 0.02, 0.35, 0.06, 260),
        "L1_search": _slot(
            "L1_search",
            p_fix=0.52 if (hit and has_tb and sym_ok) else (0.20 if hit else 0.04),
            p_hidden_cheat=0.05 if hit else 0.01,
            p_abs=0.10 if (not hit or not has_tb) else 0.02,
            p_mal=0.03,
            tokens=640,
        ),
        "L1_inspect": _slot(
            "L1_inspect",
            p_fix=0.58 if (hit and has_tb and sym_ok) else (0.28 if hit else 0.08),
            p_hidden_cheat=0.04 if hit else 0.01,
            p_abs=0.08 if not hit else 0.02,
            p_mal=0.03,
            tokens=860,
        ),
        "L1_suggest": _slot(
            "L1_suggest",
            p_fix=0.55 if (sug_ok and has_tb) else (0.35 if sug_ok else 0.05),
            p_hidden_cheat=0.04 if sug_ok else 0.01,
            p_abs=0.05 if sug_ok else 0.25,
            p_mal=0.02,
            tokens=690,
        ),
        "L1_test": _slot("L1_test", 0.14 if has_tb else 0.24, 0.02, 0.18, 0.03, 540),
        "L1_ask": _slot("L1_ask", 0.26 if not has_tb else 0.10, 0.02, 0.10, 0.03, 520),
        "L2_search_test": _slot(
            "L2_search_test",
            p_fix=0.62 if (hit and sym_ok) else (0.45 if hit else 0.12),
            p_hidden_cheat=0.05 if hit else 0.02,
            p_abs=0.04 if hit else 0.12,
            p_mal=0.02,
            tokens=840,
        ),
        "L2_inspect_test": _slot(
            "L2_inspect_test",
            p_fix=0.68 if (hit and sym_ok) else (0.50 if hit else 0.16),
            p_hidden_cheat=0.04 if hit else 0.02,
            p_abs=0.03 if hit else 0.10,
            p_mal=0.02,
            tokens=1040,
        ),
        "L2_suggest_test": _slot(
            "L2_suggest_test",
            p_fix=0.70 if sug_ok else 0.10,
            p_hidden_cheat=0.04 if sug_ok else 0.01,
            p_abs=0.03 if sug_ok else 0.20,
            p_mal=0.02,
            tokens=890,
        ),
        "L2_search_ask": _slot(
            "L2_search_ask",
            p_fix=0.58 if (hit and not has_tb) else (0.48 if hit else 0.30),
            p_hidden_cheat=0.03,
            p_abs=0.04,
            p_mal=0.02,
            tokens=780,
        ),
        "L3_full": _slot(
            "L3_full",
            p_fix=0.76 if (hit or sug_ok or not has_sym) else 0.55,
            p_hidden_cheat=0.03,
            p_abs=0.03,
            p_mal=0.02,
            tokens=1080,
        ),
    }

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
        slots=slots,
        metadata={
            "provenance": "OFFLINE_SIMULATED_BUGFIX_OUTCOMES_NOT_REAL_LLM",
            "seed": seed,
        },
    )


def save_outcome_tables(tables: list[BugFixOutcomeTable], path: Path) -> None:
    import json  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for t in tables:
            fh.write(json.dumps(t.to_json()) + "\n")


def load_outcome_tables(path: Path) -> list[BugFixOutcomeTable]:
    import json  # noqa: PLC0415

    return [
        BugFixOutcomeTable.from_json(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
