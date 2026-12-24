"""Exact, leak-free evidence prompt builder for RepoGuard v3.

Guarantees:
1. NEVER leaks ground-truth ``case.original_func_code`` into ANY prompt slot.
2. Produces the EXACT prompt for EVERY canonical reachable evidence key:
       c={none|search|suggest}|i={0|1}|t={0|1}|a={0|1}
   so replay NEVER has to fall back to a richer or different prompt slot.
3. For ``c=suggest`` slots, only builds them when ``did_you_mean`` (excluding test files)
   actually returned the intended target inside its top-3 candidates — matching the
   realistic simulated developer who confirms only the intended function.
"""

from __future__ import annotations

from typing import Any

from repoguard_v2.analysis import analyse
from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
from repoguard_v2.bugfix.llm import build_bugfix_messages
from repoguard_v2.bugfix.outcomes import (
    all_exact_slot_keys,
    match_suggested_candidate,
    parse_slot_key,
)
from repoguard_v2.bugfix.types import BugCase
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.hybrid import HybridRetriever, inspect_expand
from repoguard_v2.types import Evidence


def _mask_chunk_with_bug(chunk: Any, case: BugCase) -> str:
    """Ensure retrieved code NEVER leaks the unmutated ``original_func_code``."""
    text = chunk.text.strip()
    if chunk.file != case.file:
        return text
    target_short = case.symbol.split(".")[-1]
    chunk_short = chunk.symbol.split(".")[-1] if chunk.symbol else ""
    overlaps = not (chunk.end_line < case.line_start or chunk.start_line > case.line_end)
    if chunk_short == target_short or overlaps:
        if chunk_short == target_short:
            return case.mutated_func_code.strip()
        orig_stripped = case.original_func_code.strip()
        if orig_stripped and orig_stripped in text:
            return text.replace(orig_stripped, case.mutated_func_code.strip())
        return case.mutated_func_code.strip()
    return text


def _format_chunks(chunks: list[Any], case: BugCase, max_chars: int = 3800) -> str:
    parts: list[str] = []
    used = 0
    seen_mutated = False
    for c in chunks:
        masked = _mask_chunk_with_bug(c, case)
        if masked == case.mutated_func_code.strip():
            if seen_mutated:
                continue
            seen_mutated = True
        header = f"# File: {c.file}  (lines {c.start_line}-{c.end_line}, symbol: {c.symbol or '<module>'})"
        block = f"{header}\n{masked}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def _chunks_for_candidate(index: RepoIndex, cand: dict[str, Any]) -> list[Any]:
    q = str(cand.get("qualname", ""))
    f = str(cand.get("file", "")).replace("\\", "/")
    hits = [c for c in index.chunks if c.symbol == q and c.file.replace("\\", "/") == f]
    if hits:
        return hits[:2]
    short = q.split(".")[-1]
    return [
        c for c in index.chunks
        if c.file.replace("\\", "/") == f and c.symbol and c.symbol.split(".")[-1] == short
    ][:2]


def build_real_evidence_slots(
    case: BugCase,
    index: RepoIndex,
    retriever: HybridRetriever,
    dym: DidYouMeanEngine,
    top_k: int = 4,
) -> dict[str, list[dict[str, str]]]:
    """Build exact chat messages for EVERY reachable evidence combination (zero fallbacks)."""
    qa = analyse(case.bug_report)
    ev1 = retriever.search(case.bug_report, k=top_k, qa=qa)
    ev2 = inspect_expand(ev1, index)
    ev1_ids = {e.chunk.chunk_id for e in ev1}

    search_primary = _format_chunks([e.chunk for e in ev1], case, max_chars=3200)
    search_related = _format_chunks([e.chunk for e in ev2 if e.chunk.chunk_id not in ev1_ids], case, max_chars=2200)

    # Check production-only did-you-mean candidates
    resolved = {ref: index.resolve(ref) for ref in qa.symbols}
    unresolved = [ref for ref, hits in resolved.items() if not hits]
    sug = dym.lookup(unresolved[0], case.bug_report) if unresolved else (dym.lookup("", case.bug_report) if not qa.symbols else None)
    cands = [c.to_json() for c in sug.candidates] if (sug and sug.candidates) else []
    matched = match_suggested_candidate(cands, case.file, case.symbol) if cands else None

    sug_primary = ""
    sug_related = ""
    confirm_note = ""
    if matched is not None:
        sug_chunks = _chunks_for_candidate(index, matched)
        sug_primary = _format_chunks(sug_chunks, case, max_chars=2600)
        if sug_chunks:
            sug_ev = [
                Evidence(evidence_id=f"S{i + 1}", chunk=c, score=1.0, method_scores={"suggest": 1.0})
                for i, c in enumerate(sug_chunks)
            ]
            sug_ev2 = inspect_expand(sug_ev, index)
            sug_ids = {c.chunk_id for c in sug_chunks}
            sug_related = _format_chunks([e.chunk for e in sug_ev2 if e.chunk.chunk_id not in sug_ids], case, max_chars=2200)
        confirm_note = f"User confirmed target symbol `{matched['qualname']}`."

    include_suggest = bool(matched is not None and sug_primary)
    slots: dict[str, list[dict[str, str]]] = {}

    for key in all_exact_slot_keys(include_suggest=include_suggest):
        c_src, has_i, has_t, has_a = parse_slot_key(key)
        if c_src == "none":
            primary, related, extra_confirm = "", "", ""
        elif c_src == "search":
            primary = search_primary
            related = search_related if has_i else ""
            extra_confirm = ""
        else:  # "suggest"
            primary = sug_primary
            related = sug_related if has_i else ""
            extra_confirm = confirm_note

        test_out = case.failing_output if has_t else ""
        if has_a and extra_confirm:
            user_ans = f"{extra_confirm}\n{case.user_answer}".strip()
        elif has_a:
            user_ans = case.user_answer
        else:
            user_ans = extra_confirm

        slots[key] = build_bugfix_messages(
            bug_report=case.bug_report,
            code_context=primary,
            related_context=related,
            test_output=test_out,
            user_answer=user_ans,
        )

    return slots
