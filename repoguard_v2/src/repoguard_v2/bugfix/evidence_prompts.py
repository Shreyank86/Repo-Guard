"""Shared leak-free evidence prompt builder for Step 4 (Colab generation + local outcome builder).

NEVER passes ground-truth ``case.original_func_code``, ``case.mutated_func_code``,
``case.file``, or ``case.symbol`` directly into the LLM prompt!
All code contexts come strictly from:
* ``HybridRetriever`` on ``case.bug_report`` (``SEARCH`` / ``INSPECT``)
* ``DidYouMeanEngine`` top candidate source when the user confirms a suggestion (``SUGGEST``)
* Sandbox failing test output (``RUN_TEST``)
* Developer clarification string (``ASK``)
"""

from __future__ import annotations

from typing import Any

from repoguard_v2.analysis import analyse
from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
from repoguard_v2.bugfix.llm import build_bugfix_messages
from repoguard_v2.bugfix.types import BugCase
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.retrieval.hybrid import HybridRetriever, inspect_expand


def _mask_chunk_with_bug(chunk: Any, case: BugCase) -> str:
    """Ensure retrieved code NEVER leaks the unmutated ``original_func_code``.

    When a retrieved chunk belongs to ``case.file`` and overlaps ``case.symbol``, substitute
    ``case.mutated_func_code`` so the LLM sees the actual buggy code, not the clean answer.
    """
    text = chunk.text.strip()
    if chunk.file != case.file:
        return text
    target_short = case.symbol.split(".")[-1]
    chunk_short = chunk.symbol.split(".")[-1] if chunk.symbol else ""
    overlaps = not (chunk.end_line < case.line_start or chunk.start_line > case.line_end)
    if chunk_short == target_short or overlaps:
        # If chunk is strictly the target function (or overlaps heavily), return the mutated function directly.
        if chunk_short == target_short:
            return case.mutated_func_code.strip()
        orig_stripped = case.original_func_code.strip()
        if orig_stripped and orig_stripped in text:
            return text.replace(orig_stripped, case.mutated_func_code.strip())
        # Conservative fallback: avoid leaking any clean line from the mutated region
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


def _chunks_for_qualname(index: RepoIndex, qualname: str) -> list[Any]:
    hits = [c for c in index.chunks if c.symbol == qualname]
    if hits:
        return hits[:2]
    short = qualname.split(".")[-1]
    return [c for c in index.chunks if c.symbol and c.symbol.split(".")[-1] == short][:2]


def build_real_evidence_slots(
    case: BugCase,
    index: RepoIndex,
    retriever: HybridRetriever,
    dym: DidYouMeanEngine,
    top_k: int = 4,
) -> dict[str, list[dict[str, str]]]:
    """Build chat messages for each canonical real-evidence level (zero oracle leakage).

    Returns a dict mapping slot_key -> chat messages list:
    * ``L0``              bug report only
    * ``L1_search``       real hybrid-retrieved code (top-k)
    * ``L2_search_test``  real retrieved code + failing test output
    * ``L3_full``         real retrieved code + structural related code + failing test + user answer
    * ``L1_suggest``      (only if did-you-mean found a match) confirmed candidate code
    * ``L2_suggest_test`` (only if did-you-mean found a match) confirmed candidate code + failing test
    """
    qa = analyse(case.bug_report)
    ev1 = retriever.search(case.bug_report, k=top_k, qa=qa)
    ev2 = inspect_expand(ev1, index)
    ev1_ids = {e.chunk.chunk_id for e in ev1}

    primary_code = _format_chunks([e.chunk for e in ev1], case, max_chars=3200)
    related_chunks = [e.chunk for e in ev2 if e.chunk.chunk_id not in ev1_ids]
    related_code = _format_chunks(related_chunks, case, max_chars=2200)

    slots: dict[str, list[dict[str, str]]] = {
        "L0": build_bugfix_messages(case.bug_report, ""),
        "L1_search": build_bugfix_messages(case.bug_report, primary_code),
        "L2_search_test": build_bugfix_messages(
            case.bug_report, primary_code, test_output=case.failing_output
        ),
        "L3_full": build_bugfix_messages(
            case.bug_report,
            primary_code,
            related_context=related_code,
            test_output=case.failing_output,
            user_answer=case.user_answer,
        ),
    }

    # Optional SUGGEST slots (only generated when did-you-mean actually found a candidate)
    resolved = {ref: index.resolve(ref) for ref in qa.symbols}
    unresolved = [ref for ref, hits in resolved.items() if not hits]
    sug = None
    if unresolved:
        sug = dym.lookup(unresolved[0], case.bug_report)
    elif not qa.symbols:
        sug = dym.lookup("", case.bug_report)

    if sug is not None and sug.candidates:
        top_q = sug.candidates[0].qualname
        sug_chunks = _chunks_for_qualname(index, top_q)
        sug_code = _format_chunks(sug_chunks, case, max_chars=2600)
        confirm_note = f"User confirmed target symbol `{top_q}`."
        if sug_code:
            slots["L1_suggest"] = build_bugfix_messages(
                case.bug_report, sug_code, user_answer=confirm_note
            )
            slots["L2_suggest_test"] = build_bugfix_messages(
                case.bug_report,
                sug_code,
                test_output=case.failing_output,
                user_answer=confirm_note,
            )

    return slots
