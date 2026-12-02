"""Prompt templates (versioned: changing them invalidates cached generations).

The model must answer in JSON with an explicit ``status``. ``insufficient_evidence`` is the
model's own refusal; it is recorded separately from the controller's ABSTAIN action, which
fixes v1's problem of a textual "ABSTAIN" being scored as a hallucinated answer.
"""

from __future__ import annotations

from repoguard_v2.types import Evidence

PROMPT_VERSION = "v2.1"

SCHEMA = """Respond with ONE JSON object and nothing else:
{"status": "answer" | "insufficient_evidence",
 "answer": "<short answer in prose>",
 "claims": [ {"type": "<claim type>", ...fields..., "evidence_id": "E<n>"} ]}
Claim types and fields:
  defined_in    {"symbol", "file"}        symbol is defined in file
  exists        {"symbol"}                symbol exists in the repository
  file_exists   {"file"}
  imports       {"file", "name", "module"} file imports name (from module)
  has_parameter {"symbol", "parameter"}
  calls         {"symbol", "callee"}      symbol calls callee
List every structural fact your answer relies on as a claim. Use repository-relative paths."""

EVIDENCE_SYSTEM = (
    "You answer questions about a Python repository using ONLY the numbered code passages "
    "provided. Cite the passage id of every claim. If the passages do not contain the answer, "
    "or the question refers to something that is not in them, set status to "
    '"insufficient_evidence" and leave claims empty. Do not guess.\n\n' + SCHEMA
)

DIRECT_SYSTEM = (
    "You answer questions about a Python repository. No source code is provided. If you are "
    'not confident, set status to "insufficient_evidence".\n\n' + SCHEMA
)


def format_evidence(evidence: list[Evidence]) -> str:
    blocks = []
    for e in evidence:
        c = e.chunk
        blocks.append(f"[{e.evidence_id}] {c.file} lines {c.start_line}-{c.end_line}\n"
                      f"{c.header}\n```python\n{c.text}\n```")
    return "\n\n".join(blocks)


def build_messages(question: str, repo: str, evidence: list[Evidence] | None) -> list[dict[str, str]]:
    if evidence is not None:  # [] = searched, found nothing (still evidence mode)
        passages = format_evidence(evidence) or "(no passages found)"
        user = f"Repository: {repo}\n\nPassages:\n{passages}\n\nQuestion: {question}"
        return [{"role": "system", "content": EVIDENCE_SYSTEM}, {"role": "user", "content": user}]
    return [{"role": "system", "content": DIRECT_SYSTEM},
            {"role": "user", "content": f"Repository: {repo}\n\nQuestion: {question}"}]
