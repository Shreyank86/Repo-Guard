"""Qwen2.5-3B through Ollama, asked for JSON with quoted, file-attributed claims."""

from __future__ import annotations

import json
import os
import urllib.request

from repoguard_v2.types import Evidence

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("FOLDGUARD_MODEL", "qwen2.5:3b")

SYSTEM = """You answer questions using ONLY the passages from the user's files given below.
Respond with ONE JSON object and nothing else:
{"status": "answer" or "insufficient_evidence",
 "answer": "<short answer>",
 "claims": [{"statement": "<the fact this claim supports, in your words>",
             "quote": "<text copied exactly, character for character, from one passage>",
             "file": "<the file name after '### file:' above that passage, e.g. notes.md>"}]}
Rules:
- Every fact in the answer must be backed by a claim whose quote is copied exactly from a passage.
- Each quote must directly support its statement; do not add claims unrelated to the question.
- Quotes must be short (one sentence or line) and must not be paraphrased.
- If the passages do not contain the answer, return {"status": "insufficient_evidence", "answer": "", "claims": []}.
- Do not use outside knowledge."""

# the same contract for web pages, with "url" in place of "file"
WEB_SYSTEM = (SYSTEM.replace("from the user's files", "from web pages")
              .replace("\"file\": \"<the file name after '### file:' above that passage, e.g. notes.md>\"",
                       "\"url\": \"<the URL after '### url:' above that passage>\""))
assert "user's files" not in WEB_SYSTEM and "### url:" in WEB_SYSTEM


def _passages(evidence: list[Evidence], label: str = "file") -> str:
    # file name alone on its line: with "(lines a-b)" beside it the model copied both into "file"
    return "\n\n".join(f"### {label}: {e.chunk.file}\n{e.chunk.text}" for e in evidence)


def generate(question: str, evidence: list[Evidence], timeout: float = 300, web: bool = False) -> dict:
    """Return the parsed JSON object; on a malformed reply, an insufficient_evidence object.
    web=True: passages are web pages (chunk.file holds the URL) and claims carry "url"."""
    body = json.dumps({
        "model": MODEL, "stream": False, "format": "json",
        "options": {"temperature": 0, "seed": 42, "num_ctx": 8192},
        "messages": [{"role": "system", "content": WEB_SYSTEM if web else SYSTEM},
                     {"role": "user", "content": f"Passages:\n\n{_passages(evidence, 'url' if web else 'file')}"
                                                 f"\n\nQuestion: {question}"}],
    }).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read())["message"]["content"]
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    if not isinstance(obj, dict):
        return {"status": "insufficient_evidence", "answer": "", "claims": [], "raw": raw}
    obj["raw"] = raw
    return obj
