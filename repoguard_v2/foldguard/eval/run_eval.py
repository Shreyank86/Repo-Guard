"""Run FolderGuard on the sample folder: 10 answerable and 10 unanswerable questions.

Answerable: correct = answered and one expected string is in the answer text.
Unanswerable: correct = declined.
    python -m foldguard.eval.run_eval [--questions questions.json] [--out results.json] [--web]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from foldguard.index import index_folder
from foldguard.pipeline import FolderGuard

HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--out", default=str(HERE / "results.json"))
    ap.add_argument("--web", action="store_true", help="use ask_with_web (folder, then Wikipedia, then Brave)")
    args = ap.parse_args()
    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    index_folder(HERE / "sample_folder")  # always a fresh index
    guard = FolderGuard(HERE / "sample_folder")
    rows = []
    for kind in ("answerable", "unanswerable"):
        for q in qs[kind]:
            r = guard.ask_with_web(q["question"]) if args.web else guard.ask(q["question"])
            correct = (r["answered"] and any(e.lower() in r["answer"].lower() for e in q["expect"])
                       if kind == "answerable" else not r["answered"])
            rows.append({"kind": kind, "question": q["question"], "answered": r["answered"],
                         "correct": correct, "answer": r["answer"], "claims": r["claims"], "raw": r["raw"],
                         **({"source": r["source"], "tried": r["tried"]} if args.web else {})})
            print(f"[{kind[:5]}] {'OK ' if correct else 'BAD'} answered={r['answered']!s:5} "
                  f"{('source=' + str(r['source']) + ' ') if args.web else ''}{q['question']}")
    a = [r for r in rows if r["kind"] == "answerable"]
    u = [r for r in rows if r["kind"] == "unanswerable"]
    summary = {
        "answerable_total": len(a),
        "answerable_answered_correctly": sum(r["correct"] for r in a),
        "answerable_answered_wrongly": sum(r["answered"] and not r["correct"] for r in a),
        "answerable_declined": sum(not r["answered"] for r in a),
        "unanswerable_total": len(u),
        "unanswerable_declined": sum(not r["answered"] for r in u),
        "unanswerable_answered": sum(r["answered"] for r in u),
    }
    if args.web:
        summary["answered_by_source"] = {src: sum(r["answered"] and r["source"] == src for r in rows)
                                         for src in ("files", "wikipedia", "brave")}
    print(json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
