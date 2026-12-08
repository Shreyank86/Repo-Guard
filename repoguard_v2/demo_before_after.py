"""Before/after demo: the LLM alone vs RepoGuard, on the same questions, with REAL Qwen outputs.

"LLM alone" shows what Qwen2.5-Coder-3B actually answered with no access to the repository
(recorded during the Qwen run in data/generations/). "RepoGuard" runs the real pipeline now,
replaying Qwen's saved answers, so no GPU is needed.

Run from the repoguard_v2 folder:
    python demo_before_after.py            # all questions
    python demo_before_after.py 1 4        # only questions 1 and 4
"""
import glob
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4"
REPO = "python-tabulate"  # a test-split repository: never used for training
QUESTIONS = [
    "Which file defines the function `tabulate._align_column`?",
    "Name the parameters declared by `tabulate._build_row`.",
    "What does `tabulate/__init__.py` import from `html`?",
    "How is the `timeout` argument of `tabulate.cli._open_and_pprint_file` used?",
    "What does the `max_size` parameter of `tabulate._padnone` control?",
    "Find the implementation of `tabulate._to_tsr`.",
]
LABEL = {"correct": "CORRECT", "partial": "PARTLY CORRECT", "hallucination": "HALLUCINATION",
         "unsupported": "UNSUPPORTED (not backed by the code)", "abstain": "declined"}


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def wrap(text, indent="    "):
    return textwrap.fill(" ".join(text.split()), width=90, initial_indent=indent, subsequent_indent=indent)


def main():
    pick = [int(a) for a in sys.argv[1:]] or range(1, len(QUESTIONS) + 1)
    bench = {q["question"]: q for q in load_jsonl(ROOT / "data/benchmark/test.jsonl")}
    gens = load_jsonl(ROOT / "data/generations/Qwen_Qwen2.5-Coder-3B-Instruct_main_nf4.jsonl")
    alone = {(g["repo"], g["question"]): g for g in gens if g["mode"] == "direct"}
    table = glob.glob(str(ROOT / "data/outcomes/bm25_dense_symbol_structural__Qwen*__k5/test.jsonl"))
    graded = {o["qid"]: o["levels"][0]["graded"] for o in load_jsonl(table[0])} if table else {}
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))

    for n in pick:
        q = QUESTIONS[n - 1]
        b = bench[q]
        print("=" * 92)
        print(f"Q{n}. {q}")
        print(f"    (repository: {REPO}; this question {'HAS' if b['answerable'] else 'has NO'} true answer in the code)")
        print("-" * 92)
        g = alone.get((REPO, q))
        verdict = LABEL.get(graded.get(b["qid"], {}).get("outcome", ""), "?")
        print(f"LLM ALONE (Qwen, no repository access)  ->  {verdict}")
        answer = (g or {}).get("answer") or (g or {}).get("raw_text", "")
        print(wrap(answer[:400] + ("..." if len(answer) > 400 else "")))
        print("-" * 92)
        print("REPOGUARD (same Qwen model + retrieval + claim verification + controller)")
        cmd = [sys.executable, "-m", "repoguard_v2.cli", "ask", "--set", "llm.backend=cached",
               "--set", f'llm.cached_model_id="{MODEL}"', "--repo", REPO, "--question", q]
        res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        lines = [l for l in res.stdout.splitlines() if l.startswith(("Actions", "Answer", "  claim", "  verdict"))]
        if res.returncode != 0 or not lines:
            print("    (could not replay this question on this machine; skip it or show it on Colab)")
        for l in lines:
            print("    " + l)
        if b["answerable"]:
            print("TRUTH (from the code): " + "; ".join(
                ", ".join(f"{k}={v}" for k, v in f.items() if k != "type") for f in b["gold_facts"][:4]))
        else:
            print("TRUTH (from the code): the premise is false, so the right response is to decline.")
        print()


if __name__ == "__main__":
    main()
