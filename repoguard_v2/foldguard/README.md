# FolderGuard

Answers questions **only** from the files in one local folder, and declines otherwise.
Built on RepoGuard v2: BM25 + LSA retrieval fused with RRF, RepoGuard's chunker, and its
AST index and claim verifier for `.py` files. RepoGuard itself is unchanged.
An opt-in [web mode](#web-mode---web-mcp-ask_with_web) falls back to Wikipedia and Brave Search.

Pipeline: retrieve top-5 chunks → Qwen2.5-3B (Ollama, temperature 0, seed 42) returns JSON
`{status, answer, claims: [{statement, quote, file}]}` → each claim is checked:

| Status | Meaning |
|---|---|
| VERIFIED | quote appears verbatim (whitespace-normalised, case-sensitive) in the named file, shares a content word (number, name, noun) with the question and with the claim's statement, and, for `.py` claims carrying a RepoGuard structural claim (`type`, `symbol`, ...), passes the AST verifier |
| NOT_FOUND | the file is not in the folder, or the quote is not in that file |
| UNSUPPORTED | the quote is real but shares no content word with the question or the statement |
| REFUTED | RepoGuard's AST verifier disagrees with the structural claim |
| MALFORMED | the claim lacks a string quote or file |

The answer is shown, with its quotes and file names, only if **every** claim is VERIFIED.
Otherwise the reply is `I couldn't find this in your files.`

## Install

Run everything from `repoguard_v2/` with its venv active.

1. Python dependencies: `pip install -e ".[foldguard]"` (pypdf, python-docx, mcp 2.x).
2. Ollama: install from https://ollama.com/download (Windows: `winget install Ollama.Ollama`).
   The Ollama app serves on `http://localhost:11434`.
3. The model: `ollama pull qwen2.5:3b` (about 1.9 GB).

## Commands

```bash
python -m foldguard.cli index --path <folder>                  # indexes .txt .md .pdf .docx .py
python -m foldguard.cli ask --path <folder> --question "..."   # add --debug to see every claim's status
python -m foldguard.cli ask --path <folder> --question "..." --web   # folder, then Wikipedia, then Brave
python -m foldguard.mcp_server                                 # stdio MCP server (needs FOLDGUARD_PATH)
python -m pytest foldguard/tests                               # unit tests (no Ollama needed)
python -m foldguard.eval.run_eval                              # original 20-question eval
python -m foldguard.eval.run_eval --questions foldguard/eval/questions_heldout.json --out foldguard/eval/results_heldout.json
python -m foldguard.eval.run_eval --web --questions foldguard/eval/questions_web.json --out foldguard/eval/results_web.json
```

The index is written to `<folder>/.foldguard/`. `ask` builds it if it is missing; run `index`
again after the files change. `OLLAMA_URL` and `FOLDGUARD_MODEL` override the server and model.

## Web mode (`--web`, MCP `ask_with_web`)

Sources are tried in order; the first one whose answer has **every** claim VERIFIED wins:

1. **Your folder**, the normal pipeline above.
2. **Wikipedia**, via the MediaWiki API: search with the question, then fetch the plain-text
   extract of each of the top 3 articles.
3. **Brave Search**, only if `BRAVE_API_KEY` is set: top 3 results, each page fetched and its
   HTML stripped to text (scripts and styles dropped). Otherwise skipped.

For a web source the fetched text is split into 150-word chunks (30-word overlap), ranked with
RepoGuard's BM25, and the top 5 go to the same model (temperature 0, seed 42), which must return
claims with an exact `quote` and the `url` it came from. A web claim is VERIFIED only if that URL
was fetched in this request, the quote appears verbatim (whitespace-normalised, case-sensitive)
in the text fetched from it, and it passes the same relevance check as folder claims.

Answers start with `From your files` or `From the web (sourced, not guaranteed true)`; web
answers list each quote with its URL, then the links. If no source verifies:
`I couldn't find a verified answer in your files or on the web.` (`ask_my_folder` and plain
`ask` are unchanged and unlabelled.)

HTTP: `urllib`, User-Agent `FolderGuard/0.1 (https://github.com/Shreyank86/Repo-Guard)`, 10 s timeout, responses up to 2 MB, only
http(s) URLs. Every response (Wikipedia, Brave, fetched pages) is cached on disk by URL in
`~/.cache/foldguard/web/` (override with `FOLDGUARD_CACHE`); entries never expire, so delete the
folder to refresh. A source that cannot be reached is skipped and the next one is tried.

## MCP server (Antigravity)

`foldguard/mcp_server.py` is a stdio MCP server with two tools over the folder in
`FOLDGUARD_PATH`: `ask_my_folder(question)` (folder only) and `ask_with_web(question)` (folder,
then Wikipedia, then Brave; add `"BRAVE_API_KEY"` to `env` to enable Brave). Add this entry to Antigravity's `mcp_config.json`
(Agent panel → `...` → MCP Servers → Manage MCP Servers → View raw config), and set
`FOLDGUARD_PATH` to your folder:

```json
{
  "mcpServers": {
    "foldguard": {
      "command": "C:\\Users\\shrey\\Projects\\Repo-Guard\\repoguard_v2\\.venv\\Scripts\\python.exe",
      "args": ["-m", "foldguard.mcp_server"],
      "env": {
        "PYTHONPATH": "C:\\Users\\shrey\\Projects\\Repo-Guard\\repoguard_v2",
        "FOLDGUARD_PATH": "C:\\path\\to\\your\\folder"
      }
    }
  }
}
```

## Results

Setup: qwen2.5:3b, Ollama 0.40.21, CPU, temperature 0, seed 42; sample folder
`eval/sample_folder/` (one .txt, .md, .pdf, .docx and .py file; `make_sample_docs.py` wrote the
.pdf and .docx). An answerable question is correct when it is answered and the answer contains
one of its expected strings; an unanswerable one is correct when it is declined.

### Original set (`eval/questions.json`, `eval/results.json`)

These 20 questions were used while developing FolderGuard (the prompt was changed after seeing
results on them), so these numbers are optimistic.

| | v1: quote check (2026-12-05) | v2: + relevance check (2026-12-05) | v2 + seed 42, 3 runs (2026-12-05) |
|---|---|---|---|
| Answerable: answered correctly | 8 / 10 | 8 / 10 | 8 / 10 |
| Answerable: answered wrongly | 0 / 10 | 1 / 10 | 1 / 10 |
| Answerable: declined | 2 / 10 | 1 / 10 | 1 / 10 |
| Unanswerable: declined | 9 / 10 | 8 / 10 | 8 / 10 |
| Unanswerable: answered | 1 / 10 | 2 / 10 | 2 / 10 |

v2 also asks the model for a `statement` per claim, so v1 and v2 got different model outputs.
Re-checking v1's saved outputs with the v2 verifier changes one result: the watering answer,
which cited an unrelated plot-fee quote, is declined (7 correct / 0 wrong / 3 declined).

v2 errors: a wrong sum (45 instead of 20 + 15) backed by the right code line; a quote attributed
to the wrong file (declined); "What is the tool shed combination?" answered with the handbook's
sentence about how the combination is shared; and the badly worded "previous year's report"
question, which the folder's only annual report does answer.

Determinism: with temperature 0 and seed 42, three consecutive runs gave the same summary and
the same answered/declined decision on all 20 questions, but the generated text was **not**
byte-identical: claim wording differed on 1–4 questions between runs and one answer was "$240"
in one run and "240" in another. Ollama on CPU does not guarantee bit-exact output.

### Held-out set (`eval/questions_heldout.json`, `eval/results_heldout.json`)

20 new questions, written and committed (8bb24b3) before any run on them; run once on
2026-12-05; no FolderGuard code changed afterwards.

| | count |
|---|---|
| Answerable: answered correctly | 9 / 10 |
| Answerable: answered wrongly | 1 / 10 |
| Answerable: declined | 0 / 10 |
| Unanswerable: declined | 10 / 10 |
| Unanswerable: answered | 0 / 10 |

The one "wrong" answer is a scoring artefact: "Are dogs allowed inside the garden fence?" was
answered "No" with the quote "Dogs are not allowed inside the garden fence.", but the expected
string fixed in advance was "not allowed". It is left as scored.

### Web mode (`eval/questions_web.json`, `eval/results_web.json`)

20 general-knowledge questions (10 Wikipedia answers; 10 it cannot: made-up people or events,
false premises, private facts), written and committed (62cc013) before the web code was written,
run once on 2026-12-06 at commit 4daf833, with the sample folder as the local source and no
`BRAVE_API_KEY` (so Wikipedia was the only web source). No code was tuned afterwards.

| | count |
|---|---|
| Answerable: answered correctly | 5 / 10 (all from Wikipedia) |
| Answerable: answered wrongly | 0 / 10 |
| Answerable: declined | 5 / 10 |
| Unanswerable: declined | 10 / 10 |
| Unanswerable: answered | 0 / 10 |

Why the 5 answerable questions were declined:

- García Márquez, Starry Night: the model gave the right answer but "quoted" text that was
  stitched from neighbouring sentences or retyped; the quote check rejected it (NOT_FOUND).
- First woman Nobel laureate: one claim's quote was verbatim and correct, a second was not;
  one failing claim declines the whole answer.
- Atomic number 79: right answer ("gold"), but the quote came from the generic "Chemical
  element" article and did not mention gold (UNSUPPORTED).
- Capital of Burkina Faso: the model found no answer in the passages it was given.

Notes on the unanswerable side: for "What was the name of Isaac Newton's daughter?" (false
premise) the model answered "Cecil George Newton", a different person's son, from the Kathleen
Newton article. It was declined only because the quote was not verbatim. The quote check is not
built to catch this kind of answer, and the decline should not be counted as a success of it.
The last question ("home phone number of the mayor of Lyon") got HTTP 429 (Too Many Requests)
from Wikipedia and was declined without being tested. The run sent the User-Agent
`FolderGuard/0.1 (local question-answering tool that quotes its sources; Python urllib)`; it
was changed to the repo URL afterwards, and nothing else changed.

## Limitations

Web mode:

- **Web pages can be wrong.** A verified web answer only means the quoted words are on the
  linked page; Wikipedia and other sites can be mistaken, out of date or vandalised. That is
  why web answers are labelled "not guaranteed true".
- **Quote checks cannot catch wrong reasoning.** A real, relevant quote can still back a wrong
  conclusion, or an answer that accepts a false premise in the question.
- Wikipedia rate-limits clients (HTTP 429 seen in the eval); the source is then skipped.
- Search uses the question text as-is; if Wikipedia's top 3 hits miss the right article, the
  answer is declined (or comes from Brave).
- Only English Wikipedia. Pages built by JavaScript give little or no text after HTML stripping.
- The cache never expires, so a cached page can be older than the live one.

Folder mode:

- **Quote checks cannot catch wrong reasoning or arithmetic.** A correct, relevant quote can back
  a wrong conclusion (the model answered 45 from `return BASE_MINUTES + 15` with
  `BASE_MINUTES = 20`), or an answer that sidesteps the question (the tool-shed case).
- **The relevance check is word overlap**, not entailment: numbers and content words, crudely
  stemmed to 6 characters. Paraphrased statements with no shared word are declined; unrelated
  quotes sharing a word pass.
- **Small sample.** 40 questions over one 5-file folder written by the same author as the
  questions; the numbers say little about real folders. Substring scoring also misjudges answers
  (the "No" case above).
- **In Antigravity, Antigravity's own model writes the final reply.** FolderGuard returns either
  a verified answer with sources or the decline message, but the host model can rephrase it,
  drop the sources, or answer from its own knowledge anyway.
- Output is not bit-exact across runs (see Determinism).
- PDFs are read with `pypdf` text extraction: scanned (image-only) PDFs give no text. `.docx` is
  read paragraph by paragraph; tables, headers and footnotes are not indexed.
- The index is not refreshed automatically when files change.
