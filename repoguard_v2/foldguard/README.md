# FolderGuard

Answers questions **only** from the files in one local folder, and declines otherwise.
Built on RepoGuard v2: BM25 + LSA retrieval fused with RRF, RepoGuard's chunker, and its
AST index and claim verifier for `.py` files. RepoGuard itself is unchanged.

Pipeline: retrieve top-5 chunks → Qwen2.5-3B (Ollama) returns JSON
`{status, answer, claims: [{statement, quote, file}]}` → every quote must appear verbatim
(whitespace-normalised, case-sensitive) in the file it names and share a content word
(number, name, noun) with the question and with the claim's statement, else it is UNSUPPORTED; `.py` claims that also carry a
RepoGuard structural claim (`type`, `symbol`, ...) must pass the AST verifier → the answer is
shown, with its quotes and file names, only if **every** claim is VERIFIED. Otherwise the reply is
`I couldn't find this in your files.`

## Setup

Run everything from `repoguard_v2/` with its venv (RepoGuard is installed in it):

```bash
pip install -e ".[foldguard]"             # pypdf, python-docx, mcp
ollama pull qwen2.5:3b                     # Ollama must be running on http://localhost:11434
```

## CLI

```bash
python -m foldguard.cli index --path <folder>                  # .txt .md .pdf .docx .py
python -m foldguard.cli ask --path <folder> --question "..."   # add --debug to see every verdict
```

The index is written to `<folder>/.foldguard/`. `ask` builds it if it is missing; run `index`
again after the files change.

## MCP server (Antigravity)

`foldguard/mcp_server.py` is a stdio MCP server with one tool, `ask_my_folder(question)`,
over the folder in `FOLDGUARD_PATH`. Add this entry to Antigravity's `mcp_config.json`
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

## Tests and evaluation

```bash
python -m pytest foldguard/tests          # quote-verifier unit tests (no Ollama needed)
python -m foldguard.eval.run_eval         # 10 answerable + 10 unanswerable questions, needs Ollama
```

`eval/sample_folder/` holds one file of each type (`make_sample_docs.py` wrote the .pdf and
.docx). An answerable question counts as correct when it is answered and the answer contains
the expected value; an unanswerable one counts as correct when it is declined. Results go to
`eval/results.json`.

Measured results (qwen2.5:3b, Ollama 0.40.21, CPU, temperature 0). The latest run is in
`eval/results.json`.

| | v1: quote check only | v2: quote + relevance check |
|---|---|---|
| Answerable: answered correctly | 8 / 10 | 8 / 10 |
| Answerable: answered wrongly | 0 / 10 | 1 / 10 |
| Answerable: declined | 2 / 10 | 1 / 10 |
| Unanswerable: declined | 9 / 10 | 8 / 10 |
| Unanswerable: answered | 1 / 10 | 2 / 10 |

v2 also asks the model for a `statement` per claim, so the two runs got different model outputs.
Re-checking v1's saved outputs with the v2 verifier changes one result: the watering answer, which
cited an unrelated plot-fee quote, is declined (answerable: 7 correct / 0 wrong / 3 declined).

v2 errors: a wrong sum (45 instead of 20 + 15) backed by the right, relevant code line; a quote
attributed to the wrong file (declined); "What is the tool shed combination?" answered with the
handbook's sentence about how the combination is shared; and the badly worded "previous year's
report" question, which the folder's only annual report does answer.

## Limits

- The relevance check is word overlap (numbers and content words, crudely stemmed), not
  entailment: a relevant quote with a wrong conclusion drawn from it (e.g. a wrong sum) still passes.
- PDFs are read with `pypdf` text extraction: scanned (image-only) PDFs give no text.
- `.docx` is read paragraph by paragraph; tables, headers and footnotes are not indexed.
