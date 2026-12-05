# Demo: `ask` on real Qwen2.5-Coder-3B

These are real outputs of `repoguard2 ask` with `Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4` as the generator.

* `requests` is a **test-split** repository. No controller saw it during training or model selection.
* The questions are free-form, not benchmark questions, so they have no gold label and no reward is computed.
* Only the fields relevant to each decision are reproduced below.

## Reproducing

These questions are not in the committed generation cache, which holds only the benchmark prompts. They need the live Qwen backend, which runs on a CUDA GPU (e.g. Colab T4, as in `notebooks/colab_generate_qwen.ipynb`). Locally, `llm.backend=cached` stops with `No cached generation for key ...` by design.

```bash
R="python -m repoguard_v2.cli"
QWEN='--set llm.backend=qwen'
```

The DQN checkpoints are git-ignored. Put them in `outputs/runs/qwen/m9_m10_main/` (from the Qwen run archive) before running Demo 3.

## Demo 1: rule-based controller, λ = 1, real symbol

```bash
$R ask $QWEN --repo requests --risk-lambda 1 \
  --question "Which file defines the function requests.api.get?"
```

```
Actions  : SEARCH -> VERIFY -> ANSWER_WITH_EVIDENCE
Answer   : src/requests/api.py
claim verdict: VERIFIED
```

The controller retrieved evidence, had the AST verifier check the draft's claim (VERIFIED), and only then answered.

## Demo 2: rule-based controller, λ = 1, symbol that does not exist

```bash
$R ask $QWEN --repo requests --risk-lambda 1 \
  --question "What does requests.api.fetch_json return?"
```

```
Actions  : ABSTAIN
Answer   : I can't answer this reliably from the repository.
```

`requests.api.fetch_json` does not exist. The controller chose ABSTAIN as its first action, without searching, and printed no answer. For comparison, LLM only and RAG hallucinate in 69% and 35% of their test answers.

## Demo 3: DQN controller (seed 0), λ = 4, same question as Demo 1

```bash
$R ask $QWEN --repo requests --risk-lambda 4 \
  --policy outputs/runs/qwen/m9_m10_main/E_dqn_seed0.pt \
  --question "Which file defines the function requests.api.get?"
```

```
Actions  : SEARCH -> ANSWER_WITH_EVIDENCE
Answer   : src/requests/api.py
```

* The learned policy **skipped VERIFY** and answered straight from the retrieved evidence, even at the cautious setting λ = 4.
* `ask` still prints the verifier's verdict on the answer's claim. That verdict is shown **for transparency only**: it was not part of the policy's decision.
* This matches the aggregate results, where DQN hallucinates more than the rule-based controller on Qwen (`docs/results.md`, Part A).

## Before/after demo

`demo_before_after.py` puts the two side by side on six questions about `python-tabulate`, a
test-split repository the controller never trained on:

* **LLM alone**: what Qwen2.5-Coder-3B actually answered with no access to the repository
  (saved in `data/generations/`), with its graded outcome.
* **RepoGuard**: the real pipeline (retrieval, claim verification, controller) run now, replaying
  Qwen's saved answers through the `cached` backend, so no GPU is needed.
* **Truth**: the gold facts from the benchmark, or a note that the question's premise is false.

Run it from `repoguard_v2/`:

```bash
python -m repoguard_v2.cli fetch     # once, on a fresh clone: data/repos/ and data/indexes/ are not in git
python -m repoguard_v2.cli index
python demo_before_after.py          # all six questions
python demo_before_after.py 1 4      # only questions 1 and 4
```

On 2026-12-05 all six questions replayed. Alone, Qwen was graded HALLUCINATION on all six;
RepoGuard answered Q1–Q3 correctly with evidence and declined Q4–Q6, whose premises are false. If a question prints "could not
replay this question on this machine", its repository or index is missing: run `fetch` and
`index` first.
