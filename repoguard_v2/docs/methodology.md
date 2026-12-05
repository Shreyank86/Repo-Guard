# Methodology

## Repositories and splits

There are 10 permissively licensed Python repositories, each pinned to a commit in `configs/repos.yaml`, with licences checked against their LICENSE files. The split is by **repository**, so no test question comes from code seen during training or model selection.

| split | repositories |
|---|---|
| train | schedule, python-dotenv, cachetools, toolz, humanize, python-slugify |
| validation | itsdangerous, tomli |
| test | python-tabulate, requests |

## Benchmark (`benchmark/`, saved in `data/benchmark/`, version `rg2-bench-v1`)

Questions are generated from the AST index with templates. The gold answers are therefore facts about the code that the verifier can prove, not LLM opinions.

**Answerable questions.** Each category has its own gold claims:

| category | example |
|---|---|
| function | "Which file defines the function `x`?" |
| method | method location |
| class | class location |
| file | file contents |
| import | "Which module does `f.py` import `name` from?" |
| parameter | "What parameters does `x` take?" (all of them; partial credit possible) |
| cross_file_call | a call that crosses files |
| callers | "Which functions call `x`?" |

**Unanswerable questions.** These are traps built by mutation:

| category | how it is built |
|---|---|
| near_miss | a non-existent name one edit away from a real one |
| wrong_path | a real symbol placed in a file where it is not defined |
| wrong_parameter | a parameter the function does not have |
| ambiguous | a short name defined several times |
| out_of_scope | questions about runtime behaviour that static code cannot answer |

**Construction details.**

* **Excluded symbols:** tests, dunder methods, `.pyi` stubs, setup/conftest/noxfile, and hidden or docs directories.
* **Audit:** every gold claim must verify, and every trap premise must be false. The saved benchmark had 0 audit failures.
* **Size:** 433 questions with per_category = 4 and seed 42.

| split | questions | answerable |
|---|---|---|
| train | 253 | 154 |
| validation | 90 | 57 |
| test | 90 | 58 |

The per-category counts are in `data/benchmark/manifest.json`, together with each file's SHA-256.

**Not covered:** behaviour questions ("what does `x` return when …"). Their answers cannot be verified from the AST alone. See limitations.

## Retrieval evaluation (independent labels)

Retrieval is evaluated on v1's retrieval benchmark (`../data/retrieval/retrieval_benchmark_v1.jsonl`, 757 cases, read only). That benchmark was labelled independently of v2.

* **Dev split (577 cases):** used for design decisions, e.g. "symbol retrieval stays silent on caller questions".
* **Test split (180 cases):** reported once.

## Controller evaluation protocol

1. Outcome tables are built for all three splits (`repoguard2 outcomes`).
2. Reward simulation gate on **train**.
3. Baselines that need fitting are fitted on **train**: the threshold τ(λ) and the logistic risk model.
4. RL training on **train**: 6,000 episodes, 5 seeds (0–4) for DQN and for REINFORCE, with λ log-uniform in [0.25, 4].
5. Checkpoint selection on **validation**: best mean reward over the λ grid, excluding collapsed policies.
6. One evaluation on **test**: every policy at every λ in {0.25, 0.5, 1, 2, 4}.
7. Ablations retrain DQN with 3 seeds:

| ablation | what changes |
|---|---|
| no_dense | retrieval without LSA |
| no_symbol | retrieval without symbol lookup |
| no_ast_verification | VERIFY disabled and verification features hidden |
| no_risk_signals | only progress and λ features |
| no_evidence_answering | ANSWER_WITH_EVIDENCE disabled |

**What is reported.**

* Metrics with their denominators. A rate with a zero denominator is N/A.
* For RL, the mean ± std over seeds.
* 95% bootstrap CIs for coverage, accuracy-among-answered and hallucination rate, in `results_test.csv`.
* The risk–coverage curve over the λ grid and its area (AURC).

**Generator.** The local results use the **simulated** generator (`simulated-code-llm-v1`, format error rate 0.10, near-miss confusion 0.5). Live-LLM results for Qwen2.5-Coder-3B (NF4, batched greedy generation on a Colab T4) were produced with `notebooks/colab_generate_qwen.ipynb`; see `docs/results.md` Part A.
