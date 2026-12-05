# RepoGuard 2.0

Repository question answering that **answers only with verifiable evidence**. When it cannot answer reliably, it says so.

* A hybrid retriever finds code.
* An LLM drafts an answer as typed claims.
* An AST verifier checks every claim against the code.
* A reinforcement-learning controller decides, under a user risk setting λ, whether to search, inspect, verify, answer or abstain.

> Status: the full pipeline runs end to end. It has been evaluated with two generators, and **their numbers are kept separate**:
>
> * **Real LLM:** Qwen2.5-Coder-3B-Instruct (NF4). Generations were batched greedy on one Colab T4, 1,936 unique prompts.
> * **Simulated:** a rule-based stand-in used for offline development.
>
> See `docs/results.md` (Part A Qwen, Part B simulated) and `docs/limitations.md`.

## Headline results on real Qwen (test split, 90 questions, unseen repositories, λ = 1)

| policy | coverage | hallucination (of answered) | reward |
|---|---|---|---|
| LLM only | 93.3% | 69.0% | −0.505 |
| RAG | 82.2% | 35.1% | 0.094 |
| RAG + verify | 62.2% | 23.2% | 0.170 |
| rule-based controller | 47.8% | **0.0%** | **0.431** |
| DQN controller (5 seeds) | 54.9 ± 2.9% | 8.4 ± 2.7% | 0.403 ± 0.019 |
| REINFORCE (5 seeds) | 61.6 ± 18.1% | 23.3 ± 25.6% | 0.176 ± 0.384 |

* Evidence plus risk-aware abstention cuts hallucination sharply.
* On Qwen the hand-written rule-based controller beats DQN at λ ≥ 1. DQN wins only at λ = 0.25.
* REINFORCE is unstable: seed 3 collapsed.
* The very low hallucination rates (< 0.5%) seen with the simulator do **not** hold for learned controllers on Qwen.

Committed reports and figures: `docs/results_qwen/`. Worked examples: `docs/demo.md`.
The manifests record `dirty: True` only because the Colab run added a helper script and data symlinks to the cloned code.

## Quick start (local, CPU, no model download)

```bash
cd repoguard_v2
python -m venv .venv --system-site-packages      # reuses an existing torch / numpy if present
.venv/Scripts/python -m pip install -e . --no-deps    # (Linux/macOS: .venv/bin/python)
.venv/Scripts/python -m pytest                   # 79 tests, ~20 s

R=".venv/Scripts/python -m repoguard_v2.cli"
$R fetch            # 10 pinned repositories (shallow, ~20 MB)
$R index            # AST indexes
$R benchmark        # 433 questions, audited
$R outcomes         # retrieval + generation + verification for every question (simulated LLM)
$R retrieval-eval   # M4 report
$R features         # M7 feature report
$R simulate         # M8 reward gate (must pass before training)
$R experiment       # M9/M10: RL (5 seeds) + baselines + ablations on test   (~15 min CPU)
$R ask --repo requests --question "Which file defines the function \`requests.api.get\`?"
$R ask --repo requests --risk-lambda 4 --policy outputs/runs/<run>/E_dqn_seed0.pt --question "..."
# Qwen checkpoints (git-ignored) go in outputs/runs/qwen/m9_m10_main/; see docs/demo.md
# or everything in order:  $R all
```

Every experiment writes to a new `outputs/runs/<id>[_timestamp]/` folder; nothing is overwritten. Each folder holds:

* `manifest.json`: git state, config hash, dataset hashes, generator id;
* CSV/JSON results;
* `report.md` and figures.

## Live LLM (Colab, GPU)

Open `notebooks/colab_generate_qwen.ipynb` on a T4 runtime and run it top to bottom. It produces `data/generations/` and
`data/outcomes/` for `Qwen/Qwen2.5-Coder-3B-Instruct` (NF4). Generation is batched, greedy, with left padding. These
files are committed for the main retrieval config and the `no_dense` / `no_symbol` ablations, so the cached replay runs without a GPU. Training and evaluation can then run anywhere with:

```bash
$R experiment --set llm.backend=cached --set 'llm.cached_model_id="Qwen/Qwen2.5-Coder-3B-Instruct@main:nf4"'
```

## Documentation

| file | contents |
|---|---|
| `docs/architecture.md` | components (what / why / how), information flow, how unsupported answers are prevented |
| `docs/algorithms.md` | retrieval, verification, MDP, DQN, REINFORCE, baselines |
| `docs/reward.md` | reward, decision-theoretic derivation, the reward gate |
| `docs/features.md` | the 32 state features |
| `docs/methodology.md` | repositories, splits, benchmark, evaluation protocol |
| `docs/results.md` | measured results: Part A real Qwen, Part B simulated generator |
| `docs/results_qwen/` | committed Qwen reports, CSVs, figures and manifests |
| `docs/demo.md` | real `ask` outputs on Qwen, with commands |
| `docs/limitations.md` | what is missing or uncertain |
| `docs/viva.md` | plain-language summary and likely questions |
| `docs/adr.md` | design decisions |

## Layout

```
configs/        default.yaml (all hyper-parameters), repos.yaml (pinned repositories + splits)
src/repoguard_v2/
  ingestion/    repository loading, AST parsing      indexing/   chunking, index store
  retrieval/    bm25, dense, symbol, structural, hybrid, metrics
  llm/          prompts, simulated generator, Qwen + cached backends
  claims/       claim extraction                     verification/  AST verifier
  risk/         state features                       benchmark/  question generation + audit
  controller/   outcomes, env, reward, simulation, baselines, dqn, reinforce, train
  evaluation/   metrics, report, retrieval eval      experiments/  runners, manifests
  pipeline.py   stage glue + caching                 cli.py      `repoguard2` command
tests/          unit + integration tests (mini repository fixture, no network)
notebooks/      Colab notebook for live Qwen generation
docs/           documentation
```
