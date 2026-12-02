# RepoGuard 2.0

Repository question answering that **answers only with verifiable evidence**. When it cannot answer reliably, it says so.

* A hybrid retriever finds code.
* An LLM drafts an answer as typed claims.
* An AST verifier checks every claim against the code.
* A reinforcement-learning controller decides, under a user risk setting λ, whether to search, inspect, verify, answer or abstain.

> Status: the full pipeline, benchmark, baselines, two RL learners and the evaluation run end-to-end on CPU with a
> **simulated** generator. Live Qwen2.5-Coder-3B runs need a GPU (`notebooks/colab_generate_qwen.ipynb`) and have
> **not** been executed. See `docs/limitations.md`.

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
# or everything in order:  $R all
```

Every experiment writes to a new `outputs/runs/<id>[_timestamp]/` folder; nothing is overwritten. Each folder holds:

* `manifest.json`: git state, config hash, dataset hashes, generator id;
* CSV/JSON results;
* `report.md` and figures.

## Live LLM (Colab, GPU)

Open `notebooks/colab_generate_qwen.ipynb` on a T4 runtime and run it top to bottom. It produces `data/generations/` and
`data/outcomes/` for `Qwen/Qwen2.5-Coder-3B-Instruct` (NF4). Training and evaluation can then run anywhere with:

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
| `docs/results.md` | measured results (simulated generator) |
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
