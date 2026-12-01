# RepoGuard — 20-Question Live Qwen RL Pilot Readiness Checklist

**Target Branch:** `fix/p0-pilot-readiness`  
**Model Target:** `Qwen/Qwen2.5-Coder-3B-Instruct` (`revision="main"`, `4-bit NF4`, `torch.float16`)  
**Scope:** Gate checks required before launching the 20-question interactive RL pilot and prior to scaling to full RL training.

---

## 1. Local & Containerized Engineering Gates (VERIFIED)

| Check | Status | Notes |
|---|---|---|
| CI workflow syntax & heredoc safety (`.github/workflows/ci.yml`) | PASSED | `yaml.safe_load` OK; heredoc tested inside `repoguard-ci:local` |
| Silent `MockLLM` defaults removed across library & CLIs | PASSED | Default `mock_mode=False`; fail-fast `ModelInferenceError` on load failure |
| Operation cache v2 provenance isolation (`operations_v2.db`) | PASSED | Isolates evidence, model, revision, mock flag, quantization, prompt hash, gen config |
| Empty `OperationCache` `__bool__` persistence fix | PASSED | Fresh SQLite DB writes & serves cache hits correctly |
| Genuine `VERIFY` draft lifecycle & stale draft invalidation | PASSED | Rejects empty draft, warns on zero claims, invalidates on `SEARCH`/`INSPECT` |
| Bounded `INSPECT` into `evidence_pool[0]` (0 LLM tokens) | PASSED | Traversal guard, line/char truncation, size/latency metadata |
| 18-dim normalized `StateVector` (`[0.0, 1.0]`, zero dead fields) | PASSED | Replaces dead `p_*` / `sample_consistency`; `risk_lambda / 5.0` |
| Grounded reward alignment + `_matches_fact` scoring | PASSED | Verified fact match `+1.0`, partial `+0.5*(k/n)`, side-claim penalty, `0` claims penalty, trap `-lambda` |
| YAML config wiring (`rl_config.yaml`, `model_config.yaml`) | PASSED | Shared loader in `src/repoguard/agent/config_loader.py` |
| Colab notebook updated (`notebooks/01_train_colab.ipynb`) | PASSED (Static JSON) | Branch selection, `--no-mock`, Drive SQLite MLflow URI, isolated `v2_live` checkpoints/cache |
| Full offline unit suite in `repoguard-ci:local` | PASSED | `251 passed, 10 deselected` (`-m "not integration and not dvc_data"`) |
| Integration & recovery suite in `repoguard-ci:local` | PASSED | `6 passed, 255 deselected` (`-m "integration and not dvc_data"`) |
| DVC data suite locally (`.venv`) | PASSED | `4 passed, 257 deselected` (`-m dvc_data`) |
| Strict Ruff & `compileall` & `pip check` | PASSED | Zero syntax, import, dependency, or Ruff errors on CI & P0 modules |

---

## 2. Live GPU / Google Colab Pilot Gates (**NOT VERIFIED LOCALLY — RUN IN COLAB**)

> Execute these steps on a Colab T4/A100 GPU runtime before running full 2,000-episode DQN / 1,500-episode REINFORCE training.

- [ ] **GPU Allocation Verification (Notebook Cell 4):** Confirm `torch.cuda.is_available() is True` and sufficient VRAM for 4-bit NF4 `Qwen/Qwen2.5-Coder-3B-Instruct`.
- [ ] **Branch & Editable Install (Notebook Cells 8 & 10):** Confirm `fix/p0-pilot-readiness` (or merged target branch) checked out and `import repoguard, bitsandbytes, transformers, torch, mlflow` succeed cleanly without `numpy` conflicts.
- [ ] **Live Frozen LLM Smoke Test (Notebook Cell 19):** Confirm `llm.runtime_info()` logs `llm_implementation=FrozenHuggingFaceLLM`, `quantization=4-bit`, `device=cuda`, non-empty output, >0 prompt/completion tokens, and persistence into `/content/drive/MyDrive/RepoGuard/data/cache/operations_live_v2.db`.
- [ ] **20-Episode Interactive Pilot Run (DQN, Live Qwen):**
  ```bash
  python scripts/train_agent.py \
    --algo dqn \
    --split train \
    --episodes 20 \
    --device cuda \
    --no-auto-resume \
    --checkpoint-dir /content/drive/MyDrive/RepoGuard/checkpoints/v2_live_pilot/dqn \
    --cache-db /content/drive/MyDrive/RepoGuard/data/cache/operations_live_v2.db \
    --mlflow-uri sqlite:////content/drive/MyDrive/RepoGuard/mlflow.db \
    --no-mock \
    --log-interval 1 \
    --save-interval 10
  ```
- [ ] **Pilot Sign-off Inspection:**
  1. Confirm startup log shows `LLM initialized: impl=FrozenHuggingFaceLLM | model=Qwen/Qwen2.5-Coder-3B-Instruct | rev=main | quant=4-bit | device=cuda`.
  2. Inspect `/content/drive/MyDrive/RepoGuard/data/cache/operations_live_v2.db` (`is_mock: false` entries persisted; repeat episodes observe cache hits without MockLLM contamination).
  3. Inspect `verify_support` and `matched_facts` progression in logs to confirm live Qwen drafts extract structural claims cleanly under `PROMPT_VERSION = "v2_structural"`.
  4. Verify MLflow run recorded cleanly in `/content/drive/MyDrive/RepoGuard/mlflow.db`.
- [ ] **Proceed Guard:** Do **not** resume any pre-P0 mock checkpoint into `v2_live` training (`StateVector` indices 6–9, 12, and 17 changed semantics).
