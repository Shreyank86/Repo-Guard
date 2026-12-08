# Run the RepoGuard research workspace

On the prepared Windows machine, run `start-workspace.cmd` in the repository root and open **http://127.0.0.1:8000/app/**. This local checkout reuses the installed Python 3.11 runtime and packages available on the development machine. For a portable installation on a different machine, use the setup below.

## Evaluator walkthrough

1. Open **Real-Qwen benchmark demo**. Choose a held-out question and a risk penalty. Compare the direct Qwen draft, the rule-based decision trace and the DQN decision trace for that same case. This path uses the saved Qwen generations from the research run. It works on CPU.
2. Upload the included [Python demo ZIP](sample-repository.zip) or a small Python ZIP of your own. The server builds its AST and retrieval index and shows its file and symbol counts. Ask where a named function is defined, open a source citation, then run the same question with the other controller. Try a nonexistent function. Uploaded-repo answers use the generator named on the screen. The default CPU generator is simulated.
3. Point out which actions the policy actually selected. The v2 outcome-table pipeline precomputes candidate drafts and diagnostic checks at three evidence levels. A displayed diagnostic verdict alone does not establish that the controller chose VERIFY. Each request returns a complete answer, and the server stores the exchange in the repository history.

## Fresh checkout (PowerShell, Node 24 and Python 3.11)

From the repository root:

```powershell
py -3.11 -m venv repoguard_v2/.venv
$python = ".\repoguard_v2\.venv\Scripts\python.exe"
& $python -m pip install -e "./repoguard_v2[web,dev]"
& $python repoguard_v2/scripts/prepare_demo_policy.py
Push-Location frontend
npm ci
npm test
npm run build
Pop-Location
& $python -m pytest repoguard_v2/tests
& $python -m uvicorn repoguard_v2.web:app --host 127.0.0.1 --port 8000
```

Alternatively, `docker compose up --build` packages the CPU demo, builds its DQN checkpoint and persists workspace data in a named volume. Visit `/docs` for the API. The raw ZIP upload accepts a filename in the query string and archive bytes as its request body. Indexing completes before a successful response. `/api/health` reports generator configuration and checkpoint presence.

## Model and account configuration

- For new questions using live Qwen, use a CUDA-capable machine, install `.[web,llm]` from repoguard_v2, set `RG_GENERATOR=qwen` and configure `RG_MODEL_REVISION` to an exact Hugging Face revision. Validate live inference separately. The historical cache identifier contains the mutable revision name `main`. Recover the original snapshot SHA from the training machine before claiming an exact reconstruction.
- The local demo uses a browser cookie and a separate on-disk workspace per browser. Keep the default loopback binding for classroom use.
- For a hosted Cognito login, configure an OIDC app client with authorization-code flow, PKCE, scopes `openid email`, and callback `https://YOUR-HOST/auth/callback`. Set `RG_COGNITO_ISSUER` to the user-pool issuer, `RG_COGNITO_CLIENT_ID`, optional confidential-client `RG_COGNITO_CLIENT_SECRET`, `RG_PUBLIC_URL` to the HTTPS origin and `RG_SESSION_SECRET` to a random deployment secret. Use a trusted HTTPS reverse proxy. Hosted signup and recovery depend on user-pool settings. Test two accounts for isolation, sign-out and expiry before enabling private uploads. The OIDC adapter uses Authlib's discovery and ID-token validation. Sign-out clears the local app session.
- `RG_DATA` overrides local workspace storage. `RG_CHECKPOINT` specifies a trusted local DQN checkpoint. Keep secrets and uploaded source outside Git.
- The standalone frontend HTML is still the local GUI preview. For server-backed workflows open `/app/`.

## Reproduce the ANN comparison

`python repoguard_v2/scripts/compare_controllers.py` uses the committed real-Qwen outcomes. The supervised baseline is a next-action MLP with the DQN hidden sizes. Its best-return action labels come from exhaustive legal continuations on training cases. It sees only the current observation at inference. MLP weights are selected on validation reward. Rule-based, supervised MLP and DQN use identical cases, action masks, budgets and risk settings. The experiment also retrains DQN with retrieval or verification features hidden. Per-seed results across five risk settings are in `controller_comparison.csv`. This experiment reuses an existing test benchmark and should be described as a follow-up analysis.

## Independent review

Use `review/questions.csv` for twelve additional questions from three package versions outside the original benchmark. Have two reviewers work independently before opening `review/reference.csv`, which records the AST-derived draft labels and source hashes. Resolve disagreements, include fresh questions written by the reviewers, and record results separately from the original 90-question test. For the original benchmark review `data/benchmark/test.jsonl` against the pinned source. The independent judgments and live-Qwen evaluation of the new set are pending.
