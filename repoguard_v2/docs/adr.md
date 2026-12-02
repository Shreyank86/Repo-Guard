# Architecture decision records

**ADR-1 · Separate implementation in `repoguard_v2/` on branch `repoguard-v2`.**
v1 code, data and results stay untouched and remain reproducible. v2 reads v1 data (the retrieval benchmark) read-only.

**ADR-2 · Saved-outcome environment instead of calling the LLM inside the RL loop.**
The generator is frozen and decodes greedily, so each question has three reachable contexts. Pre-computing them makes RL training cost seconds, not GPU-days, and makes every episode reproducible. The cost: the controller cannot change the prompt or sample alternative drafts.

**ADR-3 · "Supported" is kept apart from "correct".**
Verification (runtime, label-free) decides whether claims are backed by code. Correctness (gold facts) is only used for the reward and evaluation. The controller never sees gold labels.

**ADR-4 · Structured JSON output with an explicit refusal status.**
The model's refusal is distinct from the controller's ABSTAIN and from a wrong answer. Malformed output falls back to prose extraction and is flagged, never silently dropped.

**ADR-5 · Decision-theoretic reward with λ in the state.**
One network covers the whole risk range. λ has an operational meaning: the minimum probability of being right that is needed before answering.

**ADR-6 · Reward gate before training.**
v1 trained on a reward under which abstaining was optimal. v2 enumerates all action sequences on real outcome tables first. The first gate (a share-based proxy) was replaced by a direct bias test after diagnosis (see reward.md). Both are reported.

**ADR-7 · Offline dense retrieval (LSA) instead of a neural encoder by default.**
No model download is needed; a sentence-transformer backend can be plugged in. The measurement shows LSA adds nothing on this benchmark (hybrid_no_dense ≥ hybrid_all on dev and test). It is kept so the ablation can be reported, and `retrieval.methods` can drop it.

**ADR-8 · Repository-level splits and AST-generated benchmark.**
These prevent leakage across splits and give gold answers that are provably correct. The cost: questions are structural, not behavioural.

**ADR-9 · Simulated generator for offline development; Qwen2.5-Coder-3B (NF4) via Colab.**
There is no local GPU. The simulator is deterministic and rule-based, and is calibrated to make the errors that matter (guessing without evidence, near-miss conflation, wrong-path compliance, format errors). Every result file records which generator produced it.

**ADR-10 · Minimal dependencies.**
numpy, pyyaml, torch (+ matplotlib for figures, already installed). transformers / accelerate / bitsandbytes are only needed for the optional `llm` extra.
