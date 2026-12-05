# Limitations and incomplete work

## Not done (and therefore not claimed)

1. **One live LLM, one run.** Qwen2.5-Coder-3B (NF4) results now exist (`docs/results.md`, Part A). They come from a single batched greedy generation run on one Colab T4 with no repeat generations, so generation variance is not measured. The earlier results come from the **simulated generator** (`simulated-code-llm-v1`), a deterministic rule-based stand-in:
   * It answers from matching evidence.
   * It guesses without evidence.
   * It conflates near-miss names with probability 0.5.
   * It complies with wrong-path premises half of the time.
   * It produces malformed output 10% of the time.

   Its error rates were **chosen, not measured** from Qwen. Several simulated conclusions did not survive on Qwen: hallucination near 0% for learned controllers, DQN matching the rule-based controller, and INSPECT being useless.
2. **The simulator makes INSPECT useless.** It answers from the top matching chunk, so L1 and L2 produced identical outcomes on every question. With Qwen, L2 differs from L1 on 232 of 433 questions, and SEARCH → INSPECT → ANSWER_WITH_EVIDENCE is the best fixed strategy.
3. **No behavioural questions.** The benchmark is structural: definitions, imports, parameters, calls. Questions such as "what does `x` return when …" cannot be gold-labelled or verified from the AST, so they are out of scope for both the benchmark and the verifier.
4. **No human audit of the benchmark.** It is checked automatically (every gold fact re-verified, every trap premise checked false), but nobody has read through the questions for naturalness.
5. **Python only.** Other files are indexed as text (README, config) but get no AST support.

## Threats to validity

* **Small test set.** 90 questions from 2 repositories, so the confidence intervals are wide (see the `*_ci95` columns). Differences of a few points between policies are not significant.
* **Same-template questions.** Train and test questions come from the same templates. The controller may learn template cues (intent features) that would not transfer to free-form user questions.
* **Verifier coverage.** Dynamic Python (getattr, monkey-patching, decorators that wrap functions) is outside static analysis. Such claims are marked UNSUPPORTED, never VERIFIED, but some true claims are thereby penalised.
* **Simulator–verifier coupling.** The simulator's claims use the same claim schema the verifier checks, so the format-error rate is the only extraction difficulty it models. A real LLM will produce harder-to-parse output.
* **Dense LSA is weak.** LSA does not help retrieval here. The "no_dense" ablation therefore measures LSA, not neural dense retrieval in general.

## RL-specific observations

* **REINFORCE collapse.** REINFORCE with seed 0 collapsed into always-ABSTAIN. The untrained policy already abstained everywhere, and on-policy learning never saw the alternatives often enough. Collapse detection flagged it and it is included in the results; seeds were not cherry-picked. Possible fixes, not implemented: a higher entropy coefficient early in training, or initialising the output layer to a uniform policy.
* **Saved outcomes.** Training on saved outcomes means the controller cannot learn to re-prompt or to request different evidence; it only chooses among the three pre-computed contexts.
