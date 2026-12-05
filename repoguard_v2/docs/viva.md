# Viva notes

## The project in five sentences (for a non-specialist)

1. People ask AI assistants questions about a codebase, and the assistants confidently invent functions, files and parameters that do not exist.
2. RepoGuard makes the assistant show its work: every factual statement in an answer becomes a small claim ("`get` is defined in `api.py`"), and a checker built from the program's own syntax tree confirms or refutes it.
3. A small learned controller decides, for each question, whether to look up code, check a draft, answer or politely decline.
4. The user sets how cautious it should be: a dial λ, where higher means "only answer if you are very sure".
5. We test it on 10 open-source projects with questions whose correct answers are known, including trick questions about things that do not exist, and compare it against simpler systems.

## Research contribution

* **Claim-level, AST-grounded verification of answers.** Every answer is decomposed into typed claims and checked against the code.
  * *Real Qwen (test, λ = 1):* LLM only hallucinates in 69.0% of its answers, RAG in 35.1%, and RAG + verify in 23.2%. The rule-based controller reaches 0.0% at 47.8% coverage, and DQN 8.4%.
  * The verified-claim ratio predicts a correct answer with AUROC 0.80 on Qwen.
  * Removing AST verification from DQN costs about 0.05 reward at λ ≥ 2.
  * *Simulated generator only:* controllers stayed at 0–0.4% and the ablation lost nothing. Do not quote those numbers as real-LLM results.
* **Risk-conditioned control with a decision-theoretic reward.** One controller covers a range of risk settings, and λ has an exact meaning (the minimum probability of being correct needed to answer).
* **A reward gate before training.** The reward is checked to make sure it does not make abstention optimal, which was the v1 failure, before any training starts.
* **An honest evaluation.** It includes strong non-RL baselines (a supervised risk model on the same features), repository-level splits, rates with denominators, and collapse detection.

## Likely questions and answers

**Q: Why reinforcement learning? Couldn't a threshold do it?**
The comparison is in the results:

* On real Qwen, DQN beats RAG, RAG+verify, the confidence threshold and the supervised logistic model at every λ.
* It does **not** beat our hand-written rule-based controller. It is ahead only at λ = 0.25 (0.484 vs 0.460), ties at 0.5, and is behind at λ = 1, 2 and 4 (0.403 vs 0.431, 0.362 vs 0.414, 0.296 vs 0.381).
* The rule-based controller never hallucinated on Qwen's test answers. DQN did in 8.4% at λ = 1, partly because it sometimes answers without evidence.
* With the simulator the two were tied. The hope that RL's advantage grows with a real LLM was tested and **not** confirmed.
* What RL still shows: it learns a reasonable, λ-adaptive policy (coverage 63% → 47%) without hand-written rules.

**Q: Isn't the controller just learning the question templates?**
Partly possible; this is named as a threat to validity.

* The test repositories are unseen, so it cannot memorise symbols.
* The no_risk_signals ablation shows how much comes from the features and how much from λ and progress alone.

**Q: What does "hallucination" mean in your metrics?**
An answer that contains a claim the AST verifier refutes, or any answer to a question that has no valid answer (a trap). The rate is reported over answered questions, with the denominator.

**Q: Are your results from a real LLM?**
Yes, from Qwen2.5-Coder-3B-Instruct (4-bit NF4) run on a Colab T4.

* There were 1,936 unique prompts (main retrieval config plus the no_dense and no_symbol ablations). Generation was batched greedy with left padding, a single run.
* We also kept the simulated-generator results, which were used to build and test the pipeline without a GPU. They are reported separately and labelled. Every result file carries the generator id.
* The manifests show `dirty: True` only because the Colab run added a helper script and data symlinks to the cloned code.

**Q: Is REINFORCE reliable?**
No. On Qwen, seed 3 never left the always-abstain value on validation (best val reward −0.144). Its test checkpoint answered every question without evidence and hallucinated in 69% of answers. Two other seeds were flagged for collapse and recovered. This is reported, not hidden; DQN is the RL method we rely on.

**Q: How do you stop the system from answering without support?**
Four layers:

1. The prompt only allows evidence-based answers.
2. Answers must be given as claims.
3. Claims are verified against the AST.
4. The controller sees the verification result and is penalised by λ for unsupported or refuted answers.

An answer with zero claims never counts as verified.

**Q: What went wrong in v1 and how do you know it is fixed?**
In v1, abstaining was optimal under the reward, and the fresh network already abstained on 99.75% of random states.

* In v2 the reward simulation shows ABSTAIN is never optimal when a correct answer is reachable.
* The training logs report the controller's abstain share before and after training.
* Collapse detection caught one REINFORCE seed that did collapse. It is reported, not hidden.

**Q: What does DQN learn, concretely?**
The value of each action in each state.

* After SEARCH and VERIFY with all claims verified, ANSWER_WITH_EVIDENCE has the highest value.
* With a refuted claim, or a near-miss name at step 0, ABSTAIN has the highest value.
* λ shifts these values, because it scales the penalty of a wrong answer.

**Q: Does INSPECT help?**
* With the simulated generator, no: L1 and L2 outcomes were identical for all 433 questions.
* With Qwen, yes: more context changes the answer on 232 of 433 questions, and SEARCH → INSPECT → ANSWER_WITH_EVIDENCE is the best fixed strategy on the training split.

**Q: What do the ablations show on Qwen?**
* no_dense and no_symbol: no loss at controller level; the differences are within seed noise.
* no_ast_verification: small loss at high λ.
* no_risk_signals: collapses to RAG at low λ and to always-abstain at λ ≥ 2.
* no_evidence_answering: fails.

**Q: Why does dense retrieval not help?**
The dense method is LSA, a linear method with no neural model. On code-identifier questions it adds nothing beyond BM25 plus symbol lookup: on test, hybrid without dense scores R@5 0.892 vs 0.868 with it. A neural code encoder might differ; it is pluggable.

**Q: How would you extend this?**
* Repeat the Qwen generation (sampling seeds, unbatched) to measure generation variance; try a larger model.
* Add behavioural questions with test-execution-based verification.
* Train the controller on live outcomes.
* Add other languages via tree-sitter.
* Run a user study on the λ dial.
