# Viva notes

## The project in five sentences (for a non-specialist)

1. People ask AI assistants questions about a codebase, and the assistants confidently invent functions, files and parameters that do not exist.
2. RepoGuard makes the assistant show its work: every factual statement in an answer becomes a small claim ("`get` is defined in `api.py`"), and a checker built from the program's own syntax tree confirms or refutes it.
3. A small learned controller decides, for each question, whether to look up code, check a draft, answer or politely decline.
4. The user sets how cautious it should be: a dial λ, where higher means "only answer if you are very sure".
5. We test it on 10 open-source projects with questions whose correct answers are known, including trick questions about things that do not exist, and compare it against simpler systems.

## Research contribution

* **Claim-level, AST-grounded verification of answers.** Every answer is decomposed into typed claims and checked against the code. This removes hallucinations: RAG hallucinates in 16.1% of its answers on test, verifying or trap-aware controllers in 0-0.4%. As a *controller signal* it is highly informative (verified-claim ratio predicts a correct answer with AUROC 0.95), but with the simulated generator the step-0 question features were already enough. The no_ast_verification ablation lost nothing, which we report.
* **Risk-conditioned control with a decision-theoretic reward.** One controller covers a range of risk settings, and λ has an exact meaning (the minimum probability of being correct needed to answer).
* **A reward gate before training.** The reward is checked to make sure it does not make abstention optimal, which was the v1 failure, before any training starts.
* **An honest evaluation.** It includes strong non-RL baselines (a supervised risk model on the same features), repository-level splits, rates with denominators, and collapse detection.

## Likely questions and answers

**Q: Why reinforcement learning? Couldn't a threshold do it?**
The comparison is in the results:

* DQN beats RAG, RAG+verify, the confidence threshold and the supervised logistic model at every λ.
* It does **not** significantly beat our hand-written rule-based controller: it is ahead at λ = 0.25, 2 and 4, behind at 0.5 and 1, and every difference is within noise.
* RL's real advantage is that it learned an equally good policy, including when to skip verification, without anyone writing the rules, and it adapts to λ (coverage 56% → 48%).
* With a real LLM, whose failure modes are harder to hand-code, that advantage may grow. That is untested.

**Q: Isn't the controller just learning the question templates?**
Partly possible; this is named as a threat to validity.

* The test repositories are unseen, so it cannot memorise symbols.
* The no_risk_signals ablation shows how much comes from the features and how much from λ and progress alone.

**Q: What does "hallucination" mean in your metrics?**
An answer that contains a claim the AST verifier refutes, or any answer to a question that has no valid answer (a trap). The rate is reported over answered questions, with the denominator.

**Q: Why are your results from a simulated LLM?**
There is no GPU locally.

* The simulator reproduces the error types that matter, at chosen rates. It lets the whole pipeline be built, tested and evaluated reproducibly.
* The Qwen run is prepared (Colab notebook). Its numbers are not reported because it has not been run.
* All result files carry the generator id.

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

**Q: Why is INSPECT never used?**
With the simulated generator, inspecting more code never changed the answer: L1 and L2 outcomes were identical for all 433 questions. INSPECT only costs reward, and the controller correctly learned to skip it. Whether it helps a real LLM is an open question.

**Q: Why does dense retrieval not help?**
The dense method is LSA, a linear method with no neural model. On code-identifier questions it adds nothing beyond BM25 plus symbol lookup: on test, hybrid without dense scores R@5 0.892 vs 0.868 with it. A neural code encoder might differ; it is pluggable.

**Q: How would you extend this?**
* Run the live LLM.
* Add behavioural questions with test-execution-based verification.
* Train the controller on live outcomes.
* Add other languages via tree-sitter.
* Run a user study on the λ dial.
