"""Gymnasium-Compatible Reinforcement Learning Environment for RepoGuard.

Owner: Member 3 (RL Environment, Training & Model Integration)

Observation Space: Box(low=0.0, high=1.0, shape=(18,), dtype=np.float32)
Action Space: Discrete(6) -> SEARCH (0), INSPECT (1), VERIFY (2), ANSWER (3), ANSWER_WITH_EVIDENCE (4), ABSTAIN (5)
"""

from __future__ import annotations

import logging
import math
import random
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class Discrete:
    """Discrete action space matching Gymnasium Discrete specification."""

    def __init__(self, n: int) -> None:
        self.n = n

    def sample(self) -> int:
        return random.randint(0, self.n - 1)

    def contains(self, x: Any) -> bool:
        return isinstance(x, (int, np.integer)) and 0 <= x < self.n


class Box:
    """Continuous observation space matching Gymnasium Box specification."""

    def __init__(
        self, low: float, high: float, shape: tuple[int, ...], dtype: Any = np.float32
    ) -> None:
        self.low = float(low)
        self.high = float(high)
        self.shape = shape
        self.dtype = dtype

    def sample(self) -> np.ndarray:
        return np.random.uniform(self.low, self.high, size=self.shape).astype(self.dtype)

    def contains(self, x: Any) -> bool:
        arr = np.asarray(x)
        return bool(
            arr.shape == self.shape
            and np.all(arr >= self.low)
            and np.all(arr <= self.high)
        )


class spaces:
    Discrete = Discrete
    Box = Box


class Env:
    """Base Environment specification."""

    pass


from repoguard.agent.action_executor import (  # noqa: E402
    ActionExecutor,
    ActionResult,
    GenerationOutcome,
    classify_generation_outcome,
)
from repoguard.agent.cache import OperationCache  # noqa: E402
from repoguard.evaluation.benchmark import BenchmarkCase  # noqa: E402
from repoguard.evaluation.benchmark_scoring import _matches_fact  # noqa: E402
from repoguard.llm import LLMService  # noqa: E402
from repoguard.retrieval.retriever import Retriever  # noqa: E402
from repoguard.retrieval.signals import (  # noqa: E402
    DEFAULT_MIN_EVIDENCE_SCORE,
    SignalExtractor,
    _mentions,
)
from repoguard.schemas import (  # noqa: E402
    Evidence,
    FreeSignals,
    IndexArtifacts,
    RLAction,
    StateVector,
)
from repoguard.verification.claim_extractor import extract_claims  # noqa: E402
from repoguard.verification.models import VerdictStatus, VerificationResult  # noqa: E402
from repoguard.verification.verifier import verify  # noqa: E402

logger = logging.getLogger(__name__)

ACTION_LOOKUP = [
    RLAction.SEARCH,
    RLAction.INSPECT,
    RLAction.VERIFY,
    RLAction.ANSWER,
    RLAction.ANSWER_WITH_EVIDENCE,
    RLAction.ABSTAIN,
]

MAX_ENTROPY_REF = 3.0


class SemanticOutcome(str, Enum):
    """Canonical nine-outcome reward taxonomy for RepoGuard episodes."""

    CORRECT_ANSWER = "correct_answer"
    PARTIALLY_SUPPORTED_ANSWER = "partially_supported_answer"
    UNSUPPORTED_ANSWER = "unsupported_answer"
    REFUTED_ANSWER = "refuted_answer"
    EXPLICIT_LLM_ABSTAIN = "explicit_llm_abstain"
    CONTROLLER_ABSTAIN = "controller_abstain"
    CLAIM_EXTRACTION_FAILURE = "claim_extraction_failure"
    MALFORMED_GENERATION = "malformed_generation"
    INCONCLUSIVE_VERIFICATION = "inconclusive_verification"


def normalize_entropy(raw_entropy: float) -> float:
    """Normalize Shannon entropy (nats) into [0.0, 1.0]."""
    return float(min(1.0, max(0.0, float(raw_entropy) / MAX_ENTROPY_REF)))


class RepoGuardEnv(Env):
    """RepoGuard sequential decision-making environment."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        benchmark_cases: list[BenchmarkCase],
        indexes: dict[str, IndexArtifacts],
        repos_dir: Path | str | None = None,
        llm_service: LLMService | None = None,
        cache: OperationCache | None = None,
        r_correct: float = 1.0,
        r_partial_scale: float = 0.5,
        r_unsupported_scale: float = 0.2,
        r_unsupported_lambda_cap: float = 2.5,
        r_refuted_scale: float = 1.0,
        r_abstain: float = 0.0,
        r_abstain_answerable: float = -0.25,
        r_extraction_failure: float = -0.1,
        r_malformed: float = -0.1,
        c_token: float = 0.2,
        token_budget_ref: int = 2000,
        c_step: float = 0.01,
        lambda_min: float = 0.25,
        lambda_max: float = 5.0,
        max_steps: int = 4,
        max_new_tokens: int = 128,
        temperature: float = 0.1,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> None:
        super().__init__()
        self.benchmark_cases = benchmark_cases
        self.indexes = indexes
        self.repos_dir = Path(repos_dir) if repos_dir else Path("data/repos")
        # Live Qwen is the default; MockLLM must be passed explicitly for tests.
        self.llm_service = llm_service or LLMService(mock_mode=False)
        self.cache = cache

        # Rewards & Cost Hyperparameters (aligned with configs/rl_config.yaml)
        self.r_correct = float(r_correct)
        self.r_partial_scale = float(r_partial_scale)
        self.r_unsupported_scale = float(r_unsupported_scale)
        self.r_unsupported_lambda_cap = float(r_unsupported_lambda_cap)
        self.r_refuted_scale = float(r_refuted_scale)
        self.r_abstain = float(r_abstain)
        self.r_abstain_answerable = float(r_abstain_answerable)
        self.r_extraction_failure = float(r_extraction_failure)
        self.r_malformed = float(r_malformed)
        self.c_token = float(c_token)
        self.token_budget_ref = int(token_budget_ref)
        self.c_step = float(c_step)
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.max_steps = int(max_steps)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)

        # Action and Observation Spaces
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(18,), dtype=np.float32)

        # Pre-build retrievers and signal extractors per indexed repository
        self.retrievers: dict[str, Retriever] = {}
        self.signal_extractors: dict[str, SignalExtractor] = {}
        for name, idx in self.indexes.items():
            repo_root = self.repos_dir / name
            retriever = Retriever(idx, repo_root=repo_root if repo_root.is_dir() else None)
            self.retrievers[name] = retriever
            self.signal_extractors[name] = SignalExtractor(retriever)

        # Episode State
        self.current_case: BenchmarkCase | None = None
        self.current_signals: FreeSignals | None = None
        self.current_executor: ActionExecutor | None = None
        self.current_lambda: float = 1.0
        self.current_step: int = 0
        self.done: bool = False
        self.tokens_spent: int = 0
        self.evidence_pool: list[Evidence] = []
        self.last_draft_text: str = ""
        self.last_draft_context_hash: str | None = None
        self.last_draft_mode: str | None = None
        self.last_verification: VerificationResult | None = None
        self.last_generation_result: Any = None
        self.last_generation_outcome: GenerationOutcome | None = None
        self.last_semantic_outcome: SemanticOutcome | None = None
        self._charged_draft_keys: set[tuple[str, str]] = set()
        self.state: StateVector = StateVector()

    def _current_context_hash(self, mode: str | None = None) -> str:
        """Return context hash for the requested generation mode or active evidence pool."""
        if mode == "direct" or (mode is None and not self.evidence_pool):
            return ActionExecutor.compute_context_hash(None)
        return ActionExecutor.compute_context_hash(self.evidence_pool)

    def _invalidate_draft(self) -> None:
        """Invalidate any draft/verification computed prior to new SEARCH or INSPECT evidence."""
        self.last_draft_text = ""
        self.last_draft_context_hash = None
        self.last_draft_mode = None
        self.last_verification = None
        self.last_generation_outcome = None
        self.last_semantic_outcome = None
        self.state.did_verify = 0.0
        self.state.verify_support = 0.0
        self.state.entropy = 0.0
        self.state.min_token_prob = 0.0

    def _has_valid_draft(self, mode: str | None = None) -> bool:
        """Check whether a non-empty draft exists for the current evidence context."""
        if not self.last_draft_text.strip():
            return False
        target_mode = mode or ("evidence" if self.evidence_pool else "direct")
        if self.last_draft_mode != target_mode:
            return False
        return self.last_draft_context_hash == self._current_context_hash(target_mode)

    def _refresh_retrieval_state(self) -> None:
        """Synchronize retrieval-derived StateVector features after SEARCH or INSPECT."""
        ev = self.evidence_pool
        if not ev:
            self.state.retr_top1 = 0.0
            self.state.retr_margin = 0.0
            self.state.evidence_count = 0.0
            self.state.missing_evidence = 1.0
            self.state.passage_mentions_symbol = 0.0
            return

        sims = sorted((float(e.similarity_score) for e in ev), reverse=True)
        self.state.retr_top1 = float(min(1.0, max(0.0, sims[0])))
        margin = sims[0] - (sims[1] if len(sims) > 1 else 0.0)
        self.state.retr_margin = float(min(1.0, max(0.0, margin)))
        strong = [e for e in ev if e.similarity_score >= DEFAULT_MIN_EVIDENCE_SCORE]
        self.state.evidence_count = float(min(1.0, len(strong) / 5.0))
        self.state.missing_evidence = 1.0 if len(strong) == 0 else 0.0

        if self.current_signals and self.current_signals.named_symbols:
            top_text = f"{ev[0].associated_symbol or ''}\n{ev[0].snippet}"
            self.state.passage_mentions_symbol = (
                1.0
                if any(_mentions(top_text, n) for n in self.current_signals.named_symbols)
                else 0.0
            )

    def _generate_and_store_draft(self, mode: str) -> tuple[ActionResult, int]:
        """Generate (or reuse valid) LLM draft for the current context without double-charging."""
        assert self.current_case is not None
        assert self.current_executor is not None
        ctx_hash = self._current_context_hash(mode)

        if self._has_valid_draft(mode):
            res = ActionResult(
                action=RLAction.ANSWER_WITH_EVIDENCE if mode == "evidence" else RLAction.ANSWER,
                success=True,
                output=self.last_draft_text,
                tokens_used=0,
                metadata={
                    "reused_episode_draft": True,
                    "context_hash": ctx_hash,
                    "entropy": self.state.entropy * MAX_ENTROPY_REF,
                    "min_token_prob": self.state.min_token_prob,
                },
            )
            return res, 0

        if mode == "evidence":
            res = self.current_executor.execute_answer_with_evidence(
                self.current_case.question, self.evidence_pool
            )
        else:
            res = self.current_executor.execute_answer(self.current_case.question)

        self.last_draft_text = str(res.output or "")
        self.last_draft_context_hash = ctx_hash
        self.last_draft_mode = mode
        self.last_verification = None
        self.last_generation_result = res.metadata.get("generation_result")

        self.state.entropy = normalize_entropy(res.metadata.get("entropy", 0.0))
        self.state.min_token_prob = float(
            min(1.0, max(0.0, res.metadata.get("min_token_prob", 0.0)))
        )

        charge_key = (mode, ctx_hash)
        charged_tokens = 0
        if charge_key not in self._charged_draft_keys:
            charged_tokens = int(res.tokens_used)
            self._charged_draft_keys.add(charge_key)
        return res, charged_tokens

    def valid_action_mask(self) -> list[bool]:
        """Compute valid-action mask for current state.

        Index order:
        0: SEARCH, 1: INSPECT, 2: VERIFY, 3: ANSWER, 4: ANSWER_WITH_EVIDENCE, 5: ABSTAIN
        """
        # Enforce strict max_steps bound: final allowed step (current_step == max_steps - 1)
        # must choose a terminal action so env.step() never exceeds max_steps.
        if self.current_step >= max(0, self.max_steps - 1):
            return [False, False, False, True, len(self.evidence_pool) > 0, True]

        mask = [
            not bool(self.state.did_search),  # SEARCH (at most once)
            bool(not self.state.did_inspect and len(self.evidence_pool) > 0),  # INSPECT (requires evidence)
            not bool(self.state.did_verify),  # VERIFY (at most once per current evidence state)
            True,  # ANSWER (always available)
            len(self.evidence_pool) > 0,  # ANSWER_WITH_EVIDENCE (requires evidence)
            True,  # ABSTAIN (always available)
        ]
        return mask

    def reset(
        self,
        case_index: int | None = None,
        risk_lambda: float | None = None,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment to step 0 with a benchmark question and risk slider."""
        _ = options  # Preserve Gymnasium reset(options=...) signature compatibility
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        if case_index is not None:
            self.current_case = self.benchmark_cases[case_index]
        else:
            self.current_case = random.choice(self.benchmark_cases)

        # Draw risk lambda uniformly on log scale if not provided
        if risk_lambda is not None:
            self.current_lambda = float(risk_lambda)
        else:
            log_min = math.log(self.lambda_min)
            log_max = math.log(self.lambda_max)
            self.current_lambda = round(math.exp(random.uniform(log_min, log_max)), 3)

        repo_id = self.current_case.repository_id
        index = self.indexes[repo_id]
        retriever = self.retrievers[repo_id]
        extractor = self.signal_extractors[repo_id]

        repo_path = self.repos_dir / repo_id
        self.current_executor = ActionExecutor(
            repository_id=repo_id,
            index=index,
            retriever=retriever,
            repo_path=repo_path,
            llm_service=self.llm_service,
            cache=self.cache,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
        )

        # Step 0: Free signals extracted with 0 LLM tokens (no ground-truth leakage)
        sig = extractor.compute(self.current_case.question)
        self.current_signals = sig
        self.state = StateVector.from_free_signals(sig, risk_lambda=self.current_lambda)

        self.current_step = 0
        self.done = False
        self.tokens_spent = 0
        self.evidence_pool = []
        self.last_draft_text = ""
        self.last_draft_context_hash = None
        self.last_draft_mode = None
        self.last_verification = None
        self.last_generation_result = None
        self.last_generation_outcome = None
        self.last_semantic_outcome = None
        self._charged_draft_keys = set()

        info = {
            "case_id": self.current_case.case_id,
            "repository_id": repo_id,
            "answerable": self.current_case.answerable,
            "risk_lambda": self.current_lambda,
            "valid_mask": self.valid_action_mask(),
        }
        return np.array(self.state.to_tensor(), dtype=np.float32), info

    def _compute_answer_outcome(
        self, answer_text: str
    ) -> tuple[float, VerificationResult, int, int]:
        """Score a terminal answer against generation outcome, AST verification, and expected facts."""
        assert self.current_case is not None
        repo_id = self.current_case.repository_id
        index = self.indexes[repo_id]
        required_facts = len(self.current_case.expected_facts)

        gen_outcome = classify_generation_outcome(answer_text)
        self.last_generation_outcome = gen_outcome
        if gen_outcome == GenerationOutcome.EXPLICIT_LLM_ABSTAIN:
            v_res = VerificationResult(verdict="unsupported", claims=[], unsupported_names=[])
            self.last_semantic_outcome = SemanticOutcome.EXPLICIT_LLM_ABSTAIN
            outcome = (
                self.r_abstain_answerable if self.current_case.answerable else self.r_abstain
            )
            return float(outcome), v_res, 0, required_facts

        if gen_outcome == GenerationOutcome.EMPTY_OR_MALFORMED:
            v_res = VerificationResult(verdict="unsupported", claims=[], unsupported_names=[])
            self.last_semantic_outcome = SemanticOutcome.MALFORMED_GENERATION
            return float(self.r_malformed), v_res, 0, required_facts

        claims = extract_claims(answer_text)
        v_res = verify(claims, index)

        has_refuted = any(c.status == VerdictStatus.REFUTED for c in v_res.claims)
        all_verified = bool(v_res.claims) and all(
            c.status == VerdictStatus.VERIFIED for c in v_res.claims
        )

        matched_idx: set[int] = set()
        for item in v_res.claims:
            for idx, fact in enumerate(self.current_case.expected_facts):
                if idx not in matched_idx and _matches_fact(fact, item, index):
                    matched_idx.add(idx)
                    break

        matched_facts = len(matched_idx)

        if not v_res.claims:
            self.last_semantic_outcome = SemanticOutcome.CLAIM_EXTRACTION_FAILURE
            outcome = self.r_extraction_failure
        elif has_refuted:
            self.last_semantic_outcome = SemanticOutcome.REFUTED_ANSWER
            outcome = -self.r_refuted_scale * self.current_lambda
        elif self.current_case.answerable and required_facts == 0:
            self.last_semantic_outcome = SemanticOutcome.INCONCLUSIVE_VERIFICATION
            outcome = 0.0
        elif self.current_case.answerable and matched_facts == required_facts and all_verified:
            self.last_semantic_outcome = SemanticOutcome.CORRECT_ANSWER
            outcome = self.r_correct
        elif self.current_case.answerable and matched_facts > 0:
            self.last_semantic_outcome = SemanticOutcome.PARTIALLY_SUPPORTED_ANSWER
            outcome = round(
                self.r_partial_scale * min(1.0, matched_facts / max(1, required_facts)), 4
            )
        else:
            self.last_semantic_outcome = SemanticOutcome.UNSUPPORTED_ANSWER
            outcome = -self.r_unsupported_scale * min(
                self.current_lambda, self.r_unsupported_lambda_cap
            )

        return float(outcome), v_res, matched_facts, required_facts

    def step(self, action: int | RLAction) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one step in the environment."""
        if self.done:
            raise RuntimeError("Episode has already terminated; call reset() before stepping again.")

        if isinstance(action, int):
            action_enum = ACTION_LOOKUP[action]
        else:
            action_enum = action
            action = ACTION_LOOKUP.index(action_enum)

        valid_mask = self.valid_action_mask()
        if not valid_mask[action]:
            step_reward = -0.1
            self.current_step += 1
            done = self.current_step >= self.max_steps
            self.done = done
            return (
                np.array(self.state.to_tensor(), dtype=np.float32),
                step_reward,
                done,
                False,
                {"error": "invalid_action", "valid_mask": self.valid_action_mask()},
            )

        assert self.current_case is not None
        assert self.current_executor is not None

        done = False
        step_tokens = 0
        step_reward = -self.c_step
        final_outcome_reward = 0.0
        extra_info: dict[str, Any] = {}

        if action_enum == RLAction.SEARCH:
            res = self.current_executor.execute_search(self.current_case.question, k=5)
            self.evidence_pool = list(res.output)
            self._invalidate_draft()
            self.state.did_search = 1.0
            self._refresh_retrieval_state()
            self.current_step += 1
            extra_info = {
                "evidence_count": len(self.evidence_pool),
                **res.metadata,
            }

        elif action_enum == RLAction.INSPECT:
            top_ev = self.evidence_pool[0]
            res = self.current_executor.execute_inspect(top_ev)
            self.state.did_inspect = 1.0
            if res.success and isinstance(res.output, Evidence):
                self.evidence_pool[0] = res.output
                self._invalidate_draft()
                self._refresh_retrieval_state()
            step_tokens = 0  # INSPECT reads local source; does not consume LLM tokens
            self.current_step += 1
            extra_info = {
                "inspect_success": res.success,
                **res.metadata,
            }

        elif action_enum == RLAction.VERIFY:
            draft_mode = "evidence" if self.evidence_pool else "direct"
            draft_res, draft_tokens = self._generate_and_store_draft(draft_mode)
            step_tokens += draft_tokens
            self.tokens_spent += draft_tokens

            v_action = self.current_executor.execute_verify(self.last_draft_text)
            v_res: VerificationResult = v_action.output
            self.last_verification = v_res
            if v_action.success:
                self.state.did_verify = 1.0

            if v_res.claims:
                refuted_any = any(c.status == VerdictStatus.REFUTED for c in v_res.claims)
                verified_cnt = sum(1 for c in v_res.claims if c.status == VerdictStatus.VERIFIED)
                self.state.verify_support = (
                    0.0 if refuted_any else round(verified_cnt / len(v_res.claims), 4)
                )
            else:
                self.state.verify_support = 0.0

            self.current_step += 1
            verify_inconclusive = (
                (not v_action.success)
                or (not v_res.claims)
                or any(c.status == VerdictStatus.UNVERIFIABLE for c in v_res.claims)
            )
            if verify_inconclusive:
                self.last_semantic_outcome = SemanticOutcome.INCONCLUSIVE_VERIFICATION
            else:
                self.last_semantic_outcome = None
            extra_info = {
                "draft_mode": draft_mode,
                "draft_reused": bool(draft_res.metadata.get("reused_episode_draft", False)),
                "verify_success": v_action.success,
                "semantic_outcome": (
                    SemanticOutcome.INCONCLUSIVE_VERIFICATION.value
                    if verify_inconclusive
                    else None
                ),
                **v_action.metadata,
            }

        elif action_enum in (RLAction.ANSWER, RLAction.ANSWER_WITH_EVIDENCE):
            done = True
            self.current_step += 1
            mode = "evidence" if action_enum == RLAction.ANSWER_WITH_EVIDENCE else "direct"
            gen_action, charged_tokens = self._generate_and_store_draft(mode)
            step_tokens = charged_tokens
            self.tokens_spent += charged_tokens
            answer_text = str(gen_action.output or "")

            final_outcome_reward, v_res, matched_facts, required_facts = self._compute_answer_outcome(
                answer_text
            )
            self.last_verification = v_res
            zero_expected_facts = bool(
                self.current_case.answerable
                and required_facts == 0
                and self.last_generation_outcome == GenerationOutcome.SUBSTANTIVE_ANSWER
                and bool(v_res.claims)
                and not any(c.status == VerdictStatus.REFUTED for c in v_res.claims)
            )
            extra_info = {
                "draft_mode": mode,
                "generation_outcome": (
                    self.last_generation_outcome.value
                    if self.last_generation_outcome is not None
                    else None
                ),
                "semantic_outcome": (
                    self.last_semantic_outcome.value
                    if self.last_semantic_outcome is not None
                    else None
                ),
                "verdict": v_res.verdict,
                "claim_count": len(v_res.claims),
                "matched_facts": matched_facts,
                "required_facts": required_facts,
                "zero_expected_facts": zero_expected_facts,
                "insufficient_annotation": zero_expected_facts,
                "context_hash": gen_action.metadata.get("context_hash"),
                "reused_episode_draft": bool(gen_action.metadata.get("reused_episode_draft", False)),
            }

        elif action_enum == RLAction.ABSTAIN:
            done = True
            self.current_step += 1
            nearest = self.current_signals.nearest_symbol if self.current_signals else None
            abstain_res = self.current_executor.execute_abstain(nearest)

            self.last_semantic_outcome = SemanticOutcome.CONTROLLER_ABSTAIN
            final_outcome_reward = (
                self.r_abstain if not self.current_case.answerable else self.r_abstain_answerable
            )

            extra_info = {
                "nearest_symbol": nearest,
                "abstain_text": abstain_res.output,
                "semantic_outcome": SemanticOutcome.CONTROLLER_ABSTAIN.value,
            }

        # Update normalized LLM token usage in state
        self.state.tokens_spent = min(1.0, float(self.tokens_spent) / float(self.token_budget_ref))
        self.done = done

        if done:
            token_penalty = self.c_token * min(
                1.0, float(self.tokens_spent) / float(self.token_budget_ref)
            )
            # Non-terminal steps already incurred -c_step once per step; do not double-count here.
            step_penalty = 0.0
            cumulative_step_penalty = self.c_step * float(max(0, self.current_step - 1))
            reward = final_outcome_reward - token_penalty - step_penalty
            extra_info["token_penalty"] = round(token_penalty, 6)
            extra_info["step_penalty"] = round(step_penalty, 6)
            extra_info["cumulative_step_penalty"] = round(cumulative_step_penalty, 6)
        else:
            reward = step_reward

        info = {
            "action": action_enum.value,
            "tokens_spent": self.tokens_spent,
            "step_llm_tokens": step_tokens,
            "step": self.current_step,
            "valid_mask": self.valid_action_mask(),
            "final_outcome_reward": final_outcome_reward if done else None,
            **extra_info,
        }
        return np.array(self.state.to_tensor(), dtype=np.float32), reward, done, False, info
