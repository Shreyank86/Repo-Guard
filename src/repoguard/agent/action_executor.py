"""Action Executor for RepoGuard RL Agent.

Owner: Member 3 (RL Environment, Training & Model Integration)

Executes the 6 canonical RLAction choices:
1. SEARCH: Retrieve repository evidence passages using Retriever
2. INSPECT: Read bounded source lines around retrieved evidence (0 LLM tokens)
3. VERIFY: Extract structural claims from an answer draft and verify against AST index
4. ANSWER: Direct answer generation from frozen LLM
5. ANSWER_WITH_EVIDENCE: Grounded answer generation using retrieved/inspected context
6. ABSTAIN: Honest refusal with closest matches from repository vocabulary
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from repoguard.agent.cache import CACHE_SCHEMA_VERSION, OperationCache
from repoguard.exceptions import PathTraversalError
from repoguard.llm import LLMService
from repoguard.repository.parser import safe_join
from repoguard.retrieval.retriever import Retriever
from repoguard.schemas import Evidence, GenerationResult, IndexArtifacts, RLAction
from repoguard.verification.claim_extractor import extract_claims
from repoguard.verification.models import VerdictStatus, VerificationResult
from repoguard.verification.verifier import verify

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v2_structural"
DEFAULT_INSPECT_MAX_LINES = 80
DEFAULT_INSPECT_MAX_CHARS = 3200

DIRECT_SYSTEM_PROMPT = (
    "You are a code developer assistant answering questions about a Python repository.\n"
    "Answer based on your knowledge, and enclose all code identifiers (functions, classes, files, parameters) in backticks.\n"
    "If you are uncertain or lack evidence, write ABSTAIN on the first line.\n"
    "When stating structural facts, prefer explicit sentences such as:\n"
    "- The class `X` is defined in `pkg/file.py`.\n"
    "- The function `X` is defined in `pkg/file.py`.\n"
    "- Function `X` accepts parameter `y`.\n"
    "- Function `X` calls `Y`.\n"
    "- File `pkg/file.py` exists.\n"
    "- `pkg/file.py` imports `pkg.mod.X`."
)

EVIDENCE_SYSTEM_PROMPT = (
    "You are a repository-grounded developer assistant.\n"
    "Answer strictly using the provided code repository passages.\n"
    "If the provided code does not contain sufficient information to answer, write ABSTAIN on the first line and explain what is missing.\n"
    "Enclose all code identifiers (functions, classes, files, parameters) in backticks.\n"
    "When stating structural facts supported by the passages, prefer explicit sentences such as:\n"
    "- The class `X` is defined in `pkg/file.py`.\n"
    "- The function `X` is defined in `pkg/file.py`.\n"
    "- Function `X` accepts parameter `y`.\n"
    "- Function `X` calls `Y`.\n"
    "- File `pkg/file.py` exists.\n"
    "- `pkg/file.py` imports `pkg.mod.X`."
)


class GenerationOutcome(str, Enum):
    """Deterministic classification of raw LLM generation outputs."""

    EXPLICIT_LLM_ABSTAIN = "explicit_llm_abstain"
    SUBSTANTIVE_ANSWER = "substantive_answer"
    EMPTY_OR_MALFORMED = "empty_or_malformed"


_EXPLICIT_ABSTAIN_RE = re.compile(
    r"^(?:\*{1,2}|`)?ABSTAIN(?:\*{1,2}|`)?(?:[:\s\-–—.!]|$)",
    re.IGNORECASE,
)


def classify_generation_outcome(text: str | None) -> GenerationOutcome:
    """Classify raw LLM text into EXPLICIT_LLM_ABSTAIN, SUBSTANTIVE_ANSWER, or EMPTY_OR_MALFORMED."""
    if not isinstance(text, str) or not text.strip():
        return GenerationOutcome.EMPTY_OR_MALFORMED
    first_line = text.strip().splitlines()[0].strip()
    if _EXPLICIT_ABSTAIN_RE.match(first_line):
        return GenerationOutcome.EXPLICIT_LLM_ABSTAIN
    return GenerationOutcome.SUBSTANTIVE_ANSWER


@dataclass
class ActionResult:
    action: RLAction
    success: bool
    output: Any
    tokens_used: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class ActionExecutor:
    """Executes environment actions against repository indexes and frozen LLM."""

    def __init__(
        self,
        repository_id: str,
        index: IndexArtifacts,
        retriever: Retriever,
        repo_path: Path | None = None,
        llm_service: LLMService | None = None,
        cache: OperationCache | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.1,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
    ) -> None:
        self.repository_id = repository_id
        self.index = index
        self.retriever = retriever
        self.repo_path = Path(repo_path) if repo_path is not None else None
        self.commit = index.repository.commit
        # Live Qwen is the default; MockLLM must be explicitly opted into for tests.
        self.llm_service = llm_service or LLMService(mock_mode=False)
        self.cache = cache
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty

    @staticmethod
    def compute_context_hash(evidence: list[Evidence] | None) -> str:
        """Compute deterministic hash of the evidence list (file paths, lines, snippets)."""
        if not evidence:
            return hashlib.sha256(b"").hexdigest()
        payload = [
            {
                "evidence_id": e.evidence_id,
                "file_path": e.file_path,
                "start_line": e.start_line,
                "end_line": e.end_line,
                "snippet": e.snippet,
            }
            for e in evidence
        ]
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def format_evidence_context(evidence: list[Evidence]) -> str:
        """Format evidence passages with explicit file paths and line ranges."""
        if not evidence:
            return "No matching repository passages."
        return "\n\n".join(
            f"# {e.file_path}:{e.start_line}-{e.end_line}\n{e.snippet}" for e in evidence
        )

    def _generation_cache_inputs(
        self,
        question: str,
        mode: str,
        context_hash: str,
        prompt: str,
        gen_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a full provenance cache key preventing Mock/Live or config contamination."""
        return {
            "cache_version": CACHE_SCHEMA_VERSION,
            "index_id": self.index.index_id,
            "mode": mode,
            "question": question,
            "context_hash": context_hash,
            "model_name": self.llm_service.model_name,
            "model_revision": self.llm_service.revision or "",
            "is_mock": bool(self.llm_service.mock_mode),
            "quantization_bits": (
                None if self.llm_service.mock_mode else self.llm_service.quantization_bits
            ),
            "prompt_version": PROMPT_VERSION,
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "generation_config": gen_cfg,
        }

    def _cache_entry_valid(self, res: GenerationResult) -> bool:
        """Defense-in-depth check ensuring cached generation matches active LLM mode/model."""
        return (
            bool(res.is_mock) == bool(self.llm_service.mock_mode)
            and res.model_name == self.llm_service.model_name
        )

    def execute_search(self, question: str, k: int = 5) -> ActionResult:
        """Action 1: SEARCH - retrieve relevant passages."""
        t0 = time.perf_counter()
        cache_inputs = {
            "cache_version": CACHE_SCHEMA_VERSION,
            "index_id": self.index.index_id,
            "question": question,
            "k": k,
        }
        if self.cache is not None and self.cache.has("search", self.repository_id, self.commit, cache_inputs):
            raw_ev = self.cache.get("search", self.repository_id, self.commit, cache_inputs)
            evidences = [Evidence.model_validate(e) for e in raw_ev]
            return ActionResult(
                action=RLAction.SEARCH,
                success=True,
                output=evidences,
                tokens_used=0,
                metadata={"cache_hit": True, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
            )

        res = self.retriever.search(question, k=k)
        evidences = res.evidence
        if self.cache is not None:
            self.cache.set(
                "search",
                self.repository_id,
                self.commit,
                cache_inputs,
                [e.model_dump() for e in evidences],
            )
        return ActionResult(
            action=RLAction.SEARCH,
            success=True,
            output=evidences,
            tokens_used=0,
            metadata={
                "cache_hit": False,
                "latency_ms": res.diagnostics.latency_ms,
                "top1_score": res.diagnostics.top1_score,
            },
        )

    def execute_inspect(
        self,
        evidence: Evidence,
        max_lines: int = DEFAULT_INSPECT_MAX_LINES,
        max_chars: int = DEFAULT_INSPECT_MAX_CHARS,
    ) -> ActionResult:
        """Action 2: INSPECT - expand bounded source lines around evidence (0 LLM tokens)."""
        t0 = time.perf_counter()
        if not evidence.file_path or not evidence.file_path.strip():
            return ActionResult(
                action=RLAction.INSPECT,
                success=False,
                output="",
                tokens_used=0,
                metadata={"error": "empty_file_path", "latency_ms": 0.0},
            )

        cache_inputs = {
            "cache_version": CACHE_SCHEMA_VERSION,
            "index_id": self.index.index_id,
            "file_path": evidence.file_path,
            "start_line": evidence.start_line,
            "end_line": evidence.end_line,
            "symbol": evidence.associated_symbol,
            "max_lines": max_lines,
            "max_chars": max_chars,
        }
        if self.cache is not None and self.cache.has("inspect", self.repository_id, self.commit, cache_inputs):
            cached = self.cache.get("inspect", self.repository_id, self.commit, cache_inputs)
            if isinstance(cached, dict) and "snippet" in cached:
                ev_out = Evidence.model_validate(cached["evidence"])
                return ActionResult(
                    action=RLAction.INSPECT,
                    success=bool(cached["snippet"]),
                    output=ev_out,
                    tokens_used=0,
                    metadata={**cached.get("metadata", {}), "cache_hit": True},
                )

        snippet = evidence.snippet or ""
        new_start = evidence.start_line
        new_end = evidence.end_line
        source = "passage_fallback"
        truncated = False

        if self.repo_path and self.repo_path.is_dir():
            try:
                target_file = safe_join(self.repo_path.resolve(), evidence.file_path)
            except PathTraversalError as exc:
                logger.warning("INSPECT rejected unsafe path %r: %s", evidence.file_path, exc)
                return ActionResult(
                    action=RLAction.INSPECT,
                    success=False,
                    output="",
                    tokens_used=0,
                    metadata={
                        "error": "invalid_path",
                        "file_path": evidence.file_path,
                        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    },
                )

            if not target_file.is_file():
                logger.warning(
                    "INSPECT target file %s not found under %s; using passage fallback.",
                    evidence.file_path,
                    self.repo_path,
                )
            else:
                try:
                    lines = target_file.read_text(encoding="utf-8", errors="replace").splitlines()
                    s0 = max(1, evidence.start_line - 5)
                    e0 = min(len(lines), evidence.end_line + 5)
                    if (e0 - s0 + 1) > max_lines:
                        e0 = s0 + max_lines - 1
                        truncated = True
                    snippet = "\n".join(lines[s0 - 1 : e0])
                    new_start = s0
                    new_end = e0
                    source = "repo_file"
                except Exception as exc:
                    logger.warning("Could not read source file for inspection: %s", exc)

        if len(snippet) > max_chars:
            snippet = snippet[:max_chars]
            truncated = True

        if not snippet.strip():
            return ActionResult(
                action=RLAction.INSPECT,
                success=False,
                output="",
                tokens_used=0,
                metadata={
                    "error": "empty_inspection",
                    "file_path": evidence.file_path,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        content_sha = hashlib.sha256(snippet.encode("utf-8")).hexdigest()
        source_tokens_est = max(1, (len(snippet) + 3) // 4)
        updated_evidence = evidence.model_copy(
            update={
                "start_line": new_start,
                "end_line": new_end,
                "snippet": snippet,
                "content_sha256": content_sha,
                "approx_tokens": source_tokens_est,
            }
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta = {
            "file_path": updated_evidence.file_path,
            "start_line": new_start,
            "end_line": new_end,
            "source": source,
            "source_lines": len(snippet.splitlines()),
            "source_chars": len(snippet),
            "source_tokens_est": source_tokens_est,
            "truncated": truncated,
            "latency_ms": latency_ms,
            "cache_hit": False,
        }
        if self.cache is not None:
            self.cache.set(
                "inspect",
                self.repository_id,
                self.commit,
                cache_inputs,
                {
                    "snippet": snippet,
                    "evidence": updated_evidence.model_dump(),
                    "metadata": meta,
                },
            )
        return ActionResult(
            action=RLAction.INSPECT,
            success=True,
            output=updated_evidence,
            tokens_used=0,
            metadata=meta,
        )

    def execute_verify(self, draft_text: str) -> ActionResult:
        """Action 3: VERIFY - extract claims from an actual draft and verify against AST index."""
        t0 = time.perf_counter()
        if not isinstance(draft_text, str) or not draft_text.strip():
            logger.warning("VERIFY skipped: draft text is empty or missing.")
            empty_res = VerificationResult(verdict="unsupported", claims=[], unsupported_names=[])
            return ActionResult(
                action=RLAction.VERIFY,
                success=False,
                output=empty_res,
                tokens_used=0,
                metadata={
                    "error": "empty_or_missing_draft",
                    "generation_outcome": classify_generation_outcome(draft_text).value,
                    "claim_count": 0,
                    "verified_count": 0,
                    "refuted_count": 0,
                    "unverifiable_count": 0,
                    "zero_claims": True,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        gen_outcome = classify_generation_outcome(draft_text)
        if gen_outcome == GenerationOutcome.EXPLICIT_LLM_ABSTAIN:
            v_res = VerificationResult(verdict="unsupported", claims=[], unsupported_names=[])
            return ActionResult(
                action=RLAction.VERIFY,
                success=True,
                output=v_res,
                tokens_used=0,
                metadata={
                    "generation_outcome": gen_outcome.value,
                    "claim_count": 0,
                    "verified_count": 0,
                    "refuted_count": 0,
                    "unverifiable_count": 0,
                    "zero_claims": True,
                    "verdict": v_res.verdict,
                    "cache_hit": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                },
            )

        claims = extract_claims(draft_text)
        claims_json = [c.model_dump() for c in claims]
        cache_inputs = {
            "cache_version": CACHE_SCHEMA_VERSION,
            "index_id": self.index.index_id,
            "claims": claims_json,
        }

        if self.cache is not None and self.cache.has("verify", self.repository_id, self.commit, cache_inputs):
            raw_res = self.cache.get("verify", self.repository_id, self.commit, cache_inputs)
            v_res = VerificationResult.model_validate(raw_res)
            cache_hit = True
        else:
            v_res = verify(claims, self.index)
            if self.cache is not None:
                self.cache.set(
                    "verify",
                    self.repository_id,
                    self.commit,
                    cache_inputs,
                    v_res.model_dump(),
                )
            cache_hit = False

        verified_count = sum(1 for c in v_res.claims if c.status == VerdictStatus.VERIFIED)
        refuted_count = sum(1 for c in v_res.claims if c.status == VerdictStatus.REFUTED)
        unverifiable_count = sum(1 for c in v_res.claims if c.status == VerdictStatus.UNVERIFIABLE)
        if not claims:
            logger.warning(
                "VERIFY extracted 0 structural claims for repo=%s; verdict=%s.",
                self.repository_id,
                v_res.verdict,
            )
        elif refuted_count > 0:
            logger.info(
                "VERIFY found %d refuted / %d verified / %d unverifiable claims (unsupported=%s).",
                refuted_count,
                verified_count,
                unverifiable_count,
                v_res.unsupported_names,
            )

        return ActionResult(
            action=RLAction.VERIFY,
            success=True,
            output=v_res,
            tokens_used=0,
            metadata={
                "generation_outcome": gen_outcome.value,
                "claim_count": len(v_res.claims),
                "verified_count": verified_count,
                "refuted_count": refuted_count,
                "unverifiable_count": unverifiable_count,
                "zero_claims": len(v_res.claims) == 0,
                "verdict": v_res.verdict,
                "cache_hit": cache_hit,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        )

    def _run_generation(
        self,
        action: RLAction,
        op_type: str,
        mode: str,
        question: str,
        context_hash: str,
        prompt: str,
    ) -> ActionResult:
        gen_cfg = {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
        }
        cache_inputs = self._generation_cache_inputs(question, mode, context_hash, prompt, gen_cfg)

        if self.cache is not None and self.cache.has(op_type, self.repository_id, self.commit, cache_inputs):
            raw = self.cache.get(op_type, self.repository_id, self.commit, cache_inputs)
            res = GenerationResult.model_validate(raw)
            if self._cache_entry_valid(res):
                return ActionResult(
                    action=action,
                    success=True,
                    output=res.text,
                    tokens_used=res.total_tokens,
                    metadata={
                        "entropy": res.entropy,
                        "min_token_prob": res.min_token_prob,
                        "generation_result": res,
                        "context_hash": context_hash,
                        "prompt_hash": cache_inputs["prompt_hash"],
                        "prompt_version": PROMPT_VERSION,
                        "cache_hit": True,
                    },
                )
            logger.warning(
                "Ignoring cache hit with mismatched provenance (cached is_mock=%s, model=%s vs active is_mock=%s, model=%s).",
                res.is_mock,
                res.model_name,
                self.llm_service.mock_mode,
                self.llm_service.model_name,
            )

        res = self.llm_service.generate(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
            return_token_stats=True,
        )
        if self.cache is not None:
            self.cache.set(op_type, self.repository_id, self.commit, cache_inputs, res.model_dump())

        return ActionResult(
            action=action,
            success=True,
            output=res.text,
            tokens_used=res.total_tokens,
            metadata={
                "entropy": res.entropy,
                "min_token_prob": res.min_token_prob,
                "generation_result": res,
                "context_hash": context_hash,
                "prompt_hash": cache_inputs["prompt_hash"],
                "prompt_version": PROMPT_VERSION,
                "cache_hit": False,
            },
        )

    def execute_answer(self, question: str) -> ActionResult:
        """Action 4: ANSWER - generate direct answer from frozen LLM."""
        prompt = (
            f"{DIRECT_SYSTEM_PROMPT}\n\n"
            f"Repository: {self.repository_id}\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
        empty_ctx_hash = self.compute_context_hash(None)
        return self._run_generation(
            action=RLAction.ANSWER,
            op_type="answer",
            mode="direct",
            question=question,
            context_hash=empty_ctx_hash,
            prompt=prompt,
        )

    def execute_answer_with_evidence(self, question: str, evidence: list[Evidence]) -> ActionResult:
        """Action 5: ANSWER_WITH_EVIDENCE - generate grounded answer using code context."""
        context = self.format_evidence_context(evidence)
        context_hash = self.compute_context_hash(evidence)
        prompt = (
            f"{EVIDENCE_SYSTEM_PROMPT}\n\n"
            f"Repository: {self.repository_id}\n"
            f"Repository Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )
        return self._run_generation(
            action=RLAction.ANSWER_WITH_EVIDENCE,
            op_type="answer_with_evidence",
            mode="evidence",
            question=question,
            context_hash=context_hash,
            prompt=prompt,
        )

    def execute_abstain(self, nearest_symbol: str | None = None) -> ActionResult:
        """Action 6: ABSTAIN - honest refusal with closest real matches."""
        if nearest_symbol:
            text = f"I cannot find this symbol in the repository. Closest real match: `{nearest_symbol}`."
        else:
            text = "The repository does not contain sufficient evidence to answer this question."
        return ActionResult(action=RLAction.ABSTAIN, success=True, output=text, tokens_used=0)
