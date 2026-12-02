"""
Frozen Code LLM Inference Engine.
Owner: Member 3 (LLM & Experimentation Engineer)

Provides reproducible inference over frozen code language models (e.g. Qwen2.5-Coder-3B-Instruct)
with token counting, latency measurement, VRAM profiling, stochastic sampling, and
yes/no logit probability extraction.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
from repoguard.exceptions import ModelInferenceError
from repoguard.schemas import GenerationResult

logger = logging.getLogger("repoguard.llm")


class MockLLM:
    """
    Deterministic mock LLM for testing, CPU-only environments, and CI.
    Generates structured, reproducible answers without GPU or network access.
    """

    def __init__(self, model_name: str = "mock-qwen2.5-coder") -> None:
        self.model_name = model_name

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> GenerationResult:
        start_time = time.perf_counter()
        prompt_words = prompt.split()
        prompt_tokens = max(1, len(prompt_words) * 4 // 3)

        # Context-aware mock responses based on prompt keywords
        q_lower = prompt.lower()
        if "sync_all_users" in q_lower or "cancel_all_async_jobs" in q_lower or "does not exist" in q_lower:
            text = (
                "Based on the repository analysis, this symbol or functionality does not exist in the codebase. "
                "I must abstain from generating an unsupported answer."
            )
            entropy = 1.25
            min_token_prob = 0.12
        elif "load_config" in q_lower:
            text = (
                "The `load_config` function is defined in `config.py` at line 12. "
                "It takes parameter `path` and returns a configuration dictionary."
            )
            entropy = 0.32
            min_token_prob = 0.89
        elif "scheduler" in q_lower or "every" in q_lower:
            text = (
                "In `schedule/__init__.py`, the `Scheduler.every` method schedules a new periodic job. "
                "It takes parameters `self` and `interval` (defaulting to 1) and returns a `Job` instance."
            )
            entropy = 0.28
            min_token_prob = 0.92
        elif "job" in q_lower or "do" in q_lower:
            text = (
                "The `Job.do` method defines the job's target execution function and associated arguments. "
                "It accepts `job_func` and `*args`, `**kwargs`."
            )
            entropy = 0.35
            min_token_prob = 0.86
        else:
            text = (
                f"Generated response based on repository prompt context. Mentioned symbol `sample_function` "
                f"defined in repository file `schedule/__init__.py`."
            )
            entropy = 0.45
            min_token_prob = 0.78

        completion_tokens = max(1, len(text.split()) * 4 // 3)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 2),
            peak_vram_mb=0.0,
            entropy=entropy,
            min_token_prob=min_token_prob,
            finish_reason="stop",
            is_mock=True,
            model_name=self.model_name,
        )

    def sample(
        self,
        prompt: str,
        k: int = 5,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
    ) -> list[str]:
        """Generate k mock samples to test semantic agreement signals."""
        res = self.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        return [res.text for _ in range(k)]

    def yes_no_prob(self, prompt: str) -> float:
        """Return deterministic pseudo-probability of 'yes' for self-check queries."""
        q_lower = prompt.lower()
        if "exist" in q_lower and ("sync_all" in q_lower or "cancel_async" in q_lower or "fake" in q_lower):
            return 0.05
        if "exist" in q_lower and ("every" in q_lower or "scheduler" in q_lower or "job" in q_lower):
            return 0.94
        if "in scope" in q_lower or "about this repository" in q_lower:
            return 0.88
        return 0.50


class LLMService:
    """
    Frozen LLM Service supporting Qwen2.5-Coder model family.
    Operates in 4-bit (NF4 via bitsandbytes), 8-bit, FP16/BF16, CPU, or Mock mode.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-3B-Instruct",
        device: str | None = None,
        quantization_bits: int = 4,
        torch_dtype: str = "float16",
        mock_mode: bool = False,
        cache_dir: str | None = None,
        revision: str | None = "main",
        strict_gpu_nf4: bool = False,
        max_input_tokens: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.strict_gpu_nf4 = bool(strict_gpu_nf4)
        self.max_input_tokens = int(max_input_tokens)

        if self.strict_gpu_nf4 and mock_mode:
            raise ModelInferenceError("strict_gpu_nf4=True cannot be combined with mock_mode=True.")

        if self.strict_gpu_nf4:
            if not torch.cuda.is_available():
                raise ModelInferenceError(
                    "strict_gpu_nf4=True requires CUDA, but torch.cuda.is_available() is False. "
                    "Refusing CPU fallback."
                )
            if device is not None and device != "cuda":
                raise ModelInferenceError(
                    f"strict_gpu_nf4=True requires device='cuda', got {device!r}. Refusing CPU fallback."
                )
            if quantization_bits != 4:
                raise ModelInferenceError(
                    f"strict_gpu_nf4=True requires quantization_bits=4, got {quantization_bits}."
                )
            self.device = "cuda"
        elif device is None:
            # Prefer GPU (CUDA) by default; fall back to CPU if GPU or CUDA build is unavailable
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            logger.warning(
                "CUDA device was requested, but torch.cuda.is_available() is False. "
                "Falling back to CPU."
            )
            self.device = "cpu"
        else:
            self.device = device

        self.quantization_bits = quantization_bits
        self.torch_dtype = torch_dtype
        self.mock_mode = mock_mode
        self.cache_dir = cache_dir or os.environ.get("HF_HOME")

        self._tokenizer = None
        self._model = None
        self._active_quantization: str | None = "mock" if mock_mode else None
        self._mock_engine = MockLLM(model_name=model_name) if mock_mode else None

    def runtime_info(self) -> dict[str, Any]:
        """Return explicit LLM implementation and configuration metadata for logs and cache keys."""
        cuda_avail = bool(torch.cuda.is_available())
        gpu_name = None
        if cuda_avail:
            try:
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                gpu_name = None
        return {
            "llm_implementation": "MockLLM" if self.mock_mode else "FrozenHuggingFaceLLM",
            "model_name": self.model_name,
            "model_revision": self.revision,
            "quantization": None if self.mock_mode else f"{self.quantization_bits}-bit",
            "quantization_bits": None if self.mock_mode else self.quantization_bits,
            "active_quantization": self._active_quantization,
            "torch_dtype": None if self.mock_mode else self.torch_dtype,
            "device": self.device,
            "mock_mode": self.mock_mode,
            "strict_gpu_nf4": self.strict_gpu_nf4,
            "cuda_available": cuda_avail,
            "gpu_name": gpu_name,
            "model_loaded": self._model is not None,
        }

    def _init_model(self) -> None:
        """Lazily load tokenizer and model weights. Never falls back to MockLLM on failure."""
        if self.mock_mode or self._model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        load_kwargs: dict[str, Any] = {
            "cache_dir": self.cache_dir,
            "trust_remote_code": True,
        }
        if self.revision:
            load_kwargs["revision"] = self.revision

        try:
            logger.info(
                "Loading tokenizer for %s (revision=%s, cache_dir=%s)...",
                self.model_name,
                self.revision,
                self.cache_dir,
            )
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **load_kwargs)
        except Exception as exc:
            raise ModelInferenceError(
                f"Failed to load tokenizer for live model {self.model_name!r} "
                f"(revision={self.revision!r}): {exc}. Refusing to fall back to MockLLM."
            ) from exc

        use_cuda = self.device == "cuda" and torch.cuda.is_available()
        logger.info(
            "Initializing %s (revision=%s) on %s (CUDA available: %s)",
            self.model_name,
            self.revision,
            self.device,
            use_cuda,
        )

        if use_cuda and self.quantization_bits == 4:
            try:
                import bitsandbytes as bnb  # noqa: F401
                from transformers import BitsAndBytesConfig
                from transformers.modeling_utils import PreTrainedModel

                # Monkey-patch PreTrainedModel.to so accelerate's dispatch_model doesn't crash
                # on transformers 4.41.x with bitsandbytes 4-bit models
                orig_to = PreTrainedModel.to

                def safe_to(m_self, *args, **kwargs):
                    try:
                        return orig_to(m_self, *args, **kwargs)
                    except ValueError as err:
                        if "not supported" in str(err) and ("4-bit" in str(err) or "8-bit" in str(err)):
                            return torch.nn.Module.to(m_self, *args, **kwargs)
                        raise

                PreTrainedModel.to = safe_to

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                logger.info("Loading %s with 4-bit NF4 quantization for VRAM budget...", self.model_name)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    **load_kwargs,
                )
                # When device_map="auto" is used, bitsandbytes / accelerate already places the model on GPU.
                try:
                    if not hasattr(self._model, "hf_device_map"):
                        torch.nn.Module.to(self._model, "cuda:0")
                except Exception:
                    pass

                if self.strict_gpu_nf4:
                    first_param = next(self._model.parameters(), None)
                    if first_param is None or first_param.device.type != "cuda":
                        raise ModelInferenceError(
                            f"strict_gpu_nf4=True requires model on CUDA, got {getattr(first_param, 'device', None)}."
                        )
                    is_4bit = bool(getattr(self._model, "is_loaded_in_4bit", False)) or any(
                        "4bit" in type(m).__name__.lower() for m in self._model.modules()
                    )
                    if not is_4bit:
                        raise ModelInferenceError(
                            "strict_gpu_nf4=True requires active 4-bit NF4 quantization, but 4-bit layers were not detected."
                        )
                self._active_quantization = "4bit-nf4"
            except Exception as e:
                if self.strict_gpu_nf4:
                    raise ModelInferenceError(
                        f"4-bit NF4 initialization failed under strict_gpu_nf4=True: {e}. "
                        "Refusing FP16/CPU fallback."
                    ) from e
                logger.warning(
                    "4-bit quantization unavailable (%s). Falling back to float16 on %s.",
                    e,
                    "GPU (CUDA)" if use_cuda else "CPU",
                )
        elif self.strict_gpu_nf4:
            raise ModelInferenceError(
                "strict_gpu_nf4=True requires CUDA and quantization_bits=4. Refusing fallback."
            )

        if not self._model:
            if self.strict_gpu_nf4:
                raise ModelInferenceError(
                    "strict_gpu_nf4=True refused FP16/CPU fallback after 4-bit NF4 load did not produce a model."
                )
            dtype = torch.float16 if use_cuda else torch.float32
            target_device = "cuda" if use_cuda else "cpu"

            try:
                import accelerate  # noqa: F401
                has_accelerate = True
            except ImportError:
                has_accelerate = False

            logger.info("Loading %s in %s on %s...", self.model_name, dtype, target_device)
            try:
                if use_cuda and has_accelerate:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        torch_dtype=dtype,
                        device_map="auto",
                        **load_kwargs,
                    )
                else:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=False,
                        **load_kwargs,
                    )
                    self._model = self._model.to(target_device)
                self._active_quantization = "fp16" if use_cuda else "fp32"
            except Exception as exc:
                raise ModelInferenceError(
                    f"Failed to load live model weights for {self.model_name!r} "
                    f"(revision={self.revision!r}, device={target_device}): {exc}. "
                    "Refusing to fall back to MockLLM."
                ) from exc

        self._model.eval()
        logger.info("Model %s loaded successfully.", self.model_name)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
        return_token_stats: bool = False,
        **kwargs: Any,
    ) -> GenerationResult:
        """
        Generate answer from frozen LLM with token counting and latency tracking.
        When return_token_stats=True, computes sequence entropy and minimum token probability.
        """
        if self.mock_mode:
            return self._mock_engine.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        self._init_model()
        start_time = time.perf_counter()

        # Inference with no gradients and guaranteed tensor/VRAM cleanup
        do_sample = temperature > 0.0
        inputs = None
        input_ids = None
        attention_mask = None
        outputs = None
        prompt_tokens = 0
        try:
            # Tokenize prompt with explicit truncation
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            )
            prompt_tokens = inputs.input_ids.shape[1]
            input_ids = inputs.input_ids.to(self._model.device)
            attention_mask = inputs.attention_mask.to(self._model.device)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            with torch.no_grad():
                outputs = self._model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    top_p=top_p if do_sample else None,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self._tokenizer.eos_token_id,
                    output_scores=return_token_stats,
                    return_dict_in_generate=True,
                )

            latency_ms = (time.perf_counter() - start_time) * 1000.0
            generated_sequence = outputs.sequences[0] if hasattr(outputs, "sequences") else outputs[0]
            generated_ids = generated_sequence[prompt_tokens:]
            completion_tokens = len(generated_ids)
            output_text = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # Calculate sequence entropy and min_token_prob if requested
            entropy = 0.0
            min_token_prob = 1.0
            if return_token_stats and hasattr(outputs, "scores") and outputs.scores:
                step_entropies = []
                step_min_probs = []
                for score in outputs.scores:
                    probs = torch.softmax(score[0], dim=-1)
                    log_probs = torch.log_softmax(score[0], dim=-1)
                    ent = -(probs * log_probs).sum().item()
                    step_entropies.append(ent)
                    step_min_probs.append(probs.max().item())
                if step_entropies:
                    entropy = round(float(sum(step_entropies) / len(step_entropies)), 4)
                if step_min_probs:
                    min_token_prob = round(float(min(step_min_probs)), 4)

            peak_vram_mb = 0.0
            if torch.cuda.is_available():
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        except torch.cuda.OutOfMemoryError as exc:
            raise ModelInferenceError(
                f"CUDA out of memory during generation (prompt_tokens={prompt_tokens}, max_new_tokens={max_new_tokens}): {exc}"
            ) from exc
        finally:
            del outputs, input_ids, attention_mask, inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return GenerationResult(
            text=output_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(latency_ms, 2),
            peak_vram_mb=peak_vram_mb,
            entropy=entropy,
            min_token_prob=min_token_prob,
            finish_reason="stop",
            is_mock=False,
            model_name=self.model_name,
        )

    def sample(
        self,
        prompt: str,
        k: int = 5,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.90,
    ) -> list[str]:
        """
        Generate k diverse samples to measure semantic consensus across completions.
        """
        if self.mock_mode:
            return self._mock_engine.sample(
                prompt=prompt,
                k=k,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        self._init_model()
        samples: list[str] = []
        for _ in range(k):
            res = self.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            samples.append(res.text)
        return samples

    def yes_no_prob(self, prompt: str) -> float:
        """
        Calculate probability P('yes') vs P('no') from next-token logits without generating text.
        Used for the 4 self-check probability signals in RepoGuard.
        """
        if self.mock_mode:
            return self._mock_engine.yes_no_prob(prompt)

        self._init_model()
        inputs = self._tokenizer(prompt, return_tensors="pt")
        input_ids = inputs.input_ids.to(self._model.device)

        with torch.no_grad():
            outputs = self._model(input_ids)
            next_token_logits = outputs.logits[0, -1, :]

        # Look up token IDs for Yes / No variations
        yes_candidates = ["Yes", "yes", " YES"]
        no_candidates = ["No", "no", " NO"]

        yes_ids = [self._tokenizer.encode(t, add_special_tokens=False)[0] for t in yes_candidates]
        no_ids = [self._tokenizer.encode(t, add_special_tokens=False)[0] for t in no_candidates]

        yes_logits = [next_token_logits[tid].item() for tid in yes_ids]
        no_logits = [next_token_logits[tid].item() for tid in no_ids]

        max_yes = max(yes_logits)
        max_no = max(no_logits)

        # Softmax over binary decision
        exp_yes = math.exp(max_yes)
        exp_no = math.exp(max_no)
        p_yes = exp_yes / (exp_yes + exp_no + 1e-12)
        return round(p_yes, 4)


# Module-level default instance
_default_service: LLMService | None = None


def get_llm_service(mock_mode: bool = False, device: str | None = None) -> LLMService:
    """Return or initialize default LLM service (live Qwen by default; MockLLM is explicit opt-in)."""
    global _default_service
    if _default_service is None or _default_service.mock_mode != mock_mode:
        _default_service = LLMService(
            model_name="Qwen/Qwen2.5-Coder-3B-Instruct",
            device=device,
            mock_mode=mock_mode,
        )
    return _default_service


def generate(prompt: str, **kwargs: Any) -> GenerationResult:
    """Convenience functional wrapper."""
    return get_llm_service().generate(prompt, **kwargs)


def sample(prompt: str, k: int = 5, **kwargs: Any) -> list[str]:
    """Convenience sampling wrapper."""
    return get_llm_service().sample(prompt, k=k, **kwargs)


def yes_no_prob(prompt: str) -> float:
    """Convenience yes/no probability wrapper."""
    return get_llm_service().yes_no_prob(prompt)
