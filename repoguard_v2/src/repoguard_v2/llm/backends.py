"""Common generator interface over three backends.

* ``simulated`` – SimulatedCodeLLM (offline, deterministic; see llm/mock.py)
* ``qwen``      – Qwen2.5-Coder-3B-Instruct via transformers (needs a CUDA GPU: run on Colab)
* ``cached``    – replays generations saved earlier by either backend (JSONL)

Because the LLM is frozen and decoding is greedy, the output for a given (prompt version,
backend, question, evidence) is fixed. ``generation_key`` hashes exactly those inputs, so a
generation saved once on Colab can be replayed exactly on a laptop during RL training.
The cached backend raises on a missing key instead of silently falling back to another model.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Protocol

from repoguard_v2.claims.extract import parse_generation
from repoguard_v2.llm.mock import SimulatedCodeLLM
from repoguard_v2.llm.prompts import PROMPT_VERSION, build_messages
from repoguard_v2.types import Claim, Evidence, GenerationOutput


def generation_key(model_id: str, repo: str, question: str, evidence: list[Evidence] | None) -> str:
    ev = [(e.chunk.chunk_id, hashlib.sha256(e.chunk.text.encode()).hexdigest()[:12]) for e in evidence or []]
    blob = json.dumps([PROMPT_VERSION, model_id, repo, question, ev])
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _to_output(raw: str, pt: int, ct: int, backend: str, mode: str) -> GenerationOutput:
    status, answer, claims, ok, _ = parse_generation(raw)
    return GenerationOutput(status, answer, claims, raw, ok, pt, ct, backend, mode)


class Generator(Protocol):
    model_id: str

    def generate(self, question: str, repo: str, evidence: list[Evidence] | None) -> GenerationOutput: ...


class SimulatedBackend:
    def __init__(self, cfg: dict[str, Any]) -> None:
        m = cfg["llm"]["mock"]
        self.llm = SimulatedCodeLLM(m["format_error_rate"], m["near_miss_confusion"])
        self.model_id = f"{self.llm.name}(fmt={m['format_error_rate']},conf={m['near_miss_confusion']})"

    def generate(self, question: str, repo: str, evidence: list[Evidence] | None) -> GenerationOutput:
        msgs = build_messages(question, repo, evidence)
        prompt = "\n".join(m["content"] for m in msgs)
        raw, pt, ct = self.llm.complete(question, repo, evidence, prompt)
        return _to_output(raw, pt, ct, "simulated", "direct" if evidence is None else "evidence")


class QwenBackend:
    """Frozen Qwen2.5-Coder; loaded lazily so importing this module never downloads a model."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg["llm"]
        self.model_id = f"{self.cfg['model_name']}@{self.cfg['revision']}:{self.cfg['quantization']}"
        self._model = self._tok = None

    def _load(self) -> None:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("Qwen backend needs a CUDA GPU. Use Colab (notebooks/colab_generate_qwen.ipynb) "
                               "or the simulated backend.")
        kwargs: dict[str, Any] = {"device_map": "cuda", "torch_dtype": torch.float16}
        if self.cfg["quantization"] == "nf4":
            from transformers import BitsAndBytesConfig  # noqa: PLC0415
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self._tok = AutoTokenizer.from_pretrained(self.cfg["model_name"], revision=self.cfg["revision"])
        self._model = AutoModelForCausalLM.from_pretrained(self.cfg["model_name"], revision=self.cfg["revision"], **kwargs)
        self._model.eval()

    def generate(self, question: str, repo: str, evidence: list[Evidence] | None) -> GenerationOutput:
        import torch  # noqa: PLC0415

        if self._model is None:
            self._load()
        msgs = build_messages(question, repo, evidence)
        inputs = self._tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True).to("cuda")
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=self.cfg["max_new_tokens"], do_sample=False,
                                       pad_token_id=self._tok.eos_token_id)
        new = out[0, prompt_len:]
        raw = self._tok.decode(new, skip_special_tokens=True)
        return _to_output(raw, int(prompt_len), int(new.shape[0]), "qwen", "direct" if evidence is None else "evidence")


class OllamaBackend:
    """Local Ollama chat backend (e.g., qwen2.5:3b) over HTTP."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        c = cfg.get("llm", {})
        self.base_url = os.getenv("RG_OLLAMA_URL", c.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
        self.model_name = os.getenv("RG_OLLAMA_MODEL", c.get("ollama_model", "qwen2.5:3b"))
        self.model_id = f"ollama/{self.model_name}"

    def generate(self, question: str, repo: str, evidence: list[Evidence] | None) -> GenerationOutput:
        import httpx  # noqa: PLC0415

        if evidence is None:
            msgs = [
                {
                    "role": "system",
                    "content": "Answer the user's question directly and concisely in 1-3 sentences.",
                },
                {"role": "user", "content": question},
            ]
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": msgs,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 256},
            }
        else:
            msgs = build_messages(question, repo, evidence)
            payload = {
                "model": self.model_name,
                "messages": msgs,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.0, "num_predict": 256},
            }
        try:
            resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=60.0)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Ollama request failed ({self.base_url}): {exc}") from exc
        raw = data.get("message", {}).get("content", "")
        pt = int(data.get("prompt_eval_count", 0))
        ct = int(data.get("eval_count", 0))
        return _to_output(raw, pt, ct, "ollama", "direct" if evidence is None else "evidence")


class CachedBackend:
    """Replays saved generations; ``record`` adds new ones (used by the batch generation step)."""

    def __init__(self, path: Path, model_id: str, inner: Generator | None = None) -> None:
        self.path, self.model_id, self.inner = path, model_id, inner
        self.store: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.store[rec["key"]] = rec
        self.hits = self.misses = 0

    def generate(self, question: str, repo: str, evidence: list[Evidence] | None) -> GenerationOutput:
        key = generation_key(self.model_id, repo, question, evidence)
        if key in self.store:
            self.hits += 1
            r = self.store[key]
            return GenerationOutput(r["status"], r["answer"], [Claim.from_json(c) for c in r["claims"]],
                                    r["raw_text"], r["format_ok"], r["prompt_tokens"], r["completion_tokens"],
                                    r["backend"], r["mode"])
        if self.inner is None:
            raise KeyError(f"No cached generation for key {key} (model {self.model_id}); run the "
                           "generation step for this backend first.")
        self.misses += 1
        out = self.inner.generate(question, repo, evidence)
        rec = {"key": key, "model_id": self.model_id, "repo": repo, "question": question,
               "evidence": [e.chunk.chunk_id for e in evidence or []],
               "status": out.status, "answer": out.answer, "claims": [c.to_json() for c in out.claims],
               "raw_text": out.raw_text, "format_ok": out.format_ok, "prompt_tokens": out.prompt_tokens,
               "completion_tokens": out.completion_tokens, "backend": out.backend, "mode": out.mode}
        self.store[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return out


def resolve_model_id(cfg: dict[str, Any]) -> str:
    """Model id of the configured backend, without loading a model or opening a cache."""
    backend = cfg["llm"]["backend"]
    if backend in ("mock", "simulated"):
        return SimulatedBackend(cfg).model_id
    if backend == "ollama":
        return OllamaBackend(cfg).model_id
    if backend == "cached" and cfg["llm"].get("cached_model_id"):
        return cfg["llm"]["cached_model_id"]
    return QwenBackend(cfg).model_id  # constructor is lazy: no download, no GPU needed


def is_simulated(model_id: str) -> bool:
    return model_id.startswith(SimulatedCodeLLM.name)


def make_generator(cfg: dict[str, Any], cache_path: Path | None = None) -> Generator:
    backend = cfg["llm"]["backend"]
    if backend in ("mock", "simulated"):
        inner: Generator = SimulatedBackend(cfg)
    elif backend == "ollama":
        inner = OllamaBackend(cfg)
    elif backend == "qwen":
        inner = QwenBackend(cfg)
    elif backend == "cached":
        if cache_path is None:
            raise ValueError("cached backend needs a cache path")
        return CachedBackend(cache_path, resolve_model_id(cfg))
    else:
        raise ValueError(f"unknown llm backend {backend!r}")
    return CachedBackend(cache_path, inner.model_id, inner) if cache_path else inner
