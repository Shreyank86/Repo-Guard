"""Plug-and-play ModelHost abstraction for RepoGuard GUI.

Supports three hosts behind one small interface:
* ``SimulatedHost``   — deterministic offline host for development and automated tests.
* ``RemoteColabHost`` — HTTP/SSE client for Qwen2.5-Coder-7B-Instruct running on Google Colab.
* ``QwenLocalHost``   — local 4-bit nf4 host defaulting to Qwen2.5-Coder-3B-Instruct (fits 6 GB VRAM; alias ``Qwen7BHost`` kept for compatibility).

Exact evaluated settings for remote Colab Qwen7B:
- model: Qwen/Qwen2.5-Coder-7B-Instruct
- revision: c03e6d358207e414f1eca0bb1891e29f1db0e242
- quantization: 4-bit nf4, bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.float16
- max_new_tokens: 512
- prompt_version: bugfix-v2

Default local / fallback model settings (fits 6 GB laptop GPUs):
- model: Qwen/Qwen2.5-Coder-3B-Instruct
- revision: 488639f1ff808d1d3d0ba301aef8c11461451ec5
"""

from __future__ import annotations

import gc
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterator, Protocol

import httpx

EVAL_MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
EVAL_MODEL_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
LOCAL_MODEL_NAME = "Qwen/Qwen2.5-Coder-3B-Instruct"
LOCAL_MODEL_REVISION = "488639f1ff808d1d3d0ba301aef8c11461451ec5"
EVAL_PROMPT_VERSION = "bugfix-v2"
EVAL_MAX_NEW_TOKENS = 512
REMOTE_MAX_NEW_TOKENS = 1024

_DISPATCH_LOCK = threading.Lock()


@dataclass
class StreamChunk:
    text: str = ""
    done: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    trimmed: bool = False
    trimmed_notice: str = ""
    stopped: bool = False
    error: str = ""


@dataclass
class ModelStatus:
    state: str  # "ready" | "loading" | "unavailable" | "error"
    backend: str  # "simulated" | "remote" | "qwen"
    model_id: str
    revision: str
    prompt_version: str
    load_time_s: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    remote_url: str | None = None
    last_error: str | None = None
    is_simulated: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _system_ram_mb() -> tuple[float | None, float | None]:
    try:
        import psutil  # noqa: PLC0415

        vm = psutil.virtual_memory()
        return round(vm.used / (1024 * 1024), 1), round(vm.total / (1024 * 1024), 1)
    except Exception:
        return None, None


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.5 chars/token for code)."""
    return max(1, int(len(text) / 3.5))


_BUGFIX_SECTION_NAMES = (
    "Bug report",
    "Primary code",
    "Related code",
    "Failing test output",
    "Previous failed attempt",
    "Developer clarification",
)
_BUGFIX_SECTION_RE = re.compile(
    r"(?:^|\n\n)(" + "|".join(re.escape(s) for s in _BUGFIX_SECTION_NAMES) + r"):\n"
)
_CODE_BLOCK_SPLIT_RE = re.compile(r"\n\n(?=(?:FILE:|# File:)\s)")


def _parse_bugfix_sections(text: str) -> list[tuple[str, str]] | None:
    """Parse structured bug-fix user message into ordered (name, body) sections."""
    matches = list(_BUGFIX_SECTION_RE.finditer(text))
    if not matches:
        return None
    names = [m.group(1) for m in matches]
    if "Bug report" not in names:
        return None
    sections: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        sections.append((m.group(1), body))
    return sections


def _join_bugfix_sections(sections: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"{name}:\n{body}" for name, body in sections if body.strip())


def _trim_bugfix_user_message(
    system_tokens: int,
    user_text: str,
    max_input_tokens: int,
) -> tuple[str, bool, str, int]:
    """Safely trim structured bug-fix prompt while keeping Bug report and target function whole.

    Trim order:
      1. Related code (drop trailing blocks first)
      2. Failing test output (keep top failure lines + summary tail)
      3. Other Primary code chunks (keep block 0 — the target function — whole!)
      4. Previous failed attempt
    """
    sections = _parse_bugfix_sections(user_text)
    if sections is None:
        return user_text, False, "", 0

    sec_map: dict[str, str] = {name: body for name, body in sections}
    order = [name for name, _ in sections]
    removed_chars = 0
    notes: list[str] = []

    def _current_text() -> str:
        return _join_bugfix_sections([(n, sec_map[n]) for n in order if sec_map.get(n, "").strip()])

    def _fits() -> bool:
        return system_tokens + estimate_tokens(_current_text()) <= max_input_tokens

    if _fits():
        return user_text, False, "", 0

    # 1. Trim Related code (drop trailing blocks first)
    if sec_map.get("Related code"):
        blocks = [b for b in _CODE_BLOCK_SPLIT_RE.split(sec_map["Related code"]) if b.strip()]
        while blocks and not _fits():
            dropped = blocks.pop()
            removed_chars += len(dropped)
            sec_map["Related code"] = "\n\n".join(blocks)
        if not _fits():
            removed_chars += len(sec_map.get("Related code", ""))
            sec_map["Related code"] = ""
        notes.append("related code")

    # 2. Trim Failing test output (keep head + tail)
    if not _fits() and sec_map.get("Failing test output"):
        lines = sec_map["Failing test output"].splitlines()
        if len(lines) > 20:
            kept = "\n".join(lines[:12] + ["... (middle test output omitted to fit budget) ..."] + lines[-8:])
            removed_chars += max(0, len(sec_map["Failing test output"]) - len(kept))
            sec_map["Failing test output"] = kept
            notes.append("test output")
        while not _fits() and len(sec_map["Failing test output"]) > 500:
            cur = sec_map["Failing test output"]
            cur_lines = cur.splitlines()
            if len(cur_lines) <= 8:
                break
            kept = "\n".join(cur_lines[:4] + ["... (truncated) ..."] + cur_lines[-3:])
            removed_chars += max(0, len(cur) - len(kept))
            sec_map["Failing test output"] = kept
        if not _fits():
            removed_chars += len(sec_map["Failing test output"])
            sec_map["Failing test output"] = ""
            if "test output" not in notes:
                notes.append("test output")

    # 3. Trim OTHER Primary code chunks — NEVER cut block 0 (the target function)!
    if not _fits() and sec_map.get("Primary code"):
        blocks = [b for b in _CODE_BLOCK_SPLIT_RE.split(sec_map["Primary code"]) if b.strip()]
        if len(blocks) > 1:
            while len(blocks) > 1 and not _fits():
                dropped = blocks.pop()
                removed_chars += len(dropped)
                sec_map["Primary code"] = "\n\n".join(blocks)
            notes.append("secondary primary chunks")

    # 4. Trim Previous failed attempt if still over budget
    if not _fits() and sec_map.get("Previous failed attempt"):
        removed_chars += len(sec_map["Previous failed attempt"])
        sec_map["Previous failed attempt"] = ""
        notes.append("previous failed attempt")

    final_text = _current_text()
    if not _fits():
        notice = (
            f"Target function and bug report alone exceed the {max_input_tokens}-token input limit; "
            "kept the target function whole rather than slicing it."
        )
        if notes:
            notice += f" Trimmed {', '.join(notes)} (~{removed_chars:,} chars)."
        return final_text, True, notice, removed_chars

    notice = (
        f"Context was trimmed (~{removed_chars:,} characters omitted from {', '.join(notes)}) "
        f"to stay within the {max_input_tokens}-token input limit. Target function and bug report kept whole."
    )
    return final_text, True, notice, removed_chars


def trim_messages_to_budget(
    messages: list[dict[str, str]],
    max_input_tokens: int,
) -> tuple[list[dict[str, str]], bool, str]:
    """Trim context cleanly while preserving system prompt, bug report, and target function whole."""
    total = sum(estimate_tokens(m.get("content", "")) for m in messages)
    if total <= max_input_tokens:
        return messages, False, ""

    trimmed_msgs = [dict(m) for m in messages]
    removed_chars = 0

    # 1. Trim middle conversation history first if present
    while len(trimmed_msgs) > 2 and sum(estimate_tokens(m.get("content", "")) for m in trimmed_msgs) > max_input_tokens:
        dropped = trimmed_msgs.pop(1)
        removed_chars += len(dropped.get("content", ""))

    if sum(estimate_tokens(m.get("content", "")) for m in trimmed_msgs) <= max_input_tokens:
        notice = (
            f"Earlier conversation history was trimmed (~{removed_chars:,} characters omitted) "
            f"to stay within the {max_input_tokens}-token input limit."
        )
        return trimmed_msgs, True, notice

    # 2. Structured bug-fix prompt trimming: Related code -> Test output -> other Primary chunks.
    #    NEVER slice inside the Bug report or target function block!
    last = trimmed_msgs[-1]
    sys_tokens = sum(estimate_tokens(m.get("content", "")) for m in trimmed_msgs[:-1])
    if _parse_bugfix_sections(last.get("content", "")) is not None:
        new_body, did_trim, sec_notice, _ = _trim_bugfix_user_message(
            sys_tokens, last.get("content", ""), max_input_tokens
        )
        last["content"] = new_body
        return trimmed_msgs, did_trim or bool(removed_chars), sec_notice

    # 3. Fallback for unstructured general/explain chat messages only
    budget_chars = max(800, int(max_input_tokens * 3.2))
    while sum(estimate_tokens(m.get("content", "")) for m in trimmed_msgs) > max_input_tokens:
        content = last.get("content", "")
        if len(content) <= 400:
            break
        keep = max(400, int(len(content) * 0.72))
        marker = "\n\n[...trimmed to fit model context limit...]\n\n"
        head = int(keep * 0.65)
        tail = keep - head
        removed_chars += len(content) - keep
        last["content"] = content[:head] + marker + content[-tail:]
        if len(last["content"]) >= len(content) or keep <= budget_chars // 4:
            break

    notice = (
        f"Context was trimmed (~{removed_chars:,} characters omitted) to stay within the "
        f"{max_input_tokens}-token input limit."
    )
    return trimmed_msgs, True, notice


class ModelHost(Protocol):
    backend: str
    model_id: str
    revision: str
    prompt_version: str

    def load(self) -> None: ...
    def status(self) -> ModelStatus: ...
    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
        stop_event: threading.Event | None = None,
        mode: str = "chat",
    ) -> Iterator[StreamChunk]: ...
    def unload(self) -> None: ...


class SimulatedHost:
    """Offline deterministic host for UI development and automated testing.

    Clearly flagged as simulated in status and metadata.
    """

    backend = "simulated"
    model_id = "simulated-dev-host"
    revision = "offline-simulated"
    prompt_version = EVAL_PROMPT_VERSION

    def __init__(self, delay_s: float = 0.012, max_input_tokens: int = 2044) -> None:
        self.delay_s = delay_s
        self.max_input_tokens = max_input_tokens
        self._loaded = True
        self._load_time = 0.0

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def status(self) -> ModelStatus:
        ram_u, ram_t = _system_ram_mb()
        return ModelStatus(
            state="ready" if self._loaded else "unavailable",
            backend=self.backend,
            model_id=self.model_id,
            revision=self.revision,
            prompt_version=self.prompt_version,
            load_time_s=self._load_time,
            ram_used_mb=ram_u,
            ram_total_mb=ram_t,
            is_simulated=True,
        )

    def _build_bugfix_reply(self, system_text: str, user_text: str) -> str:
        """Produce a realistic simulated fix matching either bugfix-live-edit-v1 or bugfix-v2."""
        use_live_edit = "<<<<<<< SEARCH" in system_text
        file_m = re.search(r"FILE:\s*([^\s(]+)", user_text)
        path_m = re.search(r"(?:^|\n)([a-zA-Z0-9_./-]+\.py)(?::\d+|\b)", user_text)
        fname = (file_m.group(1).strip() if file_m else (path_m.group(1).strip() if path_m else "app.py"))
        code_m = re.search(r"```(?:python|py)?\s*\r?\n(.*?)```", user_text, re.DOTALL | re.IGNORECASE)
        snippet = code_m.group(1) if code_m else ""
        def_m = re.search(r"((?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\([^)]*\)[^\n]*:\n(?:[ \t]+.*\n?)*)", snippet)

        low = user_text.lower()
        if "cannot fix" in low or "unsolvable" in low or "impossible" in low or "magic_missing" in low:
            return (
                "STATUS: insufficient_evidence\n"
                "CAUSE: [Simulated] The bug report does not provide enough evidence to identify a safe patch."
            )

        func_name = def_m.group(2) if def_m else "target_function"
        func_body = def_m.group(1).rstrip() if def_m else "def target_function():\n    return None"

        if use_live_edit:
            if "return total - discount" in user_text and "max(0" not in user_text:
                return (
                    "STATUS: fix\n"
                    f"FILE: {fname}\n"
                    "CAUSE: Discount subtraction was not clamped at zero, allowing negative totals.\n"
                    "<<<<<<< SEARCH\n"
                    "    return total - discount\n"
                    "=======\n"
                    "    return max(0.0, total - discount)\n"
                    ">>>>>>> REPLACE"
                )
            if "len(username_part) > 128" in user_text:
                return (
                    "STATUS: fix\n"
                    f"FILE: {fname}\n"
                    "CAUSE: Username length limit was set to 128 instead of 64 (RFC 5321).\n"
                    "<<<<<<< SEARCH\n"
                    "    if len(username_part) > 128 or len(domain_part) > 253:\n"
                    "=======\n"
                    "    if len(username_part) > 64 or len(domain_part) > 253:\n"
                    ">>>>>>> REPLACE"
                )
            if "return False and (" in user_text and "_relies_on_idna_mapping" in user_text:
                return (
                    "STATUS: fix\n"
                    f"FILE: {fname}\n"
                    "CAUSE: _relies_on_idna_mapping disabled the ASCII guard with `False`.\n"
                    "<<<<<<< SEARCH\n"
                    "    return False and (\n"
                    "=======\n"
                    "    return not value.isascii() and (\n"
                    ">>>>>>> REPLACE"
                )
            if "a - b" in user_text and "add" in func_name.lower():
                return (
                    "STATUS: fix\n"
                    f"FILE: {fname}\n"
                    "CAUSE: Addition used the subtraction operator (`-`) instead of `+`.\n"
                    "<<<<<<< SEARCH\n"
                    "    return a - b\n"
                    "=======\n"
                    "    return a + b\n"
                    ">>>>>>> REPLACE"
                )
            if "return sum(values) / len(values)" in user_text and "if not values" not in user_text:
                return (
                    "STATUS: fix\n"
                    f"FILE: {fname}\n"
                    "CAUSE: Division by `len(values)` raised ZeroDivisionError on an empty list.\n"
                    "<<<<<<< SEARCH\n"
                    "    return sum(values) / len(values)\n"
                    "=======\n"
                    "    if not values:\n"
                    "        return 0.0\n"
                    "    return sum(values) / len(values)\n"
                    ">>>>>>> REPLACE"
                )
            return (
                "STATUS: insufficient_evidence\n"
                "CAUSE: [Simulated] No known simulated edit rule matched this code."
            )

        fixed_body = func_body
        cause = "[Simulated] Adjusted logic based on retrieved code and error cues."
        if "total - discount" in func_body and "max(0" not in func_body:
            fixed_body = func_body.replace("return total - discount", "return max(0.0, total - discount)")
            cause = "Discount subtraction was not clamped at zero, allowing negative totals."
        elif "a - b" in func_body and "add" in func_name.lower():
            fixed_body = func_body.replace("a - b", "a + b")
            cause = "Addition used the subtraction operator (`-`) instead of `+`."
        elif "sum(values) / len(values)" in func_body and "if not values" not in func_body:
            fixed_body = func_body.replace(
                "return sum(values) / len(values)",
                "if not values:\n        return 0.0\n    return sum(values) / len(values)",
            )
            cause = "Division by `len(values)` raised ZeroDivisionError on an empty list."
        elif "return price * (1 + tax)" in func_body and "discount" in low:
            fixed_body = func_body.replace("return price * (1 + tax)", "return max(0.0, price * (1 + tax))")
            cause = "Price calculation did not guard against negative values."

        return (
            "STATUS: fix\n"
            f"FILE: {fname}\n"
            f"FUNCTION: {func_name}\n"
            f"CAUSE: {cause}\n"
            "```python\n"
            f"{fixed_body}\n"
            "```"
        )

    def _build_chat_reply(self, messages: list[dict[str, str]], mode: str) -> str:
        user_text = messages[-1].get("content", "") if messages else ""
        if mode == "explain":
            files = sorted(set(re.findall(r"([a-zA-Z0-9_./-]+\.py)", user_text)))
            file_note = f"In {', '.join(f'`{f}`' for f in files[:3])}, " if files else "Based on the project context, "
            return (
                f"{file_note}here is a concise summary of how this code works:\n\n"
                "- **Entry point:** The retrieved code handles the requested operation directly and returns the computed result.\n"
                "- **Key behavior:** Inspect the cited lines in the **Projects** tab to verify edge cases and inputs.\n\n"
                "> **Simulated mode:** Connect the Colab Qwen2.5-Coder-7B server in **Settings** for real model explanations."
            )
        return (
            "I'm running in **simulated local mode** right now (no 7B model is downloaded on this laptop).\n\n"
            "You can attach a Python project, inspect files, test bug-fixing workflows with the sandboxed test runner, "
            "or connect your **Colab Qwen2.5-Coder-7B-Instruct** server URL in **Settings** for live inference."
        )

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int | None = None,
        stop_event: threading.Event | None = None,
        mode: str = "chat",
    ) -> Iterator[StreamChunk]:
        effective_max_new = max_new_tokens if max_new_tokens is not None else EVAL_MAX_NEW_TOKENS
        trimmed_msgs, trimmed, notice = trim_messages_to_budget(messages, self.max_input_tokens)
        prompt_tokens = sum(estimate_tokens(m.get("content", "")) for m in trimmed_msgs)
        system_text = trimmed_msgs[0].get("content", "") if trimmed_msgs and trimmed_msgs[0].get("role") == "system" else ""
        user_text = trimmed_msgs[-1].get("content", "") if trimmed_msgs else ""
        full = self._build_bugfix_reply(system_text, user_text) if mode == "bugfix" else self._build_chat_reply(trimmed_msgs, mode)

        # Split into small word/chunk pieces to simulate real streaming
        chunks = re.findall(r"\S+\s*|\n+", full)
        emitted = 0
        for piece in chunks:
            if stop_event is not None and stop_event.is_set():
                yield StreamChunk(
                    done=True,
                    stopped=True,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=emitted,
                    trimmed=trimmed,
                    trimmed_notice=notice,
                )
                return
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            emitted += max(1, estimate_tokens(piece))
            yield StreamChunk(text=piece)

        yield StreamChunk(
            done=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=min(emitted, effective_max_new),
            trimmed=trimmed,
            trimmed_notice=notice,
        )


class RemoteColabHost:
    """Plug-and-play HTTP/SSE client for Qwen2.5-Coder-7B-Instruct running in Google Colab.

    Configure with ``RG_GENERATOR=remote``, ``RG_REMOTE_URL=https://<tunnel>.trycloudflare.com``
    (or ngrok/gradio/custom endpoint), and optional ``RG_REMOTE_TOKEN``.
    Can also be updated at runtime via ``configure(url, token)`` from Settings.
    """

    backend = "remote"
    model_id = EVAL_MODEL_NAME
    revision = EVAL_MODEL_REVISION
    prompt_version = EVAL_PROMPT_VERSION

    def __init__(
        self,
        base_url: str = "",
        token: str = "",
        timeout_s: float = 180.0,
        max_input_tokens: int = 4096,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_s = timeout_s
        self.max_input_tokens = max_input_tokens
        self._last_error: str | None = None
        self._lock = threading.Lock()
        self._remote_info: dict[str, Any] = {}

    def configure(self, base_url: str, token: str = "") -> None:
        with self._lock:
            self.base_url = base_url.strip().rstrip("/")
            self.token = token.strip()
            self._last_error = None
            self._remote_info = {}

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def load(self) -> None:
        if not self.base_url:
            return
        try:
            resp = httpx.get(f"{self.base_url}/health", headers=self._headers(), timeout=8.0)
            resp.raise_for_status()
            self._remote_info = resp.json()
            self.model_id = str(self._remote_info.get("model_id", EVAL_MODEL_NAME))
            self.revision = str(self._remote_info.get("revision", EVAL_MODEL_REVISION))
            self._last_error = None
        except Exception as exc:
            self._last_error = f"Colab server unreachable ({self.base_url}): {exc}"

    def unload(self) -> None:
        self._remote_info = {}

    def status(self) -> ModelStatus:
        ram_u, ram_t = _system_ram_mb()
        if not self.base_url:
            return ModelStatus(
                state="unavailable",
                backend=self.backend,
                model_id=self.model_id,
                revision=self.revision,
                prompt_version=self.prompt_version,
                ram_used_mb=ram_u,
                ram_total_mb=ram_t,
                remote_url="",
                last_error="No Colab server URL configured. Set it in Settings.",
                is_simulated=False,
            )
        if not self._remote_info and self._last_error is None:
            self.load()
        state = "ready" if self._remote_info else "error"
        return ModelStatus(
            state=state,
            backend=self.backend,
            model_id=self.model_id,
            revision=self.revision,
            prompt_version=self.prompt_version,
            load_time_s=self._remote_info.get("load_time_s"),
            vram_used_mb=self._remote_info.get("vram_used_mb"),
            vram_total_mb=self._remote_info.get("vram_total_mb"),
            ram_used_mb=ram_u,
            ram_total_mb=ram_t,
            remote_url=self.base_url,
            last_error=self._last_error,
            is_simulated=False,
        )

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int | None = None,
        stop_event: threading.Event | None = None,
        mode: str = "chat",
    ) -> Iterator[StreamChunk]:
        if not self.base_url:
            yield StreamChunk(done=True, error="No Colab LLM URL configured. Open Settings to connect your Colab server.")
            return

        effective_max_new = max_new_tokens if max_new_tokens is not None else REMOTE_MAX_NEW_TOKENS
        trimmed_msgs, trimmed, notice = trim_messages_to_budget(messages, self.max_input_tokens)
        payload = {
            "messages": trimmed_msgs,
            "max_new_tokens": effective_max_new,
            "mode": mode,
            "prompt_version": self.prompt_version,
            "do_sample": False,
        }
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/v1/stream",
                json=payload,
                headers=self._headers(),
                timeout=self.timeout_s,
            ) as resp:
                resp.raise_for_status()
                prompt_tok = 0
                comp_tok = 0
                for line in resp.iter_lines():
                    if stop_event is not None and stop_event.is_set():
                        yield StreamChunk(
                            done=True,
                            stopped=True,
                            prompt_tokens=prompt_tok,
                            completion_tokens=comp_tok,
                            trimmed=trimmed,
                            trimmed_notice=notice,
                        )
                        return
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    ev = json.loads(data_str)
                    if ev.get("error"):
                        self._last_error = str(ev["error"])
                        yield StreamChunk(done=True, error=str(ev["error"]))
                        return
                    if ev.get("token"):
                        yield StreamChunk(text=str(ev["token"]))
                    if "prompt_tokens" in ev:
                        prompt_tok = int(ev["prompt_tokens"])
                    if "completion_tokens" in ev:
                        comp_tok = int(ev["completion_tokens"])
                self._last_error = None
                yield StreamChunk(
                    done=True,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    trimmed=trimmed,
                    trimmed_notice=notice,
                )
        except httpx.HTTPError as exc:
            msg = f"Colab LLM request failed ({self.base_url}): {exc}"
            self._last_error = msg
            yield StreamChunk(done=True, error=msg)


class QwenLocalHost:
    """Local 4-bit nf4 Qwen2.5-Coder host (defaults to 3B Instruct for 6 GB GPUs).

    Lazy: never downloads or touches GPU unless explicitly selected via RG_GENERATOR=qwen
    or triggered as a failover fallback from ``FailoverModelHost``.
    Override via ``RG_LOCAL_MODEL`` / ``RG_LOCAL_REVISION`` if needed.
    """

    backend = "qwen"
    model_id = LOCAL_MODEL_NAME
    revision = LOCAL_MODEL_REVISION
    prompt_version = EVAL_PROMPT_VERSION

    def __init__(
        self,
        max_input_tokens: int = 2044,
        *,
        model_id: str | None = None,
        revision: str | None = None,
    ) -> None:
        self.max_input_tokens = max_input_tokens
        env_model = os.getenv("RG_LOCAL_MODEL", "").strip()
        env_rev = os.getenv("RG_LOCAL_REVISION", "").strip()
        if model_id is not None:
            self.model_id = model_id
            self.revision = (
                revision
                if revision is not None
                else (LOCAL_MODEL_REVISION if model_id == LOCAL_MODEL_NAME else "main")
            )
        elif env_model:
            self.model_id = env_model
            self.revision = env_rev or (LOCAL_MODEL_REVISION if env_model == LOCAL_MODEL_NAME else "main")
        else:
            self.model_id = LOCAL_MODEL_NAME
            self.revision = env_rev or LOCAL_MODEL_REVISION
        self._model = None
        self._tok = None
        self._state = "unavailable"
        self._load_time_s: float | None = None
        self._last_error: str | None = None
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()

    def load(self) -> None:
        with self._load_lock:
            if self._model is not None and self._state == "ready":
                return
            import torch  # noqa: PLC0415
            import transformers.modeling_utils as mu  # noqa: PLC0415
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: PLC0415

            self._state = "loading"
            self._last_error = None
            t0 = time.perf_counter()
            try:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA GPU unavailable. Use Simulated or Remote Colab host.")
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=False,  # Exact evaluated setting
                    bnb_4bit_compute_dtype=torch.float16,
                )
                tok = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
                # Workaround for transformers 4.41 + accelerate 1.x mismatch where
                # dispatch_model() calls model.to(device) on already-placed 4-bit bnb models.
                with _DISPATCH_LOCK:
                    orig_dispatch = mu.dispatch_model

                    def _safe_dispatch(model: Any, **kw: Any) -> Any:
                        dm = kw.get("device_map")
                        if isinstance(dm, dict) and len(set(dm.values())) == 1:
                            dev = next(iter(dm.values()))
                            for mod in model.modules():
                                for name, buf in mod._buffers.items():
                                    if buf is not None and buf.device.type == "cpu":
                                        mod._buffers[name] = buf.to(dev)
                            model.hf_device_map = dict(dm)
                            return model
                        return orig_dispatch(model, **kw)

                    mu.dispatch_model = _safe_dispatch
                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            self.model_id,
                            revision=self.revision,
                            device_map="cuda",
                            torch_dtype=torch.float16,
                            quantization_config=bnb_cfg,
                        )
                    finally:
                        mu.dispatch_model = orig_dispatch
                model.eval()
                self._tok = tok
                self._model = model
                self._load_time_s = round(time.perf_counter() - t0, 2)
                self._state = "ready"
            except Exception as exc:
                self._state = "error"
                self._last_error = f"{type(exc).__name__}: {exc}"
                self.unload()

    def unload(self) -> None:
        self._model = None
        self._tok = None
        gc.collect()
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def status(self) -> ModelStatus:
        ram_u, ram_t = _system_ram_mb()
        vram_u = vram_t = None
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                vram_t = round(total_b / (1024 * 1024), 1)
                vram_u = round((total_b - free_b) / (1024 * 1024), 1)
        except Exception:
            pass
        return ModelStatus(
            state=self._state,
            backend=self.backend,
            model_id=self.model_id,
            revision=self.revision,
            prompt_version=self.prompt_version,
            load_time_s=self._load_time_s,
            vram_used_mb=vram_u,
            vram_total_mb=vram_t,
            ram_used_mb=ram_u,
            ram_total_mb=ram_t,
            last_error=self._last_error,
            is_simulated=False,
        )

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
        stop_event: threading.Event | None = None,
        mode: str = "chat",
    ) -> Iterator[StreamChunk]:
        import torch  # noqa: PLC0415
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer  # noqa: PLC0415

        if self._model is None or self._tok is None:
            yield StreamChunk(done=True, error=self._last_error or "Model is not loaded.")
            return

        class _EventStop(StoppingCriteria):
            def __init__(self, ev: threading.Event | None) -> None:
                self.ev = ev

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                return bool(self.ev is not None and self.ev.is_set())

        with self._gen_lock:
            trimmed_msgs, trimmed, notice = trim_messages_to_budget(messages, self.max_input_tokens)
            try:
                inputs = self._tok.apply_chat_template(
                    trimmed_msgs,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to("cuda")
                prompt_len = int(inputs["input_ids"].shape[1])
                streamer = TextIteratorStreamer(self._tok, skip_prompt=True, skip_special_tokens=True)
                err_box: list[BaseException] = []

                def _run() -> None:
                    try:
                        with torch.no_grad():
                            self._model.generate(
                                **inputs,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                pad_token_id=self._tok.eos_token_id,
                                streamer=streamer,
                                stopping_criteria=StoppingCriteriaList([_EventStop(stop_event)]),
                            )
                    except BaseException as exc:  # noqa: BLE001
                        err_box.append(exc)
                        streamer.end()

                t = threading.Thread(target=_run, daemon=True)
                t.start()
                comp_tok = 0
                for piece in streamer:
                    if stop_event is not None and stop_event.is_set():
                        t.join(timeout=2.0)
                        yield StreamChunk(
                            done=True,
                            stopped=True,
                            prompt_tokens=prompt_len,
                            completion_tokens=comp_tok,
                            trimmed=trimmed,
                            trimmed_notice=notice,
                        )
                        return
                    if piece:
                        comp_tok += estimate_tokens(piece)
                        yield StreamChunk(text=piece)
                t.join(timeout=5.0)
                if err_box:
                    raise err_box[0]
                yield StreamChunk(
                    done=True,
                    prompt_tokens=prompt_len,
                    completion_tokens=comp_tok,
                    trimmed=trimmed,
                    trimmed_notice=notice,
                )
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                yield StreamChunk(
                    done=True,
                    error="GPU ran out of memory during generation. Try shortening the question or connecting the Colab server.",
                )
            except Exception as exc:
                yield StreamChunk(done=True, error=f"Model generation failed: {exc}")
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


# Backwards-compatible alias (now defaults to local 3B Instruct).
Qwen7BHost = QwenLocalHost


def create_host_from_env() -> ModelHost:
    """Select host from RG_GENERATOR: 'simulated' (default), 'remote', or 'qwen'."""
    mode = os.getenv("RG_GENERATOR", "simulated").strip().lower()
    if mode == "remote":
        return RemoteColabHost(
            base_url=os.getenv("RG_REMOTE_URL", ""),
            token=os.getenv("RG_REMOTE_TOKEN", ""),
        )
    if mode == "qwen":
        return QwenLocalHost()
    return SimulatedHost()


class FailoverModelHost:
    """Remote-first host that automatically falls back to local QwenLocalHost (3B) if Colab is unreachable.

    First preference is ALWAYS given to the configured RemoteColabHost (7B).
    Only when remote is unreachable or fails during health/generation AND
    ``auto_fallback_local`` is True does it lazily load local QwenLocalHost (3B).
    """

    prompt_version = EVAL_PROMPT_VERSION

    def __init__(
        self,
        remote_url: str = "",
        remote_token: str = "",
        *,
        auto_fallback_local: bool = True,
    ) -> None:
        self.remote = RemoteColabHost(remote_url, remote_token)
        self.local = QwenLocalHost()
        self.auto_fallback_local = auto_fallback_local
        self.fallback_active = False
        self._lock = threading.Lock()
        self._local_loading_started = False

    @property
    def backend(self) -> str:
        return self.local.backend if self.fallback_active else self.remote.backend

    @property
    def model_id(self) -> str:
        return self.local.model_id if self.fallback_active else self.remote.model_id

    @property
    def revision(self) -> str:
        return self.local.revision if self.fallback_active else self.remote.revision

    def configure(self, remote_url: str, remote_token: str, auto_fallback_local: bool | None = None) -> None:
        with self._lock:
            self.remote.configure(remote_url, remote_token)
            if auto_fallback_local is not None:
                self.auto_fallback_local = auto_fallback_local
            self.fallback_active = False
        self.load()

    def _trigger_local_load(self) -> None:
        with self._lock:
            if self._local_loading_started or self.local._model is not None:
                return
            self._local_loading_started = True
        self.fallback_active = True
        threading.Thread(target=self.local.load, daemon=True).start()

    def load(self) -> None:
        if self.remote.base_url:
            self.remote.load()
            rs = self.remote.status()
            if rs.state == "ready":
                self.fallback_active = False
                return
        if self.auto_fallback_local:
            self._trigger_local_load()

    def unload(self) -> None:
        self.remote.unload()
        self.local.unload()

    def status(self) -> ModelStatus:
        # Always check remote first if URL is configured
        if self.remote.base_url:
            rs = self.remote.status()
            if rs.state == "ready":
                self.fallback_active = False
                return rs
            if self.auto_fallback_local:
                self._trigger_local_load()
                ls = self.local.status()
                ls.remote_url = self.remote.base_url
                if not ls.last_error and rs.last_error:
                    ls.last_error = f"Remote unreachable ({rs.last_error}); using local fallback."
                return ls
            return rs
        if self.auto_fallback_local:
            return self.local.status()
        return self.remote.status()

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int | None = None,
        stop_event: threading.Event | None = None,
        mode: str = "chat",
    ) -> Iterator[StreamChunk]:
        # 1. Try Remote Colab FIRST
        if self.remote.base_url:
            self.remote.load()
            if self.remote.status().state == "ready":
                self.fallback_active = False
                emitted_any = False
                remote_failed = False
                for chunk in self.remote.stream_generate(
                    messages, max_new_tokens=max_new_tokens, stop_event=stop_event, mode=mode
                ):
                    if chunk.error and not emitted_any and self.auto_fallback_local:
                        remote_failed = True
                        break
                    if chunk.text:
                        emitted_any = True
                    yield chunk
                if not remote_failed:
                    return

        # 2. Fall back to local QwenLocalHost (3B Instruct by default)
        if not self.auto_fallback_local:
            yield StreamChunk(done=True, error=self.remote.status().last_error or "Remote Colab LLM unavailable.")
            return

        self.fallback_active = True
        if self.local._model is None or self.local._state != "ready":
            self.local.load()
        yield from self.local.stream_generate(
            messages,
            max_new_tokens=max_new_tokens if max_new_tokens is not None else EVAL_MAX_NEW_TOKENS,
            stop_event=stop_event,
            mode=mode,
        )
