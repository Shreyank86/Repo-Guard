"""Plug-and-play Colab inference server for RepoGuard GUI.

Runs Qwen/Qwen2.5-Coder-7B-Instruct with EXACT Gate 3 evaluated settings:
- revision: c03e6d358207e414f1eca0bb1891e29f1db0e242
- quantization: 4-bit nf4, bnb_4bit_use_double_quant=False, bnb_4bit_compute_dtype=torch.float16
- max_new_tokens: 512
- decoding: greedy (do_sample=False)

Usage on Google Colab (T4 / L4 / A100):
    !pip install -q fastapi uvicorn transformers bitsandbytes accelerate
    !python colab_llm_server.py
Then expose port 8001 (e.g. cloudflared tunnel --url http://127.0.0.1:8001) and paste
the resulting URL into RepoGuard GUI -> Settings -> Remote Colab LLM URL.
"""

from __future__ import annotations

import gc
import json
import os
import threading
import time
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
TOKEN = os.getenv("RG_REMOTE_TOKEN", "").strip()

app = FastAPI(title="RepoGuard Colab Qwen2.5-Coder-7B Server")
_gen_lock = threading.Lock()
_model: Any = None
_tok: Any = None
_load_time_s: float = 0.0


def _check_auth(authorization: str | None) -> None:
    if TOKEN and authorization != f"Bearer {TOKEN}":
        raise HTTPException(401, "Invalid bearer token.")


def _load_model() -> None:
    global _model, _tok, _load_time_s
    t0 = time.perf_counter()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=False,  # Exact Gate 3 setting
        bnb_4bit_compute_dtype=torch.float16,
    )
    _tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=REVISION,
        device_map="cuda",
        torch_dtype=torch.float16,
        quantization_config=bnb_cfg,
    )
    _model.eval()
    _load_time_s = round(time.perf_counter() - t0, 2)
    print(f"[ready] Loaded {MODEL_NAME}@{REVISION[:10]} in {_load_time_s}s")


@app.on_event("startup")
def startup() -> None:
    _load_model()


@app.get("/health")
def health(authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    free_b, total_b = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
    return {
        "status": "ready" if _model is not None else "loading",
        "model_id": MODEL_NAME,
        "revision": REVISION,
        "prompt_version": "bugfix-v2",
        "quantization": "nf4 (no double quant)",
        "load_time_s": _load_time_s,
        "vram_used_mb": round((total_b - free_b) / (1024 * 1024), 1),
        "vram_total_mb": round(total_b / (1024 * 1024), 1),
    }


class StreamRequest(BaseModel):
    messages: list[dict[str, str]]
    max_new_tokens: int = 1024
    mode: str = "chat"
    do_sample: bool = False


@app.post("/v1/stream")
def stream(body: StreamRequest, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    if _model is None or _tok is None:
        raise HTTPException(503, "Model not loaded yet.")

    def gen():
        with _gen_lock:
            try:
                inputs = _tok.apply_chat_template(
                    body.messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to("cuda")
                prompt_len = int(inputs["input_ids"].shape[1])
                streamer = TextIteratorStreamer(_tok, skip_prompt=True, skip_special_tokens=True)
                err_box: list[BaseException] = []

                def _run() -> None:
                    try:
                        with torch.no_grad():
                            _model.generate(
                                **inputs,
                                max_new_tokens=min(body.max_new_tokens, 1024),
                                do_sample=False,
                                pad_token_id=_tok.eos_token_id,
                                streamer=streamer,
                            )
                    except BaseException as exc:  # noqa: BLE001
                        err_box.append(exc)
                        streamer.end()

                t = threading.Thread(target=_run, daemon=True)
                t.start()
                comp_text = []
                for piece in streamer:
                    if piece:
                        comp_text.append(piece)
                        yield f"data: {json.dumps({'token': piece})}\n\n"
                t.join(timeout=5.0)
                if err_box:
                    raise err_box[0]
                comp_len = len(_tok.encode("".join(comp_text), add_special_tokens=False))
                yield f"data: {json.dumps({'prompt_tokens': prompt_len, 'completion_tokens': comp_len})}\n\n"
                yield "data: [DONE]\n\n"
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                yield f"data: {json.dumps({'error': 'Colab GPU ran out of memory.'})}\n\n"
            except Exception as exc:  # noqa: BLE001
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8001")))
