"""Tests for the RepoGuard GUI live backend, safety gates, and plug-and-play ModelHost."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from repoguard_v2.bugfix.api import build_v3_router
from repoguard_v2.bugfix.live_runner import TEST_PERMISSION_MESSAGE
from repoguard_v2.chat.router import route_message
from repoguard_v2.llm.host import (
    EVAL_MODEL_NAME,
    EVAL_MODEL_REVISION,
    LOCAL_MODEL_NAME,
    LOCAL_MODEL_REVISION,
    FailoverModelHost,
    SimulatedHost,
    StreamChunk,
    create_host_from_env,
    trim_messages_to_budget,
)
from repoguard_v2.storage.projects import ProjectUploadError
from repoguard_v2.web_gui import GuiRuntime, build_gui_router


def _make_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _make_client(tmp_path: Path) -> TestClient:
    app = FastAPI()
    rt = GuiRuntime(data_dir=tmp_path, host=SimulatedHost(delay_s=0.0), demo_dir=tmp_path / "no_ckpt")
    app.include_router(build_gui_router(rt))
    app.include_router(build_v3_router())
    return TestClient(app)


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            out.append((ev, json.loads(data)))
    return out


def test_health_reports_simulated_honestly(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    h = client.get("/api/gui/health").json()
    assert h["live_llm"] is False
    assert h["model_mode"] == "simulated"
    assert h["checks"]["model"] is False
    assert h["ready"] is False


def test_gate3_endpoint_serves_exact_report(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.get("/api/v3/benchmarks/gate3")
    assert res.status_code == 200
    body = res.json()
    assert "main" in body
    assert body["main"]["provenance"]["provenance"] == "REAL_QWEN7B_EXACT_ZERO_FALLBACK"
    assert "post_hoc_disclosure" in body["main"]
    assert "rule_gated_supp" in body


def test_gate4_endpoint_serves_balanced_report(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    res = client.get("/api/v3/benchmarks/gate4")
    assert res.status_code == 200
    body = res.json()
    assert body["provenance"]["provenance"] == "REAL_QWEN7B_EXACT_ZERO_FALLBACK_GATE4"
    assert body["selection_metric"] == "balanced_solvable_unsolvable"
    assert body["episode_zero_excluded"] is True
    assert "post_hoc_disclosure" in body
    assert body["n_unique_cases"] == 411
    assert body["n_repos"] == 14


def test_router_intents() -> None:
    assert route_message("hello there", has_project=False) == "general"
    assert route_message("Fix apply_discount returning negative total", has_project=True) == "bugfix"
    assert route_message("Explain how billing.py works", has_project=True) == "explain"
    assert route_message("yes that one", has_project=True, has_active_investigation=True) == "bugfix"


def test_context_trimming_notice() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "x" * 20000},
    ]
    trimmed, did_trim, notice = trim_messages_to_budget(msgs, 500)
    assert did_trim is True
    assert "trimmed" in notice.lower()
    assert len(trimmed[-1]["content"]) < len(msgs[-1]["content"])


def test_project_upload_skips_junk_and_rejects_escape(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    bad = _make_zip({"../escape.py": "print(1)"})
    r = client.post("/api/gui/projects", files={"archive": ("bad.zip", bad, "application/zip")})
    assert r.status_code == 422

    good = _make_zip({
        "shop/billing.py": "def apply_discount(total, discount):\n    return total - discount\n",
        "shop/test_billing.py": "from billing import apply_discount\ndef test_zero():\n    assert apply_discount(10, 20) == 0\n",
        "shop/.git/config": "[core]\n",
        "shop/.venv/lib.py": "x = 1\n",
        "shop/__pycache__/a.pyc": "\x00\x01\x02",
    })
    r = client.post("/api/gui/projects", files={"archive": ("shop.zip", good, "application/zip")})
    assert r.status_code == 201
    proj = r.json()
    assert proj["has_tests"] is True
    files = client.get(f"/api/gui/projects/{proj['id']}/files").json()["files"]
    assert "billing.py" in files
    assert "test_billing.py" in files
    assert not any(".git" in f or ".venv" in f or "__pycache__" in f for f in files)


def test_permission_message_warns_honestly() -> None:
    low = TEST_PERMISSION_MESSAGE.lower()
    assert "execute project code" in low
    assert "not full isolation" in low


def test_chat_flow_no_raw_tagged_streaming_and_analytics(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    z = _make_zip({
        "billing.py": (
            "def apply_discount(total: float, discount: float) -> float:\n"
            "    return total - discount\n"
        ),
    })
    proj = client.post("/api/gui/projects", files={"archive": ("shop.zip", z, "application/zip")}).json()
    chat = client.post("/api/gui/chats", json={"title": "New chat", "project_id": proj["id"]}).json()

    # Bugfix turn (no tests in project -> may ASK first or return Not verified, NEVER streams raw STATUS:/FILE:/FUNCTION:)
    res = client.post(
        f"/api/gui/chats/{chat['id']}/messages",
        json={"content": "Fix apply_discount returning negative totals when discount > total (AssertionError: -20 == 0)"},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert not any(ev == "error" for ev, _ in events)
    results = [d for ev, d in events if ev == "result"]
    assert len(results) == 1
    guard = 0
    while results[-1]["status"] == "waiting_user" and guard < 4:
        guard += 1
        prompts = [d for ev, d in events if ev == "prompt"]
        last_prompt = prompts[-1] if prompts else {}
        if last_prompt.get("kind") == "suggest" and last_prompt.get("candidates"):
            payload = {"confirmed_symbol": last_prompt["candidates"][0]["qualname"]}
        else:
            payload = {"content": "apply_discount(100, 120) returns -20 instead of 0"}
        res2 = client.post(f"/api/gui/chats/{chat['id']}/messages", json=payload)
        assert res2.status_code == 200
        next_events = _parse_sse(res2.text)
        assert not any(ev == "error" for ev, _ in next_events)
        events.extend(next_events)
        results = [d for ev, d in events if ev == "result"]
    assert results[-1]["status"] != "waiting_user"
    assert results[-1]["outcome_badge"] in ("not_verified", "declined")
    token_text = "".join(d.get("text", "") for ev, d in events if ev == "token")
    assert "STATUS:" not in token_text
    assert "FUNCTION:" not in token_text

    # Rename & search
    upd = client.patch(f"/api/gui/chats/{chat['id']}", json={"title": "Discount bug"}).json()
    assert upd["title"] == "Discount bug"
    found = client.get("/api/gui/chats?q=Discount").json()["chats"]
    assert len(found) == 1

    # Analytics reflects persisted usage
    an = client.get("/api/gui/analytics").json()
    assert an["total_requests"] >= 1

    # Export & clear
    exp = client.get("/api/gui/export").json()
    assert len(exp["chats"]) == 1
    assert client.delete("/api/gui/data").status_code == 200
    assert client.get("/api/gui/chats").json()["chats"] == []


def test_failover_prefers_remote_then_falls_back_to_local(monkeypatch) -> None:
    host = FailoverModelHost("http://127.0.0.1:19999", auto_fallback_local=True)
    calls: list[str] = []

    def fake_remote_load():
        calls.append("remote_load")
        host.remote._last_error = "unreachable"
        host.remote._remote_info = {}

    def fake_local_load():
        calls.append("local_load")
        host.local._model = object()  # type: ignore[assignment]
        host.local._state = "ready"

    def fake_local_stream(msgs, **kw):
        calls.append("local_stream")
        yield StreamChunk(text="local ok")
        yield StreamChunk(done=True, prompt_tokens=5, completion_tokens=2)

    monkeypatch.setattr(host.remote, "load", fake_remote_load)
    monkeypatch.setattr(host.local, "load", fake_local_load)
    monkeypatch.setattr(host.local, "stream_generate", fake_local_stream)

    out = list(host.stream_generate([{"role": "user", "content": "hi"}]))
    assert calls[0] == "remote_load"
    assert "local_load" in calls
    assert "local_stream" in calls
    assert any(c.text == "local ok" for c in out)
    assert host.fallback_active is True


def test_local_host_defaults_to_3b_while_remote_stays_7b(monkeypatch) -> None:
    monkeypatch.delenv("RG_LOCAL_MODEL", raising=False)
    monkeypatch.delenv("RG_LOCAL_REVISION", raising=False)
    host = FailoverModelHost("http://127.0.0.1:19999", auto_fallback_local=True)
    assert host.remote.model_id == EVAL_MODEL_NAME == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert host.remote.revision == EVAL_MODEL_REVISION == "c03e6d358207e414f1eca0bb1891e29f1db0e242"
    assert host.local.model_id == LOCAL_MODEL_NAME == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert host.local.revision == LOCAL_MODEL_REVISION == "488639f1ff808d1d3d0ba301aef8c11461451ec5"

    monkeypatch.setenv("RG_GENERATOR", "qwen")
    local = create_host_from_env()
    assert local.model_id == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert local.revision == "488639f1ff808d1d3d0ba301aef8c11461451ec5"

    monkeypatch.setenv("RG_LOCAL_MODEL", "Qwen/Custom-Test")
    custom = create_host_from_env()
    assert custom.model_id == "Qwen/Custom-Test"
    assert custom.revision == "main"


def test_local_load_is_serialized_and_runs_once(monkeypatch) -> None:
    import threading
    import time

    host = FailoverModelHost("http://127.0.0.1:19999", auto_fallback_local=True)
    load_count = 0
    count_lock = threading.Lock()

    class _FakeLoader:
        def __call__(self):
            nonlocal load_count
            with host.local._load_lock:
                if host.local._model is not None and host.local._state == "ready":
                    return
                time.sleep(0.1)
                with count_lock:
                    load_count += 1
                host.local._model = object()
                host.local._state = "ready"

    monkeypatch.setattr(host.local, "load", _FakeLoader())
    monkeypatch.setattr(host.remote, "load", lambda: None)
    monkeypatch.setattr(host.local, "stream_generate", lambda msgs, **kw: iter([StreamChunk(text="ok"), StreamChunk(done=True)]))

    t1 = threading.Thread(target=host._trigger_local_load)
    t2 = threading.Thread(target=lambda: list(host.stream_generate([{"role": "user", "content": "hi"}])))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    time.sleep(0.15)
    assert load_count == 1


def test_did_you_mean_suggest_flow(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    z = _make_zip({
        "email_check.py": (
            "def validate_email(value: str, simple_host: bool = False) -> bool:\n"
            "    return '@' in value\n"
        ),
    })
    proj = client.post("/api/gui/projects", files={"archive": ("val.zip", z, "application/zip")}).json()
    chat = client.post("/api/gui/chats", json={"title": "Typo", "project_id": proj["id"]}).json()

    res = client.post(
        f"/api/gui/chats/{chat['id']}/messages",
        json={"content": "Fix validate_emial failing when simple_host is enabled"},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert not any(ev == "error" for ev, _ in events)
    prompts = [d for ev, d in events if ev == "prompt"]
    assert len(prompts) == 1
    assert prompts[0]["kind"] == "suggest"
    assert any("validate_email" in c["qualname"] for c in prompts[0]["candidates"])
