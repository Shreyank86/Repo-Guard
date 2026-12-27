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
from repoguard_v2.llm.host import FailoverModelHost, SimulatedHost, StreamChunk, trim_messages_to_budget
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
    rt = GuiRuntime(data_dir=tmp_path, host=SimulatedHost(delay_s=0.0))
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
    if results[0]["status"] == "waiting_user":
        res2 = client.post(
            f"/api/gui/chats/{chat['id']}/messages",
            json={"content": "apply_discount(100, 120) returns -20 instead of 0"},
        )
        events.extend(_parse_sse(res2.text))
        results = [d for ev, d in events if ev == "result"]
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


def test_find_and_delete_unwanted_files(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    z = _make_zip({
        "pkg/app.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
        "pkg/notes.md": "# Notes\nsome docs\n",
        "pkg/empty.py": "   \n",
        "pkg/broken.py": "def broken(:\n    pass\n",
        "pkg/backup_copy.txt": "old",
    })
    proj = client.post("/api/gui/projects", files={"archive": ("pkg.zip", z, "application/zip")}).json()
    pid = proj["id"]

    # Scan unwanted candidates
    unwanted_res = client.get(f"/api/gui/projects/{pid}/unwanted")
    assert unwanted_res.status_code == 200
    by_path = {item["path"]: item["reasons"] for item in unwanted_res.json()["files"]}
    assert "non_python" in by_path["notes.md"]
    assert "empty" in by_path["empty.py"]
    assert "parse_error" in by_path["broken.py"]
    assert "non_python" in by_path["backup_copy.txt"]
    assert "app.py" not in by_path

    # Single file delete
    del_one = client.delete(f"/api/gui/projects/{pid}/file", params={"path": "notes.md"})
    assert del_one.status_code == 200
    assert del_one.json()["deleted"] == ["notes.md"]
    assert "notes.md" not in del_one.json()["files"]

    # Batch delete remaining unwanted files
    del_many = client.post(
        f"/api/gui/projects/{pid}/files/delete",
        json={"paths": ["empty.py", "broken.py", "backup_copy.txt"]},
    )
    assert del_many.status_code == 200
    body = del_many.json()
    assert body["files"] == ["app.py"]
    assert body["project"]["file_count"] == 1

    # Path traversal is rejected and missing file returns 404
    assert client.post(f"/api/gui/projects/{pid}/files/delete", json={"paths": ["../escape.py"]}).status_code == 422
    assert client.delete(f"/api/gui/projects/{pid}/file", params={"path": "missing.py"}).status_code == 404

    # Deleting the last remaining indexable file is rejected without harming the project
    last_del = client.delete(f"/api/gui/projects/{pid}/file", params={"path": "app.py"})
    assert last_del.status_code == 422
    assert client.get(f"/api/gui/projects/{pid}/files").json()["files"] == ["app.py"]
