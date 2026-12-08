import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from repoguard_v2 import web


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "data", tmp_path)
    with TestClient(web.app, headers={"x-repoguard": "workspace"}) as c:
        assert c.post("/api/session").status_code == 200
        yield c


def test_upload_ask_source_and_isolation(client):
    content = archive(
        {"demo/pkg/__init__.py": "", "demo/pkg/math.py": "def square(x):\n    return x*x\n"}
    )
    upload = client.post("/api/repositories?name=demo.zip", content=content)
    assert upload.status_code == 201, upload.text
    rid = upload.json()["id"]
    base = f"/api/repositories/{rid}"
    assert client.get("/api/repositories").json()[0]["id"] == rid
    policies = ["rule_based"]
    if web.checkpoint.exists():
        policies.append("dqn")
    for policy in policies:
        res = client.post(
            base + "/query",
            json={
                "question": "Which file defines the function `pkg.math.square`?",
                "policy": policy,
                "risk": 1,
            },
        )
        assert res.status_code == 200, res.text
        answer = res.json()
        assert answer["model"].startswith("simulated") and answer["actions"]
        assert "comparison" in answer and "justification" in answer
        comp = answer["comparison"]
        assert comp["without_model"]["level"] == 0
        assert "status" in comp["with_model"]
        assert comp["improvement"]["verdict_summary"]
        assert len(answer["justification"]) >= 3
        for citation in answer["evidence"]:
            file = client.get(base + "/files", params={"path": citation["path"]}).json()
            assert citation["first"] <= len(file["text"].splitlines())
        if policy == "rule_based":
            assert answer["evidence"] and answer["verdicts"]
    assert len(client.get(base + "/history").json()) == len(policies)
    trap = client.post(
        base + "/query",
        json={"question": "Which file defines `pkg.math.nonexistent_fn`?", "policy": "rule_based", "risk": 1},
    )
    assert trap.status_code == 200, trap.text
    trap_json = trap.json()
    assert trap_json["actions"][-1] == "ABSTAIN"
    assert trap_json["comparison"]["with_model"]["abstained"] is True
    assert any("AST pre-check" in line for line in trap_json["justification"])
    with TestClient(web.app, headers={"x-repoguard": "workspace"}) as other:
        other.post("/api/session")
        assert other.get(base + "/history").status_code == 404
        assert other.get("/api/repositories").json() == []


def test_invalid_archive_is_atomic(client):
    payload = archive({"../bad.py": "pass"})
    assert client.post("/api/repositories?name=bad.zip", content=payload).status_code == 422
    assert client.get("/api/repositories").json() == []


def test_session_requires_same_origin_client_header():
    with TestClient(web.app) as client:
        assert client.post("/api/session").status_code == 403
        assert client.get("/api/repositories").status_code == 401

def test_replay_compares_same_held_out_question(client):
    response = client.get("/api/replay")
    assert response.status_code == 200
    questions = response.json()
    assert len({q["id"] for q in questions}) == 90
    route = "/api/replay/" + questions[0]["id"]
    result = client.get(route, params={"risk": 1}).json()
    assert result["direct"] and result["model"].startswith("Qwen/")
    expected = ["Rule-based", "DQN"] if web.checkpoint.is_file() else ["Rule-based"]
    assert [row["name"] for row in result["rows"]] == expected
    assert all(row["actions"] for row in result["rows"])
    assert "direct_summary" in result
    assert all("comparison" in row and row["justification"] for row in result["rows"])
    assert client.get(route, params={"risk": -1}).status_code == 422
