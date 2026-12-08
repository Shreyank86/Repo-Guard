import json

from repoguard_v2.mcp_server import RepoGuardMCP, handle_message


def test_mcp_initialize_and_list_tools():
    srv = RepoGuardMCP()
    init = handle_message(srv, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "repoguard"
    tools = handle_message(srv, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in tools["result"]["tools"]]
    assert names == ["verify_and_answer_repo", "check_symbol_ast"]
    assert handle_message(srv, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_mcp_verify_and_ast_check_on_local_folder(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf8")
    (pkg / "math.py").write_text("def square(x):\n    return x * x\n", encoding="utf8")

    srv = RepoGuardMCP()
    ast_res = handle_message(
        srv,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "check_symbol_ast",
                "arguments": {
                    "repo_path": str(tmp_path),
                    "question": "Which file defines pkg.math.square?",
                },
            },
        },
    )
    assert ast_res["result"]["isError"] is False
    ast_payload = json.loads(ast_res["result"]["content"][0]["text"])
    assert ast_payload["question_features"]["symbol_resolved"] == 1.0

    ans_res = handle_message(
        srv,
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "verify_and_answer_repo",
                "arguments": {
                    "repo_path": str(tmp_path),
                    "question": "Which file defines pkg.math.square?",
                    "policy": "dqn",
                    "risk": 1.0,
                },
            },
        },
    )
    assert ans_res["result"]["isError"] is False
    payload = json.loads(ans_res["result"]["content"][0]["text"])
    assert payload["actions"]
    assert payload["comparison"]["improvement"]["verdict_summary"]
    assert len(payload["justification"]) >= 3

    trap_res = handle_message(
        srv,
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "verify_and_answer_repo",
                "arguments": {
                    "repo_path": str(tmp_path),
                    "question": "Which file defines pkg.math.missing_fn?",
                    "policy": "rule_based",
                    "risk": 1.0,
                },
            },
        },
    )
    trap_payload = json.loads(trap_res["result"]["content"][0]["text"])
    assert trap_payload["actions"][-1] == "ABSTAIN"
    assert trap_payload["comparison"]["with_model"]["abstained"] is True
