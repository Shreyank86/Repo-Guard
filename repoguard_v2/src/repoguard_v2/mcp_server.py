"""Stdio MCP server exposing RepoGuard's DQN + AST verification tools to Antigravity."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

from repoguard_v2.analysis import analyse
from repoguard_v2.config import PROJECT_ROOT, load_config
from repoguard_v2.controller.baselines import make_rule_based
from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.controller.env import RepoGuardEnv, run_episode
from repoguard_v2.controller.justify import (
    _ast_precheck_reason,
    build_comparison_and_justification,
)
from repoguard_v2.controller.outcomes import build_outcome_table
from repoguard_v2.indexing.index_store import RepoIndex, build_index
from repoguard_v2.llm.backends import make_generator
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.risk.features import question_features
from repoguard_v2.types import Question

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "repoguard", "version": "2.0.0"}

TOOLS = [
    {
        "name": "verify_and_answer_repo",
        "description": (
            "Index a local repository folder (no ZIP required), run RepoGuard's hybrid retrieval, "
            "AST claim verifier, and trained Double DQN (or rule_based) controller, and return a "
            "verified answer or principled abstention with citations, without-vs-with comparison, "
            "and per-input justification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the local repository directory.",
                },
                "question": {
                    "type": "string",
                    "description": "Question about the repository.",
                },
                "policy": {
                    "type": "string",
                    "enum": ["dqn", "rule_based"],
                    "default": "dqn",
                    "description": "Controller policy to run (defaults to trained dqn).",
                },
                "risk": {
                    "type": "number",
                    "minimum": 0.25,
                    "maximum": 4.0,
                    "default": 1.0,
                    "description": "Risk penalty lambda (0.25=lenient, 1.0=balanced, 4.0=strict).",
                },
            },
            "required": ["repo_path", "question"],
        },
    },
    {
        "name": "check_symbol_ast",
        "description": (
            "Run RepoGuard's fast AST pre-check on a local repository folder to verify whether "
            "symbols and file paths named in a question exist, and detect near-miss typos or runtime cues."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Absolute path to the local repository directory.",
                },
                "question": {
                    "type": "string",
                    "description": "Question containing code symbols or file paths to check.",
                },
            },
            "required": ["repo_path", "question"],
        },
    },
]


class RepoGuardMCP:
    """Stateful handler for RepoGuard MCP tool calls."""

    def __init__(self) -> None:
        self.cfg = load_config(
            overrides={
                "llm.backend": os.getenv("RG_GENERATOR", "simulated"),
                "llm.revision": os.getenv("RG_MODEL_REVISION", "main"),
            }
        )
        self.checkpoint = Path(os.getenv("RG_CHECKPOINT", PROJECT_ROOT / "outputs/demo/dqn.pt"))
        self._indexes: dict[str, RepoIndex] = {}
        self._gen = None

    def _index(self, repo_path: str) -> RepoIndex:
        p = Path(repo_path).resolve()
        if not p.is_dir():
            raise ValueError(f"Repository path does not exist or is not a directory: {repo_path}")
        key = str(p)
        if key not in self._indexes:
            self._indexes[key] = build_index(p, p.name, self.cfg)
        return self._indexes[key]

    def _generator(self):
        if self._gen is None:
            self._gen = make_generator(self.cfg)
        return self._gen

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "check_symbol_ast":
            idx = self._index(args["repo_path"])
            qa = analyse(args["question"])
            qf = question_features(qa, idx)
            return {
                "repo": idx.repo,
                "stats": idx.stats(),
                "symbols_detected": qa.symbols,
                "files_detected": qa.files,
                "question_features": qf,
                "assessment": _ast_precheck_reason(qf),
            }

        if name == "verify_and_answer_repo":
            idx = self._index(args["repo_path"])
            question = args["question"].strip()
            if not question:
                raise ValueError("Question must not be empty.")
            requested_policy = args.get("policy", "dqn")
            risk = float(args.get("risk", 1.0))
            risk = max(0.25, min(4.0, risk))

            gen = self._generator()
            table = build_outcome_table(
                Question("mcp", idx.repo, "mcp", "mcp", question, True),
                idx,
                HybridRetriever(idx, self.cfg),
                gen,
                self.cfg["retrieval"]["top_k"],
            )
            env = RepoGuardEnv([table], self.cfg)
            if requested_policy == "dqn" and self.checkpoint.is_file():
                agent = DQNAgent(env.obs_dim, env.n_actions, self.cfg)
                agent.load_state_dict(
                    torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                )
                policy = lambda obs, mask, _env: agent.act(obs, mask, greedy=True)  # noqa: E731
                policy_label = "Trained DQN"
            else:
                policy = make_rule_based(self.cfg)
                policy_label = "Rule-based"

            rec = run_episode(env, policy, table, risk)
            comparison, justification = build_comparison_and_justification(
                table, rec, policy_label, risk
            )
            level = (
                table.levels[rec.answered_level]
                if rec.answered_level is not None and rec.actions[-1] != "ABSTAIN"
                else None
            )
            chunks = {c.chunk_id: c for c in idx.chunks}
            evidence = [chunks[k] for k in level.evidence_ids] if level else []
            return {
                "repo": idx.repo,
                "policy": policy_label,
                "risk": risk,
                "model": gen.model_id,
                "actions": rec.actions,
                "answer": (
                    level.answer
                    if level
                    else "I can't answer this reliably from the repository."
                ),
                "status": level.graded["status"] if level else "abstain",
                "verdicts": level.verdicts if level else [],
                "evidence": [
                    {
                        "path": c.file,
                        "first": c.start_line,
                        "last": c.end_line,
                        "snippet": c.text,
                    }
                    for c in evidence
                ],
                "comparison": comparison,
                "justification": justification,
            }

        raise ValueError(f"Unknown tool: {name}")


def handle_message(server: RepoGuardMCP, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request; return None for notifications."""
    msg_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if msg_id is None:
        return None

    try:
        if method == "initialize":
            result: Any = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            payload = server.call_tool(params["name"], params.get("arguments") or {})
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": msg_id, "result": result}
    except Exception as exc:  # noqa: BLE001
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32000, "message": str(exc)},
        }


def main() -> None:
    server = RepoGuardMCP()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        resp = handle_message(server, json.loads(line))
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
