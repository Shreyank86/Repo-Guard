"""stdio MCP server with one tool, ask_my_folder(question), over the folder in FOLDGUARD_PATH."""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from foldguard.pipeline import FolderGuard

mcp = MCPServer("foldguard")
_guard: FolderGuard | None = None


@mcp.tool()
def ask_my_folder(question: str) -> str:
    """Answer a question only from files in the user's folder (FOLDGUARD_PATH), with exact
    quotes and file names as sources. Replies "I couldn't find this in your files." when the
    files do not support an answer."""
    global _guard
    if _guard is None:
        path = os.environ.get("FOLDGUARD_PATH")
        if not path:
            return "FOLDGUARD_PATH is not set."
        _guard = FolderGuard(path)  # index loaded (or built) once, on first call
    return _guard.ask(question)["text"]


if __name__ == "__main__":
    mcp.run("stdio")
