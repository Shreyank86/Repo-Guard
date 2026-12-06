"""stdio MCP server over the folder in FOLDGUARD_PATH: ask_my_folder(question) and ask_with_web(question)."""

from __future__ import annotations

import os

from mcp.server.mcpserver import MCPServer

from foldguard.pipeline import FolderGuard

mcp = MCPServer("foldguard")
_guard: FolderGuard | None = None


def _get_guard() -> FolderGuard | None:
    global _guard
    if _guard is None:
        path = os.environ.get("FOLDGUARD_PATH")
        if not path:
            return None
        _guard = FolderGuard(path)  # index loaded (or built) once, on first call
    return _guard


@mcp.tool()
def ask_my_folder(question: str) -> str:
    """Answer a question only from files in the user's folder (FOLDGUARD_PATH), with exact
    quotes and file names as sources. Replies "I couldn't find this in your files." when the
    files do not support an answer."""
    guard = _get_guard()
    return guard.ask(question)["text"] if guard else "FOLDGUARD_PATH is not set."


@mcp.tool()
def ask_with_web(question: str) -> str:
    """Answer from the user's folder (FOLDGUARD_PATH) first, then Wikipedia, then Brave web search
    (only if BRAVE_API_KEY is set). Every answer is labelled "From your files" or "From the web
    (sourced, not guaranteed true)" and lists its exact quotes and links. Declines when no source
    gives an answer whose quotes all verify."""
    guard = _get_guard()
    return guard.ask_with_web(question)["text"] if guard else "FOLDGUARD_PATH is not set."


if __name__ == "__main__":
    mcp.run("stdio")
