"""Structure-aware chunking.

One chunk per function / method / class / module-level block, so a retrieved chunk is a
complete unit of meaning with exact line numbers. Rules:

* every chunk gets a *header* (file, enclosing class, signature) so it is self-describing
  even when retrieved alone;
* class chunks keep the class line, docstring and method signatures but elide method
  bodies (each method has its own chunk) to avoid duplicating text;
* definitions longer than ``max_chunk_lines`` become overlapping windows that all repeat
  the signature in their header, so no window loses its context;
* module-level code outside any definition (imports, constants) forms a "module" chunk;
* non-Python text files fall back to fixed line windows.
"""

from __future__ import annotations

from typing import Any

from repoguard_v2.types import Chunk, Symbol


def _windows(start: int, end: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Inclusive 1-based line windows covering [start, end]."""
    if end - start + 1 <= size:
        return [(start, end)]
    out, s = [], start
    step = max(1, size - overlap)
    while True:
        e = min(end, s + size - 1)
        out.append((s, e))
        if e >= end:
            return out
        s += step


def _slice(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start - 1:end])


def full_symbol_source(source: str, symbol: Symbol) -> str:
    """Return the complete source text of ``symbol`` from its start_line to end_line."""
    lines = source.splitlines()
    start = max(1, int(symbol.start_line))
    end = min(len(lines), int(symbol.end_line))
    if start > end:
        return ""
    return _slice(lines, start, end)


def _signature(sym: Symbol, lines: list[str]) -> str:
    """First line of the definition (after decorators)."""
    for ln in range(sym.start_line, min(sym.end_line, sym.start_line + 20) + 1):
        text = lines[ln - 1].strip()
        if text.startswith(("def ", "async def ", "class ")):
            return text
    return lines[sym.start_line - 1].strip()


def chunk_python_file(
    repo: str, path: str, source: str, symbols: list[Symbol], cfg: dict[str, Any]
) -> list[Chunk]:
    ch = cfg["chunking"]
    lines = source.splitlines()
    file_syms = sorted((s for s in symbols if s.file == path), key=lambda s: s.start_line)
    chunks: list[Chunk] = []

    for sym in file_syms:
        sig = _signature(sym, lines)
        header = f"# file: {path}\n" + (f"# in class: {sym.parent}\n" if sym.parent else "")
        header += f"# {sym.kind}: {sym.qualname}\n# signature: {sig}"
        if sym.kind == "class":
            text = _class_outline(sym, file_syms, lines)
            chunks.append(Chunk(f"{path}::{sym.qualname}", repo, path, sym.start_line,
                                sym.end_line, "class", "python", text, header, sym.qualname))
            continue
        wins = _windows(sym.start_line, sym.end_line, ch["max_chunk_lines"], ch["window_overlap"])
        for i, (s, e) in enumerate(wins):
            cid = f"{path}::{sym.qualname}" + (f"#part{i + 1}" if len(wins) > 1 else "")
            chunks.append(Chunk(cid, repo, path, s, e, sym.kind, "python",
                                _slice(lines, s, e), header, sym.qualname))

    # module-level lines not covered by any top-level definition
    covered = set()
    for sym in file_syms:
        if sym.parent is None:
            covered.update(range(sym.start_line, sym.end_line + 1))
    free = [i for i in range(1, len(lines) + 1) if i not in covered and lines[i - 1].strip()]
    if free:
        for s, e in _windows(free[0], free[-1], ch["max_chunk_lines"], ch["window_overlap"]):
            body = [lines[i - 1] for i in range(s, e + 1) if i not in covered]
            if any(b.strip() for b in body):
                chunks.append(Chunk(f"{path}::L{s}-{e}", repo, path, s, e, "module", "python",
                                    "\n".join(body), f"# file: {path}\n# module-level code"))
    return chunks


def _class_outline(cls: Symbol, file_syms: list[Symbol], lines: list[str]) -> str:
    """Class source with method bodies replaced by their signature line."""
    methods = [s for s in file_syms if s.parent == cls.qualname]
    out, ln = [], cls.start_line
    for m in methods:
        out.extend(lines[ln - 1:m.start_line - 1])
        out.append(lines[m.start_line - 1] if m.start_line == m.end_line
                   else "    " + _signature(m, lines) + "  # body elided, see method chunk")
        ln = m.end_line + 1
    out.extend(lines[ln - 1:cls.end_line])
    return "\n".join(out)


def chunk_text_file(repo: str, path: str, source: str, language: str, cfg: dict[str, Any]) -> list[Chunk]:
    lines = source.splitlines()
    if not lines:
        return []
    size = cfg["chunking"]["fallback_window_lines"]
    return [
        Chunk(f"{path}::L{s}-{e}", repo, path, s, e, "text", language,
              _slice(lines, s, e), f"# file: {path}")
        for s, e in _windows(1, len(lines), size, cfg["chunking"]["window_overlap"])
    ]
