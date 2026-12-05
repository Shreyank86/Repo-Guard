"""Python structure extraction with the standard-library ``ast`` module.

Why ``ast`` and not tree-sitter: for Python, ``ast`` is the reference grammar (exact
line numbers, parameters, decorators) and needs no dependency. Structural verification
is only as good as this parse, so exactness matters more than multi-language support.

Outputs per file: symbols (functions / methods / classes), import records and call edges.
Call edges carry a *candidate* resolved name; ``indexing.index_store`` keeps it only if it
names a real symbol in the repository.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from repoguard_v2.types import CallEdge, ImportRecord, Symbol

SOURCE_ROOTS = ("src", "lib")


def module_name(rel_path: str) -> str:
    """``src/pkg/mod.py`` -> ``pkg.mod``; ``pkg/__init__.py`` -> ``pkg``."""
    parts = list(PurePosixPath(rel_path).with_suffix("").parts)
    if len(parts) > 1 and parts[0] in SOURCE_ROOTS:
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or PurePosixPath(rel_path).stem


def _is_package_init(rel_path: str) -> bool:
    return PurePosixPath(rel_path).name == "__init__.py"


def resolve_relative(module: str | None, level: int, current_module: str, is_init: bool) -> str:
    """Turn ``from ..x import y`` into an absolute module name."""
    if level == 0:
        return module or ""
    package = current_module.split(".") if is_init else current_module.split(".")[:-1]
    base = package[: len(package) - (level - 1)] if level > 1 else package
    return ".".join([*base, module] if module else base)


@dataclass
class ParsedPython:
    path: str
    module: str
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[ImportRecord] = field(default_factory=list)
    calls: list[CallEdge] = field(default_factory=list)
    error: str | None = None


def _dotted(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted(expr.value)
        return f"{base}.{expr.attr}" if base else None
    return None


def _params(args: ast.arguments) -> list[str]:
    names = [a.arg for a in (*args.posonlyargs, *args.args)]
    if args.vararg:
        names.append(args.vararg.arg)
    names += [a.arg for a in args.kwonlyargs]
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


class _Visitor(ast.NodeVisitor):
    def __init__(self, parsed: ParsedPython, is_init: bool) -> None:
        self.p = parsed
        self.is_init = is_init
        self.scope: list[tuple[str, str]] = []   # (kind, qualname)
        self.bindings: dict[str, str] = {}       # local name -> absolute dotted target
        self.instances: dict[str, str] = {}      # module-level var -> class qualname

    # ---- imports ---------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.p.imports.append(ImportRecord(self.p.path, "", alias.name, node.lineno))
            local = alias.asname or alias.name.split(".")[0]
            self.bindings[local] = alias.name if alias.asname else alias.name.split(".")[0]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = resolve_relative(node.module, node.level, self.p.module, self.is_init)
        for alias in node.names:
            self.p.imports.append(ImportRecord(self.p.path, module, alias.name, node.lineno))
            if alias.name != "*":
                self.bindings[alias.asname or alias.name] = f"{module}.{alias.name}"

    # ---- definitions -----------------------------------------------------------
    def _qual(self, name: str) -> str:
        return f"{self.scope[-1][1]}.{name}" if self.scope else f"{self.p.module}.{name}"

    def _visit_def(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        qual = self._qual(node.name)
        in_class = bool(self.scope) and self.scope[-1][0] == "class"
        if isinstance(node, ast.ClassDef):
            kind, params = "class", []
        else:
            kind, params = ("method" if in_class else "function"), _params(node.args)
        doc = ast.get_docstring(node) or ""
        self.p.symbols.append(Symbol(
            qualname=qual, name=node.name, kind=kind, file=self.p.path,
            start_line=min([node.lineno, *(d.lineno for d in node.decorator_list)]),
            end_line=node.end_lineno or node.lineno,
            params=params,
            parent=self.scope[-1][1] if in_class else None,
            decorators=[ast.unparse(d) for d in node.decorator_list],
            doc=doc.strip().splitlines()[0] if doc.strip() else "",
        ))
        self.scope.append((kind, qual))
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = _visit_def
    visit_AsyncFunctionDef = _visit_def
    visit_ClassDef = _visit_def

    def visit_Assign(self, node: ast.Assign) -> None:
        # module-level ``x = SomeClass(...)`` lets ``x.method()`` resolve to SomeClass.method
        if not self.scope and isinstance(node.value, ast.Call):
            target_cls = self._candidate(_dotted(node.value.func) or "")
            for t in node.targets:
                if isinstance(t, ast.Name) and target_cls:
                    self.instances[t.id] = target_cls
        self.generic_visit(node)

    # ---- calls -------------------------------------------------------------------
    def _enclosing_class(self) -> str | None:
        for kind, qual in reversed(self.scope):
            if kind == "class":
                return qual
        return None

    def _candidate(self, text: str) -> str | None:
        head, _, rest = text.partition(".")
        if head in ("self", "cls"):
            cls = self._enclosing_class()
            return f"{cls}.{rest}" if cls and rest else None
        if head in self.instances:
            return f"{self.instances[head]}.{rest}" if rest else self.instances[head]
        if head in self.bindings:
            return f"{self.bindings[head]}.{rest}" if rest else self.bindings[head]
        if not rest:
            return f"{self.p.module}.{head}"  # same-module name; validated later
        return None

    def visit_Call(self, node: ast.Call) -> None:
        text = _dotted(node.func)
        if text:
            caller = next((q for k, q in reversed(self.scope) if k != "class"), self.p.module)
            self.p.calls.append(CallEdge(caller, text, self._candidate(text), self.p.path, node.lineno))
        self.generic_visit(node)


def parse_python(rel_path: str, source: str) -> ParsedPython:
    """Parse one file. Syntax errors are returned in ``error``, never raised."""
    parsed = ParsedPython(path=rel_path, module=module_name(rel_path))
    try:
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError) as exc:
        parsed.error = f"{exc.__class__.__name__}: {exc}"
        return parsed
    visitor = _Visitor(parsed, _is_package_init(rel_path))
    # Two passes: first collect module-level instances/bindings, then record calls with them.
    pre = _Visitor(ParsedPython(rel_path, parsed.module), visitor.is_init)
    pre.visit(tree)
    visitor.bindings, visitor.instances = pre.bindings, pre.instances
    visitor.visit(tree)
    return parsed
