from repoguard_v2.config import load_config
from repoguard_v2.indexing.chunker import _windows, chunk_python_file
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.ingestion.python_parser import parse_python


def test_windows_cover_range_with_overlap():
    w = _windows(1, 100, 40, 10)
    assert w[0] == (1, 40) and w[-1][1] == 100
    assert all(b[0] <= a[1] for a, b in zip(w, w[1:]))  # consecutive windows overlap


def test_every_symbol_has_a_chunk_with_exact_lines(mini_index, mini_repo):
    chunk_syms = {c.symbol for c in mini_index.chunks if c.symbol}
    assert {s.qualname for s in mini_index.symbols} <= chunk_syms
    for c in mini_index.chunks:
        if c.kind in ("function", "method"):
            src = (mini_repo / c.file).read_text().splitlines()
            assert c.text == "\n".join(src[c.start_line - 1:c.end_line])


def test_class_chunk_elides_method_bodies(mini_index):
    cls = next(c for c in mini_index.chunks if c.symbol == "minipkg.core.Scheduler")
    assert "body elided" in cls.text and "self._run_job(job)" not in cls.text


def test_module_chunk_holds_imports(mini_index):
    mod = [c for c in mini_index.chunks if c.kind == "module" and c.file == "src/minipkg/core.py"]
    assert mod and "from collections.abc import Hashable" in mod[0].text


def test_long_function_split_keeps_signature_in_header():
    body = "\n".join(f"    x{i} = {i}" for i in range(150))
    src = f"def big(a, b):\n{body}\n"
    p = parse_python("m.py", src)
    chunks = chunk_python_file("r", "m.py", src, p.symbols, load_config())
    parts = [c for c in chunks if c.symbol == "m.big"]
    assert len(parts) > 2 and all("def big(a, b):" in c.header for c in parts)


def test_resolve_aliases_and_calls(mini_index):
    assert [s.qualname for s in mini_index.resolve("Job.at")] == ["minipkg.core.Job.at"]
    assert mini_index.resolve("minipkg.slugify")[0].qualname == "minipkg.util.slugify"  # re-export
    assert mini_index.resolve("no_such_thing") == []
    callers = {c.caller for c in mini_index.callers_of("minipkg.core.Scheduler.every")}
    assert "minipkg.core.every" in callers


def test_save_load_roundtrip(mini_index, tmp_path):
    mini_index.save(tmp_path / "idx")
    loaded = RepoIndex.load(tmp_path / "idx")
    assert loaded.stats() == mini_index.stats()
    assert loaded.resolve("Scheduler")[0].file == "src/minipkg/core.py"


def test_same_qualname_in_py_and_pyi_keeps_both(tmp_path, cfg):
    from repoguard_v2.indexing.index_store import build_index
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def f(a):\n    return a\n")
    (tmp_path / "pkg" / "mod.pyi").write_text("def f(a: int) -> int: ...\n")
    idx = build_index(tmp_path, "t", cfg)
    assert sorted(s.file for s in idx.resolve("pkg.mod.f")) == ["pkg/mod.py", "pkg/mod.pyi"]
