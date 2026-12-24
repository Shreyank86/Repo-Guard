"""Unit tests for the 'did you mean' suggestion engine (spelling + docstring similarity)."""

from __future__ import annotations

from repoguard_v2.bugfix.did_you_mean import DidYouMeanEngine
from repoguard_v2.indexing.index_store import RepoIndex
from repoguard_v2.types import SourceFile, Symbol


def _make_index() -> RepoIndex:
    files = [
        SourceFile("parser.py", "python", 80, "a", 1000, True),
        SourceFile("cache.py", "python", 60, "b", 800, True),
        SourceFile("http.py", "python", 90, "c", 1200, True),
    ]
    symbols = [
        Symbol("parser.parse_stream", "parse_stream", "function", "parser.py", 10, 30, ["stream"], None, [], "Parse key-value dotenv lines from a text stream."),
        Symbol("parser.parse_binding", "parse_binding", "function", "parser.py", 35, 55, ["reader"], None, [], "Read a single binding entry from the dotenv reader."),
        Symbol("parser.decode_escapes", "decode_escapes", "function", "parser.py", 60, 75, ["string"], None, [], "Decode backslash escape sequences inside quoted strings."),
        Symbol("cache.evict_expired", "evict_expired", "function", "cache.py", 5, 25, ["now"], None, [], "Remove expired entries from the TTL cache."),
        Symbol("http.parse_header_links", "parse_header_links", "function", "http.py", 12, 40, ["value"], None, [], "Parse HTTP Link header values into a list of dicts."),
    ]
    return RepoIndex("demo", "abc", files, symbols, [], [], [])


def test_exact_symbol_found_without_suggestion():
    engine = DidYouMeanEngine(_make_index())
    res = engine.lookup("parse_stream")
    assert res.status == "found"
    assert res.candidates == []
    assert res.requires_confirmation is False


def test_typo_returns_at_most_three_candidates_and_requires_confirmation():
    engine = DidYouMeanEngine(_make_index())
    res = engine.lookup("parse_strem", "dotenv lines fail")
    assert res.status == "suggest"
    assert 1 <= len(res.candidates) <= 3
    assert res.candidates[0].qualname == "parser.parse_stream"
    assert res.candidates[0].file == "parser.py"
    assert res.candidates[0].summary
    assert res.requires_confirmation is True


def test_semantic_docstring_match_suggests_candidate():
    engine = DidYouMeanEngine(_make_index())
    res = engine.lookup("cleanup_old_items", "remove expired entries from ttl cache")
    assert res.status == "suggest"
    assert res.candidates[0].qualname == "cache.evict_expired"


def test_unrelated_symbol_returns_no_match():
    engine = DidYouMeanEngine(_make_index())
    res = engine.lookup("quantum_teleport_matrix", "warp drive navigation controller")
    assert res.status == "no_match"
    assert res.candidates == []
    assert "nothing in this repository closely matches" in res.message.lower()


def test_excludes_test_files_and_test_helpers():
    idx = RepoIndex(
        "demo",
        "abc",
        [
            SourceFile("src/pkg/parser.py", "python", 40, "a", 500, True),
            SourceFile("tests/test_parser.py", "python", 60, "b", 800, True),
            SourceFile("test_smoke.py", "python", 30, "c", 400, True),
            SourceFile("tests/conftest.py", "python", 20, "d", 300, True),
        ],
        [
            Symbol("pkg.parser.parse_line", "parse_line", "function", "src/pkg/parser.py", 1, 20, ["s"], None, [], "Parse a single line."),
            Symbol("tests.test_parser.parse_line_helper", "parse_line_helper", "function", "tests/test_parser.py", 1, 10, ["s"], None, [], "Helper inside tests."),
            Symbol("tests.test_parser.test_parse_lin", "test_parse_lin", "function", "tests/test_parser.py", 12, 20, [], None, [], "Unit test for parse_line."),
            Symbol("test_smoke.parse_lin", "parse_lin", "function", "test_smoke.py", 1, 10, [], None, [], "Smoke test helper."),
            Symbol("tests.conftest.parse_line_fixture", "parse_line_fixture", "function", "tests/conftest.py", 1, 10, [], None, [], "Pytest fixture."),
        ],
        [],
        [],
        [],
    )
    engine = DidYouMeanEngine(idx)
    assert [s.qualname for s in engine.symbols] == ["pkg.parser.parse_line"]
    res = engine.lookup("parse_lin", "parse line bug")
    assert res.status == "suggest"
    assert all(c.file == "src/pkg/parser.py" for c in res.candidates)

