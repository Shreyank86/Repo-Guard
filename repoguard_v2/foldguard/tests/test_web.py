"""Web mode with mocked HTTP and a mocked generator: no network, no Ollama."""

import io
import json
import urllib.error
import urllib.parse

import pytest

from foldguard import generator, web
from foldguard.pipeline import FILES_LABEL, WEB_DECLINE, FolderGuard

ARTICLE = ("The Eiffel Tower is a wrought-iron lattice tower in Paris.\n\n"
           "The tower was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair.")
EIFFEL_URL = "https://en.wikipedia.org/wiki/Eiffel_Tower"
BRAVE_URL = "https://example.org/eiffel"
BRAVE_HTML = ("<html><head><style>p{}</style><script>var x = 'completed in 1999';</script></head>"
              "<body><p>The tower was <b>completed</b> in   1889.</p></body></html>")
Q = "In which year was the Eiffel Tower completed?"


def wiki_route(params):
    if params.get("list") == "search":
        return {"query": {"search": [{"title": "Eiffel Tower"}]}}
    return {"query": {"pages": [{"title": params["titles"], "extract": ARTICLE}]}}


@pytest.fixture
def net(monkeypatch, tmp_path):
    """Mock urlopen; records (url, headers, timeout) of every request."""
    monkeypatch.setenv("FOLDGUARD_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    calls, fail = [], set()

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        calls.append((url, dict(req.header_items()), timeout))
        if any(url.startswith(f) for f in fail):
            raise urllib.error.URLError("offline")
        parts = urllib.parse.urlsplit(url)
        if url.startswith(web.WIKI_API):
            body = json.dumps(wiki_route(dict(urllib.parse.parse_qsl(parts.query)))).encode()
        elif url.startswith(web.BRAVE_API):
            body = json.dumps({"web": {"results": [{"url": BRAVE_URL}]}}).encode()
        elif url == BRAVE_URL:
            body = BRAVE_HTML.encode()
        else:
            raise AssertionError(f"unexpected request {url}")
        return io.BytesIO(body)

    monkeypatch.setattr(web.urllib.request, "urlopen", fake_urlopen)
    return calls, fail


def test_wikipedia_search_then_extract_with_user_agent_timeout_and_cache(net):
    calls, _ = net
    assert web.wikipedia_pages(Q) == {EIFFEL_URL: ARTICLE}
    assert len(calls) == 2 and all(t == 10 for _, _, t in calls)
    assert all(h["User-agent"].startswith("FolderGuard/") for _, h, _ in calls)
    assert "list=search" in calls[0][0] and "srlimit=3" in calls[0][0] and "explaintext=1" in calls[1][0]
    web.wikipedia_pages(Q)
    assert len(calls) == 2  # second call served from the disk cache


def test_only_http_urls_are_fetched(net):
    with pytest.raises(ValueError):
        web.http_get("file:///etc/passwd")


def test_strip_html_drops_scripts_and_styles():
    assert web.strip_html(BRAVE_HTML) == "The tower was completed in 1889."


def test_brave_sends_key_and_strips_pages(net):
    calls, _ = net
    assert web.brave_pages(Q, "k123") == {BRAVE_URL: "The tower was completed in 1889."}
    assert calls[0][1]["X-subscription-token"] == "k123" and "count=3" in calls[0][0]


def test_verify_requires_verbatim_quote_from_that_url_and_relevance():
    pages = {EIFFEL_URL: ARTICLE}
    ok = {"statement": "The Eiffel Tower was completed in 1889", "quote": "tower was constructed from 1887 to\n 1889",
          "url": EIFFEL_URL}
    assert web.verify(ok, pages, Q)[0] == "VERIFIED"
    assert web.verify({**ok, "quote": "tower was constructed from 1887 to 1890"}, pages, Q)[0] == "NOT_FOUND"
    assert web.verify({**ok, "url": "https://en.wikipedia.org/wiki/Paris"}, pages, Q)[0] == "NOT_FOUND"
    assert web.verify({**ok, "url": None}, pages, Q)[0] == "MALFORMED"
    assert web.verify({**ok, "quote": "in Paris"}, pages, Q)[0] == "UNSUPPORTED"


def test_chunks_rank_by_bm25():
    pages = {"u": " ".join(["filler"] * 400 + ["Eiffel", "tower", "completed", "1889"])}
    chunks = web.chunk_pages(pages)
    assert len(chunks) > 1 and all(len(c.text.split()) <= web.CHUNK_WORDS for c in chunks)
    assert "1889" in web.rank(Q, chunks, k=1)[0].chunk.text


def guard_with_local(answered: bool) -> FolderGuard:
    g = FolderGuard.__new__(FolderGuard)  # no folder index needed: ask() is replaced
    g.ask = lambda q: {"answered": answered, "text": "local text" if answered else "no",
                       "answer": "local" if answered else "", "claims": [], "raw": ""}
    return g


def fake_generate(by_url):
    """Generator stub: answers with the claim given for the first passage's URL."""
    def gen(question, evidence, timeout=300, web=False):
        assert web
        claim = by_url.get(evidence[0].chunk.file)
        if claim is None:
            return {"status": "insufficient_evidence", "answer": "", "claims": []}
        return {"status": "answer", "answer": "1889", "claims": [claim], "raw": "{}"}
    return gen


GOOD_WIKI = {"statement": "The tower was completed in 1889", "quote": "The tower was constructed from 1887 to 1889", "url": EIFFEL_URL}
GOOD_BRAVE = {"statement": "Completed in 1889", "quote": "The tower was completed in 1889.", "url": BRAVE_URL}


def test_local_answer_is_labelled_and_web_not_called(net):
    calls, _ = net
    r = guard_with_local(True).ask_with_web(Q)
    assert r["source"] == "files" and r["text"].startswith(FILES_LABEL) and not calls


def test_wikipedia_answer_is_labelled_with_links(net, monkeypatch):
    monkeypatch.setattr(generator, "generate", fake_generate({EIFFEL_URL: GOOD_WIKI}))
    r = guard_with_local(False).ask_with_web(Q)
    assert r["answered"] and r["source"] == "wikipedia"
    assert r["text"].startswith(web.WEB_LABEL) and f"- {EIFFEL_URL}" in r["text"]


def test_unverified_wikipedia_falls_through_to_brave(net, monkeypatch):
    monkeypatch.setenv("BRAVE_API_KEY", "k")
    fabricated = {**GOOD_WIKI, "quote": "It was completed in 1889"}  # not in the article
    monkeypatch.setattr(generator, "generate", fake_generate({EIFFEL_URL: fabricated, BRAVE_URL: GOOD_BRAVE}))
    r = guard_with_local(False).ask_with_web(Q)
    assert r["source"] == "brave" and r["answered"] and BRAVE_URL in r["text"]
    assert [t["source"] for t in r["tried"]] == ["files", "wikipedia", "brave"]
    assert r["tried"][1]["claims"][0]["status"] == "NOT_FOUND"


def test_no_brave_without_key_and_decline_when_nothing_verifies(net, monkeypatch):
    calls, _ = net
    monkeypatch.setattr(generator, "generate", fake_generate({}))
    r = guard_with_local(False).ask_with_web(Q)
    assert not r["answered"] and r["text"] == WEB_DECLINE and r["source"] is None
    assert [t["source"] for t in r["tried"]] == ["files", "wikipedia"]
    assert not any(u.startswith(web.BRAVE_API) for u, _, _ in calls)


def test_one_unverified_claim_blocks_the_answer(net, monkeypatch):
    def gen(question, evidence, timeout=300, web=False):
        return {"status": "answer", "answer": "1889",
                "claims": [GOOD_WIKI, {**GOOD_WIKI, "quote": "finished in 1889"}]}
    monkeypatch.setattr(generator, "generate", gen)
    assert not guard_with_local(False).ask_with_web(Q)["answered"]


def test_unreachable_wikipedia_moves_on(net, monkeypatch):
    _, fail = net
    fail.add(web.WIKI_API)
    monkeypatch.setenv("BRAVE_API_KEY", "k")
    monkeypatch.setattr(generator, "generate", fake_generate({BRAVE_URL: GOOD_BRAVE}))
    r = guard_with_local(False).ask_with_web(Q)
    assert r["source"] == "brave" and "URLError" in r["tried"][1]["error"]


def test_web_prompt_asks_for_url():
    assert '"url"' in generator.WEB_SYSTEM and '"file"' not in generator.WEB_SYSTEM


def test_title_score_prefers_exact_topic():
    q = "What is the capital of Japan?"
    assert web.title_score("Japan", q) > web.title_score("Capital punishment in Japan", q) \
        > web.title_score("Capital in the Anthropocene", q)


def test_wikipedia_pages_sorted_by_title_match(net, monkeypatch):
    titles = ["Capital punishment in Japan", "Capital in the Anthropocene", "Japan"]
    monkeypatch.setattr(web, "_api", lambda p: {"query": {"search": [{"title": t} for t in titles]}}
                        if p.get("list") else {"query": {"pages": [{"extract": f"About {p['titles']}."}]}})
    urls = list(web.wikipedia_pages("What is the capital of Japan?"))
    assert urls[0].endswith("/Japan") and urls[1].endswith("/Capital_punishment_in_Japan")


def test_lead_always_included_and_at_most_two_chunks_per_article():
    q = "What is the capital of Japan?"
    off_topic = "capital Japan " * 40  # every chunk of it scores high on BM25
    pages = {"https://w/Japan": "Japan is an island country. Tokyo is the country's capital.\n\n== History ==\n"
                                + "ancient " * 600,
             "https://w/Capital_punishment_in_Japan": "Capital punishment is legal.\n\n== Methods ==\n" + off_topic * 20}
    ev = web.select(q, pages, leads=True)
    files = [e.chunk.file for e in ev]
    assert "Tokyo is the country's capital." in ev[0].chunk.text and ev[0].chunk.chunk_id.endswith("#lead")
    assert files.count("https://w/Capital_punishment_in_Japan") <= 2 and files[0] == "https://w/Japan"
    assert [e.evidence_id for e in ev] == [f"E{i + 1}" for i in range(len(ev))]
    # a quote from the lead passage still verifies against the full page text
    claim = {"statement": "Tokyo is the capital of Japan", "quote": "Tokyo is the country's capital.",
             "url": "https://w/Japan"}
    assert web.verify(claim, pages, q)[0] == "VERIFIED"


def test_without_leads_the_cap_still_applies():
    pages = {"a": "capital Japan " * 1000, "b": "capital of Japan is Tokyo"}
    files = [e.chunk.file for e in web.select("capital of Japan", pages)]
    assert files.count("a") == 2 and "b" in files
