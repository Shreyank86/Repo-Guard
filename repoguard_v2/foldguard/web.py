"""Web sources for FolderGuard: Wikipedia (MediaWiki API), then Brave Search if BRAVE_API_KEY
is set. Fetched text is chunked, ranked with RepoGuard's BM25, given to the same generator, and
a claim is accepted only if its quote is verbatim (whitespace-normalised) in the text fetched
from the URL it names and passes the folder verifier's relevance check."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path

from repoguard_v2.retrieval.bm25 import BM25
from repoguard_v2.types import Chunk, Evidence

from foldguard import generator
from foldguard.verifier import content_words, is_relevant, normalise_ws, quote_in_text

USER_AGENT = "FolderGuard/0.1 (https://github.com/Shreyank86/Repo-Guard)"
TIMEOUT = 10
TOP_PAGES = 3
TOP_K = 5
CHUNK_WORDS, CHUNK_OVERLAP = 150, 30
MAX_PER_PAGE = 2  # chunks per article, lead included
LEAD_WORDS = 300
MAX_BYTES = 2_000_000
WIKI_API = "https://en.wikipedia.org/w/api.php"
BRAVE_API = "https://api.search.brave.com/res/v1/web/search"
WEB_LABEL = "From the web (sourced, not guaranteed true)"
FETCH_ERRORS = (OSError, ValueError, KeyError, http.client.HTTPException)  # network, bad JSON/URL, odd payload


def cache_dir() -> Path:
    return Path(os.environ.get("FOLDGUARD_CACHE", Path.home() / ".cache" / "foldguard" / "web"))


def http_get(url: str, headers: dict | None = None) -> bytes:
    """GET with a User-Agent, 10 s timeout and an on-disk cache keyed by URL.
    shortcut: cache entries never expire; delete FOLDGUARD_CACHE to refresh pages."""
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):  # urllib would also open file:// URLs
        raise ValueError(f"not an http(s) URL: {url!r}")
    path = cache_dir() / hashlib.sha256(url.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        data = resp.read(MAX_BYTES)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _api(params: dict) -> dict:
    return json.loads(http_get(f"{WIKI_API}?{urllib.parse.urlencode({**params, 'format': 'json', 'formatversion': 2})}"))


def title_score(title: str, question: str) -> float:
    """Share of the title's content words that are in the question: "Japan" scores 1.0 for
    "What is the capital of Japan?", "Capital punishment in Japan" 2/3."""
    t = content_words(title)
    return len(t & content_words(question)) / len(t) if t else 0.0


def wikipedia_pages(question: str) -> dict[str, str]:
    """{article URL: plain-text extract} for the top 3 search hits, best title match first."""
    hits = _api({"action": "query", "list": "search", "srsearch": question, "srlimit": TOP_PAGES})
    hits = hits.get("query", {}).get("search", [])[:TOP_PAGES]
    pages = {}
    for hit in sorted(hits, key=lambda h: -title_score(h["title"], question)):  # stable: ties keep search order
        title = hit["title"]
        # full-page extracts come one title per request
        data = _api({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title})
        for page in data.get("query", {}).get("pages", []):
            if page.get("extract"):
                pages[f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"] = page["extract"]
    return pages


class _TextOnly(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style", "noscript", "template")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "template") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def strip_html(html: str) -> str:
    p = _TextOnly()
    p.feed(html)
    return normalise_ws(" ".join(p.parts))


def brave_pages(question: str, key: str) -> dict[str, str]:
    """{result URL: page text} for the top 3 Brave results; pages that fail to load are skipped."""
    data = json.loads(http_get(f"{BRAVE_API}?{urllib.parse.urlencode({'q': question, 'count': TOP_PAGES})}",
                               {"Accept": "application/json", "X-Subscription-Token": key}))
    pages = {}
    for r in data.get("web", {}).get("results", [])[:TOP_PAGES]:
        try:
            pages[r["url"]] = strip_html(http_get(r["url"]).decode("utf-8", errors="replace"))
        except FETCH_ERRORS:
            continue
    return pages


def sources() -> list[tuple[str, Callable[[str], dict[str, str]]]]:
    """Web sources in the order they are tried."""
    out = [("wikipedia", wikipedia_pages)]
    key = os.environ.get("BRAVE_API_KEY")
    if key:
        out.append(("brave", lambda q: brave_pages(q, key)))
    return out


def chunk_pages(pages: dict[str, str]) -> list[Chunk]:
    chunks = []
    for url, text in pages.items():
        words = text.split()
        for i in range(0, max(len(words) - CHUNK_OVERLAP, 1), CHUNK_WORDS - CHUNK_OVERLAP):
            chunks.append(Chunk(f"{url}#w{i}", "web", url, i, i + CHUNK_WORDS, "text", "text",
                                " ".join(words[i:i + CHUNK_WORDS])))
    return chunks


def rank(question: str, chunks: list[Chunk], k: int = TOP_K) -> list[Evidence]:
    if not chunks:
        return []
    scores = BM25([c.text for c in chunks]).scores(question)
    order = [i for i in scores.argsort()[::-1][:k] if scores[i] > 0]
    return [Evidence(f"E{n + 1}", chunks[i], float(scores[i])) for n, i in enumerate(order)]


def verify(claim: dict, pages: dict[str, str], question: str, answer: str = "") -> tuple[str, str]:
    quote, url = claim.get("quote"), claim.get("url")
    if not isinstance(quote, str) or not isinstance(url, str):
        return "MALFORMED", "claim needs a string quote and url"
    if url not in pages:
        return "NOT_FOUND", f"{url!r} was not fetched"
    if not quote_in_text(quote, pages[url]):
        return "NOT_FOUND", f"quote not found in {url}"
    statement = claim.get("statement") if isinstance(claim.get("statement"), str) else answer
    ok, why = is_relevant(quote, question, statement)
    return ("VERIFIED", f"quote found in {url}") if ok else ("UNSUPPORTED", why)


def lead(text: str) -> str:
    """Opening section of a plain-text Wikipedia extract: everything before the first '== Heading =='."""
    return text.split("\n==", 1)[0]


def select(question: str, pages: dict[str, str], leads: bool = False) -> list[Evidence]:
    """Up to TOP_K passages, at most MAX_PER_PAGE per page. leads=True (Wikipedia): each article's
    lead (first LEAD_WORDS words) is always included, and passages keep the pages' order."""
    picked: list[Evidence] = []
    body = pages
    if leads:
        picked = [Evidence("", Chunk(f"{u}#lead", "web", u, 0, LEAD_WORDS, "text", "text",
                                     " ".join(lead(t).split()[:LEAD_WORDS])), 0.0) for u, t in pages.items()]
        body = {u: t[len(lead(t)):] for u, t in pages.items()}
    per_page = Counter(e.chunk.file for e in picked)
    for e in rank(question, chunk_pages(body), k=10**6):
        if len(picked) >= TOP_K:
            break
        if per_page[e.chunk.file] < MAX_PER_PAGE:
            picked.append(e)
            per_page[e.chunk.file] += 1
    if leads:
        order = list(pages)
        picked.sort(key=lambda e: order.index(e.chunk.file))  # stable: lead first within its article
    return [Evidence(f"E{n + 1}", e.chunk, e.score) for n, e in enumerate(picked)]


def ask_source(question: str, pages: dict[str, str], leads: bool = False) -> dict:
    """Same result shape as FolderGuard.ask, over already-fetched pages."""
    evidence = select(question, pages, leads)
    if not evidence:
        return {"answered": False, "answer": "", "claims": [], "raw": ""}
    out = generator.generate(question, evidence, web=True)
    answer = str(out.get("answer", ""))
    checked = []
    for c in out.get("claims") if isinstance(out.get("claims"), list) else []:
        status, reason = verify(c, pages, question, answer) if isinstance(c, dict) else ("MALFORMED", "not an object")
        get = c.get if isinstance(c, dict) else (lambda _k: None)
        checked.append({"quote": get("quote"), "url": get("url"), "statement": get("statement"),
                        "status": status, "verified": status == "VERIFIED", "reason": reason})
    answered = (out.get("status") == "answer" and bool(checked) and all(c["verified"] for c in checked)
                and bool(answer.strip()))
    return {"answered": answered, "answer": answer, "claims": checked, "raw": out.get("raw", "")}


def format_web_answer(answer: str, claims: list[dict]) -> str:
    lines = [WEB_LABEL, "", answer.strip(), "", "Sources:"]
    lines += [f'- {c["url"]}: "{normalise_ws(c["quote"])}"' for c in claims]
    links = list(dict.fromkeys(c["url"] for c in claims))
    return "\n".join(lines + ["", "Links:"] + [f"- {u}" for u in links])
