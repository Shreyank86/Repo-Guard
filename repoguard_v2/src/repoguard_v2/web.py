"""Local single-browser research workspace. Run under Uvicorn on loopback."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import tempfile
import time
import zipfile
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from threading import Lock
from typing import Literal
from urllib.parse import quote
from uuid import UUID, uuid4

import httpx
import torch
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from repoguard_v2.bugfix.api import build_v3_router
from repoguard_v2.web_gui import build_gui_router
from repoguard_v2.config import PROJECT_ROOT, load_config
from repoguard_v2.controller.baselines import make_rule_based
from repoguard_v2.controller.dqn import DQNAgent
from repoguard_v2.controller.env import RepoGuardEnv, run_episode
from repoguard_v2.controller.justify import build_comparison_and_justification
from repoguard_v2.controller.outcomes import build_outcome_table
from repoguard_v2.indexing.index_store import RepoIndex, build_index
from repoguard_v2.llm.backends import make_generator
from repoguard_v2.replay import replay_router
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.types import Question

app = FastAPI(title="RepoGuard research workspace")
LIMIT = 4 * 1024 * 1024
data = Path(os.getenv("RG_DATA", PROJECT_ROOT / "outputs/workspace"))
checkpoint = Path(os.getenv("RG_CHECKPOINT", PROJECT_ROOT / "outputs/demo/dqn.pt"))
cfg = load_config(
    overrides={
        "llm.backend": os.getenv("RG_GENERATOR", "simulated"),
        "llm.revision": os.getenv("RG_MODEL_REVISION", "main"),
    }
)

app.include_router(replay_router(checkpoint))
app.include_router(build_v3_router())
app.include_router(build_gui_router())
model_lock = Lock()
cognito = bool(os.getenv("RG_COGNITO_ISSUER"))
if cognito:
    from repoguard_v2.accounts import configure_accounts

    configure_accounts(app)


@lru_cache(maxsize=1)
def generator():
    return make_generator(cfg)


def _web_verify(question: str) -> dict[str, str] | None:
    """Fetch a concise Wikipedia summary for out-of-repository general questions."""
    if os.getenv("RG_WEB_LOOKUP", "1" if cfg["llm"]["backend"] == "ollama" else "0") != "1":
        return None
    headers = {"User-Agent": "RepoGuard/2.0 (local-research-workspace)"}
    try:
        search = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": question, "format": "json", "srlimit": 1},
            headers=headers,
            timeout=4.0,
        )
        search.raise_for_status()
        hits = search.json().get("query", {}).get("search", [])
        if not hits:
            return None
        title = hits[0]["title"]
        summary = httpx.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}",
            headers=headers,
            timeout=4.0,
        )
        summary.raise_for_status()
        data = summary.json()
        extract = (data.get("extract") or "").strip()
        if not extract:
            return None
        url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
        return {"title": title, "summary": extract, "url": url}
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def owner(request: Request):
    token = request.cookies.get("rg_workspace", "")
    if cognito:
        sub = request.session.get("sub")
        if not sub:
            raise HTTPException(401, "Sign in first.")
        token = hashlib.sha256(("cognito:" + sub).encode()).hexdigest()
    if not re.fullmatch("[0-9a-f]{64}", token):
        raise HTTPException(401, "Open the workspace first.")
    if request.method != "GET" and request.headers.get("x-repoguard") != "workspace":
        raise HTTPException(403, "Workspace header required.")
    folder = (data / hashlib.sha256(token.encode()).hexdigest()).resolve()
    if os.name == "nt" and folder.drive and not str(folder).startswith("\\\\"):
        return Path("\\\\?\\" + str(folder))
    return folder


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "generator": cfg["llm"]["backend"],
        "dqn_available": checkpoint.is_file(),
        "cognito": cognito,
    }


@app.post("/api/session")
def session(request: Request, response: Response):
    if request.headers.get("x-repoguard") != "workspace":
        raise HTTPException(403, "Workspace header required.")
    if cognito:
        owner(request)
        return health()
    if not re.fullmatch("[0-9a-f]{64}", request.cookies.get("rg_workspace", "")):
        response.set_cookie(
            "rg_workspace",
            secrets.token_hex(32),
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
            max_age=30 * 86400,
        )
    return health()


def repository(root: Path, rid: UUID):
    path = root / str(rid)
    if not path.is_dir():
        raise HTTPException(404, "Repository unavailable.")
    return path


def manifest(path):
    return json.loads((path / "repository.json").read_text(encoding="utf8"))


@app.get("/api/repositories")
def repositories(root: Path = Depends(owner)):
    return [
        manifest(p.parent)
        for p in sorted(root.glob("*/repository.json"))
        if not p.parent.name.startswith(".")
    ]


def import_archive(root, body, name):
    root.mkdir(parents=True, exist_ok=True)
    rid = str(uuid4())
    stage = Path(tempfile.mkdtemp(prefix=".upload-", dir=root))
    try:
        source = stage / "source"
        source.mkdir()
        total = 0
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            if len(archive.infolist()) > 3000:
                raise HTTPException(413, "Too many entries.")
            for entry in archive.infolist():
                parts = entry.filename.rstrip("/").split("/")
                if any(
                    p in ("", "..")
                    or p.endswith((" ", "."))
                    or PureWindowsPath(p).is_reserved()
                    or re.search(r'[\\:<>"|?*\x00-\x1f]', p)
                    for p in parts
                ):
                    raise HTTPException(422, "Invalid archive path.")
                if entry.is_dir() or any(
                    p.startswith(".") or p in {"node_modules", "vendor", "dist", "__pycache__"}
                    for p in parts
                ):
                    continue
                dest = source.joinpath(*parts)
                if dest.suffix.lower() not in {
                    ".py",
                    ".pyi",
                    ".md",
                    ".txt",
                    ".toml",
                    ".yaml",
                    ".yml",
                    ".json",
                }:
                    continue
                total += entry.file_size
                if total > 3 * 1024 * 1024 or entry.file_size > 256 * 1024:
                    raise HTTPException(413, "Source text exceeds preview limits.")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as fh:
                    fh.write(archive.read(entry))
        children = list(source.iterdir())
        base = (
            children[0]
            if len(children) == 1
            and children[0].is_dir()
            and not (children[0] / "__init__.py").exists()
            else source
        )
        idx = build_index(base, rid, cfg)
        if not idx.chunks:
            raise HTTPException(422, "The archive has no indexable source.")
        from repoguard_v2.retrieval.text import chunk_text_for_index, tokenize

        vocabulary = set()
        for chunk in idx.chunks:
            vocabulary.update(tokenize(chunk_text_for_index(chunk.header, chunk.text)))
            if len(idx.chunks) * len(vocabulary) > 2_000_000 or len(idx.chunks) > 1500:
                raise HTTPException(
                    413, "This repository exceeds the local dense retrieval budget."
                )
        idx.save(stage / "index")
        meta = {
            "id": rid,
            "name": name,
            "files": [f.path for f in idx.files],
            "stats": idx.stats(),
            "base": str(base.relative_to(stage)),
            "status": "ready",
        }
        (stage / "repository.json").write_text(json.dumps(meta), encoding="utf8")
        stage.rename(root / rid)
        return meta
    except (
        zipfile.BadZipFile,
        RuntimeError,
        FileExistsError,
        NotADirectoryError,
        IsADirectoryError,
    ) as exc:
        raise HTTPException(422, "Unreadable or conflicting ZIP entries.") from exc
    finally:
        if stage.exists():
            shutil.rmtree(stage)


@app.post("/api/repositories", status_code=201)
async def upload(request: Request, name: str, root: Path = Depends(owner)):
    if not name.lower().endswith(".zip") or len(name) > 255:
        raise HTTPException(422, "Choose a ZIP archive.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > LIMIT:
            raise HTTPException(413, "ZIP exceeds 4 MiB.")
        body.extend(chunk)
    return await run_in_threadpool(import_archive, root, body, name[:-4])


@app.get("/api/repositories/{rid}/files")
def source_file(rid: UUID, path: str, root: Path = Depends(owner)):
    folder = repository(root, rid)
    meta = manifest(folder)
    if path not in meta["files"]:
        raise HTTPException(404, "File unavailable.")
    return {
        "path": path,
        "text": (folder / meta["base"] / path).read_text(encoding="utf8", errors="replace"),
    }


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    policy: Literal["rule_based", "dqn"] = "rule_based"
    risk: float = Field(default=1, ge=0.25, le=4)


@app.post("/api/repositories/{rid}/query")
def ask(rid: UUID, body: Ask, root: Path = Depends(owner)):
    folder = repository(root, rid)
    idx = RepoIndex.load(folder / "index")
    if body.policy == "dqn" and not checkpoint.is_file():
        raise HTTPException(503, "Prepare the DQN checkpoint first.")
    if not body.question.strip():
        raise HTTPException(422, "Enter a question.")
    with model_lock:
        gen = generator()
        try:
            table = build_outcome_table(
                Question("web", str(rid), "demo", "demo", body.question, True),
                idx,
                HybridRetriever(idx, cfg),
                gen,
                cfg["retrieval"]["top_k"],
            )
        except (ImportError, RuntimeError, OSError) as exc:
            raise HTTPException(
                503, "Configured generator is unavailable. Check the server environment."
            ) from exc
        env = RepoGuardEnv([table], cfg)
        policy = make_rule_based(cfg)
        if body.policy == "dqn":
            agent = DQNAgent(env.obs_dim, env.n_actions, cfg)
            agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

            def policy(obs, mask, _env):
                return agent.act(obs, mask, greedy=True)

        rec = run_episode(env, policy, table, body.risk)
    policy_label = "Trained DQN" if body.policy == "dqn" else "Rule-based"
    comparison, justification = build_comparison_and_justification(
        table, rec, policy_label, body.risk
    )
    level = (
        table.levels[rec.answered_level]
        if rec.answered_level is not None and rec.actions[-1] != "ABSTAIN"
        else None
    )
    chunks = {c.chunk_id: c for c in idx.chunks}
    evidence = [chunks[k] for k in level.evidence_ids] if level else []
    web_check = (
        _web_verify(body.question)
        if level is None and table.question_feats.get("has_named_symbol", 0.0) < 1.0
        else None
    )
    reply = {
        "id": str(uuid4()),
        "created": time.time(),
        "question": body.question,
        "policy": body.policy,
        "risk": body.risk,
        "model": gen.model_id,
        "actions": rec.actions,
        "answer": level.answer if level else "I can’t answer this reliably from the repository.",
        "status": level.graded["status"] if level else "abstain",
        "verdicts": level.verdicts if level else [],
        "evidence": [
            {"path": c.file, "first": c.start_line, "last": c.end_line, "snippet": c.text}
            for c in evidence
        ],
        "comparison": comparison,
        "justification": justification,
        "web_check": web_check,
    }
    history = folder / "history"
    history.mkdir(exist_ok=True)
    pending = history / (reply["id"] + ".tmp")
    pending.write_text(json.dumps(reply), encoding="utf8")
    pending.replace(pending.with_suffix(".json"))
    return reply


@app.get("/api/repositories/{rid}/history")
def history(rid: UUID, root: Path = Depends(owner)):
    rows = [
        json.loads(p.read_text(encoding="utf8"))
        for p in (repository(root, rid) / "history").glob("*.json")
    ]
    return sorted(rows, key=lambda r: r["created"])


@app.get("/")
def home():
    return RedirectResponse("/app/")


dist = PROJECT_ROOT.parent / "frontend" / "dist"
if dist.is_dir():
    app.mount("/app", StaticFiles(directory=dist, html=True))
    app.mount("/assets", StaticFiles(directory=dist / "assets"))
