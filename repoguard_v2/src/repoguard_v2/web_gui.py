"""Unified FastAPI router for the RepoGuard GUI (SQLite + plug-and-play ModelHost + SSE)."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from repoguard_v2.bugfix.live_runner import LiveBugFixRunner
from repoguard_v2.chat.router import is_new_request, route_message
from repoguard_v2.config import PROJECT_ROOT, load_config
from repoguard_v2.llm.host import (
    EVAL_MAX_NEW_TOKENS,
    FailoverModelHost,
    ModelHost,
    RemoteColabHost,
    SimulatedHost,
    create_host_from_env,
)
from repoguard_v2.retrieval.hybrid import HybridRetriever
from repoguard_v2.storage.db import RepoGuardDB
from repoguard_v2.storage.projects import ProjectStore, ProjectUploadError


class ChatCreateRequest(BaseModel):
    title: str = Field(default="New chat", max_length=120)
    project_id: str | None = None


class ChatUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    project_id: str | None = "__UNSET__"


class PermissionRequest(BaseModel):
    permission: Literal["ask", "allow", "deny"]


class DeleteFilesRequest(BaseModel):
    paths: list[str] = Field(min_length=1, max_length=3000)


class SettingsUpdateRequest(BaseModel):
    profile_name: str | None = Field(default=None, max_length=60)
    profile_initials: str | None = Field(default=None, max_length=4)
    profile_email: str | None = Field(default=None, max_length=120)
    profile_role: str | None = Field(default=None, max_length=80)
    profile_org: str | None = Field(default=None, max_length=80)
    profile_bio: str | None = Field(default=None, max_length=300)
    theme: Literal["light", "dark", "system"] | None = None
    default_strictness: Literal["quick", "balanced", "strict"] | None = None
    remote_url: str | None = Field(default=None, max_length=500)
    remote_token: str | None = Field(default=None, max_length=300)
    auto_fallback_local: bool | None = None


class MessageRequest(BaseModel):
    content: str = Field(default="", max_length=16000)
    strictness: Literal["quick", "balanced", "strict"] | None = None
    # Investigation continuation fields
    confirmed_symbol: str | None = Field(default=None, max_length=300)
    reject_suggestion: bool = False
    permission_response: Literal["allow", "deny"] | None = None
    # Edit / retry support
    edit_from_message_id: str | None = None
    retry_from_message_id: str | None = None


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


class GuiRuntime:
    """Owns DB, ProjectStore, ModelHost, LiveBugFixRunner, and active cancellation flags."""

    def __init__(self, data_dir: Path | None = None, host: ModelHost | None = None) -> None:
        self.data_dir = data_dir or Path(os.getenv("RG_DATA", PROJECT_ROOT / "outputs" / "gui"))
        self.cfg = load_config()
        self.db = RepoGuardDB(self.data_dir / "repoguard.db")
        self.projects = ProjectStore(self.data_dir, self.db, self.cfg)
        self.runner = LiveBugFixRunner(PROJECT_ROOT / "outputs" / "demo", retrieval_cfg=self.cfg)
        self._stop_lock = threading.Lock()
        self._stops: dict[str, threading.Event] = {}

        if host is not None:
            self.host: ModelHost = host
        else:
            saved = self.db.get_settings()
            remote_url = os.getenv("RG_REMOTE_URL") or str(saved.get("remote_url") or "")
            remote_token = os.getenv("RG_REMOTE_TOKEN") or str(saved.get("remote_token") or "")
            auto_fb = bool(saved.get("auto_fallback_local", True))
            if os.getenv("RG_GENERATOR", "").strip().lower() == "remote" or (
                not os.getenv("RG_GENERATOR") and remote_url.strip()
            ):
                self.host = FailoverModelHost(remote_url, remote_token, auto_fallback_local=auto_fb)
            else:
                self.host = create_host_from_env()

        if self.host.backend == "qwen":
            threading.Thread(target=self.host.load, daemon=True).start()

    def apply_remote_settings(self, remote_url: str, remote_token: str, auto_fallback_local: bool = True) -> None:
        url = remote_url.strip()
        tok = remote_token.strip()
        if url:
            if isinstance(self.host, FailoverModelHost):
                self.host.configure(url, tok, auto_fallback_local=auto_fallback_local)
            else:
                self.host = FailoverModelHost(url, tok, auto_fallback_local=auto_fallback_local)
                self.host.load()
        else:
            if not isinstance(self.host, SimulatedHost):
                self.host = SimulatedHost()

    def register_stop(self, chat_id: str) -> threading.Event:
        ev = threading.Event()
        with self._stop_lock:
            self._stops[chat_id] = ev
        return ev

    def request_stop(self, chat_id: str) -> bool:
        with self._stop_lock:
            ev = self._stops.get(chat_id)
            if ev is not None:
                ev.set()
                return True
            return False

    def clear_stop(self, chat_id: str) -> None:
        with self._stop_lock:
            self._stops.pop(chat_id, None)


def build_gui_router(runtime: GuiRuntime | None = None) -> APIRouter:
    rt = runtime or GuiRuntime()
    router = APIRouter(prefix="/api/gui", tags=["repoguard-gui"])

    @router.get("/health")
    def health():
        mstatus = rt.host.status()
        db_ok = True
        try:
            rt.db.get_settings()
        except Exception:
            db_ok = False
        live_llm = mstatus.state == "ready" and not mstatus.is_simulated
        all_ready = db_ok and rt.runner.dqn_loaded and live_llm
        model_mode = (
            "simulated"
            if mstatus.is_simulated
            else ("online" if mstatus.backend == "remote" else "offline")
        )
        return {
            "status": "ok" if all_ready else "degraded",
            "ready": all_ready,
            "live_llm": live_llm,
            "model_mode": model_mode,
            "checks": {
                "api": True,
                "database": db_ok,
                "controller": rt.runner.dqn_loaded,
                "model": live_llm,
            },
            "model": mstatus.to_json(),
            "dqn_loaded": rt.runner.dqn_loaded,
        }

    # ---------------- Settings & Data ----------------
    @router.get("/settings")
    def get_settings():
        s = rt.db.get_settings()
        return {
            **s,
            "remote_token": "***" if s.get("remote_token") else "",
            "has_remote_token": bool(s.get("remote_token")),
            "model": rt.host.status().to_json(),
        }

    @router.put("/settings")
    def update_settings(body: SettingsUpdateRequest):
        updates = {k: v for k, v in body.model_dump().items() if v is not None}
        if updates.get("remote_token") == "***":
            updates.pop("remote_token")
        saved = rt.db.update_settings(updates)
        if "remote_url" in updates or "remote_token" in updates or "auto_fallback_local" in updates:
            rt.apply_remote_settings(
                str(saved.get("remote_url", "")),
                str(saved.get("remote_token", "")),
                bool(saved.get("auto_fallback_local", True)),
            )
        return {
            **saved,
            "remote_token": "***" if saved.get("remote_token") else "",
            "has_remote_token": bool(saved.get("remote_token")),
            "model": rt.host.status().to_json(),
        }

    @router.post("/model/reconnect")
    def reconnect_model():
        if isinstance(rt.host, (RemoteColabHost, FailoverModelHost)):
            rt.host.load()
        return {"model": rt.host.status().to_json()}

    @router.get("/export")
    def export_data():
        return rt.db.export_all()

    @router.delete("/data")
    def delete_all_data():
        for p in rt.db.list_projects():
            rt.projects.delete_project(p["id"])
        rt.db.clear_all_data()
        rt.apply_remote_settings("", "")
        return {"status": "cleared"}

    # ---------------- Projects ----------------
    @router.get("/projects")
    def list_projects():
        return {"projects": rt.db.list_projects()}

    @router.post("/projects", status_code=201)
    async def upload_project(
        request: Request,
        name: str | None = Form(default=None),
        archive: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
        paths: list[str] = Form(default=[]),
    ):
        try:
            if archive is not None:
                data = await archive.read()
                pname = name or archive.filename or "project"
                return rt.projects.import_zip(data, pname)
            if files:
                pairs: list[tuple[str, bytes]] = []
                for i, uf in enumerate(files):
                    rel = paths[i] if i < len(paths) else (uf.filename or f"file_{i}.py")
                    pairs.append((rel, await uf.read()))
                pname = name or (paths[0].split("/")[0] if paths else "project")
                return rt.projects.import_files(pairs, pname)
            # Raw body ZIP upload fallback
            raw = await request.body()
            if raw:
                return rt.projects.import_zip(raw, request.query_params.get("name", "project"))
            raise HTTPException(422, "Upload a ZIP archive or project folder.")
        except ProjectUploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @router.post("/projects/{project_id}/reupload")
    async def reupload_project(
        project_id: str,
        name: str | None = Form(default=None),
        archive: UploadFile | None = File(default=None),
        files: list[UploadFile] = File(default=[]),
        paths: list[str] = Form(default=[]),
    ):
        existing = rt.db.get_project(project_id)
        if not existing:
            raise HTTPException(404, "Project not found.")
        try:
            if archive is not None:
                return rt.projects.import_zip(await archive.read(), name or existing["name"], project_id=project_id)
            if files:
                pairs = [
                    (paths[i] if i < len(paths) else (uf.filename or f"file_{i}.py"), await uf.read())
                    for i, uf in enumerate(files)
                ]
                return rt.projects.import_files(pairs, name or existing["name"], project_id=project_id)
            raise HTTPException(422, "Provide a ZIP archive or folder files.")
        except ProjectUploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @router.get("/projects/{project_id}/files")
    def project_files(project_id: str):
        if not rt.db.get_project(project_id):
            raise HTTPException(404, "Project not found.")
        return {"files": rt.projects.list_files(project_id)}

    @router.get("/projects/{project_id}/file")
    def project_file(project_id: str, path: str):
        if not rt.db.get_project(project_id):
            raise HTTPException(404, "Project not found.")
        try:
            return {"path": path, "text": rt.projects.read_file(project_id, path)}
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc

    @router.get("/projects/{project_id}/unwanted")
    def project_unwanted_files(project_id: str):
        if not rt.db.get_project(project_id):
            raise HTTPException(404, "Project not found.")
        try:
            return {"files": rt.projects.find_unwanted_files(project_id)}
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.delete("/projects/{project_id}/file")
    def delete_project_file(project_id: str, path: str):
        if not rt.db.get_project(project_id):
            raise HTTPException(404, "Project not found.")
        try:
            return rt.projects.delete_files(project_id, [path])
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ProjectUploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @router.post("/projects/{project_id}/files/delete")
    def delete_project_files(project_id: str, body: DeleteFilesRequest):
        if not rt.db.get_project(project_id):
            raise HTTPException(404, "Project not found.")
        try:
            return rt.projects.delete_files(project_id, body.paths)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ProjectUploadError as exc:
            raise HTTPException(exc.status_code, str(exc)) from exc

    @router.put("/projects/{project_id}/permission")
    def set_permission(project_id: str, body: PermissionRequest):
        updated = rt.db.set_project_permission(project_id, body.permission)
        if not updated:
            raise HTTPException(404, "Project not found.")
        return updated

    @router.delete("/projects/{project_id}")
    def delete_project(project_id: str):
        if not rt.projects.delete_project(project_id):
            raise HTTPException(404, "Project not found.")
        return {"deleted": True}

    # ---------------- Chats ----------------
    @router.get("/chats")
    def list_chats(q: str = ""):
        return {"chats": rt.db.list_chats(q)}

    @router.post("/chats", status_code=201)
    def create_chat(body: ChatCreateRequest):
        if body.project_id and not rt.db.get_project(body.project_id):
            raise HTTPException(404, "Attached project not found.")
        return rt.db.create_chat(body.title, body.project_id)

    @router.get("/chats/{chat_id}")
    def get_chat(chat_id: str):
        chat = rt.db.get_chat_summary(chat_id)
        if not chat:
            raise HTTPException(404, "Chat not found.")
        inv = rt.db.get_investigation(chat_id)
        return {
            "chat": chat,
            "messages": rt.db.list_messages(chat_id),
            "investigation": {
                "awaiting_kind": inv["awaiting_kind"],
                "candidates": inv["state"].get("suggest_candidates", []),
            } if inv and inv.get("awaiting_kind") else None,
        }

    @router.patch("/chats/{chat_id}")
    def update_chat(chat_id: str, body: ChatUpdateRequest):
        if body.project_id not in ("__UNSET__", None) and not rt.db.get_project(str(body.project_id)):
            raise HTTPException(404, "Project not found.")
        updated = rt.db.update_chat(chat_id, title=body.title, project_id=body.project_id)
        if not updated:
            raise HTTPException(404, "Chat not found.")
        return updated

    @router.delete("/chats/{chat_id}")
    def delete_chat(chat_id: str):
        rt.request_stop(chat_id)
        if not rt.db.delete_chat(chat_id):
            raise HTTPException(404, "Chat not found.")
        return {"deleted": True}

    @router.post("/chats/{chat_id}/stop")
    def stop_chat(chat_id: str):
        stopped = rt.request_stop(chat_id)
        return {"stopped": stopped}

    @router.get("/messages/{message_id}/patch")
    def download_patch(message_id: str):
        res = rt.db.get_patched_file(message_id)
        if not res:
            raise HTTPException(404, "No patched file available for this message.")
        path, code = res
        filename = Path(path).name
        return PlainTextResponse(
            code,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @router.get("/analytics")
    def analytics():
        return rt.db.get_analytics()

    # ---------------- Message Streaming (SSE) ----------------
    @router.post("/chats/{chat_id}/messages")
    def send_message(chat_id: str, body: MessageRequest):
        chat = rt.db.get_chat_summary(chat_id)
        if not chat:
            raise HTTPException(404, "Chat not found.")

        settings = rt.db.get_settings()
        strictness = body.strictness or str(settings.get("default_strictness", "balanced"))

        # Handle edit-and-resend / retry truncation cleanly
        user_text = body.content.strip()
        if body.edit_from_message_id:
            rt.db.truncate_from_message(chat_id, body.edit_from_message_id)
        elif body.retry_from_message_id:
            msgs = rt.db.list_messages(chat_id)
            target_idx = next((i for i, m in enumerate(msgs) if m["id"] == body.retry_from_message_id), None)
            if target_idx is not None:
                prev_user = next((msgs[j]["content"] for j in range(target_idx - 1, -1, -1) if msgs[j]["role"] == "user"), "")
                user_text = user_text or prev_user
                rt.db.truncate_from_message(chat_id, body.retry_from_message_id)

        inv = rt.db.get_investigation(chat_id)
        project = rt.db.get_project(chat["project_id"]) if chat.get("project_id") else None

        # Record user message for normal turns or text replies (not pure button toggles unless label given)
        recorded_user = user_text
        if not recorded_user:
            if body.confirmed_symbol:
                recorded_user = f"Confirmed `{body.confirmed_symbol}`"
            elif body.reject_suggestion:
                recorded_user = "None of those suggestions match"
            elif body.permission_response == "allow":
                recorded_user = "Allow tests for this project"
            elif body.permission_response == "deny":
                recorded_user = "Skip tests (mark fixes Not verified)"
        if not recorded_user:
            raise HTTPException(422, "Message content cannot be empty.")

        if body.permission_response and project:
            project = rt.db.set_project_permission(project["id"], body.permission_response)

        user_msg = rt.db.add_message(chat_id=chat_id, role="user", content=recorded_user)
        rt.db.touch_chat(chat_id, maybe_title=recorded_user)

        stop_event = rt.register_stop(chat_id)
        q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

        def emit(ev: str, data: dict[str, Any]) -> None:
            q.put((ev, data))

        def worker() -> None:
            t0 = time.perf_counter()
            try:
                emit("user_message", user_msg)
                has_button_reply = bool(
                    body.confirmed_symbol or body.reject_suggestion or body.permission_response
                )
                active_inv = inv if (inv and inv.get("awaiting_kind")) else None
                if active_inv and not has_button_reply:
                    prev_report = str((active_inv.get("state") or {}).get("bug_report", ""))
                    if is_new_request(
                        recorded_user,
                        prev_bug_report=prev_report,
                        awaiting_kind=str(active_inv.get("awaiting_kind")),
                    ):
                        rt.db.clear_investigation(chat_id)
                        active_inv = None

                has_active_inv = bool(active_inv)
                route = route_message(
                    recorded_user,
                    has_project=bool(project),
                    has_active_investigation=has_active_inv,
                )

                # -------- Bugfix Route (NEVER streams raw tagged output!) --------
                if route == "bugfix" and project:
                    emit("status", {"label": "Investigating bug…", "route": "bugfix"})
                    idx = rt.projects.load_index(project["id"])
                    src_root = rt.projects.get_source_root(project["id"])
                    res = rt.runner.run(
                        bug_report=recorded_user,
                        project_root=src_root,
                        index=idx,
                        has_tests=project["has_tests"],
                        test_permission=project["test_permission"],
                        host=rt.host,
                        strictness=strictness,
                        history_context="",
                        saved_state=active_inv["state"] if has_active_inv else None,
                        user_reply=user_text,
                        confirmed_symbol=body.confirmed_symbol,
                        reject_suggestion=body.reject_suggestion,
                        permission_response=body.permission_response,
                        debug_dir=(rt.data_dir / "debug_prompts") if os.getenv("RG_DEBUG_PROMPTS") == "1" else None,
                        stop_event=stop_event,
                        emit=emit,
                    )
                    latency_ms = int((time.perf_counter() - t0) * 1000)

                    if res.get("status") == "waiting_user" and res.get("state"):
                        rt.db.save_investigation(
                            chat_id=chat_id,
                            project_id=project["id"],
                            state=res["state"],
                            awaiting_kind=res["prompt"]["kind"],
                        )
                    else:
                        rt.db.clear_investigation(chat_id)

                    saved_msg = rt.db.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content=res.get("content", ""),
                        route="bugfix",
                        status=res.get("status"),
                        outcome_badge=res.get("outcome_badge"),
                        warning_text=res.get("warning_text"),
                        diff_text=res.get("diff_text"),
                        patched_file_path=res.get("patched_file_path"),
                        patched_file_code=res.get("patched_file_code"),
                        model_id=rt.host.model_id,
                        trimmed_notice=res.get("trimmed_notice"),
                        error_text=res.get("error_text"),
                        latency_ms=latency_ms,
                        tokens_in=int(res.get("tokens_in", 0)),
                        tokens_out=int(res.get("tokens_out", 0)),
                        steps=res.get("steps", []),
                    )
                    if res.get("prompt"):
                        emit("prompt", {**res["prompt"], "message_id": saved_msg["id"]})
                    emit("result", saved_msg)
                    if res.get("status") == "stopped":
                        emit("stopped", {"message_id": saved_msg["id"]})
                    return

                # -------- Explain / General Chat Route (streams tokens!) --------
                rt.db.clear_investigation(chat_id)
                steps: list[dict[str, Any]] = []
                context_block = ""
                if route == "explain" and project:
                    emit("status", {"label": "Searching your project…", "route": "explain"})
                    idx = rt.projects.load_index(project["id"])
                    retr = HybridRetriever(idx, rt.cfg)
                    ev = retr.search(recorded_user, k=4)
                    steps.append({
                        "step": 1,
                        "action": "SEARCH",
                        "title": "Searched project code",
                        "detail": f"Retrieved {len(ev)} relevant snippet(s).",
                        "timestamp": time.time(),
                    })
                    emit("step", steps[-1])
                    context_block = "\n\n".join(
                        f"File: {e.chunk.file} (lines {e.chunk.start_line}-{e.chunk.end_line})\n```python\n{e.chunk.text}\n```"
                        for e in ev
                    )

                sys_prompt = (
                    "You are RepoGuard, a concise, helpful Python code assistant. "
                    "Answer in clear conversational Markdown with code blocks where helpful. "
                    "Keep answers focused and concise (under ~280 words unless asked for more) so they complete cleanly."
                )
                history_msgs = rt.db.list_messages(chat_id)
                prompt_msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
                for m in history_msgs[-7:-1]:
                    prompt_msgs.append({"role": m["role"], "content": m["content"][:1200]})
                final_user = recorded_user
                if context_block:
                    final_user = f"Question: {recorded_user}\n\nProject context:\n{context_block}"
                prompt_msgs.append({"role": "user", "content": final_user})

                emit("status", {"label": "Writing reply…", "route": route})
                buf: list[str] = []
                pt = ct = 0
                trimmed_notice = ""
                err_txt = ""
                stopped = False
                for chunk in rt.host.stream_generate(
                    prompt_msgs, stop_event=stop_event, mode=route
                ):
                    if chunk.stopped:
                        stopped = True
                        pt, ct = chunk.prompt_tokens, chunk.completion_tokens
                        trimmed_notice = chunk.trimmed_notice
                        break
                    if chunk.error:
                        err_txt = chunk.error
                        break
                    if chunk.text:
                        buf.append(chunk.text)
                        emit("token", {"text": chunk.text})
                    if chunk.done:
                        pt, ct = chunk.prompt_tokens, chunk.completion_tokens
                        if chunk.trimmed and chunk.trimmed_notice:
                            trimmed_notice = chunk.trimmed_notice
                            emit("notice", {"text": trimmed_notice})

                latency_ms = int((time.perf_counter() - t0) * 1000)
                content = "".join(buf).strip() or (err_txt or ("Generation stopped." if stopped else ""))
                saved_msg = rt.db.add_message(
                    chat_id=chat_id,
                    role="assistant",
                    content=content,
                    route=route,
                    status="error" if err_txt else ("stopped" if stopped else "answered"),
                    model_id=rt.host.model_id,
                    trimmed_notice=trimmed_notice,
                    error_text=err_txt,
                    latency_ms=latency_ms,
                    tokens_in=pt,
                    tokens_out=ct,
                    steps=steps,
                )
                emit("result", saved_msg)
                if stopped:
                    emit("stopped", {"message_id": saved_msg["id"]})
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc) or type(exc).__name__
                saved_err = rt.db.add_message(
                    chat_id=chat_id,
                    role="assistant",
                    content=f"Something went wrong while processing this request: {err_msg}",
                    route="error",
                    status="error",
                    model_id=rt.host.model_id,
                    error_text=err_msg,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
                emit("result", saved_err)
                emit("error", {"message": err_msg})
            finally:
                rt.clear_stop(chat_id)
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def stream():
            while True:
                item = q.get()
                if item is None:
                    yield _sse("done", {})
                    break
                ev, data = item
                yield _sse(ev, data)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
