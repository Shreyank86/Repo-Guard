"""SQLite persistence layer (WAL mode) for RepoGuard GUI."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL,
    stats_json TEXT NOT NULL DEFAULT '{}',
    size_bytes INTEGER NOT NULL DEFAULT 0,
    file_count INTEGER NOT NULL DEFAULT 0,
    test_permission TEXT NOT NULL DEFAULT 'ask',
    has_tests INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    route TEXT,
    status TEXT,
    outcome_badge TEXT,
    warning_text TEXT,
    diff_text TEXT,
    patched_file_path TEXT,
    patched_file_code TEXT,
    model_id TEXT,
    trimmed_notice TEXT,
    error_text TEXT,
    latency_ms INTEGER,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS message_steps (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    step_order INTEGER NOT NULL,
    action TEXT NOT NULL,
    title TEXT NOT NULL,
    detail TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS investigations (
    id TEXT PRIMARY KEY,
    chat_id TEXT UNIQUE NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
    state_json TEXT NOT NULL,
    awaiting_kind TEXT,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, created_at);
CREATE INDEX IF NOT EXISTS idx_steps_msg ON message_steps(message_id, step_order);
CREATE INDEX IF NOT EXISTS idx_chats_updated ON chats(updated_at DESC);
"""

DEFAULT_SETTINGS: dict[str, Any] = {
    "profile_name": "Developer",
    "profile_initials": "DV",
    "profile_email": "",
    "profile_role": "Software Engineer",
    "profile_org": "",
    "profile_bio": "",
    "theme": "system",
    "default_strictness": "balanced",
    "remote_url": "",
    "remote_token": "",
    "auto_fallback_local": True,
}


class RepoGuardDB:
    """Thread-safe SQLite store backing projects, chats, messages, steps, investigations, and settings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------- Settings ----------------
    def get_settings(self) -> dict[str, Any]:
        out = dict(DEFAULT_SETTINGS)
        with self._lock:
            for row in self._conn.execute("SELECT key, value_json FROM settings"):
                try:
                    out[row["key"]] = json.loads(row["value_json"])
                except ValueError:
                    pass
        return out

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        allowed = set(DEFAULT_SETTINGS.keys())
        with self._lock:
            for k, v in updates.items():
                if k not in allowed:
                    continue
                self._conn.execute(
                    "INSERT INTO settings(key, value_json) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                    (k, json.dumps(v)),
                )
            self._conn.commit()
        return self.get_settings()

    # ---------------- Projects ----------------
    def upsert_project(
        self,
        *,
        project_id: str,
        name: str,
        root_path: str,
        stats: dict[str, Any],
        size_bytes: int,
        file_count: int,
        has_tests: bool,
        test_permission: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            existing = self._conn.execute("SELECT test_permission, created_at FROM projects WHERE id=?", (project_id,)).fetchone()
            perm = test_permission or (existing["test_permission"] if existing else "ask")
            created = existing["created_at"] if existing else now
            self._conn.execute(
                """INSERT INTO projects(id, name, root_path, stats_json, size_bytes, file_count,
                   test_permission, has_tests, created_at, updated_at)
                   VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                   name=excluded.name, root_path=excluded.root_path, stats_json=excluded.stats_json,
                   size_bytes=excluded.size_bytes, file_count=excluded.file_count,
                   test_permission=excluded.test_permission, has_tests=excluded.has_tests,
                   updated_at=excluded.updated_at""",
                (project_id, name, root_path, json.dumps(stats), size_bytes, file_count, perm, int(has_tests), created, now),
            )
            self._conn.commit()
        return self.get_project(project_id)  # type: ignore[return-value]

    def _row_project(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "root_path": row["root_path"],
            "stats": json.loads(row["stats_json"] or "{}"),
            "size_bytes": row["size_bytes"],
            "file_count": row["file_count"],
            "test_permission": row["test_permission"],
            "has_tests": bool(row["has_tests"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [self._row_project(r) for r in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM projects WHERE id=?", (project_id,)).fetchone()
        return self._row_project(row) if row else None

    def set_project_permission(self, project_id: str, permission: str) -> dict[str, Any] | None:
        if permission not in ("ask", "allow", "deny"):
            raise ValueError("permission must be ask, allow, or deny")
        with self._lock:
            self._conn.execute(
                "UPDATE projects SET test_permission=?, updated_at=? WHERE id=?",
                (permission, time.time(), project_id),
            )
            self._conn.commit()
        return self.get_project(project_id)

    def delete_project(self, project_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM projects WHERE id=?", (project_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ---------------- Chats ----------------
    def create_chat(self, title: str = "New chat", project_id: str | None = None) -> dict[str, Any]:
        cid = str(uuid4())
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO chats(id, project_id, title, created_at, updated_at) VALUES(?, ?, ?, ?, ?)",
                (cid, project_id, title.strip() or "New chat", now, now),
            )
            self._conn.commit()
        return self.get_chat_summary(cid)  # type: ignore[return-value]

    def _row_chat(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "project_name": row["project_name"] if "project_name" in row.keys() else None,
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_chats(self, query: str = "") -> list[dict[str, Any]]:
        q = query.strip().lower()
        sql = (
            "SELECT c.*, p.name AS project_name FROM chats c "
            "LEFT JOIN projects p ON p.id = c.project_id "
        )
        params: list[Any] = []
        if q:
            sql += (
                "WHERE lower(c.title) LIKE ? OR lower(COALESCE(p.name, '')) LIKE ? "
                "OR EXISTS (SELECT 1 FROM messages m WHERE m.chat_id = c.id AND lower(m.content) LIKE ?) "
            )
            like = f"%{q}%"
            params = [like, like, like]
        sql += "ORDER BY c.updated_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_chat(r) for r in rows]

    def get_chat_summary(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT c.*, p.name AS project_name FROM chats c "
                "LEFT JOIN projects p ON p.id = c.project_id WHERE c.id=?",
                (chat_id,),
            ).fetchone()
        return self._row_chat(row) if row else None

    def update_chat(self, chat_id: str, *, title: str | None = None, project_id: str | None = "__UNSET__") -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not row:
                return None
            new_title = title.strip() if title is not None and title.strip() else row["title"]
            new_pid = row["project_id"] if project_id == "__UNSET__" else project_id
            self._conn.execute(
                "UPDATE chats SET title=?, project_id=?, updated_at=? WHERE id=?",
                (new_title[:120], new_pid, time.time(), chat_id),
            )
            self._conn.commit()
        return self.get_chat_summary(chat_id)

    def delete_chat(self, chat_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM chats WHERE id=?", (chat_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def touch_chat(self, chat_id: str, maybe_title: str | None = None) -> None:
        with self._lock:
            row = self._conn.execute("SELECT title FROM chats WHERE id=?", (chat_id,)).fetchone()
            if not row:
                return
            title = row["title"]
            if maybe_title and title == "New chat":
                title = maybe_title.strip().replace("\n", " ")[:64]
            self._conn.execute("UPDATE chats SET title=?, updated_at=? WHERE id=?", (title, time.time(), chat_id))
            self._conn.commit()

    # ---------------- Messages & Steps ----------------
    def add_message(
        self,
        *,
        chat_id: str,
        role: str,
        content: str,
        route: str | None = None,
        status: str | None = None,
        outcome_badge: str | None = None,
        warning_text: str | None = None,
        diff_text: str | None = None,
        patched_file_path: str | None = None,
        patched_file_code: str | None = None,
        model_id: str | None = None,
        trimmed_notice: str | None = None,
        error_text: str | None = None,
        latency_ms: int | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        steps: list[dict[str, Any]] | None = None,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        mid = message_id or str(uuid4())
        now = time.time()
        with self._lock:
            self._conn.execute(
                """INSERT INTO messages(
                   id, chat_id, role, content, route, status, outcome_badge, warning_text,
                   diff_text, patched_file_path, patched_file_code, model_id, trimmed_notice,
                   error_text, latency_ms, tokens_in, tokens_out, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    mid, chat_id, role, content, route, status, outcome_badge, warning_text,
                    diff_text, patched_file_path, patched_file_code, model_id, trimmed_notice,
                    error_text, latency_ms, tokens_in, tokens_out, now,
                ),
            )
            if steps:
                for i, s in enumerate(steps):
                    self._conn.execute(
                        "INSERT INTO message_steps(id, message_id, step_order, action, title, detail, evidence_json, created_at) "
                        "VALUES(?,?,?,?,?,?,?,?)",
                        (
                            str(uuid4()),
                            mid,
                            int(s.get("step", i + 1)),
                            str(s.get("action", "")),
                            str(s.get("title", "")),
                            str(s.get("detail", "")),
                            json.dumps(s.get("evidence_summary", {})),
                            float(s.get("timestamp", now)),
                        ),
                    )
            self._conn.execute("UPDATE chats SET updated_at=? WHERE id=?", (now, chat_id))
            self._conn.commit()
        return self.get_message(mid)  # type: ignore[return-value]

    def get_message(self, message_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
            if not row:
                return None
            step_rows = self._conn.execute(
                "SELECT * FROM message_steps WHERE message_id=? ORDER BY step_order ASC", (message_id,)
            ).fetchall()
        return self._row_message(row, step_rows)

    def _row_message(self, row: sqlite3.Row, step_rows: list[sqlite3.Row]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "chat_id": row["chat_id"],
            "role": row["role"],
            "content": row["content"],
            "route": row["route"],
            "status": row["status"],
            "outcome_badge": row["outcome_badge"],
            "warning_text": row["warning_text"],
            "diff_text": row["diff_text"],
            "patched_file_path": row["patched_file_path"],
            "has_patch_download": bool(row["patched_file_code"]),
            "model_id": row["model_id"],
            "trimmed_notice": row["trimmed_notice"],
            "error_text": row["error_text"],
            "latency_ms": row["latency_ms"],
            "tokens_in": row["tokens_in"],
            "tokens_out": row["tokens_out"],
            "created_at": row["created_at"],
            "steps": [
                {
                    "step": s["step_order"],
                    "action": s["action"],
                    "title": s["title"],
                    "detail": s["detail"],
                    "evidence_summary": json.loads(s["evidence_json"] or "{}"),
                    "timestamp": s["created_at"],
                }
                for s in step_rows
            ],
        }

    def get_patched_file(self, message_id: str) -> tuple[str, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT patched_file_path, patched_file_code FROM messages WHERE id=?", (message_id,)
            ).fetchone()
        if not row or not row["patched_file_code"]:
            return None
        return str(row["patched_file_path"] or "patched.py"), str(row["patched_file_code"])

    def list_messages(self, chat_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE chat_id=? ORDER BY created_at ASC", (chat_id,)
            ).fetchall()
            out = []
            for r in rows:
                srows = self._conn.execute(
                    "SELECT * FROM message_steps WHERE message_id=? ORDER BY step_order ASC", (r["id"],)
                ).fetchall()
                out.append(self._row_message(r, srows))
        return out

    def truncate_from_message(self, chat_id: str, message_id: str) -> bool:
        """Delete the target message and everything after it (used for edit-and-resend / retry)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT created_at FROM messages WHERE id=? AND chat_id=?", (message_id, chat_id)
            ).fetchone()
            if not row:
                return False
            self._conn.execute(
                "DELETE FROM messages WHERE chat_id=? AND created_at>=?", (chat_id, row["created_at"])
            )
            self._conn.execute("DELETE FROM investigations WHERE chat_id=?", (chat_id,))
            self._conn.commit()
            return True

    # ---------------- Investigations ----------------
    def save_investigation(
        self,
        *,
        chat_id: str,
        project_id: str | None,
        state: dict[str, Any],
        awaiting_kind: str | None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """INSERT INTO investigations(id, chat_id, project_id, state_json, awaiting_kind, updated_at)
                   VALUES(?, ?, ?, ?, ?, ?)
                   ON CONFLICT(chat_id) DO UPDATE SET
                   project_id=excluded.project_id, state_json=excluded.state_json,
                   awaiting_kind=excluded.awaiting_kind, updated_at=excluded.updated_at""",
                (str(uuid4()), chat_id, project_id, json.dumps(state), awaiting_kind, now),
            )
            self._conn.commit()

    def get_investigation(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM investigations WHERE chat_id=?", (chat_id,)).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "chat_id": row["chat_id"],
            "project_id": row["project_id"],
            "state": json.loads(row["state_json"]),
            "awaiting_kind": row["awaiting_kind"],
            "updated_at": row["updated_at"],
        }

    def clear_investigation(self, chat_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM investigations WHERE chat_id=?", (chat_id,))
            self._conn.commit()

    # ---------------- Analytics ----------------
    def get_analytics(self) -> dict[str, Any]:
        with self._lock:
            total_requests = self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE role='user'"
            ).fetchone()[0]
            rows = self._conn.execute(
                """SELECT m.route, m.outcome_badge, m.latency_ms, m.created_at,
                          c.project_id, p.name AS project_name,
                          (SELECT COUNT(*) FROM message_steps s WHERE s.message_id = m.id) AS step_count
                   FROM messages m
                   JOIN chats c ON c.id = m.chat_id
                   LEFT JOIN projects p ON p.id = c.project_id
                   WHERE m.role = 'assistant'"""
            ).fetchall()

        fixes_proposed = verified = not_verified = declined = 0
        latencies: list[int] = []
        steps_list: list[int] = []
        by_project: dict[str, dict[str, Any]] = {}
        by_day: dict[str, dict[str, Any]] = {}

        for r in rows:
            badge = r["outcome_badge"] or ""
            route = r["route"] or "general"
            if route == "bugfix":
                if badge == "verified":
                    fixes_proposed += 1
                    verified += 1
                elif badge == "not_verified":
                    fixes_proposed += 1
                    not_verified += 1
                elif badge == "declined":
                    declined += 1
            if r["latency_ms"] is not None:
                latencies.append(int(r["latency_ms"]))
            if r["step_count"]:
                steps_list.append(int(r["step_count"]))

            pname = r["project_name"] or "No project"
            pentry = by_project.setdefault(
                pname, {"project": pname, "requests": 0, "verified": 0, "not_verified": 0, "declined": 0}
            )
            pentry["requests"] += 1
            if badge == "verified":
                pentry["verified"] += 1
            elif badge == "not_verified":
                pentry["not_verified"] += 1
            elif badge == "declined":
                pentry["declined"] += 1

            day = time.strftime("%Y-%m-%d", time.localtime(r["created_at"]))
            dentry = by_day.setdefault(
                day, {"date": day, "requests": 0, "verified": 0, "not_verified": 0, "declined": 0}
            )
            dentry["requests"] += 1
            if badge == "verified":
                dentry["verified"] += 1
            elif badge == "not_verified":
                dentry["not_verified"] += 1
            elif badge == "declined":
                dentry["declined"] += 1

        return {
            "total_requests": int(total_requests),
            "total_responses": len(rows),
            "fixes_proposed": fixes_proposed,
            "verified": verified,
            "not_verified": not_verified,
            "declined": declined,
            "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
            "avg_steps": round(sum(steps_list) / len(steps_list), 2) if steps_list else 0.0,
            "by_project": sorted(by_project.values(), key=lambda x: -x["requests"]),
            "over_time": sorted(by_day.values(), key=lambda x: x["date"]),
        }

    # ---------------- Export / Reset ----------------
    def export_all(self) -> dict[str, Any]:
        chats = self.list_chats()
        return {
            "exported_at": time.time(),
            "projects": self.list_projects(),
            "settings": {k: v for k, v in self.get_settings().items() if k != "remote_token"},
            "chats": [
                {**c, "messages": self.list_messages(c["id"])}
                for c in chats
            ],
        }

    def clear_all_data(self) -> None:
        with self._lock:
            self._conn.executescript(
                "DELETE FROM message_steps; DELETE FROM messages; DELETE FROM investigations; "
                "DELETE FROM chats; DELETE FROM projects; DELETE FROM settings;"
            )
            self._conn.commit()
