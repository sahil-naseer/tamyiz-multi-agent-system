"""Multi-tenant database engine, migration runner, and tenant-isolated repository."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from config import PROJECT_ROOT

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


class TenantAccessDeniedError(PermissionError):
    """Raised when an operation attempts to access or mutate another tenant's data."""


def utc_now_iso() -> str:
    """Returns current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class PlatformDatabase:
    """Manages SQLite / PostgreSQL-compatible persistence with strict tenant_id isolation."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        if db_path is None:
            default_dir = PROJECT_ROOT / "storage"
            default_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = default_dir / "tamyiz_platform.db"
        else:
            raw = str(db_path)
            if raw.startswith("sqlite:///"):
                raw = raw.removeprefix("sqlite:///")
            self.db_path = Path(raw).resolve()
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.run_migrations()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yields a transactional connection with foreign-key enforcement."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def run_migrations(self) -> list[str]:
        """Applies any unapplied SQL migrations from `tamyiz/db/migrations/`."""
        applied_now: list[str] = []
        with self.connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            existing = {
                row["version"]
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for sql_file in sorted(MIGRATIONS_DIR.glob("[0-9]*_*.sql")):
                version = sql_file.name
                if version in existing:
                    continue
                sql_script = sql_file.read_text(encoding="utf-8")
                conn.executescript(sql_script)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, utc_now_iso()),
                )
                applied_now.append(version)
        return applied_now

    # ------------------------------------------------------------------
    # Tenants & Users
    # ------------------------------------------------------------------
    def create_tenant(
        self,
        *,
        name: str,
        slug: str,
        plan_tier: str = "enterprise",
        monthly_token_limit: int = 5_000_000,
        max_task_tokens: int = 250_000,
        retention_days: int = 90,
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        tid = tenant_id or f"ten_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tenants (
                    tenant_id, name, slug, plan_tier, monthly_token_limit,
                    max_task_tokens, retention_days, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    tid,
                    name.strip(),
                    slug.strip().lower(),
                    plan_tier,
                    monthly_token_limit,
                    max_task_tokens,
                    retention_days,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM tenants WHERE tenant_id = ?", (tid,)
            ).fetchone()
            return dict(row)

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tenants WHERE tenant_id = ?", (tenant_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_tenant_by_slug(self, slug: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tenants WHERE slug = ?", ((slug or "").strip().lower(),)
            ).fetchone()
            return dict(row) if row else None

    def list_tenants(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tenants ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def create_user(
        self,
        *,
        tenant_id: str,
        email: str,
        full_name: str,
        password_hash: str,
        role: str = "standard_user",
        user_id: str | None = None,
    ) -> dict[str, Any]:
        uid = user_id or f"usr_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    user_id, tenant_id, email, full_name, password_hash, role, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (uid, tenant_id, email.strip().lower(), full_name.strip(), password_hash, role, now),
            )
            row = conn.execute(
                "SELECT user_id, tenant_id, email, full_name, role, is_active, created_at "
                "FROM users WHERE user_id = ?",
                (uid,),
            ).fetchone()
            return dict(row)

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
            ).fetchone()
            return dict(row) if row else None

    def get_user(self, *, tenant_id: str, user_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT user_id, tenant_id, email, full_name, role, is_active, created_at "
                "FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if row is None:
                return None
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant user access denied.")
            return dict(row)

    def list_users(self, *, tenant_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT user_id, tenant_id, email, full_name, role, is_active, created_at "
                "FROM users WHERE tenant_id = ? ORDER BY created_at DESC",
                (tenant_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Conversations & Persistent Memory (with Retention Controls)
    # ------------------------------------------------------------------
    def create_conversation(
        self,
        *,
        tenant_id: str,
        user_id: str,
        title: str,
        retention_days: int = 90,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        cid = conversation_id or f"conv_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        expires = (datetime.now(timezone.utc) + timedelta(days=retention_days)).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, tenant_id, user_id, title, retention_expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, tenant_id, user_id, title.strip()[:120] or "New Conversation", expires, now, now),
            )
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ? AND tenant_id = ?",
                (cid, tenant_id),
            ).fetchone()
            return dict(row)

    def append_message(
        self,
        *,
        tenant_id: str,
        conversation_id: str,
        role: str,
        content: str,
        agent_name: str = "",
    ) -> dict[str, Any]:
        with self.connect() as conn:
            conv = conn.execute(
                "SELECT tenant_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conv is None:
                raise KeyError(f"Conversation '{conversation_id}' not found.")
            if conv["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant conversation write denied.")

            mid = f"msg_{uuid.uuid4().hex[:12]}"
            now = utc_now_iso()
            conn.execute(
                """
                INSERT INTO conversation_messages (
                    message_id, conversation_id, tenant_id, role, content, agent_name, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, conversation_id, tenant_id, role, content, agent_name, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ? AND tenant_id = ?",
                (now, conversation_id, tenant_id),
            )
            row = conn.execute(
                "SELECT * FROM conversation_messages WHERE message_id = ?", (mid,)
            ).fetchone()
            return dict(row)

    def get_conversation_messages(
        self,
        *,
        tenant_id: str,
        conversation_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            conv = conn.execute(
                "SELECT tenant_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conv is None:
                raise KeyError(f"Conversation '{conversation_id}' not found.")
            if conv["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant conversation read denied.")

            rows = conn.execute(
                """
                SELECT * FROM conversation_messages
                WHERE tenant_id = ? AND conversation_id = ?
                ORDER BY created_at ASC LIMIT ?
                """,
                (tenant_id, conversation_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_conversations(self, *, tenant_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE tenant_id = ? ORDER BY updated_at DESC",
                (tenant_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation(self, *, tenant_id: str, conversation_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Conversation '{conversation_id}' not found.")
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant conversation read denied.")
            return dict(row)

    def delete_conversation(self, *, tenant_id: str, conversation_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT tenant_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                return False
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant conversation delete denied.")
            conn.execute(
                "DELETE FROM conversation_messages WHERE conversation_id = ? AND tenant_id = ?",
                (conversation_id, tenant_id),
            )
            conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ? AND tenant_id = ?",
                (conversation_id, tenant_id),
            )
            return True

    def get_knowledge_base(self, *, tenant_id: str, kb_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM knowledge_bases WHERE kb_id = ?",
                (kb_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Knowledge base '{kb_id}' not found.")
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant knowledge base access denied.")
            return dict(row)

    def upsert_integration(
        self,
        *,
        tenant_id: str,
        provider_type: str,
        is_enabled: bool,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        cid = f"int_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        cfg_json = json.dumps(config or {}, sort_keys=True)
        with self.connect() as conn:
            updated = conn.execute(
                "UPDATE integration_configs SET is_enabled = ?, config_json = ?, updated_at = ? "
                "WHERE tenant_id = ? AND provider_type = ?",
                (1 if is_enabled else 0, cfg_json, now, tenant_id, provider_type),
            )
            if updated.rowcount == 0:
                conn.execute(
                    "INSERT INTO integration_configs (integration_id, tenant_id, provider_type, "
                    "name, is_enabled, config_json, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (cid, tenant_id, provider_type, provider_type, 1 if is_enabled else 0, cfg_json, now),
                )
            row = conn.execute(
                "SELECT * FROM integration_configs WHERE tenant_id = ? AND provider_type = ?",
                (tenant_id, provider_type),
            ).fetchone()
            res = dict(row)
            res["config"] = json.loads(res.get("config_json") or "{}")
            return res

    def list_integrations(self, *, tenant_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM integration_configs WHERE tenant_id = ? ORDER BY updated_at DESC",
                (tenant_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["config"] = json.loads(d.get("config_json") or "{}")
                out.append(d)
            return out

    def purge_expired_conversations(self, *, tenant_id: str) -> int:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                DELETE FROM conversation_messages
                WHERE tenant_id = ? AND conversation_id IN (
                    SELECT conversation_id FROM conversations
                    WHERE tenant_id = ? AND retention_expires_at < ?
                )
                """,
                (tenant_id, tenant_id, now),
            )
            cur = conn.execute(
                "DELETE FROM conversations WHERE tenant_id = ? AND retention_expires_at < ?",
                (tenant_id, now),
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Tasks & Persistent Workflow State / Recovery
    # ------------------------------------------------------------------
    def create_task(
        self,
        *,
        tenant_id: str,
        user_id: str,
        prompt: str,
        conversation_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        tid = task_id or f"tsk_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, tenant_id, user_id, conversation_id, prompt,
                    status, current_stage, created_at
                ) VALUES (?, ?, ?, ?, ?, 'QUEUED', 'Queued', ?)
                """,
                (tid, tenant_id, user_id, conversation_id, prompt, now),
            )
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND tenant_id = ?",
                (tid, tenant_id),
            ).fetchone()
            return dict(row)

    def update_task(
        self,
        *,
        tenant_id: str,
        task_id: str,
        **updates: Any,
    ) -> dict[str, Any]:
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if existing is None:
                raise KeyError(f"Task '{task_id}' not found.")
            if existing["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant task update denied.")

            allowed = {
                "category",
                "complexity",
                "execution_mode",
                "status",
                "active_agent",
                "current_stage",
                "selected_agents_json",
                "selected_models_json",
                "selected_tools_json",
                "progress_events_json",
                "sources_json",
                "final_report",
                "error_message",
                "cancel_requested",
                "started_at",
                "completed_at",
                "duration_ms",
            }
            cols = [k for k in updates if k in allowed]
            if cols:
                set_clause = ", ".join(f"{c} = ?" for c in cols)
                vals = [updates[c] for c in cols] + [task_id, tenant_id]
                conn.execute(
                    f"UPDATE tasks SET {set_clause} WHERE task_id = ? AND tenant_id = ?",
                    vals,
                )
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND tenant_id = ?",
                (task_id, tenant_id),
            ).fetchone()
            return dict(row)

    def get_task(self, *, tenant_id: str, task_id: str) -> dict[str, Any]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Task '{task_id}' not found.")
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant task read denied.")
            return dict(row)

    def list_tasks(self, *, tenant_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def recover_interrupted_tasks(self, *, tenant_id: str | None = None) -> int:
        """Marks interrupted RUNNING tasks as INTERRUPTED_RECOVERABLE on server startup."""
        now = utc_now_iso()
        with self.connect() as conn:
            if tenant_id:
                cur = conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'INTERRUPTED_RECOVERABLE',
                        current_stage = 'Interrupted cleanly; ready to resume',
                        completed_at = ?
                    WHERE tenant_id = ? AND status = 'RUNNING'
                    """,
                    (now, tenant_id),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'INTERRUPTED_RECOVERABLE',
                        current_stage = 'Interrupted cleanly; ready to resume',
                        completed_at = ?
                    WHERE status = 'RUNNING'
                    """,
                    (now,),
                )
            return cur.rowcount

    # ------------------------------------------------------------------
    # Audit Events
    # ------------------------------------------------------------------
    def record_audit_event(
        self,
        *,
        tenant_id: str,
        action: str,
        resource_type: str,
        resource_id: str = "",
        user_id: str | None = None,
        severity: str = "INFO",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aid = f"aud_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        payload = json.dumps(details or {}, sort_keys=True)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    audit_id, tenant_id, user_id, action, resource_type,
                    resource_id, severity, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (aid, tenant_id, user_id, action, resource_type, resource_id, severity, payload, now),
            )
            row = conn.execute(
                "SELECT * FROM audit_events WHERE audit_id = ?", (aid,)
            ).fetchone()
            return dict(row)

    def list_audit_events(self, *, tenant_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
