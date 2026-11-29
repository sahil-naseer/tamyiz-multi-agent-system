"""Persistent Human Approval and Action Governance workflow."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from tamyiz.auth.security import AuthenticatedPrincipal, Permission
from tamyiz.db.database import PlatformDatabase, TenantAccessDeniedError, utc_now_iso
from tamyiz.governance.integrations import (
    EmailIntegrationAdapter,
    ExternalApiWebhookAdapter,
    WhatsAppIntegrationAdapter,
)

CONSEQUENTIAL_ACTION_TYPES = {
    "send_email",
    "send_whatsapp",
    "update_crm",
    "modify_database",
    "publish_content",
    "delete_file",
    "financial_transaction",
}


class ApprovalError(RuntimeError):
    """Raised when an approval request is invalid, expired, rejected, or unapproved."""


class ApprovalService:
    """Enforces human-in-the-loop approval before executing any consequential action."""

    def __init__(self, db: PlatformDatabase) -> None:
        self.db = db

    def create_approval_request(
        self,
        *,
        tenant_id: str,
        requested_by_user_id: str,
        agent_name: str,
        action_type: str,
        target: str,
        payload: dict[str, Any] | None = None,
        task_id: str | None = None,
        ttl_minutes: int = 60,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        cleaned_action = (action_type or "").strip().lower()
        cleaned_target = (target or "").strip()
        if not cleaned_action or not cleaned_target:
            raise ValueError("action_type and target are required for approval requests.")

        payload_str = json.dumps(payload or {}, sort_keys=True)
        idem = idempotency_key or hashlib.sha256(
            f"{tenant_id}:{task_id or ''}:{cleaned_action}:{cleaned_target}:{payload_str}".encode("utf-8")
        ).hexdigest()[:32]

        with self.db.connect() as conn:
            existing = conn.execute(
                "SELECT * FROM approval_requests WHERE idempotency_key = ?",
                (idem,),
            ).fetchone()
            if existing is not None:
                if existing["tenant_id"] != tenant_id:
                    raise TenantAccessDeniedError("Cross-tenant idempotency collision blocked.")
                return dict(existing)

            approval_id = f"apr_{uuid.uuid4().hex[:12]}"
            now = utc_now_iso()
            expires = (datetime.now(timezone.utc) + timedelta(minutes=ttl_minutes)).isoformat()
            conn.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, tenant_id, task_id, requested_by_user_id,
                    agent_name, action_type, target, payload_json,
                    status, idempotency_key, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
                """,
                (
                    approval_id,
                    tenant_id,
                    task_id,
                    requested_by_user_id,
                    agent_name,
                    cleaned_action,
                    cleaned_target,
                    payload_str,
                    idem,
                    expires,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()

        self.db.record_audit_event(
            tenant_id=tenant_id,
            user_id=requested_by_user_id,
            action="approval.requested",
            resource_type="approval_request",
            resource_id=approval_id,
            details={"action_type": cleaned_action, "target": cleaned_target, "agent": agent_name},
        )
        return dict(row)

    def get_approval_request(self, *, tenant_id: str, approval_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Approval request '{approval_id}' not found.")
            if row["tenant_id"] != tenant_id:
                raise TenantAccessDeniedError("Cross-tenant approval access denied.")
            record = dict(row)

        if record["status"] == "PENDING" and record["expires_at"] < utc_now_iso():
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE approval_requests SET status = 'EXPIRED' WHERE approval_id = ?",
                    (approval_id,),
                )
            record["status"] = "EXPIRED"
        return record

    def list_approval_requests(
        self,
        *,
        tenant_id: str,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM approval_requests WHERE tenant_id = ? AND status = ? ORDER BY created_at DESC",
                    (tenant_id, status.upper()),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM approval_requests WHERE tenant_id = ? ORDER BY created_at DESC",
                    (tenant_id,),
                ).fetchall()
            return [dict(r) for r in rows]

    def decide_approval(
        self,
        *,
        principal: AuthenticatedPrincipal,
        approval_id: str,
        approve: bool,
        reason: str = "",
    ) -> dict[str, Any]:
        """Approves or rejects a pending request after verifying RBAC and tenant ownership."""
        principal.require_permission(Permission.APPROVE_ACTIONS)
        record = self.get_approval_request(
            tenant_id=principal.tenant_id,
            approval_id=approval_id,
        )
        if record["status"] == "EXPIRED":
            raise ApprovalError(f"Approval request '{approval_id}' has expired.")
        if record["status"] != "PENDING":
            raise ApprovalError(
                f"Approval request '{approval_id}' cannot be decided from status '{record['status']}'."
            )

        new_status = "APPROVED" if approve else "REJECTED"
        now = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE approval_requests
                SET status = ?, decided_by_user_id = ?, decision_reason = ?, decided_at = ?
                WHERE approval_id = ? AND tenant_id = ?
                """,
                (new_status, principal.user_id, reason.strip(), now, approval_id, principal.tenant_id),
            )
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()

        self.db.record_audit_event(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action=f"approval.{new_status.lower()}",
            resource_type="approval_request",
            resource_id=approval_id,
            details={"reason": reason.strip(), "action_type": record["action_type"]},
        )
        return dict(row)

    def execute_approved_request(
        self,
        *,
        tenant_id: str,
        approval_id: str,
        executed_by_user_id: str | None = None,
    ) -> dict[str, Any]:
        """Executes an APPROVED action idempotently and records the real adapter outcome."""
        record = self.get_approval_request(tenant_id=tenant_id, approval_id=approval_id)
        if record["status"] == "EXECUTED":
            return record
        if record["status"] != "APPROVED":
            raise ApprovalError(
                f"Cannot execute approval '{approval_id}' with status '{record['status']}'. "
                "Human approval is mandatory."
            )

        payload = json.loads(record["payload_json"] or "{}")
        action_type = record["action_type"]
        target = record["target"]

        tenant_integrations = self._get_tenant_integrations(tenant_id)

        try:
            if action_type == "send_email":
                adapter = EmailIntegrationAdapter(tenant_integrations.get("email"))
                result = adapter.send_email(
                    to_email=target,
                    subject=str(payload.get("subject", "Tamyiz Notification")),
                    body=str(payload.get("body", "")),
                )
                final_status = "EXECUTED" if result.get("delivered") else "APPROVED_NOT_CONFIGURED"
            elif action_type == "send_whatsapp":
                adapter = WhatsAppIntegrationAdapter(tenant_integrations.get("whatsapp"))
                result = adapter.send_whatsapp_message(
                    recipient_phone=target,
                    message_text=str(payload.get("message", "")),
                )
                final_status = "EXECUTED" if result.get("delivered") else "APPROVED_NOT_CONFIGURED"
            elif action_type in {"update_crm", "publish_content"} and target.startswith("http"):
                webhook = ExternalApiWebhookAdapter()
                result = webhook.call_endpoint(
                    url=target,
                    method="POST",
                    payload=payload,
                    dry_run=bool(payload.get("dry_run", True)),
                )
                final_status = "EXECUTED" if result.get("executed") else "APPROVED_VALIDATED"
            else:
                result = {
                    "status": "not_executed",
                    "action_type": action_type,
                    "target": target,
                    "note": "Approved and logged. No integration performs this action, so nothing was done.",
                }
                final_status = "APPROVED_NOT_CONFIGURED"
        except Exception as exc:
            final_status = "FAILED"
            result = {"status": "failed", "error": str(exc)}

        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE approval_requests
                SET status = ?, execution_result_json = ?
                WHERE approval_id = ? AND tenant_id = ?
                """,
                (final_status, json.dumps(result), approval_id, tenant_id),
            )
            updated = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()

        self.db.record_audit_event(
            tenant_id=tenant_id,
            user_id=executed_by_user_id or record.get("decided_by_user_id"),
            action=f"approval.execution.{final_status.lower()}",
            resource_type="approval_request",
            resource_id=approval_id,
            severity="INFO" if final_status != "FAILED" else "ERROR",
            details=result,
        )
        return dict(updated)

    def _get_tenant_integrations(self, tenant_id: str) -> dict[str, dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT provider_type, config_json FROM integration_configs "
                "WHERE tenant_id = ? AND is_enabled = 1",
                (tenant_id,),
            ).fetchall()
            return {
                r["provider_type"]: json.loads(r["config_json"] or "{}")
                for r in rows
            }

