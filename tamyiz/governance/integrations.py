"""Configurable Email, WhatsApp, and External REST API integration adapters."""

from __future__ import annotations

import json
import smtplib
import socket
import ssl
from email.message import EmailMessage
from typing import Any

import httpx

from tamyiz.auth.security import resolve_public_addresses, validate_safe_external_url
from tamyiz.tools_registry import scrub_secrets


class _PinnedSMTP(smtplib.SMTP_SSL):
    """SMTP over TLS that connects to an already checked address and verifies the host's certificate."""

    def __init__(self, host: str, port: int, address: str, timeout: float) -> None:
        self._address = address
        super().__init__(host, port, timeout=timeout, context=ssl.create_default_context())

    def _get_socket(self, host: str, port: int, timeout: float) -> socket.socket:
        raw = socket.create_connection((self._address, port), timeout)
        try:
            return self.context.wrap_socket(raw, server_hostname=host)
        except BaseException:
            raw.close()
            raise


class EmailIntegrationAdapter:
    """SMTP Email adapter. Never fakes delivery when credentials are not configured."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    def is_configured(self) -> bool:
        return bool(
            self.config.get("smtp_host")
            and self.config.get("smtp_user")
            and self.config.get("smtp_password")
            and self.config.get("from_email")
        )

    def send_email(
        self,
        *,
        to_email: str,
        subject: str,
        body: str,
    ) -> dict[str, Any]:
        if not to_email or "@" not in to_email:
            raise ValueError("Invalid recipient email address.")
        if not self.is_configured():
            return {
                "status": "not_configured",
                "delivered": False,
                "provider": "smtp",
                "to_email": to_email,
                "subject": subject,
                "message": (
                    "Email integration credentials (smtp_host, smtp_user, smtp_password, from_email) "
                    "are not configured for this tenant. Message was NOT sent."
                ),
            }

        msg = EmailMessage()
        msg["From"] = str(self.config["from_email"])
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(body)

        host = str(self.config["smtp_host"])
        port = int(self.config.get("smtp_port", 465))
        with _PinnedSMTP(host, port, resolve_public_addresses(host)[0], 10.0) as server:
            server.login(str(self.config["smtp_user"]), str(self.config["smtp_password"]))
            server.send_message(msg)

        return {
            "status": "delivered",
            "delivered": True,
            "provider": "smtp",
            "to_email": to_email,
            "subject": subject,
        }


class WhatsAppIntegrationAdapter:
    """Meta WhatsApp Cloud API adapter. Never fakes delivery when credentials are absent."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}

    def is_configured(self) -> bool:
        return bool(
            self.config.get("phone_number_id") and self.config.get("access_token")
        )

    def send_whatsapp_message(
        self,
        *,
        recipient_phone: str,
        message_text: str,
    ) -> dict[str, Any]:
        cleaned_phone = (recipient_phone or "").strip()
        if not cleaned_phone:
            raise ValueError("Recipient phone number is required.")
        if not self.is_configured():
            return {
                "status": "not_configured",
                "delivered": False,
                "provider": "whatsapp_cloud_api",
                "recipient_phone": cleaned_phone,
                "message": (
                    "WhatsApp Cloud API credentials (phone_number_id, access_token) are not "
                    "configured for this tenant. WhatsApp message was NOT sent."
                ),
            }

        phone_id = str(self.config["phone_number_id"]).strip()
        url = f"https://graph.facebook.com/v20.0/{phone_id}/messages"
        headers = {
            "Authorization": f"Bearer {self.config['access_token']}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": cleaned_phone,
            "type": "text",
            "text": {"body": message_text[:4000]},
        }
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return {
            "status": "delivered",
            "delivered": True,
            "provider": "whatsapp_cloud_api",
            "recipient_phone": cleaned_phone,
            "provider_response": data,
        }


class ExternalApiWebhookAdapter:
    """SSRF-protected outbound REST/CRM webhook adapter."""

    def __init__(self, timeout_seconds: float = 10.0) -> None:
        self.timeout_seconds = timeout_seconds

    def call_endpoint(
        self,
        *,
        url: str,
        method: str = "POST",
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        safe_url = validate_safe_external_url(url)
        upper_method = (method or "POST").upper()
        if upper_method not in {"GET", "POST", "PUT", "PATCH"}:
            raise ValueError(f"Unsupported HTTP method '{upper_method}'.")

        if dry_run:
            return {
                "status": "validated_dry_run",
                "executed": False,
                "url": safe_url,
                "method": upper_method,
            }

        # Connect to the address that was checked, so DNS cannot change in between. Host and
        # SNI keep the original name, so TLS certificates are still verified against it.
        target = httpx.URL(safe_url)
        pinned = target.copy_with(host=resolve_public_addresses(target.host)[0])
        request_headers = httpx.Headers(headers)
        request_headers["Host"] = target.netloc.decode("ascii")
        with httpx.Client(
            timeout=self.timeout_seconds, follow_redirects=False, trust_env=False
        ) as client:
            resp = client.request(
                upper_method,
                pinned,
                json=payload,
                headers=request_headers,
                extensions={"sni_hostname": target.host},
            )
            return {
                "status": "executed" if resp.is_success else "http_error",
                "executed": resp.is_success,
                "status_code": resp.status_code,
                "body_preview": scrub_secrets(resp.text[:1000]),
            }

