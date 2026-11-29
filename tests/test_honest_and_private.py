"""Regression tests: credentials stay private, and nothing claims work it did not do."""

from __future__ import annotations

import os
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from config import (
    DEFAULT_CORS_ORIGINS,
    DEFAULT_DATABASE_PATH,
    PROJECT_ROOT,
    ConfigurationError,
    TamyizSettings,
    load_settings,
    parse_cors_origins,
    parse_database_path,
)
from tamyiz.api.server import create_app
from tamyiz.auth.security import SSRFBlockedError
from tamyiz.governance.integrations import EmailIntegrationAdapter
from tamyiz.tools_registry import ToolRegistry

from tests.test_security_hardening import dns

MAIL = {"smtp_host": "mail.example", "smtp_user": "u", "smtp_password": "CANARY", "from_email": "a@b.example"}


class ApiTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.app = create_app(settings=TamyizSettings(
            environment="test", jwt_secret_key="unit-test-only-" + "x" * 40,
            storage_root=self.dir, database_path=self.dir / "a.db", uploads_dir=self.dir / "u",
        ))
        self.client = TestClient(self.app)
        login = self.client.post("/api/auth/login", json={"email": "org@tamyiz.local", "password": "TamyizOrg!2026"})
        self.token = login.json()["access_token"]
        self.headers = {"Authorization": f"Bearer {self.token}"}


class TestPrivacy(ApiTestCase):
    def test_saved_credentials_are_never_returned(self) -> None:
        config = {**MAIL, "extra": {"api_key": "CANARY", "list": [{"auth": "CANARY"}]}, "headers": {"Authorization": "CANARY"}}
        with dns("93.184.216.34"):
            saved = self.client.post("/api/integrations", headers=self.headers, json={"provider": "email", "config": config})
        listed = self.client.get("/api/integrations", headers=self.headers)
        for response in (saved, listed):
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("CANARY", response.text)
            self.assertIn("mail.example", response.text)
        tenant = self.client.get("/api/auth/me", headers=self.headers).json()["user"]["tenant_id"]
        stored = self.app.state.container.db.list_integrations(tenant_id=tenant)
        self.assertEqual(stored[0]["config"]["smtp_password"], "CANARY")

    def test_saving_twice_updates_one_row_per_tenant(self) -> None:
        db = self.app.state.container.db
        other = db.create_tenant(name="Other", slug="other")["tenant_id"]
        db.upsert_integration(tenant_id=other, provider_type="email", is_enabled=True, config={"from_email": "other"})
        tenant = self.client.get("/api/auth/me", headers=self.headers).json()["user"]["tenant_id"]
        for enabled, sender in ((True, "first"), (False, "second")):
            db.upsert_integration(tenant_id=tenant, provider_type="email", is_enabled=enabled, config={"from_email": sender})
        rows = db.list_integrations(tenant_id=tenant)
        self.assertEqual([(r["config"]["from_email"], r["is_enabled"]) for r in rows], [("second", 0)])
        self.assertEqual(db.list_integrations(tenant_id=other)[0]["config"]["from_email"], "other")

    def test_token_works_in_the_header_only(self) -> None:
        self.assertEqual(self.client.get("/api/auth/me", headers=self.headers).status_code, 200)
        self.assertEqual(self.client.get(f"/api/auth/me?access_token={self.token}").status_code, 401)

    def test_private_mail_server_cannot_be_saved(self) -> None:
        with dns("10.0.0.5"):
            r = self.client.post("/api/integrations", headers=self.headers, json={"provider": "email", "config": MAIL})
        self.assertEqual(r.status_code, 400)


class TestMail(unittest.TestCase):
    def send(self, **kw):
        return EmailIntegrationAdapter(MAIL).send_email(to_email="a@c.example", subject="s", body="b")

    def test_private_mail_server_is_never_contacted(self) -> None:
        with dns("127.0.0.1"), patch("tamyiz.governance.integrations.socket.create_connection") as connect:
            with self.assertRaises(SSRFBlockedError):
                self.send()
        connect.assert_not_called()

    def test_connects_to_checked_address_and_verifies_certificate(self) -> None:
        context = MagicMock(wraps=ssl.create_default_context())
        context.wrap_socket = MagicMock(side_effect=ssl.SSLCertVerificationError("bad certificate"))
        raw = MagicMock()
        with dns("93.184.216.34"), patch(
            "tamyiz.governance.integrations.socket.create_connection", return_value=raw
        ) as connect, patch(
            "tamyiz.governance.integrations.ssl.create_default_context", return_value=context
        ):
            with self.assertRaises(ssl.SSLCertVerificationError):
                self.send()
        self.assertEqual(connect.call_args.args[0], ("93.184.216.34", 465))
        self.assertEqual(context.wrap_socket.call_args.kwargs["server_hostname"], "mail.example")
        raw.close.assert_called_once()


class TestHonesty(ApiTestCase):
    def test_tools_do_not_claim_work(self) -> None:
        registry = ToolRegistry(TamyizSettings(environment="test"))
        self.assertEqual(registry.perform_consequential_action("buy", "x")["status"], "not_executed")
        self.assertEqual(registry.queue_external_communication("send_email", "a@b.example")["status"], "not_sent")

    def test_unsupported_approved_action_is_not_marked_executed(self) -> None:
        made = self.client.post("/api/approvals", headers=self.headers, json={"action_type": "financial_transaction", "target": "x"})
        approval = made.json()["approval"]["id"]
        self.client.post(f"/api/approvals/{approval}/decide", headers=self.headers, json={"approve": True})
        done = self.client.post(f"/api/approvals/{approval}/execute", headers=self.headers).json()["approval"]
        self.assertEqual(done["status"], "APPROVED_NOT_CONFIGURED")

    def test_health_reports_gemini_only_when_a_key_exists(self) -> None:
        for key, expected in (("", False), ("a-real-looking-key", True)):
            env = {"GOOGLE_API_KEY": key, "GEMINI_API_KEY": ""}
            with patch.dict(os.environ, env), patch("tamyiz.api.server.load_dotenv"):
                health = self.client.get("/api/health").json()
            self.assertIs(health["live_gemini_configured"], expected)
            self.assertEqual(health["execution_mode_status"] == "live_adk_cloud", expected)


class TestSettings(unittest.TestCase):
    def test_database_url_is_used_or_refused(self) -> None:
        self.assertEqual(parse_database_path(""), DEFAULT_DATABASE_PATH)
        self.assertEqual(parse_database_path("sqlite:///storage/x.db"), PROJECT_ROOT / "storage" / "x.db")
        self.assertEqual(parse_database_path("sqlite:////var/x.db"), Path("/var/x.db").resolve())
        for bad in ("postgresql://u:p@h/db", "sqlite:///", "x.db"):
            with self.assertRaises(ConfigurationError) as caught:
                parse_database_path(bad)
            self.assertNotIn("u:p@h", str(caught.exception))

    def test_cors_origins_are_used_and_wildcards_refused(self) -> None:
        self.assertEqual(parse_cors_origins(""), DEFAULT_CORS_ORIGINS)
        self.assertEqual(parse_cors_origins(" https://a.example/ , http://b.example:81 "), ("https://a.example", "http://b.example:81"))
        for bad in ("*", "https://*.a.example", "null", "https://a.example/path"):
            with self.assertRaises(ConfigurationError):
                parse_cors_origins(bad)

    def test_load_settings_reads_both(self) -> None:
        env = {"TAMYIZ_DATABASE_URL": "sqlite:///storage/y.db", "TAMYIZ_CORS_ORIGINS": "https://a.example"}
        with patch.dict(os.environ, env):
            settings = load_settings(require_credentials=False)
        self.assertEqual(settings.database_path.name, "y.db")
        self.assertEqual(settings.cors_allowed_origins, ("https://a.example",))


if __name__ == "__main__":
    unittest.main()
