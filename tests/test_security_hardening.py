"""Regression tests for the deployment security fixes."""

from __future__ import annotations

import os
import socket
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from config import TamyizSettings, load_settings
from tamyiz.api.server import DEMO_EMAILS, create_app
from tamyiz.auth.security import (
    AuthenticationError,
    SSRFBlockedError,
    TokenService,
    hash_password,
    resolve_public_addresses,
    validate_safe_external_url,
)
from tamyiz.db.database import PlatformDatabase
from tamyiz.governance.integrations import ExternalApiWebhookAdapter
from tamyiz.tools_registry import SecurityViolationError, ToolRegistry

SECRET = "unit-test-only-" + "x" * 40
OLD_KEYS = (
    "tamyiz-dev-hmac-secret-key-change-in-production-2026",
    "change_this_in_production_to_a_long_random_secret",
)
DEMO_LOGIN = {"email": "admin@tamyiz.local", "password": "TamyizAdmin!2026"}


def dns(*addresses: str):
    infos = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (a, 0)) for a in addresses]
    return patch("tamyiz.auth.security.socket.getaddrinfo", return_value=infos)


class HardeningTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def settings(self, environment: str = "production", **kw) -> TamyizSettings:
        kw.setdefault("jwt_secret_key", SECRET)
        return TamyizSettings(
            environment=environment,
            storage_root=self.dir / "storage",
            database_path=self.dir / "platform.db",
            uploads_dir=self.dir / "uploads",
            authorized_dirs=(self.dir,),
            **kw,
        )


class TestSigningKey(HardeningTestCase):
    def test_secret_is_read_from_environment(self) -> None:
        with patch.dict(os.environ, {"TAMYIZ_AUTH_SECRET_KEY": SECRET}):
            self.assertEqual(load_settings(require_credentials=False).jwt_secret_key, SECRET)

    def test_production_refuses_missing_short_or_published_keys(self) -> None:
        with patch.dict(os.environ, {"TAMYIZ_AUTH_SECRET_KEY": ""}):
            for environment in ("production", "prod", "staging"):
                for key in ("", "short", *OLD_KEYS):
                    with self.subTest(environment=environment), self.assertRaises(RuntimeError):
                        create_app(settings=self.settings(environment, jwt_secret_key=key))

    def test_token_signed_with_a_published_key_is_rejected(self) -> None:
        import base64, hashlib, hmac, json, time

        body = {"sub": "x", "tid": "x", "email": "x", "role": "platform_admin"}
        body["exp"] = int(time.time()) + 600
        part = base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=")
        for environment in ("production", "development"):
            client = TestClient(create_app(settings=self.settings(environment)))
            for key in OLD_KEYS:
                mac = hmac.new(key.encode(), part.encode(), hashlib.sha256).digest()
                token = part + "." + base64.urlsafe_b64encode(mac).decode().rstrip("=")
                r = client.get("/api/tenants", headers={"Authorization": f"Bearer {token}"})
                self.assertEqual(r.status_code, 401)

    def test_development_fallback_is_random(self) -> None:
        with patch.dict(os.environ, {"TAMYIZ_AUTH_SECRET_KEY": ""}):
            first, second = (TokenService(environment="development") for _ in range(2))
        token = first.create_token(user_id="u", tenant_id="t", email="e", role="manager")
        with self.assertRaises(AuthenticationError):
            second.verify_token(token)


class TestDemoAccounts(HardeningTestCase):
    def test_only_local_environments_seed_them(self) -> None:
        for environment, seeded in (("production", False), ("prod", False), ("test", True)):
            with self.subTest(environment=environment):
                settings = self.settings(environment)
                settings.database_path.unlink(missing_ok=True)
                client = TestClient(create_app(settings=settings))
                status = client.post("/api/auth/login", json=DEMO_LOGIN).status_code
                self.assertEqual(status, 200 if seeded else 401)
                with PlatformDatabase(settings.database_path).connect() as conn:
                    users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                self.assertEqual(users, len(DEMO_EMAILS) if seeded else 0)
                self.assertEqual(client.get("/api/health").json()["demo_accounts"], seeded)

    def test_accounts_left_in_an_older_database_cannot_sign_in(self) -> None:
        create_app(settings=self.settings("development"))
        client = TestClient(create_app(settings=self.settings("production")))
        self.assertEqual(client.post("/api/auth/login", json=DEMO_LOGIN).status_code, 401)

    def test_every_seeded_account_is_on_the_refused_list(self) -> None:
        settings = self.settings("development")
        create_app(settings=settings)
        with PlatformDatabase(settings.database_path).connect() as conn:
            emails = {row["email"] for row in conn.execute("SELECT email FROM users")}
        self.assertEqual(emails, set(DEMO_EMAILS))

    def test_real_accounts_still_sign_in(self) -> None:
        settings = self.settings()
        db = PlatformDatabase(settings.database_path)
        tenant = db.create_tenant(name="Acme", slug="acme")
        db.create_user(
            tenant_id=tenant["tenant_id"], email="real@acme.example", full_name="Real",
            password_hash=hash_password("long-enough-pass"), role="org_admin",
        )
        client = TestClient(create_app(settings=settings, db=db))
        body = {"email": "real@acme.example", "password": "long-enough-pass"}
        self.assertEqual(client.post("/api/auth/login", json=body).status_code, 200)

    def test_sign_in_page_is_not_prefilled(self) -> None:
        html = TestClient(create_app(settings=self.settings())).get("/").text
        self.assertNotIn('value="TamyizAdmin', html)
        self.assertNotIn('value="admin@', html)


class TestTools(HardeningTestCase):
    def test_python_runs_only_locally(self) -> None:
        for environment in ("production", "prod", "staging"):
            with self.assertRaises(SecurityViolationError):
                ToolRegistry(self.settings(environment)).execute_python_code("print(1)")
        result = ToolRegistry(self.settings("test")).execute_python_code("print(6 * 7)")
        self.assertEqual(result["stdout"], "42")

    def test_private_files_are_out_of_reach(self) -> None:
        settings = self.settings("development")
        for folder in (settings.storage_root, settings.uploads_dir, self.dir / ".config"):
            folder.mkdir()
            (folder / "a.txt").write_text("canary")
        sqlite3.connect(settings.database_path).close()
        (self.dir / "link.txt").symlink_to(settings.uploads_dir / "a.txt")
        (self.dir / "notes.txt").write_text("canary")
        registry = ToolRegistry(settings)
        for name in ("storage/a.txt", "uploads/a.txt", "link.txt"):
            with self.subTest(name=name), self.assertRaises(SecurityViolationError):
                registry.read_project_document(str(self.dir / name))
        with self.assertRaises(SecurityViolationError):
            registry.query_sqlite_readonly(str(settings.database_path), "SELECT 1")
        self.assertTrue(registry._is_private_path(self.dir / "STORAGE" / "a.txt"))
        self.assertEqual(
            registry.read_project_document(str(self.dir / "notes.txt"))["content"], "canary"
        )
        found = [m["file"] for m in registry.search_project_files("canary")["matches"]]
        self.assertFalse([f for f in found if "storage" in f or "uploads" in f or "link" in f])
        self.assertTrue([f for f in found if f.endswith("notes.txt")])


class TestOutboundUrls(HardeningTestCase):
    def test_private_or_unresolvable_names_are_blocked(self) -> None:
        for address in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "100.64.0.1", "::1",
                        "::ffff:10.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::"):
            with self.subTest(address=address), dns(address):
                with self.assertRaises(SSRFBlockedError):
                    validate_safe_external_url("https://hook.example/x", resolve_dns=True)
        with dns("93.184.216.34", "10.0.0.1"), self.assertRaises(SSRFBlockedError):
            resolve_public_addresses("hook.example")
        with patch("tamyiz.auth.security.socket.getaddrinfo", side_effect=OSError):
            with self.assertRaises(SSRFBlockedError):
                validate_safe_external_url("https://hook.example/x", resolve_dns=True)

    def test_request_goes_to_the_checked_address(self) -> None:
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/"})

        real_client = httpx.Client

        def client(**kw):
            self.assertFalse(kw["trust_env"])
            return real_client(transport=httpx.MockTransport(handler), **kw)

        with dns("93.184.216.34"), patch(
            "tamyiz.governance.integrations.httpx.Client", side_effect=client
        ):
            result = ExternalApiWebhookAdapter().call_endpoint(
                url="https://hook.example:8443/x", payload={}, headers={"Host": "evil.example"}
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].url.host, "93.184.216.34")
        self.assertEqual(seen[0].headers.get_list("host"), ["hook.example:8443"])
        self.assertEqual(seen[0].extensions["sni_hostname"], "hook.example")
        self.assertFalse(result["executed"])


if __name__ == "__main__":
    unittest.main()
