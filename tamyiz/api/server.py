"""FastAPI multi-tenant SaaS backend, background worker, and SSE streaming API."""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import PROJECT_ROOT, TamyizSettings, load_settings
from tamyiz.agents.specialists import SpecialistRegistry
from tamyiz.auth.security import (
    ROLE_PERMISSIONS,
    AuthenticatedPrincipal,
    AuthenticationError,
    AuthorizationError,
    Permission,
    RateLimitExceededError,
    Role,
    SlidingWindowRateLimiter,
    SSRFBlockedError,
    TokenService,
    detect_prompt_injection,
    hash_password,
    validate_safe_external_url,
    verify_password,
)
from tamyiz.db.database import PlatformDatabase, TenantAccessDeniedError, utc_now_iso
from tamyiz.governance.approval_service import ApprovalError, ApprovalService
from tamyiz.knowledge.rag_service import KnowledgeBaseService
from tamyiz.model_router import ModelRouter
from tamyiz.monitoring.metering import (
    ModelPricingRegistry,
    TaskBudgetExceededError,
    UsageMeteringService,
    UsageTurnRecord,
)
from tamyiz.router import TaskRouter
from tamyiz.runner import run_tamyiz_task_async
from tamyiz.tools_registry import ToolRegistry

FRONTEND_DIR = PROJECT_ROOT / "tamyiz" / "frontend"


def _normalize_record(rec: dict[str, Any] | None, id_field: str) -> dict[str, Any]:
    """Ensures both `<entity>_id` and `id` are present on API responses for frontend/client compatibility."""
    if not rec:
        return {}
    out = dict(rec)
    if id_field in out and "id" not in out:
        out["id"] = out[id_field]
    if "is_active" in out and "status" not in out:
        out["status"] = "active" if out["is_active"] else "disabled"
    return out


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------
class RegisterTenantRequest(BaseModel):
    tenant_name: str = Field(..., min_length=2, max_length=120)
    tenant_slug: str = Field(..., min_length=2, max_length=64)
    admin_email: str = Field(..., min_length=5, max_length=160)
    admin_name: str = Field(..., min_length=2, max_length=120)
    admin_password: str = Field(..., min_length=8, max_length=128)
    monthly_budget_usd: float = Field(default=250.0, gt=0)
    monthly_token_limit: int = Field(default=5_000_000, gt=1000)


class LoginRequest(BaseModel):
    email: str
    password: str
    tenant_slug: str | None = None


class CreateTenantRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    slug: str = Field(..., min_length=2, max_length=64)
    plan_tier: str = Field(default="enterprise")
    monthly_budget_usd: float = Field(default=250.0, gt=0)
    monthly_token_limit: int = Field(default=5_000_000, gt=1000)


class CreateUserRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=160)
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)
    role: str = Field(default=Role.STANDARD_USER.value)


class CreateConversationRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    memory_enabled: bool = True
    retention_days: int = Field(default=90, ge=1, le=3650)


class CreateTaskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    conversation_id: str | None = None
    knowledge_base_id: str | None = None
    approve_consequential_actions: bool = False
    run_in_background: bool = False


class CreateKnowledgeBaseRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=500)


class IngestTextDocumentRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    mime_type: str = Field(default="text/plain")


class RetrieveKnowledgeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    knowledge_base_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class CreateApprovalRequest(BaseModel):
    action_type: str = Field(..., min_length=2, max_length=64)
    target: str = Field(..., min_length=1, max_length=300)
    payload: dict[str, Any] = Field(default_factory=dict)
    task_id: str | None = None
    idempotency_key: str | None = None


class DecideApprovalRequest(BaseModel):
    approve: bool
    note: str = Field(default="", max_length=500)
    auto_execute: bool = False


class ConfigureIntegrationRequest(BaseModel):
    provider: str = Field(..., pattern="^(email|whatsapp|webhook)$")
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Application State Container
# ---------------------------------------------------------------------------
class PlatformContainer:
    """Holds shared services for a FastAPI app instance."""

    def __init__(
        self,
        settings: TamyizSettings | None = None,
        db: PlatformDatabase | None = None,
    ) -> None:
        self.settings = settings or load_settings(require_credentials=False)
        self.db = db or PlatformDatabase(self.settings.database_path)
        self.token_service = TokenService(secret_key=self.settings.jwt_secret_key)
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=self.settings.rate_limit_requests_per_minute,
            window_seconds=60,
        )
        self.pricing_registry = ModelPricingRegistry(
            usd_to_inr_rate=self.settings.usd_to_inr_rate
        )
        self.metering_service = UsageMeteringService(
            db=self.db,
            pricing_registry=self.pricing_registry,
            settings=self.settings,
        )
        self.knowledge_service = KnowledgeBaseService(
            db=self.db,
            storage_root=self.settings.uploads_dir,
            max_file_bytes=max(self.settings.max_file_bytes, 1_048_576),
        )
        self.approval_service = ApprovalService(db=self.db)
        self.recovered_tasks_on_boot = self.db.recover_interrupted_tasks()
        self._seed_default_demo_environment()

    def _seed_default_demo_environment(self) -> None:
        """Creates default enterprise workspace and RBAC users if database is empty."""
        existing = self.db.get_tenant_by_slug("tamyiz-enterprise-hq")
        if existing is not None:
            return

        tenant = self.db.create_tenant(
            name="Tamyiz Enterprise HQ",
            slug="tamyiz-enterprise-hq",
            plan_tier="enterprise",
            monthly_token_limit=5_000_000,
        )
        tid = tenant["tenant_id"]
        demo_users = [
            ("admin@tamyiz.local", "Platform Administrator", "TamyizAdmin!2026", Role.PLATFORM_ADMIN.value),
            ("org@tamyiz.local", "Organization Director", "TamyizOrg!2026", Role.ORG_ADMIN.value),
            ("manager@tamyiz.local", "Operations Manager", "TamyizMgr!2026", Role.MANAGER.value),
            ("analyst@tamyiz.local", "Intelligence Analyst", "TamyizUser!2026", Role.STANDARD_USER.value),
        ]
        admin_user_id = ""
        for email, full_name, password, role in demo_users:
            user = self.db.create_user(
                tenant_id=tid,
                email=email,
                full_name=full_name,
                password_hash=hash_password(password),
                role=role,
            )
            if role == Role.PLATFORM_ADMIN.value:
                admin_user_id = user["user_id"]

        kb = self.knowledge_service.create_knowledge_base(
            tenant_id=tid,
            name="Corporate Strategy & AI Governance KB",
            description="Official enterprise policies, SLA targets, and product roadmaps.",
            created_by=admin_user_id,
        )
        sample_doc = (
            "TAMYIZ ENTERPRISE POLICY & ARCHITECTURE BRIEF (2026)\n\n"
            "1. Multi-Tenant Isolation Policy:\n"
            "Every client organization operates within a dedicated tenant_id boundary. "
            "Cross-tenant queries, file reads, or vector retrievals are strictly prohibited.\n\n"
            "2. External Action Governance:\n"
            "All outbound emails, WhatsApp notifications, and CRM webhook mutations must "
            "pass through the Approval Center and receive explicit Manager or Org Admin sign-off.\n\n"
            "3. SLA & Cost Controls:\n"
            "Standard enterprise workspaces include a 5,000,000 monthly token budget "
            "with automated alerts at 80% utilization."
        )
        self.knowledge_service.ingest_document(
            tenant_id=tid,
            kb_id=kb["kb_id"],
            filename="tamyiz_governance_policy_2026.txt",
            raw_bytes=sample_doc.encode("utf-8"),
            uploaded_by=admin_user_id,
        )


def create_app(
    settings: TamyizSettings | None = None,
    db: PlatformDatabase | None = None,
) -> FastAPI:
    """Creates and configures the Tamyiz Multi-Tenant SaaS FastAPI application."""
    container = PlatformContainer(settings=settings, db=db)

    app = FastAPI(
        title="TAMYIZ Multi-Agent Intelligence Platform",
        version="2.0.0",
        description=(
            "Enterprise multi-tenant AI agent SaaS platform built with Google ADK, "
            "dynamic Gemini routing, RAG knowledge bases, human-in-the-loop governance, "
            "and real-time token/cost monitoring."
        ),
    )
    app.state.container = container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(container.settings.cors_allowed_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Tenant-ID"],
    )

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    # ------------------------------------------------------------------
    # Exception Handlers
    # ------------------------------------------------------------------
    @app.exception_handler(AuthenticationError)
    async def handle_auth_error(_req: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_401_UNAUTHORIZED, content={"detail": str(exc)})

    @app.exception_handler(AuthorizationError)
    async def handle_authz_error(_req: Request, exc: AuthorizationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(TenantAccessDeniedError)
    async def handle_tenant_error(_req: Request, exc: TenantAccessDeniedError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_403_FORBIDDEN, content={"detail": str(exc)})

    @app.exception_handler(ApprovalError)
    async def handle_approval_error(_req: Request, exc: ApprovalError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(RateLimitExceededError)
    async def handle_rate_limit_error(_req: Request, exc: RateLimitExceededError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_429_TOO_MANY_REQUESTS, content={"detail": str(exc)})

    @app.exception_handler(SSRFBlockedError)
    async def handle_ssrf_error(_req: Request, exc: SSRFBlockedError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(TaskBudgetExceededError)
    async def handle_budget_error(_req: Request, exc: TaskBudgetExceededError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_402_PAYMENT_REQUIRED, content={"detail": str(exc)})

    # ------------------------------------------------------------------
    # Auth Dependency
    # ------------------------------------------------------------------
    def get_current_principal(
        authorization: str | None = Header(default=None),
        access_token: str | None = Query(default=None),
    ) -> AuthenticatedPrincipal:
        token_str = ""
        if authorization and authorization.lower().startswith("bearer "):
            token_str = authorization[7:].strip()
        elif access_token:
            token_str = access_token.strip()
        if not token_str:
            raise AuthenticationError("Missing Bearer authentication token.")
        principal = container.token_service.verify_token(token_str)
        container.rate_limiter.check(f"{principal.tenant_id}:{principal.user_id}")
        return principal

    # ------------------------------------------------------------------
    # Health & Platform Metadata
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        registry = ToolRegistry(container.settings)
        specialists = SpecialistRegistry(registry)
        has_api_key = bool(container.settings.active_api_key or container.settings.use_vertex_ai)
        return {
            "status": "healthy",
            "version": "2.0.0",
            "database_initialized": True,
            "recovered_interrupted_tasks": container.recovered_tasks_on_boot,
            "live_gemini_configured": has_api_key,
            "execution_mode_status": "live_adk" if has_api_key else "offline_preview_fallback_available",
            "registered_agents": ["tamyiz_coordinator"] + specialists.list_registered_agents(),
            "registered_tools": [t.tool_id for t in registry.list_tools()],
        }

    @app.get("/api/agents-and-tools")
    def list_agents_and_tools(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        _ = principal
        registry = ToolRegistry(container.settings)
        specialists = SpecialistRegistry(registry)
        model_router = ModelRouter(container.settings)
        return {
            "coordinator": "tamyiz_coordinator",
            "specialists": specialists.list_registered_agents(),
            "tools": [
                {
                    "tool_id": t.tool_id,
                    "name": t.name,
                    "description": t.description,
                    "input_requirements": t.input_requirements,
                    "permission_level": t.permission_level.value,
                    "requires_approval": t.requires_approval,
                }
                for t in registry.list_tools()
            ],
            "model_tiers": {
                "fast": container.settings.fast_model,
                "routine": container.settings.routine_model,
                "pro": container.settings.pro_model,
                "coding": container.settings.coding_model,
                "review": container.settings.review_model,
            },
            "pricing": container.pricing_registry.list_pricing(),
            "usd_to_inr_rate": container.pricing_registry.usd_to_inr_rate,
            "available_models_count": len(container.pricing_registry.list_pricing()),
        }

    # ------------------------------------------------------------------
    # Authentication & Tenant Onboarding
    # ------------------------------------------------------------------
    @app.post("/api/auth/register-tenant", status_code=status.HTTP_201_CREATED)
    def register_tenant(req: RegisterTenantRequest, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        container.rate_limiter.check(f"register:{client_ip}")
        if container.db.get_tenant_by_slug(req.tenant_slug) is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Tenant slug '{req.tenant_slug}' is already registered.",
            )
        tenant = container.db.create_tenant(
            name=req.tenant_name,
            slug=req.tenant_slug,
            plan_tier="enterprise",
            monthly_token_limit=req.monthly_token_limit,
        )
        tid = tenant["tenant_id"]
        user = container.db.create_user(
            tenant_id=tid,
            email=req.admin_email,
            full_name=req.admin_name,
            password_hash=hash_password(req.admin_password),
            role=Role.ORG_ADMIN.value,
        )
        uid = user["user_id"]
        token = container.token_service.create_token(
            user_id=uid,
            tenant_id=tid,
            email=user["email"],
            role=Role.ORG_ADMIN,
        )
        container.db.record_audit_event(
            tenant_id=tid,
            user_id=uid,
            action="tenant.registered",
            resource_type="tenant",
            resource_id=tid,
            details={"slug": tenant["slug"], "admin_email": user["email"]},
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": _normalize_record(user, "user_id"),
            "tenant": {**_normalize_record(tenant, "tenant_id"), "monthly_budget_usd": req.monthly_budget_usd},
        }

    @app.post("/api/auth/login")
    def login(req: LoginRequest, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        container.rate_limiter.check(f"login:{client_ip}:{req.email.lower().strip()}")
        user = container.db.get_user_by_email(req.email)
        if user is None or not verify_password(req.password, user["password_hash"]):
            raise AuthenticationError("Invalid email or password.")
        if not user.get("is_active", 1):
            raise AuthenticationError("User account is disabled.")
        tenant = container.db.get_tenant(user["tenant_id"])
        if tenant is None or not tenant.get("is_active", 1):
            raise AuthenticationError("Organization workspace is suspended or inactive.")

        token = container.token_service.create_token(
            user_id=user["user_id"],
            tenant_id=user["tenant_id"],
            email=user["email"],
            role=Role(user["role"]),
        )
        container.db.record_audit_event(
            tenant_id=user["tenant_id"],
            user_id=user["user_id"],
            action="auth.login",
            resource_type="user",
            resource_id=user["user_id"],
            details={"email": user["email"], "role": user["role"]},
        )
        safe_user = {k: v for k, v in user.items() if k != "password_hash"}
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": _normalize_record(safe_user, "user_id"),
            "tenant": {**_normalize_record(tenant, "tenant_id"), "monthly_budget_usd": 500.0},
        }

    @app.get("/api/auth/me")
    def get_me(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        tenant = container.db.get_tenant(principal.tenant_id)
        db_user = container.db.get_user(tenant_id=principal.tenant_id, user_id=principal.user_id) or {}
        return {
            "user": {
                "id": principal.user_id,
                "user_id": principal.user_id,
                "tenant_id": principal.tenant_id,
                "email": principal.email,
                "full_name": db_user.get("full_name") or principal.email,
                "role": principal.role.value,
            },
            "tenant": {**_normalize_record(tenant, "tenant_id"), "monthly_budget_usd": 500.0},
            "permissions": [
                p.value
                for p in sorted(ROLE_PERMISSIONS.get(principal.role, set()), key=lambda x: x.value)
            ],
        }

    # ------------------------------------------------------------------
    # Organization & User Management (RBAC Protected)
    # ------------------------------------------------------------------
    @app.get("/api/tenants")
    def list_tenants_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        if principal.role == Role.PLATFORM_ADMIN:
            tenants = [
                {**_normalize_record(t, "tenant_id"), "monthly_budget_usd": 500.0}
                for t in container.db.list_tenants()
            ]
            return {"tenants": tenants}
        tenant = container.db.get_tenant(principal.tenant_id)
        return {
            "tenants": [{**_normalize_record(tenant, "tenant_id"), "monthly_budget_usd": 500.0}]
            if tenant
            else []
        }

    @app.post("/api/tenants", status_code=status.HTTP_201_CREATED)
    def create_tenant_endpoint(
        req: CreateTenantRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.MANAGE_TENANTS)
        tenant = container.db.create_tenant(
            name=req.name,
            slug=req.slug,
            plan_tier=req.plan_tier,
            monthly_token_limit=req.monthly_token_limit,
        )
        container.db.record_audit_event(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="platform.tenant_created",
            resource_type="tenant",
            resource_id=tenant["tenant_id"],
            details={"name": req.name, "slug": req.slug},
        )
        return {"tenant": {**_normalize_record(tenant, "tenant_id"), "monthly_budget_usd": req.monthly_budget_usd}}

    @app.get("/api/users")
    def list_tenant_users(
        tenant_id: str | None = Query(default=None),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        target_tid = tenant_id or principal.tenant_id
        principal.assert_tenant_access(target_tid)
        users = [
            _normalize_record(u, "user_id")
            for u in container.db.list_users(tenant_id=target_tid)
        ]
        return {"users": users}

    @app.post("/api/users", status_code=status.HTTP_201_CREATED)
    def create_tenant_user(
        req: CreateUserRequest,
        tenant_id: str | None = Query(default=None),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        target_tid = tenant_id or principal.tenant_id
        principal.assert_tenant_access(target_tid)
        principal.require_permission(Permission.MANAGE_USERS)
        role_enum = Role(req.role)
        if role_enum == Role.PLATFORM_ADMIN and principal.role != Role.PLATFORM_ADMIN:
            raise AuthorizationError("Only a platform_admin can grant the platform_admin role.")

        user = container.db.create_user(
            tenant_id=target_tid,
            email=req.email,
            full_name=req.full_name,
            password_hash=hash_password(req.password),
            role=role_enum.value,
        )
        container.db.record_audit_event(
            tenant_id=target_tid,
            user_id=principal.user_id,
            action="user.created",
            resource_type="user",
            resource_id=user["user_id"],
            details={"email": user["email"], "role": user["role"]},
        )
        return {"user": _normalize_record(user, "user_id")}

    # ------------------------------------------------------------------
    # Conversations & Persistent Memory
    # ------------------------------------------------------------------
    @app.get("/api/conversations")
    def list_conversations_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        convs = [
            {**_normalize_record(c, "conversation_id"), "memory_enabled": True}
            for c in container.db.list_conversations(tenant_id=principal.tenant_id)
        ]
        return {"conversations": convs}

    @app.post("/api/conversations", status_code=status.HTTP_201_CREATED)
    def create_conversation_endpoint(
        req: CreateConversationRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        conv = container.db.create_conversation(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            title=req.title,
            retention_days=req.retention_days,
        )
        return {
            "conversation": {
                **_normalize_record(conv, "conversation_id"),
                "memory_enabled": req.memory_enabled,
            }
        }

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation_detail(
        conversation_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        conv = container.db.get_conversation(
            tenant_id=principal.tenant_id, conversation_id=conversation_id
        )
        messages = container.db.get_conversation_messages(
            tenant_id=principal.tenant_id, conversation_id=conversation_id
        )
        return {
            "conversation": _normalize_record(conv, "conversation_id"),
            "messages": [_normalize_record(m, "message_id") for m in messages],
        }

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation_endpoint(
        conversation_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        container.db.delete_conversation(
            tenant_id=principal.tenant_id, conversation_id=conversation_id
        )
        container.db.record_audit_event(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="conversation.deleted",
            resource_type="conversation",
            resource_id=conversation_id,
        )
        return {"status": "deleted", "conversation_id": conversation_id}

    # ------------------------------------------------------------------
    # Tasks, Background Execution & Live SSE Progress Streaming
    # ------------------------------------------------------------------
    def _enrich_task_dict(raw_task: dict[str, Any]) -> dict[str, Any]:
        """Formats a raw DB task record into the unified API schema."""
        t = _normalize_record(raw_task, "task_id")
        tid = t["task_id"]
        selected_agents = json.loads(t.get("selected_agents_json") or "[]")
        selected_models = json.loads(t.get("selected_models_json") or "{}")
        selected_tools = json.loads(t.get("selected_tools_json") or "[]")
        progress_events = json.loads(t.get("progress_events_json") or "[]")
        sources = json.loads(t.get("sources_json") or "[]")

        # Pull token & cost totals for this task from usage_records
        with container.db.connect() as conn:
            urow = conn.execute(
                """
                SELECT
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(ROUND(SUM(estimated_cost_usd), 6), 0.0) AS cost_usd,
                    COALESCE(ROUND(SUM(estimated_cost_inr), 4), 0.0) AS cost_inr
                FROM usage_records
                WHERE tenant_id = ? AND task_id = ?
                """,
                (t["tenant_id"], tid),
            ).fetchone()
        usage = dict(urow) if urow else {}
        status_str = t.get("status", "QUEUED")
        progress_pct = 100 if status_str in {"COMPLETED", "FAILED", "CANCELLED"} else 50
        return {
            **t,
            "id": tid,
            "task_category": t.get("category") or "General",
            "progress_pct": progress_pct,
            "estimated_remaining_seconds": 0.0 if progress_pct == 100 else 3.5,
            "executed_agents": selected_agents,
            "executed_tools": selected_tools if isinstance(selected_tools, list) else [],
            "routing_decision": {
                "category": t.get("category", ""),
                "complexity": t.get("complexity", ""),
                "execution_mode": t.get("execution_mode", ""),
                "selected_agents": selected_agents,
                "selected_tools": selected_tools,
                "agent_models": selected_models,
            },
            "progress_events": progress_events,
            "sources": sources,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cached_tokens": int(usage.get("cached_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "estimated_cost_usd": float(usage.get("cost_usd", 0.0)),
            "estimated_cost_inr": float(usage.get("cost_inr", 0.0)),
        }

    async def _execute_task_pipeline(
        *,
        tenant_id: str,
        user_id: str,
        task_id: str,
        prompt: str,
        conversation_id: str | None,
        knowledge_base_id: str | None,
        approve_consequential_actions: bool,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        router = TaskRouter(ModelRouter(container.settings))
        decision = router.route(prompt)

        progress_events: list[dict[str, Any]] = [
            {
                "stage": "routing_complete",
                "category": decision.category.value,
                "selected_agents": decision.selected_agents,
                "selected_tools": decision.all_selected_tools,
                "timestamp": utc_now_iso(),
            }
        ]
        container.db.update_task(
            tenant_id=tenant_id,
            task_id=task_id,
            category=decision.category.value,
            complexity=decision.complexity.value,
            execution_mode=decision.execution_mode.value,
            status="RUNNING",
            active_agent="tamyiz_coordinator",
            current_stage="Classified task & initialized routing plan",
            selected_agents_json=json.dumps(["tamyiz_coordinator"] + decision.selected_agents),
            selected_models_json=json.dumps(decision.agent_model_names),
            selected_tools_json=json.dumps(decision.all_selected_tools),
            progress_events_json=json.dumps(progress_events),
            started_at=utc_now_iso(),
        )

        enriched_sections: list[str] = []
        if conversation_id:
            recent_msgs = container.db.get_conversation_messages(
                tenant_id=tenant_id, conversation_id=conversation_id, limit=6
            )
            if recent_msgs:
                history_lines = [
                    f"- {m['role'].upper()}: {m['content'][:400]}" for m in recent_msgs
                ]
                enriched_sections.append(
                    "CONVERSATION MEMORY CONTEXT:\n" + "\n".join(history_lines)
                )

        rag_citations: list[dict[str, Any]] = []
        if knowledge_base_id or any(
            k in prompt.lower()
            for k in ("knowledge base", "company policy", "governance", "sla", "liquidity")
        ):
            rag_ctx = container.knowledge_service.format_rag_context(
                tenant_id=tenant_id,
                query=prompt,
                kb_id=knowledge_base_id,
                top_k=4,
            )
            rag_citations = rag_ctx.get("results", [])
            if rag_citations:
                enriched_sections.append(rag_ctx["formatted_context"])
                progress_events.append(
                    {
                        "stage": "rag_retrieval",
                        "chunks_retrieved": len(rag_citations),
                        "timestamp": utc_now_iso(),
                    }
                )
                container.db.update_task(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    active_agent="knowledge_agent",
                    current_stage=f"Retrieved {len(rag_citations)} chunks from tenant Knowledge Base",
                    progress_events_json=json.dumps(progress_events),
                    sources_json=json.dumps(rag_citations),
                )

        current_raw = container.db.get_task(tenant_id=tenant_id, task_id=task_id)
        if current_raw.get("cancel_requested") or current_raw.get("status") == "CANCELLED":
            return _enrich_task_dict(current_raw)

        full_prompt = (
            "\n\n".join(enriched_sections) + f"\n\nUSER REQUEST:\n{prompt}"
            if enriched_sections
            else prompt
        )

        has_live_credentials = bool(
            container.settings.active_api_key
            or container.settings.use_vertex_ai
            or not isinstance(container.settings.coordinator_model, str)
        )

        if has_live_credentials:
            try:
                result = await run_tamyiz_task_async(
                    full_prompt,
                    settings=container.settings,
                    approve_consequential_actions=approve_consequential_actions,
                )
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                container.metering_service.record_task_turns(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    task_id=task_id,
                    turns=list(result.usage_turns),
                )
                progress_events.append(
                    {
                        "stage": "completed",
                        "executed_agents": result.executed_agents,
                        "executed_tools": result.executed_tools,
                        "timestamp": utc_now_iso(),
                    }
                )
                container.db.update_task(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    status="COMPLETED",
                    active_agent="tamyiz_coordinator",
                    current_stage="Completed",
                    selected_agents_json=json.dumps(result.executed_agents),
                    selected_tools_json=json.dumps(result.executed_tools),
                    progress_events_json=json.dumps(progress_events),
                    final_report=result.final_report,
                    completed_at=utc_now_iso(),
                    duration_ms=elapsed_ms,
                )
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - started) * 1000)
                container.db.update_task(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    status="FAILED",
                    current_stage="Execution failed",
                    error_message=str(exc),
                    completed_at=utc_now_iso(),
                    duration_ms=elapsed_ms,
                )
        else:
            executed_tools: list[str] = []
            calc_stdout = ""
            if "python_code_execution" in decision.all_selected_tools and re.search(
                r"\b\d+\s*[\+\-\*/]\s*\d+", prompt
            ):
                expr_match = re.search(r"(\d+(?:\.\d+)?\s*[\+\-\*/]\s*\d+(?:\.\d+)?)", prompt)
                if expr_match:
                    reg = ToolRegistry(container.settings)
                    res = reg.execute_python_code(f"print({expr_match.group(1)})")
                    executed_tools.append("execute_python_code")
                    calc_stdout = res.get("stdout", "")

            rag_summary = (
                "\n".join(
                    f"- **{c['filename']}** (chunk #{c['chunk_index']}, similarity={c['similarity_score']}): {c['content'][:240]}"
                    for c in rag_citations
                )
                if rag_citations
                else "No tenant knowledge-base documents matched or none were queried."
            )
            report_text = (
                f"# TAMYIZ Intelligence Report (Offline Routing & RAG Preview)\n\n"
                f"> **Mode Notice**: `GOOGLE_API_KEY` is not configured in the server environment. "
                f"Task classification, model routing, tool sandboxing, and tenant RAG retrieval executed live; "
                f"configure `GOOGLE_API_KEY` in `.env` to enable live Gemini ADK generation.\n\n"
                f"## 1. Executive Summary\n"
                f"- **Task Category**: {decision.category.value}\n"
                f"- **Complexity**: {decision.complexity.value}\n"
                f"- **Execution Mode**: {decision.execution_mode.value}\n"
                f"- **Selected Agents**: `{['tamyiz_coordinator'] + decision.selected_agents}`\n"
                f"- **Selected Tools**: `{decision.all_selected_tools}`\n"
                + (f"- **Verified Calculation Output**: `{calc_stdout}`\n" if calc_stdout else "")
                + f"\n## 2. Tenant Knowledge Base Citations\n{rag_summary}\n"
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            progress_events.append(
                {
                    "stage": "completed_offline_preview",
                    "executed_tools": executed_tools,
                    "timestamp": utc_now_iso(),
                }
            )
            container.db.update_task(
                tenant_id=tenant_id,
                task_id=task_id,
                status="COMPLETED",
                active_agent="tamyiz_coordinator",
                current_stage="Completed (Offline Preview Mode)",
                selected_agents_json=json.dumps(["tamyiz_coordinator"] + decision.selected_agents),
                selected_tools_json=json.dumps(executed_tools),
                progress_events_json=json.dumps(progress_events),
                final_report=report_text,
                completed_at=utc_now_iso(),
                duration_ms=elapsed_ms,
            )

        updated_raw = container.db.get_task(tenant_id=tenant_id, task_id=task_id)
        if conversation_id and updated_raw.get("final_report"):
            container.db.append_message(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                role="user",
                content=prompt,
                agent_name="user",
            )
            container.db.append_message(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                role="assistant",
                content=updated_raw["final_report"],
                agent_name="tamyiz_coordinator",
            )
        return _enrich_task_dict(updated_raw)

    @app.get("/api/tasks")
    def list_tasks_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        tasks = [
            _enrich_task_dict(t)
            for t in container.db.list_tasks(tenant_id=principal.tenant_id)
        ]
        return {"tasks": tasks}

    @app.post("/api/tasks", status_code=status.HTTP_201_CREATED)
    async def submit_task(
        req: CreateTaskRequest,
        background_tasks: BackgroundTasks,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.RUN_TASK)
        _ = detect_prompt_injection(req.prompt)
        task_record = container.db.create_task(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            prompt=req.prompt,
            conversation_id=req.conversation_id,
        )
        tid = task_record["task_id"]
        if req.run_in_background:
            background_tasks.add_task(
                _execute_task_pipeline,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                task_id=tid,
                prompt=req.prompt,
                conversation_id=req.conversation_id,
                knowledge_base_id=req.knowledge_base_id,
                approve_consequential_actions=req.approve_consequential_actions,
            )
            return {"task": _enrich_task_dict(task_record)}

        completed_task = await _execute_task_pipeline(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            task_id=tid,
            prompt=req.prompt,
            conversation_id=req.conversation_id,
            knowledge_base_id=req.knowledge_base_id,
            approve_consequential_actions=req.approve_consequential_actions,
        )
        return {"task": completed_task}

    @app.get("/api/tasks/{task_id}")
    def get_task_detail(
        task_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        raw = container.db.get_task(tenant_id=principal.tenant_id, task_id=task_id)
        return {"task": _enrich_task_dict(raw)}

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task_endpoint(
        task_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        raw = container.db.get_task(tenant_id=principal.tenant_id, task_id=task_id)
        if raw["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return {"task": _enrich_task_dict(raw)}
        updated = container.db.update_task(
            tenant_id=principal.tenant_id,
            task_id=task_id,
            status="CANCELLED",
            cancel_requested=1,
            current_stage="Cancelled by user",
            completed_at=utc_now_iso(),
        )
        return {"task": _enrich_task_dict(updated)}

    @app.get("/api/tasks/{task_id}/stream")
    async def stream_task_progress(
        task_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> StreamingResponse:
        _ = container.db.get_task(tenant_id=principal.tenant_id, task_id=task_id)

        async def event_generator() -> Any:
            terminal_states = {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED_RECOVERABLE"}
            for _ in range(120):
                snapshot = _enrich_task_dict(
                    container.db.get_task(tenant_id=principal.tenant_id, task_id=task_id)
                )
                payload = json.dumps(
                    {
                        "task_id": snapshot["id"],
                        "status": snapshot["status"],
                        "current_stage": snapshot["current_stage"],
                        "active_agent": snapshot["active_agent"],
                        "progress_pct": snapshot["progress_pct"],
                        "estimated_remaining_seconds": snapshot["estimated_remaining_seconds"],
                        "executed_agents": snapshot["executed_agents"],
                        "executed_tools": snapshot["executed_tools"],
                        "total_tokens": snapshot["total_tokens"],
                        "estimated_cost_usd": snapshot["estimated_cost_usd"],
                        "estimated_cost_inr": snapshot["estimated_cost_inr"],
                        "progress_events": snapshot["progress_events"],
                    }
                )
                yield f"data: {payload}\n\n"
                if snapshot["status"] in terminal_states:
                    break
                await asyncio.sleep(0.25)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Knowledge Bases & Document RAG Ingestion
    # ------------------------------------------------------------------
    @app.get("/api/knowledge-bases")
    def list_knowledge_bases_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        kbs = [
            _normalize_record(k, "kb_id")
            for k in container.knowledge_service.list_knowledge_bases(
                tenant_id=principal.tenant_id
            )
        ]
        return {"knowledge_bases": kbs}

    @app.post("/api/knowledge-bases", status_code=status.HTTP_201_CREATED)
    def create_knowledge_base_endpoint(
        req: CreateKnowledgeBaseRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        kb = container.knowledge_service.create_knowledge_base(
            tenant_id=principal.tenant_id,
            name=req.name,
            description=req.description,
            created_by=principal.user_id,
        )
        return {"knowledge_base": _normalize_record(kb, "kb_id")}

    @app.get("/api/knowledge-bases/{kb_id}/documents")
    def list_kb_documents(
        kb_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        _ = container.db.get_knowledge_base(tenant_id=principal.tenant_id, kb_id=kb_id)
        docs = [
            {**_normalize_record(d, "doc_id"), "status": "indexed"}
            for d in container.knowledge_service.list_documents(
                tenant_id=principal.tenant_id, kb_id=kb_id
            )
        ]
        return {"documents": docs}

    @app.post("/api/knowledge-bases/{kb_id}/documents/text", status_code=status.HTTP_201_CREATED)
    def ingest_text_document(
        kb_id: str,
        req: IngestTextDocumentRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        doc = container.knowledge_service.ingest_document(
            tenant_id=principal.tenant_id,
            kb_id=kb_id,
            filename=req.filename,
            raw_bytes=req.content.encode("utf-8"),
            uploaded_by=principal.user_id,
        )
        return {"document": {**_normalize_record(doc, "doc_id"), "status": "indexed"}}

    @app.post("/api/knowledge-bases/{kb_id}/documents/upload", status_code=status.HTTP_201_CREATED)
    async def upload_file_document(
        kb_id: str,
        file: UploadFile = File(...),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        doc = container.knowledge_service.ingest_document(
            tenant_id=principal.tenant_id,
            kb_id=kb_id,
            filename=file.filename or "uploaded_document.txt",
            raw_bytes=raw_bytes,
            uploaded_by=principal.user_id,
        )
        return {"document": {**_normalize_record(doc, "doc_id"), "status": "indexed"}}

    @app.delete("/api/documents/{document_id}")
    def delete_document_endpoint(
        document_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        container.knowledge_service.delete_document(
            tenant_id=principal.tenant_id, doc_id=document_id
        )
        return {"status": "deleted", "document_id": document_id}

    @app.post("/api/knowledge-bases/retrieve")
    def retrieve_knowledge_endpoint(
        req: RetrieveKnowledgeRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        rag_res = container.knowledge_service.format_rag_context(
            tenant_id=principal.tenant_id,
            query=req.query,
            kb_id=req.knowledge_base_id,
            top_k=req.top_k,
        )
        enriched_results = [
            {
                **r,
                "document_id": r["doc_id"],
                "similarity": r["similarity_score"],
                "injection_warning": bool(detect_prompt_injection(r["content"])),
            }
            for r in rag_res["results"]
        ]
        return {
            "query": req.query,
            "results": enriched_results,
            "formatted_context": rag_res["formatted_context"],
        }

    # ------------------------------------------------------------------
    # Human-in-the-Loop Approval Center & External Integrations
    # ------------------------------------------------------------------
    def _normalize_approval(rec: dict[str, Any]) -> dict[str, Any]:
        d = _normalize_record(rec, "approval_id")
        d["payload"] = json.loads(d.get("payload_json") or "{}")
        d["execution_result"] = (
            json.loads(d["execution_result_json"])
            if d.get("execution_result_json")
            else None
        )
        d["decision_note"] = d.get("decision_reason") or ""
        return d

    @app.get("/api/approvals")
    def list_approvals_endpoint(
        status_filter: str | None = Query(default=None),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        records = container.approval_service.list_approval_requests(
            tenant_id=principal.tenant_id, status=status_filter
        )
        return {"approvals": [_normalize_approval(r) for r in records]}

    @app.post("/api/approvals", status_code=status.HTTP_201_CREATED)
    def create_approval_endpoint(
        req: CreateApprovalRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        record = container.approval_service.create_approval_request(
            tenant_id=principal.tenant_id,
            requested_by_user_id=principal.user_id,
            agent_name="communication_agent",
            action_type=req.action_type,
            target=req.target,
            payload=req.payload,
            task_id=req.task_id,
            idempotency_key=req.idempotency_key,
        )
        return {"approval": _normalize_approval(record)}

    @app.post("/api/approvals/{approval_id}/decide")
    def decide_approval_endpoint(
        approval_id: str,
        req: DecideApprovalRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        decided = container.approval_service.decide_approval(
            principal=principal,
            approval_id=approval_id,
            approve=req.approve,
            reason=req.note,
        )
        if req.approve and req.auto_execute:
            decided = container.approval_service.execute_approved_request(
                tenant_id=principal.tenant_id,
                approval_id=approval_id,
                executed_by_user_id=principal.user_id,
            )
        return {"approval": _normalize_approval(decided)}

    @app.post("/api/approvals/{approval_id}/execute")
    def execute_approval_endpoint(
        approval_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.APPROVE_ACTIONS)
        executed = container.approval_service.execute_approved_request(
            tenant_id=principal.tenant_id,
            approval_id=approval_id,
            executed_by_user_id=principal.user_id,
        )
        return {"approval": _normalize_approval(executed)}

    @app.get("/api/integrations")
    def list_integrations_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        configs = container.db.list_integrations(tenant_id=principal.tenant_id)
        sanitized = []
        for item in configs:
            cfg = dict(item.get("config", {}))
            for k in list(cfg.keys()):
                if any(s in k.lower() for s in ("password", "token", "secret", "key")):
                    cfg[k] = "[CONFIGURED_REDACTED]" if cfg[k] else ""
            sanitized.append(
                {
                    "id": item["config_id"],
                    "provider": item["provider_type"],
                    "enabled": bool(item["is_enabled"]),
                    "config": cfg,
                }
            )
        return {"integrations": sanitized}

    @app.post("/api/integrations")
    def configure_integration_endpoint(
        req: ConfigureIntegrationRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.MANAGE_INTEGRATIONS)
        if req.provider == "webhook" and req.config.get("webhook_url"):
            validate_safe_external_url(str(req.config["webhook_url"]))
        saved = container.db.upsert_integration(
            tenant_id=principal.tenant_id,
            provider_type=req.provider,
            is_enabled=req.enabled,
            config=req.config,
        )
        container.db.record_audit_event(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            action="integration.configured",
            resource_type="integration",
            resource_id=saved["config_id"],
            details={"provider": req.provider, "enabled": req.enabled},
        )
        return {
            "integration": {
                "id": saved["config_id"],
                "provider": saved["provider_type"],
                "enabled": bool(saved["is_enabled"]),
                "config": saved["config"],
            }
        }

    # ------------------------------------------------------------------
    # Usage, Token & Cost Analytics + Audit Trail
    # ------------------------------------------------------------------
    @app.get("/api/analytics/usage")
    def get_usage_analytics_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.VIEW_BILLING)
        raw = container.metering_service.get_tenant_analytics(tenant_id=principal.tenant_id)
        totals = dict(raw["totals"])
        totals["cost_usd"] = totals.get("estimated_cost_usd", 0.0)
        totals["cost_inr"] = totals.get("estimated_cost_inr", 0.0)
        by_model = [
            {
                **m,
                "calls": m.get("api_requests", 0),
                "cost_usd": m.get("estimated_cost_usd", 0.0),
                "cost_inr": m.get("estimated_cost_inr", 0.0),
            }
            for m in raw["by_model"]
        ]
        by_agent = [
            {
                **a,
                "calls": a.get("api_requests", 0),
                "cost_usd": a.get("estimated_cost_usd", 0.0),
                "cost_inr": a.get("estimated_cost_inr", 0.0),
            }
            for a in raw["by_agent"]
        ]
        return {
            **raw,
            "monthly_budget_usd": 500.0,
            "totals": totals,
            "by_model": by_model,
            "by_agent": by_agent,
            "alerts": [{"message": msg} for msg in raw.get("spending_alerts", [])],
        }

    @app.get("/api/audit-events")
    def list_audit_events_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.VIEW_BILLING)
        events = [
            {
                **_normalize_record(a, "audit_id"),
                "event_type": a["action"],
                "actor_user_id": a.get("user_id") or "system",
            }
            for a in container.db.list_audit_events(tenant_id=principal.tenant_id)
        ]
        return {"audit_events": events}

    # ------------------------------------------------------------------
    # Frontend Dashboard Static Assets & Entrypoint
    # ------------------------------------------------------------------
    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard() -> Any:
        index_path = FRONTEND_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return HTMLResponse("<h1>TAMYIZ Multi-Agent Intelligence Platform API</h1>")

    return app


app = create_app()
