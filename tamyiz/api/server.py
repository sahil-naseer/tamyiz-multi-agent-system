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
    Form,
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

from config import ConfigurationError, PROJECT_ROOT, TamyizSettings, get_settings
from tamyiz.agents.specialists import SpecialistRegistry
from tamyiz.auth.security import (
    AuthenticatedPrincipal,
    AuthenticationError,
    AuthorizationError,
    Permission,
    Role,
    SlidingWindowRateLimiter,
    TokenService,
    detect_prompt_injection,
    hash_password,
    validate_safe_external_url,
    verify_password,
)
from tamyiz.db.database import PlatformDatabase, TenantAccessDeniedError
from tamyiz.governance.approval_service import ApprovalError, ApprovalService
from tamyiz.knowledge.rag_service import KnowledgeBaseService
from tamyiz.model_router import ModelRouter
from tamyiz.monitoring.metering import ModelPricingRegistry, UsageMeteringService, UsageTurnRecord
from tamyiz.router import TaskRouter
from tamyiz.runner import run_tamyiz_task_async
from tamyiz.tools_registry import ToolRegistry

FRONTEND_DIR = PROJECT_ROOT / "tamyiz" / "frontend"


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------
class RegisterTenantRequest(BaseModel):
    tenant_name: str = Field(..., min_length=2, max_length=120)
    tenant_slug: str = Field(..., min_length=2, max_length=64)
    admin_email: str = Field(..., min_length=5, max_length=160)
    admin_name: str = Field(..., min_length=2, max_length=120)
    admin_password: str = Field(..., min_length=8, max_length=128)
    monthly_budget_usd: float = Field(default=100.0, gt=0)


class LoginRequest(BaseModel):
    email: str
    password: str
    tenant_slug: str | None = None


class CreateTenantRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    slug: str = Field(..., min_length=2, max_length=64)
    plan_tier: str = Field(default="enterprise")
    monthly_budget_usd: float = Field(default=250.0, gt=0)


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
        self.settings = settings or get_settings()
        self.db = db or PlatformDatabase(self.settings.database_path)
        self.db.initialize()
        self.token_service = TokenService(
            secret_key=self.settings.jwt_secret_key,
            ttl_minutes=self.settings.access_token_ttl_minutes,
        )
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
            storage_dir=self.settings.uploads_dir,
        )
        self.approval_service = ApprovalService(
            db=self.db,
            settings=self.settings,
        )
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
            monthly_budget_usd=500.0,
            settings={"default_currency": "USD", "secondary_currency": "INR"},
        )
        tid = tenant["id"]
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
                admin_user_id = user["id"]

        # Seed a default company knowledge base with an initial architecture brief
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
            "Standard enterprise workspaces include a $500.00 USD (₹41,750 INR) monthly token budget "
            "with automated alerts at 80% utilization."
        )
        self.knowledge_service.ingest_document(
            tenant_id=tid,
            knowledge_base_id=kb["id"],
            filename="tamyiz_governance_policy_2026.txt",
            raw_bytes=sample_doc.encode("utf-8"),
            mime_type="text/plain",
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
        allow_origins=container.settings.cors_Allowed_origins
        if hasattr(container.settings, "cors_Allowed_origins")
        else list(container.settings.cors_allowed_origins),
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

    # ------------------------------------------------------------------
    # Auth Dependencies
    # ------------------------------------------------------------------
    def get_current_principal(
        request: Request,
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
        principal = container.token_service.verify_access_token(token_str)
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
            "available_models_count": len(model_router.available_models),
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
            monthly_budget_usd=req.monthly_budget_usd,
        )
        user = container.db.create_user(
            tenant_id=tenant["id"],
            email=req.admin_email,
            full_name=req.admin_name,
            password_hash=hash_password(req.admin_password),
            role=Role.ORG_ADMIN.value,
        )
        principal = AuthenticatedPrincipal(
            user_id=user["id"],
            tenant_id=tenant["id"],
            email=user["email"],
            full_name=user["full_name"],
            role=Role.ORG_ADMIN,
        )
        token = container.token_service.create_access_token(principal)
        container.db.record_audit_event(
            tenant_id=tenant["id"],
            actor_user_id=user["id"],
            event_type="tenant.registered",
            resource_type="tenant",
            resource_id=tenant["id"],
            details={"slug": tenant["slug"], "admin_email": user["email"]},
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": user,
            "tenant": tenant,
        }

    @app.post("/api/auth/login")
    def login(req: LoginRequest, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        container.rate_limiter.check(f"login:{client_ip}:{req.email.lower().strip()}")
        user = container.db.get_user_by_email(req.email, tenant_slug=req.tenant_slug)
        if user is None or not verify_password(req.password, user["password_hash"]):
            raise AuthenticationError("Invalid email or password.")
        if user.get("status") != "active":
            raise AuthenticationError("User account is disabled.")
        tenant = container.db.get_tenant(user["tenant_id"])
        if tenant is None or tenant.get("status") != "active":
            raise AuthenticationError("Organization workspace is suspended or inactive.")

        principal = AuthenticatedPrincipal(
            user_id=user["id"],
            tenant_id=user["tenant_id"],
            email=user["email"],
            full_name=user["full_name"],
            role=Role(user["role"]),
        )
        token = container.token_service.create_access_token(principal)
        container.db.record_audit_event(
            tenant_id=user["tenant_id"],
            actor_user_id=user["id"],
            event_type="auth.login",
            resource_type="user",
            resource_id=user["id"],
            details={"email": user["email"], "role": user["role"]},
        )
        safe_user = {k: v for k, v in user.items() if k != "password_hash"}
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": safe_user,
            "tenant": tenant,
        }

    @app.get("/api/auth/me")
    def get_me(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        tenant = container.db.get_tenant(principal.tenant_id)
        from tamyiz.auth.security import ROLE_PERMISSIONS

        return {
            "user": {
                "id": principal.user_id,
                "tenant_id": principal.tenant_id,
                "email": principal.email,
                "full_name": principal.full_name,
                "role": principal.role.value,
            },
            "tenant": tenant,
            "permissions": [p.value for p in sorted(ROLE_PERMISSIONS.get(principal.role, set()), key=lambda x: x.value)],
        }

    # ------------------------------------------------------------------
    # Organization & User Management (RBAC Protected)
    # ------------------------------------------------------------------
    @app.get("/api/tenants")
    def list_tenants(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        if principal.role == Role.PLATFORM_ADMIN:
            return {"tenants": container.db.list_tenants()}
        tenant = container.db.get_tenant(principal.tenant_id)
        return {"tenants": [tenant] if tenant else []}

    @app.post("/api/tenants", status_code=status.HTTP_201_CREATED)
    def create_tenant_endpoint(
        req: CreateTenantRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.PLATFORM_ADMINISTRATION)
        tenant = container.db.create_tenant(
            name=req.name,
            slug=req.slug,
            plan_tier=req.plan_tier,
            monthly_budget_usd=req.monthly_budget_usd,
        )
        container.db.record_audit_event(
            tenant_id=principal.tenant_id,
            actor_user_id=principal.user_id,
            event_type="platform.tenant_created",
            resource_type="tenant",
            resource_id=tenant["id"],
            details={"name": req.name, "slug": req.slug},
        )
        return {"tenant": tenant}

    @app.get("/api/users")
    def list_tenant_users(
        tenant_id: str | None = Query(default=None),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        target_tid = tenant_id or principal.tenant_id
        principal.assert_tenant_access(target_tid)
        return {"users": container.db.list_users(target_tid)}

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
            actor_user_id=principal.user_id,
            event_type="user.created",
            resource_type="user",
            resource_id=user["id"],
            details={"email": user["email"], "role": user["role"]},
        )
        return {"user": user}

    # ------------------------------------------------------------------
    # Conversations & Persistent Memory
    # ------------------------------------------------------------------
    @app.get("/api/conversations")
    def list_conversations(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        return {"conversations": container.db.list_conversations(principal.tenant_id)}

    @app.post("/api/conversations", status_code=status.HTTP_201_CREATED)
    def create_conversation(
        req: CreateConversationRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        conv = container.db.create_conversation(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            title=req.title,
            memory_enabled=req.memory_enabled,
            retention_days=req.retention_days,
        )
        return {"conversation": conv}

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation_detail(
        conversation_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        conv = container.db.get_conversation(principal.tenant_id, conversation_id)
        messages = container.db.list_messages(principal.tenant_id, conversation_id)
        return {"conversation": conv, "messages": messages}

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation_endpoint(
        conversation_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        container.db.delete_conversation(principal.tenant_id, conversation_id)
        container.db.record_audit_event(
            tenant_id=principal.tenant_id,
            actor_user_id=principal.user_id,
            event_type="conversation.deleted",
            resource_type="conversation",
            resource_id=conversation_id,
        )
        return {"status": "deleted", "conversation_id": conversation_id}

    # ------------------------------------------------------------------
    # Tasks, Background Execution & Live SSE Progress Streaming
    # ------------------------------------------------------------------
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
        """Executes a task with RAG context, conversation memory, ADK routing, and metering."""
        started = time.perf_counter()
        router = TaskRouter(ModelRouter(container.settings))
        decision = router.route(prompt)

        # Estimate initial remaining seconds from historical average
        avg_sec = container.metering_service.estimate_remaining_seconds(
            tenant_id=tenant_id,
            task_category=decision.category.value,
            elapsed_seconds=0.0,
        )
        container.db.update_task_progress(
            tenant_id=tenant_id,
            task_id=task_id,
            status="RUNNING",
            task_category=decision.category.value,
            complexity=decision.complexity.value,
            execution_mode=decision.execution_mode.value,
            current_stage="Classified task & initialized routing plan",
            active_agent="tamyiz_coordinator",
            progress_pct=15,
            estimated_remaining_seconds=avg_sec,
            routing_decision={
                "category": decision.category.value,
                "complexity": decision.complexity.value,
                "execution_mode": decision.execution_mode.value,
                "selected_agents": decision.selected_agents,
                "selected_tools": decision.all_selected_tools,
                "agent_models": decision.agent_model_names,
                "reasons": decision.reasons,
            },
            progress_event={
                "stage": "routing_complete",
                "category": decision.category.value,
                "selected_agents": decision.selected_agents,
                "selected_tools": decision.all_selected_tools,
            },
        )

        # Build enriched prompt with conversation memory + RAG context if available
        enriched_sections: list[str] = []
        if conversation_id:
            conv = container.db.get_conversation(tenant_id, conversation_id)
            if conv.get("memory_enabled"):
                recent_msgs = container.db.list_messages(tenant_id, conversation_id)[-6:]
                if recent_msgs:
                    history_lines = [
                        f"- {m['role'].upper()}: {m['content'][:400]}" for m in recent_msgs
                    ]
                    enriched_sections.append(
                        "CONVERSATION MEMORY CONTEXT:\n" + "\n".join(history_lines)
                    )

        rag_citations: list[dict[str, Any]] = []
        if knowledge_base_id or any(
            k in prompt.lower() for k in ("knowledge base", "company policy", "governance", "sla")
        ):
            chunks = container.knowledge_service.retrieve(
                tenant_id=tenant_id,
                query=prompt,
                knowledge_base_id=knowledge_base_id,
                top_k=4,
            )
            if chunks:
                rag_citations = [
                    {
                        "document_id": c.document_id,
                        "filename": c.filename,
                        "chunk_index": c.chunk_index,
                        "similarity": c.similarity,
                        "page_or_section": c.page_or_section,
                    }
                    for c in chunks
                ]
                enriched_sections.append(
                    container.knowledge_service.format_retrieval_context(chunks)
                )
                container.db.update_task_progress(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    current_stage=f"Retrieved {len(chunks)} relevant chunks from tenant Knowledge Base",
                    active_agent="knowledge_agent",
                    progress_pct=35,
                    progress_event={
                        "stage": "rag_retrieval",
                        "chunks_retrieved": len(chunks),
                        "citations": rag_citations,
                    },
                )

        # Check if task was cancelled before model execution
        current_task = container.db.get_task(tenant_id, task_id)
        if current_task["status"] == "CANCELLED":
            return current_task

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
                container.db.update_task_progress(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    current_stage="Executing Google ADK multi-agent pipeline",
                    active_agent=decision.selected_agents[0]
                    if decision.selected_agents
                    else "tamyiz_coordinator",
                    progress_pct=60,
                    estimated_remaining_seconds=container.metering_service.estimate_remaining_seconds(
                        tenant_id=tenant_id,
                        task_category=decision.category.value,
                        elapsed_seconds=time.perf_counter() - started,
                    ),
                    progress_event={
                        "stage": "adk_execution_started",
                        "agents": ["tamyiz_coordinator"] + decision.selected_agents,
                    },
                )
                result = await run_tamyiz_task_async(
                    full_prompt,
                    settings=container.settings,
                    approve_consequential_actions=approve_consequential_actions,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                usage_summary = container.metering_service.record_task_turns(
                    tenant_id=tenant_id,
                    user_id=user_id,
                    task_id=task_id,
                    turns=[
                        UsageTurnRecord(
                            agent_name=t["agent_name"],
                            model_name=t["model_name"],
                            input_tokens=t["input_tokens"],
                            output_tokens=t["output_tokens"],
                            cached_tokens=t["cached_tokens"],
                            total_tokens=t["total_tokens"],
                            latency_ms=t["latency_ms"],
                            is_estimated=t.get("is_estimated", False),
                        )
                        for t in result.usage_turns
                    ],
                )
                container.db.update_task_progress(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    status="COMPLETED",
                    current_stage="Completed",
                    active_agent="tamyiz_coordinator",
                    progress_pct=100,
                    estimated_remaining_seconds=0.0,
                    executed_agents=result.executed_agents,
                    executed_tools=result.executed_tools,
                    intermediate_outputs={
                        "research_findings": result.research_findings,
                        "analysis_results": result.analysis_results,
                        "specialist_outputs": result.specialist_outputs,
                        "rag_citations": rag_citations,
                    },
                    final_report=result.final_report,
                    input_tokens=usage_summary["input_tokens"],
                    output_tokens=usage_summary["output_tokens"],
                    cached_tokens=usage_summary["cached_tokens"],
                    total_tokens=usage_summary["total_tokens"],
                    estimated_cost_usd=usage_summary["cost_usd"],
                    estimated_cost_inr=usage_summary["cost_inr"],
                    duration_ms=round(elapsed_ms, 2),
                    progress_event={
                        "stage": "completed",
                        "executed_agents": result.executed_agents,
                        "executed_tools": result.executed_tools,
                        "total_tokens": usage_summary["total_tokens"],
                        "cost_usd": usage_summary["cost_usd"],
                    },
                )
            except Exception as exc:
                container.db.update_task_progress(
                    tenant_id=tenant_id,
                    task_id=task_id,
                    status="FAILED",
                    current_stage="Execution failed",
                    progress_pct=100,
                    estimated_remaining_seconds=0.0,
                    error_message=str(exc),
                    duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    progress_event={"stage": "failed", "error": str(exc)},
                )
        else:
            # Offline deterministic preview fallback when GOOGLE_API_KEY is not set in local dev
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
                    f"- **{c['filename']}** (chunk #{c['chunk_index']}, similarity={c['similarity']})"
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
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            container.db.update_task_progress(
                tenant_id=tenant_id,
                task_id=task_id,
                status="COMPLETED",
                current_stage="Completed (Offline Preview Mode)",
                active_agent="tamyiz_coordinator",
                progress_pct=100,
                estimated_remaining_seconds=0.0,
                executed_agents=["tamyiz_coordinator"] + decision.selected_agents,
                executed_tools=executed_tools,
                intermediate_outputs={"rag_citations": rag_citations},
                final_report=report_text,
                duration_ms=round(elapsed_ms, 2),
                progress_event={"stage": "completed_offline_preview"},
            )

        updated_task = container.db.get_task(tenant_id, task_id)
        if conversation_id and updated_task.get("final_report"):
            container.db.add_message(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                role="user",
                content=prompt,
                agent_name="user",
            )
            container.db.add_message(
                tenant_id=tenant_id,
                conversation_id=conversation_id,
                role="assistant",
                content=updated_task["final_report"],
                agent_name="tamyiz_coordinator",
                model_name=decision.agent_model_names.get("tamyiz_coordinator", ""),
                citations=rag_citations,
                token_usage={
                    "input_tokens": updated_task.get("input_tokens", 0),
                    "output_tokens": updated_task.get("output_tokens", 0),
                    "total_tokens": updated_task.get("total_tokens", 0),
                    "cost_usd": updated_task.get("estimated_cost_usd", 0.0),
                },
            )
        return updated_task

    @app.get("/api/tasks")
    def list_tasks_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        return {"tasks": container.db.list_tasks(principal.tenant_id)}

    @app.post("/api/tasks", status_code=status.HTTP_201_CREATED)
    async def submit_task(
        req: CreateTaskRequest,
        background_tasks: BackgroundTasks,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.RUN_TASKS)
        inj = detect_prompt_injection(req.prompt)
        router = TaskRouter(ModelRouter(container.settings))
        decision = router.route(req.prompt)

        task_record = container.db.create_task(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            prompt=req.prompt,
            conversation_id=req.conversation_id,
            task_category=decision.category.value,
            complexity=decision.complexity.value,
            execution_mode=decision.execution_mode.value,
            routing_decision={
                "category": decision.category.value,
                "complexity": decision.complexity.value,
                "execution_mode": decision.execution_mode.value,
                "selected_agents": decision.selected_agents,
                "selected_tools": decision.all_selected_tools,
                "agent_models": decision.agent_model_names,
                "reasons": decision.reasons,
                "prompt_injection_scan": inj,
            },
        )
        if req.run_in_background:
            background_tasks.add_task(
                _execute_task_pipeline,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                task_id=task_record["id"],
                prompt=req.prompt,
                conversation_id=req.conversation_id,
                knowledge_base_id=req.knowledge_base_id,
                approve_consequential_actions=req.approve_consequential_actions,
            )
            return {"task": task_record}

        completed_task = await _execute_task_pipeline(
            tenant_id=principal.tenant_id,
            user_id=principal.user_id,
            task_id=task_record["id"],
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
        return {"task": container.db.get_task(principal.tenant_id, task_id)}

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task_endpoint(
        task_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        task = container.db.get_task(principal.tenant_id, task_id)
        if task["status"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            return {"task": task}
        updated = container.db.update_task_progress(
            tenant_id=principal.tenant_id,
            task_id=task_id,
            status="CANCELLED",
            current_stage="Cancelled by user",
            progress_pct=100,
            estimated_remaining_seconds=0.0,
            progress_event={"stage": "cancelled", "actor_user_id": principal.user_id},
        )
        return {"task": updated}

    @app.get("/api/tasks/{task_id}/stream")
    async def stream_task_progress(
        task_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> StreamingResponse:
        # Verify tenant ownership upfront
        _ = container.db.get_task(principal.tenant_id, task_id)

        async def event_generator() -> Any:
            terminal_states = {"COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"}
            for _ in range(120):
                snapshot = container.db.get_task(principal.tenant_id, task_id)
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
        return {
            "knowledge_bases": container.knowledge_service.list_knowledge_bases(
                principal.tenant_id
            )
        }

    @app.post("/api/knowledge-bases", status_code=status.HTTP_201_CREATED)
    def create_knowledge_base_endpoint(
        req: CreateKnowledgeBaseRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.MANAGE_KNOWLEDGE_BASE)
        kb = container.knowledge_service.create_knowledge_base(
            tenant_id=principal.tenant_id,
            name=req.name,
            description=req.description,
            created_by=principal.user_id,
        )
        return {"knowledge_base": kb}

    @app.get("/api/knowledge-bases/{kb_id}/documents")
    def list_kb_documents(
        kb_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        _ = container.db.get_knowledge_base(principal.tenant_id, kb_id)
        return {
            "documents": container.knowledge_service.list_documents(
                principal.tenant_id, kb_id
            )
        }

    @app.post("/api/knowledge-bases/{kb_id}/documents/text", status_code=status.HTTP_201_CREATED)
    def ingest_text_document(
        kb_id: str,
        req: IngestTextDocumentRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.UPLOAD_DOCUMENTS)
        doc = container.knowledge_service.ingest_document(
            tenant_id=principal.tenant_id,
            knowledge_base_id=kb_id,
            filename=req.filename,
            raw_bytes=req.content.encode("utf-8"),
            mime_type=req.mime_type,
        )
        return {"document": doc}

    @app.post("/api/knowledge-bases/{kb_id}/documents/upload", status_code=status.HTTP_201_CREATED)
    async def upload_file_document(
        kb_id: str,
        file: UploadFile = File(...),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.UPLOAD_DOCUMENTS)
        raw_bytes = await file.read()
        doc = container.knowledge_service.ingest_document(
            tenant_id=principal.tenant_id,
            knowledge_base_id=kb_id,
            filename=file.filename or "uploaded_document.txt",
            raw_bytes=raw_bytes,
            mime_type=file.content_type or "application/octet-stream",
        )
        return {"document": doc}

    @app.delete("/api/documents/{document_id}")
    def delete_document_endpoint(
        document_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.MANAGE_KNOWLEDGE_BASE)
        container.knowledge_service.delete_document(principal.tenant_id, document_id)
        return {"status": "deleted", "document_id": document_id}

    @app.post("/api/knowledge-bases/retrieve")
    def retrieve_knowledge_endpoint(
        req: RetrieveKnowledgeRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        chunks = container.knowledge_service.retrieve(
            tenant_id=principal.tenant_id,
            query=req.query,
            knowledge_base_id=req.knowledge_base_id,
            top_k=req.top_k,
        )
        return {
            "query": req.query,
            "results": [
                {
                    "chunk_id": c.chunk_id,
                    "document_id": c.document_id,
                    "filename": c.filename,
                    "chunk_index": c.chunk_index,
                    "content": c.content,
                    "safe_wrapped_content": c.safe_wrapped_content,
                    "similarity": c.similarity,
                    "page_or_section": c.page_or_section,
                    "injection_warning": c.injection_warning,
                }
                for c in chunks
            ],
            "formatted_context": container.knowledge_service.format_retrieval_context(chunks),
        }

    # ------------------------------------------------------------------
    # Human-in-the-Loop Approval Center & External Integrations
    # ------------------------------------------------------------------
    @app.get("/api/approvals")
    def list_approvals_endpoint(
        status_filter: str | None = Query(default=None),
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        return {
            "approvals": container.approval_service.list_requests(
                principal.tenant_id, status=status_filter
            )
        }

    @app.post("/api/approvals", status_code=status.HTTP_201_CREATED)
    def create_approval_endpoint(
        req: CreateApprovalRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        record = container.approval_service.request_approval(
            tenant_id=principal.tenant_id,
            requested_by_user_id=principal.user_id,
            action_type=req.action_type,
            target=req.target,
            payload=req.payload,
            task_id=req.task_id,
            idempotency_key=req.idempotency_key,
        )
        return {"approval": record}

    @app.post("/api/approvals/{approval_id}/decide")
    def decide_approval_endpoint(
        approval_id: str,
        req: DecideApprovalRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        decided = container.approval_service.decide(
            principal=principal,
            approval_id=approval_id,
            approve=req.approve,
            note=req.note,
        )
        if req.approve and req.auto_execute:
            decided = container.approval_service.execute_approved_action(
                tenant_id=principal.tenant_id,
                approval_id=approval_id,
                actor_user_id=principal.user_id,
            )
        return {"approval": decided}

    @app.post("/api/approvals/{approval_id}/execute")
    def execute_approval_endpoint(
        approval_id: str,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.APPROVE_ACTIONS)
        executed = container.approval_service.execute_approved_action(
            tenant_id=principal.tenant_id,
            approval_id=approval_id,
            actor_user_id=principal.user_id,
        )
        return {"approval": executed}

    @app.get("/api/integrations")
    def list_integrations_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        configs = container.db.list_integrations(principal.tenant_id)
        # Redact any secret fields from config display
        sanitized = []
        for item in configs:
            cfg = dict(item.get("config", {}))
            for k in list(cfg.keys()):
                if any(s in k.lower() for s in ("password", "token", "secret", "key")):
                    cfg[k] = "[CONFIGURED_REDACTED]" if cfg[k] else ""
            sanitized.append({**item, "config": cfg})
        return {"integrations": sanitized}

    @app.post("/api/integrations")
    def configure_integration_endpoint(
        req: ConfigureIntegrationRequest,
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.CONFIGURE_INTEGRATIONS)
        if req.provider == "webhook" and req.config.get("webhook_url"):
            validate_safe_external_url(str(req.config["webhook_url"]))
        saved = container.db.upsert_integration(
            tenant_id=principal.tenant_id,
            provider=req.provider,
            enabled=req.enabled,
            config=req.config,
        )
        container.db.record_audit_event(
            tenant_id=principal.tenant_id,
            actor_user_id=principal.user_id,
            event_type="integration.configured",
            resource_type="integration",
            resource_id=saved["id"],
            details={"provider": req.provider, "enabled": req.enabled},
        )
        return {"integration": saved}

    # ------------------------------------------------------------------
    # Usage, Token & Cost Analytics + Audit Trail
    # ------------------------------------------------------------------
    @app.get("/api/analytics/usage")
    def get_usage_analytics_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.VIEW_USAGE_COSTS)
        return container.metering_service.get_tenant_analytics(principal.tenant_id)

    @app.get("/api/audit-events")
    def list_audit_events_endpoint(
        principal: AuthenticatedPrincipal = Depends(get_current_principal),
    ) -> dict[str, Any]:
        principal.require_permission(Permission.VIEW_AUDIT_LOGS)
        return {"audit_events": container.db.list_audit_events(principal.tenant_id)}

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
