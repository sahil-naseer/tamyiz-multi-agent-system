# TAMYIZ Multi-Agent Intelligence System — Phase 0 Architecture Audit

## 1. Current Architecture Discovered
- **Language & Runtime**: Python 3.14 (`tamyiz_multi_agent_system/.venv`).
- **Core Frameworks Installed**:
  - `google-adk` `2.14.0` & `google-genai` `2.34.0`
  - `fastapi` `0.162.4`, `starlette` `1.10.0`, `uvicorn` `0.54.0`, `httpx` `0.28.1`, `python-multipart` `0.0.33`
  - `pydantic` `2.14.3`, `cryptography` `50.0.2`, `Authlib` `1.9.5`, `aiosqlite` `0.22.1`, `tenacity` `9.1.4`
- **Existing Modules**:
  - `config.py`: Loads `.env`, validates `GOOGLE_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_GENAI_USE_VERTEXAI`, and defines `TamyizSettings`.
  - `tamyiz/router.py`: `TaskRouter` classifying 8 task categories, complexity (`simple`, `routine`, `complex`), and execution modes (`direct`, `single_specialist`, `sequential`, `parallel`).
  - `tamyiz/model_router.py`: `ModelRouter` mapping agent roles and complexity to configurable model tiers (`fast`, `routine`, `pro`, `coding`, `review`) with fallback chains.
  - `tamyiz/tools_registry.py`: `ToolRegistry` wrapping `google_search`, `url_context`, `google_maps`, `execute_python_code`, `read_project_document`, `search_project_files`, `query_sqlite_readonly`, and `perform_consequential_action`.
  - `tamyiz/callbacks.py`: `AgentTraceRecorder` handling `before_agent`, `after_agent`, `before_tool`, `after_tool`, `on_tool_error`, and `after_model` (`GroundingMetadata` extraction).
  - `tamyiz/agents/`: `coordinator.py`, `researcher.py`, `analyst.py`, `report_writer.py`, and `specialists.py` (`SpecialistRegistry` with `coding_agent`, `document_agent`, `data_analyst_agent`, `fact_checker_agent`).
  - `tamyiz/runner.py`: `TamyizSystemRunner` wrapping ADK `App`, `Runner`, and `InMemorySessionService`.
  - `main.py`: Terminal CLI interface.
  - `tests/test_tamyiz_system.py`: 13 unit and ADK integration tests.

## 2. Existing Working Functionality (Must Be Preserved)
- Official Google ADK `App`, `Runner`, `LlmAgent`, `AgentTool`, `FunctionTool`, and `GoogleSearchTool` integration.
- Live Google Search `GroundingMetadata` capture (`web_search_queries` and `grounding_chunks`) and propagation via ADK session state.
- 8-category `TaskRouter` and 5-tier `ModelRouter` with availability and HTTP `404`/`429`/`503` fallback handling.
- CLI (`main.py`) and all 13 existing tests in `tests/test_tamyiz_system.py`.

## 3. Missing Functionality & Gaps Identified
1. **Multi-Tenant Data & Persistence Layer**: Currently uses ephemeral `InMemorySessionService` with no persistent relational schema (`tenants`, `users`, `conversations`, `tasks`, `knowledge_bases`, `documents`, `document_chunks`, `approval_requests`, `integration_configs`, `usage_records`, `audit_events`) or database migrations.
2. **Authentication & RBAC**: No password hashing, session/token authentication, role-based access control (`platform_admin`, `org_admin`, `manager`, `standard_user`), or strict tenant isolation enforcement at the storage/API layer.
3. **Additional Required Specialist Agents**: Missing dedicated `knowledge_agent` (RAG & internal knowledge base retrieval), `execution_agent` (executes approved external operations), and `communication_agent` (prepares emails/WhatsApp messages gated by approval).
4. **Memory & RAG Knowledge Management**: Missing persistent conversation memory with retention controls, tenant-isolated document ingestion (PDF, DOCX, TXT, CSV), chunking, embedding/vector similarity retrieval (PostgreSQL + `pgvector` schema compatible with local SQLite vector fallback), and internal vs. external source attribution.
5. **Persistent Human Approval Workflow**: Currently uses an in-memory callback (`approval_callback`); needs persistent `approval_requests` with status (`PENDING`, `APPROVED`, `REJECTED`, `EXPIRED`, `EXECUTED`, `FAILED`), expiration timestamps, rejection reasons, idempotency keys, and execution audit logs.
6. **External Integration Adapters**: Missing structured, tenant-scoped Email (SMTP/API), WhatsApp (Cloud API), PostgreSQL, and custom REST API adapters with SSRF protection.
7. **Live Usage, Token & Cost Monitoring**: Currently ADK `LlmResponse.usage_metadata` (`prompt_token_count`, `candidates_token_count`, `total_token_count`, `cached_content_token_count`) is not aggregated per task/agent/model/tenant or priced in USD & INR with task token budget enforcement.
8. **FastAPI Backend & Real-Time SaaS Web Dashboard**: Missing REST/SSE API server and responsive multi-tenant web dashboard.
9. **Cloud Deployment & Migrations**: Missing SQL migration runner, `Dockerfile`, Cloud Run configuration, and CI/CD workflow.

## 4. Technical Debt & Security Gaps
- **Path & Tenant Isolation**: `ToolRegistry` currently scopes paths to `PROJECT_ROOT` globally rather than tenant-isolated storage directories (`storage/tenants/<tenant_id>/`).
- **SSRF & Prompt Injection**: URL tools and document ingestion need SSRF private-IP/metadata-endpoint blocking and untrusted-data delimiters/sanitization to defend against indirect prompt injection.
- **Dependency Conflicts**: None (`google-adk 2.14.0` coexists cleanly with `fastapi 0.162.4`, `pydantic 2.14.3`, `uvicorn 0.54.0`, and `httpx 0.28.1` in `.venv`).

## 5. Planned Modifications & New Modules

### Files to Modify (Preserving Existing Interfaces)
- `config.py` & `.env.example`: Add database URL, JWT/HMAC auth secret, USD-to-INR exchange rate, token budget limits, and tenant storage paths.
- `tamyiz/callbacks.py`: Capture actual `LlmResponse.usage_metadata` tokens per model turn (avoiding double-counting across agents) and per-agent/per-tool execution durations.
- `tamyiz/tools_registry.py`: Add tenant-scoped path isolation, SSRF protection, DOCX/CSV/spreadsheet parsing, RAG knowledge search tool, Email/WhatsApp draft & approval tools, and external API adapter tool.
- `tamyiz/agents/specialists.py` & `tamyiz/router.py`: Register `knowledge_agent`, `execution_agent`, and `communication_agent` alongside the existing agents.
- `tamyiz/runner.py`: Integrate tenant context, persistent task/usage/audit recording, token budget guardrails, cancellation, and SSE progress event streaming while keeping `run_task()` backward-compatible.
- `README.md`: Expand with full platform architecture, API, dashboard, and Cloud Run deployment docs.

### New Files to Create
- `tamyiz/db/`:
  - `migrations/001_initial_multi_tenant_schema.sql` (PostgreSQL + `pgvector` production DDL and SQLite-compatible operational tables)
  - `database.py` (Migration runner, connection manager, and tenant-scoped repository layer)
- `tamyiz/auth/`:
  - `security.py` (PBKDF2-HMAC-SHA256 password hashing, HMAC-SHA256 signed session tokens, RBAC permissions, rate limiter, prompt-injection & SSRF guards)
- `tamyiz/knowledge/`:
  - `rag_service.py` (Tenant-isolated document ingestion for PDF/DOCX/TXT/CSV, chunking, embedding generation + cosine similarity retrieval with source attribution)
- `tamyiz/governance/`:
  - `approval_service.py` (Persistent approval lifecycle: create, approve, reject, expire, idempotent execute, audit trail)
  - `integrations.py` (Configurable Email, WhatsApp, and Webhook/CRM adapters — never faking delivery when credentials are absent)
- `tamyiz/monitoring/`:
  - `metering.py` (Token usage capture from `usage_metadata`, configurable model pricing registry in USD & INR, remaining-time estimator, and tenant budget alerts)
- `tamyiz/api/`:
  - `server.py` (FastAPI backend with auth, tenant isolation, background task execution, SSE live progress stream, knowledge upload/RAG, approval center, and usage analytics endpoints)
- `tamyiz/frontend/`:
  - `index.html`, `styles.css`, `app.js` (Responsive enterprise SaaS dashboard served by FastAPI)
- `deploy/`:
  - `Dockerfile`, `cloudrun.yaml`, `.github/workflows/ci_deploy.yml`
- `tests/`:
  - `test_platform_enterprise.py` (Comprehensive tests for multi-tenant isolation, RBAC, RAG ingestion/retrieval, approval governance, token/cost metering, prompt injection/SSRF security, and FastAPI endpoints)

