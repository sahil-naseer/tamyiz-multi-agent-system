# TAMYIZ Multi-Agent Intelligence Platform (v2.0 SaaS Edition)

An enterprise-grade, multi-tenant AI agent SaaS platform built with **Google's Official Agent Development Kit (`google-adk`)**, **Gemini Models**, **FastAPI**, **Tenant-Isolated Vector RAG**, **Human-in-the-Loop Action Governance**, and **Real-Time Token & Multi-Currency (USD / INR) Cost Telemetry**.

---

## 1. Architecture Overview

- **Coordinator & 10 Specialist Agents (`google-adk`)**:
  - `tamyiz_coordinator` (Root Orchestrator)
  - `research_agent` (Live Google Search, URL Context, Google Maps grounding)
  - `knowledge_agent` (Tenant-isolated RAG retrieval with `<untrusted_data>` prompt-injection shields)
  - `analysis_agent` (Strategic, competitor, risk, and synthesis evaluation)
  - `report_writer_agent` (Citation-backed executive report generation)
  - `coding_agent` (Software synthesis, debugging & sandboxed verification)
  - `document_agent` (Local authorized PDF, DOCX, CSV, JSON, MD, TXT analysis)
  - `data_analyst_agent` (Quantitative Python calculation & read-only SQLite queries)
  - `fact_checker_agent` (Source and assumption verification)
  - `execution_agent` (Governed business operations & API execution)
  - `communication_agent` (Approval-gated outbound Email & WhatsApp preparation)
- **Multi-Tenant Isolation (`PlatformDatabase`)**:
  - Every table (`tenants`, `users`, `conversations`, `conversation_messages`, `tasks`, `knowledge_bases`, `documents`, `document_chunks`, `approval_requests`, `integration_configs`, `usage_records`, `audit_events`) enforces `tenant_id` scoping. Cross-tenant queries raise `TenantAccessDeniedError` (HTTP `403`).
- **Authentication & 4-Tier RBAC**:
  - PBKDF2-HMAC-SHA256 password hashing (260,000 iterations), HMAC-SHA256 signed stateless session tokens, sliding-window rate limiting, and granular permissions across `platform_admin`, `org_admin`, `manager`, and `standard_user`.
- **Human-in-the-Loop Governance & Honest External Integrations**:
  - Outbound Email (SMTP), WhatsApp Cloud API, and Webhook/CRM actions require explicit `manager` or `org_admin` approval (`PENDING` -> `APPROVED` -> `EXECUTED` / `APPROVED_NOT_CONFIGURED`). Unconfigured adapters honestly report `not_configured` and never fake delivery.

---

## 2. Quickstart & Setup

```bash
cd /Users/sahil/AGENTS/tamyiz_multi_agent_system
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_gemini_api_key>
```

### Run the Multi-Tenant SaaS Web Dashboard & FastAPI Server

```bash
.venv/bin/python main.py --serve --host 127.0.0.1 --port 8000
# Or directly with uvicorn:
.venv/bin/uvicorn tamyiz.api.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

**Seeded Local Demo Accounts (`tamyiz-enterprise-hq`)**:
| Role | Email | Password |
| :--- | :--- | :--- |
| `platform_admin` | `admin@tamyiz.local` | `TamyizAdmin!2026` |
| `org_admin` | `org@tamyiz.local` | `TamyizOrg!2026` |
| `manager` | `manager@tamyiz.local` | `TamyizMgr!2026` |
| `standard_user` | `analyst@tamyiz.local` | `TamyizUser!2026` |

### Run the Terminal CLI

```bash
# Single task with intermediate stage inspection and Markdown export
.venv/bin/python main.py --task "Calculate 450 * 12 + 380 and explain the result" --show-stages --save

# Interactive CLI loop
.venv/bin/python main.py
```

---

## 3. Running Automated Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

---

## 4. Cloud Run Deployment

See [deploy/Dockerfile](deploy/Dockerfile), [deploy/cloudrun.yaml](deploy/cloudrun.yaml), and [.github/workflows/ci_deploy.yml](.github/workflows/ci_deploy.yml).
