<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/header-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/readme/header-light.svg" />
  <img src=".github/readme/header-light.svg" width="100%" alt="TAMYIZ Multi-Agent System: Ten Google ADK specialist agents behind a FastAPI server." />
</picture>

<p align="center">
  <img src="https://img.shields.io/badge/Python-0b1020?style=flat-square&logo=python&logoColor=38bdf8" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-0b1020?style=flat-square&logo=fastapi&logoColor=38bdf8" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Google_ADK-0b1020?style=flat-square&logo=google&logoColor=38bdf8" alt="Google ADK" />
  <img src="https://img.shields.io/badge/Gemini-0b1020?style=flat-square&logo=googlegemini&logoColor=38bdf8" alt="Gemini" />
  <img src="https://img.shields.io/badge/SQLite-0b1020?style=flat-square&logo=sqlite&logoColor=38bdf8" alt="SQLite" />
  <img src="https://img.shields.io/badge/4--Tier_RBAC-131b31?style=flat-square" alt="4-Tier RBAC" />
  <img src="https://img.shields.io/badge/Status-Learning_Prototype-38bdf8?style=flat-square&labelColor=0b1020" alt="Learning Prototype" />
</p>

# Tamyiz multi-agent system

A prototype for exploring multi-agent systems: specialist agents built with Google ADK and Gemini, a FastAPI backend, tenant separation, human approval for outbound actions, and usage tracking.

---

## 1. Architecture Overview

```mermaid
flowchart TB
  U[User / Tenant Client] --> API[FastAPI + 4-Tier RBAC + Rate Limiter]
  API --> DB[(SQLite PlatformDatabase<br/>Strict tenant_id Scoping)]
  API --> COORD[tamyiz_coordinator<br/>Root Orchestrator]
  COORD --> SPEC[10 Specialist Agents<br/>research · knowledge · analysis · report · coding<br/>document · data_analyst · fact_checker · execution · comm]
  SPEC --> HITL{Outbound Action?}
  HITL -- No --> RES[Response + Usage Metering + Audit Event]
  HITL -- Yes --> APP[Human Approval Queue<br/>manager / org_admin]
  APP -- Approved --> EXT[Email / WhatsApp / Webhook Adapters]
```

- **Coordinator & 10 Specialist Agents (`google-adk`)**:
  - `tamyiz_coordinator` (Root Orchestrator)
  - `research_agent` (Live Google Search, URL Context, Google Maps grounding)
  - `knowledge_agent` (Tenant-isolated RAG retrieval with `<untrusted_data>` prompt-injection shields)
  - `analysis_agent` (Strategic, competitor, risk, and synthesis evaluation)
  - `report_writer_agent` (Citation-backed executive report generation)
  - `coding_agent` (Software synthesis, debugging & local Python verification)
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

### Status & Known Limits

**Status:** a learning prototype. It is not deployed.

- **Storage is SQLite.** A pgvector migration file exists, but nothing uses it.
- **Retrieval is basic.** Embeddings are hashed word and character n-grams, not a learned model.
- **Python execution is not a sandbox.** It runs only when `TAMYIZ_ENV` is `development` or `test`. Run only code you trust.
- **Without a Gemini key, replies come from a scripted offline model** used to exercise the pipeline. They are not real analysis.
- **CI is not active.** The workflow in `deploy/` is a draft that GitHub does not run.

---

## 2. Quickstart & Setup

```bash
git clone https://github.com/sahil-naseer/tamyiz-multi-agent-system.git
cd tamyiz-multi-agent-system
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# Optional: set GOOGLE_API_KEY in .env to use Gemini
```

### Run the Multi-Tenant SaaS Web Dashboard & FastAPI Server

```bash
.venv/bin/python main.py --serve --host 127.0.0.1 --port 8000
# Or directly with uvicorn:
.venv/bin/uvicorn tamyiz.api.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

With `TAMYIZ_ENV` set to `development` or `test`, the sign-in page offers demo accounts. They are never created in any other environment, and sign-in with them is refused there.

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

## 4. Cloud Run deployment (draft, untested)

Draft files: [Dockerfile](deploy/Dockerfile), [cloudrun.yaml](deploy/cloudrun.yaml), [ci_deploy.yml](deploy/ci_deploy.yml).

Any `TAMYIZ_ENV` other than `development` or `test` counts as production: startup fails unless `TAMYIZ_AUTH_SECRET_KEY` is a private value of at least 32 characters. A container's SQLite file is lost when it is replaced, so this is not ready for real data.
