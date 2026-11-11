# Tamyiz Multi-Agent Intelligence System

An intelligent multi-agent AI platform built with **Python**, **Google's official Agent Development Kit (`google-adk`)**, and **Gemini models**, featuring **dynamic task routing**, **permission-gated tool selection**, and **configurable Gemini model routing with fallbacks**.

## Architecture

```
User Request (Terminal CLI)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│               Intelligent Task Router                     │  tamyiz/router.py
│  • Detects Category (8 types) & Complexity                │  tamyiz/model_router.py
│  • Selects Minimal Specialist Agents & Execution Mode     │  tamyiz/tools_registry.py
│  • Routes Gemini Model Tier (Fast / Flash / Pro + Fallback│
│  • Assigns Only Required Tools per Agent                  │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────┐
│                    Coordinator Agent                      │  tamyiz/agents/coordinator.py
│           (`tamyiz_coordinator` — LlmAgent)               │
└──┬───────────────┬───────────────┬──────────────┬─────────┘
   │               │               │              │
   ▼               ▼               ▼              ▼
┌──────────┐ ┌──────────┐ ┌──────────────┐ ┌─────────────────────────┐
│ Research │ │ Analysis │ │Report Writer │ │ Extensible Specialists  │
│  Agent   │ │  Agent   │ │    Agent     │ │ • coding_agent          │
└──────────┘ └──────────┘ └──────────────┘ │ • document_agent        │
                                           │ • data_analyst_agent    │
                                           │ • fact_checker_agent    │
                                           └─────────────────────────┘
```

### Key Capabilities

1. **Intelligent Task Router** (`tamyiz/router.py`):
   - Classifies requests into 8 categories: `Web research`, `Business analysis`, `Data analysis`, `Mathematical calculations`, `Document and PDF analysis`, `Coding and debugging`, `Content generation`, and `General questions`.
   - Chooses `direct`, `single_specialist`, `sequential`, or `parallel` execution modes and avoids unnecessary agent/tool calls.

2. **Dynamic Tool Registry & Safety Guardrails** (`tamyiz/tools_registry.py` & `tamyiz/callbacks.py`):
   - Registered tools with input validation and permission levels (`read_only`, `sandboxed_execution`, `requires_approval`):
     - `google_search` (ADK `GoogleSearchTool`)
     - `url_context` (ADK `UrlContextTool`)
     - `google_maps` (ADK `GoogleMapsGroundingTool`)
     - `python_code_execution` (`execute_python_code` — isolated subprocess with timeout and secret scrubbing)
     - `document_pdf_reader` (`read_project_document` — restricted to authorized project directories)
     - `file_search` (`search_project_files` — restricted to authorized project directories)
     - `database_query` (`query_sqlite_readonly` — read-only `SELECT` validation)
     - `consequential_action` (`perform_consequential_action` — gated by mandatory human approval via ADK `before_tool_callback`)

3. **Dynamic Gemini Model Routing & Fallbacks** (`tamyiz/model_router.py` & `config.py`):
   - Configurable via environment variables (`TAMYIZ_MODEL_FAST`, `TAMYIZ_MODEL_ROUTINE`, `TAMYIZ_MODEL_PRO`, `TAMYIZ_MODEL_CODING`, `TAMYIZ_MODEL_REVIEW`, `TAMYIZ_FALLBACK_MODELS`).
   - Checks model availability and automatically falls back through `TAMYIZ_FALLBACK_MODELS` on unavailable models (`404`), quota limits (`429`), or service errors (`503`).

4. **Execution Transparency** (`tamyiz/runner.py` & `main.py`):
   - Displays detected category, complexity, execution mode, selected agents, selected Gemini models, selected tools, concise selection reasons, actual tool execution status, grounded source URLs, and fallback/error records.

## Running Tests

```bash
cd /Users/sahil/AGENTS/tamyiz_multi_agent_system
.venv/bin/python -W default -m unittest discover -s tests -v
```

## Running the CLI

```bash
cd /Users/sahil/AGENTS/tamyiz_multi_agent_system
cp .env.example .env
# Add GOOGLE_API_KEY to .env
.venv/bin/python main.py --demo --show-stages
```
