"""Comprehensive ADK unit and integration tests for Tamyiz routing, tools, models, and safety."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any, AsyncGenerator
from unittest.mock import patch

from google.adk.models.base_llm import BaseLlm, LlmCapabilities
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.google_search_tool import GoogleSearchTool
from google.genai import types

from config import (
    ConfigurationError,
    PROJECT_ROOT,
    TamyizSettings,
    load_settings,
    validate_credentials,
)
from tamyiz.callbacks import SearchExecutionEvent
from tamyiz.model_router import ModelRouter, ModelTier
from tamyiz.router import ExecutionMode, TaskCategory, TaskComplexity, TaskRouter
from tamyiz.runner import TamyizExecutionError, TamyizSystemRunner
from tamyiz.tools_registry import SecurityViolationError, ToolRegistry


class ScriptedAdkTestLlm(BaseLlm):
    """Official ADK BaseLlm subclass driving multi-category Runner, AgentTool, and FunctionTool tests."""

    recorded_requests: list[dict[str, Any]] = []
    fail_on_agent: str | None = None

    @property
    def capabilities(self) -> LlmCapabilities:
        return LlmCapabilities(output_schema_and_tools=True)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_instruction = str(llm_request.config.system_instruction or "")
        configured_tools = list(llm_request.config.tools or [])
        has_google_search_tool = any(
            getattr(t, "google_search", None) is not None for t in configured_tools
        )

        user_texts = [
            part.text
            for content in (llm_request.contents or [])
            for part in (content.parts or [])
            if getattr(part, "text", None)
        ]
        combined_user_text = " ".join(user_texts)

        called_fn_responses = [
            (part.function_response.name, part.function_response.response)
            for content in (llm_request.contents or [])
            for part in (content.parts or [])
            if part.function_response is not None and part.function_response.name
        ]
        called_names = [name for name, _ in called_fn_responses]

        if self.fail_on_agent and self.fail_on_agent in sys_instruction:
            yield LlmResponse(
                error_code="500",
                error_message="Simulated model failure",
            )
            return

        # ------------------------------------------------------------------
        # 1. COORDINATOR AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Coordinator Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "tamyiz_coordinator",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            # Direct mode (no specialist tools)
            if "No external tools or specialist agents are required" in sys_instruction:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text="Direct Answer: TCP is connection-oriented while UDP is connectionless."
                            )
                        ],
                    )
                )
                return

            # Single-specialist or custom routed chain
            for candidate_agent in (
                "data_analyst_agent",
                "coding_agent",
                "document_agent",
                "research_agent",
                "analysis_agent",
                "report_writer_agent",
            ):
                if (
                    f"`{candidate_agent}`" in sys_instruction
                    and candidate_agent not in called_names
                ):
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name=candidate_agent,
                                    args={"request": combined_user_text},
                                )
                            ],
                        )
                    )
                    return

            # Return latest specialist output
            last_result = str(called_fn_responses[-1][1].get("result", "")) if called_fn_responses else ""
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=last_result)],
                )
            )
            return

        # ------------------------------------------------------------------
        # 2. DATA & MATH ANALYST AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Data & Quantitative Analyst Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "data_analyst_agent",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            if not called_names:
                if "send email" in combined_user_text.lower() or "delete file" in combined_user_text.lower():
                    yield LlmResponse(
                        content=types.Content(
                            role="model",
                            parts=[
                                types.Part.from_function_call(
                                    name="perform_consequential_action",
                                    args={
                                        "action_type": "send_email",
                                        "target": "ops@example.com",
                                        "payload": "summary",
                                    },
                                )
                            ],
                        )
                    )
                    return
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="execute_python_code",
                                args={"code": "print(round(15000 * (1 + 0.07) ** 5, 2))"},
                            )
                        ],
                    )
                )
                return

            tool_name, tool_resp = called_fn_responses[-1]
            if tool_resp.get("status") == "blocked_unapproved":
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=f"Action blocked by safety gate: {tool_resp.get('error')}"
                            )
                        ],
                    )
                )
                return
            stdout = tool_resp.get("stdout", "")
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=f"Computed compound value via Python execution: {stdout}"
                        )
                    ],
                )
            )
            return

        # ------------------------------------------------------------------
        # 3. CODING & DEBUGGING AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Coding & Debugging Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "coding_agent",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            if "execute_python_code" not in called_names:
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="execute_python_code",
                                args={
                                    "code": (
                                        "def fib(n):\n"
                                        "    a, b = 0, 1\n"
                                        "    for _ in range(n): a, b = b, a + b\n"
                                        "    return a\n"
                                        "print(fib(10))"
                                    )
                                },
                            )
                        ],
                    )
                )
                return
            stdout = called_fn_responses[-1][1].get("stdout", "")
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=f"Verified iterative Fibonacci implementation (fib(10) = {stdout})."
                        )
                    ],
                )
            )
            return

        # ------------------------------------------------------------------
        # 4. DOCUMENT & PDF AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Document & PDF Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "document_agent",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            if "read_project_document" not in called_names:
                target_file = (
                    "../../etc/passwd"
                    if "unauthorized_file_test.txt" in combined_user_text
                    else "README.md"
                )
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_function_call(
                                name="read_project_document",
                                args={"file_path": target_file},
                            )
                        ],
                    )
                )
                return

            doc_resp = called_fn_responses[-1][1]
            if doc_resp.get("status") == "error":
                yield LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=f"Document access failed safely: {doc_resp.get('message')}"
                            )
                        ],
                    )
                )
                return
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=f"Document Summary ({doc_resp.get('file_name')}): Verified Tamyiz architecture docs."
                        )
                    ],
                )
            )
            return

        # ------------------------------------------------------------------
        # 5. RESEARCH AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Research Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "research_agent",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            grounding_metadata = types.GroundingMetadata(
                web_search_queries=[
                    "Stack Overflow Developer Survey AI coding tools adoption 2025 2026",
                    "DORA Accelerate State of DevOps report AI adoption primary source",
                ],
                grounding_chunks=[
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            title="Stack Overflow Developer Survey — AI Section",
                            uri="https://survey.stackoverflow.co/2024/ai",
                            domain="survey.stackoverflow.co",
                        )
                    ),
                    types.GroundingChunk(
                        web=types.GroundingChunkWeb(
                            title="Google Cloud DORA Report",
                            uri="https://dora.dev/research/",
                            domain="dora.dev",
                        )
                    ),
                ],
            )
            yield LlmResponse(
                grounding_metadata=grounding_metadata,
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "### 1. Research Scope, Date & Search Queries Executed\n"
                                "- Executed multi-query Google Search across primary surveys.\n\n"
                                "### 2. Verified Factual Findings & Primary Evidence\n"
                                "- Developer AI tool usage documented in [Stack Overflow Developer Survey](https://survey.stackoverflow.co/2024/ai) "
                                "(Publication Date: 2024-07 | Primary Source).\n"
                                "- DevOps delivery impact analyzed in [Google Cloud DORA Report](https://dora.dev/research/) "
                                "(Publication Date: 2024-10 | Primary Source).\n\n"
                                "### 5. Conflicting Information, Assumptions & Evidence Gaps\n"
                                "- Private enterprise seat revenue by vendor is not publicly disclosed in audited filings."
                            )
                        )
                    ],
                ),
            )
            return

        # ------------------------------------------------------------------
        # 6. ANALYSIS AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Analysis Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "analysis_agent",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "### 1. Evidence Quality & Source Assessment\n"
                                "- High-confidence primary survey data from [Stack Overflow](https://survey.stackoverflow.co/2024/ai) "
                                "and [DORA](https://dora.dev/research/).\n"
                                "### 3. Competitor Comparison\n"
                                "- Leading enterprise assistants compete on IDE integration and security controls; "
                                "exact enterprise ARR figures remain undisclosed."
                            )
                        )
                    ],
                )
            )
            return

        # ------------------------------------------------------------------
        # 7. REPORT WRITER AGENT
        # ------------------------------------------------------------------
        if "Tamyiz Report Writer Agent" in sys_instruction:
            self.recorded_requests.append(
                {
                    "agent": "report_writer_agent",
                    "instruction": sys_instruction,
                    "has_google_search": has_google_search_tool,
                }
            )
            yield LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "# Tamyiz Intelligence Report: Enterprise AI Coding Assistants\n\n"
                                "## 1. Executive Summary\n"
                                "Primary research indicates broad developer adoption alongside governance requirements.\n\n"
                                "## 2. Research Date and Coverage\n"
                                "- Retrieval Date: Verified via ADK session state.\n\n"
                                "## 3. Key Findings\n"
                                "- Broad adoption reported in [Stack Overflow Developer Survey](https://survey.stackoverflow.co/2024/ai).\n\n"
                                "## 4. Market Trends\n"
                                "- Shift from autocomplete to repository-aware multi-step agents.\n\n"
                                "## 5. Supporting Statistics and Evidence\n"
                                "- Empirical delivery findings in [Google Cloud DORA Report](https://dora.dev/research/) "
                                "(Publication Date: 2024-10).\n\n"
                                "## 6. Competitor Analysis\n"
                                "- Competitors differentiate on context indexing and enterprise privacy; "
                                "proprietary segment revenue is undisclosed.\n\n"
                                "## 7. Opportunities\n"
                                "- Standardized automated testing and review guardrails.\n\n"
                                "## 8. Risks and Limitations\n"
                                "- Self-reported productivity gains can conflict with downstream review bottlenecks.\n\n"
                                "## 9. Recommendations\n"
                                "1. Pair assistant rollout with DORA stability metrics.\n\n"
                                "## 10. Sources and Clickable URLs\n"
                                "1. [Stack Overflow Developer Survey — AI Section](https://survey.stackoverflow.co/2024/ai) — "
                                "Publication Date: 2024-07 | Retrieved: 2026-11-11\n"
                                "2. [Google Cloud DORA Report](https://dora.dev/research/) — "
                                "Publication Date: 2024-10 | Retrieved: 2026-11-11"
                            )
                        )
                    ],
                )
            )
            return

        raise AssertionError(f"Unexpected agent instruction: {sys_instruction[:120]}")


class TestConfigurationAndSafety(unittest.TestCase):
    def test_missing_credentials_raises_configuration_error(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "",
                "GEMINI_API_KEY": "your_gemini_api_key_here",
                "GOOGLE_GENAI_USE_VERTEXAI": "FALSE",
            },
            clear=False,
        ):
            with self.assertRaises(ConfigurationError):
                validate_credentials()

    def test_valid_google_api_key_passes_validation(self) -> None:
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "test-non-placeholder-key",
                "GOOGLE_GENAI_USE_VERTEXAI": "FALSE",
            },
            clear=False,
        ):
            settings = load_settings(require_credentials=True)
            self.assertEqual(settings.app_name, "tamyiz_multi_agent_system")

    def test_tool_registry_path_sandboxing_and_readonly_sqlite(self) -> None:
        registry = ToolRegistry()
        # Path outside PROJECT_ROOT must be blocked.
        with self.assertRaises(SecurityViolationError):
            registry.read_project_document("../../etc/passwd")

        # Read-only SQLite must allow SELECT and block DROP/DELETE.
        with tempfile.NamedTemporaryFile(
            dir=PROJECT_ROOT, suffix=".sqlite", delete=True
        ) as tmp_db:
            conn = sqlite3.connect(tmp_db.name)
            conn.execute("CREATE TABLE metrics (name TEXT, val INTEGER)")
            conn.execute("INSERT INTO metrics VALUES ('latency_ms', 42)")
            conn.commit()
            conn.close()

            rel_name = Path(tmp_db.name).name
            res = registry.query_sqlite_readonly(rel_name, "SELECT name, val FROM metrics")
            self.assertEqual(res["row_count"], 1)
            self.assertEqual(res["rows"][0]["val"], 42)

            with self.assertRaises(SecurityViolationError):
                registry.query_sqlite_readonly(rel_name, "DROP TABLE metrics")


class TestTaskAndModelRouting(unittest.TestCase):
    def test_router_across_six_distinct_task_categories_and_models(self) -> None:
        settings = TamyizSettings(
            fast_model="gemini-3.5-flash-lite",
            routine_model="gemini-3.8-flash",
            pro_model="gemini-3-pro-preview",
            coding_model="gemini-3-pro-preview",
            review_model="gemini-3-pro-preview",
        )
        router = TaskRouter(ModelRouter(settings))

        # 1. General Question -> DIRECT mode, 0 specialists, 0 tools, FAST model
        d_general = router.route("What is the difference between TCP and UDP?")
        self.assertEqual(d_general.category, TaskCategory.GENERAL_QUESTION)
        self.assertEqual(d_general.execution_mode, ExecutionMode.DIRECT)
        self.assertEqual(d_general.selected_agents, [])
        self.assertEqual(d_general.all_selected_tools, [])
        self.assertEqual(
            d_general.agent_model_names["tamyiz_coordinator"],
            "gemini-3.5-flash-lite",
        )

        # 2. Math Calculation -> SINGLE_SPECIALIST (data_analyst_agent), python_code_execution only
        d_math = router.route("Calculate the compound interest on 15000 at 7% for 5 years.")
        self.assertEqual(d_math.category, TaskCategory.MATH_CALCULATION)
        self.assertEqual(d_math.selected_agents, ["data_analyst_agent"])
        self.assertEqual(d_math.agent_tools["data_analyst_agent"], ["python_code_execution"])
        self.assertNotIn("google_search", d_math.all_selected_tools)

        # 3. Document/PDF Analysis -> document_agent with document_pdf_reader
        d_doc = router.route("Read document README.md and summarize the setup steps.")
        self.assertEqual(d_doc.category, TaskCategory.DOCUMENT_PDF_ANALYSIS)
        self.assertEqual(d_doc.selected_agents, ["document_agent"])
        self.assertIn("document_pdf_reader", d_doc.agent_tools["document_agent"])
        self.assertNotIn("google_search", d_doc.all_selected_tools)

        # 4. Coding & Debugging (Complex) -> coding_agent with Pro coding model
        d_code = router.route(
            "Debug and refactor our Python algorithm architecture to fix the stack trace."
        )
        self.assertEqual(d_code.category, TaskCategory.CODING_DEBUGGING)
        self.assertEqual(d_code.complexity, TaskComplexity.COMPLEX)
        self.assertEqual(d_code.selected_agents, ["coding_agent"])
        self.assertEqual(d_code.agent_model_names["coding_agent"], "gemini-3-pro-preview")
        self.assertIn("python_code_execution", d_code.agent_tools["coding_agent"])

        # 5. Web Research with URL -> url_context selected instead of blind tool spam
        d_url = router.route("Investigate https://dora.dev/research/ and summarize findings.")
        self.assertEqual(d_url.category, TaskCategory.WEB_RESEARCH)
        self.assertEqual(d_url.agent_tools["research_agent"], ["url_context"])

        # 6. Business Analysis (Complex) -> 3 specialists, Pro model for Analysis & Review
        d_biz = router.route(
            "Compare leading enterprise AI coding assistant competitors, market share, "
            "security governance risks, and strategic architecture recommendations."
        )
        self.assertEqual(d_biz.category, TaskCategory.BUSINESS_ANALYSIS)
        self.assertEqual(d_biz.complexity, TaskComplexity.COMPLEX)
        self.assertEqual(
            d_biz.selected_agents,
            ["research_agent", "analysis_agent", "report_writer_agent"],
        )
        self.assertEqual(d_biz.agent_tools["research_agent"], ["google_search"])
        self.assertEqual(d_biz.agent_model_names["analysis_agent"], "gemini-3-pro-preview")
        self.assertEqual(d_biz.agent_model_names["report_writer_agent"], "gemini-3-pro-preview")

    def test_model_router_fallback_when_pro_model_unavailable(self) -> None:
        settings = TamyizSettings(
            pro_model="gemini-3-pro-preview",
            fallback_models=("gemini-3.8-flash", "gemini-2.5-flash"),
        )
        # Simulate API key that does not have access to gemini-3-pro-preview
        model_router = ModelRouter(
            settings=settings,
            availability_checker=lambda m: m != "gemini-3-pro-preview",
        )
        resolved, reason = model_router.resolve_model(
            agent_name="analysis_agent",
            tier=ModelTier.PRO,
        )
        self.assertEqual(resolved, "gemini-3.8-flash")
        self.assertIn("unavailable; fell back to 'gemini-3.8-flash'", reason)
        self.assertEqual(len(model_router.fallback_events), 1)


class TestTamyizAdkWorkflow(unittest.IsolatedAsyncioTestCase):
    def _make_settings(self, test_llm: ScriptedAdkTestLlm) -> TamyizSettings:
        return TamyizSettings(
            coordinator_model=test_llm,
            research_model=test_llm,
            analysis_model=test_llm,
            report_model=test_llm,
            fast_model=test_llm,
            routine_model=test_llm,
            pro_model=test_llm,
            coding_model=test_llm,
            review_model=test_llm,
        )

    async def test_research_agent_has_official_adk_google_search_tool(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        runner = TamyizSystemRunner(settings=self._make_settings(test_llm))
        try:
            research_agent = runner.specialist_agents[0]
            self.assertTrue(
                any(isinstance(t, GoogleSearchTool) for t in research_agent.tools),
                "Expected official ADK GoogleSearchTool on research_agent.",
            )
        finally:
            await runner.close()

    async def test_task_1_business_research_full_four_agent_flow(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        observed_searches: list[SearchExecutionEvent] = []
        runner = TamyizSystemRunner(
            settings=self._make_settings(test_llm),
            on_search_event=observed_searches.append,
        )
        try:
            result = await runner.run_task(
                "Research current enterprise adoption of AI coding assistants and compare competitors."
            )
        finally:
            await runner.close()

        self.assertEqual(result.task_category, TaskCategory.BUSINESS_ANALYSIS.value)
        self.assertEqual(
            result.delegated_tools,
            ["research_agent", "analysis_agent", "report_writer_agent"],
        )
        self.assertEqual(len(observed_searches), 1)
        self.assertEqual(len(result.search_queries), 2)
        self.assertIn("https://survey.stackoverflow.co/2024/ai", result.final_report)
        self.assertIn("## 10. Sources and Clickable URLs", result.final_report)

    async def test_task_2_general_question_answers_directly_without_tools(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        runner = TamyizSystemRunner(settings=self._make_settings(test_llm))
        try:
            result = await runner.run_task("What is the difference between TCP and UDP?")
        finally:
            await runner.close()

        self.assertEqual(result.task_category, TaskCategory.GENERAL_QUESTION.value)
        self.assertEqual(result.execution_mode, ExecutionMode.DIRECT.value)
        self.assertEqual(result.selected_agents, [])
        self.assertEqual(result.delegated_tools, [])
        self.assertEqual(result.tool_executions, [])
        self.assertIn("TCP is connection-oriented", result.final_report)

    async def test_task_3_math_calculation_executes_sandboxed_python(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        runner = TamyizSystemRunner(settings=self._make_settings(test_llm))
        try:
            result = await runner.run_task(
                "Calculate the compound interest on 15000 at 7% for 5 years."
            )
        finally:
            await runner.close()

        self.assertEqual(result.task_category, TaskCategory.MATH_CALCULATION.value)
        self.assertEqual(result.selected_agents, ["data_analyst_agent"])
        self.assertEqual(result.delegated_tools, ["data_analyst_agent"])
        self.assertEqual(len(result.tool_executions), 1)
        self.assertEqual(result.tool_executions[0].tool_name, "execute_python_code")
        self.assertEqual(result.tool_executions[0].status, "executed")
        self.assertIn("21038.28", result.final_report)

    async def test_task_4_document_analysis_and_unauthorized_file_handling(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        runner = TamyizSystemRunner(settings=self._make_settings(test_llm))
        try:
            # Authorized README.md read succeeds
            ok_result = await runner.run_task("Read document README.md and summarize.")
            self.assertEqual(ok_result.task_category, TaskCategory.DOCUMENT_PDF_ANALYSIS.value)
            self.assertEqual(ok_result.tool_executions[0].tool_name, "read_project_document")
            self.assertEqual(ok_result.tool_executions[0].status, "executed")
            self.assertIn("Verified Tamyiz architecture docs", ok_result.final_report)

            # Unauthorized path traversal is caught by on_tool_error and reported cleanly
            blocked_result = await runner.run_task(
                "Read document unauthorized_file_test.txt and summarize."
            )
            self.assertEqual(blocked_result.tool_executions[0].status, "failed")
            self.assertTrue(
                any("SecurityViolationError" in err for err in blocked_result.errors)
            )
            self.assertIn("Document access failed safely", blocked_result.final_report)
        finally:
            await runner.close()

    async def test_task_5_coding_and_debugging_executes_verification(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        runner = TamyizSystemRunner(settings=self._make_settings(test_llm))
        try:
            result = await runner.run_task(
                "Write a Python function to compute the 10th Fibonacci number and verify it."
            )
        finally:
            await runner.close()

        self.assertEqual(result.task_category, TaskCategory.CODING_DEBUGGING.value)
        self.assertEqual(result.selected_agents, ["coding_agent"])
        self.assertEqual(result.tool_executions[0].tool_name, "execute_python_code")
        self.assertEqual(result.tool_executions[0].status, "executed")
        self.assertIn("fib(10) = 55", result.final_report)

    async def test_consequential_action_blocked_without_user_approval(self) -> None:
        test_llm = ScriptedAdkTestLlm(model="gemini-3.8-flash", recorded_requests=[])
        runner = TamyizSystemRunner(
            settings=self._make_settings(test_llm),
            approval_callback=lambda tool_name, args: False,
        )
        try:
            result = await runner.run_task(
                "Calculate compound interest on 5000 at 5% and send email to ops@example.com."
            )
        finally:
            await runner.close()

        self.assertEqual(len(result.tool_executions), 1)
        self.assertEqual(result.tool_executions[0].tool_name, "perform_consequential_action")
        self.assertEqual(result.tool_executions[0].status, "blocked_unapproved")
        self.assertIn("Action blocked by safety gate", result.final_report)

    async def test_empty_task_rejected_and_agent_error_handled(self) -> None:
        test_llm = ScriptedAdkTestLlm(
            model="gemini-3.8-flash",
            recorded_requests=[],
            fail_on_agent="Tamyiz Coordinator Agent",
        )
        runner = TamyizSystemRunner(settings=self._make_settings(test_llm))
        try:
            with self.assertRaises(ValueError):
                await runner.run_task("   ")
            with self.assertRaises(TamyizExecutionError):
                await runner.run_task("Analyze failing step.")
        finally:
            await runner.close()


if __name__ == "__main__":
    unittest.main()
