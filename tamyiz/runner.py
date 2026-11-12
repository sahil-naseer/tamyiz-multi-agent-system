"""Execution runner with intelligent task routing, dynamic tool/model selection, and fallbacks."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Sequence

from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService, InMemorySessionService
from google.genai import types
from google.genai.errors import APIError

from config import TamyizSettings, load_settings
from tamyiz.agents.analyst import ANALYSIS_OUTPUT_KEY
from tamyiz.agents.coordinator import build_routed_tamyiz_system, build_tamyiz_system
from tamyiz.agents.report_writer import REPORT_OUTPUT_KEY
from tamyiz.agents.researcher import RESEARCH_OUTPUT_KEY
from tamyiz.agents.specialists import (
    CODING_OUTPUT_KEY,
    DATA_ANALYSIS_OUTPUT_KEY,
    DOCUMENT_OUTPUT_KEY,
    SpecialistRegistry,
)
from tamyiz.callbacks import (
    AgentExecutionEvent,
    AgentTraceRecorder,
    GroundingSource,
    SearchExecutionEvent,
    ToolExecutionRecord,
)
from tamyiz.model_router import ModelFallbackEvent, ModelRouter
from tamyiz.monitoring.metering import ModelPricingRegistry, UsageTurnRecord
from tamyiz.router import RoutingDecision, TaskRouter
from tamyiz.tools_registry import ToolRegistry


class TamyizExecutionError(RuntimeError):
    """Raised when the Tamyiz ADK pipeline fails during execution."""


@dataclass
class TamyizRunResult:
    """Structured output and full execution transparency captured from a Tamyiz run."""

    task: str
    session_id: str
    final_report: str
    research_date: str = ""
    research_findings: str = ""
    analysis_conclusions: str = ""
    report_draft: str = ""
    task_category: str = ""
    task_complexity: str = ""
    execution_mode: str = ""
    selected_agents: list[str] = field(default_factory=list)
    selected_models: dict[str, str] = field(default_factory=dict)
    selected_tools: dict[str, list[str]] = field(default_factory=dict)
    selection_reasons: dict[str, str] = field(default_factory=dict)
    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)
    fallback_decisions: list[ModelFallbackEvent] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    grounding_sources: list[GroundingSource] = field(default_factory=list)
    delegated_tools: list[str] = field(default_factory=list)
    completed_agents: list[str] = field(default_factory=list)
    events_count: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    estimated_cost_inr: float = 0.0
    usage_turns: list[UsageTurnRecord] = field(default_factory=list)
    routing_decision: RoutingDecision | None = None

    @property
    def executed_agents(self) -> list[str]:
        return list(self.completed_agents)

    @property
    def executed_tools(self) -> list[str]:
        return [t.tool_name for t in self.tool_executions if t.status == "executed"]

    @property
    def analysis_results(self) -> str:
        return self.analysis_conclusions

    @property
    def specialist_outputs(self) -> dict[str, str]:
        return {
            "research_findings": self.research_findings,
            "analysis_conclusions": self.analysis_conclusions,
            "report_draft": self.report_draft,
        }


class TamyizSystemRunner:
    """High-level async runner integrating ADK App/Runner with TaskRouter, ToolRegistry, and ModelRouter."""

    def __init__(
        self,
        settings: TamyizSettings | None = None,
        *,
        session_service: BaseSessionService | None = None,
        tool_registry: ToolRegistry | None = None,
        specialist_registry: SpecialistRegistry | None = None,
        model_router: ModelRouter | None = None,
        task_router: TaskRouter | None = None,
        dynamic_routing: bool = True,
        research_tools: Sequence[Any] | None = None,
        analysis_tools: Sequence[Any] | None = None,
        report_tools: Sequence[Any] | None = None,
        coordinator_tools: Sequence[Any] | None = None,
        include_google_search: bool = True,
        on_agent_event: Callable[[AgentExecutionEvent], None] | None = None,
        on_search_event: Callable[[SearchExecutionEvent], None] | None = None,
        on_tool_event: Callable[[ToolExecutionRecord], None] | None = None,
        approval_callback: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.settings = settings or load_settings(require_credentials=True)
        self.session_service = session_service or InMemorySessionService()
        self.tool_registry = tool_registry or ToolRegistry(self.settings)
        self.specialist_registry = specialist_registry or SpecialistRegistry()
        self.model_router = model_router or ModelRouter(self.settings)
        self.task_router = task_router or TaskRouter(self.model_router)
        self.dynamic_routing = dynamic_routing

        self.trace_recorder = AgentTraceRecorder(
            on_event=on_agent_event,
            on_search=on_search_event,
            on_tool=on_tool_event,
            approval_callback=approval_callback,
            pricing_registry=ModelPricingRegistry(usd_to_inr_rate=self.settings.usd_to_inr_rate),
        )

        self._extra_specialist_tools: dict[str, Sequence[Any]] = {}
        if research_tools:
            self._extra_specialist_tools["research_agent"] = research_tools
        if analysis_tools:
            self._extra_specialist_tools["analysis_agent"] = analysis_tools
        if report_tools:
            self._extra_specialist_tools["report_writer_agent"] = report_tools
        self._coordinator_tools = coordinator_tools

        # Build default 4-agent hierarchy for inspection and static mode compatibility.
        self.coordinator_agent, self.specialist_agents = build_tamyiz_system(
            self.settings,
            research_tools=research_tools,
            analysis_tools=analysis_tools,
            report_tools=report_tools,
            coordinator_tools=coordinator_tools,
            include_google_search=include_google_search,
            trace_recorder=self.trace_recorder,
        )

        self.app = App(
            name=self.settings.app_name,
            root_agent=self.coordinator_agent,
        )
        self._runner = Runner(
            app=self.app,
            session_service=self.session_service,
        )

    async def _run_once_with_decision(
        self,
        decision: RoutingDecision,
        *,
        active_user: str,
        active_session_id: str,
        user_content: types.Content,
    ) -> tuple[list[str], list[str], int]:
        """Builds the routed ADK agent graph and executes one run pass."""
        if self.dynamic_routing:
            coord_agent, _ = build_routed_tamyiz_system(
                decision,
                tool_registry=self.tool_registry,
                specialist_registry=self.specialist_registry,
                trace_recorder=self.trace_recorder,
                extra_specialist_tools=self._extra_specialist_tools,
                coordinator_tools=self._coordinator_tools,
            )
            run_app = App(name=self.settings.app_name, root_agent=coord_agent)
            active_runner = Runner(app=run_app, session_service=self.session_service)
            close_after = True
        else:
            active_runner = self._runner
            close_after = False

        final_response_chunks: list[str] = []
        delegated_tools: list[str] = []
        events_count = 0

        try:
            async for event in active_runner.run_async(
                user_id=active_user,
                session_id=active_session_id,
                new_message=user_content,
            ):
                events_count += 1
                if event.error_message:
                    raise TamyizExecutionError(
                        f"ADK error in agent '{event.author}': {event.error_message}"
                    )
                for fn_call in event.get_function_calls():
                    if fn_call.name and fn_call.name.endswith("_agent"):
                        delegated_tools.append(fn_call.name)
                if event.is_final_response() and event.content and event.content.parts:
                    text_parts = [
                        part.text
                        for part in event.content.parts
                        if getattr(part, "text", None) and not getattr(part, "thought", False)
                    ]
                    if text_parts:
                        final_response_chunks.append("\n".join(text_parts))
        finally:
            if close_after:
                await active_runner.close()

        return final_response_chunks, delegated_tools, events_count

    async def run_task(
        self,
        task: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> TamyizRunResult:
        """Routes and executes `task`, returning the final report and transparency metadata."""
        cleaned_task = task.strip()
        if not cleaned_task:
            raise ValueError("Task prompt cannot be empty.")

        active_user = user_id or self.settings.default_user_id
        active_session_id = session_id or f"session-{uuid.uuid4().hex[:10]}"
        research_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        existing_session = await self.session_service.get_session(
            app_name=self.settings.app_name,
            user_id=active_user,
            session_id=active_session_id,
        )
        if existing_session is None:
            await self.session_service.create_session(
                app_name=self.settings.app_name,
                user_id=active_user,
                session_id=active_session_id,
                state={
                    "current_task": cleaned_task,
                    "research_date": research_date,
                },
            )

        self.trace_recorder.clear()
        self.model_router.clear_events()
        decision = self.task_router.route(cleaned_task)

        user_content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=cleaned_task)],
        )

        try:
            final_response_chunks, delegated_tools, events_count = (
                await self._run_once_with_decision(
                    decision,
                    active_user=active_user,
                    active_session_id=active_session_id,
                    user_content=user_content,
                )
            )
        except APIError as exc:
            # Automatic runtime fallback on quota (429), unavailable (503), or missing model (404).
            if exc.code in {404, 429, 503} and self.settings.fallback_models:
                last_retry_exc: Exception = exc
                succeeded = False
                tried_models = set(decision.agent_model_names.values())
                for fallback_model in self.settings.fallback_models:
                    fb_name = (
                        fallback_model
                        if isinstance(fallback_model, str)
                        else getattr(fallback_model, "model", str(fallback_model))
                    )
                    if str(fb_name) in tried_models and len(self.settings.fallback_models) > 1:
                        continue
                    tried_models.add(str(fb_name))
                    for agent_key, curr_name in list(decision.agent_model_names.items()):
                        if curr_name != fb_name:
                            self.model_router.record_runtime_fallback(
                                agent_name=agent_key,
                                failed_model=curr_name,
                                fallback_model=str(fb_name),
                                error_summary=f"HTTP {exc.code}",
                            )
                            decision.agent_models[agent_key] = fallback_model
                            decision.agent_model_names[agent_key] = str(fb_name)
                    try:
                        final_response_chunks, delegated_tools, events_count = (
                            await self._run_once_with_decision(
                                decision,
                                active_user=active_user,
                                active_session_id=active_session_id,
                                user_content=user_content,
                            )
                        )
                        succeeded = True
                        break
                    except Exception as retry_exc:
                        last_retry_exc = retry_exc
                if not succeeded:
                    raise TamyizExecutionError(
                        f"Gemini API error after fallback ({exc.code}): {last_retry_exc}"
                    ) from last_retry_exc
            else:
                raise TamyizExecutionError(
                    f"Gemini API error ({exc.code}): {exc.message}"
                ) from exc
        except TamyizExecutionError:
            raise
        except Exception as exc:
            raise TamyizExecutionError(f"Unexpected pipeline failure: {exc}") from exc

        updated_session = await self.session_service.get_session(
            app_name=self.settings.app_name,
            user_id=active_user,
            session_id=active_session_id,
        )
        state = dict(updated_session.state) if updated_session else {}

        report_draft = (
            str(state.get(REPORT_OUTPUT_KEY, "")).strip()
            or str(state.get(CODING_OUTPUT_KEY, "")).strip()
            or str(state.get(DATA_ANALYSIS_OUTPUT_KEY, "")).strip()
            or str(state.get(DOCUMENT_OUTPUT_KEY, "")).strip()
        )
        final_report = "\n\n".join(final_response_chunks).strip() or report_draft
        if not final_report:
            raise TamyizExecutionError("Coordinator completed without producing a final response.")

        turns = list(self.trace_recorder.usage_turns)
        tot_in = sum(t.input_tokens for t in turns)
        tot_out = sum(t.output_tokens for t in turns)
        tot_cached = sum(t.cached_tokens for t in turns)
        tot_tokens = sum(t.total_tokens for t in turns)
        tot_usd = round(sum(t.estimated_cost_usd for t in turns), 6)
        tot_inr = round(sum(t.estimated_cost_inr for t in turns), 4)

        return TamyizRunResult(
            task=cleaned_task,
            session_id=active_session_id,
            final_report=final_report,
            research_date=str(state.get("research_date", research_date)),
            research_findings=str(state.get(RESEARCH_OUTPUT_KEY, "")).strip(),
            analysis_conclusions=str(state.get(ANALYSIS_OUTPUT_KEY, "")).strip(),
            report_draft=report_draft,
            task_category=decision.category.value,
            task_complexity=decision.complexity.value,
            execution_mode=decision.execution_mode.value,
            selected_agents=list(decision.selected_agents),
            selected_models=dict(decision.agent_model_names),
            selected_tools=dict(decision.agent_tools),
            selection_reasons=dict(decision.reasons),
            tool_executions=list(self.trace_recorder.tool_executions),
            fallback_decisions=list(self.model_router.fallback_events),
            errors=list(self.trace_recorder.errors),
            search_queries=list(self.trace_recorder.search_queries),
            grounding_sources=list(self.trace_recorder.grounding_sources),
            delegated_tools=delegated_tools,
            completed_agents=self.trace_recorder.completed_agents,
            events_count=events_count,
            total_input_tokens=tot_in,
            total_output_tokens=tot_out,
            total_cached_tokens=tot_cached,
            total_tokens=tot_tokens,
            estimated_cost_usd=tot_usd,
            estimated_cost_inr=tot_inr,
            usage_turns=turns,
            routing_decision=decision,
        )

    async def close(self) -> None:
        """Releases underlying ADK Runner resources."""
        await self._runner.close()


async def run_tamyiz_task_async(
    task: str,
    *,
    settings: TamyizSettings | None = None,
    approve_consequential_actions: bool = False,
) -> TamyizRunResult:
    """Convenience helper executing a single task through `TamyizSystemRunner`."""
    runner = TamyizSystemRunner(
        settings=settings,
        approval_callback=(lambda _tool, _args: approve_consequential_actions),
    )
    try:
        return await runner.run_task(task)
    finally:
        await runner.close()

