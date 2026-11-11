"""ADK agent, model, and tool lifecycle callbacks for observability and safety gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Any, Callable

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from tamyiz.monitoring.metering import ModelPricingRegistry, UsageTurnRecord

GROUNDING_SOURCES_STATE_KEY = "research_grounding_sources"
SEARCH_QUERIES_STATE_KEY = "research_search_queries"


@dataclass(frozen=True)
class GroundingSource:
    """Represents a web source captured from ADK Google Search grounding metadata."""

    title: str
    uri: str
    domain: str = ""
    retrieved_date: str = ""


@dataclass
class AgentExecutionEvent:
    """Recorded lifecycle transition for an ADK agent."""

    agent_name: str
    phase: str  # "started" | "completed"


@dataclass
class SearchExecutionEvent:
    """Recorded Google Search grounding event from an ADK model turn."""

    agent_name: str
    queries: list[str]
    sources: list[GroundingSource]


@dataclass
class ToolExecutionRecord:
    """Recorded execution status of a tool call."""

    agent_name: str
    tool_name: str
    status: str  # "executed" | "blocked_unapproved" | "failed"
    detail: str = ""


@dataclass
class AgentTraceRecorder:
    """Collects agent lifecycle, grounding metadata, and tool execution statuses."""

    on_event: Callable[[AgentExecutionEvent], None] | None = None
    on_search: Callable[[SearchExecutionEvent], None] | None = None
    on_tool: Callable[[ToolExecutionRecord], None] | None = None
    approval_callback: Callable[[str, dict[str, Any]], bool] | None = None
    requires_approval_tools: set[str] = field(
        default_factory=lambda: {"perform_consequential_action", "consequential_action"}
    )
    events: list[AgentExecutionEvent] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    grounding_sources: list[GroundingSource] = field(default_factory=list)
    tool_executions: list[ToolExecutionRecord] = field(default_factory=list)
    usage_turns: list[UsageTurnRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    pricing_registry: ModelPricingRegistry = field(default_factory=ModelPricingRegistry)
    _agent_start_times: dict[str, float] = field(default_factory=dict)

    def clear(self) -> None:
        """Resets recorded trace state for a new task run."""
        self.events.clear()
        self.search_queries.clear()
        self.grounding_sources.clear()
        self.tool_executions.clear()
        self.usage_turns.clear()
        self.errors.clear()
        self._agent_start_times.clear()

    def _record_tool(self, record: ToolExecutionRecord) -> None:
        self.tool_executions.append(record)
        if self.on_tool is not None:
            self.on_tool(record)

    def before_agent(self, callback_context: CallbackContext) -> types.Content | None:
        """ADK before_agent_callback hook."""
        self._agent_start_times[callback_context.agent_name] = time.monotonic()
        event = AgentExecutionEvent(
            agent_name=callback_context.agent_name,
            phase="started",
        )
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)
        return None

    def after_agent(self, callback_context: CallbackContext) -> types.Content | None:
        """ADK after_agent_callback hook."""
        event = AgentExecutionEvent(
            agent_name=callback_context.agent_name,
            phase="completed",
        )
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)
        return None

    def before_tool(
        self,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        """ADK before_tool_callback hook enforcing human approval for consequential actions."""
        tool_name = getattr(tool, "name", str(tool))
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")

        if tool_name in self.requires_approval_tools:
            approved = False
            if self.approval_callback is not None:
                approved = bool(self.approval_callback(tool_name, args))
            if not approved:
                msg = (
                    f"Tool '{tool_name}' blocked: consequential external actions "
                    "(email, publishing, purchases, file deletion) require explicit user approval."
                )
                self.errors.append(msg)
                self._record_tool(
                    ToolExecutionRecord(
                        agent_name=agent_name,
                        tool_name=tool_name,
                        status="blocked_unapproved",
                        detail=msg,
                    )
                )
                return {"status": "blocked_unapproved", "error": msg}
        return None

    def after_tool(
        self,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: Any,
        tool_response: dict[str, Any],
    ) -> dict[str, Any] | None:
        """ADK after_tool_callback hook recording actual tool execution."""
        tool_name = getattr(tool, "name", str(tool))
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")

        # Skip recording coordinator AgentTool wrappers as external tools;
        # those are tracked in `delegated_tools`.
        if tool_name.endswith("_agent"):
            return None

        status = "executed"
        detail = "completed"
        if isinstance(tool_response, dict):
            if tool_response.get("status") == "error":
                status = "failed"
                detail = str(tool_response.get("stderr") or tool_response.get("error") or "tool error")
                self.errors.append(f"Tool '{tool_name}' returned error: {detail}")
            elif tool_response.get("status") == "blocked_unapproved":
                return None

        self._record_tool(
            ToolExecutionRecord(
                agent_name=agent_name,
                tool_name=tool_name,
                status=status,
                detail=detail[:200],
            )
        )
        return None

    def on_tool_error(
        self,
        tool: BaseTool,
        args: dict[str, Any],
        tool_context: Any,
        error: Exception,
    ) -> dict[str, Any] | None:
        """ADK on_tool_error_callback hook catching tool exceptions gracefully."""
        tool_name = getattr(tool, "name", str(tool))
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        err_msg = f"{type(error).__name__}: {error}"
        self.errors.append(f"Tool '{tool_name}' failed in '{agent_name}': {err_msg}")
        self._record_tool(
            ToolExecutionRecord(
                agent_name=agent_name,
                tool_name=tool_name,
                status="failed",
                detail=err_msg[:200],
            )
        )
        return {
            "status": "error",
            "tool": tool_name,
            "error_type": type(error).__name__,
            "message": str(error),
        }

    def after_model(
        self,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """ADK after_model_callback hook capturing token usage and Google Search grounding."""
        um = llm_response.usage_metadata
        if um is not None:
            in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
            cached_tok = int(getattr(um, "cached_content_token_count", 0) or 0)
            tot_tok = int(getattr(um, "total_token_count", 0) or (in_tok + out_tok))
            model_ver = str(getattr(llm_response, "model_version", None) or "gemini-3.8-flash")
            start_ts = self._agent_start_times.get(callback_context.agent_name, time.monotonic())
            dur_ms = max(1, int((time.monotonic() - start_ts) * 1000))
            usd, inr = self.pricing_registry.estimate_cost(
                model_name=model_ver,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_tokens=cached_tok,
            )
            self.usage_turns.append(
                UsageTurnRecord(
                    agent_name=callback_context.agent_name,
                    model_name=model_ver,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    total_tokens=tot_tok,
                    duration_ms=dur_ms,
                    estimated_cost_usd=usd,
                    estimated_cost_inr=inr,
                )
            )

        gm = llm_response.grounding_metadata
        if gm is None:
            return None

        retrieved_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        new_queries: list[str] = []
        for q in gm.web_search_queries or []:
            cleaned_q = str(q).strip()
            if cleaned_q and cleaned_q not in self.search_queries:
                self.search_queries.append(cleaned_q)
                new_queries.append(cleaned_q)

        existing_uris = {s.uri for s in self.grounding_sources}
        new_sources: list[GroundingSource] = []
        for chunk in gm.grounding_chunks or []:
            web = getattr(chunk, "web", None)
            if web is None:
                continue
            uri = str(getattr(web, "uri", "") or "").strip()
            if not uri or uri in existing_uris:
                continue
            title = str(getattr(web, "title", "") or uri).strip()
            domain = str(getattr(web, "domain", "") or "").strip()
            source = GroundingSource(
                title=title,
                uri=uri,
                domain=domain,
                retrieved_date=retrieved_date,
            )
            self.grounding_sources.append(source)
            existing_uris.add(uri)
            new_sources.append(source)

        if new_queries or new_sources:
            self._record_tool(
                ToolExecutionRecord(
                    agent_name=callback_context.agent_name,
                    tool_name="google_search",
                    status="executed",
                    detail=f"{len(new_queries)} queries, {len(new_sources)} sources retrieved",
                )
            )

        if self.search_queries:
            callback_context.state[SEARCH_QUERIES_STATE_KEY] = "\n".join(
                f"- `{q}`" for q in self.search_queries
            )
        if self.grounding_sources:
            callback_context.state[GROUNDING_SOURCES_STATE_KEY] = "\n".join(
                f"- [{s.title}]({s.uri}) (Retrieved: {s.retrieved_date})"
                for s in self.grounding_sources
            )

        if (new_queries or new_sources) and self.on_search is not None:
            self.on_search(
                SearchExecutionEvent(
                    agent_name=callback_context.agent_name,
                    queries=new_queries,
                    sources=new_sources,
                )
            )
        return None

    @property
    def completed_agents(self) -> list[str]:
        """Returns agent names in the order they completed execution."""
        return [e.agent_name for e in self.events if e.phase == "completed"]
