"""Coordinator Agent — main ADK entry point with dynamic routing and delegation."""

from __future__ import annotations

from typing import Any, Sequence

from google.adk.agents import LlmAgent
from google.adk.tools import AgentTool

from config import TamyizSettings
from tamyiz.callbacks import AgentTraceRecorder
from tamyiz.router import ExecutionMode, RoutingDecision
from tamyiz.tools_registry import ToolRegistry

from .analyst import create_analysis_agent
from .report_writer import create_report_writer_agent
from .researcher import create_research_agent
from .specialists import SpecialistRegistry

COORDINATOR_INSTRUCTION = """You are the **Tamyiz Coordinator Agent**, the main entry point and orchestrator
of the Tamyiz Multi-Agent Intelligence System.

You manage three specialist agents exposed as ADK tools:
1. `research_agent` — searches the live internet via Google Search, collects structured evidence,
   records source URLs and publication/retrieval dates, and separates facts from assumptions.
2. `analysis_agent` — evaluates collected evidence, compares competitors, identifies market trends,
   opportunities, risks, and conflicting sources while preserving citations.
3. `report_writer_agent` — synthesizes the research and analysis into the mandatory 10-section
   intelligence report with supporting sources and clickable URLs.

MANDATORY WORKFLOW & QUALITY GATES:
1. For any substantive user task, execute the workflow in strict order:
   - Step 1: Delegate to `research_agent` to perform live Google Search and gather evidence.
   - Step 2: Check that `research_agent` returned structured findings and source attributions;
     if critical sub-questions were missed, you may invoke `research_agent` again before moving on.
   - Step 3: Delegate to `analysis_agent` to evaluate the collected evidence, competitors, trends, and risks.
   - Step 4: Delegate to `report_writer_agent` to compile the final 10-section report.
2. Do NOT skip any specialist agent and do NOT fabricate facts, citations, or URLs yourself.
3. Verify that the final report from `report_writer_agent` is complete, includes all 10 required
   sections and clickable source URLs, and return the consolidated report directly to the user
   without stripping any citations or links.
4. If the user's request is completely empty or unintelligible, politely ask a brief clarifying
   question instead of invoking the specialist agents.
"""


def _build_dynamic_coordinator_instruction(decision: RoutingDecision) -> str:
    """Builds a task-tailored Coordinator instruction matching the router's plan."""
    if not decision.selected_agents:
        return (
            "You are the **Tamyiz Coordinator Agent**.\n"
            f"Detected Task Category: `{decision.category.value}` | Mode: `{decision.execution_mode.value}`.\n"
            "No external tools or specialist agents are required for this general question.\n"
            "Answer the user's question directly, accurately, and concisely. "
            "Never claim to have executed external searches or tools."
        )

    specialists_chain = " -> ".join(decision.selected_agents)
    if decision.selected_agents == ["research_agent", "analysis_agent", "report_writer_agent"]:
        return COORDINATOR_INSTRUCTION

    mode_guidance = (
        f"Invoke the selected specialist(s) in order: `{specialists_chain}`."
        if decision.execution_mode != ExecutionMode.PARALLEL
        else f"Delegate independent evidence/data tasks to `{specialists_chain}` and synthesize."
    )
    return (
        "You are the **Tamyiz Coordinator Agent**, the central orchestrator of the "
        "Tamyiz Multi-Agent Intelligence System.\n\n"
        f"- **Task Category**: `{decision.category.value}`\n"
        f"- **Complexity**: `{decision.complexity.value}`\n"
        f"- **Execution Mode**: `{decision.execution_mode.value}`\n"
        f"- **Selected Specialist Agents**: `{specialists_chain}`\n\n"
        "MANDATORY RULES:\n"
        f"1. {mode_guidance}\n"
        "2. Do NOT claim a tool was used unless the specialist actually executed it.\n"
        "3. Collect the specialist output(s), verify completeness and accuracy, and return "
        "a clear, well-structured final response to the user."
    )


def create_coordinator_agent(
    settings: TamyizSettings,
    *,
    research_agent: LlmAgent,
    analysis_agent: LlmAgent,
    report_writer_agent: LlmAgent,
    extra_tools: Sequence[Any] | None = None,
    trace_recorder: AgentTraceRecorder | None = None,
) -> LlmAgent:
    """Creates the standard 3-specialist ADK Coordinator Agent."""
    before_cb = trace_recorder.before_agent if trace_recorder else None
    after_cb = trace_recorder.after_agent if trace_recorder else None
    after_model_cb = trace_recorder.after_model if trace_recorder else None
    before_tool_cb = trace_recorder.before_tool if trace_recorder else None
    after_tool_cb = trace_recorder.after_tool if trace_recorder else None
    on_tool_err_cb = trace_recorder.on_tool_error if trace_recorder else None

    tools: list[Any] = [
        AgentTool(
            agent=research_agent,
            include_plugins=False,
            propagate_grounding_metadata=True,
        ),
        AgentTool(
            agent=analysis_agent,
            include_plugins=False,
            propagate_grounding_metadata=True,
        ),
        AgentTool(
            agent=report_writer_agent,
            include_plugins=False,
            propagate_grounding_metadata=True,
        ),
    ]
    if extra_tools:
        tools.extend(extra_tools)

    return LlmAgent(
        name="tamyiz_coordinator",
        model=settings.coordinator_model,
        description=(
            "Main Tamyiz entry-point agent that receives user requests, delegates "
            "tasks to specialist agents, verifies research and analysis completeness, "
            "and returns the consolidated report with sources."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        tools=tools,
        before_agent_callback=before_cb,
        after_agent_callback=after_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        on_tool_error_callback=on_tool_err_cb,
    )


def build_tamyiz_system(
    settings: TamyizSettings,
    *,
    research_tools: Sequence[Any] | None = None,
    analysis_tools: Sequence[Any] | None = None,
    report_tools: Sequence[Any] | None = None,
    coordinator_tools: Sequence[Any] | None = None,
    include_google_search: bool = True,
    trace_recorder: AgentTraceRecorder | None = None,
) -> tuple[LlmAgent, tuple[LlmAgent, LlmAgent, LlmAgent]]:
    """Builds and wires the classic 4-agent Tamyiz hierarchy."""
    before_cb = trace_recorder.before_agent if trace_recorder else None
    after_cb = trace_recorder.after_agent if trace_recorder else None
    after_model_cb = trace_recorder.after_model if trace_recorder else None
    before_tool_cb = trace_recorder.before_tool if trace_recorder else None
    after_tool_cb = trace_recorder.after_tool if trace_recorder else None
    on_tool_err_cb = trace_recorder.on_tool_error if trace_recorder else None

    research_agent = create_research_agent(
        model=settings.research_model,
        tools=research_tools,
        include_google_search=include_google_search,
        before_agent_callback=before_cb,
        after_agent_callback=after_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        on_tool_error_callback=on_tool_err_cb,
    )
    analysis_agent = create_analysis_agent(
        model=settings.analysis_model,
        tools=analysis_tools,
        before_agent_callback=before_cb,
        after_agent_callback=after_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        on_tool_error_callback=on_tool_err_cb,
    )
    report_writer_agent = create_report_writer_agent(
        model=settings.report_model,
        tools=report_tools,
        before_agent_callback=before_cb,
        after_agent_callback=after_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        on_tool_error_callback=on_tool_err_cb,
    )

    coordinator = create_coordinator_agent(
        settings,
        research_agent=research_agent,
        analysis_agent=analysis_agent,
        report_writer_agent=report_writer_agent,
        extra_tools=coordinator_tools,
        trace_recorder=trace_recorder,
    )
    return coordinator, (research_agent, analysis_agent, report_writer_agent)


def build_routed_tamyiz_system(
    decision: RoutingDecision,
    *,
    tool_registry: ToolRegistry,
    specialist_registry: SpecialistRegistry,
    trace_recorder: AgentTraceRecorder | None = None,
    extra_specialist_tools: dict[str, Sequence[Any]] | None = None,
    coordinator_tools: Sequence[Any] | None = None,
) -> tuple[LlmAgent, list[LlmAgent]]:
    """Dynamically builds the Coordinator and ONLY the selected specialists, tools, and models."""
    before_cb = trace_recorder.before_agent if trace_recorder else None
    after_cb = trace_recorder.after_agent if trace_recorder else None
    after_model_cb = trace_recorder.after_model if trace_recorder else None
    before_tool_cb = trace_recorder.before_tool if trace_recorder else None
    after_tool_cb = trace_recorder.after_tool if trace_recorder else None
    on_tool_err_cb = trace_recorder.on_tool_error if trace_recorder else None

    active_specialists: list[LlmAgent] = []
    agent_tools_for_coord: list[Any] = []

    for agent_name in decision.selected_agents:
        tool_ids = decision.agent_tools.get(agent_name, [])
        instantiated_tools = tool_registry.build_tools(tool_ids)
        if extra_specialist_tools and agent_name in extra_specialist_tools:
            for extra in extra_specialist_tools[agent_name]:
                if extra not in instantiated_tools:
                    instantiated_tools.append(extra)

        specialist = specialist_registry.create(
            agent_name,
            model=decision.agent_models[agent_name],
            tools=instantiated_tools,
            before_agent_callback=before_cb,
            after_agent_callback=after_cb,
            after_model_callback=after_model_cb,
            before_tool_callback=before_tool_cb,
            after_tool_callback=after_tool_cb,
            on_tool_error_callback=on_tool_err_cb,
        )
        active_specialists.append(specialist)
        agent_tools_for_coord.append(
            AgentTool(
                agent=specialist,
                include_plugins=False,
                propagate_grounding_metadata=True,
            )
        )

    if coordinator_tools:
        agent_tools_for_coord.extend(coordinator_tools)

    coordinator = LlmAgent(
        name="tamyiz_coordinator",
        model=decision.agent_models["tamyiz_coordinator"],
        description=(
            "Main Tamyiz entry-point agent that routes tasks to minimal required "
            "specialists and tools and synthesizes the final output."
        ),
        instruction=_build_dynamic_coordinator_instruction(decision),
        tools=agent_tools_for_coord,
        before_agent_callback=before_cb,
        after_agent_callback=after_cb,
        after_model_callback=after_model_cb,
        before_tool_callback=before_tool_cb,
        after_tool_callback=after_tool_cb,
        on_tool_error_callback=on_tool_err_cb,
    )
    return coordinator, active_specialists
