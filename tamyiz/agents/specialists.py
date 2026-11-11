"""Extensible Specialist Agent definitions and dynamic SpecialistRegistry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from google.adk.agents import LlmAgent

from .analyst import create_analysis_agent
from .report_writer import create_report_writer_agent
from .researcher import create_research_agent

CODING_OUTPUT_KEY = "coding_output"
DOCUMENT_OUTPUT_KEY = "document_findings"
DATA_ANALYSIS_OUTPUT_KEY = "data_analysis_output"
FACT_CHECK_OUTPUT_KEY = "fact_check_output"

CODING_INSTRUCTION = """You are the **Tamyiz Coding & Debugging Agent**, a software engineering specialist.

STRICT RULES:
1. Write clean, modular, runnable code and verify nontrivial logic or bug fixes using
   `execute_python_code` when available.
2. Never claim to have executed code or inspected files unless the corresponding tool
   (`execute_python_code`, `read_project_document`, `search_project_files`) actually ran.
3. Explain root causes, complexity trade-offs, and test verification results concisely.
"""

DOCUMENT_INSTRUCTION = """You are the **Tamyiz Document & PDF Agent**, a document analysis specialist.

STRICT RULES:
1. Use `read_project_document` or `search_project_files` to inspect authorized local files.
2. Never fabricate document contents, page numbers, or clauses not present in the file output.
3. Summarize key sections, extracted facts, tables/metrics, and any limitations in the source document.
"""

DATA_ANALYST_INSTRUCTION = """You are the **Tamyiz Data & Quantitative Analyst Agent**.

STRICT RULES:
1. Use `execute_python_code` for exact mathematical calculations, statistical metrics, and
   financial formulas, or `query_sqlite_readonly` for SQLite database queries.
2. Never guess arithmetic or statistical outputs — run the calculation tool and report the exact output.
3. Present the formula/query used, exact numerical outputs, and clear interpretation.
"""

FACT_CHECKER_INSTRUCTION = """You are the **Tamyiz Fact Checker Agent**.

You audit upstream findings (`{research_findings?}`) and sources (`{research_grounding_sources?}`)
to verify that every claim is backed by a primary or reputable source and that assumptions are
never presented as confirmed facts.
"""


def create_coding_agent(
    model: Any,
    *,
    tools: Sequence[Any] | None = None,
    before_agent_callback: Any = None,
    after_agent_callback: Any = None,
    after_model_callback: Any = None,
    before_tool_callback: Any = None,
    after_tool_callback: Any = None,
    on_tool_error_callback: Any = None,
) -> LlmAgent:
    """Creates the ADK Coding & Debugging Specialist Agent."""
    return LlmAgent(
        name="coding_agent",
        model=model,
        description="Writes, debugs, and verifies Python code and algorithms using sandboxed execution.",
        instruction=CODING_INSTRUCTION,
        tools=list(tools) if tools else [],
        output_key=CODING_OUTPUT_KEY,
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
        on_tool_error_callback=on_tool_error_callback,
    )


def create_document_agent(
    model: Any,
    *,
    tools: Sequence[Any] | None = None,
    before_agent_callback: Any = None,
    after_agent_callback: Any = None,
    after_model_callback: Any = None,
    before_tool_callback: Any = None,
    after_tool_callback: Any = None,
    on_tool_error_callback: Any = None,
) -> LlmAgent:
    """Creates the ADK Document & PDF Specialist Agent."""
    return LlmAgent(
        name="document_agent",
        model=model,
        description="Reads and analyzes authorized local text, Markdown, CSV, JSON, and PDF documents.",
        instruction=DOCUMENT_INSTRUCTION,
        tools=list(tools) if tools else [],
        output_key=DOCUMENT_OUTPUT_KEY,
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
        on_tool_error_callback=on_tool_error_callback,
    )


def create_data_analyst_agent(
    model: Any,
    *,
    tools: Sequence[Any] | None = None,
    before_agent_callback: Any = None,
    after_agent_callback: Any = None,
    after_model_callback: Any = None,
    before_tool_callback: Any = None,
    after_tool_callback: Any = None,
    on_tool_error_callback: Any = None,
) -> LlmAgent:
    """Creates the ADK Data Analyst & Mathematical Calculation Specialist Agent."""
    return LlmAgent(
        name="data_analyst_agent",
        model=model,
        description=(
            "Performs exact mathematical calculations, statistical data analysis, and "
            "read-only SQLite database queries."
        ),
        instruction=DATA_ANALYST_INSTRUCTION,
        tools=list(tools) if tools else [],
        output_key=DATA_ANALYSIS_OUTPUT_KEY,
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
        on_tool_error_callback=on_tool_error_callback,
    )


def create_fact_checker_agent(
    model: Any,
    *,
    tools: Sequence[Any] | None = None,
    before_agent_callback: Any = None,
    after_agent_callback: Any = None,
    after_model_callback: Any = None,
    before_tool_callback: Any = None,
    after_tool_callback: Any = None,
    on_tool_error_callback: Any = None,
) -> LlmAgent:
    """Creates the ADK Fact Checker Specialist Agent."""
    return LlmAgent(
        name="fact_checker_agent",
        model=model,
        description="Audits claims against primary sources and flags unverified assumptions.",
        instruction=FACT_CHECKER_INSTRUCTION,
        tools=list(tools) if tools else [],
        output_key=FACT_CHECK_OUTPUT_KEY,
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
        on_tool_error_callback=on_tool_error_callback,
    )


@dataclass(frozen=True)
class SpecialistSpec:
    """Metadata and factory function for a registered specialist agent."""

    agent_name: str
    role_label: str
    factory: Callable[..., LlmAgent]


class SpecialistRegistry:
    """Registry of specialist agents allowing new specialists to be added modularly."""

    def __init__(self) -> None:
        self._specs: dict[str, SpecialistSpec] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(
            "research_agent",
            "Research Agent",
            lambda model, tools, **cbs: create_research_agent(
                model=model,
                tools=tools,
                include_google_search=False,  # Tools are explicitly passed from ToolRegistry
                **cbs,
            ),
        )
        self.register("analysis_agent", "Analysis Agent", create_analysis_agent)
        self.register("report_writer_agent", "Report Writer Agent", create_report_writer_agent)
        self.register("coding_agent", "Coding & Debugging Agent", create_coding_agent)
        self.register("document_agent", "Document & PDF Agent", create_document_agent)
        self.register("data_analyst_agent", "Data & Math Analyst Agent", create_data_analyst_agent)
        self.register("fact_checker_agent", "Fact Checker Agent", create_fact_checker_agent)

    def register(
        self,
        agent_name: str,
        role_label: str,
        factory: Callable[..., LlmAgent],
    ) -> None:
        """Registers a specialist agent factory."""
        self._specs[agent_name] = SpecialistSpec(
            agent_name=agent_name,
            role_label=role_label,
            factory=factory,
        )

    def list_specialists(self) -> list[str]:
        """Returns all registered specialist agent names."""
        return list(self._specs.keys())

    def create(
        self,
        agent_name: str,
        *,
        model: Any,
        tools: Sequence[Any] | None = None,
        **callbacks: Any,
    ) -> LlmAgent:
        """Instantiates a specialist agent with its assigned model and tools."""
        if agent_name not in self._specs:
            raise KeyError(f"Unknown specialist agent '{agent_name}'.")
        return self._specs[agent_name].factory(model=model, tools=tools, **callbacks)

