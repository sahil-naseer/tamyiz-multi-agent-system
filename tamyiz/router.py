"""Intelligent Task Router — classifies tasks and selects minimal agents, tools, and models."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from tamyiz.model_router import ModelRouter, ModelTier


class TaskCategory(str, Enum):
    """Supported task categories for the Tamyiz Task Router."""

    WEB_RESEARCH = "Web research"
    BUSINESS_ANALYSIS = "Business analysis"
    DATA_ANALYSIS = "Data analysis"
    MATH_CALCULATION = "Mathematical calculations"
    DOCUMENT_PDF_ANALYSIS = "Document and PDF analysis"
    CODING_DEBUGGING = "Coding and debugging"
    CONTENT_GENERATION = "Content generation"
    GENERAL_QUESTION = "General questions"


class TaskComplexity(str, Enum):
    """Estimated task complexity driving model routing and workflow depth."""

    SIMPLE = "simple"
    ROUTINE = "routine"
    COMPLEX = "complex"


class ExecutionMode(str, Enum):
    """Agent orchestration topology chosen by the router."""

    DIRECT = "direct"          # Answered directly without specialist pipeline
    SINGLE_SPECIALIST = "single_specialist"  # Single targeted specialist
    SEQUENTIAL = "sequential"  # Dependent multi-agent chain
    PARALLEL = "parallel"      # Independent specialists followed by synthesis


@dataclass
class RoutingDecision:
    """Complete, transparent routing plan produced before agent execution."""

    task: str
    category: TaskCategory
    complexity: TaskComplexity
    execution_mode: ExecutionMode
    selected_agents: list[str]
    agent_models: dict[str, Any]
    agent_model_names: dict[str, str]
    agent_tools: dict[str, list[str]]
    reasons: dict[str, str] = field(default_factory=dict)

    @property
    def all_selected_tools(self) -> list[str]:
        """Flat deduplicated list of all tools granted across active agents."""
        seen: list[str] = []
        for tools in self.agent_tools.values():
            for t in tools:
                if t not in seen:
                    seen.append(t)
        return seen


_URL_REGEX = re.compile(r"https?://[^\s)>\]\"']+", re.IGNORECASE)
_FILE_EXT_REGEX = re.compile(r"\b[\w./-]+\.(?:pdf|csv|json|md|txt|db|sqlite)\b", re.IGNORECASE)


class TaskRouter:
    """Central router mapping user prompts to task category, agents, tools, and Gemini models."""

    def __init__(self, model_router: ModelRouter) -> None:
        self.model_router = model_router

    def route(self, task: str) -> RoutingDecision:
        """Analyzes `task` and returns a transparent `RoutingDecision`."""
        cleaned = (task or "").strip()
        lower = cleaned.lower()

        category, category_reason = self._detect_category(cleaned, lower)
        complexity, complexity_reason = self._detect_complexity(cleaned, lower, category)
        execution_mode, selected_agents, mode_reason = self._select_agents_and_mode(
            cleaned, lower, category, complexity
        )
        agent_tools, tool_reasons = self._select_tools(
            cleaned, lower, category, selected_agents
        )
        agent_models, agent_model_names, model_reasons = self._select_models(
            category, complexity, selected_agents
        )

        reasons: dict[str, str] = {
            "category": category_reason,
            "complexity": complexity_reason,
            "execution_mode": mode_reason,
            **tool_reasons,
            **model_reasons,
        }

        return RoutingDecision(
            task=cleaned,
            category=category,
            complexity=complexity,
            execution_mode=execution_mode,
            selected_agents=selected_agents,
            agent_models=agent_models,
            agent_model_names=agent_model_names,
            agent_tools=agent_tools,
            reasons=reasons,
        )

    def _detect_category(self, task: str, lower: str) -> tuple[TaskCategory, str]:
        has_url = bool(_URL_REGEX.search(task))
        has_doc_ext = bool(re.search(r"\b[\w./-]+\.(?:pdf|md|txt)\b", lower))
        has_data_ext = bool(re.search(r"\b[\w./-]+\.(?:csv|db|sqlite)\b", lower))

        # 1. Document and PDF analysis
        if has_doc_ext or any(
            kw in lower
            for kw in ("pdf", "read document", "analyze document", "read file", "summarize the file", "in readme.md")
        ):
            return (
                TaskCategory.DOCUMENT_PDF_ANALYSIS,
                "Detected document/PDF file reference or document inspection keywords.",
            )

        # 2. Coding and debugging
        if any(
            kw in lower
            for kw in (
                "write a python",
                "write python",
                "implement a function",
                "debug ",
                "fix the bug",
                "stack trace",
                "traceback",
                "refactor",
                "unit test",
                "algorithm in python",
                "code to ",
            )
        ):
            return (
                TaskCategory.CODING_DEBUGGING,
                "Detected software implementation, algorithm, or debugging request.",
            )

        # 3. Mathematical calculations
        if any(
            kw in lower
            for kw in (
                "calculate ",
                "compute ",
                "solve the equation",
                "compound interest",
                "standard deviation of",
                "factorial",
                "prime factor",
                "integral of",
                "derivative of",
                "npv",
                "irr ",
            )
        ) or re.search(r"\b\d+\s*[\+\-\*/\^]\s*\d+", lower):
            return (
                TaskCategory.MATH_CALCULATION,
                "Detected quantitative formula or mathematical calculation request.",
            )

        # 4. Data analysis
        if has_data_ext or any(
            kw in lower
            for kw in (
                "sql",
                "sqlite",
                "dataset",
                "csv",
                "cohort",
                "regression",
                "correlation",
                "data analysis",
                "analyze the data",
                "query the database",
            )
        ):
            return (
                TaskCategory.DATA_ANALYSIS,
                "Detected dataset, SQL/database query, or statistical analysis keywords.",
            )

        # 5. Business analysis
        if any(
            kw in lower
            for kw in (
                "competitor",
                "market share",
                "market trend",
                "swot",
                "strategic",
                "business case",
                "enterprise adoption",
                "pricing strategy",
                "go-to-market",
                "trade-offs of adopting",
                "commercialization",
            )
        ):
            return (
                TaskCategory.BUSINESS_ANALYSIS,
                "Detected market, competitor, or strategic business evaluation keywords.",
            )

        # 6. Web research
        if has_url or any(
            kw in lower
            for kw in (
                "search the web",
                "latest news",
                "current ",
                "recent developments",
                "find sources",
                "research ",
                "investigate ",
                "near ",
                "location of",
                "google maps",
            )
        ):
            return (
                TaskCategory.WEB_RESEARCH,
                "Detected live web research, current events, URL, or location lookup cues.",
            )

        # 7. Content generation
        if any(
            kw in lower
            for kw in (
                "write a blog",
                "draft an email",
                "write an essay",
                "write a press release",
                "draft a memo",
                "write a newsletter",
                "create a post",
            )
        ):
            return (
                TaskCategory.CONTENT_GENERATION,
                "Detected standalone prose/content drafting request.",
            )

        # 8. General questions (default when no specialist tool is needed)
        return (
            TaskCategory.GENERAL_QUESTION,
            "Self-contained conceptual or general knowledge question requiring no external tools.",
        )

    def _detect_complexity(
        self,
        task: str,
        lower: str,
        category: TaskCategory,
    ) -> tuple[TaskComplexity, str]:
        word_count = len(task.split())
        complex_cues = (
            "compare",
            "comprehensive",
            "multi-step",
            "architecture",
            "competitors",
            "strategic",
            "security",
            "governance",
            "in-depth",
            "benchmark",
        )
        cue_hits = sum(1 for c in complex_cues if c in lower)

        if category == TaskCategory.GENERAL_QUESTION and word_count < 30:
            return (
                TaskComplexity.SIMPLE,
                f"Short general question ({word_count} words) suitable for economical Fast tier.",
            )

        if category in {TaskCategory.BUSINESS_ANALYSIS, TaskCategory.WEB_RESEARCH} or cue_hits >= 2 or word_count > 45:
            return (
                TaskComplexity.COMPLEX,
                f"Multi-faceted {category.value.lower()} task ({word_count} words, {cue_hits} complexity cues).",
            )

        if category == TaskCategory.CODING_DEBUGGING and (
            "debug" in lower or "architecture" in lower or word_count > 30
        ):
            return (
                TaskComplexity.COMPLEX,
                "Non-trivial coding/debugging request benefiting from Pro reasoning.",
            )

        if word_count <= 15 and category in {TaskCategory.MATH_CALCULATION, TaskCategory.CONTENT_GENERATION}:
            return (
                TaskComplexity.SIMPLE,
                f"Concise {category.value.lower()} request ({word_count} words).",
            )

        return (
            TaskComplexity.ROUTINE,
            f"Standard {category.value.lower()} workload ({word_count} words).",
        )

    def _select_agents_and_mode(
        self,
        task: str,
        lower: str,
        category: TaskCategory,
        complexity: TaskComplexity,
    ) -> tuple[ExecutionMode, list[str], str]:
        if category == TaskCategory.GENERAL_QUESTION:
            return (
                ExecutionMode.DIRECT,
                [],
                "Direct Coordinator response selected; no specialist delegation needed.",
            )

        if category == TaskCategory.MATH_CALCULATION:
            return (
                ExecutionMode.SINGLE_SPECIALIST,
                ["data_analyst_agent"],
                "Single specialist ('data_analyst_agent') selected to compute exact result via Python.",
            )

        if category == TaskCategory.CODING_DEBUGGING:
            return (
                ExecutionMode.SINGLE_SPECIALIST,
                ["coding_agent"],
                "Single specialist ('coding_agent') selected for code synthesis and verification.",
            )

        if category == TaskCategory.CONTENT_GENERATION:
            if any(k in lower for k in ("latest", "current", "search", "cite")):
                return (
                    ExecutionMode.SEQUENTIAL,
                    ["research_agent", "report_writer_agent"],
                    "Sequential research -> writer flow selected for grounded content generation.",
                )
            return (
                ExecutionMode.SINGLE_SPECIALIST,
                ["report_writer_agent"],
                "Single specialist ('report_writer_agent') selected for direct content drafting.",
            )

        if category == TaskCategory.DOCUMENT_PDF_ANALYSIS:
            if any(k in lower for k in ("knowledge base", "company knowledge", "rag", "uploaded documents")):
                return (
                    ExecutionMode.SEQUENTIAL,
                    ["knowledge_agent", "analysis_agent", "report_writer_agent"],
                    "Sequential tenant RAG knowledge retrieval -> analysis -> report pipeline selected.",
                )
            if complexity == TaskComplexity.COMPLEX:
                return (
                    ExecutionMode.SEQUENTIAL,
                    ["document_agent", "analysis_agent", "report_writer_agent"],
                    "Sequential document extraction -> analysis -> report pipeline selected.",
                )
            return (
                ExecutionMode.SINGLE_SPECIALIST,
                ["document_agent"],
                "Single specialist ('document_agent') selected to read and summarize authorized files.",
            )

        if category == TaskCategory.DATA_ANALYSIS:
            if "research" in lower or "market" in lower:
                return (
                    ExecutionMode.PARALLEL,
                    ["research_agent", "data_analyst_agent", "analysis_agent", "report_writer_agent"],
                    "Parallel evidence & data collection followed by analysis and reporting.",
                )
            return (
                ExecutionMode.SEQUENTIAL,
                ["data_analyst_agent", "analysis_agent"],
                "Sequential data execution -> analytical interpretation workflow selected.",
            )

        # WEB_RESEARCH or BUSINESS_ANALYSIS: full 3-specialist evidence pipeline
        return (
            ExecutionMode.SEQUENTIAL,
            ["research_agent", "analysis_agent", "report_writer_agent"],
            "Sequential 3-specialist evidence pipeline (Research -> Analysis -> Report Writer).",
        )

    def _select_tools(
        self,
        task: str,
        lower: str,
        category: TaskCategory,
        selected_agents: list[str],
    ) -> tuple[dict[str, list[str]], dict[str, str]]:
        agent_tools: dict[str, list[str]] = {agent: [] for agent in selected_agents}
        reasons: dict[str, str] = {}

        if not selected_agents:
            reasons["tools"] = "No external tools selected (general knowledge question)."
            return agent_tools, reasons

        has_url = bool(_URL_REGEX.search(task))
        has_location = any(
            kw in lower
            for kw in ("google maps", "nearest", "directions to", "located in", "address of", "map of")
        )
        has_consequential = any(
            kw in lower
            for kw in ("delete file", "send email", "publish content", "make purchase")
        )

        if "research_agent" in agent_tools:
            r_tools = ["google_search"]
            r_reasons = ["'google_search' for live web evidence"]
            # Note: Gemini built-in tools (google_search, url_context, google_maps) are selected
            # based on explicit prompt needs rather than enabling all simultaneously.
            if has_url and not has_location:
                r_tools = ["url_context"]
                r_reasons = ["'url_context' because explicit HTTP/HTTPS URL(s) were supplied"]
            elif has_location:
                r_tools = ["google_maps"]
                r_reasons = ["'google_maps' for geographic/location grounding"]
            agent_tools["research_agent"] = r_tools
            reasons["tools:research_agent"] = ", ".join(r_reasons)

        if "data_analyst_agent" in agent_tools:
            d_tools: list[str] = ["python_code_execution"]
            if any(k in lower for k in ("sql", "sqlite", ".db", "database")):
                d_tools.append("database_query")
            if any(k in lower for k in (".csv", ".json")):
                d_tools.append("document_pdf_reader")
            agent_tools["data_analyst_agent"] = d_tools
            reasons["tools:data_analyst_agent"] = (
                f"Granted {d_tools} for quantitative/data computation."
            )

        if "coding_agent" in agent_tools:
            c_tools = ["python_code_execution"]
            if any(k in lower for k in ("file", "project", " codebase", "search", ".py")):
                c_tools.append("file_search")
                c_tools.append("document_pdf_reader")
            agent_tools["coding_agent"] = c_tools
            reasons["tools:coding_agent"] = f"Granted {c_tools} for code verification."

        if "document_agent" in agent_tools:
            doc_tools = ["document_pdf_reader"]
            if any(k in lower for k in ("find", "search", "which file", "locate")):
                doc_tools.append("file_search")
            agent_tools["document_agent"] = doc_tools
            reasons["tools:document_agent"] = (
                f"Granted {doc_tools} restricted to authorized project directories."
            )

        if "knowledge_agent" in agent_tools:
            agent_tools["knowledge_agent"] = ["knowledge_base_rag"]
            reasons["tools:knowledge_agent"] = (
                "Granted ['knowledge_base_rag'] for tenant-isolated vector RAG retrieval."
            )

        if "execution_agent" in agent_tools:
            agent_tools["execution_agent"] = ["python_code_execution", "database_query"]
            reasons["tools:execution_agent"] = (
                "Granted ['python_code_execution', 'database_query'] for verified technical execution."
            )

        if "communication_agent" in agent_tools:
            agent_tools["communication_agent"] = ["external_communication"]
            reasons["tools:communication_agent"] = (
                "Granted ['external_communication'] gated by mandatory human approval."
            )

        if has_consequential:
            target_agent = selected_agents[0]
            agent_tools[target_agent].append("consequential_action")
            reasons[f"tools:{target_agent}:approval"] = (
                "Attached 'consequential_action' (gated by mandatory user approval)."
            )

        return agent_tools, reasons

    def _select_models(
        self,
        category: TaskCategory,
        complexity: TaskComplexity,
        selected_agents: list[str],
    ) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
        agent_models: dict[str, Any] = {}
        agent_model_names: dict[str, str] = {}
        reasons: dict[str, str] = {}

        # Coordinator model tier
        coord_tier = (
            ModelTier.FAST
            if complexity == TaskComplexity.SIMPLE and not selected_agents
            else ModelTier.ROUTINE
        )
        coord_model, coord_reason = self.model_router.resolve_model(
            agent_name="tamyiz_coordinator",
            tier=coord_tier,
            fixed_override=self.model_router.settings.coordinator_model
            if not isinstance(self.model_router.settings.coordinator_model, str)
            else None,
        )
        agent_models["tamyiz_coordinator"] = coord_model
        agent_model_names["tamyiz_coordinator"] = (
            coord_model if isinstance(coord_model, str) else getattr(coord_model, "model", "custom")
        )
        reasons["model:tamyiz_coordinator"] = coord_reason

        for agent_name in selected_agents:
            tier = self._tier_for_specialist(agent_name, category, complexity)
            override = self._fixed_override_for_agent(agent_name)
            model_obj, reason = self.model_router.resolve_model(
                agent_name=agent_name,
                tier=tier,
                fixed_override=override,
            )
            agent_models[agent_name] = model_obj
            agent_model_names[agent_name] = (
                model_obj if isinstance(model_obj, str) else getattr(model_obj, "model", "custom")
            )
            reasons[f"model:{agent_name}"] = reason

        return agent_models, agent_model_names, reasons

    def _tier_for_specialist(
        self,
        agent_name: str,
        category: TaskCategory,
        complexity: TaskComplexity,
    ) -> ModelTier:
        if agent_name == "coding_agent":
            return ModelTier.CODING if complexity == TaskComplexity.COMPLEX else ModelTier.ROUTINE
        if agent_name in {"analysis_agent", "data_analyst_agent"}:
            return ModelTier.PRO if complexity == TaskComplexity.COMPLEX else ModelTier.ROUTINE
        if agent_name == "report_writer_agent":
            return ModelTier.REVIEW if complexity == TaskComplexity.COMPLEX else ModelTier.ROUTINE
        if complexity == TaskComplexity.SIMPLE:
            return ModelTier.FAST
        return ModelTier.ROUTINE

    def _fixed_override_for_agent(self, agent_name: str) -> Any:
        s = self.model_router.settings
        mapping = {
            "research_agent": s.research_model,
            "analysis_agent": s.analysis_model,
            "report_writer_agent": s.report_model,
        }
        candidate = mapping.get(agent_name, s.coordinator_model)
        return candidate if not isinstance(candidate, str) else None

