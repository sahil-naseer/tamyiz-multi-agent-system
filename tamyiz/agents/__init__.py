"""Specialist and coordinator agents for the Tamyiz system."""

from .analyst import create_analysis_agent
from .coordinator import (
    build_routed_tamyiz_system,
    build_tamyiz_system,
    create_coordinator_agent,
)
from .report_writer import create_report_writer_agent
from .researcher import create_research_agent
from .specialists import (
    SpecialistRegistry,
    create_coding_agent,
    create_data_analyst_agent,
    create_document_agent,
    create_fact_checker_agent,
)

__all__ = [
    "SpecialistRegistry",
    "build_routed_tamyiz_system",
    "build_tamyiz_system",
    "create_analysis_agent",
    "create_coding_agent",
    "create_coordinator_agent",
    "create_data_analyst_agent",
    "create_document_agent",
    "create_fact_checker_agent",
    "create_report_writer_agent",
    "create_research_agent",
]
