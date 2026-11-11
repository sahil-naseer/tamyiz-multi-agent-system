"""Terminal interface for the Tamyiz Multi-Agent Intelligence System."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from config import ConfigurationError, PROJECT_ROOT, load_settings
from tamyiz.callbacks import (
    AgentExecutionEvent,
    SearchExecutionEvent,
    ToolExecutionRecord,
)
from tamyiz.runner import TamyizExecutionError, TamyizRunResult, TamyizSystemRunner

DEFAULT_SAMPLE_TASK = (
    "Research current enterprise adoption of AI coding assistants and autonomous software "
    "engineering agents: compare leading competitors, reported productivity metrics, "
    "enterprise security/governance risks, and strategic recommendations."
)

AGENT_LABELS = {
    "tamyiz_coordinator": "Coordinator Agent",
    "research_agent": "Research Agent",
    "analysis_agent": "Analysis Agent",
    "report_writer_agent": "Report Writer Agent",
    "coding_agent": "Coding & Debugging Agent",
    "document_agent": "Document & PDF Agent",
    "data_analyst_agent": "Data & Math Analyst Agent",
    "fact_checker_agent": "Fact Checker Agent",
}


def _print_agent_event(event: AgentExecutionEvent) -> None:
    label = AGENT_LABELS.get(event.agent_name, event.agent_name)
    icon = "▶" if event.phase == "started" else "✓"
    print(f"  {icon} [{label}] {event.phase}", flush=True)


def _print_search_event(event: SearchExecutionEvent) -> None:
    label = AGENT_LABELS.get(event.agent_name, event.agent_name)
    for query in event.queries:
        print(f"    🔎 [{label} | google_search] Query: {query}", flush=True)
    for src in event.sources:
        print(
            f"    🌐 [{label} | source] {src.title} -> {src.uri} "
            f"(Retrieved: {src.retrieved_date})",
            flush=True,
        )


def _print_tool_event(record: ToolExecutionRecord) -> None:
    label = AGENT_LABELS.get(record.agent_name, record.agent_name)
    print(
        f"    🛠️  [{label} | {record.tool_name}] status={record.status} ({record.detail})",
        flush=True,
    )


def _terminal_approval_prompt(tool_name: str, args: dict[str, Any]) -> bool:
    """Prompts the terminal user before executing any consequential action."""
    if not sys.stdin.isatty():
        return False
    print(f"\n⚠️  APPROVAL REQUIRED for tool '{tool_name}' with args: {args}")
    resp = input("Approve execution? [y/N]: ").strip().lower()
    return resp in {"y", "yes"}


def _save_report(result: TamyizRunResult) -> Path:
    outputs_dir = PROJECT_ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = outputs_dir / f"tamyiz_report_{timestamp}.md"
    out_file.write_text(result.final_report + "\n", encoding="utf-8")
    return out_file


def _render_result(result: TamyizRunResult, *, show_stages: bool, save: bool) -> None:
    print("\n" + "=" * 72)
    print("EXECUTION TRANSPARENCY & ROUTING SUMMARY")
    print("=" * 72)
    print(f"Session ID          : {result.session_id}")
    print(f"Research Date       : {result.research_date}")
    print(f"Detected Category   : {result.task_category}")
    print(f"Task Complexity     : {result.task_complexity}")
    print(f"Execution Mode      : {result.execution_mode}")
    print(
        f"Selected Agents     : {', '.join(result.selected_agents) if result.selected_agents else '(none — direct Coordinator answer)'}"
    )

    print("Selected Models     :")
    for agent_name, model_name in result.selected_models.items():
        print(f"  - {agent_name}: {model_name}")

    print("Selected Tools      :")
    if any(result.selected_tools.values()):
        for agent_name, tools in result.selected_tools.items():
            print(f"  - {agent_name}: {tools if tools else '(no external tools)'}")
    else:
        print("  - (no external tools required)")

    print("Selection Reasons   :")
    for key, reason in result.selection_reasons.items():
        print(f"  - [{key}] {reason}")

    print("Tool Executions     :")
    if result.tool_executions:
        for idx, rec in enumerate(result.tool_executions, 1):
            print(f"  [{idx}] {rec.agent_name} -> {rec.tool_name}: {rec.status} ({rec.detail})")
    else:
        print("  - (no external tools executed)")

    if result.fallback_decisions:
        print("Fallback Decisions  :")
        for fb in result.fallback_decisions:
            print(
                f"  - [{fb.agent_name}] {fb.requested_model} -> {fb.selected_model}: {fb.reason}"
            )

    if result.errors:
        print("Recorded Warnings/Errors:")
        for err in result.errors:
            print(f"  - {err}")

    print(f"Search Queries      : {len(result.search_queries)}")
    for idx, q in enumerate(result.search_queries, 1):
        print(f"  [{idx}] {q}")
    print(f"Grounded Sources    : {len(result.grounding_sources)}")
    for idx, src in enumerate(result.grounding_sources, 1):
        print(f"  [{idx}] {src.title} — {src.uri} (Retrieved: {src.retrieved_date})")
    print(f"Delegations         : {' -> '.join(result.delegated_tools) or '(none)'}")
    print(f"Agents Completed    : {' -> '.join(result.completed_agents)}")
    print(f"ADK Events          : {result.events_count}")

    if show_stages:
        if result.research_findings:
            print("\n" + "-" * 72)
            print("STAGE 1 — RESEARCH AGENT OUTPUT (session.state['research_findings'])")
            print("-" * 72)
            print(result.research_findings)

        if result.analysis_conclusions:
            print("\n" + "-" * 72)
            print("STAGE 2 — ANALYSIS AGENT OUTPUT (session.state['analysis_conclusions'])")
            print("-" * 72)
            print(result.analysis_conclusions)

    print("\n" + "=" * 72)
    print("FINAL CONSOLIDATED RESPONSE (Coordinator Output)")
    print("=" * 72)
    print(result.final_report)

    if save:
        saved_path = _save_report(result)
        print(f"\nReport saved to: {saved_path}")


async def _execute_single_task(
    runner: TamyizSystemRunner,
    task: str,
    *,
    show_stages: bool,
    save: bool,
) -> int:
    print("\n" + "=" * 72)
    print("TAMYIZ MULTI-AGENT INTELLIGENCE PLATFORM")
    print("=" * 72)
    print(f"Task: {task}\n")
    print("Routing and executing task:")

    try:
        result = await runner.run_task(task)
    except (ValueError, TamyizExecutionError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    _render_result(result, show_stages=show_stages, save=save)
    return 0


async def _interactive_loop(
    runner: TamyizSystemRunner,
    *,
    show_stages: bool,
    save: bool,
) -> int:
    print("\n" + "=" * 72)
    print("TAMYIZ MULTI-AGENT INTELLIGENCE PLATFORM — INTERACTIVE TERMINAL")
    print("=" * 72)
    print("Enter a task, or type 'exit' / 'quit' to stop.\n")

    while True:
        try:
            task = input("tamyiz> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Tamyiz terminal.")
            return 0

        if not task:
            continue
        if task.lower() in {"exit", "quit", "q"}:
            print("Exiting Tamyiz terminal.")
            return 0

        await _execute_single_task(runner, task, show_stages=show_stages, save=save)
        print()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Tamyiz Multi-Agent Intelligence Platform (Dynamic Tool & Model Routing)"
    )
    parser.add_argument(
        "-t",
        "--task",
        type=str,
        help="Task prompt to submit to the Tamyiz Router & Coordinator.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in sample live-research task.",
    )
    parser.add_argument(
        "--show-stages",
        action="store_true",
        help="Display intermediate Research and Analysis outputs from ADK session state.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the final consolidated output as a Markdown file in outputs/.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Launch the multi-tenant FastAPI SaaS backend and web dashboard.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface when running with --serve (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port when running with --serve (default: 8000).",
    )
    return parser.parse_args(argv)


async def async_main(argv: list[str] | None = None) -> int:
    """Async entrypoint initializing settings, ADK runner, and CLI flow."""
    args = parse_args(argv)

    try:
        settings = load_settings(require_credentials=True)
    except ConfigurationError as exc:
        print(f"[CONFIGURATION ERROR] {exc}", file=sys.stderr)
        return 2

    runner = TamyizSystemRunner(
        settings=settings,
        on_agent_event=_print_agent_event,
        on_search_event=_print_search_event,
        on_tool_event=_print_tool_event,
        approval_callback=_terminal_approval_prompt,
    )
    try:
        if args.task:
            return await _execute_single_task(
                runner,
                args.task,
                show_stages=args.show_stages,
                save=args.save,
            )
        if args.demo:
            return await _execute_single_task(
                runner,
                DEFAULT_SAMPLE_TASK,
                show_stages=args.show_stages,
                save=args.save,
            )
        return await _interactive_loop(
            runner,
            show_stages=args.show_stages,
            save=args.save,
        )
    finally:
        await runner.close()


def main() -> int:
    args = parse_args()
    if args.serve:
        import uvicorn

        uvicorn.run("tamyiz.api.server:app", host=args.host, port=args.port, reload=False)
        return 0
    return asyncio.run(async_main())


if __name__ == "__main__":
    raise SystemExit(main())
