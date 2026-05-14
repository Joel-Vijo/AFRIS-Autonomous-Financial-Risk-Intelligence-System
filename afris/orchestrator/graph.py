"""
LangGraph Orchestration Graph
──────────────────────────────
Wires all 4 agents into a directed pipeline with:
  - Linear happy path: extract → enrich → score → report
  - Error short-circuit: any agent failure appends to errors[] but continues
  - Conditional final node: skips report if critical error detected
  - Progress callbacks: emit stage updates for DB tracking
"""
from __future__ import annotations

from typing import Any, Callable

import structlog
from langgraph.graph import END, StateGraph

log = structlog.get_logger(__name__)

# ─── State type (plain dict for LangGraph compatibility) ──────────────────────
# Full Pydantic model is defined in api/schemas/models.py (AFRISState)
# LangGraph uses dict internally; Pydantic validation happens at entry/exit.

STAGES = [
    "extract_entities",
    "enrich_entities",
    "score_risk",
    "generate_report",
]

def _should_continue_to_report(state: dict[str, Any]) -> str:
    """
    Conditional edge: skip report generation only if a CRITICAL error
    occurred in an earlier stage that left us with no risk assessment.
    """
    errors = state.get("errors", [])
    has_risk = state.get("risk") is not None
    if errors and not has_risk:
        log.warning("Skipping report generation due to critical pipeline error", errors=errors)
        return END
    return "generate_report"


# ─── Lazy agent instantiation ────────────────────────────────────────────────
# Agents are created on-demand when the pipeline runs, not at import time.
# This avoids importing heavy dependencies (spaCy, LLMs, vector stores) unless
# the pipeline is actually executed.

_agent_cache: dict[str, Any] = {}

def get_entity_extraction_agent():
    if "entity_extraction_agent" not in _agent_cache:
        from agents.entity_extraction_agent import EntityExtractionAgent
        _agent_cache["entity_extraction_agent"] = EntityExtractionAgent()
    return _agent_cache["entity_extraction_agent"]

def get_enrichment_agent():
    if "enrichment_agent" not in _agent_cache:
        from agents.enrichment_agent import DataEnrichmentAgent
        _agent_cache["enrichment_agent"] = DataEnrichmentAgent()
    return _agent_cache["enrichment_agent"]

def get_risk_scoring_agent():
    if "risk_scoring_agent" not in _agent_cache:
        from agents.risk_scoring_agent import RiskScoringAgent
        _agent_cache["risk_scoring_agent"] = RiskScoringAgent()
    return _agent_cache["risk_scoring_agent"]

def get_report_generation_agent():
    if "report_generation_agent" not in _agent_cache:
        from agents.report_generation_agent import ReportGenerationAgent
        _agent_cache["report_generation_agent"] = ReportGenerationAgent()
    return _agent_cache["report_generation_agent"]


# ─── Agent node wrappers (LangGraph expects sync functions) ────────────────

def entity_extraction_agent(state: dict[str, Any]) -> dict[str, Any]:
    agent = get_entity_extraction_agent()
    return agent(state)  # Use __call__ which handles async

def enrichment_agent(state: dict[str, Any]) -> dict[str, Any]:
    agent = get_enrichment_agent()
    return agent(state)  # Use __call__ which handles async

def risk_scoring_agent(state: dict[str, Any]) -> dict[str, Any]:
    agent = get_risk_scoring_agent()
    return agent(state)

def report_generation_agent(state: dict[str, Any]) -> dict[str, Any]:
    agent = get_report_generation_agent()
    return agent(state)


def build_graph() -> Any:
    """Compile and return the AFRIS LangGraph execution graph."""
    graph = StateGraph(dict)

    # Register agent nodes
    graph.add_node("extract_entities", entity_extraction_agent)
    graph.add_node("enrich_entities", enrichment_agent)
    graph.add_node("score_risk", risk_scoring_agent)
    graph.add_node("generate_report", report_generation_agent)

    # Entry point
    graph.set_entry_point("extract_entities")

    # Linear edges (errors are absorbed into state, not raised)
    graph.add_edge("extract_entities", "enrich_entities")
    graph.add_edge("enrich_entities", "score_risk")

    # Conditional: only generate report if we have a risk score
    graph.add_conditional_edges(
        "score_risk",
        _should_continue_to_report,
        {"generate_report": "generate_report", END: END},
    )

    graph.add_edge("generate_report", END)

    compiled = graph.compile()
    log.info("AFRIS LangGraph compiled", nodes=STAGES)
    return compiled


# ─── Module-level compiled graph (singleton) ─────────────────────────────────
afris_graph = build_graph()


async def run_pipeline(
    transaction_data: dict[str, Any],
    progress_callback: Callable[[str, int], Any] | None = None,
) -> dict[str, Any]:
    """
    Async entry point for the full AFRIS pipeline.
    Accepts raw transaction dict, returns final state dict.

    Progress is reported via astream_events — we intercept node completion
    events and fire the callback so the caller can update the DB/WebSocket
    without any asyncio.run() nesting issues.

    Args:
        transaction_data: Raw transaction dict to analyze
        progress_callback: Optional async callback(stage: str, progress_pct: int)
                           Called after each pipeline stage completes
    """
    initial_state = {
        "transaction": transaction_data,
        "entities": None,
        "enriched": None,
        "risk": None,
        "report": None,
        "errors": [],
        "warnings": [],
    }

    stage_map = {
        "extract_entities": ("extract_entities", 25),
        "enrich_entities": ("enrich_entities", 50),
        "score_risk": ("score_risk", 75),
        "generate_report": ("generate_report", 100),
    }

    log.info(
        "Pipeline starting",
        transaction_id=transaction_data.get("id", "?"),
    )

    final_state: dict[str, Any] = {}
    
    # Stream events to track both progress and collect the final output
    async for event in afris_graph.astream_events(initial_state, version="v1"):
        kind = event.get("event", "")
        name = event.get("name", "")
        data = event.get("data", {})

        # Track progress when nodes complete
        if kind == "on_chain_end" and name in stage_map:
            stage, pct = stage_map[name]
            if progress_callback:
                try:
                    await progress_callback(stage, pct)
                except Exception as cb_exc:
                    log.warning("Progress callback failed", error=str(cb_exc))

        # Capture state updates from stream
        if kind == "on_chain_stream" and name == "LangGraph":
            # LangGraph streaming sends state updates
            stream_data = data.get("output")
            if isinstance(stream_data, dict):
                final_state = stream_data

    # If final_state wasn't captured from stream, it means graph finished
    # Use the last emitted state; if still empty, run ainvoke as fallback
    if not final_state:
        log.warning("Final state not captured from stream, using ainvoke")
        final_state = await afris_graph.ainvoke(initial_state)

    # Ensure final completion callback
    if progress_callback:
        try:
            await progress_callback("done", 100)
        except Exception:
            pass

    log.info(
        "Pipeline complete",
        transaction_id=transaction_data.get("id", "?"),
        has_report=bool(final_state.get("report")),
        errors=final_state.get("errors", []),
    )

    return final_state
