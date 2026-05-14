"""
Base agent class providing shared infrastructure: logging, timing, error handling.
All agents extend BaseAgent and implement the `run` method.
"""
from __future__ import annotations

import inspect
import time
from abc import ABC, abstractmethod
from typing import Any

import structlog

from api.schemas.models import AFRISState

log = structlog.get_logger(__name__)


class BaseAgent(ABC):
    """
    Abstract base for all AFRIS agents.

    Each agent receives the full pipeline state (AFRISState),
    performs its work, mutates the relevant state field, and returns
    the updated state.
    """

    name: str = "BaseAgent"

    def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        LangGraph-compatible callable entry point.
        Wraps run() with timing and error capture.
        Supports both sync and async run() methods.
        """
        agent_log = log.bind(agent=self.name, transaction_id=state.get("transaction", {}).get("id", "?"))
        agent_log.info("Agent starting")
        start = time.perf_counter()

        try:
            result = self._run(state)
            elapsed = time.perf_counter() - start
            agent_log.info("Agent completed", elapsed_ms=round(elapsed * 1000, 2))
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start
            agent_log.error("Agent failed", error=str(exc), elapsed_ms=round(elapsed * 1000, 2))
            # Append error to state rather than crashing the graph
            errors = state.get("errors", [])
            errors.append(f"[{self.name}] {type(exc).__name__}: {exc}")
            return {**state, "errors": errors}

    def _run(self, state: dict[str, Any]) -> dict[str, Any]:
        """Internal method that dispatches to sync or async run."""
        if inspect.iscoroutinefunction(self.run):
            import asyncio
            import concurrent.futures

            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                try:
                    return loop.run_until_complete(self.run(state))
                finally:
                    loop.close()

            if loop.is_running():
                # If already in an async context, run the coroutine in a separate thread.
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(lambda: asyncio.run(self.run(state)))
                    return future.result()

            return loop.run_until_complete(self.run(state))
        return self.run(state)

    @abstractmethod
    def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Core agent logic. Must return updated state dict.
        Agents MUST NOT raise exceptions — errors go to state['errors'].
        Can be a regular function or an async coroutine.
        """
        ...
