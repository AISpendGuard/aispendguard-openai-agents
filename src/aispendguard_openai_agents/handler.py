"""AISpendGuard tracing processor for OpenAI Agents SDK.

Automatically captures LLM usage events from agent runs and sends them
to AISpendGuard for cost tracking. Fire-and-forget — tracking failures
never break agent execution.

Privacy invariant: This handler NEVER reads span.input, span.output,
span.messages, or any content field. Only metadata: model, usage, name,
span_id, trace_id, timestamps.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from aispendguard import AISpendGuard
from aispendguard.event import UsageEvent
from aispendguard.validate import FORBIDDEN_KEYS

from .extract import detect_provider, extract_agent_name, extract_usage_from_span

logger = logging.getLogger("aispendguard.openai_agents")


class AISpendGuardTracingProcessor:
    """OpenAI Agents SDK TracingProcessor that tracks LLM usage costs.

    Implements the TracingProcessor protocol by providing on_trace_start,
    on_trace_end, on_span_start, and on_span_end methods. Registers as a
    custom tracing processor that receives Span objects with type
    "generation" (LLM calls).

    Usage::

        from aispendguard_openai_agents import AISpendGuardTracingProcessor
        from agents import Agent, Runner
        from agents.tracing import add_trace_processor

        processor = AISpendGuardTracingProcessor(
            api_key="asg_...",
            default_tags={"feature": "support-agent", "task_type": "chat", "route": "/chat"},
        )
        add_trace_processor(processor)

        agent = Agent(name="support", instructions="Help the user.")
        result = Runner.run_sync(agent, "Hello!")
        processor.shutdown()
    """

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://aispendguard.com",
        default_tags: Optional[Dict[str, str]] = None,
        flush_interval: float = 5.0,
        batch_size: int = 10,
    ):
        self._client = AISpendGuard(
            api_key=api_key,
            endpoint=f"{base_url}/api/ingest",
            flush_interval=flush_interval,
            batch_size=batch_size,
        )
        self._default_tags = default_tags or {}

    # -- TracingProcessor protocol methods --

    def on_trace_start(self, trace: Any) -> None:
        """Called when an agent trace starts. No action needed."""
        pass

    def on_trace_end(self, trace: Any) -> None:
        """Called when an agent trace ends. No action needed."""
        pass

    def on_span_start(self, span: Any) -> None:
        """Called when a span starts. No action needed."""
        pass

    def on_span_end(self, span: Any) -> None:
        """Called when a span ends. Extracts usage from generation spans."""
        try:
            self._process_span(span)
        except Exception as exc:
            # Fire-and-forget: never break agent execution
            logger.debug("Failed to process span: %s", exc)

    def _process_span(self, span: Any) -> None:
        """Extract usage metadata and track the event."""
        usage = extract_usage_from_span(span)
        if usage is None:
            return  # Not a generation span or no usage data

        # Build tags
        tags: Dict[str, str] = {
            "source": "openai-agents",
            "provider": detect_provider(usage["model"]),
        }

        # Merge default tags (user-provided tags take precedence over auto)
        tags.update(self._default_tags)

        # Extract agent name from parent span context
        agent_name = extract_agent_name(span)
        if agent_name:
            tags["agent_name"] = agent_name

        # Extract trace_id for grouping multi-step agent runs
        trace_id = getattr(span, "trace_id", None)
        if trace_id:
            tags["trace_id"] = str(trace_id)

        # Privacy: strip any forbidden keys that may have leaked into tags
        for key in list(tags.keys()):
            if key.lower() in FORBIDDEN_KEYS:
                del tags[key]

        event = UsageEvent(
            provider=tags.get("provider", "openai"),
            model=usage["model"],
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            latency_ms=usage.get("latency_ms", 0),
            tags=tags,
        )

        self._client.track(event)

    def shutdown(self) -> None:
        """Flush pending events and close the client."""
        try:
            self._client.close()
        except Exception as exc:
            logger.debug("Error during shutdown: %s", exc)

    def force_flush(self) -> None:
        """Force-flush any pending events."""
        try:
            self._client.flush()
        except Exception as exc:
            logger.debug("Error during flush: %s", exc)
