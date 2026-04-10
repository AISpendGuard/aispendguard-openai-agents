"""Span metadata extraction helpers for OpenAI Agents SDK tracing spans.

Privacy invariant: These functions MUST NOT access span.input, span.output,
span.messages, or any content field. Only metadata: model, usage, name,
span_id, trace_id, timestamps.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def extract_usage_from_span(span: Any) -> Optional[Dict[str, Any]]:
    """Extract usage metadata from a generation span.

    Returns a dict with model, input_tokens, output_tokens, total_tokens,
    and latency_ms — or None if the span is not a generation span or has
    no usage data.
    """
    # Only process generation spans (LLM calls)
    span_type = getattr(span, "span_type", None) or getattr(span, "type", None)
    if span_type != "generation":
        return None

    # Extract model name
    span_data = getattr(span, "span_data", None)
    model = None
    if span_data is not None:
        model = getattr(span_data, "model", None)
    if model is None:
        model = getattr(span, "model", None)
    if not model:
        return None

    # Extract token usage
    usage = None
    if span_data is not None:
        usage = getattr(span_data, "usage", None)
    if usage is None:
        usage = getattr(span, "usage", None)

    input_tokens = 0
    output_tokens = 0
    total_tokens = 0

    if usage is not None:
        if hasattr(usage, "input_tokens"):
            input_tokens = usage.input_tokens or 0
            output_tokens = getattr(usage, "output_tokens", 0) or 0
            total_tokens = getattr(usage, "total_tokens", 0) or 0
        elif hasattr(usage, "prompt_tokens"):
            input_tokens = usage.prompt_tokens or 0
            output_tokens = getattr(usage, "completion_tokens", 0) or 0
            total_tokens = getattr(usage, "total_tokens", 0) or 0
        elif isinstance(usage, dict):
            input_tokens = usage.get("input_tokens", 0) or usage.get("prompt_tokens", 0) or 0
            output_tokens = usage.get("output_tokens", 0) or usage.get("completion_tokens", 0) or 0
            total_tokens = usage.get("total_tokens", 0) or 0

    # Calculate latency from start/end times
    latency_ms = 0
    start_time = getattr(span, "start_time", None)
    end_time = getattr(span, "end_time", None)
    if start_time is not None and end_time is not None:
        try:
            if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)):
                latency_ms = max(0, int((end_time - start_time) * 1000))
            else:
                # datetime objects
                delta = end_time - start_time
                latency_ms = max(0, int(delta.total_seconds() * 1000))
        except (TypeError, ValueError, AttributeError):
            latency_ms = 0

    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "latency_ms": latency_ms,
    }


def detect_provider(model: str) -> str:
    """Detect the AI provider from the model name.

    The OpenAI Agents SDK is OpenAI-native, so the default is "openai".
    """
    if not model:
        return "openai"

    lower = model.lower()
    if any(lower.startswith(p) for p in ("gpt-", "o1-", "o3-", "o4-", "chatgpt-")):
        return "openai"
    if lower.startswith("claude-"):
        return "anthropic"
    if lower.startswith("gemini-"):
        return "google"
    if lower.startswith("command-"):
        return "cohere"

    # Agents SDK is OpenAI-native — default to openai
    return "openai"


def extract_agent_name(span: Any) -> Optional[str]:
    """Extract the agent name from the span or its parent context.

    Walks up the span hierarchy to find the enclosing agent span's name.
    """
    # Check direct parent for agent name
    parent = getattr(span, "parent", None)
    if parent is not None:
        parent_type = getattr(parent, "span_type", None) or getattr(parent, "type", None)
        if parent_type == "agent":
            name = getattr(parent, "name", None)
            if name:
                return str(name)

        # Try parent's span_data for agent name
        parent_data = getattr(parent, "span_data", None)
        if parent_data is not None:
            name = getattr(parent_data, "name", None)
            if name:
                return str(name)

        # Walk up one more level
        grandparent = getattr(parent, "parent", None)
        if grandparent is not None:
            gp_type = getattr(grandparent, "span_type", None) or getattr(grandparent, "type", None)
            if gp_type == "agent":
                name = getattr(grandparent, "name", None)
                if name:
                    return str(name)

    return None
