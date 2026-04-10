"""Tests for span metadata extraction helpers."""

from types import SimpleNamespace

from aispendguard_openai_agents.extract import (
    detect_provider,
    extract_agent_name,
    extract_usage_from_span,
)


# ---------------------------------------------------------------------------
# extract_usage_from_span
# ---------------------------------------------------------------------------


def _make_generation_span(
    model="gpt-4o",
    input_tokens=100,
    output_tokens=50,
    total_tokens=150,
    start_time=1000.0,
    end_time=1001.5,
):
    """Create a mock generation span with usage data."""
    usage = SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    span_data = SimpleNamespace(model=model, usage=usage)
    return SimpleNamespace(
        span_type="generation",
        span_data=span_data,
        start_time=start_time,
        end_time=end_time,
        parent=None,
        trace_id=None,
    )


class TestExtractUsageFromSpan:
    def test_happy_path(self):
        span = _make_generation_span()
        result = extract_usage_from_span(span)
        assert result is not None
        assert result["model"] == "gpt-4o"
        assert result["input_tokens"] == 100
        assert result["output_tokens"] == 50
        assert result["total_tokens"] == 150
        assert result["latency_ms"] == 1500

    def test_missing_tokens_returns_zeros(self):
        usage = SimpleNamespace(input_tokens=None, output_tokens=None, total_tokens=None)
        span_data = SimpleNamespace(model="gpt-4o", usage=usage)
        span = SimpleNamespace(
            span_type="generation",
            span_data=span_data,
            start_time=1.0,
            end_time=2.0,
            parent=None,
        )
        result = extract_usage_from_span(span)
        assert result is not None
        assert result["input_tokens"] == 0
        assert result["output_tokens"] == 0

    def test_non_generation_span_returns_none(self):
        span = SimpleNamespace(span_type="tool", span_data=None, parent=None)
        assert extract_usage_from_span(span) is None

    def test_no_model_returns_none(self):
        span_data = SimpleNamespace(model=None, usage=None)
        span = SimpleNamespace(span_type="generation", span_data=span_data, parent=None)
        assert extract_usage_from_span(span) is None

    def test_dict_usage_format(self):
        span_data = SimpleNamespace(
            model="gpt-4o",
            usage={"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
        )
        span = SimpleNamespace(
            span_type="generation",
            span_data=span_data,
            start_time=0.0,
            end_time=0.5,
            parent=None,
        )
        result = extract_usage_from_span(span)
        assert result is not None
        assert result["input_tokens"] == 200
        assert result["output_tokens"] == 100

    def test_no_timing_gives_zero_latency(self):
        span = _make_generation_span(start_time=None, end_time=None)
        result = extract_usage_from_span(span)
        assert result is not None
        assert result["latency_ms"] == 0


# ---------------------------------------------------------------------------
# detect_provider
# ---------------------------------------------------------------------------


class TestDetectProvider:
    def test_gpt_model(self):
        assert detect_provider("gpt-4o") == "openai"

    def test_o1_model(self):
        assert detect_provider("o1-preview") == "openai"

    def test_o3_model(self):
        assert detect_provider("o3-mini") == "openai"

    def test_claude_model(self):
        assert detect_provider("claude-3-opus") == "anthropic"

    def test_gemini_model(self):
        assert detect_provider("gemini-pro") == "google"

    def test_command_model(self):
        assert detect_provider("command-r-plus") == "cohere"

    def test_unknown_model_defaults_to_openai(self):
        assert detect_provider("some-custom-model") == "openai"

    def test_empty_string_defaults_to_openai(self):
        assert detect_provider("") == "openai"


# ---------------------------------------------------------------------------
# extract_agent_name
# ---------------------------------------------------------------------------


class TestExtractAgentName:
    def test_with_agent_parent(self):
        parent = SimpleNamespace(span_type="agent", name="support-bot", parent=None, span_data=None)
        span = SimpleNamespace(parent=parent)
        assert extract_agent_name(span) == "support-bot"

    def test_no_parent_returns_none(self):
        span = SimpleNamespace(parent=None)
        assert extract_agent_name(span) is None

    def test_non_agent_parent_with_agent_grandparent(self):
        grandparent = SimpleNamespace(span_type="agent", name="router", parent=None)
        parent = SimpleNamespace(span_type="function", name="tool_call", parent=grandparent, span_data=None)
        span = SimpleNamespace(parent=parent)
        assert extract_agent_name(span) == "router"

    def test_non_agent_parent_no_grandparent(self):
        parent = SimpleNamespace(span_type="function", name="tool", parent=None, span_data=None)
        span = SimpleNamespace(parent=parent)
        assert extract_agent_name(span) is None
