"""Tests for AISpendGuardTracingProcessor handler."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from aispendguard_openai_agents.handler import AISpendGuardTracingProcessor


def _make_generation_span(
    model="gpt-4o",
    input_tokens=100,
    output_tokens=50,
    total_tokens=150,
    start_time=1000.0,
    end_time=1001.5,
    trace_id=None,
    parent=None,
):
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
        trace_id=trace_id,
        parent=parent,
    )


def _make_tool_span():
    return SimpleNamespace(
        span_type="tool",
        span_data=None,
        start_time=0.0,
        end_time=0.1,
        trace_id=None,
        parent=None,
    )


@pytest.fixture()
def handler():
    """Create a handler with a mocked AISpendGuard client."""
    with patch("aispendguard_openai_agents.handler.AISpendGuard") as mock_cls:
        mock_client = MagicMock()
        mock_cls.return_value = mock_client
        h = AISpendGuardTracingProcessor(
            api_key="asg_test_key",
            base_url="https://test.aispendguard.com",
        )
        h._mock_client = mock_client
        yield h


class TestGenerationSpanProducesEvent:
    def test_generation_span_tracked(self, handler):
        span = _make_generation_span()
        handler.on_span_end(span)
        handler._mock_client.track.assert_called_once()
        event = handler._mock_client.track.call_args[0][0]
        assert event.model == "gpt-4o"
        assert event.provider == "openai"
        assert event.input_tokens == 100
        assert event.output_tokens == 50
        assert event.tags["source"] == "openai-agents"


class TestNonGenerationSpanIgnored:
    def test_tool_span_not_tracked(self, handler):
        span = _make_tool_span()
        handler.on_span_end(span)
        handler._mock_client.track.assert_not_called()


class TestMissingUsageDataHandled:
    def test_no_usage_no_crash(self, handler):
        span_data = SimpleNamespace(model="gpt-4o", usage=None)
        span = SimpleNamespace(
            span_type="generation",
            span_data=span_data,
            start_time=0.0,
            end_time=0.1,
            trace_id=None,
            parent=None,
        )
        handler.on_span_end(span)
        # Still tracked — usage defaults to 0
        handler._mock_client.track.assert_called_once()


class TestDefaultTagsMerged:
    def test_default_tags_included(self):
        with patch("aispendguard_openai_agents.handler.AISpendGuard") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            h = AISpendGuardTracingProcessor(
                api_key="asg_test",
                default_tags={"feature": "chat", "task_type": "support", "route": "/chat"},
            )
            span = _make_generation_span()
            h.on_span_end(span)
            event = mock_client.track.call_args[0][0]
            assert event.tags["feature"] == "chat"
            assert event.tags["task_type"] == "support"
            assert event.tags["source"] == "openai-agents"


class TestAgentNameExtracted:
    def test_agent_name_in_tags(self, handler):
        parent = SimpleNamespace(span_type="agent", name="support-bot", parent=None, span_data=None)
        span = _make_generation_span(parent=parent)
        handler.on_span_end(span)
        event = handler._mock_client.track.call_args[0][0]
        assert event.tags["agent_name"] == "support-bot"


class TestTraceIdMapped:
    def test_trace_id_in_tags(self, handler):
        span = _make_generation_span(trace_id="trace-abc-123")
        handler.on_span_end(span)
        event = handler._mock_client.track.call_args[0][0]
        assert event.tags["trace_id"] == "trace-abc-123"


class TestFireAndForget:
    def test_client_track_raises_no_crash(self, handler):
        handler._mock_client.track.side_effect = RuntimeError("network error")
        span = _make_generation_span()
        # Should not raise
        handler.on_span_end(span)


class TestShutdownFlushes:
    def test_shutdown_calls_close(self, handler):
        handler.shutdown()
        handler._mock_client.close.assert_called_once()

    def test_force_flush_calls_flush(self, handler):
        handler.force_flush()
        handler._mock_client.flush.assert_called_once()


class TestTraceCallbacks:
    def test_on_trace_start_noop(self, handler):
        handler.on_trace_start(SimpleNamespace())

    def test_on_trace_end_noop(self, handler):
        handler.on_trace_end(SimpleNamespace())

    def test_on_span_start_noop(self, handler):
        handler.on_span_start(SimpleNamespace())
