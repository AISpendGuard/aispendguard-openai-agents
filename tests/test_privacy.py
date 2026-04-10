"""Privacy invariant tests.

Verifies that the handler NEVER reads span.input, span.output,
span.messages, or any content field. Only metadata fields are accessed.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from aispendguard_openai_agents.handler import AISpendGuardTracingProcessor


def _make_generation_span_with_traps():
    """Create a generation span where accessing content fields raises."""
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
    )
    _span_data = SimpleNamespace(model="gpt-4o", usage=usage)

    class TrapSpan:
        span_type = "generation"
        span_data = _span_data
        start_time = 1.0
        end_time = 2.0
        trace_id = "trace-123"
        parent = None

        @property
        def input(self):
            raise AssertionError("Handler accessed span.input — PRIVACY VIOLATION")

        @property
        def output(self):
            raise AssertionError("Handler accessed span.output — PRIVACY VIOLATION")

        @property
        def messages(self):
            raise AssertionError("Handler accessed span.messages — PRIVACY VIOLATION")

        @property
        def content(self):
            raise AssertionError("Handler accessed span.content — PRIVACY VIOLATION")

        @property
        def prompt(self):
            raise AssertionError("Handler accessed span.prompt — PRIVACY VIOLATION")

        @property
        def response(self):
            raise AssertionError("Handler accessed span.response — PRIVACY VIOLATION")

    return TrapSpan()


class TestNoPromptContentAccessed:
    def test_handler_never_reads_content_fields(self):
        """If the handler reads any content field, this test FAILS with AssertionError."""
        with patch("aispendguard_openai_agents.handler.AISpendGuard") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            h = AISpendGuardTracingProcessor(api_key="asg_test")
            span = _make_generation_span_with_traps()
            # Should NOT raise — handler only reads metadata
            h.on_span_end(span)
            mock_client.track.assert_called_once()


class TestForbiddenKeysStripped:
    def test_forbidden_key_in_default_tags_stripped(self):
        with patch("aispendguard_openai_agents.handler.AISpendGuard") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            h = AISpendGuardTracingProcessor(
                api_key="asg_test",
                default_tags={
                    "feature": "chat",
                    "task_type": "support",
                    "route": "/chat",
                    "messages": "should be stripped",
                    "prompt": "should be stripped",
                    "content": "should be stripped",
                },
            )
            usage = SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15)
            span_data = SimpleNamespace(model="gpt-4o", usage=usage)
            span = SimpleNamespace(
                span_type="generation",
                span_data=span_data,
                start_time=1.0,
                end_time=2.0,
                trace_id=None,
                parent=None,
            )
            h.on_span_end(span)
            event = mock_client.track.call_args[0][0]
            assert "messages" not in event.tags
            assert "prompt" not in event.tags
            assert "content" not in event.tags
            assert event.tags["feature"] == "chat"


class TestEventPayloadHasNoContentFields:
    def test_event_contains_only_metadata(self):
        with patch("aispendguard_openai_agents.handler.AISpendGuard") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            h = AISpendGuardTracingProcessor(
                api_key="asg_test",
                default_tags={"feature": "test", "task_type": "test", "route": "/test"},
            )
            usage = SimpleNamespace(input_tokens=100, output_tokens=50, total_tokens=150)
            span_data = SimpleNamespace(model="gpt-4o", usage=usage)
            span = SimpleNamespace(
                span_type="generation",
                span_data=span_data,
                start_time=1.0,
                end_time=2.0,
                trace_id="trace-456",
                parent=None,
            )
            h.on_span_end(span)
            event = mock_client.track.call_args[0][0]

            # Verify event fields are only metadata
            assert event.provider == "openai"
            assert event.model == "gpt-4o"
            assert isinstance(event.input_tokens, int)
            assert isinstance(event.output_tokens, int)
            assert isinstance(event.latency_ms, int)

            # Serialize to dict and verify no content keys
            event_dict = event.to_dict()
            content_keys = {"prompt", "messages", "input", "output", "completion",
                           "content", "message", "response", "text", "body"}
            for key in content_keys:
                assert key not in event_dict, f"Content key '{key}' found in event"
                assert key not in event_dict.get("tags", {}), f"Content key '{key}' found in tags"
