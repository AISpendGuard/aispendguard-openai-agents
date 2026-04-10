# aispendguard-openai-agents

AISpendGuard cost tracking for the [OpenAI Agents SDK](https://github.com/openai/openai-agents-python). Automatically captures LLM usage events from agent runs and sends them to AISpendGuard for spend tracking.

## Install

```bash
pip install aispendguard-openai-agents openai-agents
```

## Quickstart

```python
from agents import Agent, Runner
from agents.tracing import add_trace_processor
from aispendguard_openai_agents import AISpendGuardTracingProcessor

# Register the processor
processor = AISpendGuardTracingProcessor(
    api_key="asg_your_api_key",
    default_tags={
        "feature": "support-agent",
        "task_type": "chat",
        "route": "/chat",
    },
)
add_trace_processor(processor)

# Run your agent as normal
agent = Agent(name="support", instructions="Help the user.")
result = Runner.run_sync(agent, "Hello!")

# Flush on shutdown
processor.shutdown()
```

## What gets tracked

For each LLM call in your agent run, AISpendGuard captures:

- **Model** name (e.g. `gpt-4o`, `o3-mini`)
- **Token counts** (input, output, total)
- **Latency** (ms)
- **Agent name** (auto-detected from span context)
- **Trace ID** (groups events from the same agent run)
- **Custom tags** you provide

## What is NOT tracked (privacy)

- Prompts, messages, completions, or any content
- Tool call arguments or results
- Image/audio/file data

## Configuration

```python
AISpendGuardTracingProcessor(
    api_key="asg_...",           # Required: your AISpendGuard API key
    base_url="https://...",      # Default: https://aispendguard.com
    default_tags={...},          # Tags applied to every event
    flush_interval=5.0,          # Seconds between auto-flushes
    batch_size=10,               # Events per batch
)
```

## License

MIT
