# LangChain reference

The working API surface of LangChain 1.x for Python: one section per component, each with its imports, signature and a minimal example.

## Packages and install

LangChain 1.x is a small core package plus one package per provider; install `langchain` and the extra for each provider you call.

Scope of this page: the Python API surface a working engineer touches, taken from the [LangChain documentation](https://docs.langchain.com/oss/python/langchain/overview) in November 2026. It is not a copy of the generated API reference, which lists every class and lives at [reference.langchain.com](https://reference.langchain.com/python). Model names in examples are placeholders; use your provider's current ones. None of the examples on this page were run.

```bash
pip install -U langchain                  # requires Python 3.10+
pip install -U "langchain[anthropic]"     # or [openai], etc.: pulls the provider package
pip install -U "langchain[mcp]"           # MCP support
```

| Package | Holds | Import root |
| --- | --- | --- |
| `langchain` | Agents, middleware, model and tool entry points | `langchain.agents`, `langchain.chat_models`, `langchain.tools`, `langchain.messages` |
| `langchain-core` | Base interfaces: messages, documents, vector store base, callbacks, exceptions | `langchain_core.*` |
| Provider packages | One per vendor: `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-aws`, `langchain-huggingface` | `langchain_openai`, `langchain_anthropic`, ... |
| `langchain-text-splitters` | Chunking | `langchain_text_splitters` |
| `langchain-community` | Third-party integrations without their own package | `langchain_community.*` |
| `langchain-classic` | Pre-1.0 chains, retrievers, hub; security fixes only until December 2026 | `langchain_classic.*` |
| `langgraph` | The runtime under `create_agent`: checkpointers, stores, `Command`, interrupts | `langgraph.*` |
| `langsmith` | Tracing and evaluation client | `langsmith` |

**Layering.** `create_agent` (LangChain) runs on a LangGraph graph. Persistence, streaming and interrupts are LangGraph features that LangChain exposes, which is why several imports below start with `langgraph`.

**Check versions.**

```python
import langchain_core
print(langchain_core.__version__)
```

Several features below state a minimum version. When one is missing at import time, upgrade `langchain` and `langchain-core` together.

## Models

Every chat model, whatever the provider, exposes the same methods; `init_chat_model` builds one from a `"provider:model"` string.

**Initialise.**

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    "anthropic:claude-sonnet-4-6",   # or model="...", model_provider="..."
    temperature=0,
    max_tokens=1024,
    timeout=30,                      # seconds
    max_retries=3,
)
```

Provider classes work the same way when you need provider-only options: `ChatOpenAI`, `ChatAnthropic`, `ChatGoogleGenerativeAI`, `ChatBedrock`, `ChatHuggingFace`, `ChatOllama`.

| Parameter | Meaning |
| --- | --- |
| `model`, `model_provider` | Which model; provider can be in the string prefix |
| `api_key` | Defaults to the provider's environment variable |
| `temperature` | Randomness |
| `max_tokens` | Cap on response length |
| `timeout` | Seconds before the request is cancelled |
| `max_retries` | Retries with exponential backoff on network errors, 429 and 5xx; not on 401 or 404. Defaults differ per integration |
| `base_url` | For OpenAI-compatible endpoints and gateways |
| `rate_limiter` | A client-side limiter (below) |
| `reasoning_effort` | Standard reasoning control on supporting models |

**Call.**

| Method | Input | Returns |
| --- | --- | --- |
| `invoke(input)` | A string, a list of message dicts, or message objects | One `AIMessage` |
| `stream(input)` | Same | Iterator of `AIMessageChunk`; chunks add with `+` |
| `batch(inputs)` | A list of inputs | List of responses, in input order |
| `batch_as_completed(inputs)` | A list of inputs | `(index, response)` pairs as they finish |
| `ainvoke`, `astream`, `abatch` | Async forms | Same shapes |

```python
reply = model.invoke("Why do parrots talk?")
print(reply.text, reply.usage_metadata)

for chunk in model.stream("Explain SEPA in two lines."):
    print(chunk.text, end="")

answers = model.batch(["q1", "q2", "q3"], config={"max_concurrency": 5})
```

**Tool calling without an agent.** `bind_tools` lets the model request calls; you execute them and send back `ToolMessage` results yourself.

```python
from langchain.tools import tool

@tool
def get_rate(base: str, quote: str) -> str:
    """Return the exchange rate between two ISO currency codes."""
    return "83.4"

bound = model.bind_tools([get_rate], tool_choice="any", parallel_tool_calls=False)
reply = bound.invoke("USD to INR?")
print(reply.tool_calls)        # [{"name": "get_rate", "args": {...}, "id": "..."}]
```

`tool_choice="any"` forces some tool; a tool name forces that tool. Server-side tools run by the provider are bound as dicts, for example `model.bind_tools([{"type": "web_search"}])`.

**Structured output on a bare model.**

```python
from pydantic import BaseModel

class Dispute(BaseModel):
    category: str
    amount: float | None

structured = model.with_structured_output(Dispute, method="json_schema", include_raw=False)
structured.invoke("I was charged 49.99 twice.")     # -> Dispute(...)
```

| `method` | How |
| --- | --- |
| `"json_schema"` | Provider-native structured output |
| `"function_calling"` | A forced tool call matching the schema |
| `"json_mode"` | Valid JSON only; describe the schema in the prompt |

`include_raw=True` returns a dict with `raw`, `parsed` and `parsing_error`.

**Other features.**

| Feature | How |
| --- | --- |
| Rate limiting | `from langchain.rate_limiters import InMemoryRateLimiter`; `InMemoryRateLimiter(requests_per_second=..., check_every_n_seconds=..., max_bucket_size=...)`. Limits request count, within one process |
| Token usage | `AIMessage.usage_metadata`, or `get_usage_metadata_callback()` from `langchain_core.callbacks` as a context manager |
| Runtime-configurable model | `init_chat_model(temperature=0)` with no model, then `config={"configurable": {"model": "..."}}` per call |
| Reasoning | `reasoning_effort="high"`; reasoning arrives as `reasoning` content blocks |
| Prompt caching | Automatic on some providers; explicit keys or the provider caching middleware on others |
| Model profile | `model.profile`, a dict of capabilities such as `max_input_tokens` and `tool_calling` (beta) |
| Log probabilities | `.bind(logprobs=True)`, read from `response_metadata` |
| Local models | `ChatOllama` |

**Exceptions.** `langchain_core.exceptions` has typed errors such as `ModelRateLimitError`, `ModelTimeoutError`, `ModelAuthenticationError` and `ContextOverflowError`, each with an `is_retryable` flag.

## Messages and content blocks

A conversation is a list of typed messages, and each message's content can be read as a list of standard blocks that look the same for every provider.

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

messages = [
    SystemMessage("You are a payments support assistant."),
    HumanMessage("Why was my card declined?"),
]
reply = model.invoke(messages)                      # AIMessage

# the dict form is equivalent
model.invoke([{"role": "user", "content": "Why was my card declined?"}])
```

| Class | Role | Notes |
| --- | --- | --- |
| `SystemMessage` | system | Standing instructions |
| `HumanMessage` | user | May carry images, files, audio |
| `AIMessage` | assistant | Text, tool calls, metadata |
| `ToolMessage` | tool | One tool's result; needs `tool_call_id` |
| `AIMessageChunk` | assistant | A streamed fragment |

| Attribute | On | Meaning |
| --- | --- | --- |
| `content` | all | A string, or a list of blocks |
| `content_blocks` | all | The standardised, typed view of `content` |
| `text` | all | Plain text of the message |
| `tool_calls` | `AIMessage` | List of `{name, args, id}`; empty if none |
| `usage_metadata` | `AIMessage` | `input_tokens`, `output_tokens`, `total_tokens` |
| `response_metadata` | `AIMessage` | Provider data, including the finish reason |
| `id`, `name` | all | Identifier; optional sender name |
| `tool_call_id` | `ToolMessage` | Must match the id of the call it answers |
| `artifact` | `ToolMessage` | Data for your application that is not sent to the model |

**Standard content blocks.**

| Group | Types |
| --- | --- |
| Core | `text`, `reasoning`, `refusal` |
| Multimodal | `image`, `audio`, `video`, `file`, `text-plain`; each takes `url`, or `base64` with `mime_type`, or a file id |
| Tool calling | `tool_call`, `tool_call_chunk`, `invalid_tool_call` |
| Server-side tools | `server_tool_call`, `server_tool_call_chunk`, `server_tool_result` |
| Escape hatch | `non_standard` for provider-specific data |

**Multimodal input.**

```python
message = {
    "role": "user",
    "content": [
        {"type": "text", "text": "What does this statement show?"},
        {"type": "image", "url": "https://example.com/statement.png"},
    ],
}
model.invoke([message])
```

**Finish reasons** are normalised to `stop`, `length`, `context_exceeded`, `tool_call`, `content_filter`, `refusal`, `error` or `other` where the integration supports it.

**Serialising.** `dumpd(message)` and `load(data)` from `langchain_core.load`. Never `load` untrusted data: it instantiates objects.

## Tools

A tool is a typed Python function; the type hints become its input schema and the docstring becomes the description the model reads.

```python
from pydantic import BaseModel, Field
from langchain.tools import tool

@tool
def get_transaction(txn_id: str) -> dict:
    """Return status and amount for a transaction id."""
    return {"id": txn_id, "status": "settled", "amount": 249.0}

class RefundInput(BaseModel):
    txn_id: str = Field(description="Transaction to refund")
    amount: float = Field(description="Amount in the transaction currency")

@tool("issue_refund", description="Refund part or all of a transaction.", args_schema=RefundInput)
def issue_refund(txn_id: str, amount: float) -> str:
    return f"refunded {amount} on {txn_id}"
```

| `@tool` option | Effect |
| --- | --- |
| First positional string | Tool name; default is the function name |
| `description` | Overrides the docstring |
| `args_schema` | A Pydantic model or a JSON Schema dict |
| `return_direct=True` | Ends the agent loop after the tool runs, if every call in that step is `return_direct` |

Type hints are required. `config` and `runtime` are reserved argument names.

**Return types.** A string becomes a `ToolMessage`. A dict or object is serialised. A list of content blocks returns multimodal results. A `Command` updates agent state.

**ToolRuntime.** Declare a `runtime: ToolRuntime` parameter to reach the agent's state and services. It is hidden from the model.

| Field | Gives |
| --- | --- |
| `runtime.state` | Short-term state, such as `runtime.state["messages"]` |
| `runtime.context` | Immutable per-run data passed as `context=` |
| `runtime.store` | The long-term store |
| `runtime.stream_writer` | Emit custom streaming updates |
| `runtime.config` | The `RunnableConfig`: callbacks, tags, metadata |
| `runtime.tool_call_id` | Id of the current call |
| `runtime.execution_info` | Thread id, run id, attempt number (recent versions) |

```python
from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime
from langchain.messages import ToolMessage
from langgraph.types import Command

@dataclass
class Context:
    user_id: str

@tool
def my_limits(runtime: ToolRuntime[Context]) -> str:
    """Return the caller's transfer limits."""
    item = runtime.store.get(("limits",), runtime.context.user_id)
    return str(item.value) if item else "no limits on file"

@tool
def set_language(lang: str, runtime: ToolRuntime) -> Command:
    """Record the user's preferred language."""
    return Command(update={
        "language": lang,
        "messages": [ToolMessage(f"Language set to {lang}.", tool_call_id=runtime.tool_call_id)],
    })
```

A `Command` that updates state must include a `ToolMessage` with the matching `tool_call_id`.

**Errors.** Add `ToolErrorMiddleware` or `ToolRetryMiddleware`, or write a `@wrap_tool_call` handler that catches the exception and returns a `ToolMessage` describing it (see Middleware).

**Other tool kinds.**

- Server-side tools: run by the provider, such as web search or code execution; enabled per integration.
- Headless tools: schema only on the server; the graph interrupts and the client executes.
- MCP tools: discovered from an MCP server (see MCP below).
- `ToolNode`: the LangGraph node that executes tool calls, for hand-built graphs.

## Agents

`create_agent` returns a compiled LangGraph graph that runs the model-and-tools loop until the model stops calling tools.

```python
from dataclasses import dataclass
from langchain.agents import create_agent, AgentState
from langgraph.checkpoint.memory import InMemorySaver

@dataclass
class Context:
    user_id: str

class State(AgentState):          # AgentState has one built-in field: messages
    language: str

agent = create_agent(
    model="anthropic:claude-sonnet-4-6",
    tools=[get_transaction, issue_refund],
    system_prompt="You are a payments support assistant.",
    middleware=[],
    response_format=None,
    state_schema=State,
    context_schema=Context,
    checkpointer=InMemorySaver(),
    store=None,
    name="support_agent",
)
```

| Parameter | Purpose |
| --- | --- |
| `model` | A `"provider:model"` string or a model instance |
| `tools` | Functions, `@tool` objects, or provider tool dicts |
| `system_prompt` | A string or `SystemMessage`; use `@dynamic_prompt` middleware for a per-request prompt |
| `middleware` | Ordered list of hooks around the loop |
| `response_format` | A schema for the final answer (see Structured output) |
| `state_schema` | Subclass of `AgentState` adding fields |
| `context_schema` | Dataclass of immutable per-run data |
| `checkpointer` | Saves state per thread; required for memory and interrupts |
| `store` | Long-term memory across threads |
| `name` | Identifies the agent in traces and when used as a subgraph |

**Invoke.**

```python
config = {"configurable": {"thread_id": "case-42"}}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Refund 20 on T-88213"}], "language": "en"},
    config=config,
    context=Context(user_id="u-17"),
)
print(result["messages"][-1].text)
```

| Result key | Holds |
| --- | --- |
| `messages` | Full history of the thread |
| `structured_response` | The validated object, when `response_format` is set |
| Custom keys | Your `state_schema` fields |

Reuse the same `thread_id` to continue a conversation. `ainvoke`, `stream` and `astream` take the same arguments.

**Bounding the loop.** Add `ModelCallLimitMiddleware(run_limit=...)` and `ToolCallLimitMiddleware(...)`. As a LangGraph graph the agent also honours `config={"recursion_limit": n}`; that key comes from LangGraph and was not on the agents page read for this reference.

**Dynamic behaviour** is done in middleware, not in `create_agent` arguments: choose a model per request with `@wrap_model_call`, filter tools with `request.override(tools=...)`, build the prompt with `@dynamic_prompt`.

## Middleware

Middleware is how every cross-cutting behaviour is added to an agent: hooks run before and after the model, and wrap model and tool calls.

**Built-in middleware.** From `langchain.agents.middleware` unless noted, per the [prebuilt middleware page](https://docs.langchain.com/oss/python/langchain/middleware/built-in).

| Class | Does | Main parameters |
| --- | --- | --- |
| `SummarizationMiddleware` | Summarises older history near a token limit | `model`, `trigger`, `keep` |
| `ContextEditingMiddleware` | Clears old tool outputs as context grows | `edits` (such as `ClearToolUsesEdit`) |
| `HumanInTheLoopMiddleware` | Pauses chosen tool calls for approval | `interrupt_on`, `interrupt_mode` |
| `PIIMiddleware` | Detects and redacts, masks, hashes or blocks PII | `pii_type`, `strategy`, `detector`, `apply_to_input`, `apply_to_output`, `apply_to_tool_results` |
| `ModelCallLimitMiddleware` | Caps model calls | `thread_limit`, `run_limit`, `exit_behavior` |
| `ToolCallLimitMiddleware` | Caps tool calls, overall or per tool | `tool_name`, `thread_limit`, `run_limit`, `exit_behavior` |
| `ModelRetryMiddleware` | Retries failed model calls with backoff | `max_retries`, `retry_on`, `backoff_factor`, `initial_delay`, `max_delay`, `jitter` |
| `ToolRetryMiddleware` | Retries failed tool calls with backoff | `max_retries`, `tools`, `retry_on`, `on_failure` |
| `ToolErrorMiddleware` | Turns tool exceptions into error `ToolMessage`s | `on_error`, `tools` |
| `ModelFallbackMiddleware` | Falls back to other models on failure | `first_model`, further models |
| `LLMToolSelectorMiddleware` | A small model picks relevant tools first | `model`, `max_tools`, `always_include` |
| `ProviderToolSearchMiddleware` | Defers tools behind provider tool search | `searchable_tools` |
| `TodoListMiddleware` | Adds a `write_todos` planning tool | `system_prompt` |
| `ShellToolMiddleware` | A persistent shell session | `workspace_root`, `execution_policy`, `redaction_rules` |
| `FilesystemFileSearchMiddleware` | Glob and grep over files | `root_path`, `use_ripgrep` |
| `LLMToolEmulator` | Replaces tool execution with model-written results, for tests | `tools`, `model` |
| `FilesystemMiddleware`, `SubAgentMiddleware` | File tools; a `task` tool that spawns subagents | Imported from the `deepagents` package |

Provider-specific middleware also exists for Anthropic (prompt caching, bash, text editor, memory, file search), AWS Bedrock (prompt caching) and OpenAI (moderation).

**Hooks.**

| Hook | Runs | Style |
| --- | --- | --- |
| `before_agent` | Once per invocation, at the start | Node: returns a state update dict or `None` |
| `before_model` | Before each model call | Node |
| `wrap_model_call(request, handler)` | Around each model call | Wrap: you decide whether and how often to call `handler` |
| `after_model` | After each model response | Node |
| `wrap_tool_call(request, handler)` | Around each tool call | Wrap: returns a `ToolMessage` or `Command` |
| `after_agent` | Once, at the end | Node |

Each has a decorator of the same name, plus `@dynamic_prompt` for the system prompt.

**Order.** For `middleware=[m1, m2, m3]`: `before_*` run m1, m2, m3; `wrap_*` nest with m1 outermost; `after_*` run m3, m2, m1.

**Jumping.** A node hook can return a `jump_to` key with the value `"end"`, `"tools"` or `"model"`, if it declared that target with `can_jump_to`.

**Example 1: decorators.**

```python
from langchain.agents.middleware import (
    dynamic_prompt, wrap_model_call, wrap_tool_call, ModelRequest, ModelResponse,
)
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage

small = init_chat_model("anthropic:claude-haiku-4-5")
large = init_chat_model("anthropic:claude-sonnet-4-6")

@dynamic_prompt
def prompt(request: ModelRequest) -> str:
    return f"You support user {request.runtime.context.user_id}. Be brief."

@wrap_model_call
def route_model(request: ModelRequest, handler) -> ModelResponse:
    model = large if len(request.state["messages"]) > 10 else small
    return handler(request.override(model=model))

@wrap_tool_call
def tool_errors(request, handler):
    try:
        return handler(request)
    except Exception as exc:
        return ToolMessage(f"Tool failed: {exc}", tool_call_id=request.tool_call["id"])

agent = create_agent(large, tools=[get_transaction], context_schema=Context,
                     middleware=[prompt, route_model, tool_errors])
```

**Example 2: a class with state.** Adapted from the [custom middleware page](https://docs.langchain.com/oss/python/langchain/middleware/custom).

```python
from typing import Any
from typing_extensions import NotRequired
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.messages import AIMessage
from langgraph.runtime import Runtime

class BudgetState(AgentState):
    model_calls: NotRequired[int]

class Budget(AgentMiddleware[BudgetState]):
    state_schema = BudgetState

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: BudgetState, runtime: Runtime) -> dict[str, Any] | None:
        if state.get("model_calls", 0) >= 20:
            return {"messages": [AIMessage("Step limit reached.")], "jump_to": "end"}
        return None

    def after_model(self, state: BudgetState, runtime: Runtime) -> dict[str, Any] | None:
        return {"model_calls": state.get("model_calls", 0) + 1}
```

A middleware class can also ship its own `tools` and extend state through `state_schema`.

**Guardrails as middleware.** Layer them in list order: a deterministic `before_agent` filter, `PIIMiddleware` on input and output, `HumanInTheLoopMiddleware` on sensitive tools, then a model-based `after_agent` check. PII types built in are `email`, `credit_card` (Luhn-checked), `ip`, `mac_address` and `url`; strategies are `redact`, `mask`, `hash` and `block`.

## Structured output

Pass a schema as `response_format` and the agent's final answer arrives validated in `result["structured_response"]`.

| `response_format` | Behaviour |
| --- | --- |
| A schema type directly | Uses the provider's native structured output if the model has it, otherwise a tool call |
| `ToolStrategy(schema, ...)` | Always via a tool call; works on any tool-calling model |
| `ProviderStrategy(schema, strict=...)` | Always provider-native |
| `None` | Free text |

| Schema type | Returned as |
| --- | --- |
| Pydantic `BaseModel` | A validated instance |
| Dataclass, `TypedDict` | A dict |
| JSON Schema dict | A dict; must be wrapped in a strategy and have a top-level `title` and `description` |
| Union of schemas | `ToolStrategy` only; the model picks one |

**`ToolStrategy` options.** `tool_message_content` sets the text recorded in history. `handle_errors` controls retries on validation failure:

| `handle_errors` | Effect |
| --- | --- |
| `True` (default) | Retry on any error with a default message |
| A string | Retry with that fixed message |
| An exception type or tuple | Retry only on those; others raise |
| A callable | Build the retry message from the exception |
| `False` | No retry; the error propagates |

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import (
    ToolStrategy, ProviderStrategy,
    StructuredOutputValidationError, MultipleStructuredOutputsError,
)

class Dispute(BaseModel):
    """A classified card dispute."""
    category: str = Field(description="fraud, duplicate, merchant_dispute or other")
    amount: float | None = Field(description="Disputed amount, if stated")

agent = create_agent(
    "anthropic:claude-sonnet-4-6",
    tools=[get_transaction],
    response_format=ToolStrategy(Dispute, handle_errors=True),
)
result = agent.invoke({"messages": [{"role": "user", "content": "Charged 49.99 twice on T-88213"}]})
result["structured_response"]        # Dispute(category="duplicate", amount=49.99)
```

Errors raised when retries are off or exhausted: `StructuredOutputValidationError` (schema mismatch) and `MultipleStructuredOutputsError` (the model produced more than one).

## Memory

Short-term memory is the thread's state saved by a checkpointer; long-term memory is a separate key-value store shared across threads.

**Short-term: checkpointer plus `thread_id`.**

```python
from langgraph.checkpoint.memory import InMemorySaver          # tests and development
from langgraph.checkpoint.postgres import PostgresSaver        # production

agent = create_agent(model, tools=[...], checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "case-42"}}
agent.invoke({"messages": [{"role": "user", "content": "My name is Asha."}]}, config)
agent.invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, config)
```

`PostgresSaver` needs `langgraph-checkpoint-postgres` and `psycopg[binary]`, and one call to `checkpointer.setup()` to create its tables. Other backends, such as SQLite, are listed in the LangGraph persistence documentation.

**Keeping long conversations inside the window.**

| Technique | How |
| --- | --- |
| Summarise | `SummarizationMiddleware(model=..., trigger=("tokens", 4000), keep=("messages", 20))` |
| Trim | A `@before_model` hook returning `RemoveMessage(id=REMOVE_ALL_MESSAGES)` followed by the messages to keep |
| Delete | Return `RemoveMessage(id=m.id)` for specific messages |
| Clear tool output | `ContextEditingMiddleware` |

When removing messages keep the history valid: some providers need a leading user message, and every tool call needs its result.

**Long-term: the store.** Items are JSON documents addressed by a namespace tuple and a key.

```python
from langgraph.store.memory import InMemoryStore               # development
from langgraph.store.postgres import PostgresStore             # production
from langgraph.store.base import IndexConfig

store = InMemoryStore(index=IndexConfig(embed=embeddings, dims=1536))   # index is optional

store.put(("users", "u-17"), "prefs", {"language": "hi", "tone": "formal"})
item = store.get(("users", "u-17"), "prefs")                  # item.value
hits = store.search(("users",), query="language preference")   # semantic; needs an index

agent = create_agent(model, tools=[my_limits], store=store, context_schema=Context)
```

| Call | Purpose |
| --- | --- |
| `store.put(namespace, key, value)` | Write a dict |
| `store.get(namespace, key)` | Read one item, or `None` |
| `store.search(namespace, filter={...}, query="...")` | `filter` matches fields exactly; `query` ranks by similarity |

Tools reach the store through `runtime.store` and identify the user through `runtime.context` (see Tools). `dims` must equal the embedding size.

**Which to use.**

| Need | Use |
| --- | --- |
| Remember this conversation | Checkpointer |
| Resume after a crash or a human approval | Checkpointer |
| Remember a user across conversations | Store |
| Per-request facts such as user id or tenant | `context`, not memory |

## Streaming and human-in-the-loop

`agent.stream` emits progress as the loop runs, and an interrupt pauses the loop for a person and resumes it from the checkpoint.

**Stream modes.**

| `stream_mode` | Yields |
| --- | --- |
| `"updates"` | The state change after each step |
| `"messages"` | `(token, metadata)` pairs from every model call; `metadata["langgraph_node"]` names the node |
| `"custom"` | Whatever your code writes with `get_stream_writer()` |

Pass a list for several at once. With `version="v2"` each chunk is a dict with `type`, `ns` and `data`.

```python
from langgraph.config import get_stream_writer

def lookup(txn_id: str) -> str:
    """Look up a transaction."""
    get_stream_writer()(f"looking up {txn_id}")       # appears in the custom stream
    return "settled"

for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Status of T-88213?"}]},
    stream_mode=["updates", "messages", "custom"],
    version="v2",
):
    if chunk["type"] == "messages":
        token, metadata = chunk["data"]
        print(token.text, end="")
    else:
        print(chunk["type"], chunk["data"])
```

**Event streaming.** A newer typed interface over the same run:

```python
stream = agent.stream_events({"messages": [...]}, config=config, version="v3")
for kind, item in stream.interleave("messages", "tool_calls"):
    if kind == "messages":
        for token in item.text:
            print(token, end="")
    else:
        print(item.tool_name, item.input)
final_state = stream.output
```

Other points: add `subgraphs=True` to see tokens from nested agents; partial tool arguments arrive as `tool_call_chunks`; pass `streaming=False` (or `disable_streaming=True`) on a model to keep it out of the stream.

**Human-in-the-loop.** Needs a checkpointer and a `thread_id`.

```python
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

agent = create_agent(
    model,
    tools=[get_transaction, issue_refund],
    middleware=[HumanInTheLoopMiddleware(interrupt_on={
        "issue_refund": {"allowed_decisions": ["approve", "edit", "reject"]},
        "get_transaction": False,                      # never interrupt
    })],
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "case-42"}}

result = agent.invoke({"messages": [{"role": "user", "content": "Refund 20 on T-88213"}]},
                      config=config, version="v2")
print(result.interrupts)                               # pending actions and allowed decisions

agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config=config, version="v2")
```

| `interrupt_on` value | Meaning |
| --- | --- |
| `True` | Interrupt; all decisions allowed |
| `False` | Auto-approve |
| A dict | `allowed_decisions`, optional `description`, optional `when` predicate on the call's arguments |

| Decision | Payload | Effect |
| --- | --- | --- |
| Approve | `{"type": "approve"}` | Runs the call as proposed |
| Edit | `{"type": "edit", "edited_action": {"name": ..., "args": {...}}}` | Runs with new arguments |
| Reject | `{"type": "reject", "message": ...}` | Skips; the message goes back to the model as feedback |
| Respond | `{"type": "respond", "message": ...}` | Skips; the message is returned as a successful tool result |

Use reject, not respond, to deny an action with side effects: respond tells the model the tool succeeded. By default one interrupt covers all gated calls in a model turn and decisions are given in order; `interrupt_mode="per_call"` raises one per call.

## Retrieval components

Five interfaces cover the RAG pipeline of Part 4: document, loader, splitter, embeddings and vector store, with a retriever as the view an agent uses.

| Component | Import | Key methods |
| --- | --- | --- |
| `Document` | `langchain_core.documents` | Fields `page_content`, `metadata`, `id` |
| Loaders | Per integration, such as `langchain_community.document_loaders` | `load()`, `lazy_load()` returning documents |
| `RecursiveCharacterTextSplitter` | `langchain_text_splitters` | `split_documents(docs)`, `split_text(text)` |
| Embeddings | Provider package, such as `langchain_openai.OpenAIEmbeddings` | `embed_query(text)`, `embed_documents(texts)` |
| `InMemoryVectorStore` | `langchain_core.vectorstores` | `add_documents`, `similarity_search`, `similarity_search_with_score`, `as_retriever` |

```python
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain.tools import tool

docs = [Document(page_content=text, metadata={"source": "refund-policy.md"})]

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
store = InMemoryVectorStore(embeddings)
store.add_documents(documents=chunks)

hits = store.similarity_search("How long do refunds take?", k=3)
doc, score = store.similarity_search_with_score("refund time")[0]

retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 3})

@tool
def search_policy(query: str) -> str:
    """Search the refund and chargeback policy."""
    return "\n\n".join(d.page_content for d in retriever.invoke(query))

agent = create_agent(model, tools=[search_policy])      # agentic RAG: retrieval is a tool
```

| `search_type` | Behaviour |
| --- | --- |
| `"similarity"` | Top-k nearest (default) |
| `"mmr"` | Maximal marginal relevance: trades similarity for diversity |
| `"similarity_score_threshold"` | Only results above a score |

**Notes.**

- Score meaning differs by store: for some it is a distance, where lower is closer. Check before applying a threshold.
- `InMemoryVectorStore` is for development. Production stores (pgvector, OpenSearch, Pinecone, Chroma and others) implement the same interface from their own packages; see the [vector store integrations](https://docs.langchain.com/oss/python/integrations/vectorstores/index).
- In 1.x the pre-built retrieval chains and specialised retrievers, such as `MultiQueryRetriever`, live in `langchain-classic`. The current pattern is the one above: wrap the retriever as a tool.

## MCP, multi-agent, testing and tracing

**MCP.** Since 1.4 LangChain has its own adapter; the older separate package still appears in most examples online.

```python
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter              # pip install "langchain[mcp]"; beta, >= 1.4.0

async with MCPAdapter("https://example.com/mcp") as adapter:
    tools = await adapter.list_tools()
    agent = create_agent("anthropic:claude-sonnet-4-6", tools)
```

| Target passed to `MCPAdapter` | Transport |
| --- | --- |
| An `http(s)` URL string | Streamable HTTP |
| A `Path` to a script | stdio subprocess |
| An in-process FastMCP server | No socket or subprocess |
| An `MCPConfig` dict with an `mcpServers` key | Several servers at once |

The earlier route is `MultiServerMCPClient` from `langchain_mcp_adapters.client`, configured with a dict of servers (each with `transport` and `url` or `command`) and `await client.get_tools()`. A migration guide covers moving from it to `MCPAdapter`.

**Multi-agent patterns.** Four are documented, plus hand-built LangGraph workflows.

| Pattern | How it works | Best when |
| --- | --- | --- |
| Subagents | A main agent calls other agents as tools; each call gets a clean context | Parallel or separable sub-tasks; teams owning separate agents |
| Handoffs | Agents transfer control to each other through tool calls | A conversation moves between specialists who talk to the user directly |
| Skills | One agent loads specialised prompts and knowledge on demand | Many capabilities, one conversation |
| Router | A classification step sends the input to one or more agents and merges results | Distinct input categories; fan-out across sources |

```python
from langchain.tools import tool

researcher = create_agent(model, tools=[search_policy])

@tool("research", description="Research a policy question and return findings.")
def call_researcher(query: str) -> str:
    result = researcher.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content         # the supervisor sees only this

supervisor = create_agent(model, tools=[call_researcher, issue_refund])
```

The subagent must put its findings in its final message, because nothing else is returned.

**Unit testing.** A fake model returns scripted replies, so agent logic runs without network calls.

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

def test_agent_calls_lookup():
    fake = GenericFakeChatModel(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "get_transaction",
                                           "args": {"txn_id": "T-1"}, "id": "c1"}]),
        AIMessage(content="It settled."),
    ]))
    agent = create_agent(fake, tools=[get_transaction], checkpointer=InMemorySaver())
    out = agent.invoke({"messages": [{"role": "user", "content": "status of T-1?"}]},
                       {"configurable": {"thread_id": "t"}})
    assert out["messages"][-1].content == "It settled."
```

Mark tests that call real providers with a pytest marker such as `@pytest.mark.integration` and run them separately. `LLMToolEmulator` middleware stands in for tools. Trajectory evaluators live in the AgentEvals package.

**Tracing with LangSmith.** Set environment variables; no code change is needed. These names are from recall, not from a page opened for this reference, so confirm them in the [observability page](https://docs.langchain.com/oss/python/langchain/observability).

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY=...
export LANGSMITH_PROJECT=payments-support
```

Traces contain prompts, tool arguments and outputs. Apply `PIIMiddleware` before data reaches the model, and treat the trace store as holding production data.

**Deployment.** An agent is a LangGraph graph, so it deploys wherever LangGraph does: your own service around `agent.invoke`, or the managed LangSmith deployment, which provisions the checkpointer for you.

## Legacy map

Most tutorials predate 1.0; this table translates the names they use.

The first three rows are from the [v1 release notes](https://docs.langchain.com/oss/python/releases/langchain-v1). The rest are from recall of the pre-1.0 API and should be checked against the migration guide before a large port.

| Pre-1.0 name | 1.x equivalent |
| --- | --- |
| `langgraph.prebuilt.create_react_agent` | `langchain.agents.create_agent` |
| Legacy chains, `langchain.retrievers.*`, `hub`, `OutputFixingParser` | Same names under `langchain_classic` |
| `langchain-community` re-exports from `langchain` | Import from `langchain_community` |
| `initialize_agent`, `AgentExecutor` | `create_agent` |
| `LLMChain(prompt=..., llm=...)` | Call the model directly, or `create_agent` with a `system_prompt` |
| `ConversationBufferMemory` | A checkpointer plus `thread_id` |
| `ConversationSummaryMemory` | `SummarizationMiddleware` |
| `RetrievalQA`, `ConversationalRetrievalChain` | A retriever wrapped as a tool on an agent |
| `langchain.schema.HumanMessage` and friends | `langchain.messages` |
| `langchain.chat_models.ChatOpenAI` | `langchain_openai.ChatOpenAI`, or `init_chat_model("openai:...")` |
| `langchain.text_splitter` | `langchain_text_splitters` |
| `langchain.embeddings.OpenAIEmbeddings` | `langchain_openai.OpenAIEmbeddings` |
| `PydanticOutputParser` with format instructions | `response_format=` or `with_structured_output` |
| `StructuredTool.from_function` | `@tool` (the class still exists in `langchain_core.tools`) |
| Callbacks for tracing | LangSmith environment variables; callbacks remain for custom handlers |

**LCEL.** The pipe syntax (`prompt | model | parser`) and the `Runnable` interface still exist in `langchain-core`, and every model, tool and agent is a runnable with `invoke`, `stream` and `batch`. The 1.x documentation no longer leads with it: agents and middleware replace most composed chains, and LangGraph replaces the rest.

**Porting order that works.**

1. Upgrade packages and fix imports with the table above; install `langchain-classic` to keep old chains running unchanged.
2. Replace agent constructors with `create_agent`.
3. Replace memory classes with a checkpointer.
4. Move prompt-side policy (PII, limits, approvals) into middleware.
5. Retire `langchain-classic` usages before its maintenance window ends in December 2026.

**Not covered here.** Frontend and generative-UI helpers, voice agents, the Deep Agents harness, LangGraph's graph API beyond what agents use (see Part 6), and the per-provider integration pages.
