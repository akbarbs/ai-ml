# LangGraph reference and use cases

The LangGraph Python API by component, with examples that were run, followed by the graph shapes that fit common problems.

## Install and mental model

LangGraph runs a program as a graph of functions that read and write one shared state, saving that state after every step.

**How this page was checked.** Every example here was run against `langgraph` 1.2.24 installed from PyPI in November 2026, with `langchain-core` 1.8.5. Outputs shown in comments are real. Signatures quoted were read from the installed package. No model API was called: nodes that would call an LLM use stand-in functions, so the control flow is what was verified.

```bash
pip install -U langgraph                      # brings langgraph-checkpoint and langgraph-prebuilt
pip install -U langgraph-checkpoint-postgres  # production checkpointer and store
```

**Five words.**

| Term | Meaning |
| --- | --- |
| State | A typed dictionary shared by every node |
| Node | A function: state in, partial update out |
| Edge | Which node runs next; fixed or decided by a function |
| Super-step | One round in which all scheduled nodes run, then their updates are merged |
| Checkpoint | The saved state after a super-step, keyed by a thread id |

**How a run executes.**

1. The input is written into state.
2. Nodes reachable from `START` are scheduled.
3. All scheduled nodes run, in parallel if there are several. Each returns a partial update.
4. Updates are merged into state, using each key's reducer.
5. A checkpoint is written if a checkpointer is attached.
6. Outgoing edges decide the next set of nodes. Repeat from step 3 until nothing is scheduled or the recursion limit is hit.

Nodes in the same super-step do not see each other's updates. That is why two parallel nodes writing the same key need a reducer.

**Smallest complete graph.**

```python
import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    amount: float
    notes: Annotated[list[str], operator.add]     # reducer: append
    risk: str

def score(state: State):
    return {"risk": "high" if state["amount"] > 1000 else "low", "notes": ["scored"]}

def auto(state: State):
    return {"notes": ["auto-approved"]}

def review(state: State):
    return {"notes": ["sent to review"]}

def route(state: State) -> Literal["auto", "review"]:
    return "review" if state["risk"] == "high" else "auto"

g = StateGraph(State)
g.add_node("score", score)
g.add_node("auto", auto)
g.add_node("review", review)
g.add_edge(START, "score")
g.add_conditional_edges("score", route)
g.add_edge("auto", END)
g.add_edge("review", END)
app = g.compile()

print(app.invoke({"amount": 250.0, "notes": []}))
# {'amount': 250.0, 'notes': ['scored', 'auto-approved'], 'risk': 'low'}
print(app.invoke({"amount": 5000.0, "notes": []}))
# {'amount': 5000.0, 'notes': ['scored', 'sent to review'], 'risk': 'high'}
```

**Relation to LangChain.** `create_agent` builds one particular graph for you: a model node, a tools node and a loop between them. Use LangGraph directly when you need a shape that is not that loop.

## State

The state schema declares the keys, and a reducer on each key declares how an update combines with the value already there.

```python
StateGraph(state_schema, context_schema=None, *, input_schema=None, output_schema=None)
```

| Schema | Purpose |
| --- | --- |
| `state_schema` | All keys nodes may read and write. A `TypedDict`, dataclass or Pydantic model |
| `input_schema` | The subset accepted from the caller |
| `output_schema` | The subset returned to the caller |
| `context_schema` | Immutable per-run data, such as a user id; not part of state |

**Reducers.**

| Declaration | On update |
| --- | --- |
| `key: str` (no reducer) | The new value replaces the old |
| `key: Annotated[list, operator.add]` | The new list is appended |
| `messages: Annotated[list, add_messages]` | Messages are appended; one with an existing id replaces that message |
| `key: Annotated[T, your_function]` | `your_function(old, new)` returns the merged value |

A key without a reducer written by two nodes in the same super-step raises an error. Give it a reducer.

**Messages.** `MessagesState` is a ready-made schema with one key, `messages`, using `add_messages`. Dict messages are converted to message objects.

```python
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage

def reply(state: MessagesState):
    return {"messages": [AIMessage(f"echo: {state['messages'][-1].content}")]}

m = StateGraph(MessagesState)
m.add_node("reply", reply)
m.add_edge(START, "reply")
m.add_edge("reply", END)
chat = m.compile(checkpointer=InMemorySaver())

cfg = {"configurable": {"thread_id": "t"}}
chat.invoke({"messages": [{"role": "user", "content": "hi"}]}, cfg)
out = chat.invoke({"messages": [{"role": "user", "content": "again"}]}, cfg)
print([(x.type, x.content) for x in out["messages"]])
# [('human', 'hi'), ('ai', 'echo: hi'), ('human', 'again'), ('ai', 'echo: again')]
```

The second call sent only the new message. The checkpointer supplied the history and the reducer appended to it.

**Design rules for state.**

- Keep it small and serialisable. It is written to the checkpoint store on every step.
- Store facts, not formatted prompts. Build prompts inside nodes.
- Put counters for loops in state, so the limit is enforced by an edge and survives a restart.
- Do not put secrets or card numbers in state; checkpoints are stored data.

## Nodes, edges, Send and Command

Four mechanisms decide what runs next: a fixed edge, a conditional edge, `Send` for a dynamic number of parallel branches, and `Command` for a node that both updates state and chooses its successor.

**Nodes.**

```python
g.add_node(name, fn, *, retry_policy=None, cache_policy=None, defer=False,
           input_schema=None, destinations=None, metadata=None, timeout=None)
```

A node function takes the state and may also take `config` or `runtime`. It returns a dict of keys to update, a `Command`, or nothing. `defer=True` holds the node until all other pending work has finished, which suits a final aggregation step.

**Edges.**

| Call | Meaning |
| --- | --- |
| `add_edge(START, "a")` | Entry point |
| `add_edge("a", "b")` | Always go from a to b |
| `add_edge("a", END)` | Finish after a |
| `add_edge(["a", "b"], "c")` | Run c once, after both a and b have finished (fan-in) |
| `add_conditional_edges("a", fn)` | `fn(state)` returns the next node name, a list of names, or `Send` objects |
| `add_conditional_edges("a", fn, {"x": "node1", "y": "node2"})` | Map the function's return values to node names |

Two edges leaving one node, or two from `START`, run both targets in parallel in the next super-step. Annotate a routing function's return type with `Literal[...]` so the drawn graph shows the possible branches.

**Send: map-reduce.** When the number of branches is only known at run time, return one `Send(node, payload)` per item. Each branch receives its own payload instead of the shared state.

```python
from langgraph.types import Send

class Batch(TypedDict):
    txns: list[dict]
    flags: Annotated[list[str], operator.add]

def fan_out(state: Batch):
    return [Send("check", {"txn": t}) for t in state["txns"]]

def check(state: dict):
    t = state["txn"]
    return {"flags": [t["id"]] if t["amount"] > 1000 else []}

b = StateGraph(Batch)
b.add_node("check", check)
b.add_conditional_edges(START, fan_out, ["check"])
b.add_edge("check", END)

txns = [{"id": "T1", "amount": 50}, {"id": "T2", "amount": 4000}, {"id": "T3", "amount": 2500}]
print(b.compile().invoke({"txns": txns, "flags": []})["flags"])
# ['T2', 'T3']
```

**Command: update and route together.** A node returns `Command(update=..., goto=...)` instead of a dict, so no separate edge is needed.

```python
from langgraph.types import Command

class Attempt(TypedDict):
    tries: int
    ok: bool

def attempt(state: Attempt) -> Command[Literal["attempt", "__end__"]]:
    tries = state["tries"] + 1
    ok = tries >= 3
    return Command(update={"tries": tries, "ok": ok}, goto=END if ok else "attempt")

c = StateGraph(Attempt)
c.add_node("attempt", attempt)
c.add_edge(START, "attempt")
loop = c.compile()
print(loop.invoke({"tries": 0, "ok": False}))
# {'tries': 3, 'ok': True}
```

| `Command` field | Use |
| --- | --- |
| `update` | State changes |
| `goto` | Next node name, a list of names, or `Send` objects |
| `resume` | The value to hand back to a paused `interrupt` |
| `graph=Command.PARENT` | From inside a subgraph, route in the parent graph (a handoff) |

**Which to use.**

| Situation | Mechanism |
| --- | --- |
| The next step is always the same | Fixed edge |
| A decision that only reads state | Conditional edge |
| The node making the decision also changes state | `Command` |
| One branch per item in a list | `Send` |
| A fixed set of parallel steps that must all finish | Two edges out, list edge in |

## Compile and run

`compile()` turns the builder into a runnable graph and is where persistence, caching and the store are attached.

```python
app = g.compile(checkpointer=None, *, cache=None, store=None,
                interrupt_before=None, interrupt_after=None, debug=False, name=None)
```

| `compile` argument | Purpose |
| --- | --- |
| `checkpointer` | Saves state per thread; required for memory, interrupts and time travel |
| `store` | Long-term key-value memory shared across threads |
| `cache` | Backend for nodes that declare a `cache_policy` |
| `interrupt_before`, `interrupt_after` | Static breakpoints at named nodes, mainly for debugging |
| `name` | Name used in traces and when the graph is a subgraph |

**Running.**

| Method | Returns |
| --- | --- |
| `invoke(input, config=None, *, context=None, ...)` | The final state |
| `stream(input, config=None, *, stream_mode=..., subgraphs=False, ...)` | An iterator of chunks |
| `ainvoke`, `astream` | Async forms |
| `get_state(config)`, `get_state_history(config)`, `update_state(config, values)` | Inspect and edit a thread (see Persistence) |
| `get_graph().draw_mermaid()` | A Mermaid diagram of the graph |

`input` is a dict matching the input schema, `None` to continue a thread from its checkpoint, or a `Command(resume=...)` to answer an interrupt.

**Config.**

```python
config = {
    "configurable": {"thread_id": "case-42"},   # which conversation or case
    "recursion_limit": 25,                        # maximum super-steps for this run
    "tags": ["disputes"], "metadata": {"tenant": "acme"},
}
```

The recursion limit is the safety net against an unbounded loop. Exceeding it raises `GraphRecursionError`:

```python
try:
    loop.invoke({"tries": -100, "ok": False}, {"recursion_limit": 5})
except Exception as e:
    print(type(e).__name__)        # GraphRecursionError
```

Treat it as a backstop. Put the intended limit in state and enforce it in an edge, so the graph ends cleanly instead of raising.

**Runtime context.** Data that is fixed for one run and should not be saved in state, such as the user id, tenant or a database handle, goes in `context`. Nodes receive it through a `runtime` parameter, together with the store.

```python
from dataclasses import dataclass
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

@dataclass
class Ctx:
    user_id: str

class Greeting(TypedDict):
    greeting: str

def greet(state: Greeting, runtime: Runtime[Ctx]):
    item = runtime.store.get(("users",), runtime.context.user_id)
    name = item.value["name"] if item else "stranger"
    return {"greeting": f"hello {name}"}

store = InMemoryStore()
store.put(("users",), "u-17", {"name": "Asha"})

r = StateGraph(Greeting, context_schema=Ctx)
r.add_node("greet", greet)
r.add_edge(START, "greet")
r.add_edge("greet", END)
hello = r.compile(store=store)

print(hello.invoke({"greeting": ""}, context=Ctx(user_id="u-17")))   # {'greeting': 'hello Asha'}
print(hello.invoke({"greeting": ""}, context=Ctx(user_id="u-99")))   # {'greeting': 'hello stranger'}
```

| Where data goes | Use for |
| --- | --- |
| State | What the graph computes and must remember within the thread |
| Context | Per-run inputs that never change: identity, tenant, clients |
| Store | Facts that outlive the thread: user preferences, learned memories |
| Config | Thread id, limits, tags and metadata for tracing |

## Persistence

A checkpointer saves the full state after every super-step under a thread id, which gives memory, crash recovery, human-in-the-loop and time travel from one mechanism.

| Checkpointer | Import | Use |
| --- | --- | --- |
| `InMemorySaver` | `langgraph.checkpoint.memory` | Tests and notebooks; lost on restart |
| `SqliteSaver` | `langgraph.checkpoint.sqlite` (package `langgraph-checkpoint-sqlite`) | Single-process local use |
| `PostgresSaver`, `AsyncPostgresSaver` | `langgraph.checkpoint.postgres` (package `langgraph-checkpoint-postgres`) | Production; call `.setup()` once |

Only `InMemorySaver` was exercised for this page; the other two are named from the documentation.

**Threads.** A thread is one independent sequence of checkpoints: a conversation, a case, a job. Reusing a `thread_id` continues it. A new id starts clean.

**Reading a thread.**

```python
from langgraph.checkpoint.memory import InMemorySaver

papp = g.compile(checkpointer=InMemorySaver())          # the graph from the first section
cfg = {"configurable": {"thread_id": "case-1"}}
papp.invoke({"amount": 5000.0, "notes": []}, cfg)

snap = papp.get_state(cfg)
print(snap.values)     # {'amount': 5000.0, 'notes': ['scored', 'sent to review'], 'risk': 'high'}
print(snap.next)       # ()   nothing left to run

history = list(papp.get_state_history(cfg))             # newest first
print([(h.next, h.values.get("risk")) for h in history])
# [((), 'high'), (('review',), 'high'), (('score',), None), (('__start__',), None)]
```

A snapshot has `values` (the state), `next` (nodes about to run), `config` (which identifies that checkpoint), `metadata` and `tasks`.

**Time travel.** Any checkpoint can be resumed, optionally after editing its state. `update_state` writes a new checkpoint that forks from the chosen one and returns its config; invoking with `None` as input continues from there.

```python
before = [h for h in history if h.next == ("score",)][0]        # the checkpoint before scoring
fork = papp.update_state(before.config, {"amount": 10.0})        # edit, creating a fork
print(papp.invoke(None, fork))
# {'amount': 10.0, 'notes': ['scored', 'auto-approved'], 'risk': 'low'}
```

The same run, replayed with a different amount, took the other branch. The original history is untouched.

**What it is for.**

| Need | How |
| --- | --- |
| Conversation memory | Same `thread_id` on each call |
| Resume after a crash | Invoke the thread again with `None`; finished steps are not repeated |
| Wait for a person | `interrupt` saves and stops; resume later (next section) |
| Debug a bad run | Walk `get_state_history`, replay from the step before the fault |
| Test a fix | Fork a production checkpoint and rerun with the new code |
| Audit | The checkpoint sequence records every state transition |

**Long-term memory** is separate: the store, a namespaced key-value space shared by all threads, shown under Compile and run. Use `InMemoryStore` for tests and `PostgresStore` in production.

**Cautions.**

- Checkpoints hold whatever is in state. Apply the retention, encryption and access rules you apply to the source data.
- Every step writes a checkpoint. Large state means large writes; keep documents out of state and store references.
- Changing the state schema or node names between deployments affects threads that are mid-run. Plan migrations for long-lived threads.

## Interrupts and human-in-the-loop

`interrupt(value)` pauses the graph inside a node, saves the state, and returns `value` to the caller; resuming with `Command(resume=x)` makes that same call return `x`.

```python
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

class Pay(TypedDict):
    amount: float
    status: str

def approve(state: Pay):
    decision = interrupt({"question": "Release payment?", "amount": state["amount"]})
    return {"status": "released" if decision == "approve" else "rejected"}

p = StateGraph(Pay)
p.add_node("approve", approve)
p.add_edge(START, "approve")
p.add_edge("approve", END)
pay = p.compile(checkpointer=InMemorySaver())          # a checkpointer is required

cfg = {"configurable": {"thread_id": "pay-7"}}
result = pay.invoke({"amount": 900.0, "status": "pending"}, cfg)
print(result["__interrupt__"][0].value)     # {'question': 'Release payment?', 'amount': 900.0}
print(pay.get_state(cfg).next)              # ('approve',)   paused at this node

# minutes or days later, possibly in another process:
print(pay.invoke(Command(resume="approve"), cfg))
# {'amount': 900.0, 'status': 'released'}
```

**Rules that follow from how it works.**

| Rule | Reason |
| --- | --- |
| A checkpointer and a `thread_id` are required | The pause is a saved checkpoint |
| On resume the node runs again from its first line | Code before `interrupt` executes twice |
| Keep side effects after the `interrupt`, or make them idempotent | Otherwise a payment or email is sent on both passes |
| The payload and the resume value must be serialisable | They are stored and may cross processes |
| Do not wrap `interrupt` in a bare `try/except` | It signals the pause by raising internally |
| Several interrupts in one node resume in order | Keep their order stable between runs |

**Patterns.**

| Pattern | Shape |
| --- | --- |
| Approve or reject | Interrupt before the irreversible node; route on the answer |
| Edit | Return the proposed action; the human sends back a corrected version, which the node uses |
| Ask for missing input | Interrupt with a question; loop until the answer validates |
| Review tool calls | Interrupt inside the tool or before the tools node, showing name and arguments |

**Static breakpoints.** `compile(interrupt_before=["node"])` pauses before a named node without code in the node. It is useful for stepping through a graph while debugging; use `interrupt()` for real approvals, because it can carry a payload and sit behind a condition.

**Who may resume.** The framework does not check. Record who approved in state, and authorise the resume call in your own service.

## Streaming

`stream()` yields output as each super-step completes, in one or more modes chosen by `stream_mode`.

| `stream_mode` | Each chunk is |
| --- | --- |
| `"values"` | The full state after each step |
| `"updates"` | Only what each node returned, keyed by node name |
| `"messages"` | LLM tokens as `(message_chunk, metadata)` from any model call inside a node |
| `"custom"` | Whatever nodes write with `get_stream_writer()` |
| `"checkpoints"`, `"tasks"`, `"debug"` | Checkpoint and task events, for tooling |

```python
print(list(app.stream({"amount": 5000.0, "notes": []}, stream_mode="updates")))
# [{'score': {'risk': 'high', 'notes': ['scored']}}, {'review': {'notes': ['sent to review']}}]

print(list(app.stream({"amount": 5000.0, "notes": []}, stream_mode="values")))
# [{'amount': 5000.0, 'notes': []},
#  {'amount': 5000.0, 'notes': ['scored'], 'risk': 'high'},
#  {'amount': 5000.0, 'notes': ['scored', 'sent to review'], 'risk': 'high'}]
```

**Several modes, and custom progress.** Pass a list; each chunk becomes a `(mode, data)` pair.

```python
from langgraph.config import get_stream_writer

def noisy(state: State):
    get_stream_writer()({"progress": "half way"})
    return {"notes": ["done"]}

n = StateGraph(State)
n.add_node("noisy", noisy)
n.add_edge(START, "noisy")
n.add_edge("noisy", END)

print(list(n.compile().stream({"amount": 1.0, "notes": []}, stream_mode=["updates", "custom"])))
# [('custom', {'progress': 'half way'}), ('updates', {'noisy': {'notes': ['done']}})]
```

**Choosing a mode.**

| You are building | Use |
| --- | --- |
| A progress display of which step finished | `updates` |
| A UI that mirrors the whole state | `values` |
| A chat interface that types as the model generates | `messages` |
| A long tool that reports its own progress | `custom` |
| A chat UI with step indicators | `["messages", "updates"]` |

Add `subgraphs=True` to receive output from nested graphs; chunks then carry a namespace saying which subgraph produced them. `astream` is the async form and takes the same arguments.

## Reliability

Retries, caching and durability are declared per node or per run, so failure handling is configuration instead of try/except scattered through the code.

**Retry policy.** Attached to a node; retries with exponential backoff.

```python
from langgraph.types import RetryPolicy

calls = {"n": 0}

def flaky(state: State):
    calls["n"] += 1
    if calls["n"] < 3:
        raise ConnectionError("upstream timeout")
    return {"notes": [f"ok after {calls['n']} tries"]}

f = StateGraph(State)
f.add_node("flaky", flaky, retry_policy=RetryPolicy(max_attempts=5, initial_interval=0.01))
f.add_edge(START, "flaky")
f.add_edge("flaky", END)
print(f.compile().invoke({"amount": 1.0, "notes": []}))
# {'amount': 1.0, 'notes': ['ok after 3 tries']}
```

| `RetryPolicy` field | Meaning |
| --- | --- |
| `max_attempts` | Total tries, including the first |
| `initial_interval` | Seconds before the first retry |
| `backoff_factor` | Multiplier applied to the interval each time |
| `max_interval` | Ceiling on the interval |
| `jitter` | Randomise intervals to avoid synchronised retries |
| `retry_on` | Exception types, or a function deciding whether to retry |

Retry transient faults such as timeouts and rate limits. Do not retry validation errors or anything that already had a side effect, unless the action is idempotent.

**Cache policy.** A node with a `cache_policy` is skipped when it has already run with the same input.

```python
from langgraph.types import CachePolicy
from langgraph.cache.memory import InMemoryCache

runs = {"n": 0}

class Calc(TypedDict):
    x: int
    y: int

def slow(state: Calc):
    runs["n"] += 1
    return {"y": state["x"] * 2}

c = StateGraph(Calc)
c.add_node("slow", slow, cache_policy=CachePolicy(ttl=60))     # seconds
c.add_edge(START, "slow")
c.add_edge("slow", END)
cached = c.compile(cache=InMemoryCache())

cached.invoke({"x": 5, "y": 0}); cached.invoke({"x": 5, "y": 0}); cached.invoke({"x": 6, "y": 0})
print(runs["n"])        # 2: the repeated input was served from cache
```

The cache key is derived from the node's input by default; pass `key_func` to control it. Never cache across tenants unless the tenant is part of the key.

**Durable execution.** With a checkpointer, a run that dies can be continued by invoking the same thread again with `None`; completed super-steps are not repeated. The `durability` argument of `invoke` and `stream` trades safety for speed:

| `durability` | Checkpoint is written | Trade-off |
| --- | --- | --- |
| `"sync"` | Before the next step starts | Safest, slowest |
| `"async"` | While the next step runs | Faster; a crash at the wrong moment can lose the latest step |
| `"exit"` | Only when the run ends or pauses | Fastest; no mid-run recovery |

The three values are from the installed package; the descriptions are from the LangGraph documentation and were not tested by crashing a process.

**What makes resumption safe.** The node that was interrupted runs again from its start. So:

- Make side effects idempotent: check whether the payment, ticket or email already exists before creating it.
- Keep one side effect per node, so a partial failure cannot leave two of three done.
- Keep non-deterministic calls (time, random, model output) inside nodes or tasks, so their results are checkpointed and not recomputed differently on replay.

**Errors.**

| Error | Cause |
| --- | --- |
| `GraphRecursionError` | More super-steps than `recursion_limit` |
| `InvalidUpdateError` | Two nodes wrote a key with no reducer in one step, or a node returned an unknown key |
| An exception from your node | Propagates after retries are exhausted; state stays at the last checkpoint |

To handle a failure inside the graph, catch it in the node and return a state update that an edge routes on, for example `{"error": "..."}` leading to an escalation node. That keeps failure paths visible in the graph.

## Subgraphs, prebuilt nodes and the functional API

**Subgraphs.** A compiled graph is a valid node. Shared state keys pass in and out automatically.

```python
class Sub(TypedDict):
    amount: float
    risk: str

def sub_score(s: Sub):
    return {"risk": "high" if s["amount"] > 1000 else "low"}

sg = StateGraph(Sub)
sg.add_node("sub_score", sub_score)
sg.add_edge(START, "sub_score")
sg.add_edge("sub_score", END)

class Parent(TypedDict):
    amount: float
    risk: str
    decision: str

def decide(s: Parent):
    return {"decision": "review" if s["risk"] == "high" else "approve"}

pg = StateGraph(Parent)
pg.add_node("risk", sg.compile())          # the subgraph is the node
pg.add_node("decide", decide)
pg.add_edge(START, "risk")
pg.add_edge("risk", "decide")
pg.add_edge("decide", END)
print(pg.compile().invoke({"amount": 4000.0}))
# {'amount': 4000.0, 'risk': 'high', 'decision': 'review'}
```

| Situation | How to connect |
| --- | --- |
| Parent and child share keys | Add the compiled subgraph as a node, as above |
| Different schemas | Call the subgraph inside a normal node function and translate state in and out |
| A child must redirect the parent | Return `Command(graph=Command.PARENT, goto=...)` from the child |

Use subgraphs to give teams separately testable units and to give each agent in a multi-agent system its own private state.

**Prebuilt nodes for tool calling.** `ToolNode` executes the tool calls in the last AI message; `tools_condition` routes to it when there are any.

```python
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph import MessagesState
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage

@tool
def get_transaction(txn_id: str) -> str:
    """Return the status of a transaction."""
    return f"{txn_id}: settled"

# stand-in for a chat model with tools bound: first asks for the tool, then answers
script = iter([
    AIMessage(content="", tool_calls=[{"name": "get_transaction", "args": {"txn_id": "T-1"}, "id": "c1"}]),
    AIMessage(content="T-1 has settled."),
])
def model(state: MessagesState):
    return {"messages": [next(script)]}      # real code: llm.bind_tools([...]).invoke(state["messages"])

a = StateGraph(MessagesState)
a.add_node("model", model)
a.add_node("tools", ToolNode([get_transaction]))
a.add_edge(START, "model")
a.add_conditional_edges("model", tools_condition)     # to "tools" if there are tool calls, else END
a.add_edge("tools", "model")                          # the agent loop

res = a.compile().invoke({"messages": [HumanMessage("status of T-1?")]})
print([(m.type, m.content) for m in res["messages"]])
# [('human', 'status of T-1?'), ('ai', ''), ('tool', 'T-1: settled'), ('ai', 'T-1 has settled.')]
```

This is the graph `create_agent` builds. Writing it by hand is worth it when you need to add nodes around the loop: a guard before the model, a verifier after the tools, an approval before one particular tool.

**The functional API.** The same runtime without drawing a graph: ordinary Python control flow inside an `@entrypoint`, with each unit of work wrapped as a `@task` so its result is checkpointed.

```python
from langgraph.func import entrypoint, task
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver

@task
def fetch(txn_id: str) -> dict:
    return {"id": txn_id, "amount": 249.0}

@task
def classify(txn: dict) -> str:
    return "duplicate" if txn["amount"] < 500 else "fraud"

@entrypoint(checkpointer=InMemorySaver())
def dispute(txn_id: str) -> dict:
    txn = fetch(txn_id).result()
    label = classify(txn).result()
    ok = interrupt({"file": label, "txn": txn_id})
    return {"txn": txn_id, "label": label, "filed": ok == "approve"}

cfg = {"configurable": {"thread_id": "d-1"}}
dispute.invoke("T-88213", cfg)                              # pauses at the interrupt
print(dispute.invoke(Command(resume="approve"), cfg))
# {'txn': 'T-88213', 'label': 'duplicate', 'filed': True}
```

On resume the entrypoint function runs again from the top, but finished tasks return their saved results instead of executing again.

|  | Graph API | Functional API |
| --- | --- | --- |
| Control flow | Nodes and edges | `if`, `for`, function calls |
| State | Declared schema with reducers | Local variables; task results are saved |
| Visualisation | The graph can be drawn | None |
| Best for | Branching, parallel fan-out, teams reviewing the flow | Linear or loop-shaped logic; adding persistence to existing code |

Both run on the same engine and can be mixed: an entrypoint can call a compiled graph, and a node can call a task.

## Use cases

Most real graphs are one of eight shapes or a combination; pick the shape from the problem, then the features follow.

| Use case | Graph shape | Key features | Example on this page |
| --- | --- | --- | --- |
| Multi-step document or data pipeline | Chain: fixed edges | Checkpoints for resume; retry policy on flaky steps | Reliability |
| Triage and routing (tickets, alerts, intents) | Router: one conditional edge to specialist nodes | `Literal` return type; a default branch | Install and mental model |
| Research or enrichment from several sources | Parallel fan-out, fan-in | Reducer on the collecting key; list edge to join | Composite example below |
| Batch screening or per-item processing | Map-reduce with `Send` | One `Send` per item; reducer to collect | Nodes, edges, Send and Command |
| Tool-using assistant | Agent loop: model, tools, back to model | `ToolNode`, `tools_condition`, `MessagesState` | Subgraphs, prebuilt nodes |
| Draft, check, revise until it passes | Evaluator loop | `Command` with `goto` back; a counter in state | Nodes, edges, Send and Command |
| Approval before an irreversible action | Human gate | `interrupt`, checkpointer, `Command(resume=...)` | Interrupts |
| Several specialists working one case | Supervisor with subgraphs, or handoffs | Subgraphs with private state; `Command(graph=Command.PARENT)` | Subgraphs |

**Use cases by domain.**

| Domain | What the graph does | Shapes combined |
| --- | --- | --- |
| Payment disputes | Fetch the transaction, gather evidence, classify, auto-file small clear cases, send the rest for approval | Chain, parallel, router, human gate |
| AML alert triage | Deduplicate, enrich from sanctions, KYC and transaction history in parallel, draft a rationale, analyst decides | Parallel, evaluator loop, human gate |
| KYC onboarding | Extract fields from documents, validate, ask the applicant for anything missing, resume when they reply | Chain, interrupt for missing input, long-lived threads |
| Customer support | Classify the request, answer from policy, call account tools, hand off to a human on low confidence | Router, agent loop, human gate |
| Incident response | Triage an alert, investigate with tools, propose a fix, wait for approval, apply and verify | Router, agent loop, human gate, verifier node |
| Report generation | Plan sections, write each in parallel, review, assemble | Map-reduce with `Send`, evaluator loop, deferred join |
| Code migration | Split the repository into files, transform each, run tests, retry failures | Map-reduce, evaluator loop, retry policy |
| Agentic RAG | Decide whether to retrieve, grade results, rewrite the query and loop, then answer | Router, evaluator loop (Part 4 and Part 6) |

**Composite example: payment dispute.** One graph combining a retried fetch, two parallel evidence checks, a classifier, a routing gate, a human approval and a filing step. Run; outputs are real. `classify` stands in for a model call with structured output.

```python
import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt, RetryPolicy
from langgraph.checkpoint.memory import InMemorySaver

class Dispute(TypedDict):
    txn_id: str
    amount: float
    evidence: Annotated[list[str], operator.add]
    category: str
    status: str

def fetch(s: Dispute):                       # deterministic: no model
    return {"amount": 249.0 if s["txn_id"] == "T-1" else 4200.0}

def check_ledger(s: Dispute):                # these two run in parallel
    return {"evidence": ["ledger: charged twice within 2 minutes"]}

def check_policy(s: Dispute):
    return {"evidence": ["policy: duplicates refundable within 120 days"]}

def classify(s: Dispute):                    # stand-in for an LLM call
    return {"category": "duplicate" if any("twice" in e for e in s["evidence"]) else "other"}

def gate(s: Dispute) -> Literal["file", "approve"]:
    return "file" if s["category"] == "duplicate" and s["amount"] < 500 else "approve"

def approve(s: Dispute) -> Command[Literal["file", "__end__"]]:
    answer = interrupt({"txn": s["txn_id"], "amount": s["amount"], "evidence": s["evidence"]})
    if answer == "approve":
        return Command(goto="file")
    return Command(update={"status": "rejected by reviewer"}, goto=END)

def file(s: Dispute):
    return {"status": f"filed as {s['category']}"}

g = StateGraph(Dispute)
g.add_node("fetch", fetch, retry_policy=RetryPolicy(max_attempts=3))
g.add_node("check_ledger", check_ledger)
g.add_node("check_policy", check_policy)
g.add_node("classify", classify)
g.add_node("approve", approve)
g.add_node("file", file)
g.add_edge(START, "fetch")
g.add_edge("fetch", "check_ledger")                      # fan out
g.add_edge("fetch", "check_policy")
g.add_edge(["check_ledger", "check_policy"], "classify")  # fan in
g.add_conditional_edges("classify", gate)
g.add_edge("file", END)
app = g.compile(checkpointer=InMemorySaver())

small = {"configurable": {"thread_id": "small"}}
print(app.invoke({"txn_id": "T-1", "evidence": []}, small)["status"])
# filed as duplicate                      (249.00: under the threshold, no human needed)

large = {"configurable": {"thread_id": "large"}}
paused = app.invoke({"txn_id": "T-2", "evidence": []}, large)
print(paused["__interrupt__"][0].value["amount"], app.get_state(large).next)
# 4200.0 ('approve',)                     (paused for a reviewer)

print(app.invoke(Command(resume="approve"), large)["status"])
# filed as duplicate
```

Streaming the small case with `stream_mode="updates"` shows the order: `fetch`, then `check_ledger` and `check_policy` in the same step, then `classify`, then `file`.

**What to notice.**

- The 500 threshold is in `gate`, a plain function. The policy can be tested without a model and changed without a prompt.
- `evidence` has a reducer because two nodes write it in one step.
- `file` is the only node with a real-world side effect, and nothing reaches it except through `gate` or `approve`.
- In production `file` must be idempotent, since a resumed run could reach it twice.

**When not to use LangGraph.**

| Situation | Use instead |
| --- | --- |
| A single model call, or a fixed three-step script | Plain functions |
| A standard tool-calling agent with no custom flow | `create_agent` from LangChain |
| Scheduled data pipelines with no model in the loop | A workflow scheduler such as Airflow or Step Functions |
| Mostly integrations and triggers, little logic | n8n or similar (Part 6) |
| Sub-10 ms decisions | Not an LLM workflow at all |

## Pitfalls and a pre-production checklist

**Common mistakes.**

| Mistake | Symptom | Fix |
| --- | --- | --- |
| No reducer on a key written by parallel nodes | `InvalidUpdateError` | Annotate the key with a reducer |
| Returning the whole state from a node | List keys double, because the reducer appends what is already there | Return only the keys that changed |
| Loop with no counter | `GraphRecursionError` at the limit | Count attempts in state; exit through an edge |
| Side effect before `interrupt` | The action happens twice | Move it after the interrupt, or make it idempotent |
| No checkpointer with `interrupt` | Error at run time | Compile with a checkpointer and pass a `thread_id` |
| `InMemorySaver` in production | State lost on restart | Postgres checkpointer |
| Whole documents in state | Slow, large checkpoints | Keep references in state; fetch content in nodes |
| Same `thread_id` reused for unrelated work | Old state leaks into the new run | One thread per conversation or case |
| Routing function returns a name with no node | Error at run time | `Literal` return type; a default branch |
| Everything in one huge node | Nothing to resume, retry or inspect | One responsibility per node |

**Testing.**

- Nodes are plain functions. Unit-test them with a dict in and a dict out, no graph needed.
- Test routing functions separately; they hold the business rules.
- For the graph, replace model nodes with scripted stand-ins, as every example on this page does, and assert on the path with `stream_mode="updates"`.
- Test interrupts by invoking, asserting on `__interrupt__`, then resuming with each possible answer.
- Keep a few real-model integration tests, marked and run separately.

**Before production.**

- Database-backed checkpointer, with `.setup()` run and a retention policy for old threads
- `recursion_limit` set, and every loop bounded by a counter in state
- Retry policy on nodes that call networks; none on nodes with non-idempotent effects
- Every irreversible action behind an interrupt or a deterministic gate
- Side-effect nodes idempotent
- No secrets, card data or large documents in state
- Authorisation on who may resume a thread
- Tracing enabled, with tenant and case ids in config metadata
- A plan for threads that are mid-run when the graph's schema changes
- Cost and step limits enforced in code, not only in prompts

**Not covered.** The LangGraph Platform and Studio, the JavaScript API, remote graphs, and checkpointer backends other than the in-memory one were not exercised for this page. For those, and for anything version-sensitive, use the [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview) and the [API reference](https://reference.langchain.com/python/langgraph).
