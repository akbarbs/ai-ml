# Part 6 · Frameworks

Five tools that package the agent loop from Part 5, differing mainly in who controls the flow: your code, a graph, a role play, a conversation, or a visual workflow.

## Choosing between them

Pick by who should control the flow: LangChain for a standard agent quickly, LangGraph for explicit control, CrewAI for role-based teams, Microsoft Agent Framework where AutoGen used to be, and n8n when the work is mostly integrations.

| | LangChain | LangGraph | CrewAI | AutoGen | n8n |
| --- | --- | --- | --- | --- | --- |
| Core abstraction | An agent built from model, tools, middleware | A graph of nodes sharing typed state | Agents with roles, tasks, crews; flows for control | Agents exchanging messages in a team | Nodes on a visual canvas |
| Who controls flow | The prebuilt loop | You, edge by edge | The crew process, or your flow | The conversation pattern | The workflow you draw |
| You write | Python or TypeScript | Python or TypeScript | Python, or declarative definitions | Python or .NET | Mostly configuration; code nodes when needed |
| State and resume | Inherited from LangGraph | Checkpoints after every step; pause and resume | Flow state and persistence | Varies by version | Execution history; wait nodes |
| Human approval | Middleware | Interrupts | Human feedback steps | Human proxy agent | Approval and wait nodes, chat triggers |
| Best at | Fast start, wide integrations | Long-running, branching, auditable agents | Research and content pipelines with clear roles | Studying multi-agent conversation; existing systems | Triggers, 100s of app connectors, ops automation |
| Weakest at | Fine control (drop to LangGraph) | Verbosity for simple cases | Deterministic control inside a crew | New projects: it is in maintenance | Complex logic, testing, code review |
| Status, November 2026 | 1.x stable | 1.x stable | 1.15 line | Maintenance; successor is Microsoft Agent Framework 1.0 | Active; native MCP nodes |

**A rule that saves time.** Build the 30-line loop from Part 5 first. Adopt a framework when you need something it provides and you would otherwise write yourself: durable checkpoints, streaming, tracing, or a library of connectors. Frameworks change faster than the ideas beneath them; the version notes in this part will date first.

## LangChain

LangChain is a library of standard interfaces for models, tools and agents, so that swapping a provider or adding a tool does not mean rewriting the application.

**Why it exists.** Every provider has a different SDK, message format and tool-calling syntax. Every application needs the same parts: a model wrapper, prompt templates, tool definitions, output parsing, retrieval. LangChain supplies those parts behind one interface.

**What changed at 1.0.** LangChain and LangGraph both reached 1.0 in October 2025 ([announcement](https://www.langchain.com/blog/langchain-langgraph-1dot0)). The package was narrowed around one entry point, `create_agent`, which runs on the LangGraph runtime. Older chains, retrievers and the hub moved to a separate `langchain-classic` package ([release notes](https://docs.langchain.com/oss/python/releases/langchain-v1)). Much tutorial material online still shows the pre-1.0 style (`LLMChain`, `AgentExecutor`); treat it as legacy.

**Building blocks.**

| Block | Purpose |
| --- | --- |
| Chat model | One interface over providers, selected by a string such as `"anthropic:..."` or `"openai:..."` |
| Messages and content blocks | A provider-neutral shape for text, images, tool calls and reasoning |
| Tools | Python functions with type hints and a docstring; the docstring is the description the model reads |
| `create_agent` | The agent loop from Part 5, prebuilt |
| Middleware | Hooks around the loop: before and after the model, around tool calls |
| Structured output | Make the final answer conform to a Pydantic schema |

**Example 1: an agent with a tool.**

```python
from langchain.agents import create_agent

def get_fx_rate(base: str, quote: str) -> str:
    """Return the current exchange rate between two ISO currency codes."""
    return f"1 {base} = 83.4 {quote}"            # stand-in for a real lookup

agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[get_fx_rate],
    system_prompt="You are a treasury assistant. Use tools for any rate.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Convert 500 USD to INR."}]}
)
print(result["messages"][-1].content)
```

**Example 2: middleware for PII and human approval.** Middleware is where cross-cutting policy lives, which keeps it out of prompts.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, HumanInTheLoopMiddleware

agent = create_agent(
    model="claude-sonnet-4-6",
    tools=[read_email, send_email],
    middleware=[
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        HumanInTheLoopMiddleware(
            interrupt_on={"send_email": {"allowed_decisions": ["approve", "edit", "reject"]}}
        ),
    ],
)
```

**Example 3: structured output.**

```python
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

class Dispute(BaseModel):
    category: str
    amount: float | None

agent = create_agent("claude-sonnet-4-6", tools=[], response_format=ToolStrategy(Dispute))
out = agent.invoke({"messages": [{"role": "user", "content": "I was charged 49.99 twice."}]})
print(out["structured_response"])               # Dispute(category=..., amount=49.99)
```

The full component-by-component API is on the [LangChain reference](langchain-reference.html) page.

**Around the library.** LangSmith is the hosted tracing and evaluation product; LangGraph is the lower-level runtime in the next section.

**Trade-offs.**

- Gain: provider portability, a large catalogue of integrations, a maintained agent loop.
- Cost: an abstraction layer between you and the provider. New provider features arrive late or partially, and stack traces are deeper.
- History of breaking changes before 1.0. The 1.x line commits to stability until 2.0.

**When not to use it.** One provider, a few tools, and a team comfortable with that provider's SDK. The direct loop is shorter and has nothing to upgrade.

## LangGraph

LangGraph models an agent as a state machine: nodes are functions that read and update a shared state, edges decide which node runs next, and the state is saved after every step.

**Why it exists.** A prebuilt agent loop hides its control flow. Production agents need the opposite: a fixed step here, a branch there, a pause for approval, a retry limit, and the ability to resume after a crash without redoing finished work. Those are graph and persistence problems, not prompting problems.

**Concepts.**

| Concept | Meaning |
| --- | --- |
| State | A typed dictionary shared by all nodes; each node returns only the keys it changes |
| Node | A plain function: state in, partial state out. May call a model, a tool, or neither |
| Edge | A fixed transition from one node to the next |
| Conditional edge | A function that inspects state and returns the name of the next node |
| Cycle | An edge pointing backwards; this is what makes it an agent rather than a pipeline |
| Checkpointer | Saves state after each step, keyed by a thread id |
| Interrupt | Pauses the graph and waits for outside input, then resumes from the checkpoint |

**Example.** The corrective RAG flow from Part 4 as a graph: retrieve, grade, then either generate or rewrite and loop.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

class State(TypedDict):
    question: str
    query: str
    docs: list[str]
    answer: str
    attempts: int

def retrieve(state: State):
    return {"docs": search(state["query"]), "attempts": state["attempts"] + 1}

def generate(state: State):
    return {"answer": llm(f"Context: {state['docs']}\nAnswer: {state['question']}")}

def rewrite(state: State):
    return {"query": llm(f"Rewrite as a better search query: {state['question']}")}

def grade(state: State) -> str:                      # conditional edge
    if is_relevant(state["question"], state["docs"]):
        return "generate"
    return "rewrite" if state["attempts"] < 3 else "generate"

g = StateGraph(State)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_node("rewrite", rewrite)
g.add_edge(START, "retrieve")
g.add_conditional_edges("retrieve", grade, ["generate", "rewrite"])
g.add_edge("rewrite", "retrieve")                    # the cycle
g.add_edge("generate", END)

app = g.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "case-42"}}
out = app.invoke({"question": "What is the chargeback window?",
                  "query": "chargeback window", "attempts": 0}, config)
```

`search`, `llm` and `is_relevant` are your own functions. The loop limit lives in the edge function, in code, where it can be tested.

**Human approval.** Inside a node, an interrupt stops the graph and persists it; a later call with the same thread id resumes from that point.

```python
from langgraph.types import interrupt, Command

def approve_payment(state):
    decision = interrupt({"action": "release_payment", "amount": state["amount"]})
    return {"approved": decision == "approve"}

# hours later, from another process:
# app.invoke(Command(resume="approve"), config)
```

**What persistence buys.**

- Durable execution: a crash resumes from the last checkpoint.
- Memory: the thread's state is the conversation history.
- Time travel: replay or fork from any earlier checkpoint when debugging.
- Audit: every state transition is recorded, which is useful evidence for a regulated process.

Use a database-backed checkpointer (Postgres, for example) in production; the in-memory one is for tests.

**Trade-offs.**

- Explicit and testable: each node is an ordinary function.
- Verbose: a simple tool-calling agent takes more code than `create_agent`, which is why that prebuilt exists.
- Checkpointed state is stored data. If it holds personal or card data, it falls under the same retention, encryption and access rules as any other store.

**When not to use it.** A linear pipeline with no branches, loops, pauses or need to resume. A few function calls in sequence is clearer.

The full API by component, with run examples and use cases, is on the [LangGraph reference](langgraph-reference.html) page.

## CrewAI

CrewAI organises multi-agent work as a team: you describe each agent's role and each task's expected output, and the framework runs the hand-offs.

**Why it exists.** Many tasks decompose the way a human team would do them: someone researches, someone writes, someone reviews. Describing roles and deliverables is quicker than drawing a graph, and people outside engineering can read the definition.

**Concepts.**

| Concept | Meaning |
| --- | --- |
| Agent | A role, a goal, a backstory, a model and a set of tools |
| Task | A description, an expected output, and the agent responsible |
| Crew | Agents plus tasks plus a process |
| Process | Sequential (tasks in order, each output feeding the next) or hierarchical (a manager agent delegates) |
| Flow | An event-driven layer written in code, for deterministic control around one or more crews |
| Memory / knowledge | Optional stores a crew reads from and writes to |

The split matters: a crew is autonomous collaboration, a flow is the predictable wrapper. Production use tends to be a flow that calls small crews at specific steps.

**Example 1: a two-agent crew.**

```python
from crewai import Agent, Task, Crew, Process

analyst = Agent(
    role="Regulatory analyst",
    goal="Identify what changed in a regulation and who it affects",
    backstory="Ten years reading payments regulation for a compliance team.",
)
writer = Agent(
    role="Briefing writer",
    goal="Turn analysis into a one-page brief for engineering leads",
    backstory="Writes plainly for technical readers.",
)

analyse = Task(
    description="Summarise the changes in {regulation} since the previous version.",
    expected_output="A bullet list of changes, each with affected systems.",
    agent=analyst,
)
brief = Task(
    description="Write a one-page brief from the analysis.",
    expected_output="Markdown, under 400 words, with an actions section.",
    agent=writer,
    context=[analyse],                    # receives the analyst's output
)

crew = Crew(agents=[analyst, writer], tasks=[analyse, brief], process=Process.sequential)
result = crew.kickoff(inputs={"regulation": "PCI DSS v4.0.1"})
print(result.raw)
```

**Example 2: a flow for control.**

```python
from crewai.flow.flow import Flow, start, listen, router

class BriefFlow(Flow):
    @start()
    def classify(self):
        self.state["urgent"] = "deadline" in self.state["request"].lower()

    @router(classify)
    def choose(self):
        return "fast" if self.state["urgent"] else "full"

    @listen("fast")
    def quick_summary(self):
        return single_call_summary(self.state["request"])     # no crew needed

    @listen("full")
    def run_crew(self):
        return crew.kickoff(inputs={"regulation": self.state["request"]}).raw

BriefFlow().kickoff(inputs={"request": "PCI DSS v4.0.1"})
```

**Current state.** The 1.15 line, per the project's [changelog](https://docs.crewai.com/en/changelog), adds declarative definitions: crews and flows described in JSON and run from the CLI, alongside the Python classes above. Check the changelog before copying older examples; the project releases often.

**Trade-offs.**

- Fast to a working prototype, and the role definitions are readable by non-engineers.
- The backstory and role text are prompt content. Elaborate personas cost tokens on every call and rarely improve results; a precise goal and expected output do more.
- In a hierarchical process the manager agent decides delegation, so runs vary. Put anything that must be deterministic in a flow.
- Sequential crews pass full outputs forward, so context and cost grow with each task.

**When not to use it.** The roles are decoration on what is really a fixed pipeline, or you need per-step checkpointing and replay of the kind LangGraph provides.

## AutoGen

AutoGen treats a multi-agent system as a conversation: agents are participants that send each other messages, and the conversation pattern is the control flow. It is now in maintenance, succeeded by Microsoft Agent Framework.

**Status first.** Microsoft announced [Agent Framework 1.0](https://devblogs.microsoft.com/agent-framework/?p=5212) on 3 April 2026 for .NET and Python, combining AutoGen's orchestration patterns with Semantic Kernel's enterprise foundations, and directs AutoGen users to a migration guide. Learn AutoGen for its ideas and for existing systems; start new Microsoft-stack work on Agent Framework.

**Why it existed.** AutoGen came out of Microsoft Research with a simple claim: if single agents are good at conversation, let agents solve problems by talking to each other, with one writing code and another running and criticising it.

**Concepts.**

| Concept | Meaning |
| --- | --- |
| Assistant agent | A model-backed participant with a system message and optional tools |
| User proxy agent | Stands in for the human; can ask for input or execute code |
| Team / group chat | Several agents sharing one message thread |
| Speaker selection | Who talks next: round-robin, chosen by a model, or by handoff |
| Termination condition | When the chat ends: a keyword, a message limit, a timeout |
| Code executor | Runs code the agents write; local or in a Docker container |

**Two generations.** Version 0.2 was the original conversational API. Version 0.4 (January 2025) was a rewrite on an asynchronous, event-driven core, with a higher-level AgentChat layer. Code for one does not run on the other, and many tutorials do not say which they use.

**Example.** A writer and a critic taking turns, in the 0.4 AgentChat style.

```python
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

async def main():
    model = OpenAIChatCompletionClient(model="gpt-4o")

    writer = AssistantAgent(
        "writer", model_client=model,
        system_message="Draft a concise incident summary. Revise when given feedback.")
    critic = AssistantAgent(
        "critic", model_client=model,
        system_message="Check the summary for missing facts. Reply APPROVE when it is complete.")

    team = RoundRobinGroupChat(
        [writer, critic],
        termination_condition=TextMentionTermination("APPROVE") | MaxMessageTermination(8),
    )
    result = await team.run(task="Summarise: card authorisations failed for 14 minutes after a cert expiry.")
    print(result.messages[-2].content)

asyncio.run(main())
```

This is the reflection pattern from Part 5 expressed as a two-party chat. Note the two termination conditions: an approval keyword and a hard message limit.

**Patterns it popularised**, all carried into Agent Framework as orchestrations: sequential, concurrent, handoff, group chat, and Magentic-One (a lead orchestrator directing specialist agents for web, file and code tasks).

**Trade-offs.**

- Conversation is a natural fit for open-ended problem solving and for write-then-review loops.
- Control flow emerging from a chat is hard to predict, test and bound. Agents can agree with each other at length and burn tokens without progress.
- Shared threads mean every agent reads every message, so cost grows with team size and turns.
- Code execution is powerful and dangerous. Always use an isolated container, never the host.

**When not to use it.** New production systems, given its maintenance status. For the same ideas with support, use Microsoft Agent Framework; for explicit control, LangGraph.

## n8n

n8n is a visual workflow automation tool: you connect nodes on a canvas, each node is a trigger, an app integration or a piece of logic, and one of those nodes can be an AI agent.

**Why it exists.** Most automation is plumbing: when this happens in system A, fetch from B, transform, write to C. Writing and hosting a service for each is slow. n8n supplies the triggers, credentials store, retries and several hundred app connectors, and can be self-hosted, which matters when data must not leave your network.

**Where AI fits.** An agent needs triggers, tools and somewhere to send results. n8n already has all three. The AI Agent node is the loop from Part 5; everything else on the canvas is deterministic workflow around it. That division, deterministic outside and agentic inside, is the workflow-against-agent table from Part 5 made visual.

**Concepts.**

| Concept | Meaning |
| --- | --- |
| Workflow | A graph of connected nodes, run per trigger event |
| Trigger node | Starts a run: webhook, schedule, chat message, app event |
| Regular node | An action: HTTP request, database query, Slack message, IF, Merge, Code |
| AI Agent node | A root node that runs a tool-calling loop |
| Sub-nodes | Attached beneath the agent: a chat model, memory, tools, an output parser |
| Tools | Other nodes, whole sub-workflows, or MCP servers, exposed to the agent |
| Credentials | Stored encrypted, referenced by nodes, never written into the workflow |

**MCP in both directions.** Per n8n's [documentation](https://docs.n8n.io/build/integrate-ai/mcp-servers), an agent can use MCP servers as tools through the MCP Client Tool node or a built-in server registry, and the MCP Server Trigger node exposes n8n workflows as tools that outside agents can call.

**Example.** An alert-triage workflow, the same shape as the first stages of agentic-chatops.

1. Webhook trigger receives an alert as JSON.
2. Code node drops duplicates and known-noisy alerts. No model is involved.
3. HTTP Request node fetches the host's recent metrics and open tickets.
4. AI Agent node, with:
    - a chat model sub-node;
    - a window memory sub-node keyed by host name;
    - tools: a "query logs" sub-workflow, a read-only database node, an MCP Client Tool pointing at the monitoring server;
    - a structured output parser requiring `{severity, likely_cause, proposed_action, reversible}`.
5. IF node: `reversible` is true and `severity` is low.
6. True branch: run the remediation playbook through an HTTP node, then post the result to chat.
7. False branch: post the proposal to chat with approve and reject buttons, and a Wait node that holds the run until a human responds.

The structured output parser is what lets step 5 be ordinary logic. Without it the branch would depend on parsing free text.

**Example: a Code node** for step 2. Code nodes take JavaScript or Python.

```javascript
// Drop alerts already seen in the last 10 minutes
const seen = $getWorkflowStaticData('global');
const now = Date.now();

return $input.all().filter(item => {
  const key = `${item.json.host}:${item.json.check}`;
  const last = seen[key] || 0;
  seen[key] = now;
  return now - last > 10 * 60 * 1000;
});
```

**Trade-offs.**

| Strength | Weakness |
| --- | --- |
| Minutes from idea to a running integration | Large workflows become hard to read and review |
| Self-hostable; data stays inside your network | You operate it: upgrades, scaling, backups, secrets |
| Non-developers can build and maintain flows | Version control and code review are weaker than for code, though workflows export as JSON |
| Execution history shows every node's input and output | That history contains production data and needs the same access controls and retention |
| Human approval and wait steps are built in | Limited unit testing; evaluating an agent's quality needs tooling outside the canvas |

**Security notes.** A webhook trigger is a public endpoint: authenticate it. The agent's tools run with the credentials attached to their nodes, so give each a least-privilege account. Review community nodes before installing; they run inside your instance.

**When not to use it.** The core of the product is the agent's logic rather than the integrations, you need rigorous tests and reviews on every change, or latency must be low. Write that part in code and let n8n handle the triggers and connectors around it.
