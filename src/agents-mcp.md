# Part 5 · Prompts, agents, MCP

A prompt is one call. An agent is a loop of calls that can act. MCP is the plug that gives the loop its tools.

## Types of prompts

A prompt is the entire input to the model, and each prompt type is a different way of supplying what the model would otherwise have to guess: the task, the format, the facts, or the reasoning.

**Why types exist.** The model continues text. An under-specified prompt has many plausible continuations, and you get one at random. Every technique below narrows the set.

**By role in the conversation.**

| Role | Written by | Purpose |
| --- | --- | --- |
| System prompt | The application developer | Standing instructions: identity, rules, tools, output format |
| User prompt | The end user | The request for this turn |
| Assistant prefill | The developer, as the start of the model's reply | Forces the opening, such as `{` for JSON (not supported by every provider) |
| Tool result | The application, after running a tool | Data the model asked for |

**By technique.**

| Type | What it supplies | Example |
| --- | --- | --- |
| Zero-shot | Task only | "Classify this email as refund, fraud or other." |
| Few-shot | Task plus worked examples | Three labelled emails, then the new one |
| Role / persona | A point of view and level | "You are a PCI-DSS auditor reviewing this design." |
| Chain-of-thought | Room to reason before answering | "Work through the calculation step by step, then give the total." |
| Structured output | The exact shape of the answer | A JSON schema the reply must satisfy |
| Contextual / grounded (RAG) | The facts to use | "Answer only from the documents in the context." |
| Prompt chaining | A big task as a series of small ones | Extract, then summarise, then translate, each a separate call |
| Self-consistency | Several attempts and a vote | Ask five times at temperature 0.7; take the majority answer |
| ReAct | Alternating thought, action, observation | The agent loop of the next section |
| Tree-of-thought | Several reasoning branches, scored and pruned | Planning and puzzle-like tasks |
| Meta-prompting | A model writes or improves the prompt | "Rewrite this prompt to be unambiguous." |
| Negative / constraint | What to avoid | "Do not mention pricing. If asked, say sales will follow up." |
| Multimodal | Images, audio or files next to text | A screenshot plus "what is wrong with this dashboard?" |

Current reasoning models do much of the step-by-step work internally when extended thinking is enabled; an explicit "think step by step" matters less there than it did.

**Example 1: zero-shot against few-shot.**

```text
Zero-shot:
Classify the sentiment of: "The transfer took four days and nobody replied."

Few-shot:
Classify the sentiment as positive, negative or neutral. Reply with one word.

Text: "Money arrived in seconds, brilliant."        -> positive
Text: "Statement is available on the 1st."          -> neutral
Text: "Charged twice and still waiting for help."   -> negative
Text: "The transfer took four days and nobody replied." ->
```

The few-shot version fixes the label set, the casing and the one-word format without stating any of them as rules.

**Example 2: a structured system prompt.**

```text
You review payment-dispute emails for a card issuer.

<rules>
- Use only the email and the account notes provided.
- If the amount or date is missing, set it to null. Never guess.
</rules>

<output_format>
Return JSON: {"category": "fraud|merchant_dispute|duplicate|other",
              "amount": number|null, "date": "YYYY-MM-DD"|null,
              "summary": string (max 30 words)}
</output_format>
```

**Example 3: chain-of-thought with a separated answer.**

```text
A customer pays 1,200 a month for 18 months, then a final payment of 3,400.
First show the working inside <working> tags.
Then give only the total inside <answer> tags.
```

**What makes any prompt work.**

1. Say who the output is for and what it will be used for.
2. Give examples of the output you want; they outweigh adjectives.
3. Separate instructions from data with clear delimiters (tags, fenced blocks).
4. Specify the format, and the behaviour when information is missing.
5. Test against a fixed set of cases, and change one thing at a time.

**Failure modes.**

- Prompt injection: text inside the data ("ignore previous instructions") is followed as if it were yours. Delimiters help; least-privilege tools are the real control.
- Example over-fitting: the model copies the few-shot examples' topic or length too literally. Vary them.
- Contradictory rules accumulated over time. Long system prompts need the same review as code.
- Model drift: a prompt tuned for one model version behaves differently on the next. Keep the evaluation set.

## Agentic AI

An agent is a model called in a loop, where each turn the model chooses the next action, a program carries it out, and the result is fed back, until the model decides the goal is met.

**Why it exists.** A single prompt can only produce text from what it was given. Real tasks need information the prompt did not contain and effects in the outside world: look up the order, check the logs, open the ticket. The number and order of those steps depend on what each one returns, so they cannot be scripted in advance.

**Workflow against agent.** This distinction decides most designs.

| | Workflow | Agent |
| --- | --- | --- |
| Who decides the next step | Your code | The model |
| Path | Fixed, known ahead | Varies per run |
| Cost and latency | Predictable | Variable, often high |
| Testing | Ordinary tests per step | Evaluate whole trajectories |
| Use when | The steps are known | The steps depend on what is found |

Prefer a workflow whenever the steps are known. Add agency only where the path truly cannot be fixed.

**The four parts.**

1. Model: the reasoning engine that picks the next action.
2. Tools: functions with a name, a description and a typed argument schema. The model never runs anything; it emits a request, and your code runs it.
3. Memory: short-term is the message history in the context window; long-term is a store (files, vector index, database) the agent reads and writes through tools.
4. Control: the loop itself, with a stop condition, a step limit, a budget, and approval gates for risky actions.

**Example.** A complete agent in about 30 lines, using the Anthropic Python SDK's tool-use interface. Check the current model name in the provider's documentation.

```python
import anthropic, json
client = anthropic.Anthropic()

def get_balance(account_id: str) -> str:
    return json.dumps({"account_id": account_id, "balance": 1520.75, "currency": "USD"})

TOOLS = [{
    "name": "get_balance",
    "description": "Return the current balance for an account id.",
    "input_schema": {"type": "object",
                     "properties": {"account_id": {"type": "string"}},
                     "required": ["account_id"]},
}]
REGISTRY = {"get_balance": get_balance}

def run_agent(goal: str, max_steps: int = 8) -> str:
    messages = [{"role": "user", "content": goal}]
    for _ in range(max_steps):                                  # control: step limit
        resp = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=1024, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":                      # model is done
            return "".join(b.text for b in resp.content if b.type == "text")

        results = []
        for block in resp.content:                              # run each requested tool
            if block.type == "tool_use":
                out = REGISTRY[block.name](**block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": out})
        messages.append({"role": "user", "content": results})   # feed results back
    return "Stopped: step limit reached."

print(run_agent("Can account A-1001 cover a 2,000 USD payment?"))
```

Every framework in Part 6 is this loop plus persistence, streaming, retries and tracing.

**Levels of autonomy.**

| Level | Behaviour | Example |
| --- | --- | --- |
| 0 | Single call, no tools | Summarise this document |
| 1 | Fixed chain of calls | Extract, then classify, then draft |
| 2 | Model routes between fixed paths | Triage a ticket to one of five handlers |
| 3 | Model loops with tools, human approves actions | Investigate an alert and propose a fix |
| 4 | Model loops and acts within guardrails | Auto-remediate low-risk, reversible issues |
| 5 | Multiple agents coordinating | Planner, researchers and a reviewer |

**Failure modes.**

- Compounding error: at 95% reliability per step, a 20-step task succeeds about 36% of the time (0.95²⁰). Short tasks and verification steps matter more than a smarter model.
- Loops and runaway cost: the agent repeats a failing action. Enforce step, time and money limits in code.
- Excessive agency: a tool that can do more than the task needs. Scope each tool narrowly and separate read from write.
- Prompt injection through tool results: a web page or email tells the agent what to do. Tool output is data; never let it authorise an action.
- Unverified success: the agent reports "fixed" without checking. Verification must be done by code or a separate check, not by the same model's say-so.

**When not to use an agent.** The steps are known, the latency budget is under a few seconds, an error is irreversible and cannot be gated, or you have no way to evaluate outcomes.

## Agentic AI patterns

Agentic patterns are reusable ways of arranging model calls; each one trades extra calls for a specific gain in quality, speed, or safety.

**Why patterns.** The bare loop from the previous section is enough for simple tasks. As tasks grow, the same structural problems recur: too many steps for one context, no check on quality, no way to run things in parallel. Each pattern answers one of them.

**Core patterns.**

| Pattern | Shape | Use when | Avoid when |
| --- | --- | --- | --- |
| Prompt chaining | Call A's output feeds call B, with code checks between | A task splits cleanly into fixed stages | Stages are not really independent |
| Routing | A classifier picks one of several specialised handlers | Inputs fall into distinct categories | Categories overlap heavily |
| Parallelisation | Same input to several calls at once; merge or vote | Independent sub-tasks, or you want several opinions | Sub-tasks depend on each other |
| Reflection (evaluator-optimizer) | One call drafts, another critiques, loop until it passes | Clear quality criteria exist and iteration helps | The critic cannot judge better than the writer |
| Tool use | The model emits structured calls to functions | It needs data or actions outside the prompt | The answer is already in context |
| ReAct | Think, act, observe, repeat | Exploratory work where each step informs the next | The path is known up front |
| Plan-and-execute | Write the whole plan first, then carry out steps | Long tasks; you want the plan reviewed before anything runs | The plan will be stale after step one |
| Orchestrator-workers | A lead agent splits work and delegates to sub-agents with fresh contexts | Broad tasks exceeding one context window | A single agent would do; coordination costs tokens |
| Multi-agent collaboration | Peers with different roles converse or hand off | Distinct expertise or permissions per role | Roles are cosmetic |
| Handoff | One agent passes control and context to another | Escalation between specialists | Context is lost in the transfer |
| Human-in-the-loop | Execution pauses for approval, edit or rejection | Irreversible or high-impact actions | Approvals are so frequent they are rubber-stamped |
| Memory | Persisting and retrieving facts across steps or sessions | Long-running or repeated work | Stale memory would mislead |
| Guardrails | Input, output and action checks around the model | Always, sized to the risk | Never skipped; only the depth varies |

**The 21 patterns in Gulli's *Agentic Design Patterns*.** The repository in the next section maps itself to this list, reproduced here from the book's table of contents as recalled, not from the repository.

| Group | Patterns |
| --- | --- |
| Core execution | 1 Prompt chaining · 2 Routing · 3 Parallelisation · 4 Reflection · 5 Tool use · 6 Planning · 7 Multi-agent collaboration |
| State and learning | 8 Memory management · 9 Learning and adaptation · 10 Model Context Protocol · 11 Goal setting and monitoring |
| Robustness | 12 Exception handling and recovery · 13 Human-in-the-loop · 14 Knowledge retrieval (RAG) |
| Scale and safety | 15 Inter-agent communication (A2A) · 16 Resource-aware optimisation · 17 Reasoning techniques · 18 Guardrails and safety · 19 Evaluation and monitoring · 20 Prioritisation · 21 Exploration and discovery |

**Example 1: reflection.**

```python
def reflect(task, llm, max_rounds=3):
    draft = llm(f"Write: {task}")
    for _ in range(max_rounds):
        review = llm(
            f"Task: {task}\nDraft: {draft}\n"
            "List concrete defects. If there are none, reply exactly PASS.")
        if review.strip() == "PASS":
            break
        draft = llm(f"Task: {task}\nDraft: {draft}\nFix these defects:\n{review}")
    return draft
```

**Example 2: routing with parallel workers.**

```python
from concurrent.futures import ThreadPoolExecutor

HANDLERS = {"billing": billing_agent, "fraud": fraud_agent, "general": general_agent}

def route(ticket, llm):
    label = llm(f"Reply with one word (billing, fraud, general): {ticket}").strip().lower()
    return HANDLERS.get(label, general_agent)(ticket)          # default on unknown label

def research(question, llm, search):
    queries = llm(f"Give 3 search queries for: {question}").splitlines()[:3]
    with ThreadPoolExecutor() as pool:                           # workers run in parallel
        notes = list(pool.map(search, queries))
    return llm(f"Question: {question}\nNotes: {notes}\nSynthesise an answer.")
```

**Choosing.**

1. Start with a single well-prompted call.
2. If quality is short, add retrieval or tools.
3. If the task has known stages, chain them.
4. If output must meet a checkable standard, add reflection.
5. If one context cannot hold the work, split into orchestrator and workers.
6. If any action is hard to undo, add a human gate before it.

**Trade-offs.** Multi-agent systems commonly use several times the tokens of a single agent for the same task. They pay off for broad, parallel work and lose on tightly coupled work, where agents spend their budget re-explaining context to each other.

## Agentic patterns in agentic-chatops

[agentic-chatops](https://github.com/papadopouloskyriakos/agentic-chatops) is a self-hosted system where agents triage infrastructure alerts, investigate causes and propose fixes for one operator, and its main lesson is that most of a safe agent system is not the agent.

Figures below are the repository's own, read from its README on 26 November 2026 and not independently verified.

**What it is.** A sanitised mirror of a private repository. One operator runs about 137 devices. Three subsystems share the design: ChatOps (infrastructure), ChatSecOps (security) and ChatDevOps (CI/CD). Orchestration is n8n; the investigating agent is Claude Code with sub-agents; the human interface is a Matrix chat room; remediation runs through AWX and Ansible playbooks.

**The alert path.**

1. An alert arrives at an n8n webhook.
2. Tier 1, deterministic code with no LLM: suppression, deduplication, context assembly.
3. A fast, cheap model writes a 3 to 5 step plan that can reference existing playbooks.
4. A prediction gate consults a causal dependency graph and states what the proposed fix will affect.
5. Tier 2, the agent: investigates with tools in a reason-act loop.
6. An autonomy gate picks one of three bands.
7. Tier 3, the human: approves, rejects or redirects by poll, reaction or reply in chat.
8. Code, not the proposing model, verifies the outcome.

**How it maps to the patterns.**

| Pattern | How the repository applies it |
| --- | --- |
| Routing | Deterministic routing first; then a model router picks a smaller or larger model by risk |
| Planning (plan-and-execute) | A fast-tier planner drafts a short plan before the expensive agent starts |
| ReAct / tool use | The investigation loop: reason, run a tool, read the output |
| Agent-as-tool, sub-agents | Sub-agents are wrapped so the orchestrator can call them conditionally; a skill proposes the roster |
| Handoff | Escalation between agents, with depth limits and cycle detection |
| Evaluator-optimizer (reflection) | A fast model screens high-stakes responses before they are posted |
| Human-in-the-loop | The three-band gate and chat polls |
| Knowledge retrieval (RAG) | Reciprocal rank fusion over five signals: semantic, keyword, a compiled wiki, past transcripts, chaos-test baselines; plus a GraphRAG knowledge graph |
| Memory | SQLite tables, a typed event log, per-turn session records, immutable snapshots for rollback |
| Guardrails | Seven layers, listed below |
| Resource-aware optimisation | Local models for cheap work, paid APIs for evaluation; budget ceilings and per-session caps |
| Evaluation and monitoring | LLM-as-judge on five dimensions, a scenario set plus adversarial tests, trajectory scoring, a CI evaluation gate |
| Learning and adaptation | Prompt variants A/B-tested with a statistical test and promoted automatically |
| Model Context Protocol | MCP as the tool registry, with tools classified by risk |

**The three autonomy bands.** This is the part most worth copying.

| Band | Condition | What happens |
| --- | --- | --- |
| AUTO | Low risk, reversible, backed by a prediction | Resolves without asking |
| AUTO_NOTICE | Reversible, but on a critical host | Resolves and notifies by SMS |
| POLL_PAUSE | High risk, irreversible, or no prediction | Waits for a human poll and sends an SMS |

The README's stated rule is that it "never auto-executes an irreversible, destructive, or unpredicted change." A sentinel file acts as a kill switch.

**The seven guardrail layers.**

1. Hooks that block destructive command patterns and prompt-injection attempts.
2. A code-level command blocklist wrapping execution.
3. Skill allow-lists.
4. Confidence thresholds: stop below 0.5, escalate below 0.7.
5. Budget ceilings.
6. Credential scanning.
7. An evidence check: a claim with no supporting tool output forces a human poll.

**Example.** The autonomy gate, reduced to its logic. This is an illustration of the idea, not code from the repository.

```python
def autonomy_band(action) -> str:
    if kill_switch_present():
        return "POLL_PAUSE"
    if action.irreversible or action.risk == "high" or action.prediction is None:
        return "POLL_PAUSE"                       # human decides
    if action.confidence < 0.5:
        return "STOP"
    if action.confidence < 0.7 or not action.evidence:
        return "POLL_PAUSE"                       # no tool output behind the claim
    if action.host_is_critical:
        return "AUTO_NOTICE"                      # act, then tell the human
    return "AUTO"

def remediate(action):
    band = autonomy_band(action)
    if band == "POLL_PAUSE" and not ask_human(action):
        return "rejected"
    if band == "STOP":
        return "stopped"
    snapshot = take_snapshot(action.target)       # rollback point
    run_playbook(action.playbook)
    ok = verify_by_code(action.prediction)        # not by the proposing model
    if not ok:
        restore(snapshot)
    return "resolved" if ok else "rolled back"
```

**What to take from it.**

- Deterministic first. Suppression and deduplication need no model and remove most volume before any tokens are spent.
- Predict before acting. Requiring a written prediction turns "did it work?" into a check code can perform.
- Separate proposer from verifier. The model that suggested the fix never grades it.
- Tier models by cost. Cheap local models for planning and screening; the strong model only for investigation.
- Make the human interface where the human already is: a chat poll, not a new dashboard.

**Where to be careful.**

- It is one operator's home-scale estate. Change management, segregation of duties and audit requirements in a regulated environment need more than a chat poll.
- Auto-promotion of self-modified prompts is a change to production behaviour; treat it as a deployment with review.
- The causal graph must stay current, or predictions are confidently wrong.

## MCP (Model Context Protocol)

MCP is an open protocol that lets any AI application discover and call tools and data exposed by any server, so an integration is written once instead of once per application.

**Why it exists.** Before MCP, connecting M applications to N systems meant M × N custom integrations, each with its own tool format. With a shared protocol it is M + N: each application implements a client once, each system a server once. The usual comparison is the Language Server Protocol, which did the same for editors and programming languages.

**Roles.**

| Role | What it is | Example |
| --- | --- | --- |
| Host | The AI application the user sees | A chat app, an IDE, an agent runtime |
| Client | The connector inside the host, one per server | Built into the host |
| Server | A program exposing capabilities | A GitHub, Postgres or internal-API server |

**What a server offers.**

| Primitive | Controlled by | Purpose |
| --- | --- | --- |
| Tools | The model | Functions with a JSON Schema for arguments; the model decides when to call |
| Resources | The application | Read-only data addressed by URI: files, rows, documents |
| Prompts | The user | Reusable prompt templates, often surfaced as slash commands |

**Wire format.** JSON-RPC 2.0 messages over one of two transports: stdio for a local server started as a child process, and Streamable HTTP for a remote one.

**The current specification, 2026-07-28.** The [changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog.md) records the largest revision since launch.

- Stateless core. The initialise handshake and protocol-level sessions are gone. Every request carries its protocol version and client capabilities, so any server instance behind a plain load balancer can answer.
- `server/discover`. A required method through which a server advertises its versions, capabilities and identity.
- Multi Round-Trip Requests. A server that needs more input returns an "input required" result; the client retries the original request with the answers. This replaces server-initiated requests.
- Cacheable lists. List results carry a freshness hint, and servers should return tools in a stable order, which also helps prompt caching.
- Tasks moved out of the core into an official extension, for long-running work polled by the client.
- Deprecated: Roots, Sampling and Logging, and the old HTTP+SSE transport. Dynamic Client Registration is deprecated in favour of Client ID Metadata Documents.
- Authorisation hardening on the OAuth flow, including issuer validation.

Servers written against 2025 revisions that rely on sessions or the handshake need migration. Check which revision your host and SDK speak.

**Example 1: a server.** Written with the official Python SDK's decorator interface. SDK import paths have changed between major versions; confirm against the SDK release you install.

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("payments")

@mcp.tool()
def get_transaction(txn_id: str) -> dict:
    """Return status and amount for a transaction id."""
    return {"id": txn_id, "status": "settled", "amount": 249.00, "currency": "USD"}

@mcp.resource("policy://refunds")
def refund_policy() -> str:
    """The current refund policy text."""
    return "Refunds are processed within 5 business days of approval."

if __name__ == "__main__":
    mcp.run()          # stdio by default; a remote server uses Streamable HTTP
```

The function name, docstring and type hints become the tool's name, description and input schema. That description is the only thing the model sees when deciding to call it, so write it as carefully as a prompt.

**Example 2: one tool call on the wire** (Streamable HTTP, 2026-07-28 shape).

```text
POST /mcp HTTP/1.1
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: get_transaction
Content-Type: application/json

{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
 "params": {"name": "get_transaction", "arguments": {"txn_id": "T-88213"},
            "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}}}
```

**How it fits the agent loop.** The host lists a server's tools, passes their schemas to the model as ordinary tool definitions, and when the model emits a call, the client forwards it to the server and returns the result. MCP standardises the plumbing; the loop from the Agentic AI section is unchanged.

**Security.** MCP widens what a model can reach, so it widens the attack surface.

| Risk | What happens | Control |
| --- | --- | --- |
| Tool poisoning | A malicious server hides instructions in a tool description | Install only reviewed servers; pin versions; show descriptions to a human |
| Prompt injection via results | Returned data tells the model to act | Treat results as data; require approval for writes |
| Confused deputy | The server acts with its own broad credentials for any caller | Per-user OAuth tokens scoped to the resource; never a shared admin key |
| Excess scope | One server exposing read and delete together | Separate read and write servers; allow-list tools per agent |
| Data exfiltration | One tool reads secrets, another sends them out | Egress controls; do not combine private-data and open-network tools without a gate |

For regulated workloads, log every tool call with user, arguments and result as audit evidence, and put remote servers behind your normal API gateway.

**MCP and A2A.** MCP connects an agent to tools and data. Agent2Agent (A2A) is a separate protocol for agents talking to other agents. They are complementary.

**When not to use MCP.** A single application calling its own functions gains nothing from a protocol; plain tool definitions are simpler. MCP pays off when tools are shared across several hosts or teams.
