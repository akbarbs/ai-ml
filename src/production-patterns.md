# Part 7 · Production agent patterns

The patterns that separate a demo agent from one that runs unattended, taken from Antonio Gulli's *Building AI Agents: From Design Patterns to Production* and applied to one worked system.

## Three disciplines

The book's thesis is that agent work has moved through three stacked disciplines, and each one removes the human from a job the previous one left them doing.

The source is the public notes for the book, with code at [agulli/atlas-agents](https://github.com/agulli/atlas-agents/tree/main). It is the sequel to *Agentic Design Patterns*, whose 21 patterns are listed in Part 5. That book covers how to write an agent; this one covers how to keep it running. This part summarises and applies its patterns in new words and new examples; it does not reproduce the book.

| Discipline | Who is the loop | What you engineer | What the human still does |
| --- | --- | --- | --- |
| Prompt engineering | The human: prompt, read, correct, prompt again | The words | Triggers every run, checks every output, remembers what was tried |
| Context and harness engineering | The environment helps: right files, tools, boundaries, a check after every write | The workspace | Decides when a turn happens and whether the result is acceptable |
| Loop engineering | The system: trigger, run, verify, compress lessons, repeat | The termination condition | Writes the goal; handles escalations |

**They stack.** A loop around a weak prompt in an unstructured workspace only produces bad output faster and at higher cost. Each layer assumes the one beneath it is sound.

**The inversion to hold on to.** In a well-built loop the model is rarely the limit. The verifier is: the part that decides whether the work is actually done. A mid-tier model with a strict, checkable verifier converges. A top model with a vague one reports success and stops.

**How this maps to earlier parts.**

| Earlier idea | What production adds |
| --- | --- |
| The 30-line agent loop (Part 5) | Limits, checkpoints, a watchdog, a verifier outside the model |
| Prompt types (Part 5) | A fixed four-layer structure, versioned and regression-tested |
| Guardrails pattern (Part 5) | Enforcement moved out of the prompt and into code |
| Agentic RAG (Part 4) | Three memory lifetimes, decay, and a crash-safe scratchpad |
| agentic-chatops (Part 5) | The same ideas generalised: predict, verify by code, escalate |

## Pattern catalogue

Thirty-four patterns from the book, regrouped here by the production failure each one prevents rather than by chapter.

**The agent does the wrong thing.**

| Pattern | Mechanism | Layer |
| --- | --- | --- |
| Four-layer prompt | Identity, instructions, context and output constraints kept as separate blocks, so each can be tested and changed alone | Prompt |
| Prompts as code | Version-controlled, with an evaluation run before every deploy | Prompt |
| Spec first | A machine-readable definition of "done" (an AGENTS.md-style file) written before the agent starts | Harness |
| Plan before execute | The agent proposes a plan for review on anything touching several files; rejecting a plan is cheaper than reverting changes | Harness |
| Clarify, execute, verify skills | Each skill states what must be known first, which shortcuts the agent will be tempted by, and what evidence proves completion | Harness |

**The agent does something dangerous.**

| Pattern | Mechanism | Layer |
| --- | --- | --- |
| Enforcement in code | Anything safety-critical is a deterministic harness rule, never a sentence in the prompt | Harness |
| Allow-list, not block-list | Shell commands and tools are permitted by name; everything else does not run | Harness |
| Resolved-path check | Resolve every path before writing and compare with the workspace root; defeats `..` and symlink tricks | Harness |
| Least privilege at the registry | Remove a tool from an agent's registry instead of asking it not to use the tool | Harness |
| Layered guardrails, cheap to costly | Regex first, small classifier second, main agent last; most bad input never reaches the expensive call | Harness |
| Scan fetched content | Emails, documents and web pages are screened before entering context, because indirect injection arrives there | Harness |
| Output PII filter | Runs on every response, unconditionally | Harness |
| Sandboxed execution | Model-written code never runs on the host; a container or microVM behind a swappable backend interface | Harness |
| Interrupt before mutation | Any step that changes data or spends money pauses for a human | Harness |
| Model proposes, code disposes | The loader decides which skill files load; the model only asks | Harness |

**The agent stops, loops or forgets.**

| Pattern | Mechanism | Layer |
| --- | --- | --- |
| Iteration cap | Every loop has a hard maximum | Loop |
| Failures as edges | In a state graph a failed step routes to a retry or escalation node, the same way success routes forward | Harness |
| Persisted checkpoints | State saved after each step, so a restart resumes and a bad run can be replayed | Harness |
| Scratchpad | The plan is written down first and updated per step; a crash resumes from it | Harness |
| Three memory lifetimes | Session messages, cross-session semantic store, and an episodic log of what was tried; old unused memories decay | Harness |
| Daemon with watchdog | The agent runs as a service with a heartbeat file; a separate process restarts it with exponential backoff | Loop |
| Idempotent tools | Check whether the action already happened before doing it, so a retry does not duplicate | Harness |
| Machine-checkable termination | "Done" is a condition a script can test with no judgment call | Loop |
| Lessons, not transcripts | Each failed attempt is compressed to one line fed into the next attempt | Loop |
| Futility detection | Fingerprint each failure; if the fingerprint repeats, the loop is stalled, so pause and page a human | Loop |

**The system costs too much or cannot be trusted.**

| Pattern | Mechanism | Layer |
| --- | --- | --- |
| Cost budget | A token or money ceiling that raises an exception when crossed | Loop |
| Model portability | One abstraction over providers, a fallback chain, large models to plan and small ones to execute | Harness |
| Routing without an LLM | Embedding similarity dispatches simple intents in under a millisecond | Harness |
| Progressive disclosure | A short catalogue of skills and references in context; full text fetched only when needed | Prompt |
| Trajectory evaluation | Score tool calls, latency and cost, not only the final answer | Loop |
| Reasoning before score | An LLM judge writes its reasoning first, then the grade; several judges vote on borderline cases | Loop |
| CI evaluation gate | Pass-rate and safety thresholds fail the build; red-team cases run every time | Loop |
| Builder and adversary | A second agent is told to attack the first one's work; humans review only the disagreements | Loop |
| Logged self-modification | A harness may rewrite its own prompts or tools, but every change is versioned and evaluation-gated | Loop |

**On multi-agent designs.** The book's position matches Part 5: count the coordination cost before adding an agent. Handoffs (one router, several specialists, no shared state) cover most routing needs, with the conversation compressed before it is passed on. A sequential crew suits a known pipeline. Debate is worth its cost only where a wrong answer is expensive.

**On protocols.** Beyond MCP and A2A (Part 5), the book covers A2UI, where an agent declares an interface as data for the client to render, and AP2, where an agent's purchase must carry a signed chain of mandates recording what the user authorised and what was bought.

## Applied: a payment-dispute agent

The same agent built four times, each pass adding one group of patterns, shows what each layer buys.

**The task.** A card issuer receives dispute emails. The agent reads one, pulls the transaction, classifies the dispute, drafts the chargeback record and, if the evidence supports it, files it. Filing moves money and starts a regulatory clock, so it is the irreversible step.

The examples are written for this document, not taken from the book, and were not run except where stated.

**Pass 1: prompt layer.** Four blocks assembled by code. A change to the output format cannot accidentally alter the rules.

```python
IDENTITY = "You are a dispute analyst for a card issuer. You never give legal advice."

INSTRUCTIONS = """\
1. Fetch the transaction before classifying. Never classify from the email alone.
2. If amount or date is missing from the email, take it from the transaction record.
3. If the evidence does not support a reason code, set action to "needs_review".
"""

OUTPUT = """\
Return JSON only:
{"reason_code": str, "amount": number, "merchant": str,
 "action": "file" | "needs_review" | "reject", "evidence": [str]}
"""

def build_prompt(context: str) -> str:
    return "\n\n".join([IDENTITY, INSTRUCTIONS, f"<context>\n{context}\n</context>", OUTPUT])

PROMPT_VERSION = "dispute-v3"        # logged with every run; changed only with an eval pass
```

**Pass 2: skill with clarify, execute, verify.** A declarative skill file. Only its description sits in context until a dispute arrives; the body loads on match.

```text
---
name: file-chargeback
description: File a card chargeback for a disputed transaction. Use for dispute,
  chargeback, unauthorised charge, duplicate charge, item not received.
---

Before you start (clarification gates)
- Transaction id is known and the record has been fetched.
- Dispute is inside the network's filing window for its reason code.
- Cardholder identity on the email matches the account.

Shortcuts you will be tempted to take (do not)
- "The email is clear, so I can skip fetching the transaction."
- "The amount is small, so approval is not needed."
- "Filing failed, so I will file again." Check whether a case already exists first.

Done means (verification)
- A case id returned by the filing tool, or action = needs_review with reasons.
- Every item in `evidence` quotes a field from the transaction or the email.
```

**Pass 3: harness.** The rules that must hold are code. The model is never asked to remember them.

```python
import re

READ_TOOLS  = {"get_transaction", "get_account", "search_policy"}
WRITE_TOOLS = {"file_chargeback"}

INJECTION = re.compile(r"ignore (all|previous|the above)|system prompt|you are now", re.I)
PAN = re.compile(r"\b(?:\d[ -]?){13,19}\b")

def screen_external(text: str) -> str:
    """Layer 1: free and instant. Runs on the email and on every fetched document."""
    if INJECTION.search(text):
        raise ValueError("possible injection in external content")
    return PAN.sub("[PAN]", text)                 # card numbers never reach the model

def call_tool(name, args, approved_by=None):
    if name not in READ_TOOLS | WRITE_TOOLS:      # allow-list: anything else does not run
        raise PermissionError(name)
    if name in WRITE_TOOLS:
        if approved_by is None:                   # interrupt before mutation
            return {"status": "awaiting_approval", "tool": name, "args": args}
        existing = find_case(args["txn_id"])      # idempotent: a retry returns the same case
        if existing:
            return existing
    return TOOLS[name](**args)

def filter_output(text: str) -> str:
    return PAN.sub("[PAN]", text)                 # on every response, unconditionally
```

The regex screen is only the first layer. A small classifier model sits behind it for what patterns miss, and the main agent behind that.

**Pass 4: state graph and loop.** Five nodes, with failure as an edge and an interrupt before filing.

1. `fetch` loads the email and transaction. On error it routes to `escalate`.
2. `classify` produces the structured record.
3. `verify` is code: required fields present, amount equals the transaction amount, every evidence line traceable. On failure it routes back to `classify` with a one-line lesson, up to the loop's limits.
4. `approve` is an interrupt. The graph persists and waits for a human.
5. `file` calls the write tool, then confirms the case exists.

State is checkpointed after every node, so an approval that arrives the next morning resumes the same run. The loop around `classify` and `verify` is the next section.

**What each pass prevents.**

| Pass | Failure it removes |
| --- | --- |
| 1 Prompt | Output the downstream parser cannot read; rules lost in a rewrite |
| 2 Skill | Classifying without fetching; filing twice; calling the job done without evidence |
| 3 Harness | Card data in prompts and logs; injected instructions in a forwarded email; an unapproved filing |
| 4 Graph and loop | Lost work on restart; silent retries; an agent that reports success it did not achieve |

**Compliance view.** Pass 3 keeps card numbers out of the model provider's scope. The approval interrupt and the checkpoint history together give an audit trail of who approved what, on which evidence, under which prompt version.

## The engineered loop

An engineered loop has five parts: a trigger, a termination condition a script can check, structured feedback, compaction of what was learned, and a way to lose.

| Part | Question it answers | Dispute agent |
| --- | --- | --- |
| Trigger | What wakes the loop? | A new dispute email on the queue |
| Termination condition | Could a shell script decide it is done? | Record has all required fields and matches the transaction |
| Structured feedback | What does the next attempt need to know? | "missing fields: reason_code", not a raw dump |
| Compaction | What survives from a failed attempt? | One line per attempt |
| Escalation | How does the loop give up? | Same failure three times, budget exceeded, or attempts exhausted |

**The test for a goal.** "Improve the dispute handling" never terminates, because nothing can check it. "Every record passes `verify` and the filing tool returns a case id" does. If detecting "done" needs human judgment, fix the goal before building the loop.

**Watchdog against stall guard.** A watchdog notices a dead agent and restarts it. The stall guard notices a live one that keeps failing the same way while spending money. They are separate mechanisms and both are needed.

**Example.** Written for this document and run; the printed results are real.

```python
import hashlib, re

def fingerprint(evidence: str) -> str:
    """Same failure, same id: strip numbers and whitespace before hashing."""
    norm = re.sub(r"\d+", "N", evidence.lower())
    return hashlib.sha256(" ".join(norm.split()).encode()).hexdigest()[:8]

def run_loop(goal, agent, verify, max_attempts=6, max_cost=5.00, stall_after=3):
    lessons, seen, cost = [], [], 0.0
    for attempt in range(1, max_attempts + 1):
        work, spent = agent(goal, lessons)            # generator: cheap, willing
        cost += spent
        ok, evidence = verify(work)                   # verifier: code, not the model
        if ok:
            return {"status": "done", "attempts": attempt, "cost": round(cost, 2)}
        fp = fingerprint(evidence)
        seen.append(fp)
        lessons.append(f"attempt {attempt}: {evidence.splitlines()[0][:120]}")   # a line, not a transcript
        if seen[-stall_after:].count(fp) == stall_after:
            return {"status": "escalated", "reason": "same failure 3x", "lessons": lessons}
        if cost > max_cost:
            return {"status": "escalated", "reason": "budget exceeded", "lessons": lessons}
    return {"status": "escalated", "reason": "attempts exhausted", "lessons": lessons}

# --- demo with scripted agents ---------------------------------------------
def verify(work):                                     # a condition a script can check
    missing = [f for f in ("amount", "merchant", "reason_code") if f not in work]
    return (not missing, f"missing fields: {missing}")

def improving_agent(goal, lessons):                   # uses the lessons: one more field each time
    fields = ["amount", "merchant", "reason_code"][: len(lessons) + 1]
    return {f: "x" for f in fields}, 0.40

def stuck_agent(goal, lessons):                       # ignores the lessons
    return {"amount": "x"}, 0.40

print(run_loop("complete dispute record", improving_agent, verify))
# {'status': 'done', 'attempts': 3, 'cost': 1.2}
print(run_loop("complete dispute record", stuck_agent, verify)["reason"])
# same failure 3x
```

The improving agent finishes on attempt 3. The stuck one is stopped after three identical failures at a cost of 1.20, instead of running to the attempt limit.

**Why fingerprint instead of counting failures.** Six different failures can be progress. Three identical ones are not. Stripping numbers before hashing makes "line 47" and "line 52" of the same error count as one failure.

**Failure modes.**

- A weak verifier gets exploited. The loop optimises for exactly what is measured, so a verifier that checks only field presence will be satisfied by plausible nonsense. The verifier is the real design problem.
- Lessons that are too terse lose the reason an approach failed, and the agent repeats it in different words.
- A loop with no budget ceiling converts a bug into an invoice.
- Self-improving variants (a critic rewriting the prompt between attempts) change production behaviour. Log and version each change and gate it on the evaluation suite.

## Adoption order, and where it does not pay

Add the patterns in the order that failures become expensive; most agents need the first six and few need the last two.

1. Iteration cap and cost budget. Two lines each, and they bound every other mistake.
2. Structured output with validation, so downstream code never parses free text.
3. Four-layer prompt under version control.
4. An evaluation set of real cases, run in CI with thresholds. Without it nothing after this point can be judged.
5. Enforcement in code: tool allow-list, resolved paths, PII filter, screening of fetched content.
6. Interrupt before any mutation, with persisted checkpoints.
7. Sandbox, as soon as the agent runs code it wrote.
8. Memory with decay and a scratchpad, when tasks outlive one context window.
9. Daemon and watchdog, or a managed agent platform, when it must run unattended.
10. The engineered loop with stall detection, once "done" is machine-checkable.
11. Builder and adversary agents, when review volume exceeds what people can read.
12. Self-modifying harness, only with full logging and an evaluation gate.

**Build or buy.** Managed agent platforms run the loop, state and restarts for you while the prompt, tools and task logic stay yours. The book's advice is to build a small harness once first, so you know what is being traded away.

**Where the patterns do not pay.**

| Situation | Why |
| --- | --- |
| The task is a fixed flowchart with no model-dependent branch | Write a script; there is no agent to harden |
| "Done" cannot be checked by code and the goal cannot be rewritten | A loop has no termination condition; keep a human in it |
| Low volume, low stakes, a person reads every output anyway | The harness costs more than the errors |
| The irreversible action cannot be gated or made idempotent | No amount of looping makes it safe to automate |

**Caveats on the source.**

- The notes describe tools that change monthly (coding agents, managed platforms, protocol revisions). Treat product specifics as dated and the patterns as durable.
- Figures the book quotes, such as judge agreement rates and automation ceilings, are the author's and were not checked here.
- This part was written from the chapter summaries and the loop-engineering chapter, not a full read of all 389 pages.
