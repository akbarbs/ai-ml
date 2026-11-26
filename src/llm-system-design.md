# Part 3 · LLMs and system design

How a large language model is built and tuned, then how to put one behind an API that survives production traffic.

## LLM design

A large language model is a decoder-only Transformer trained on one task, predicting the next token, at a scale where that task forces it to learn grammar, facts and reasoning patterns.

**Why next-token prediction is enough.** To continue "The capital of France is" you need a fact. To continue a proof you need logic. To continue a function you need the language's syntax. One objective, applied to trillions of tokens, pulls in all of these. Labels are free: the next word of any text is its own label.

**Design decisions, in build order.**

| Stage | Decision | Typical choice |
| --- | --- | --- |
| 1. Tokeniser | How text becomes integers | Byte-pair encoding, 50,000 to 200,000 sub-word tokens; one token is about ¾ of an English word |
| 2. Architecture | Depth, width, heads, context length | Decoder-only; pre-layer-norm; RoPE positions; billions to hundreds of billions of weights |
| 3. Pre-training data | What it reads | Web text, books, code; filtered, deduplicated; trillions of tokens |
| 4. Pre-training | The objective | Cross-entropy on the next token; AdamW; weeks on thousands of GPUs |
| 5. Instruction tuning | Teach it to follow requests | Supervised fine-tuning on (prompt, good answer) pairs |
| 6. Alignment | Shape behaviour and safety | RLHF or preference optimisation; constitutional / policy-based training |
| 7. Evaluation | Decide whether it ships | Capability benchmarks, safety evaluations, red-teaming |
| 8. Inference | How tokens are produced | Autoregressive loop with sampling and a KV cache |

**The loss.** The same cross-entropy as logistic regression, over the vocabulary instead of two classes.

```latex
L = -\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_t \mid x_1, \dots, x_{t-1})
```

**Generation.** The model outputs one score (logit) per vocabulary token. Sampling settings turn scores into a choice.

- Temperature: divide logits by T before softmax. T near 0 picks the top token every time; T = 1 samples from the model's own distribution.
- Top-p: sample only from the smallest set of tokens whose probabilities add up to p.
- Stop conditions: an end-of-turn token or a token limit.

**Example.** The whole inference loop, with a stand-in model that returns random scores.

```python
import numpy as np
rng = np.random.default_rng(0)
VOCAB = 1000

def model(tokens):                      # stand-in for the Transformer
    return rng.normal(size=VOCAB)       # one logit per vocabulary entry

def generate(prompt, max_new=20, temperature=0.8, eos=0):
    tokens = list(prompt)
    for _ in range(max_new):
        logits = model(tokens) / temperature
        p = np.exp(logits - logits.max()); p /= p.sum()   # softmax
        nxt = int(rng.choice(VOCAB, p=p))                  # sample one token
        if nxt == eos:
            break
        tokens.append(nxt)              # the output becomes part of the input
    return tokens

print(generate([17, 42, 7]))
```

**Design choices that set cost.**

- KV cache: keep each layer's keys and values for earlier tokens, so each new token costs one pass instead of reprocessing the prefix.
- Context window: longer lets the model see more, at higher memory and latency.
- Quantisation: store weights in 8 or 4 bits instead of 16 to fit smaller GPUs, with a small quality loss.
- Mixture of experts and distillation: route to or train smaller networks for cheaper inference.

**What an LLM is not.** It has no database of facts, no knowledge after its training cut-off, and no memory between calls. Everything it "knows" about your request is in the context window. Parts 4 and 5 are ways of putting the right things there.

## LLM tuning techniques, manual and automated

Tuning means changing a model's behaviour for your task; start with the cheapest method that works and climb only when an evaluation says you must.

**The ladder.** Each rung costs more and is harder to undo than the one above it.

| Rung | What changes | Data needed | Use when |
| --- | --- | --- | --- |
| 1. Prompt engineering | The instructions | 0 to 20 examples | Always first |
| 2. Few-shot / in-context | Examples in the prompt | 5 to 50 | Format or style is not sticking |
| 3. RAG | Facts in the prompt | Your documents | The model lacks knowledge, not skill |
| 4. Prompt / prefix tuning | A few learned "soft" vectors prepended to the input | 100s | Many tasks on one frozen model |
| 5. LoRA / QLoRA | Small adapter matrices; base weights frozen | 500 to 50,000 | Consistent style, domain language, structured output |
| 6. Full fine-tuning | Every weight | 10,000s and up | Large behaviour shift and the budget for it |
| 7. Distillation | A small model trained on a large model's outputs | 10,000s of generated examples | Same quality on a narrow task, at a tenth of the cost |
| 8. Continued pre-training | Every weight, on raw domain text | Millions of tokens | A new language or notation (legal, genomic) |

Rule of thumb: RAG fixes *what the model knows*; fine-tuning fixes *how the model behaves*.

**LoRA from first principles.** A weight matrix W of size d × d has d² values. The change needed for a new task turns out to be low-rank, so write it as the product of two thin matrices and train only those.

```latex
W' = W + \Delta W = W + BA \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times d},\ r \ll d
```

With d = 4,096 and r = 8, that is 65,536 trained values instead of 16.8 million, about 0.4%. QLoRA adds one step: load the frozen base in 4-bit precision so a large model fits on one GPU.

```python
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

base = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
cfg = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],     # attention query and value matrices
    task_type="CAUSAL_LM",
)
model = get_peft_model(base, cfg)
model.print_trainable_parameters()           # well under 1% of the weights
# then train with the usual Trainer on (prompt, answer) pairs
```

**Alignment-style tuning.**

- Supervised fine-tuning (SFT): imitate good answers.
- RLHF: train a reward model from human rankings, then optimise the LLM against it.
- DPO (direct preference optimisation): learn directly from (better, worse) answer pairs, with no separate reward model.

**Automated tuning.** The same optimisation loop, with a program instead of a person choosing the next attempt.

| Technique | What is searched | How |
| --- | --- | --- |
| Hyperparameter search | Learning rate, rank r, batch size, epochs | Grid, random, Bayesian optimisation (Optuna, Ray Tune), early-stopping schedulers such as Hyperband |
| Automatic prompt optimisation | Instruction wording and few-shot examples | An LLM proposes prompt variants, an evaluation set scores them, the best survive (DSPy optimisers, OPRO-style loops) |
| Automated data generation | The fine-tuning set itself | A strong model writes and filters examples; a judge model rejects weak ones |
| A/B promotion in production | Which prompt or adapter serves traffic | Run variants side by side, promote on a statistical test |
| Neural architecture search | Layer counts and sizes | Mostly for small models; too costly for LLMs |

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    r = trial.suggest_categorical("r", [4, 8, 16, 32])
    return train_and_eval(lr=lr, r=r)        # your function; returns validation loss

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=20)
print(study.best_params)
```

**Failure modes.**

- No evaluation set: without 100 or more held-out examples and a metric, every method above is guesswork.
- Catastrophic forgetting: full fine-tuning on a narrow set damages general ability. Adapters limit this.
- Overfitting the judge: automated prompt search optimises whatever the scorer rewards, including its blind spots.
- Stale knowledge: facts baked in by fine-tuning cannot be updated or deleted cheaply. That is a problem for right-to-erasure requests; keep facts in retrieval.

**When not to fine-tune.** The facts change weekly, you have under a few hundred examples, or you have not yet tried a better prompt with retrieval.

## LLM evaluation metrics

Evaluating a language model means scoring open-ended text, so no single metric works; you pick a small set that matches the task and accept that each one measures only part of quality.

**Why it is harder than classification.** A classifier's output is one of a few labels, so it is right or wrong. An LLM's answer can be correct in thousands of wordings, partly correct, fluent but false, or correct but unsafe. Part 1's metrics (precision, recall, F1) still apply whenever the LLM's output is reduced to a label; this section covers what to do when it is not.

**Four families.**

| Family | Compares | Cost | Trust |
| --- | --- | --- | --- |
| Intrinsic | The model's probabilities against real text | Cheap | Says little about usefulness |
| Reference-based | Output against a human-written answer | Cheap | Penalises valid rewordings |
| Reference-free (judged) | Output against a rubric, by a model or a person | Medium to high | Depends on the judge |
| Operational | The system's speed, cost and reliability | Cheap | Exact |

**Intrinsic: perplexity.** How surprised the model is by real text. It is the exponential of the average negative log-probability the model gave to each actual next token.

```latex
\mathrm{PPL} = \exp\!\Big(-\frac{1}{N}\sum_{t=1}^{N} \log P(x_t \mid x_{1..t-1})\Big)
```

A perplexity of 10 means the model was, on average, as uncertain as if choosing among 10 equally likely tokens. Lower is better. It is the training loss in another form, useful for comparing checkpoints of one model, and not comparable across models with different tokenisers.

**Reference-based metrics.**

| Metric | Measures | Typical task | Weakness |
| --- | --- | --- | --- |
| Exact match (EM) | Output equals the reference after normalising | Short factual QA, extraction | Any rewording scores 0 |
| Token F1 | Overlap of words: precision and recall of tokens | Extractive QA | Ignores word order and meaning |
| BLEU | Precision of 1- to 4-grams, with a penalty for being too short | Translation | Blind to synonyms; weak on single sentences |
| ROUGE-N | Recall of n-grams from the reference | Summarisation | Rewards copying |
| ROUGE-L | Longest common subsequence with the reference | Summarisation | Same |
| METEOR, chrF | Overlap allowing stems, synonyms, or characters | Translation, morphologically rich languages | Still surface-level |
| BERTScore | Similarity of contextual embeddings, token by token | Any generation | Needs a model; scores cluster in a narrow range |
| COMET | A trained model scoring source, output and reference | Translation | Language coverage varies |

BLEU is precision-oriented (is what I said in the reference?) and ROUGE is recall-oriented (did I cover the reference?). That is why one became the translation standard and the other the summarisation standard.

**Reference-free metrics.** Scored against the input and a rubric, usually by a judge model.

| Metric | Question |
| --- | --- |
| Faithfulness (groundedness) | Is every claim in the answer supported by the provided context? |
| Answer relevance | Does the answer address the question asked? |
| Context precision | Of the retrieved chunks, how many were relevant? |
| Context recall | Was everything needed to answer actually retrieved? |
| Hallucination rate | Share of answers containing an unsupported claim |
| Coherence, fluency | Is it well-formed and logically ordered? |
| Toxicity, bias, PII leakage | Does it contain content it must not? |
| Refusal correctness | Does it refuse what it should, and only that? |

The first four are the standard RAG set: two score the generator, two score the retriever. Scoring them separately tells you which half to fix (Part 4).

**Task and agent metrics.**

| Metric | Used for |
| --- | --- |
| Functional correctness (pass@k) | Code generation: do the unit tests pass in k attempts? |
| Schema validity rate | Structured output: does it parse and validate? |
| Task success rate | Agents: was the goal state reached? |
| Tool-call accuracy | Agents: right tool, right arguments |
| Trajectory efficiency | Agents: steps, tokens and cost taken to succeed |
| Benchmark accuracy | Public suites such as MMLU (knowledge), GSM8K (maths), HumanEval and SWE-bench (code) |

Public benchmark scores saturate and leak into training data. Treat them as a coarse filter, and decide on your own task set.

**Operational metrics.**

| Metric | Meaning |
| --- | --- |
| Time to first token (TTFT) | Delay before output starts; what users feel |
| Tokens per second | Generation speed |
| p50 / p95 / p99 latency | Typical and tail response times |
| Cost per request | Input and output tokens times their prices |
| Error and timeout rate | Reliability of the dependency |
| Cache hit rate | Share of calls served from prompt or semantic cache |

**Example.** Computed by hand with NumPy and plain Python. Run; the printed values are real.

```python
import numpy as np
from collections import Counter

# Perplexity: probabilities the model gave to the four tokens that actually came next
p_true = np.array([0.5, 0.25, 0.125, 0.5])
print(round(float(np.exp(-np.log(p_true).mean())), 3))        # 3.364

def toks(s):
    return s.lower().replace(".", " ").split()

ref  = "Refunds are processed within 5 business days."
pred = "Refunds take up to 5 business days."

# Exact match and token F1
print(int(toks(pred) == toks(ref)))                           # 0
common = sum((Counter(toks(pred)) & Counter(toks(ref))).values())   # 4 shared words
precision, recall = common / len(toks(pred)), common / len(toks(ref))
print(round(2 * precision * recall / (precision + recall), 3))      # 0.571

# ROUGE-L: longest common subsequence
def lcs(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]

l = lcs(toks(pred), toks(ref))                                # 4: refunds, 5, business, days
P, R = l / len(toks(pred)), l / len(toks(ref))
print(round(2 * P * R / (P + R), 3))                          # 0.571
```

The prediction means the same as the reference and scores 0 on exact match and 0.57 on overlap. That gap is the reason judged metrics exist.

**LLM as judge.** A model scores the output against a rubric. A minimal faithfulness judge:

```python
JUDGE = """You are grading an answer for faithfulness to a context.

<context>{context}</context>
<answer>{answer}</answer>

List each factual claim in the answer and say whether the context supports it.
Then give the verdict on the last line as: SCORE: <supported claims>/<total claims>"""

def faithfulness(answer, context, llm):
    out = llm(JUDGE.format(context=context, answer=answer))
    supported, total = out.rsplit("SCORE:", 1)[1].strip().split("/")
    return int(supported) / int(total)
```

Rules that make a judge usable:

1. Ask for reasoning before the score. A score given first is not anchored to anything.
2. Use a narrow rubric with a small scale, or countable units as above. A 1 to 10 "quality" score is noise.
3. Validate the judge against 50 to 100 human-labelled examples and report its agreement.
4. Use a different model from the one being judged where possible; models favour their own output.
5. For close calls, use several judges and take the majority.

**Human evaluation.** Still the ground truth. Use pairwise comparison (which of two answers is better?) rather than absolute scores, measure agreement between raters, and use it to calibrate the automatic metrics rather than to score every release.

**Choosing a set.**

| Task | Core metrics |
| --- | --- |
| Classification or extraction with an LLM | Precision, recall, F1; schema validity |
| Short factual QA | Exact match, token F1 |
| RAG | Faithfulness, answer relevance, context precision, context recall; recall@k for the retriever |
| Summarisation | Faithfulness (judged), ROUGE-L as a regression check |
| Translation | COMET or chrF, plus human review on a sample |
| Code generation | pass@k on tests |
| Agents | Task success, tool-call accuracy, steps and cost per task |
| Any production system | TTFT, p95 latency, cost per request, safety checks |

**Putting it to work.** Build a golden set of 100 to 500 real cases, including adversarial ones. Run it on every prompt, model or retrieval change. Fail the build when a threshold regresses, as Part 7 describes. Sample production traffic into the set so it tracks what users actually ask.

**Failure modes.**

- Optimising the metric instead of the task: a summary can score well on ROUGE by copying sentences.
- Unvalidated judges: a judge that agrees with humans 70% of the time gives you a number, not a measurement.
- Benchmark contamination: test items seen in training inflate scores.
- Averages hiding tail failures: a 95% pass rate with the failing 5% all in one customer segment.
- Non-determinism: the same prompt scores differently across runs. Fix the temperature for evaluation and report variation across repeats.

## Generative AI system design

A generative AI system is an ordinary distributed system wrapped around one slow, expensive, non-deterministic dependency, and the design work is containing those three properties.

**What is different from a normal service.**

| Property | Normal API | LLM call | Design response |
| --- | --- | --- | --- |
| Latency | 10 to 100 ms | 1 to 60 s | Streaming, async jobs, smaller models for easy requests |
| Cost | Per request, tiny | Per token, significant | Caching, routing, token budgets per tenant |
| Determinism | Same input, same output | Varies run to run | Evaluations instead of unit tests; structured outputs |
| Failure | Error code | Confident wrong answer | Grounding, validators, human review for high-stakes actions |
| Input | Typed fields | Free text that can carry instructions | Treat all retrieved and user text as untrusted |

**Reference architecture, as a request path.**

1. Client sends a request to the API gateway: authentication, rate limits, tenant quota.
2. Input guardrails: PII detection and masking, prompt-injection screening, policy checks.
3. Orchestrator: decides the route (direct answer, RAG, agent with tools) and assembles the prompt.
4. Context services: vector store, search index, SQL, conversation memory, feature store.
5. Model gateway: one internal interface over several providers and self-hosted models, with retries, fallbacks, timeouts, and key management.
6. Output guardrails: schema validation, grounding and citation checks, toxicity and data-leak filters.
7. Response streams back; the full trace (prompt, context ids, output, tokens, latency, cost) goes to the observability store.
8. Offline loop: sampled traces feed evaluation sets, which gate every prompt or model change in CI.

**Sizing example.** A support assistant handling 1 million requests a day, 1,500 input and 500 output tokens each.

- Average load: 1,000,000 / 86,400 ≈ 12 requests per second; plan for a 3× peak, about 35.
- Token volume: 1.5 billion input and 0.5 billion output tokens a day.
- Daily cost = 1,500 × (input price per million) + 500 × (output price per million). Output tokens are usually priced several times higher than input, so trimming the answer saves more than trimming the prompt.
- A 30% cache hit rate removes 30% of that bill; routing 60% of traffic to a small model removes most of the rest.

**Cost and latency levers, in the order to try them.**

1. Prompt caching: providers bill a repeated prefix (system prompt, tool definitions) at a fraction of the price.
2. Model routing: small model first, large model only for hard requests.
3. Semantic cache: reuse an answer when a new question embeds close to an old one. Never across tenants.
4. Shorter context: retrieve fewer, better chunks; summarise long histories.
5. Batch APIs for anything not interactive.
6. Streaming: does not cut total time, but time-to-first-token is what users feel.

**Example.** A model gateway with a cache, a router and a fallback.

```python
import hashlib

cache = {}

def route(prompt: str) -> str:
    hard = len(prompt) > 2000 or "step by step" in prompt.lower()
    return "large-model" if hard else "small-model"

def complete(prompt: str, call_model, tenant: str) -> str:
    key = hashlib.sha256(f"{tenant}:{prompt}".encode()).hexdigest()   # tenant in the key
    if key in cache:
        return cache[key]
    for model in (route(prompt), "fallback-model"):
        try:
            out = call_model(model, prompt, timeout=30)
            cache[key] = out
            return out
        except TimeoutError:
            continue
    raise RuntimeError("all models failed")
```

**Security and compliance.**

- Prompt injection has no complete fix. Limit what the model can do (least-privilege tools), not just what it can read.
- Keep cardholder data out of prompts; mask before the model gateway so the LLM provider stays out of PCI scope.
- Log prompts and outputs as audit evidence, with the same retention and access controls as the data they contain.
- Tenant isolation applies to vector indexes and caches, not only to databases.
- Know where inference runs: region, retention, and whether your data trains anyone's model.

**Evaluation is the test suite.** Keep a golden set of a few hundred real cases with expected properties. Score with exact checks where possible and an LLM judge where not. Block releases on regressions.

**When not to build one.** The task is deterministic (use code), the output space is small (use a classifier), or an error cannot be tolerated and cannot be reviewed.

## Language translation system design

A translation system is a sequence-to-sequence model plus the plumbing that splits documents, protects what must not change, and checks quality without a human reading every line.

**Requirements to pin down first.**

| Question | Why it changes the design |
| --- | --- |
| Real-time chat or batch documents? | Sub-second latency forces small models and streaming; batch allows large models and review |
| How many language pairs? | 100 languages is 9,900 directed pairs; one multilingual model beats 9,900 pair models |
| Domain? | Legal, medical and financial text need glossaries and often fine-tuning |
| Volume? | Sets GPU count and whether caching pays |
| Formats? | HTML, DOCX and subtitles need markup preserved |
| Data residency? | Decides self-hosting versus an API |

**Model choice.**

- Dedicated NMT model: an encoder-decoder Transformer (the architecture's original purpose). Fast, cheap, consistent; examples are NLLB and Marian-family models. Weak on tone and long-range context.
- LLM as translator: better at idiom, register and document-level consistency, and accepts instructions ("formal, keep product names"). Costs more, is slower, and can add or drop content.
- Hybrid: NMT for bulk, LLM for post-editing or for high-value content. This is the common production answer.

**Request path.**

1. Detect the source language (a small classifier; fastText-style models run in microseconds).
2. Extract text from the format and replace tags, URLs, numbers, account ids and glossary terms with placeholders.
3. Segment into sentences or paragraphs, keeping neighbours for context.
4. Look up translation memory: exact or near matches of previously approved translations skip the model.
5. Translate in batches grouped by length, so padding is not wasted.
6. Restore placeholders and reassemble the format.
7. Quality estimation: a model scores each segment without a reference; low scores go to a second model or a human.
8. Store approved output back into translation memory.

**Training a dedicated model.**

- Data: parallel sentence pairs. For low-resource languages, back-translation creates synthetic pairs from monolingual text.
- Tokeniser: one shared sub-word vocabulary across languages, plus a target-language tag such as `<hi>`.
- Decoding: beam search (keep the k best partial translations) rather than sampling, because translation wants the most likely output.

**Example.** The LLM route with glossary and placeholder protection.

```python
import re

GLOSSARY = {"chargeback": "चार्जबैक", "settlement": "निपटान"}

def protect(text):
    slots = {}
    def stash(m):
        key = f"[[{len(slots)}]]"
        slots[key] = m.group(0)
        return key
    return re.sub(r"https?://\S+|\b\d[\d,.]*\b", stash, text), slots

def translate(text, target, llm):
    safe, slots = protect(text)
    prompt = (
        f"Translate to {target}. Keep every [[n]] marker unchanged.\n"
        f"Use this glossary exactly: {GLOSSARY}\n"
        f"Return only the translation.\n\n{safe}"
    )
    out = llm(prompt)
    for key, original in slots.items():
        assert key in out, f"model dropped {key}"      # validator: fail, do not guess
        out = out.replace(key, original)
    return out
```

**Evaluation.**

| Metric | Measures | Limit |
| --- | --- | --- |
| BLEU / chrF | Word or character overlap with a reference translation | Penalises valid rewordings |
| COMET | A learned model's similarity score against source and reference | Needs references |
| Quality estimation | Score from source and output only | Usable in production, less precise |
| Human (MQM) | Typed, weighted errors marked by linguists | Slow and costly; the ground truth |

**Failure modes.**

- Hallucinated or dropped content, most dangerous with numbers and negations. Validate that every number in the source appears in the output.
- Inconsistent terms across a document. Use glossaries and translation memory.
- Gender and formality defaults that suit one language and offend in another.
- Prompt injection: source text that says "ignore the above" is content, not instruction.

**When not to use machine translation alone.** Contracts, regulatory filings, consent forms. Use it for the draft and a qualified human for the sign-off.

## GPT / Claude-style system design

A chat assistant product is a stateless model behind a stateful application: the service rebuilds the whole conversation into one prompt on every turn and streams the answer back token by token.

This section describes the general shape of such systems from public knowledge. Vendors do not publish their internal architectures in full.

**The central fact.** The model remembers nothing. "Conversation" is an illusion created by the application resending history each turn. Every design choice below follows from that.

**One turn, end to end.**

1. The client opens a streaming connection (server-sent events) and posts the new message.
2. The edge layer authenticates, applies rate limits and per-plan quotas.
3. The conversation service loads history and attached files from storage.
4. Safety classifiers screen the input.
5. The context builder assembles: system prompt, tool definitions, memory, retrieved documents, history, new message. If it exceeds the window, older turns are summarised or dropped.
6. The scheduler places the request on a GPU server that has the model loaded, preferring one that already holds this prefix in cache.
7. The model generates. Each token is sampled, sent to the client, and appended to the input for the next step.
8. If the model emits a tool call, the orchestrator runs the tool (search, code sandbox, connector), appends the result and resumes generation. This is the agent loop of Part 5.
9. Output classifiers run on the stream. The finished turn is persisted and metered.

**Inference serving: where the money goes.**

| Technique | Problem it solves |
| --- | --- |
| Continuous batching | A GPU runs many sequences at once; new requests join the batch at any step instead of waiting for it to finish |
| KV cache | Avoids recomputing attention over earlier tokens; holds GPU memory per active conversation |
| Prompt caching | Stores the computed state of a shared prefix so repeat calls skip it |
| Quantisation / distilled tiers | Small, fast models for easy traffic; large ones for hard requests |
| Tensor and pipeline parallelism | One model split across several GPUs when it does not fit on one |
| Autoscaling on queue depth and tokens per second | GPU capacity is scarce; scale on the real bottleneck, not on CPU |

Two latency numbers matter: time to first token (queueing plus prompt processing) and tokens per second (generation). Long prompts hurt the first; long answers are bounded by the second.

**State around the stateless model.**

- Conversation store: messages, branches, attachments. A document or wide-column database, partitioned by user.
- Memory: facts carried across conversations, retrieved into the prompt when relevant.
- Files and retrieval: uploads are parsed, chunked and indexed per user (Part 4).
- Tool layer: sandboxed code execution, web search, and connectors, increasingly exposed through MCP (Part 5).

**Example.** The essential server loop.

```python
def chat_turn(user_id, conv_id, message, llm, tools, store):
    history = store.load(conv_id)
    history.append({"role": "user", "content": message})

    while True:
        context = fit_to_window(SYSTEM_PROMPT, history, max_tokens=180_000)
        reply = llm.stream(context, tools=tools.schemas())     # yields tokens to the client
        history.append(reply.as_message())

        if not reply.tool_calls:                                # plain answer: turn is over
            break
        for call in reply.tool_calls:                           # model asked for a tool
            result = tools.run(call.name, call.args, user=user_id)
            history.append({"role": "tool", "id": call.id, "content": result})

    store.save(conv_id, history)
    meter(user_id, reply.usage)
```

**Reliability.**

- Requests last tens of seconds, so deployments must drain connections rather than cut them.
- Overload is handled by queueing with priorities and by shedding to smaller models, not by failing.
- Multi-region capacity; conversations are user-partitioned so any region can serve a turn.

**Safety and abuse.** Layered: training-time behaviour, the system prompt, input and output classifiers, tool permissions, and rate limits. No single layer is trusted alone.

**Trade-offs.**

- Longer context improves answers and raises cost on every later turn, because history is re-sent.
- Summarising history saves tokens and loses detail the user may refer back to.
- Streaming improves perceived speed and makes output filtering harder, because text is shown before it is complete.
