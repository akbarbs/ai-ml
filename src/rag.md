# Part 4 · RAG

Retrieval-augmented generation puts facts in the prompt at question time instead of in the weights at training time.

## RAG

Retrieval-augmented generation finds the passages relevant to a question and places them in the prompt, so the model answers from your documents instead of from its training memory.

**Why it exists.** An LLM has three gaps: it knows nothing after its training cut-off, nothing private to your company, and it cannot cite where an answer came from. Fine-tuning addresses none of these well. Putting the facts in the prompt addresses all three.

**Mental model.** An open-book exam. The model is the student; retrieval chooses which pages are open on the desk.

**Two paths.**

Indexing, done ahead of time:

1. Load documents and extract text.
2. Split into chunks of roughly 200 to 800 tokens, with some overlap, along natural boundaries (headings, paragraphs).
3. Embed each chunk: an encoder model turns text into a vector, placing similar meanings near each other.
4. Store vectors plus text and metadata (source, date, access rights) in a vector index.

Querying, per request:

1. Embed the question with the same model.
2. Retrieve the top-k nearest chunks, filtered by the caller's permissions.
3. Rerank: a cross-encoder scores each (question, chunk) pair more accurately and keeps the best few.
4. Build the prompt: instructions, chunks with ids, question.
5. Generate, citing chunk ids.

**Similarity.** Cosine similarity is the dot product of two vectors after normalising their lengths; 1 means same direction.

```latex
\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert\, \lVert b \rVert}
```

**Example.** The whole pipeline with no framework. `embed` and `llm` are any embedding and chat model.

```python
import numpy as np

docs = [
    "Refunds are processed within 5 business days of approval.",
    "Chargebacks must be disputed within 45 days of the notice.",
    "Wire transfers above 10,000 USD require a second approver.",
]

def build_index(docs, embed):
    vecs = np.array([embed(d) for d in docs])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)    # normalise once

def retrieve(question, index, embed, k=2):
    q = embed(question); q = q / np.linalg.norm(q)
    scores = index @ q                                           # cosine similarity
    top = np.argsort(-scores)[:k]
    return [(int(i), docs[i]) for i in top]

def answer(question, index, embed, llm):
    hits = retrieve(question, index, embed)
    context = "\n".join(f"[{i}] {text}" for i, text in hits)
    prompt = (
        "Answer using only the context. Cite sources as [n]. "
        "If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    return llm(prompt)
```

**The upgrades that matter most.**

| Upgrade | Fixes |
| --- | --- |
| Hybrid search (vector + keyword BM25, merged by reciprocal rank fusion) | Exact terms, ids and error codes that embeddings blur |
| Reranking | Top-k that is similar but not actually relevant |
| Query rewriting | Follow-up questions like "and for Europe?" that mean nothing alone |
| Metadata filters | Stale versions, wrong tenant, wrong jurisdiction |
| Contextual chunks (prepend the document title and section to each chunk) | Chunks that lost their meaning when cut out |

**Failure modes, by stage.**

- Retrieval miss: the answer exists but was not retrieved. Measure recall@k on a labelled question set before touching the prompt.
- Bad chunking: a table split across chunks, or a clause separated from its exception.
- Ignored context: the model answers from memory anyway. Instruct it to refuse without support, and check citations.
- Poisoned corpus: a retrieved document containing instructions. Retrieved text is data, never commands.
- Permission leak: retrieval that skips access checks exposes documents through the model's answer.

**Evaluation.** Score the two halves separately: retrieval (recall@k, MRR) and generation (faithfulness to context, answer relevance).

**When not to use RAG.** The whole corpus fits in the context window (just include it), the question needs aggregation over all records (use SQL; see Structured RAG), or the task is about style rather than facts (fine-tune).

## Chunking strategies

Chunking decides what a single retrievable unit is, and it sets an upper limit on RAG quality: if the answer is split across two chunks or buried in an unrelated one, no retriever or model can fix it afterwards.

**Why chunk at all.** Three limits force it. An embedding model has a maximum input length. One vector for a long passage averages many topics and matches none of them well. And whatever is retrieved must fit in the prompt alongside everything else.

**The tension.**

| Chunk size | Retrieval | Generation |
| --- | --- | --- |
| Small (a sentence or two) | Precise: the vector means one thing | Too little context; pronouns and conditions lose their referents |
| Large (a page) | Blurred: the vector is an average | Plenty of context, but most of it irrelevant and it costs tokens |

Every strategy below is a way of choosing where to cut so that each chunk is one self-contained idea.

**The strategies.**

| Strategy | How it cuts | Strength | Weakness | Use for |
| --- | --- | --- | --- | --- |
| Fixed-size | Every N characters or tokens, with an overlap | Trivial, predictable size | Cuts through sentences and tables | A baseline; uniform text with no structure |
| Sentence | At sentence boundaries, grouping a few sentences | Never cuts a sentence | Sentences vary in length; a lone sentence may lack context | FAQs, short factual text |
| Recursive | Try the largest separator first (paragraph, then line, then sentence, then word) until pieces fit | Respects natural boundaries; a sensible default | Still blind to meaning | General prose; most projects start here |
| Structure-aware | At the document's own boundaries: headings, list items, table rows, code functions | Chunks match how the author organised the content; heading path becomes metadata | Needs parseable structure | Markdown, HTML, policies, manuals, code |
| Semantic | Embed consecutive sentences; cut where similarity between neighbours drops | Boundaries follow topic shifts | An embedding call per sentence; sensitive to the threshold and to embedding quality | Long unstructured text such as transcripts |
| Parent-child (small-to-big) | Index small chunks; return the larger parent section | Precise search and full context | Two stores to keep in sync | Long documents with local facts |
| Sliding window | Overlapping windows, often sentence plus neighbours | Nothing falls on a boundary | Duplicated content; larger index | Dense text where every sentence matters |
| Contextual | Prepend a short generated description of where the chunk sits in the document | Chunks stay meaningful out of context | An LLM call per chunk at index time | Documents full of references such as "the above limit" |
| Late chunking | Embed the whole document with a long-context model, then pool token vectors per chunk | Each chunk vector carries document context | Needs a long-context embedding model | Documents with heavy cross-reference |
| Agentic or proposition-based | An LLM splits text into standalone factual statements | Highest precision per chunk | Slow and costly; risk of altering content | Small, high-value corpora |
| Modality-specific | Tables as whole tables or row groups with headers repeated; code by function or class; slides per slide | Preserves units that break when cut | A parser per format | Financial reports, codebases, decks |

**Overlap.** Repeating the last 10 to 20% of one chunk at the start of the next protects facts that straddle a boundary. It costs index size and returns near-duplicates, so deduplicate after retrieval. Structure-aware and parent-child chunking reduce the need for it.

**Size.** Measure in tokens, not characters, since the limits are in tokens. A common starting range is 200 to 500 tokens for prose. The right value is found by evaluation, not by rule.

**Example.** Three strategies on a short policy document, then a retrieval test. Word-count vectors stand in for an embedding model. Run; the printed values are real.

```python
import re
import numpy as np

DOC = """# Refund policy

## Card refunds
Refunds are processed within 5 business days of approval. The amount returns to the original card. Partial refunds are allowed up to the settled amount.

## Chargebacks
A chargeback must be disputed within 45 days of the notice. Evidence must include the order record and proof of delivery. Late disputes are rejected by the network.

## Wire transfers
Wire transfers above 10,000 USD require a second approver. Transfers to new beneficiaries are held for one business day."""

def fixed(text, size=120, overlap=20):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step) if text[i:i + size].strip()]

def recursive(text, size=200, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text.strip()] if text.strip() else []
    for sep in seps:                                   # largest separator first
        if sep in text:
            out, cur = [], ""
            for part in text.split(sep):
                cand = cur + sep + part if cur else part
                if len(cand) <= size:
                    cur = cand                         # keep packing
                else:
                    if cur: out.append(cur)
                    cur = part
            if cur: out.append(cur)
            return [c for piece in out for c in recursive(piece, size, seps)]
    return fixed(text, size, 0)

def by_heading(text):                                  # structure-aware, for Markdown
    out, path, buf = [], [], []
    def flush():
        body = " ".join(b.strip() for b in buf if b.strip())
        if body: out.append((" > ".join(path), body))
    for line in text.splitlines():
        m = re.match(r"(#+)\s+(.*)", line)
        if m:
            flush(); buf.clear()
            path[:] = path[:len(m.group(1)) - 1] + [m.group(2)]
        else:
            buf.append(line)
    flush()
    return out

print(len(fixed(DOC)), len(recursive(DOC)), len(by_heading(DOC)))     # 6 3 3
print(repr(fixed(DOC)[1]))
# 't returns to the original card. Partial refunds are allowed up to the settled amount.\n\n## Chargebacks\nA chargeback must '
print(by_heading(DOC)[1])
# ('Refund policy > Chargebacks', 'A chargeback must be disputed within 45 days of the notice. Evidence must ...')

# Retrieval test: is the top chunk the one that contains the answer?
Q = "How long do I have to dispute a chargeback?"
STOP = set("the a of to is are be by for and must within up one how do i have long".split())

def top_chunk(chunks):
    words = lambda s: re.findall(r"[a-z]+", s.lower())
    vocab = sorted(({w for c in chunks for w in words(c)} | set(words(Q))) - STOP)
    def embed(s):
        v = np.array([words(s).count(w) for w in vocab], float)
        n = np.linalg.norm(v)
        return v / n if n else v
    best = max(chunks, key=lambda c: float(embed(Q) @ embed(c)))
    return "45 days" in best

print(top_chunk(fixed(DOC)))                                           # False
print(top_chunk(recursive(DOC)))                                       # True
print(top_chunk([f"{path}: {body}" for path, body in by_heading(DOC)]))  # True
```

| Strategy | Chunks | Cut mid-sentence | Top chunk contains the answer |
| --- | --- | --- | --- |
| Fixed, 120 characters with 20 overlap | 6 | All 6 | No |
| Recursive, up to 200 characters | 3 | None | Yes |
| By heading, with the heading path prepended | 3 | None | Yes |

Fixed-size chunking split the chargeback section so that the heading "Chargebacks" landed in one chunk and "45 days" in the next. The query matched the chunk with the heading, which does not contain the answer. The other two strategies kept the section whole.

A note on semantic chunking: run on the same document with these word-count vectors, it cut between almost every pair of sentences, because neighbouring sentences on one topic share few exact words. It depends entirely on a real embedding model and a tuned threshold.

**Metadata is part of the chunk.** Store with each chunk: source document and version, heading path, page or line range, date, language, and access-control tags. The heading path can also be prepended to the text before embedding, as in the example; it is the cheapest form of contextual chunking and often the most effective.

**By document type.**

| Content | Start with |
| --- | --- |
| Policies, manuals, wikis | Structure-aware by heading, with the heading path prepended; recursive inside long sections |
| Contracts and regulations | By clause or article, keeping definitions and cross-references as metadata; parent-child so a clause returns with its section |
| PDFs with mixed layout | Layout-aware parsing first; then text by section, tables whole, figures with captions |
| Tables and financial statements | Whole table if it fits; otherwise row groups with the header row repeated in each |
| Source code | By function or class using the language's syntax tree, with file path and signature |
| Chat logs and transcripts | By speaker turn or time window; semantic chunking for long monologues |
| Tickets and FAQs | One item per chunk; no splitting needed |

**How to choose.**

1. Start with structure-aware chunking if the documents have structure, otherwise recursive at about 300 tokens with 10 to 15% overlap.
2. Build a set of 50 to 100 real questions, each tagged with the passage that answers it.
3. Measure recall@k for the retriever alone (Part 1, ranking metrics).
4. Read the failures. Answers split across chunks call for larger chunks, overlap or parent-child. Right chunk ranked low calls for smaller chunks or contextual headers. Tables mangled calls for a table-specific path.
5. Change one thing and measure again.

**Failure modes.**

- A condition separated from its rule: "except for amounts above 10,000" in the next chunk.
- Orphaned references: "as described above" with nothing above.
- Tables flattened into a run of numbers with no headers.
- Duplicate boilerplate, such as headers, footers and disclaimers, in every chunk, which pollutes similarity. Strip it before chunking.
- Stale chunks left in the index after a document is updated or deleted. Key chunks by document id and version so they can be replaced together, which also matters for deletion requests.
- Chunking by characters when the embedding model's limit is in tokens, silently truncating long chunks.

## Multi-vector and multimodal RAG

Multi-vector RAG stores several different vectors for each document, searches on the small precise ones, and hands the model the large complete one.

"Multi variable RAG" is not a standard term. This section covers the two established ideas it most likely refers to: multi-vector retrieval and multimodal RAG.

**Why it exists.** One vector per chunk forces a bad compromise. Small chunks embed precisely but give the model too little context. Large chunks give context but their single vector is a blur of many topics. The fix is to stop using the same text for searching and for answering.

**Multi-vector patterns.**

| Pattern | What gets embedded (searched) | What gets returned (read) | Good for |
| --- | --- | --- | --- |
| Parent-child (small-to-big) | Sentences or small chunks | The parent section or page | Long documents with local facts |
| Summary index | An LLM-written summary of each document | The full document | Finding the right document among many |
| Hypothetical questions | Questions an LLM says each chunk answers | The chunk | User questions phrased unlike the source text |
| HyDE | A hypothetical answer generated from the query | Real chunks near that answer | Short, vague queries |
| Late interaction (ColBERT) | One vector per token | The chunk | Highest precision, at higher storage cost |
| Multi-query | Several rewordings of the question | Union of results, fused | Ambiguous questions |

All share one structure: a vector store of small things, each carrying the id of a big thing kept in a document store.

**Example.** Parent-child retrieval.

```python
parents = {}        # parent_id -> full section text
child_index = []    # (vector, parent_id)

def index_section(section_id, text, embed, split_sentences):
    parents[section_id] = text
    for sentence in split_sentences(text):
        child_index.append((embed(sentence), section_id))     # many vectors, one parent

def retrieve(question, embed, cosine, k=3):
    q = embed(question)
    ranked = sorted(child_index, key=lambda item: -cosine(q, item[0]))
    seen, out = set(), []
    for _, parent_id in ranked:                               # dedupe: one parent once
        if parent_id not in seen:
            seen.add(parent_id)
            out.append(parents[parent_id])
        if len(out) == k:
            break
    return out
```

**Multimodal RAG.** Real documents hold tables, charts and scanned pages that text extraction destroys. Three approaches, in rising cost and quality:

1. Describe: a vision model writes a text summary of each image and table; embed the summaries; return the original image to a multimodal LLM. This is the multi-vector pattern applied to images.
2. Shared embedding space: a model such as CLIP embeds images and text into one space, so a text query retrieves images directly.
3. Page-as-image: embed a screenshot of each page with a vision-language retriever (ColPali-style), skipping OCR and layout parsing entirely.

**Multi-source RAG.** The same question may need a policy PDF, a ticket history and a database row. Run a retriever per source and merge with reciprocal rank fusion, which needs only ranks, not comparable scores.

```latex
\mathrm{RRF}(d) = \sum_{r \in \text{retrievers}} \frac{1}{k + \mathrm{rank}_r(d)} \qquad k \approx 60
```

**Trade-offs.**

- Index size and indexing cost multiply; summaries and hypothetical questions each need an LLM call per chunk.
- More moving parts to keep in sync when a document changes or must be deleted.
- Returning parents uses more of the context window per hit.

**When not to use it.** Short, uniform documents such as FAQs or tickets, where one chunk is already one idea. Plain RAG with a reranker is enough.

## Decision-making RAG: adaptive, corrective, self-reflective, agentic

Decision-making RAG adds checkpoints where the system decides whether to retrieve, whether the results are good enough, and whether the answer is supported, instead of running one fixed pipeline.

"Decisive RAG" is not a standard term. The established family that matches the idea is adaptive RAG, corrective RAG (CRAG), Self-RAG and agentic RAG, covered here.

**Why it exists.** Plain RAG always retrieves once and always trusts what comes back. That fails in three ways: retrieving for "hello" wastes time and adds noise; a bad retrieval produces a confident wrong answer; and a multi-part question needs several lookups, not one.

**Four decision points.**

| Decision | Question asked | If no |
| --- | --- | --- |
| Route | Does this need retrieval, and from which source? | Answer directly, or pick another source |
| Grade documents | Are the retrieved chunks relevant? | Rewrite the query, or fall back to web search |
| Grade grounding | Is every claim in the draft supported by the chunks? | Regenerate, or retrieve more |
| Grade answer | Does the draft answer the question asked? | Loop again, up to a limit |

**The named variants.**

| Variant | Core idea |
| --- | --- |
| Adaptive RAG | A classifier routes by query complexity: no retrieval, single-step, or multi-step |
| Corrective RAG (CRAG) | A grader scores retrieved documents; low scores trigger query rewriting and web search |
| Self-RAG | The model itself emits special tokens saying when to retrieve and whether its output is supported |
| Agentic RAG | Retrieval is a tool; an agent loop decides how many times to call it and with what queries |

They differ in who makes the decision: a small classifier, a grader prompt, the generator itself, or a general agent.

**Example.** Corrective RAG as a plain loop. `grade` and `supported` are small LLM calls that return yes or no.

```python
def corrective_rag(question, retrieve, web_search, llm, max_rounds=3):
    query = question
    for _ in range(max_rounds):
        docs = retrieve(query)
        good = [d for d in docs if grade(llm, question, d)]        # decision: relevant?

        if not good:                                               # corrective action
            query = llm(f"Rewrite this as a better search query: {question}")
            good = web_search(query)
            if not good:
                continue

        draft = llm(f"Context:\n{good}\n\nAnswer with citations: {question}")
        if supported(llm, draft, good):                            # decision: grounded?
            return draft
        query = llm(f"The answer lacked support. Suggest a new query for: {question}")

    return "I could not find a supported answer."                  # refuse, do not guess

def grade(llm, question, doc):
    out = llm(f"Is this document relevant to '{question}'? Answer yes or no.\n\n{doc}")
    return out.strip().lower().startswith("yes")

def supported(llm, draft, docs):
    out = llm(f"Is every claim in the answer backed by the documents? yes or no.\n"
              f"Answer: {draft}\nDocuments: {docs}")
    return out.strip().lower().startswith("yes")
```

The same flow as a graph, with nodes for retrieve, grade, rewrite and generate, is the LangGraph example in Part 6.

**Trade-offs.**

- Each decision is another model call. A corrective loop can cost 3 to 10 times a plain RAG call and add seconds.
- Graders are models and are wrong sometimes. A strict grader causes needless loops; a lenient one changes nothing.
- Loops need a hard limit and a refusal path, or they run until the budget does.
- Behaviour is harder to test because the path varies per question. Log the path taken with each answer.

**Cheaper substitutes to try first.**

- A similarity threshold: if the best score is below a cut-off, skip generation and say "not found".
- A reranker score used as the relevance grade, at a fraction of an LLM call's cost.

**When to use it.** Wrong answers are costly (compliance, clinical, financial advice), questions vary widely in difficulty, or the corpus is incomplete and a fallback source exists. For a narrow FAQ bot it is over-engineering.

## Structured RAG

Structured RAG retrieves by running a query against structured data, such as SQL tables or a knowledge graph, instead of searching for similar text.

**Why it exists.** Vector search answers "find passages about X". It cannot answer "how many", "total by month", "which accounts link to this one within three hops". Those need computation or relationship traversal over all the data, and top-k similarity returns only a handful of fragments.

**Three forms.**

| Form | Data | The model writes | Answers |
| --- | --- | --- | --- |
| Text-to-SQL | Relational tables | A SQL query | Counts, sums, filters, joins |
| Knowledge-graph RAG | Entities and relationships | A graph query (Cypher, SPARQL), or picks entities to expand | Multi-hop questions: who is connected to whom, through what |
| GraphRAG | A graph an LLM extracts from documents, plus summaries of each cluster | Nothing; retrieval uses the prebuilt graph and summaries | "What are the main themes across these 10,000 documents?" |

A fourth, lighter form is metadata filtering: extract structured filters from the question (date range, product, region) and apply them before vector search.

**Text-to-SQL request path.**

1. Retrieve the relevant slice of the schema: table and column names, descriptions, a few sample rows. Large schemas do not fit in a prompt, so this step is itself retrieval.
2. The model writes SQL.
3. Validate: parse it, allow only SELECT, check tables against an allow-list, add a row limit.
4. Execute with a read-only, least-privilege database role.
5. On error, feed the error message back and let the model retry, a bounded number of times.
6. The model turns the result rows into an answer.

**Example.**

```python
import sqlite3, re

SCHEMA = """
transactions(id, account_id, amount, currency, country, created_at)
accounts(id, customer_id, opened_at, risk_rating)
"""

def safe(sql: str) -> bool:
    s = sql.strip().lower()
    return s.startswith("select") and ";" not in s.rstrip(";") \
        and not re.search(r"\b(insert|update|delete|drop|alter|attach|pragma)\b", s)

def ask(question, llm, db_path):
    sql = llm(
        f"Schema:\n{SCHEMA}\nWrite one SQLite SELECT statement answering: {question}\n"
        "Return only SQL."
    ).strip().strip("`")
    if not safe(sql):
        raise ValueError("rejected: not a single read-only SELECT")

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)     # read-only connection
    rows = con.execute(sql).fetchmany(200)                         # hard row cap
    return llm(f"Question: {question}\nSQL: {sql}\nRows: {rows}\nAnswer briefly.")

# ask("Total transaction amount by country in October 2026?", llm, "bank.db")
```

The string check is a first filter only. The read-only role is the real control; assume the model will eventually write something you did not anticipate.

**Knowledge-graph RAG.** Store facts as triples: (Account A) —[TRANSFERRED_TO]→ (Account B). A question such as "is this customer linked to a sanctioned entity within three hops?" becomes a path query. Vector search has no way to express "three hops".

**GraphRAG, built from documents.**

1. An LLM reads every chunk and extracts entities and relationships.
2. Community detection groups densely connected entities.
3. An LLM writes a summary of each community, at several levels.
4. Local questions start from matched entities and expand to neighbours; global questions are answered from the community summaries.

**Trade-offs.**

| Approach | Strength | Cost |
| --- | --- | --- |
| Text-to-SQL | Exact, auditable (the SQL is the explanation) | Fails on ambiguous schemas; needs column descriptions and guardrails |
| Knowledge graph | Multi-hop reasoning, explainable paths | Someone must build and maintain the graph and its schema |
| GraphRAG | Corpus-wide questions vector RAG cannot answer | Indexing is many LLM calls per document; re-indexing on change is expensive |

**Failure modes.**

- Plausible but wrong SQL: a join that silently duplicates rows. Show the SQL with the answer and test against known totals.
- SQL injection through the model: the question is untrusted input that becomes a query. Permissions, not prompts, are the defence.
- Entity resolution: "HDFC", "HDFC Bank Ltd" and "H.D.F.C." as three nodes breaks the graph.

**In practice.** Production systems route between forms: a router sends "how many" to SQL, "who is connected" to the graph, and "what does the policy say" to vector search. That router is the first decision point of the previous section.
