# AI/ML from First Principles

Twenty-six topics, from a straight line fitted to data up to agents that call tools, each built from the problem it solves and each with a worked example.

## Map

Read the parts in order; each part uses only ideas from the parts before it.

| Part | Topics | The question it answers |
| --- | --- | --- |
| [1 · Classical ML](classical-ml.html) | Discriminative vs generative, linear regression, logistic regression, softmax, support vector machines, model performance metrics | How does a machine learn anything from examples? |
| [2 · Neural networks](neural-networks.html) | Neural networks, deep networks, convolutional networks, Transformers, diffusion models | How does it learn its own features, for images and for language? |
| [3 · LLMs & system design](llm-system-design.html) | LLM design, tuning techniques, LoRA, RLHF and DPO, distilled models, inference engines, LLM evaluation metrics, generative AI system design, translation system, GPT / Claude-style system | How is a language model built, adapted and served? |
| [4 · RAG](rag.html) | RAG, chunking strategies, multi-vector and multimodal RAG, decision-making RAG, structured RAG | How does a model answer from facts it was never trained on? |
| [5 · Prompts, agents, MCP](agents-mcp.html) | Prompt types, agentic AI, agentic patterns, the agentic-chatops repository, MCP | How does a model go from answering to acting? |
| [6 · Frameworks](frameworks.html) | LangChain, LangGraph, CrewAI, AutoGen, n8n | Which tool packages all of this, and when is none needed? |
| [6a · LangChain reference](langchain-reference.html) | Models, messages, tools, agents, middleware, structured output, memory, streaming, retrieval, MCP, legacy map | What is the exact API for each LangChain component? |
| [6b · LangGraph reference](langgraph-reference.html) | State, nodes and edges, Send and Command, persistence, interrupts, streaming, reliability, subgraphs, use cases, pitfalls | What is the exact API for each LangGraph component, and which graph shape fits which problem? |
| [7 · Production patterns](production-patterns.html) | Prompt, harness and loop engineering; 34 patterns; a worked payment-dispute agent | What makes an agent safe to run unattended? |

Every topic follows the same order: why it exists, the core idea, mechanics, a worked example, failure modes and trade-offs, and when not to use it.

Examples are in Python. The NumPy and scikit-learn examples in Parts 1 to 4 were run and their printed results are the real outputs, as were the LangGraph reference examples, which use stand-in functions in place of a model. Other examples that call a model or a framework are illustrative and were not executed.

Two topic names were interpreted: "multi variable RAG" as multi-vector and multimodal RAG, and "decisive RAG" as the adaptive / corrective / agentic family. Neither is a standard term.

## The one idea underneath

Every model here is the same three parts, a model, a loss and an optimiser; the 26 topics differ only in which part they change and what they build around it.

| Step | What changes | Result |
| --- | --- | --- |
| Linear regression | Model: a weighted sum. Loss: squared error | Predicts a number |
| Logistic regression | Adds a sigmoid; loss becomes cross-entropy | Predicts a probability |
| SVM | Loss becomes hinge; maximise the margin | A more robust boundary; kernels bend it |
| Neural network | Stack units with non-linearities; train by backpropagation | Learns its own features |
| Deep network | More layers, plus ReLU, normalisation, residual connections | Features built from features |
| CNN | Share weights across positions | Efficient on images |
| Transformer | Replace fixed wiring with attention | Every token can use every other token |
| LLM | A Transformer trained to predict the next token, at scale | General text generation |
| Tuning | Adjust some or all weights, or only the prompt | A model fitted to your task |
| RAG | Leave weights alone; put facts in the prompt | Current, private, citable answers |
| Agent | Put the model in a loop with tools | Actions, not just text |
| MCP and frameworks | Standardise the loop's plumbing | Reuse across applications |

The classifiers from neural networks onward reuse logistic regression's loss: an LLM is trained with the same cross-entropy, over 100,000 token classes instead of two. From RAG onward nothing is trained at all; the work moves from the weights to the context window.

## Sources

Pages opened for the time-sensitive sections. Parts 1 to 4 are textbook material and cite none.

- [agentic-chatops repository](https://github.com/papadopouloskyriakos/agentic-chatops): README, for the repository section in Part 5
- [MCP specification 2026-07-28, key changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog.md)
- [LangChain v1 release notes](https://docs.langchain.com/oss/python/releases/langchain-v1) and [LangChain and LangGraph 1.0 announcement](https://www.langchain.com/blog/langchain-langgraph-1dot0)
- [Microsoft Agent Framework Version 1.0](https://devblogs.microsoft.com/agent-framework/?p=5212), for AutoGen's status
- [CrewAI changelog](https://docs.crewai.com/en/changelog)
- [n8n: MCP servers](https://docs.n8n.io/build/integrate-ai/mcp-servers)

Search-result summaries, not opened pages, were the basis for three dates: the October 2025 release of LangChain and LangGraph 1.0, AutoGen 0.4 in January 2025, and AutoGen's maintenance status. The 21-pattern list from Gulli's book is from recall.
