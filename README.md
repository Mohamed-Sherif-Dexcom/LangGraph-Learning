# LangGraph Agents — POC Collection

A set of proof-of-concept AI agents built with [LangGraph](https://langchain-ai.github.io/langgraph/) and [LangChain](https://python.langchain.com/). Each agent demonstrates a different agentic pattern, from a basic tool-calling loop to a self-correcting RAG pipeline.

All LLM calls run **locally via [Ollama](https://ollama.com/)**, so no paid LLM API is required. Web search is done with [Tavily](https://tavily.com/).

| # | Agent | What it does | Pattern | What it demonstrates | Folder |
|---|-------|--------------|---------|----------------------|--------|
| 1 | [ReAct Tool-Calling Agent](#1-react-tool-calling-agent) | Answers a multi-step question: looks up Tokyo's current temperature on the web, triples it, then checks whether the result passes a custom rule (greater than 27). | Reason → Act loop with function calling | How an LLM decides when to call tools (web search, custom Python functions). Uses LangGraph's `ToolNode`, conditional edges and a looping `MessagesState`. | [`simple_search_example/`](simple_search_example) |
| 2 | [Reflection Agent](#2-reflection-agent) | Rewrites a tweet to make it better: one LLM writes the tweet, another critiques its length, style and virality, and the writer revises it over several rounds. | Generate → Critique → Revise | Improving output quality by having two LLM roles (writer and critic) iterate in a graph cycle with a stop condition. | [`reflection_agent/`](reflection_agent) |
| 3 | [Reflexion Agent](#3-reflexion-agent) | Writes a ~250-word research answer (e.g. on AI-powered SOC startups that raised funding), critiques its own gaps, searches the web to fill them, and returns a revised answer with numbered references. | Self-critique + web research + cited revisions | Grounding self-critique in real evidence. Uses Pydantic structured output and forced tool calls, runs searches in parallel and caps the number of iterations. | [`reflexion_agent/`](reflexion_agent) |
| 4 | [Agentic (Adaptive / Corrective / Self) RAG](#4-agentic-rag) | Answers questions from a knowledge base of blog posts on LLM agents, prompt engineering and adversarial attacks. Questions outside those topics (e.g. "How to make a pizza?") are answered from the web instead. | Routing, document grading, web fallback, hallucination checks | A self-correcting RAG pipeline. Uses a custom graph state, a conditional entry point, LLM-as-judge graders and a Chroma vector store, and retries or falls back when answers aren't grounded or useful. | [`agentic_rag/`](agentic_rag) |

---

## Tech Stack

- **Orchestration:** LangGraph (`StateGraph`, conditional edges, `ToolNode`)
- **LLM framework:** LangChain (prompts, structured output with Pydantic, tool binding)
- **LLM:** Ollama — `gpt-oss` (configurable in [`constants.py`](constants.py))
- **Embeddings:** Ollama — `llama3.2`
- **Vector store:** Chroma (local, persisted to `.chroma/`)
- **Web search:** Tavily
- **Tooling:** `uv`, `pytest`, `black`, `isort`
- **Observability (optional):** LangSmith

---

## Getting Started

### Prerequisites

- Python **3.12+**
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally, with the models pulled:

  ```bash
  ollama pull gpt-oss
  ollama pull llama3.2
  ```

- A [Tavily API key](https://app.tavily.com/) (free tier is enough)

### Setup

```bash
git clone https://github.com/Mohamed-Sherif-Dexcom/LangGraph-Learning.git
cd LangGraph-Learning

uv sync

cp .env.example .env
# then set TAVILY_API_KEY in .env
# (optional) uncomment and fill LANGSMITH_* variables to enable tracing
```

All commands below are run from the **repository root** unless stated otherwise.

---

## The Agents

### 1. ReAct Tool-Calling Agent

**Folder:** [`simple_search_example/`](simple_search_example)

A minimal ReAct agent. The LLM reasons about the user's question, decides which tool(s) to call, observes the results, and loops until it can answer.

**Tools:**
- `TavilySearch` — live web search
- `triple` — multiplies a number by 3
- `check_sherif_preferences` — returns `true` if a number is greater than 27

**Flow:** `agent_reason` → (tool calls?) → `act` → back to `agent_reason` … → `END`

<img src="simple_search_example/flow.png" alt="ReAct agent graph" width="250"/>

**Example prompt:** *"What is the temperature in Tokyo? List it, triple it and then check if it matches sherif preferences."*

```bash
uv run python -m simple_search_example.app
```

---

### 2. Reflection Agent

**Folder:** [`reflection_agent/`](reflection_agent)

Two LLM roles working against each other to improve an output:
- **Generator** — a "tech Twitter influencer" that writes or rewrites a tweet.
- **Reflector** — a "viral influencer" that critiques the tweet (length, virality, style) and gives recommendations.

The critique is fed back to the generator as a human message, and the loop stops after a fixed number of messages.

**Flow:** `generate` → `reflect` → `generate` → … → `END`

<img src="reflection_agent/flow.png" alt="Reflection agent graph" width="250"/>

```bash
cd reflection_agent
PYTHONPATH=.. uv run python reflection_agent.py
```

---

### 3. Reflexion Agent

**Folder:** [`reflexion_agent/`](reflexion_agent)

An implementation of the [Reflexion](https://arxiv.org/abs/2303.11366) pattern. Unlike plain reflection, the agent grounds its self-critique in **external evidence**:

1. **Draft** — the LLM writes a ~250-word answer and returns structured output (`AnswerQuestion`) with:
   - the answer,
   - a self-reflection (what is *missing* / *superfluous*),
   - 1–3 search queries to fill the gaps.
2. **Execute tools** — the search queries are run in parallel via Tavily.
3. **Revise** — the LLM rewrites the answer using the search results, adding **numbered citations and a References section** (`ReviseAnswer`).
4. Steps 2–3 repeat up to `MAX_ITERATIONS`.

Structured outputs are enforced with Pydantic schemas ([`schemas.py`](reflexion_agent/schemas.py)) and forced tool calls.

**Flow:** `draft` → `execute_tools` → `revise` → (loop or `END`)

<img src="reflexion_agent/flow.png" alt="Reflexion agent graph" width="250"/>

**Example prompt:** *"Write about AI-Powered SOC / autonomous SOC problem domain, list startups that do that and raised capital."*

```bash
uv run python reflexion_agent/reflexion_agent.py
```

---

### 4. Agentic RAG

**Folder:** [`agentic_rag/`](agentic_rag)

The most complete POC. It combines three advanced RAG techniques in a single graph:

| Technique | What it does here |
|-----------|-------------------|
| **Adaptive RAG** | A **router** decides whether a question goes to the vector store or straight to web search. |
| **Corrective RAG (CRAG)** | Each retrieved document is **graded for relevance**. Irrelevant ones are dropped and a **web search** supplements the context. |
| **Self-RAG** | The generated answer is checked for **hallucinations** (grounded in the documents?) and **usefulness** (answers the question?). It is regenerated or re-searched if it fails. |

**Knowledge base:** Lilian Weng's blog posts on *LLM Agents*, *Prompt Engineering* and *Adversarial Attacks on LLMs*. They are chunked (250 tokens), embedded with Ollama and stored in Chroma ([`ingestion.py`](agentic_rag/ingestion.py)).

**Graph:**

<img src="agentic_rag/graph/graph.png" alt="Agentic RAG graph" width="450"/>

**Nodes:** [`agentic_rag/graph/nodes/`](agentic_rag/graph/nodes)
- `rag_retrieve` — fetches documents from Chroma
- `grade_documents` — keeps relevant docs and flags web search if any doc is irrelevant
- `websearch` — Tavily search, appended to the context
- `generate` — answers using the context (max three sentences)

**Chains (LLM calls with structured output):** [`agentic_rag/graph/chains/`](agentic_rag/graph/chains)
- `router` → `vectorstore` | `websearch`
- `retrieval_grader` → is the document relevant? (`yes` / `no`)
- `hallucination_grader` → is the answer grounded in the documents?
- `answer_grader` → does the answer address the question?
- `generation` → the RAG answer itself

**Run:**

```bash
uv run python -m agentic_rag.graph.graph
```

Change the question at the bottom of [`graph.py`](agentic_rag/graph/graph.py). For example, *"What is agent memory?"* goes to the vector store, while *"How to make a pizza?"* goes to web search.

**Tests:** the chains have integration tests that run against the local Ollama models and the Chroma store:

```bash
uv run pytest agentic_rag -s
```

---

## Project Structure

```
.
├── constants.py               # Shared Ollama model name
├── simple_search_example/     # 1. ReAct tool-calling agent
├── reflection_agent/          # 2. Reflection agent
├── reflexion_agent/           # 3. Reflexion agent (schemas, chains, tool executor, graph)
├── agentic_rag/
│   ├── ingestion.py           # Load → split → embed → Chroma
│   └── graph/
│       ├── graph.py           # LangGraph workflow
│       ├── graph_state.py     # Shared state (question, documents, generation, web_search)
│       ├── consts.py          # Node names
│       ├── nodes/             # Graph nodes
│       └── chains/            # LLM chains + tests
├── pyproject.toml
└── .env.example
```

---

## Configuration

| Setting | Where | Default |
|---------|-------|---------|
| Chat model | [`constants.py`](constants.py) → `OLLAMA_MODEL` | `gpt-oss` |
| Embedding model | [`agentic_rag/ingestion.py`](agentic_rag/ingestion.py) → `EMBEDDING_MODEL` | `llama3.2` |
| Tavily key | `.env` → `TAVILY_API_KEY` | — (required) |
| LangSmith tracing | `.env` → `LANGSMITH_*` | disabled |

> The ReAct agent sets its model directly in [`simple_search_example/react.py`](simple_search_example/react.py).

---

## Known Limitations / Next Steps

These are POCs, not production code. Things worth addressing before taking any of them further:

- **Ingestion runs on import.** Importing `agentic_rag.ingestion` re-downloads and re-embeds the source pages every time. It writes `./.chroma` relative to the current directory. This should be a one-off script, with the retriever loading the existing store.
- **Inconsistent entry points.** Each agent is started differently (module vs. script vs. `PYTHONPATH`). A single CLI or a packaged layout would simplify this.
- **Hard-coded inputs.** Prompts and questions live in each `__main__` block. They could be exposed via CLI arguments or a small API/UI.
- **Tests need live models.** The RAG tests call Ollama and are non-deterministic, so they aren't suited to CI as-is.
- **No persistence or memory.** None of the graphs use a LangGraph checkpointer, so there are no multi-turn conversations or human-in-the-loop steps yet.
