# Agentic document RAG

[![CI](https://github.com/alifarzadjamali/agentic-document-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/alifarzadjamali/agentic-document-rag/actions/workflows/ci.yml)

I started this as a way to teach retrieval with a folder of PDFs. You can ask a question, follow the citation back to the page, and ask a follow-up in the same conversation.

**“How many identical layers are in the Transformer encoder stack?”** The agent answered **six** and cited page 3 of `Attention.pdf` (stored as zero-based page index `2` in the trace). That page ranked first, and the agent answered on its first attempt. [Source page](data/pdf/Attention.pdf#page=3) · [Recorded answer and citation](https://github.com/alifarzadjamali/agentic-document-rag/blob/e9d68452f8d70cd01d11a0a0256620988a256a08/results/eval-agent-chroma-run2.json#L64-L93)

**“Which optimizer was used to train the Transformer, and with what beta values?”** The answer is on page 7. That page missed the top four in the retrieval test. In the agent run, the search for `Transformer optimizer beta values` used both attempts, and the agent returned “I could not find support for an answer in the indexed documents.” [Expected answer and page](eval/golden.jsonl) · [Recorded trace](https://github.com/alifarzadjamali/agentic-document-rag/blob/e9d68452f8d70cd01d11a0a0256620988a256a08/results/eval-agent-chroma-run2.json#L281-L305)

Tightening the grounding instructions helped the agent answer 19 of 27 answerable questions, up from 13. Of the eight it still refused, six had the same retrieval problem as the optimizer question. [Evaluation](#evaluation)

## Architecture

```mermaid
flowchart LR
    P[PDFs] --> L[Loader and chunker] --> E[HF embeddings] --> V{VectorStore}
    V --> C[(Chroma)]
    V --> F[(FAISS)]

    Q[Question] --> R[route]
    R -->|small talk| S[respond]
    R -->|retrieve| RT[retrieve] --> G[grade]
    G -->|relevant| GEN[generate] --> GC[check_grounding]
    G -->|weak, budget left| RW[rewrite] --> RT
    G -->|weak, budget spent| X[refuse]
    GC -->|supported| A[answer with citations]
    GC -->|not supported| X
    S & A & X --> M[remember turn]
    M --> CP[(SQLite checkpointer)]
    V -.-> RT
```

Read the code in this order: `graph.py` (state, nodes and edges), `vector_store.py`, `llm.py`,
`evaluation.py`, `mcp_server.py`, `cli.py`.

### Decision variables

The agent's state (`RAGState` in `graph.py`) records every decision, so a run can be inspected and
each branch is tested with a scripted model in `tests/test_graph.py`.

| Variable | Set by | Controls |
| --- | --- | --- |
| `standalone_question` | route | Follow-up resolved against the last 3 turns; used for grading and generation |
| `route` | route | `respond` skips retrieval for greetings and thanks; otherwise `retrieve` |
| `search_query`, `rewritten_query` | route, rewrite | Text sent to the vector store on this attempt |
| `scores`, `retrieval_score` | retrieve, grade | Chunks below `MIN_SCORE` (cosine, default 0.25) never reach the grader |
| `relevant` | grade | LLM verdict on the remaining chunks |
| `attempts`, `max_attempts` | retrieve, route | Retry budget (`MAX_ATTEMPTS`, default 2) |
| `grounded` | check_grounding | Valid `[n]` citations and an LLM check that the cited excerpts support the answer |
| `confidence` | check_grounding | Mean similarity of the cited chunks; 0 when refused |
| `citations` | check_grounding | Source file and page of each cited chunk |

| After `grade` | Next node |
| --- | --- |
| `relevant` | generate |
| not relevant and `attempts < max_attempts` | rewrite, then retrieve again |
| not relevant and budget spent | refuse |

## MCP server

`document-rag-mcp` serves the index over stdio with the settings from `.env`. A generic client
configuration:

```json
{
  "mcpServers": {
    "document-rag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/agentic-document-rag", "document-rag-mcp"]
    }
  }
}
```

| Tool | Returns |
| --- | --- |
| `search_documents(query, k=4)` | Chunks with source, page, cosine score and text |
| `answer_question(question, thread_id=None)` | Answer, outcome, citations and decision trace; reuse `thread_id` for follow-ups |
| `list_sources()` | Indexed files with chunk counts |

## Evaluation

`eval/golden.jsonl` has 31 questions written from the two bundled papers: 27 with the source page
that answers them and 4 the documents cannot answer. Run it with:

```text
uv run document-rag eval --retrieval-only --out results/retrieval-chroma.json
uv run document-rag eval --judge --out results/eval-agent.json
```

Results from local runs on 18 December 2026: all-MiniLM-L6-v2 embeddings, 1,000-character chunks,
top-4, generator `llama3.1:8b-instruct-q8_0`, judge `gemma4:12b`, both through Ollama.

| Retrieval (27 answerable questions) | Chroma | FAISS |
| --- | ---: | ---: |
| hit@4 (expected page in top 4) | 0.778 | 0.778 |
| MRR | 0.639 | 0.639 |

Source: [`results/retrieval-chroma.json`](results/retrieval-chroma.json),
[`results/retrieval-faiss.json`](results/retrieval-faiss.json).

| Agent (Chroma) | Run 1 | Run 2 |
| --- | ---: | ---: |
| Answer rate, answerable questions | 0.481 | 0.704 |
| Keyword accuracy, answerable questions | 0.481 | 0.667 |
| Citation hit rate (answered; cites the expected page) | 0.923 | 0.895 |
| Citation precision (answered) | 1.000 | 1.000 |
| Faithfulness, LLM judge (answers judged) | 1.000 (13) | 0.965 (19) |
| Refusal rate, unanswerable questions | 1.000 | 1.000 |
| Mean retrieval attempts | 1.29 | 1.29 |
| Median latency per question | 1.2 s | 3.9 s |

Source: [`results/eval-agent-chroma-run1.json`](results/eval-agent-chroma-run1.json),
[`results/eval-agent-chroma-run2.json`](results/eval-agent-chroma-run2.json).

Run 1 exposed a grounding check that rejected correct answers: without the question and a
definition of support, the 8B model answered NO even to supported answers such as "√dk [1]".
Run 2 uses the revised prompt. Retrieval is now the main limit: 6 of the 8 answerable questions
the agent refused are exactly the 6 whose expected page was not in the top 4.

### Regression gate

CI (`.github/workflows/ci.yml`) runs ruff, the test suite with scripted fake models, then builds
both indexes and fails if retrieval on the golden set drops below hit@4 0.75 or MRR 0.60:

```text
uv run document-rag eval --retrieval-only --min retrieval_hit_at_k=0.75 --min retrieval_mrr=0.60
```

Any summary metric can be gated with `--min METRIC=VALUE`; the command exits 1 on a failure.

## Tests

```text
uv run pytest
uv run ruff check src tests
```

The tests need no network models. Graph paths (answer, retry then answer, budget spent then refuse,
ungrounded answer refused, small talk), memory across turns and threads, both vector backends, the
MCP tools through an in-process client and the evaluation metrics all run with scripted chat
models and a deterministic test embedding.

## Teaching material

The project began as a RAG exercise for students. The [mini lecture](MINI_LECTURE.md) explains
the idea, the [workshop](WORKSHOP.md) is a short hands-on exercise, and
[`student_handout/`](student_handout/) has a standalone notebook.

## License

The original code and documentation are under [MIT](LICENSE). The example PDFs in `data/pdf/` are
third-party reading material and are not licensed by this repository. Check the source documents'
own terms before redistributing them.

## Quick start

**Find a page locally.** From the repo root, use Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/). The first ingest downloads the embedding model and indexes the two bundled PDFs. Search prints ranked passages with their source pages.

```bash
uv sync --frozen
uv run document-rag ingest
uv run document-rag search "How many identical layers are in the Transformer encoder stack?"
```

**Ask for a cited answer.** With [Ollama](https://ollama.com) running locally, use the same question to see the answer, citation and decision trace.

```bash
ollama pull llama3.1:8b-instruct-q8_0
uv run document-rag ask --agentic --trace "How many identical layers are in the Transformer encoder stack?"
```

Use `--thread demo` on successive questions to preserve conversation memory. Plain `ask` retrieves once before answering. To switch to FAISS, set `VECTOR_BACKEND=faiss` in `.env` and ingest again. The [example settings](.env.example) also support Groq, which receives the retrieved passages when selected.

## Limitations

The agent still refuses 8 of the 27 answerable questions, mostly because fixed-size chunks and a
small embedding model miss the right page. The golden set covers two papers in one field, so the
numbers do not predict results on other documents.

What the metrics miss: hit@k checks the page, not whether the chunk holds the fact. Keyword
accuracy is strict about wording. The judge is itself a language model (a different one from the
generator, to avoid it grading its own answers). 31 questions is a small set, and both runs are
single runs of a stochastic system.
