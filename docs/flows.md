# Application Flows

## 1. Query Flow (core)

```
User question
    │
    ├──► SQL Branch (asyncio.to_thread)
    │       LangChain create_sql_query_chain
    │         → LLM generates SQL
    │         → QuerySQLDataBaseTool executes against PostgreSQL
    │         → returns { sql_query, sql_result }
    │
    └──► Vector Branch (asyncio.to_thread)
            HFRouterEmbeddings.embed_query(question)
              → Pinecone similarity search (top-5, threshold 0.25)
              → returns list[Document] with source metadata

Both branches run in parallel via asyncio.gather().

    │
    ▼
Synthesis LLM (Llama-3.3-70B via HuggingFace Router)
    Prompt = system instructions + question + sql_result + vector_context
    → final_answer (markdown string)

    │
    ▼
Response: { question, sql_query, sql_result, vector_context, final_answer }
```

---

## 2. SQL Chain (`src/sql_chain.py`)

LangChain's `SQLDatabaseChain` was removed in v0.4+. We replicate it with:

- `create_sql_query_chain` — prompts the LLM to write a SQL query
- `QuerySQLDataBaseTool` — executes the query against PostgreSQL
- `_clean_sql()` — strips markdown fences, prefixes, and trailing prose from raw LLM output before execution

Tables exposed to the LLM: `companies`, `financial_metrics`, `segments`, `pnl_summary`.

---

## 3. Vector Store (`src/vector_store.py`)

**Ingestion** (`ingest_docs.py`):
- Loads `.txt` / `.pdf` files from `data/reports/`
- Chunks to 800 chars with 120-char overlap
- Embeds via HuggingFace Inference API (`BAAI/bge-small-en-v1.5`, dim=384)
- Upserts to Pinecone serverless index (`financial-docs`, us-east-1)

**Retrieval**:
- Embeds the query with the same model
- `PineconeVectorStore.similarity_search_with_relevance_scores()`
- Filters results below score threshold (0.25) before returning

---

## 4. Web UI Flow (`app.py` + `static/index.html`)

```
Browser
  POST /api/query  { question: "..." }
       │
  FastAPI endpoint
       │
  FinancialAgent.query_async(question)   ← awaited directly (no event loop conflict
       │                                    because agent uses asyncio.to_thread internally)
       │
  JSON response → rendered in UI:
    - Final answer  → marked.js markdown render
    - SQL query     → <pre> dark code block
    - DB result     → monospace pre-wrap block
    - Commentary    → plain pre-wrap text
    All three detail sections are collapsed accordions by default.
```

FastAPI serves `static/` as a mounted `StaticFiles` app; the `/api/*` routes are registered first so they take precedence.

Agent is initialized once at startup via the FastAPI `lifespan` context manager.

---

## 5. One-time Setup Flows

**`setup_db.py`** — creates `financial_db` in PostgreSQL and seeds 11 quarters of NovaTech Inc. (NVTK) data across the four tables.

**`ingest_docs.py`** — runs the ingestion pipeline described in §3 above. Must be re-run if new reports are added to `data/reports/`.
