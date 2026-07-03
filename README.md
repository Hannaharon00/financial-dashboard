# NovaTech Financial Intelligence

Hybrid financial Q&A tool for NovaTech Inc. (NVTK). Ask natural-language questions; the system combines exact SQL data from PostgreSQL with semantic search over management commentary, then synthesizes a financial analysis.

---

## Prerequisites

- Python 3.10+
- PostgreSQL (running locally, accessible without a password — see `DATABASE_URL` below)
- A [HuggingFace](https://huggingface.co) account with an API key (for LLM + embeddings)
- A [Pinecone](https://pinecone.io) account with an API key

---

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Configure environment**
```bash
cp .env.example .env
# Edit .env and fill in:
#   LLM_API_KEY       — HuggingFace API key
#   PINECONE_API_KEY  — Pinecone API key
#   DATABASE_URL      — PostgreSQL connection string (default works for local installs)
```

**3. Create and seed the database**
```bash
python setup_db.py
```
Creates `financial_db` and loads 11 quarters of NovaTech data (2022–2024).

**4. Ingest documents into Pinecone**
```bash
python ingest_docs.py
```
Chunks and embeds all `.txt`/`.pdf` files in `data/reports/` into the `financial-docs` Pinecone index. Re-run if you add new reports.

---

## Running

### Web UI
```bash
uvicorn app:app --port 8000
```
Open **http://localhost:8000** in your browser.

### CLI (interactive REPL)
```bash
python main.py
```

### CLI (single question)
```bash
python main.py "What was Q3 2024 revenue and what drove growth?"
python main.py --verbose "Compare 2023 vs 2024 net income"   # shows LangChain debug output
```

---

## Key Features

- **Parallel retrieval** — SQL query and Pinecone vector search run simultaneously via `asyncio.gather`, minimising latency.
- **Hybrid answers** — exact numbers from PostgreSQL grounded in qualitative narrative from executive memos and annual reports.
- **Web UI** — question input, example chips, animated loading steps, markdown-rendered answer, and collapsible accordions for SQL, DB results, and commentary.
- **Modern LangChain** — uses `create_sql_query_chain` + `QuerySQLDataBaseTool` (the official replacement for the removed `SQLDatabaseChain`).

---

## Project Structure

```
├── app.py              # FastAPI web server
├── main.py             # CLI entry point
├── setup_db.py         # Database creation and seeding
├── ingest_docs.py      # Pinecone ingestion pipeline
├── src/
│   ├── agent.py        # FinancialAgent — orchestrates SQL + vector + synthesis
│   ├── sql_chain.py    # LangChain SQL generation and execution
│   ├── vector_store.py # Pinecone embeddings and semantic search
│   └── config.py       # Environment variable loading and validation
├── static/
│   └── index.html      # Single-page web UI
├── data/
│   ├── reports/        # Source documents for Pinecone ingestion
│   └── schema.sql      # Database schema reference
└── docs/
    └── flows.md        # Implementation details and flow diagrams
```

### Verbose mode

Pass `--verbose` to see LangChain debug output including the raw SQL generated:

```bash
python main.py --verbose "Compare 2023 vs 2024 revenue"
```
