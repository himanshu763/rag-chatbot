# 🧠 RAG Chatbot — All-Python, One Repo

A production-ready Retrieval-Augmented Generation chatbot with a **Streamlit UI**.
Ingest web pages, PDFs, DOCX files, or raw text — then ask questions grounded in your data.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![LLM](https://img.shields.io/badge/LLM-Azure%20OpenAI-0078d4)

---

## Quick Start

```bash
# 1. Clone & install
git clone <this-repo>
cd rag_chatbot
pip install -r requirements.txt

# 2. Configure Azure OpenAI credentials
cp .env.example .env
# Edit .env and fill in:
#   AZURE_OPENAI_API_KEY
#   AZURE_OPENAI_ENDPOINT
#   AZURE_OPENAI_DEPLOYMENT
#   AZURE_OPENAI_API_VERSION

# 3. Ingest your data
python ingest.py

# 4. Run
streamlit run app.py
```

Open `http://localhost:8501` → add sources in sidebar → start chatting.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  STREAMLIT UI (app.py)                                      │
│  ┌──────────────────┐  ┌──────────────────────────────────┐ │
│  │  Sidebar          │  │  Chat Interface                  │ │
│  │  • Add URL        │  │  • Message history               │ │
│  │  • Upload file    │  │  • Streaming responses           │ │
│  │  • Paste text     │  │  • Confidence badges             │ │
│  │  • Source list     │  │  • Source citations              │ │
│  └────────┬─────────┘  └──────────┬───────────────────────┘ │
└───────────┼─────────────────────────┼───────────────────────┘
            │                         │
    ┌───────▼───────┐        ┌───────▼────────┐
    │  INGESTION     │        │  ORCHESTRATOR   │
    │  PIPELINE      │        │                 │
    │  • WebLoader   │        │  1. Intent      │
    │  • PDFLoader   │        │  2. Rewrite     │
    │  • DocxLoader  │        │  3. Retrieve    │
    │  • TextLoader  │        │  4. Confidence  │
    │  • Chunker     │        │  5. Context     │
    │  • Enricher    │        │  6. Generate    │
    │  • Embedder    │        │  7. Validate    │
    └───────┬───────┘        └──┬──────┬──────┘
            │                   │      │
    ┌───────▼───────────────────▼┐  ┌──▼──────────┐
    │  RETRIEVAL ENGINE          │  │  LLM CLIENT  │
    │  • Vector search (cosine)  │  │  • Claude    │
    │  • BM25 keyword search     │  │  • Streaming │
    │  • RRF fusion              │  └──────────────┘
    │  • Cross-encoder reranker  │
    └───────────┬────────────────┘
                │
    ┌───────────▼────────────────┐
    │  CHROMADB (vector store)   │
    │  embeddings + metadata     │
    └────────────────────────────┘
```

---

## Ingesting Data (CLI)

Drop your files and URLs into the `data/` folder, then run one command to embed and store everything in ChromaDB.

### 1. Add sources

```
data/
├── web_urls.txt       ← paste website URLs here (one per line)
├── report.pdf
├── knowledge_base.docx
├── products.csv
└── financials.xlsx
```

**Supported file types:** `.pdf` `.docx` `.doc` `.csv` `.txt` `.xlsx` `.xls`

Edit `data/web_urls.txt` and add URLs (lines starting with `#` are ignored):

```
https://docs.example.com/overview
https://blog.example.com/article-1
```

### 2. Run ingestion

```bash
# Ingest everything in data/ folder + all URLs in data/web_urls.txt
python ingest.py

# URLs only (skip local files)
python ingest.py --urls-only

# Files only (skip URLs)
python ingest.py --files-only

# Pass extra sources directly (stacks on top of data/ folder)
python ingest.py --url https://example.com/page --file ./other/doc.pdf
```

### Several brands (one knowledge base each)

Each brand gets its own ChromaDB collection, keyword index and chat sessions, so one
client's bot never answers from another client's pages.

```bash
# data/shyaway/web_urls.txt holds that brand's URLs (files can sit in the same folder)
python ingest.py --brand shyaway --data-dir data/shyaway

# chat with it
streamlit run app.py        # then open http://localhost:8501/?brand=shyaway
# or set BRAND=shyaway in .env
```

Without `--brand`, everything goes to the `default` brand, which keeps using the
original `rag_chunks` collection, so existing data still works.

### 3. Verify

```bash
# Check how many chunks are stored
python -c "from ingestion.pipeline import IngestionPipeline; p = IngestionPipeline(); print(p.total_chunks(), 'chunks in store'); [print(' •', s['title'], '-', s['chunks'], 'chunks') for s in p.list_sources()]"
```

Ingestion is **idempotent** — re-running the same source replaces its old chunks, no duplicates.

---

### Offline checks

```bash
python tests/test_fixes.py   # no API key or ChromaDB needed (uses in-memory fakes)
```

---

## Project Structure

```
rag_chatbot/
├── app.py                     ← Streamlit entry point (run this)
├── ingest.py                  ← CLI: ingest data/ folder + web_urls.txt into ChromaDB
├── config.py                  ← All settings in one place
├── orchestrator.py            ← Brain: intent → retrieve → confidence → generate
├── llm_client.py              ← Anthropic Claude wrapper with streaming
│
├── data/                      ← Drop files here (PDF, DOCX, CSV, XLSX, TXT)
│   └── web_urls.txt           ← Paste website URLs here for scraping
│
├── ingestion/
│   ├── loaders.py             ← Web, PDF, DOCX, text loaders
│   ├── chunker.py             ← Structure-aware chunking + parent-child
│   └── pipeline.py            ← Full ingest: load → chunk → enrich → embed → store
│
├── retrieval/
│   └── engine.py              ← Vector + BM25 + RRF fusion + cross-encoder
│
└── requirements.txt
```

**10 files. No framework bloat. Every line does something.**

---

## How It Works

### Ingestion (when you add a source)

1. **Load** — extract text respecting document structure (headings, tables, pages)
2. **Chunk** — split at sentence boundaries, never mid-sentence; ~400 tokens each
3. **Enrich** — add contextual summary metadata per chunk (improves retrieval)
4. **Embed** — generate vector embeddings with `all-MiniLM-L6-v2`
5. **Store** — save to ChromaDB with full metadata for filtered retrieval

### Chat (when you ask a question)

1. **Intent classify** — FACTUAL / COMPARISON / FOLLOW_UP / OUT_OF_SCOPE / GREETING
2. **Query rewrite** — resolve pronouns using conversation history
3. **Hybrid retrieve** — vector search + BM25 keyword search → RRF fusion → cross-encoder rerank
4. **Confidence score** — HIGH / MEDIUM / LOW / NONE based on the absolute cosine similarity between the question and the best chunks (thresholds in `.env`)
5. **Fallback decision** — NONE → skip LLM, return "I don't know" (saves cost, prevents hallucination)
6. **Context assemble** — dedupe, order, format chunks within token budget
7. **LLM generate** — stream Claude's response grounded in the context
8. **Display** — show response with confidence badge + expandable source citations

### Confidence Ladder (no dead ends)

| Level  | What happens |
|--------|-------------|
| 🟢 HIGH   | Confident answer with citations |
| 🟡 MEDIUM | Partial answer, notes what's missing |
| 🟠 LOW    | Cautious answer only if directly relevant info found |
| 🔴 NONE   | "I don't have info on that" — LLM skipped entirely |

---

## Key Design Decisions

| Decision | Why |
|----------|-----|
| **Hybrid retrieval** (vector + BM25) | Catches both semantic meaning AND exact terms (product names, error codes) |
| **Cross-encoder reranker** | Massive precision boost for ~20ms extra latency |
| **Parent-child chunks** | Small chunks for retrieval accuracy, expanded parent for LLM context |
| **Confidence gating** | Skips LLM when retrieval fails → no hallucination, lower cost |
| **Intent classification** | Routes different query types to the right strategy |
| **Query rewriting** | "How much does it cost?" → "What is the Enterprise plan pricing?" |
| **Streamlit** | All-Python, no JS build step, production-ready with one command |

---

## Production Upgrades

When ready to scale:

- **Redis** → replace in-memory session store for multi-instance deployment
- **PostgreSQL + pgvector** → replace ChromaDB for >1M chunks
- **Celery** → async ingestion queue for large batch imports
- **Elasticsearch** → replace in-memory BM25 for scale
- **Auth** → add Streamlit authenticator or deploy behind OAuth proxy
- **Monitoring** → export metrics to Prometheus/Grafana
- **Rate limiting** → per-user query limits to control LLM cost

---

## License

MIT
