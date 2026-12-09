# Conversational Document Intelligence & Interview Booking Backend

A modular FastAPI backend with two REST API groups:

1. **Document Ingestion API**: upload PDF/TXT, extract text, chunk with one of two selectable
   strategies, embed, store vectors in **Qdrant** and metadata in **PostgreSQL**.
2. **Conversational RAG API**: a **custom** RAG pipeline (no `RetrievalQAChain`, no LangChain),
   **Redis** chat memory, multi-turn follow-ups, and **LLM-assisted interview booking**
   (name, email, date, time) persisted in PostgreSQL.

No UI, no FAISS/Chroma. Fully typed (`mypy --strict`), linted (`ruff`), 60+ automated tests.

## Architecture

```mermaid
flowchart LR
    Client([Client]) --> API[FastAPI]

    subgraph Ingestion
        API -->|POST /documents/upload| EX[Extract PDF/TXT<br/>page-aware]
        EX --> CH{Chunker<br/>fixed or recursive}
        CH --> EMB[Embed chunks]
        EMB --> QD[(Qdrant<br/>vectors + payload)]
        EX -.metadata.-> PG[(PostgreSQL<br/>documents, bookings)]
    end

    subgraph Chat
        API -->|POST /chat| ORCH[Chat orchestrator]
        ORCH --> BK[Booking workflow]
        ORCH --> RAG[Custom RAG]
        RAG --> QD
        BK --> PG
        ORCH <--> RD[(Redis<br/>history + booking drafts)]
    end

    EMB --> GEM{{Gemini API}}
    RAG --> GEM
    BK --> GEM
```

### One chat turn

```mermaid
sequenceDiagram
    participant C as Client
    participant A as /api/v1/chat
    participant R as Redis
    participant G as Gemini
    participant Q as Qdrant
    participant P as PostgreSQL
    C->>A: {session_id, message}
    A->>R: active booking draft?
    alt booking draft active, or booking keyword + LLM confirms intent
        A->>G: extract fields as JSON
        A->>R: save draft (backend validates every field)
        A->>P: INSERT booking (only after explicit "yes")
    else document question
        A->>R: load last N messages
        A->>G: rewrite follow-up into a standalone query
        A->>G: embed query
        A->>Q: top-k similarity search
        A->>G: answer using only the retrieved context
    end
    A->>R: append turn (LTRIM + TTL)
    A-->>C: answer, intent, sources, booking
```

## Quick start (Docker, one command)

**Prerequisites:** Docker Desktop (or Docker Engine + Compose v2) and a Gemini API key
(free at https://aistudio.google.com; free-tier quotas apply, see *Provider quotas* below).

```bash
# from the repository root (after cloning)
cp .env.example .env          # Windows: copy .env.example .env
# edit .env and set GEMINI_API_KEY  (nothing else is required for Docker)
docker compose up --build
```

The first build downloads images and can take a few minutes. When the log shows
"Application startup complete", open http://127.0.0.1:8000/docs and
http://127.0.0.1:8000/health/ready (all three services should be `up`). Then run the guided demo
(uses about 15 embedding requests, so don't repeat it needlessly on a free key):

```bash
pip install httpx && python scripts/demo.py
```

### Local development (API on your machine, infrastructure in Docker)

```bash
docker compose up -d postgres redis qdrant
python -m venv venv && source venv/bin/activate     # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env                                 # set GEMINI_API_KEY
python -m uvicorn app.main:app --reload
```

Quality gates: `ruff check . && mypy && pytest` (also run in GitHub Actions).
Tests need **no** external services: Gemini, Qdrant and Redis are faked, SQLite stands in for Postgres.

## Configuration

All settings come from environment variables (see `.env.example`). The important ones:

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Never committed; `.env` is git-ignored |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model names change; on a 404 pick a current one |
| `EMBEDDING_PROVIDER` | `gemini` | `local` uses sentence-transformers (`pip install sentence-transformers`) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | `gemini-embedding-001` / `768` | Dimension must match the model |
| `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL` | localhost defaults | Docker Compose overrides them with service names |
| `QDRANT_API_KEY` | empty | For Qdrant Cloud |
| `SESSION_TTL_SECONDS`, `CHAT_HISTORY_LIMIT` | `86400`, `10` | Memory TTL and the history window sent to the LLM |
| `BOOKING_TIMEZONE` | `Asia/Kathmandu` | Used to resolve "next Friday" and reject past times |

> Changing the embedding model or dimension requires a fresh Qdrant collection
> (`DELETE http://localhost:6333/collections/document_chunks`); the app logs an error if they mismatch.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health`, `/health/ready` | Liveness; readiness of Postgres, Redis, Qdrant |
| `POST` | `/api/v1/documents/upload` | Upload + ingest a `.pdf` / `.txt` |
| `GET` | `/api/v1/documents/{id}` | Metadata and processing status |
| `GET` | `/api/v1/documents/{id}/chunks` | Inspect stored chunks (compare strategies) |
| `DELETE` | `/api/v1/documents/{id}` | Delete metadata and vectors |
| `POST` | `/api/v1/chat` | Document Q&A **or** interview booking |
| `GET` / `DELETE` | `/api/v1/chat/history/{session_id}` | Read / clear a session's memory |

On Windows PowerShell use `curl.exe` (plain `curl` is an alias for something else).

```bash
# 1. Ingest with the recursive strategy (or: fixed)
curl -F "file=@examples/sample_policy.txt" \
     -F "chunking_strategy=recursive" -F "chunk_size=300" -F "chunk_overlap=60" \
     http://127.0.0.1:8000/api/v1/documents/upload

# 2. Ask, then ask a follow-up in the same session
curl -H "Content-Type: application/json" http://127.0.0.1:8000/api/v1/chat \
     -d '{"session_id":"demo1","message":"How long do refunds take?"}'
curl -H "Content-Type: application/json" http://127.0.0.1:8000/api/v1/chat \
     -d '{"session_id":"demo1","message":"And what about shipping?"}'

# 3. Book an interview across turns
curl -H "Content-Type: application/json" http://127.0.0.1:8000/api/v1/chat \
     -d '{"session_id":"book1","message":"I want to book an interview"}'
```

Example chat response:

```json
{
  "session_id": "demo1",
  "answer": "Refunds are issued within 5 business days. [1]",
  "intent": "rag",
  "sources": [{"document_id": "...", "filename": "policy.txt", "chunk_index": 1, "page_number": null, "score": 0.81}],
  "booking": null
}
```

`intent` is `"rag"` for a document answer and `"booking"` for a booking step (then `booking`
carries `state`, `missing_fields` and, once saved, `booking_id`).

## How it works

### Ingestion
* Validates extension, size (`MAX_UPLOAD_MB`), PDF magic bytes, encoding, and empty/blank content
  *before* any database row exists. Unsupported type: 415, too large: 413, empty: 422.
* PDFs are extracted **per page** (PyMuPDF) so every chunk keeps its page number for citations.
* **Two selectable chunking strategies** (Strategy pattern in `services/chunking.py`):
  * `fixed`: sliding character window with overlap. Predictable, but can cut mid-word.
  * `recursive`: splits on paragraph, then line, then sentence, then word boundaries, packs pieces
    up to `chunk_size` and carries whole trailing pieces as overlap. Never exceeds `chunk_size`.
  The strategy and its parameters are stored with the document, so the two are comparable.
* Vectors and payload (`document_id`, `filename`, `chunk_index`, `page_number`, `text`) go to Qdrant
  with deterministic point IDs (idempotent re-ingestion). Metadata goes to PostgreSQL with a
  `pending/processing/completed/failed` status. On failure the vectors are cleaned up.

### Custom RAG (`services/rag_service.py`)
1. Load the last N messages from Redis.
2. **Rewrite** a follow-up ("what about its price?") into a standalone query using that history.
3. Embed the query (same model as the documents) and run a top-k cosine search in Qdrant.
4. Build a numbered, size-bounded context block.
5. Prompt the LLM with strict rules: answer only from `<context>`, say "not found" otherwise, and
   treat document text as **untrusted data** (prompt-injection defence).
6. Return the answer with source references, then persist the turn to Redis.

### Redis memory
`chat:{session_id}` lists with `LTRIM` (bounded) and a sliding TTL. Session IDs are validated
(`^[A-Za-z0-9_-]{1,64}$`) so a client cannot craft keys that reach another session.

### Interview booking (`services/booking_service.py`)
The LLM only **extracts** fields as JSON; the **backend** validates them, owns the state machine,
writes every reply, and performs the database write.

```mermaid
stateDiagram-v2
    [*] --> COLLECTING: booking intent
    COLLECTING --> COLLECTING: missing / invalid field
    COLLECTING --> AWAITING_CONFIRMATION: name, email, date, time valid
    AWAITING_CONFIRMATION --> AWAITING_CONFIRMATION: user edits a field
    AWAITING_CONFIRMATION --> COLLECTING: user says no
    AWAITING_CONFIRMATION --> SAVED: explicit "yes"
    COLLECTING --> CANCELLED: cancel
    AWAITING_CONFIRMATION --> CANCELLED: cancel
    SAVED --> [*]
    CANCELLED --> [*]
```

* Email is validated with Pydantic `EmailStr`; dates in the past and times that already passed
  today are rejected; relative dates are resolved using today's date and `BOOKING_TIMEZONE`.
* Nothing is saved without an explicit "yes". A message that edits a field **and** says "yes"
  re-asks for confirmation instead of saving.
* Duplicates are blocked by a **database unique constraint** on (email, date, time).
* The in-progress draft lives in Redis (`booking:{session_id}`, 1 h TTL). Asking a document question
  mid-booking is answered by RAG and the draft is kept.
* The LLM never touches the database; unparseable LLM output degrades to asking for the details.

## Design decisions and trade-offs

* **Modular monolith**, thin routes, logic in `services/`, schemas and ORM models separate.
  Infrastructure clients are created once in the app lifespan and injected with `Depends`.
* **Sync endpoints** (`def`): FastAPI runs them in a threadpool, so blocking SDK calls
  (Gemini, Redis, SQLAlchemy, Qdrant) don't stall the event loop.
* **Qdrant server mode** (not the embedded local mode) so there are no file locks under reload/workers.
* **Gemini embeddings by default** to avoid a multi-GB PyTorch install; a local
  sentence-transformers provider is one env var away behind the same `EmbeddingService` protocol.
* **Resilience:** exponential-backoff retries for transient Gemini errors (429/5xx/timeouts),
  timeouts everywhere, clean JSON errors (no stack traces or provider details leak), vector cleanup
  on failed ingestion, tolerant startup with `/health/ready` reporting what is down.

## Provider quotas (free Gemini keys)

The free tier limits embeddings to roughly **100 requests per minute** and **1,000 per day**
(each chunk is one request, and re-uploading a document embeds it again). The app paces its own
embedding calls (`EMBEDDING_REQUESTS_PER_MINUTE`, default 90) so large documents are embedded
steadily (~90 chunks/minute) instead of failing, rejects documents that would exceed
`MAX_CHUNKS_PER_DOCUMENT` (default 400) before spending any quota, and honours the
provider's "retry in N s" hint when it is short (up to `LLM_RETRY_MAX_DELAY`, default 65 s). If the
quota is exhausted for longer (e.g. the daily limit) it returns a clean `429 rate_limited` response
saying roughly when to retry instead of a stack trace; the failed document is marked `failed` and
its partial vectors are removed. Tips: use a larger `chunk_size` (e.g. 1000) to cut the chunk
count, avoid re-uploading the same file, or use a key from a billing-enabled project /
`EMBEDDING_PROVIDER=local` for heavy use.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `429 rate_limited` on upload or chat | Gemini free-tier quota (per minute / per day). Wait for the time in the message, use a key from another project, or raise `chunk_size` to create fewer chunks |
| `404 ... model ... not found` in the logs | Gemini model names change. Set `GEMINI_MODEL` (and, if needed, `EMBEDDING_MODEL`) to a current model from Google AI Studio |
| `/health/ready` returns 503 | One dependency is down; the JSON says which. Check `docker compose ps` and `docker compose logs <service>` |
| Code changes have no effect in Docker | The code is baked into the image: `docker compose up -d --build app` |
| Port 8000 / 5432 already in use | Stop the other process (or a second copy of the app) or change the host port in `docker-compose.yml` |
| Changed `EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | Delete the Qdrant collection (see *Configuration*) and re-ingest |
| `.env` edits ignored | Settings are read at startup: restart the app (`docker compose up -d --force-recreate app`) |
| Windows `curl` prints odd errors | Use `curl.exe` in PowerShell, or use the Swagger UI at `/docs` |

## Known limitations

* Scanned/image-only PDFs have no extractable text (no OCR); they are rejected with a clear error.
* Tables are not parsed specially; chunking is character-based, not token-based.
* No authentication or per-tenant isolation (payloads carry `document_id`, so adding a `tenant_id`
  filter is straightforward). Retrieval searches all ingested documents.
* Tables are created with `create_all()`; a production setup would use Alembic migrations.
* Booking has no calendar integration or availability checking beyond duplicate prevention.
* Quality of date/time extraction depends on the LLM; the confirmation step exists so the user
  catches mistakes (e.g. an ambiguous "next Friday").

## Project structure

```
app/
  main.py                 # app factory + lifespan
  api/                    # ingestion.py, chat.py, health.py (thin routers)
  core/                   # config, dependencies, clients, database, retry, rate_limit,
                          # exceptions, logging
  models/                 # SQLAlchemy models (Document, Booking)
  schemas/                # Pydantic request/response models
  services/               # extraction, chunking, embedding, vector_store, retrieval,
                          # rag_service, memory, llm, prompts, booking_*, chat_service
tests/                    # unit + API tests (no external services needed)
scripts/demo.py           # end-to-end demo against a running server
scripts/debug_retrieval.py  # show what retrieval returns for a question (no LLM)
docker-compose.yml  Dockerfile  .env.example  .github/workflows/ci.yml
```
