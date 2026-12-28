# Local hybrid RAG assistant

The backend indexes uploaded documents in local PostgreSQL with pgvector. An
outer LangGraph workflow runs a LangChain agent with document search, current
weather, and current time tools. Document search combines pgvector cosine
similarity with BM25 using reciprocal-rank fusion, then reranks the candidates
with a local cross-encoder. Answers include source filenames and PDF page
numbers (zero-based).

## Docker

The Compose setup builds the backend, frontend, and weather MCP server, and
starts Redis. It does not provision PostgreSQL/pgvector or Ollama. The backend
creates tables and writes to your existing database. Chat uses the configured Grok API.

On Docker Desktop, use `host.docker.internal` instead of `localhost` in the
database URL. PostgreSQL, and Ollama when used by the demo or evaluation, must
accept connections from the Docker network; configure their listening interfaces
and firewall rules accordingly.
Restrict access to trusted clients. On Linux, configure an equivalent reachable
host address. The database must already exist and permit schema creation as
described below.

From the repository root in PowerShell, set the database URL in your environment
and start the services:

```powershell
# Example format: postgresql+asyncpg://USER:PASSWORD@host.docker.internal:5432/rag
$env:DATABASE_URL = Read-Host "Database URL"
# Set GROK_CHAT_MODEL, GROK_BASE_URL, and GROK_CHAT_API_KEY in the environment.
docker compose up --build -d
docker compose logs -f backend
```

URL-encode special characters in credentials. Do not commit credentials.
Set `GROK_CHAT_MODEL`, `GROK_BASE_URL`, and `GROK_CHAT_API_KEY` in the
environment before starting Compose. Keep the API key private. Ollama remains
available for the standalone demo and evaluation. Other model and Redis options can be set using
the names in `backend/.env.example`; Compose does not read that file
automatically. Langfuse Lite tracing is disabled in this container setup.

Open `http://127.0.0.1:8080`. Nginx serves the frontend and proxies `/api/`
to the backend, including streaming responses. The backend is not published
directly. The app has no authentication; this setup binds the frontend to
localhost and is not a production security boundary.

Compose connects the backend to the separate `weather-mcp` service at
`http://weather-mcp:8001/mcp`. The weather port is not published to the host;
the service has no authentication and is intended for a trusted Docker network.
The backend does not depend on the weather service starting successfully.

New uploaded originals and downloaded Hugging Face models use Docker named
volumes. Existing host-side originals remain where they are; database paths to
them are host-specific and are not migrated. `docker compose down` stops the
services without deleting the volumes. Avoid `docker compose down -v` unless
you intend to delete those volumes.

## Setup

### Optional PostgreSQL container on Windows

If PostgreSQL is not installed locally, install and start Docker Desktop first.
The separate Compose file starts PostgreSQL 19 with pgvector and stores its
data in a version-specific named volume. It does not replace an existing
PostgreSQL server; port 5432 must be free.

If you previously used the PostgreSQL 16 container, its `postgres_data` volume
is preserved but is not migrated or used by PostgreSQL 19. Back up and migrate
any data you need before switching; PostgreSQL major versions cannot use each
other's data files directly.

From the repository root in PowerShell:

```powershell
$password = Read-Host "New PostgreSQL password" -AsSecureString
$env:POSTGRES_PASSWORD = [System.Net.NetworkCredential]::new("", $password).Password
docker compose -f docker-compose.postgres.yml up -d --wait
```

Set `DATABASE_URL` in `backend/.env` to
`postgresql+asyncpg://postgres:YOUR_PASSWORD@localhost:5432/rag`, using the
same password and URL-encoding special characters. Start the backend from the
`backend` directory as described below. The password only initializes a new
volume; changing it later does not change an existing database password.
Do not commit passwords or remove the volume unless you intend to delete its
database.

For the containerized backend instead, start PostgreSQL first using the command
above. Then use both Compose files and set `DATABASE_URL` to
`postgresql+asyncpg://postgres:YOUR_PASSWORD@postgres:5432/rag` before starting
the application:

```powershell
$env:DATABASE_URL = Read-Host "Container database URL"
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up --build -d
```

Use Python 3.12, a local PostgreSQL server with
[pgvector installed](https://github.com/pgvector/pgvector#installation), and
[Ollama](https://ollama.com/download). Create a PostgreSQL database named `rag`
and give the configured database user permission to create the `vector`
extension and tables. Alternatively, an administrator can create the extension
first. On each startup, including Uvicorn reloads, the application creates
missing `rag_collection`, `rag_document`, `rag_chunk_v2`, and LangGraph
checkpoint tables without replacing existing tables or their data. Document
extraction metadata is stored in `rag_document`. The PostgreSQL database itself
must already exist. This schema requires a fresh database; older schemas are not
migrated or deleted automatically. Database
failures prevent startup. If pgvector is unavailable, install it on the server.
If the application user cannot enable it, an administrator must run
`CREATE EXTENSION vector` in the database.

From `backend`, create a virtual environment, install dependencies, configure
the database URL, and start the API:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set DATABASE_URL and the three GROK_* settings.
ollama pull qwen3:4b
.\.venv\Scripts\python -m uvicorn app.main:app --reload
```

PostgreSQL must be running, and chat requires the configured Grok API.
Ollama is used by the standalone demo and evaluation. The first upload downloads the embedding
model and the first search downloads the reranker from Hugging Face. Defaults:
[`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
a small English model producing 384-dimensional vectors;
[`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
for reranking. Chat uses the configured Grok model; the standalone demo and
evaluation use the configured Ollama model.

To inspect retrieval and a generated answer, first index documents using
`python -m app.rag.vector_store`, then run from `backend`:

```powershell
python -m app.rag.retriever_demo "What is this document about?"
python -m app.rag.retriever_demo "What skills are mentioned?"
```

The standalone demo uses vector search only and prints the text, metadata,
query plan, and answer. PostgreSQL chooses whether to use the HNSW
index; check the printed query plan.
Outside Compose, the weather tools call a local FastMCP server over HTTP at
`http://127.0.0.1:8001/mcp` by default. Start the server separately before making
weather requests. `WEATHER_MCP_URL` selects another endpoint; Compose sets its
own service address. Document search and time remain local LangChain tools. Weather
requests send city names or coordinates to Open-Meteo.
Document extraction runs locally using `pdfplumber`, `docx2txt`, `xlrd`,
Python's text/CSV support, and Unstructured's local format-specific partitioners.
Text and CSV files must use UTF-8 encoding.
It does not require the sunset `langchain-community` package.
Recursive folder loading uses LangChain's `BaseLoader` interface and local
file traversal; LangChain's `DirectoryLoader` is in the sunset community package.

For a standalone extraction preview, run `py .\app\rag\loaders.py` from
`backend`. It discovers the nearest `.env` above the script, including the
backend `.env`; existing environment variables take precedence. `DOCUMENTS_DIR`
relative paths are resolved from `backend`, and the directory used is reported.
The output JSON is written in the current directory; an existing
`loaded_documents.json` is preserved by writing a uniquely named file instead.
The output contains extracted document text. No output file is created when
there is no extractable text.

To preview loading and splitting together, run `python -m app.rag.chunking`
from `backend`. It loads `DOCUMENTS_DIR`, then prints document metadata and
the full text and metadata of each chunk without writing an output file. The
preview adds the file path, file name, and chunk count per file; it does not
change the metadata used by ingestion. To
inspect a specific file or directory, pass its path as an argument, for example
`python -m app.rag.chunking data/documents`. This output can contain sensitive
document contents. The configured embedding model's tokenizer must be cached
or downloadable on first use.

For each document-search tool call, retrieval takes up to 20 pgvector cosine
neighbors and up to 20 BM25 keyword matches. Reciprocal-rank fusion combines
them (rank constant 60), keeps at most 20 candidates, and the cross-encoder
scores each question/chunk pair. The highest-scoring 4 chunks, or fewer if
fewer are available, are passed to generation with source metadata. Multiple
tool calls can each contribute up to 4 chunks. There is no relevance-score
cutoff. These retrieval limits are fixed in the code and independent of model
sampling; `top_p` is not a retrieval setting.

Set `RERANKER_MODEL` to another compatible Hugging Face cross-encoder if
needed. The model must be cached locally or downloadable on first use; a
download or inference failure fails the search instead of silently skipping
reranking. Chat generation uses the configured Grok model.

The chunk configuration uses 200 tokenizer tokens with 40 tokens of overlap;
MiniLM accepts 256 tokens including special tokens. Uploads with oversized
chunks are rejected before indexing rather than silently truncated. Reduce
`chunk_size` in `backend/app/rag/chunking.py` if needed, ensure
`chunk_overlap` is smaller, and re-upload the document. BM25 reads and scores
all chunks in the collection per search. An HNSW index is created for pgvector;
PostgreSQL decides whether to use it.

## Weather, caching, and LLM observability

The FastMCP server exposes city-based current weather and daily forecasts, plus
an hourly coordinate-based `get_forecast` tool. Weather GET requests retry
transient failures up to three times. The local time tool accepts an optional
IANA timezone such as `Asia/Kolkata`. Run the MCP server with
`.\.venv\Scripts\python -m app.weather_mcp` from `backend`; HTTP MCP clients
can connect to `http://127.0.0.1:8001/mcp`.

Redis is optional. With Docker installed, start the local, non-persistent Redis
8 instance using `docker compose up -d redis` from the repository root. It
binds only to `127.0.0.1:6379`; check for existing services before starting it.
Set `LLM_CACHE_ENABLED=true` and optionally `LLM_CACHE_TTL_SECONDS` in the
backend `.env` to enable LangChain's exact Redis LLM cache. Cached prompts and
responses may contain sensitive text. This cache is shared by clients of the
configured Redis instance and is not an authorization boundary.
**LangChain does not cache streamed calls:** the chat agent and streamed
answer generation therefore do not use this cache. It applies to supported
non-streaming model calls. The default expiry is 300 seconds.

Set `CHAT_RATE_LIMIT_PER_MINUTE` to a positive number to enable a Redis-backed,
per-peer limit on both chat endpoints. The default `0` disables it. Redis
failures reject requests with HTTP 503; exceeding the limit returns HTTP 429.
The limit uses the direct peer address, not `X-Forwarded-For`; behind a proxy,
clients may share a limit. It is not a substitute for authentication.

For local traces, start Langfuse Lite in a separate terminal, for example:

```powershell
$env:DO_NOT_TRACK="1"
uvx langfuse-lite serve
```

Set `LANGFUSE_ENABLED=true` in the backend `.env`, then restart the backend.
The integration only accepts a loopback HTTP endpoint and records prompts,
retrieved content, tool results and responses. Lite stores traces locally in
`.langfuse`; it has no authentication or access control and is for development,
not production. Protect its port and files, especially on shared machines.
Traces include available usage and latency data; token usage and cost depend
on the model and configured pricing. Ollama does not provide an automatic
monetary cost here. Langfuse Lite does not provide the full Langfuse dashboard.

To evaluate existing answers, install `backend/requirements-eval.txt` in the
backend environment. Create a JSONL file with one object per line containing
`user_input`, `response`, `reference`, and `retrieved_contexts` (a nonempty
array of strings). Use real, reviewed references and the actual retrieved
contexts. From `backend`, run:

```powershell
.\.venv\Scripts\python -m app.evaluate path\to\evaluation.jsonl
```

The command reports mean Ragas faithfulness and context recall using the
configured local Ollama model as judge. It does not generate answers or
references. A model capable of following the evaluation prompts is required;
judge errors fail the run. The dataset may contain sensitive content.

## API

API documentation is available at `http://localhost:8000/docs`.

## Workflow visualisations

When the backend imports its compiled graphs, it overwrites Mermaid (`.mmd`)
and PNG diagrams in `backend/visualisations`. `ingestion` and `chat` show the
actual compiled LangGraph nodes; `overview` is a manually maintained view of
both flows, connected through stored documents. Uploads and chat are separate
requests, not one executable graph. The agent's tool loop and retrieval steps
are inside the `rag_agent` node in the compiled chat graph.

![Ingestion and question-answering overview](backend/visualisations/overview.png)

[Ingestion graph](backend/visualisations/ingestion.png) |
[Chat graph](backend/visualisations/chat.png) |
[Mermaid source for the overview](backend/visualisations/overview.mmd)

PNG rendering requires the local [Graphviz](https://graphviz.org/download/)
`dot` executable on `PATH`; Mermaid files do not. Rendering runs locally and
does not send graph details to a remote service. Failures are logged without
preventing the API from starting; a previously rendered PNG may then be stale.
Restart the backend after graph changes to regenerate the diagrams.

## Frontend

From `frontend`, install dependencies and start the development server:

```powershell
npm install
npm run dev
```

The frontend expects the backend at `http://127.0.0.1:8000`; Vite proxies `/api`
requests to it. Build the production assets with `npm run build`, or run the
frontend checks with `npm test`. The source list is held in browser memory for
the current session because the API does not expose a document-list endpoint.

```powershell
curl.exe -F "file=@example.pdf" http://localhost:8000/documents
curl.exe -H "Content-Type: application/json" -d '{"question":"What does the document say?"}' http://localhost:8000/chat
```

`POST /documents` accepts one file, up to 10 MiB: PDF, TXT, Markdown, CSV,
PPTX, XLSX, XLS, or DOCX. It returns the document UUID, filename, and number
of indexed chunks. It does not expose the server's stored-file path.
For safe retries, send the same `Idempotency-Key` header (1–200 visible ASCII
characters) with the same filename and bytes. A successful retry returns the
original document ID and chunk count; reusing the key for different input
returns HTTP 409. Keys are scoped to the collection and retained with the
document. Omit the header or use a new key for an intentional duplicate.
The frontend retries a network failure once with the same key and offers a
retry button while the page remains open.
`POST /chat` accepts a question and returns an answer and a list of sources.
Sources include a document ID so uploads with the same filename remain
distinguishable.
Conversation and general-knowledge questions can receive a direct model response
without tools or sources. Document and current-weather questions require the
appropriate tool in the agent prompt. If the weather service is unavailable, the
response says so and the agent can still use other tools in the same request.
Direct model responses are not grounded in retrieved documents.

`POST /indexes` creates the existing HNSW search index, and `DELETE /indexes`
removes it without deleting documents. Both operations are unauthenticated;
restrict API access to trusted clients. Removing the index can slow searches,
and startup recreates it. Index builds and removals run concurrently with normal
database access. A later create or startup repairs an invalid index left by a
failed build; startup may block writes while rebuilding it.

Both chat endpoints accept an optional `thread_id` (a random UUID v4). Reuse it
for follow-ups and send only the new question:

```powershell
$thread = [guid]::NewGuid().ToString()
$url = "http://localhost:8000/chat"
Invoke-RestMethod $url -Method Post -ContentType "application/json" -Body (@{
    thread_id = $thread; question = "What does the refund policy say?"
} | ConvertTo-Json)
Invoke-RestMethod $url -Method Post -ContentType "application/json" -Body (@{
    thread_id = $thread; question = "Does it apply in Europe?"
} | ConvertTo-Json)
```

The backend uses the last three completed turns by default: up to three
questions and their three answers, plus the new question. `HISTORY_LIMIT`
sets the number of completed turns, not individual messages.
Omit `thread_id` for a stateless request. The browser uses one thread per open
workspace; reloading the page starts a new chat. LangGraph creates its
checkpoint tables in the configured PostgreSQL database at startup. On
Windows, use the `--reload` command above so Uvicorn uses a selector event
loop for async Psycopg. The
turn limit is not a database retention policy: older checkpoints can
still contain chat and tool data. Keep thread IDs private; the local API does
not authenticate chat owners.
Requests sharing a thread ID are serialized across backend processes. Each active
threaded request uses one dedicated checkpoint connection until its answer
finishes. Its lock and checkpoints share that connection, so losing it prevents
further checkpoint writes. Each backend process permits up to 15 concurrent
checkpoint connections.

`GET /health` checks that the API is running, not that the Grok API is available.
The weather tool sends the requested city to
[Open-Meteo](https://open-meteo.com/en/terms) and requires internet access.
Check its usage terms before commercial use. The time tool uses the server's
local timezone.

`POST /chat/stream` accepts the same JSON as `/chat` and returns Server-Sent
Events (`text/event-stream`). Each event's JSON includes a `type`:
`tool_start` and `tool_end` include the tool name, `sources` includes the
source list, `token` contains answer text, `reasoning` contains model thinking
text and its `stage` (`agent` or `answer`), and `done` marks completion. Errors
produce an `error` event instead of `done`; once streaming starts the HTTP
status remains 200. Client disconnects cancel the workflow.

```powershell
curl.exe -N -H "Content-Type: application/json" -d '{"question":"What time is it?"}' http://localhost:8000/chat/stream
```

The agent selects the tools needed for each question rather than always
searching documents and checking the time. A separate model call then streams
the final answer, which adds latency compared with one model call. Reasoning
events depend on the configured model. Reasoning can contain sensitive document
content or unverified statements. Only enable access for trusted users.

Uploaded originals are retained under generated UUID filenames in
`backend/data/documents` by default; `DOCUMENTS_DIR` overrides this location.
The files contain the original, potentially sensitive content and require
appropriate filesystem access controls and backups. PostgreSQL stores document
names, extensions, internal paths, byte sizes, PDF page counts, extractor
metadata, and chunks linked to their document by foreign keys. Page counts for
other formats are unknown (`NULL`). Repeated uploads without the same
idempotency key create new documents and chunks. After a storage error, the
application waits for the database transaction to finish and removes the
original only if it can confirm there is no document row. Cancellation, an
unavailable database, or failed partial-file cleanup can still leave an
unreferenced original; investigate before manually removing any such file.

Uploads run an ingestion LangGraph subgraph: load, split, embed, and store.
The folder record identifies the local original-file storage directory, not a
user-selected logical folder. Each new document stores the element-wise
arithmetic mean of its chunk embeddings (not normalized); retrieval continues
to rank chunk embeddings. Document metadata records the extractor, file details,
embedding model and SHA-256 file hash. Each chunk stores its index, text type,
SHA-256 text hash, vector and JSONB source metadata, including document and
chunk IDs. New chunk IDs are deterministic within their document and index.
Loader-provided metadata is preserved. Hashes identify content but do not
deduplicate uploads. Deleting a document row cascades to its metadata
and chunks, but does not delete the original file.

Startup performs an additive PostgreSQL schema upgrade and changes existing
document foreign keys to cascade; it requires permission to alter these tables.
Existing rows and vectors remain searchable. Newly added fields on old records
are `NULL` until documents are re-uploaded; the upgrade does not fabricate
missing embeddings or provenance. Back up the database before upgrading.

Existing Chroma data and the legacy PostgreSQL `rag_chunk` table remain
untouched but are not queried or migrated. Re-upload original documents to
index them in the new tables; confirm retrieval before removing any old data.
Collection metadata prevents mixing embedding models; choose a new
`COLLECTION_NAME` and re-upload when changing models. The database schema
requires 384-dimensional embeddings.

The design follows [LangChain's document and retrieval guidance](https://docs.langchain.com/oss/python/langchain/knowledge-base)
and [LangGraph's graph workflow model](https://docs.langchain.com/oss/python/langgraph/overview).
Salesforce's [Enterprise Deep Research](https://github.com/SalesforceAIResearch/enterprise-deep-research)
is a research-agent architecture, not a source for this database schema.

Run tests with `python -m pytest -q tests` from `backend`. To include the
PostgreSQL round-trip test, set `TEST_DATABASE_URL` to a disposable local test
database with pgvector available. The test creates a uniquely named collection
and removes its own rows afterward.

## Logs

Application logs are written as JSON lines to the console and
`backend/logs/app.log`. The file rotates at 5 MiB and retains three older files;
older entries are overwritten. This local rotation is intended for a single
server process. Each HTTP response includes an `X-Request-ID` matching its
request, ingestion, retrieval, tool, and streaming log entries. Logs include
status, timings, counts, and error types, but not request contents, document
text, prompts, filenames, credentials, or exception messages. HTTP client and
server access logs are suppressed in favor of these request summaries.

This local prototype has no authentication or tenant isolation. Do not expose it
to untrusted users or index sensitive documents without additional safeguards.