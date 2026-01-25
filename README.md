# RAG Help Center Chatbot 🤖💬

A single-turn Q&A Retrieval-Augmented Generation (RAG) chatbot built on top of Typeform Help Center documentation.
The system retrieves relevant documentation snippets, grounds responses in source content, and exposes a clean API for conversational querying.

This project was designed to be:
- production-aware
- explainable
- deployable locally and on Kubernetes
- easy to extend

## Project Goals

The objective of this project is to demonstrate how to:
- ingest and structure unstructured documentation
- build a RAG pipeline from scratch (without heavy abstractions)
- expose a clean API for question answering
- ensure deployability locally and on Kubernetes
- document production trade-offs clearly

The emphasis is on architecture, correctness, and reasoning, not on UI complexity.

## High-level Architecture

![alt text](asset/rag_system_design_overview.png)

**Ingestion (offline)**

- Parse Help Center HTML content
- Normalize and chunk content
- Generate embeddings
- Store vectors in a vector database (Pinecone)

**Serving (online)**

- User sends a question
- Question is embedded
- Relevant chunks are retrieved
- Context is injected into a prompt
- LLM generates a grounded answer
- API returns answer + sources

**Repository Structure**

```text
rag-helpcenter-chatbot/
├── app/
│   ├── main.py                     # FastAPI app + endpoints
│   ├── core/
│   │   ├── config.py               # App configuration
│   │   ├── errors.py               # Centralized AppError
│   │   ├── logging.py              # Request logging middleware
│   │   └── utils.py                # URL normalization, slugify
│   └── rag/
│       ├── orchestrator.py         # RAG orchestration logic
│       ├── adapters/
│       │   ├── embeddings.py       # OpenAI embedding wrapper
│       │   └── pinecone_store.py
│       ├── chunking.py             # Boundary-aware chunking logic
│       ├── fetch.py                # HTML fetching + caching
│       ├── ingest.py               # End-to-end ingestion CLI
│       ├── index.py                # Embedding + Pinecone indexing
│       ├── orchestrator.py         # RAG orchestration (retrieve → generate)
│       ├── parse.py                # HTML → structured article parser
│       ├── query.py                # CLI for testing retrieval
│       ├── utils.py                # JSON helpers, citation
│       ├── prompts/
│       │   └── answer.md           # System prompt template
│       └── utils.py
├── asset/                          # Images for REAME.md
├── data/
│   ├── raw/                        # Raw scraped content (not committed)
│   └── processed/                  # Chunked JSONL files
├── ui/
│   └── streamlit_app.py            # Optional web UI
├── helm/                           # Kubernetes Helm chart
│   └── rag-helpcenter-chatbot/
│       ├── Chart.yaml
│       ├── values.yaml             # Base config
│       ├── values-dev.yaml         # Dev overrides
│       ├── values-prod.yaml        # Prod overrides
│       └── templates/
│           ├── deployment.yaml
│           ├── service.yaml
│           ├── ingress.yaml
│           └── secret.yaml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Data Ingestion and Chunking

![alt text](asset/ingestion_indexing.png)

### Parsing

Help Center articles are parsed directly from HTML and converted into structured JSON objects with:
- `title`
- `section_heading` (H2/H3)
- `text` (including list/steps)
- `url` and normalized metadata

It was decided to extract structured content because help center articles are naturally structured. Preserving structure improves chunk quality and retrieval precision. Using a headless browser would add unnecessary complexity for little benefit.

Videos are present in web pages. A known limitation is that embedded videos cannot be reliably converted to text without transcripts. To handle this, video URLs are stored as metadata and can be referenced in Vanswers. In a production system, available video transcripts would be extracted and indexed alongside the article text.

### Chunking strategy

- Primarly done by **section heading**. Sections are the primary semantic unit
- Long sections are split on sentence boundaries, never mid-sentence

This is done because naive fixed windows can split in the middle of a sentence (bad retrieval + confusing context).

**Specific improvements implemented**:

- Chunk boundaries respect paragraphs/lists
- Small overlap to avoid boundary losses (10/20%)
- Stable chunk IDs to make re-indexing deterministic

**FAQ handling choice**:
FAQ entries are treated as natural retrieval units (“one question = one chunk”) because each FAQ question maps to a precise answer

This aim at balancing:
- Retrieval precision
- Embedding quality
- Prompt token limits

### Embeddings & Vector Store

**Embedding model**

`text-embedding-3-small` OpenAI text embeddings.  Link to [OpenAI](https://platform.openai.com/docs/guides/embeddings). It was decided to use a small model since help center content is clean and factual, retrieval does not require extremely high-dimensional expensive embeddings. If retrieval quality falls short, upgrade to a larger embedding model or add reranking (cross-encoder) and measure improvements.

**Vector store: Pinecone**

Pinecone chosen as vector database to store chunk metadata alongside vectors.

Metadata stored per vector:
- `url`
- `title`
- `section_heading`
- `chunk_id`
- `text`

**Cosine similarity** was chosen as similarity metric for retrieval as it's suggested to be the appropriate one with the embedding model.

### Retrieval improvements

A common failure mode in RAG systems is the model answering confidently even when the knowledge base doesn’t contain the answer.

To reduce hallucinations, two small but high-impact guards were added:

1. **Filter out low-value sections**

   Exclude “Related articles” sections from retrieval context. These entries are navigation noise and often distract the LLM without helping answer the question.

2. **Similarity threshold**

    If the best retrieved score is below a configured threshold, return “not found” instead of generating.


## RAG Orchestration

All RAG logic lives in `orchestrator.py`:

- retrieval
- filtering
- thresholding
- prompt construction
- LLM invocation
- error handling

**Prompting**

The decision was to instruct the model to answer **only** using the provided context, and return sources. The citations are normalized and returned alongside answers.

The prompt includes, for each chunk:
- title
- section heading
- URL
- content

## API Design

### Endpoints

**health check**

```http
GET /health
```

```JSON
{ "status": "ok" }
```

**Chat endpoint**

```http
POST /chat
```

```JSON
{
"question": "How do I force Spanish using URL parameters?"
}
```

**Successfull response**

```JSON
{
  "answer": "...",
  "sources": [...],
  "reason": "ok"
}
```

**Error response**

```JSON
{
  "error": {
    "code": "low_confidence",
    "message": "I couldn't find this in the provided help center content."
  }
}
```

### Validation and Error Handling

Pydantic models validate request schema (question) and enforce constraints (min length, max length).

`AppError` raise domain exceptions with clear codes and correct HTTP status codes
- 404 `not_found` (no matches / low confidence)
- 503 `vector_store_unavailable`
- 502 `llm_upstream_error`

This is intentionally better than returning "reason": "low_confidence" in a 200 OK response: clients can handle errors correctly via status codes

## Error Handling and Logging

### Error strategy
- Domain errors are raised as `AppError`
- Infrastructure failures are wrapped and surfaced cleanly
- API never leaks stack traces to clients

### Logging

Logging is focused on:
- retrieval success/failure
- LLM failures
- vector store errors

A lightweight request logging middleware was added. It;
- generates/propagates` X-Request-ID`
- logs method/path/status/latency
- logs stack traces server-side only

This makes API enpoints easier to debug, traceable and it avoids duplicating logging logic in each endpoint.

## Deployment

### Local

- run API directly with Uvicorn
- run optional Streamlit UI

### Docker

**Build**

```bash
docker build -t rag-helpcenter-chatbot .
```

**Run**

```bash
docker run -p 8000:8000 --env-file .env rag-helpcenter-chatbot
```

When running via Docker, Uvicorn is started automatically.
There is no need to run `uvicorn` manually.

### Kubernetes - Helm Chart

A minimal Helm chart is provided under `helm/rag-helpcenter-chatbot/`.

**Why Helm**

- Parameterized configuration
- Environment-specific values
- Repeatable deployments
- GitOps-friendly (e.g. ArgoCD)

**Validate templates (no cluster required)**

```bash
helm lint ./helm/rag-helpcenter-chatbot
helm template rag ./helm/rag-helpcenter-chatbot > /tmp/rag-rendered.yaml
```

**Values files**

- `values-dev.yaml`: single replica, reduced resources
- `values-prod.yam`l: multiple replicas, ingress enabled

**Secrets**

Secrets are intentionally empty by default. In production they would be injected via:

- `helm --set`
- Kubernetes Secrets
- Vault / AWS Secrets Manager
- ExternalSecrets + ArgoCD

**Ingress (Optional)**

An Ingress template is provided but disabled by default.
It demonstrates how external traffic would be routed:
```code
Internet → Ingress → Service → Pods
```

## Optional Streamlit UI

A minimal Streamlit UI is included to interact with the API.

**Run**

```bash
streamlit run ui/streamlit_app.py
```

By default it connects to `http://localhost:8000`.
This can be overridden with `API_BASE_URL`.

The UI:
- displays chat history
- renders sources
- surfaces API errors cleanly

## Future Improvements

- Multi-turn Q&A conversational history for follow-ups
- Evaluation set for answer quality and retrieval
- Improving retrieval: upgrade to a larger embedding model or add reranking (cross-encoder) and measure improvements
- Streaming responses
- Authentication / rate limiting
- Observability (Prometheus, OpenTelemetry)
- CI/CD automation, for example via GitHub Actions + ArgoCD
