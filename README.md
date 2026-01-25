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

## Quick Start ⚡

```bash
1. # Clone the repository
git clone <REPO_URL>
cd rag-helpcenter-chatbot

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env with your OPENAI_API_KEY and PINECONE_API_KEY

# 5. Ingest and index Help Center articles
python -m app.rag.ingest --urls \
  "https://help.typeform.com/hc/en-us/articles/23541138531732-Create-multi-language-forms"

# 6. Index to Pinecone
python -m app.rag.index all \
  --chunks data/processed/create_multi-language_forms_chunks.jsonl

# 7. Run the API
uvicorn app.main:app --reload
# The API will be available at: http://127.0.0.1:8000

# 8. Verify the service is running
curl http://127.0.0.1:8000/health
# Expected response: { "status": "ok" }

# 6. Test it
curl -X POST http://127.0.0.1:8000/cha \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I force my form to open in Spanish?"}'
# Expected response
# {
#   "answer": "To force Spanish in your Typeform form, add the `typeform-lang=es` parameter to the form URL...",
#   "sources": [
#     {
#       "index": 1,
#       "title": "Create multi-language forms",
#       "section_heading": "Force translations based on URL parameters",
#       "url": "https://help.typeform.com/..."
#     }
#   ]
# }
```



## High-level Architecture

![alt text](asset/rag_system_design_overview.png)

**Ingestion (offline)**: HTML → parsed JSON → chunks → embeddings → Pinecone

- Parse Help Center HTML content
- Normalize and chunk content
- Generate embeddings
- Store vectors in a vector database (Pinecone)

**Serving (online)**:  Question → embed → retrieve → prompt → LLM → answer + sources

- User sends a question
- Question is embedded
- Relevant chunks are retrieved
- Context is injected into a prompt
- LLM generates a grounded answer
- API returns answer + sources

> Key Decision: Offline indexing enables fast query responses without re-embedding on every request.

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

Videos are present in web pages. A known limitation is that embedded videos cannot be reliably converted to text without transcripts. To handle this, video URLs are stored as metadata and can be referenced in answers. In a production system, available video transcripts would be extracted and indexed alongside the article text.

### Chunking strategy

Choice: **Section-aware chunking with character-based size limits**

Why:

- Help center articles are naturally structured (headings = semantic boundaries)
- Preserving sections improves retrieval precision
- Character-based is simpler and sufficient for content that doesn't approach token limits

Alternative considered: **Token-based chunking** with `tiktoken`. It's more precise for LLM context limits but adds dependency.

**Implementation details**:

- Target size: ~1200 characters (~250-400 tokens)
- Overlap: 1 block (~10-20%) to preserve context across boundaries
- Edge case handling:
  - Merge tail chunks <300 chars to avoid low-value fragments
  - Hard-split oversized blocks as fallback
  - Stable chunk IDs for consistent re-indexing (`_stable_id()`)


**FAQ handling choice**:
FAQ entries are treated as natural retrieval units (“one question = one chunk”) because each FAQ question maps to a precise answer

This aim at balancing:
- Retrieval precision
- Embedding quality
- Prompt token limits

### Embeddings & Vector Store

**Embedding model**

`text-embedding-3-small` OpenAI text embeddings.   It was decided to use a small model since help center content is clean and factual, retrieval does not require extremely high-dimensional expensive embeddings. If retrieval quality falls short, upgrade to a larger embedding model or add reranking (cross-encoder) and measure improvements.

**Vector store: Pinecone**

Pinecone chosen as vector database to store chunk metadata alongside vectors.

Metadata stored per vector:
- `url`
- `title`
- `section_heading`
- `chunk_id`
- `text`


### Retrieval

Done with pure vector similarity (**cosine**).

It's considered sufficient because:
- Semantic search works well for "How to..." questions
- Small knowledge base (2 articles) doesn't need complex retrieval
- Recommended by OpenAI for their embeddings

Future improvements can be using **hybrid search**: vector + BM25 keyword search for exact matches (product names, parameter values).

**Improvements**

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

Prompt template can be found at `app/rag/prompts/answer.md`.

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
- 502 `llm_upstream_error` (upstream failures of OpenAI, Pinecone)

This is intentionally better than returning `"reason": "low_confidence"` in a 200 OK response. Clients can use status codes for retry logic.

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

A lightweight request logging middleware was added. It:
- generates/propagates` X-Request-ID`
- logs method/path/status/latency
- logs stack traces server-side only

This makes API enpoints easier to debug, traceable and it avoids duplicating logging logic in each endpoint.

## Deployment

### Local

```bash
# Install dependencies
pip install -r requirements.txt

# Run API
uvicorn app.api.main:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs.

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

**Example deployment to minikube**

```bash
# Create namespace
kubectl create namespace rag-chatbot

# Create secrets (do not commit real keys)
kubectl create secret generic rag-secrets \
  --from-literal=OPENAI_API_KEY='sk-...' \
  --from-literal=PINECONE_API_KEY='...' \
  -n rag-chatbot

# Deploy
helm install rag-chatbot ./helm/rag-helpcenter-chatbot \
  -f helm/rag-helpcenter-chatbot/values-dev.yaml \
  -n rag-chatbot

# Verify
kubectl get pods -n rag-chatbot
kubectl port-forward svc/rag-helpcenter-chatbot 8000:80 -n rag-chatbot
```

**Production considerations**:
- Secrets: Use external secret managers
- Image registry: Push to private registry (ECR, GCR, ACR)
- TLS/HTTPS: Configure Ingress with cert-manager
- Autoscaling: Enable HPA for traffic spikes
- Monitoring: Prometheus metrics + Grafana dashboards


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
It demonstrates how external traffic would be routed: `Internet → Ingress → Service → Pods`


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

- Multi-turn Q&A conversational history for follow-up.
  - Extend `/chat` to accept `history: List[Message]`
  - Enable follow-up questions ("What about French?")
- Evaluation set for answer quality and retrieval
- Improving retrieval: upgrade to a larger embedding model or add reranking (cross-encoder) and measure improvements
- Video transcript extraction

  - Extract transcripts from embedded videos
  - Index alongside article text

- Authentication / rate limiting
- Monitoring & observability implementation
  - Prometheus metrics (latency, error rates, retrieval scores)
  - Distributed tracing (OpenTelemetry)
  - Alerting on failures
- Improve testing (full coverage unit tests, integration tests)
- CI/CD automation, for example via GitHub Actions + ArgoCD
