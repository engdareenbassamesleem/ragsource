# RAGSource

**Ask a question about a PDF and inspect the passages behind the answer.**

RAGSource is a Python and FastAPI service that indexes text by document and page. It retrieves passages by semantic similarity and passes qualifying evidence to an answer generator.

[API examples](#api) · [Local setup](#run-locally) · [Retrieval logic](src/ragsource/service.py) · [Tests](tests/test_service.py)

## What happens when evidence is missing?

The [service tests](tests/test_service.py) use a small synthetic index, a deterministic embedder and a recording generator. They exercise two decisions without a network call.

| Question | Expected response |
| --- | --- |
| `Python?` | The first source is `guide.pdf`, page 4. Its passage enters the model context as `[S1]`. |
| `unrelated question` | No passage clears the threshold. The answer reports insufficient evidence and returns an empty source list. |

`grounded: true` means the retriever found qualifying context. Readers still need to compare each generated claim with the cited text.

After installing the development dependencies, run `python -m pytest -q tests/test_service.py`. To compare this approach with lexical FAQ search, see [SourceDesk](https://github.com/engdareenbassamesleem/AI-Chatbot-WebApp).

## Features

- PDF upload and page-aware text extraction
- Overlapping, sentence-aware text chunking
- Semantic search using FastEmbed and a compact BGE embedding model
- Cosine-similarity retrieval with a configurable confidence threshold
- Gemini generation when an API key is configured
- Safe extractive fallback without an external LLM
- Source objects containing filename, page, score, and excerpt
- Duplicate-safe document IDs based on content hashes
- Persistent local JSON vector index with atomic writes
- FastAPI endpoints and automatic OpenAPI documentation
- Dependency injection for isolated tests
- Docker and Docker Compose support

## Architecture

```mermaid
flowchart TD
    A[PDF upload] --> B[Page extraction]
    B --> C[Text chunking]
    C --> D[Embeddings]
    D --> E[(Vector index)]
    Q[Question] --> F[Query embedding]
    F --> G[Semantic retrieval]
    E --> G
    G --> H[Grounded context]
    H --> I[Gemini or extractive fallback]
    I --> J[Answer and page citations]
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health and indexed chunk count |
| `POST` | `/v1/documents` | Upload and index a PDF |
| `POST` | `/v1/ask` | Ask a question against indexed documents |
| `GET` | `/docs` | Interactive Swagger documentation |

### Upload a PDF

```bash
curl -X POST http://localhost:8000/v1/documents \
  -F "file=@handbook.pdf;type=application/pdf"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the refund policy?","top_k":5}'
```

Example response:

```json
{
  "answer": "The refund request must be submitted within the stated period [S1].",
  "sources": [
    {
      "citation": "S1",
      "document_id": "e3b0c44298fc1c14",
      "filename": "handbook.pdf",
      "page": 8,
      "score": 0.8124,
      "excerpt": "Refund requests must be submitted..."
    }
  ],
  "grounded": true
}
```

## Run locally

Requirements: Python 3.12+.

```bash
git clone https://github.com/engdareenbassamesleem/ragsource.git
cd ragsource
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
cp .env.example .env
uvicorn ragsource.api:app --reload
```

Open `http://localhost:8000/docs`.

The first start downloads the configured embedding model. Add a Gemini API key to
`.env` for generated answers. If no key is supplied, the API returns the retrieved passages as
a transparent extractive response.

## Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

## Quality checks

```bash
pytest
ruff check .
ruff format --check .
```

The tests use deterministic fakes, so they do not require a model download or external API key.

## Statistical evaluation

Run a reproducible 39-query benchmark with an offline lexical baseline:

```bash
python -m ragsource.evaluation
```

For the semantic FastEmbed model, use `--embedder fastembed` (initial model download).
The experiment reports retrieval, abstention, citation and latency metrics with
uncertainty intervals; it does not judge generated answer correctness.
See the [evaluation protocol](evaluation/README.md) for dataset, formulas and limitations.

## Project structure

```text
ragsource/
├── src/ragsource/
│   ├── api.py          # FastAPI routes and dependency container
│   ├── chunking.py     # Text cleanup and overlapping chunks
│   ├── config.py       # Environment-driven settings
│   ├── embeddings.py   # Embedding provider and similarity search
│   ├── ingestion.py    # PDF ingestion pipeline
│   ├── llm.py          # Gemini and extractive generators
│   ├── models.py       # Request, response, and domain models
│   ├── service.py      # Retrieval-augmented generation orchestration
│   └── store.py        # Persistent vector index
├── tests/
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Engineering decisions

- **Page-level provenance:** chunks never lose the PDF page that produced them.
- **Grounding threshold:** weak retrieval results produce an explicit refusal rather than a guess.
- **Provider boundaries:** embedding and generation interfaces can be replaced independently.
- **Atomic persistence:** the index is written to a temporary file before replacement.
- **Testability:** the API container can be overridden without loading an embedding model.

## MVP limitations

- The JSON vector store is intended for a focused portfolio MVP, not a large multi-tenant corpus.
- Image-only scanned PDFs require OCR before ingestion.
- PDF content is treated as untrusted evidence; production deployments should add stronger prompt-
  injection defenses, authentication, rate limiting, and file malware scanning.
- Generated answers still require user review in high-stakes settings.

## Roadmap

- Hybrid dense and keyword retrieval
- Reranking and evaluation datasets
- PostgreSQL with pgvector
- Streaming responses
- Authentication and per-user collections
- OCR for scanned PDFs
- RAG quality metrics and tracing

## Author

**Dareen Esleem** — AI Engineer focused on AI-powered applications and automation systems.

- [GitHub](https://github.com/engdareenbassamesleem)
- [LinkedIn](https://www.linkedin.com/in/dareenesleem2001/)

## License

[MIT](LICENSE)
