# FinBase AI Customer Support Assistant

A document-grounded financial customer-support assistant built with FastAPI, PDF extraction, hybrid retrieval (BM25 + FAISS), and Gemini. It answers questions from six supplied FinBase policy PDFs, returns document/page references, and abstains when the knowledge base does not provide sufficient evidence.

## Features

- Ingests six financial policy PDFs with `pdfplumber`.
- Splits source text into section- and FAQ-oriented chunks while retaining source filename, section, and page metadata.
- Repairs the known rupee-symbol extraction issue without changing ordinary words.
- Removes repeated FAQ copies using normalized question/reference metadata while preserving different policy values and separate documents.
- Uses BM25 keyword retrieval for exact policy terms and figures.
- Optionally uses `BAAI/bge-small-en-v1.5` embeddings with a FAISS inner-product index over L2-normalized vectors (cosine similarity).
- Fuses keyword and dense rankings using Reciprocal Rank Fusion (RRF), reserves sparse evidence for query clauses, and suppresses near-duplicate chunks.
- Rewrites only context-dependent follow-up questions.
- Uses Gemini with a context-only prompt and citation references; returns a fixed abstention response when evidence is insufficient.
- Includes `/health`, `/docs`, an interactive web interface, and a retrieval evaluation suite.

## Architecture

```mermaid
flowchart TD
    A[Six financial policy PDFs] --> B[pdfplumber extraction]
    B --> C[Currency cleanup and section / FAQ chunking]
    C --> D[Chunk metadata: file, page, section]
    D --> E[BM25 inverted-term index]
    D --> F[FastEmbed BGE-small embeddings]
    F --> G[FAISS cosine-style search]
    H[Customer question] --> I[Follow-up context handling]
    I --> J[BM25 + FAISS retrieval]
    E --> J
    G --> J
    J --> K[RRF, deduplication and relevance gate]
    K -->|Sufficient evidence| L[Gemini grounded generation]
    K -->|Insufficient evidence| M[Abstention]
    L --> N[Answer + source citations]
    M --> O[FinBase support fallback]
```

### Retrieval flow

1. Extract text from each PDF page.
2. Split at section headings, FAQ boundaries, and a character-size limit with a small overlap.
3. Retain the source PDF, document title, section, and starting page for every chunk.
4. Build BM25 term-frequency statistics. When dense retrieval is enabled, embed chunks with `BAAI/bge-small-en-v1.5`, normalize vectors, and index them using FAISS `IndexFlatIP`.
5. Expand common customer phrasing into policy terminology, retrieve sparse and dense candidates, and fuse ranks with RRF.
6. Prefer authoritative policy sections, reserve evidence across question clauses, and avoid near-duplicate chunks.
7. Apply a per-evidence relevance gate before generation.
8. Ask Gemini to answer only from retrieved passages and cite the context references. Invalid or absent citations cause abstention.

## Project structure

```text
finbase/
â”œâ”€â”€ app/
â”‚   â”œâ”€â”€ main.py             # FastAPI routes and request validation
â”‚   â””â”€â”€ rag.py              # PDF ingestion, retrieval, Gemini and citations
â”œâ”€â”€ data/                   # Six supplied FinBase policy PDFs
â”œâ”€â”€ eval/
â”‚   â””â”€â”€ evaluate.py         # Hit@k, MRR and abstention evaluation
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_app.py         # Ingestion, retrieval, API and regression tests
â”œâ”€â”€ static/
â”‚   â””â”€â”€ index.html          # Responsive FinBase support interface
â”œâ”€â”€ .dockerignore
â”œâ”€â”€ .env.example
â”œâ”€â”€ Dockerfile
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.md
```

## Technology choices

| Layer | Technology | Purpose |
|---|---|---|
| API | FastAPI + Pydantic | Validated chat endpoint and health check |
| PDF parsing | pdfplumber | Extract text page by page |
| Sparse retrieval | BM25-style ranking | Exact policy words, figures and terms |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5` | Semantic vector representation |
| Vector search | FAISS `IndexFlatIP` | Similarity search over normalized vectors |
| Fusion | Reciprocal Rank Fusion | Combine sparse and dense rankings |
| Generation | Gemini API | Grounded natural-language answer |
| UI | HTML, CSS and JavaScript | Responsive support chat and source inspection |
| Runtime | Docker | Reproducible Linux environment |

Dense retrieval is optional at runtime. If FAISS/FastEmbed cannot initialize, BM25 remains available and the application logs that dense search is disabled. The `/health` endpoint reports whether dense retrieval is active.

## Setup with Docker (recommended on Windows)

The project is designed to run in the Linux Docker container. From the project root:

```powershell
# Build the image
docker build -t finbase-assistant .

# Run automated tests without needing a Gemini key
docker run --rm -e USE_DENSE=0 finbase-assistant python -m pytest -q

# Run the application (create .env from .env.example first)
docker run -d --name finbase-app -p 8000:8000 --env-file .env finbase-assistant
```

Open:

- Web interface: http://localhost:8000
- Health: http://localhost:8000/health
- API documentation: http://localhost:8000/docs

To inspect logs:

```powershell
docker logs finbase-app --tail 100
```

To stop and remove the container:

```powershell
docker stop finbase-app
docker rm finbase-app
```

The embedding model may be downloaded the first time dense retrieval starts. A network connection is therefore required for first-time dense model initialization unless the model cache is already available.

## Environment variables

Copy `.env.example` to `.env` and provide your own Gemini key locally. Never commit `.env` or place credentials in source code.

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | unset | Gemini API key; required for generated answers |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model identifier |
| `USE_DENSE` | `1` | Set `0` to run BM25-only mode |
| `DENSE_THRESHOLD` | `0.70` | Minimum normalized dense similarity used by the relevance gate |
| `RETRIEVAL_COVERAGE_THRESHOLD` | `0.55` | Minimum best-evidence query-term coverage |
| `BM25_MIN_SCORE` | `12` | Sparse-score confidence threshold (also requires evidence overlap) |
| `LLM_TIMEOUT` | `180` | Gemini request timeout in seconds |

Without a Gemini key, the API returns the top retrieved policy passage rather than a generated answer. This is useful for local retrieval debugging, not a substitute for verifying Gemini generation.

## API

### `POST /api/chat`

Request:

```json
{
  "question": "What is the minimum fixed deposit amount?",
  "history": []
}
```

Response shape:

```json
{
  "answer": "...",
  "sources": [
    {
      "source": "sample_1.pdf",
      "title": "FinBase Fixed Deposits & Wealth Products Master Guidelines",
      "section": "Section 1: ...",
      "page": 1,
      "text": "...",
      "ref": 1
    }
  ],
  "grounded": true,
  "relevance": 0.75
}
```

### `GET /health`

Returns application status, indexed chunk count, whether dense retrieval is active, and whether an LLM key is configured.

## Evaluation

Run retrieval-only evaluation (no Gemini API calls):

```powershell
$env:USE_DENSE = "0"
python -m eval.evaluate
```

Run the automated tests:

```powershell
$env:USE_DENSE = "0"
python -m pytest -q
```

Run answer-generation checks (uses Gemini and may incur API usage):

```powershell
python -m eval.evaluate --answers
```

The evaluation set covers FD minimum amount and senior-citizen rates, premature withdrawal, UPI reversal and compensation, UPI limits, credit-card cashback, savings interest, personal-loan foreclosure, cheque-bounce fees, KYC documents, and unsupported questions. Retrieval metrics are Hit@1/3/5 and MRR. Unsupported-question abstention is reported separately.

**Measured local keyword-only results in the current development environment:** after the final retrieval changes, the 13-answerable-question evaluation recorded Hit@1 **10/13**, Hit@3 **12/13**, Hit@5 **13/13**, MRR **0.853**, and unsupported-question abstention **2/2**. These figures are for the answerable retrieval cases in the evaluation set and were measured with `USE_DENSE=0`; they are not dense/hybrid or Gemini answer-quality results. Re-run the commands in your Docker environment and update this section if results differ.

Automated tests cover PDF ingestion, currency repair, FAQ deduplication, the two previously failing retrieval questions, the FD multi-part question, unsupported-question gating, follow-up context, API validation, citation-index checks, empty-index handling, and invalid FAISS IDs. Dense retrieval was verified successfully in Docker (dense=True), and live Gemini generation was tested with a working API key. All 15 automated tests passed. The deployed Render application was also tested successfully for grounded answers, citations, and unsupported-question abstention.

## Limitations and next validation steps

- The relevance gate and query synonym map are heuristics; evaluate them against a larger, independently labelled question set before production use.
- Citation-index validation ensures references point to retrieved chunks, but it is not a complete semantic entailment verifier for every sentence.
- Dense retrieval depends on first-time model download and compatible Linux packages.
- The current evaluation set is small and synthetic; metrics should not be interpreted as production performance.
- **Live deployment:** https://finbase-rag-assistant-bzk8.onrender.com
- Deployed on Render using Docker. Environment variables are configured through the Render dashboard. The free instance may spin down after inactivity, resulting in a cold-start delay.
- Financial policy content should be treated as assignment data and verified against the authoritative source documents before real customer use.


