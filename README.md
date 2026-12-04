# Docs QA RAG API: FastAPI + LangChain + Qdrant + Docker

[![CI](https://github.com/Ashhar-Hussain/docs-qa-rag-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashhar-Hussain/docs-qa-rag-api/actions/workflows/ci.yml)

![How it works: upload, embed, retrieve, answer with numbered sources](assets/cover.png)

A small, production-style **retrieval-augmented generation (RAG)** service. Upload documents
(PDF, Markdown or text), ask a question, and get a short answer with **numbered sources**.
It runs with one command in Docker, works with **any OpenAI-compatible LLM** (OpenAI, Groq, or a
local model through Ollama), and still answers without an LLM by returning the best-matching
sentences.

The sample corpus is the README of each of my 16 public research and data projects, so you can
ask it about my own work: *"How much accuracy did the wildfire models lose under shift?"*

## What it does

- **REST API (FastAPI):** upload, list and delete documents; ask questions; OpenAPI docs at `/docs`.
- **Three retrieval modes, chosen per request:** dense embeddings (BGE-small), sparse BM25, or
  **hybrid** (both, fused with reciprocal rank fusion in Qdrant).
- **LangChain pipeline:** heading-aware Markdown chunking, a Qdrant vector store, a cited-answer prompt.
- **Grounded answers:** the LLM must cite passages as [1], [2] and say "I don't know" when the
  context lacks the answer. Without an LLM, an extractive answerer picks the best sentences.
- **Idempotent ingestion:** each chunk gets a stable UUID from its content hash, so re-uploading a
  file never creates duplicates.
- **Lean container:** ONNX embeddings through FastEmbed (no PyTorch); models are downloaded at
  build time, so the container starts fast and works offline.
- **Tested:** 10 offline tests (in-memory Qdrant, fake embeddings, fake LLM), linting and CI.

```mermaid
flowchart LR
    U[Client] -->|POST /documents| A[FastAPI]
    A --> S[Split by headings, then size]
    S --> E[Embed: BGE-small dense + BM25 sparse]
    E --> Q[(Qdrant)]
    U -->|POST /ask| A
    A --> R[Retrieve: dense / sparse / hybrid]
    Q --> R
    R --> G{LLM configured?}
    G -->|yes| L[OpenAI-compatible LLM, cited answer]
    G -->|no| X[Extractive answer]
    L --> U
    X --> U
```

## Quick start (Docker)

```bash
git clone https://github.com/Ashhar-Hussain/docs-qa-rag-api && cd docs-qa-rag-api
cp .env.example .env
docker compose up --build -d            # API on :8000, Qdrant on :6333
python scripts/ingest_samples.py        # loads the 16 sample READMEs (pip install httpx)
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "When the models are wrong in Urdu, what do they choose?", "top_k": 3}'
```

Example response (trimmed):

```json
{
  "answer": "When the models are wrong, they choose the literal reading: 85–88% of all errors, against 33% by chance (p < 10⁻¹⁵ for every model). [1] ...",
  "mode": "extractive",
  "sources": [
    {"n": 1, "source": "urdu-pragmatics-pilot.md",
     "section": "Urdu pragmatics pilot: ... > Findings (Urdu script, 30 November 2026)", "score": 0.75, "text": "..."},
    {"n": 2, "source": "urdu-cultural-bias-small-llms.md", "section": "... > Main findings", "score": 0.5, "text": "..."}
  ],
  "retrieval_ms": 18.4,
  "generation_ms": 1.0
}
```

### Add an LLM

Set three variables in `.env` (any OpenAI-compatible endpoint):

| Provider | `LLM_BASE_URL` | `LLM_MODEL` |
|---|---|---|
| Local Ollama (`docker compose --profile llm up`) | `http://ollama:11434/v1` | `qwen2.5:1.5b-instruct` |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.1-8b-instant` |

Put the key in `LLM_API_KEY`; it is read from the environment and never stored in code.

### Run without Docker

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload           # QDRANT_URL defaults to ":memory:"
```

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Status, LLM on/off, retrieval mode, number of chunks |
| `POST` | `/documents` | Upload one or more `.pdf`, `.md` or `.txt` files (multipart) |
| `POST` | `/documents/text` | Add raw text: `{"source": "notes.md", "text": "..."}` |
| `GET` | `/documents` | List sources and their chunk counts |
| `DELETE` | `/documents/{source}` | Remove a source |
| `POST` | `/ask` | `{"question": "...", "top_k": 4, "mode": "dense" \| "sparse" \| "hybrid"}` |

## Evaluation: which retrieval mode finds the right passage?

`python -m eval.run_eval` asks 26 questions whose answers appear verbatim in the sample corpus
(numbers, names, settings) and checks whether a retrieved chunk from the right document contains
the answer. 16 documents, 153 chunks, CPU only:

| Retrieval | Hit@1 | Hit@3 | Hit@5 | MRR@5 (95% CI) | Median latency |
|---|---|---|---|---|---|
| Dense (BGE-small) | 0.58 | 0.77 | 0.88 | 0.694 (0.549–0.837) | 15.3 ms |
| Sparse (BM25) | 0.65 | 0.85 | 0.92 | 0.754 (0.607–0.885) | 1.7 ms |
| Hybrid (RRF) | 0.58 | 0.85 | **0.96** | 0.738 (0.612–0.856) | 17.6 ms |

What this shows:

- **Hybrid has the best recall** (25 of 26 answers in the top 5), which is what the LLM needs.
- **BM25 is strongest at rank 1** on this set because the questions ask for exact tokens
  (library names, numbers). Dense retrieval missed "64 ReLU" and "5,000" resamples entirely,
  and no mode put the "Optuna" passage in the top 5: the question words ("which library tunes
  the models") barely overlap with the passage ("Optuna (TPE) tuning on the same windows").
- With 26 questions the confidence intervals overlap, so treat the ranking as a hint, not a result.
  My larger study on 1,000 SQuAD questions, where hybrid retrieval with re-ranking raised Recall@1
  from 0.768 to 0.892, is in [rag-retrieval-ablation](https://github.com/Ashhar-Hussain/rag-retrieval-ablation).

## Tests and CI

```bash
pytest -q          # 10 tests, about 2 s, no downloads
ruff check . && ruff format --check .
```

GitHub Actions runs the same checks on every push.

## Project layout

```
app/        config.py, embeddings.py, ingest.py (load + chunk), rag.py (Qdrant + answers), main.py (API)
data/       sample_docs/: READMEs of my public projects (MIT)
eval/       questions.jsonl, run_eval.py, results.md
scripts/    ingest_samples.py
tests/      test_api.py
```

## Limitations and next steps

- No authentication or rate limiting yet: add an API key header before exposing it publicly.
- A cross-encoder re-ranker would likely raise Hit@1, at about 0.8 s per query on CPU.
- Answers are not streamed; ingestion runs inside the request (fine for small files, a task queue for large ones).
- BGE-small is English-only; Urdu or other languages need a multilingual embedding model.

## Author

Ashhar Hussain · [GitHub](https://github.com/Ashhar-Hussain) · [LinkedIn](https://www.linkedin.com/in/ashharhussain) · ORCID [0009-0009-1568-9852](https://orcid.org/0009-0009-1568-9852)

Code: MIT. The sample documents are the READMEs of my own public repositories (MIT).
