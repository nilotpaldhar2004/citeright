# CiteRight

**Production Hybrid Agentic RAG with Cross-Encoder Reranking, Scanned-PDF OCR & Retrieval Benchmarks**

Upload PDFs, ask questions, get answers grounded in your documents with page-level citations. Questions the documents cannot answer are refused instead of hallucinated.

## Highlights
- **Native + Scanned PDF OCR Support:** text PDFs are read directly; pages with little selectable text (scans, image-embedded pages) fall back to Tesseract OCR automatically, and degrade gracefully if Tesseract is not installed.
- **Hybrid retrieval:** Qdrant dense vectors (`all-MiniLM-L6-v2`) + BM25Okapi, fused with Reciprocal Rank Fusion (k=60).
- **Cross-encoder reranking:** `ms-marco-MiniLM-L-6-v2` rescores the fused pool down to the top 6.
- **Agentic guardrails (LangGraph):** route, retrieve, grade evidence against a calibrated threshold, then answer with validated `[filename, p.X]` citations or refuse.
- **Multi-entity attribution:** the prompt forces answers to use each item's own dates, numbers and names and never mix or extrapolate them.
- **Swappable LLM:** any OpenAI-compatible API (Groq by default, or OpenAI and others) via `.env` with no code changes. Only the two small retrieval models run locally; with no API key, `LLM_PROVIDER=none` returns extractive, cited answers.
- **Persistent and synchronised:** SQLite is the source of truth, and Qdrant plus BM25 are re-synced on every startup.
- **Single-page UI:** drag-and-drop upload, retrieval-mode selector, latency and confidence badges, expandable citation cards with highlighted snippets.

## Architecture

```mermaid
flowchart LR
    UI["Web UI"] -->|"POST /api/upload"| ING["Page-aware chunker + OCR fallback"]
    ING --> DB[("SQLite chunks")]
    DB --> QD[("Qdrant dense")]
    DB --> BM["BM25 index"]
    UI -->|"POST /api/chat"| RQ["route_query"]
    RQ --> RT["retrieve"]
    QD --> RT
    BM --> RT
    RT -->|"RRF k=60 then cross-encoder"| GR{"grade_evidence"}
    GR -->|"score >= threshold"| GEN["generate_cited_answer"]
    GR -->|"score < threshold"| REF["refuse"]
    GEN --> UI
    REF --> UI
```

## Benchmark results

Corpus: 3 synthetic native-text PDFs (12 pages, 26 chunks of 550 characters with 90 overlap), 20 answerable and 5 unanswerable questions, k=6. Generated 2026-11-26 05:28:32. The benchmark does not exercise OCR; OCR is covered by a smoke test in the build notebook.

| Configuration | Hit Rate@6 | MRR@6 | Page-Citation Precision | Unanswerable Refusal Accuracy (%) | Answerable False-Refusal (%) | Mean Latency (ms/query) |
|---|---|---|---|---|---|---|
| Baseline 1: Dense-Only (MiniLM) | 1.0 | 1.0 | 1.0 | 40.0 | 0.0 | 9.5 |
| Baseline 2: Hybrid (Dense + BM25 RRF) | 1.0 | 1.0 | 1.0 | 40.0 | 0.0 | 9.7 |
| Full Pipeline: Hybrid RRF + Cross-Encoder | 1.0 | 1.0 | 1.0 | 100.0 | 10.0 | 34.4 |

End-to-end with `openai-compatible:openai/gpt-oss-20b` on `hybrid_rerank` (20 answerable + 5 unanswerable questions). *Model cited itself* counts answers where the LLM wrote a valid citation on its own; *Answered by LLM* excludes the extractive fallback.

| Answer rate (%) | Correct cited page (%) | Model cited itself (%) | Answered by LLM (%) | Fact hit (%) | Mean fact recall | Refusal accuracy (%) | Mean generation (ms) | Mean end-to-end (ms) |
|---|---|---|---|---|---|---|---|---|
| 90.0 | 90.0 | 90.0 | 90.0 | 90.0 | 0.887 | 100.0 | 1810.7 | 1854.7 |

**Metric definitions**
- *Hit Rate@6 / MRR@6:* the ground-truth (document, page) appears in the top 6 chunks, and the reciprocal rank of its first appearance.
- *Page-Citation Precision:* the top-1 chunk is the ground-truth page (the page that would be cited first).
- *Unanswerable Refusal Accuracy:* share of out-of-scope questions refused by the evidence grader.
- *Answerable False-Refusal:* share of answerable questions wrongly refused by the grader.
- *Mean Latency:* retrieval and grading only (excludes LLM generation), after warm-up, on a Kaggle T4.

**Evidence thresholds** (confidence scale 0-1): dense `0.35`, hybrid RRF `0.35`, cross-encoder `0.81`.

**Honest limitations**
- The corpus is small and synthetic, and the thresholds were calibrated on the same 25 questions, so the numbers are optimistic. Re-calibrate on your own documents.
- On this 12-page corpus every configuration finds the right page (Hit Rate@6 = 1.0), so the ranking metrics (MRR, top-1 precision) and the grading metrics are what separate them.
- Evidence thresholds are calibrated per retrieval mode (Cell 5C sweeps the benchmark and places the cutoff 12% of the way up the best-scoring range): dense 0.35, hybrid RRF 0.35, cross-encoder 0.81. Multi-item list questions on real PDFs scored 0.839-0.845 in earlier testing, so keep some margin. On this benchmark the full pipeline refuses 100.0% of unanswerable questions and falsely refuses 10.0% of answerable ones. They were tuned on these same 25 questions, so re-calibrate them on your own documents.
- Bi-encoder cosine scores of answerable and unanswerable questions overlap, so dense and hybrid thresholds trade false refusals against hallucination control. The cross-encoder score separates them much more cleanly, which is the main reason to use reranking as a grader.
- OCR accuracy depends on scan quality. Low-resolution, skewed or handwritten pages may yield noisy text, and OCR adds seconds per page at upload time.
- Retrieval latency is measured without the LLM. Answer-generation time depends on the API provider and your network.

## Quick start

```bash
git clone <your-repo-url> && cd citeright
sudo apt-get install -y tesseract-ocr     # OCR for scanned PDFs (macOS: brew install tesseract)
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env            # add your Groq key as OPENAI_API_KEY (never commit .env)
uvicorn app:app --port 8000     # open http://localhost:8000
```

Docker (limited to 1800 MB RAM, Tesseract included):

```bash
docker compose up --build
```

Run the benchmark and tests:

```bash
python -m src.evaluate            # add --no-generation for retrieval only
pytest -q
```

### LLM setup (Groq)
Answer generation calls an OpenAI-compatible API, so the container only runs the two small retrieval models (embedder and cross-encoder) and fits comfortably in 2 GB. Set these in `.env`:

```
LLM_PROVIDER=openai
OPENAI_API_KEY=gsk_...
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_MODEL=openai/gpt-oss-20b
LLM_REASONING_EFFORT=low      # sent only to reasoning models (gpt-oss, qwen3, o1, o3, r1)
LLM_MAX_NEW_TOKENS=1024       # shared by hidden reasoning tokens and the visible answer
```

Reasoning models spend part of the token budget on hidden reasoning, so keep `LLM_MAX_NEW_TOKENS` generous. If the API call fails or returns nothing, the app answers extractively from the retrieved evidence (`answer_source` shows `extractive_fallback` and `reason` says why). `LLM_PROVIDER=none` skips the API entirely.

### OCR settings
`OCR_ENABLED`, `OCR_DPI` (200), `OCR_MIN_CHARS` (60: pages with less selectable text are OCR'd), `OCR_LANG` (`eng`; install extra Tesseract language packs for others) and `OCR_MAX_PAGES` (60 per document).

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Chat + upload web UI |
| GET | `/health` | Status, device, models, thresholds, index size |
| GET | `/api/docs` | Interactive OpenAPI docs |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents` | Clear the index |
| POST | `/api/upload` | Multipart upload (`files` field, multiple PDFs); reports `ocr_pages` per file |
| POST | `/api/chat` | `{"question": "...", "mode": "hybrid_rerank", "top_k": 6}` |

```bash
curl -F "files=@sample_docs/product_api_sla_guide.pdf" localhost:8000/api/upload
curl -X POST localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"question":"What is the rate limit for the Standard plan?","mode":"hybrid_rerank"}'
```

## Project structure

```
app.py               FastAPI backend + web UI
src/config.py        env-driven settings, thresholds, OCR and LLM toggles
src/ingest.py        page-aware chunking, OCR fallback + SQLite store
src/retriever.py     Qdrant + BM25 + RRF + cross-encoder
src/graph.py         LangGraph agent with citation/refusal guardrails
src/evaluate.py      3-way ablation benchmark
sample_docs/         3 generated PDFs
eval/                qa_benchmark.json, results.json, results.csv
tests/               unit tests
```
