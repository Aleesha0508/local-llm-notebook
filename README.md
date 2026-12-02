# 📓 Local LLM Notebook

A privacy-first document Q&A and summarization app. Documents are embedded, indexed, and
answered over **entirely on-device**: no cloud APIs, and no document content leaves your machine.

![alt text](assets/rag-test-results.png)

## Features
- Upload PDF or TXT files; text is extracted with page-level metadata
- Cleaning and overlapping chunking that prefers paragraph/sentence boundaries
- Local embeddings (`nomic-embed-text`) stored in a FAISS cosine-similarity index
- Grounded Q&A with numbered citations and viewable source chunks
- Refusal path: if nothing relevant is retrieved, the LLM is skipped and the app says so
- Map-reduce summarization for documents longer than the model's context window
- Streamlit notebook-style UI with error handling for a stopped Ollama server

## Architecture

```mermaid
flowchart LR
  A[PDF / TXT] --> B[Extract + clean<br/>PyMuPDF] --> C[Chunk<br/>+ page metadata] --> D[Embed<br/>nomic-embed-text]
  D --> E[(FAISS IndexFlatIP<br/>+ JSON metadata)]
  Q[Question] --> F[Embed query] --> G[Top-k search<br/>+ score threshold] --> H[Prompt with<br/>numbered context]
  E --> G
  H --> I[Ollama<br/>llama3.2:3b] --> J[Answer + sources]
```

**Summarization:** chunks → grouped into windows → summarize each (map) → merge summaries (reduce) → repeat until one window remains.

| Layer | Choice | Why |
|---|---|---|
| LLM runtime | Ollama, `llama3.2:3b` (Q4, ~2 GB) | Fits an 8 GB MacBook |
| Embeddings | `nomic-embed-text` via Ollama | One runtime, no PyTorch |
| Vector index | FAISS `IndexFlatIP` on L2-normalized vectors | Exact cosine search, simple |
| RAG | Custom (~300 lines) | Transparent, minimal dependencies |
| PDF parsing | PyMuPDF | Fast, gives page numbers |
| UI | Streamlit | Quick notebook-style interface |

## Project structure
```
local-llm-notebook/
├── app.py                 # Streamlit UI
├── config.py              # models, chunking, thresholds (env-overridable)
├── src/
│   ├── ingestion.py       # load + clean PDF/TXT
│   ├── chunking.py        # splitting + metadata
│   ├── embeddings.py      # Ollama embedding client
│   ├── vector_store.py    # FAISS index + JSON metadata persistence
│   ├── llm.py             # Ollama chat client
│   ├── rag.py             # retrieval, prompt building, answer + sources
│   └── summarizer.py      # map-reduce summarization
├── tests/
│   ├── smoke_pipeline.py  # ingest → embed → index → search
│   ├── smoke_rag.py       # ask / summarize from the CLI
│   ├── debug_query.py     # inspect retrieval scores + raw LLM answer
│   ├── eval.py            # small evaluation harness
│   └── eval_set.json      # hand-made Q&A set
├── docs/screenshot.png
├── requirements.txt
├── .env.example
└── README.md
```

## Setup (macOS)
```bash
brew install ollama python@3.12
ollama serve &                      # skip if the Ollama app is already running
ollama pull llama3.2:3b
ollama pull nomic-embed-text

git clone https://github.com/Aleesha0508/local-llm-notebook.git
cd local-llm-notebook
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```
Open http://localhost:8501, upload a PDF/TXT, and ask questions.

Python 3.12 is used because some dependencies (e.g. `faiss-cpu`, `PyMuPDF`) may not publish wheels for the newest Python releases.

## Configuration
Everything is in `config.py` and can be overridden in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `llama3.2:3b` | Ollama chat model |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 2000 / 200 | Characters per chunk / overlap |
| `TOP_K` | 4 | Chunks retrieved per question |
| `MIN_SCORE` | 0.5 | Minimum cosine score to count as relevant |
| `NUM_CTX` | 4096 | LLM context window |
| `TEMPERATURE` | 0.2 | Low for factual answers |

## How hallucination is reduced
1. A strict system prompt: answer only from the numbered excerpts, and cite them
2. A similarity threshold: if nothing scores above `MIN_SCORE`, the LLM is never called
3. Low temperature (0.2)
4. Source chunks are shown in the UI so answers can be verified

## Testing and evaluation
```bash
python -m tests.smoke_pipeline <file.pdf> "a question"   # ingestion + retrieval
python -m tests.smoke_rag ask "a question"               # full RAG from the CLI
python -m tests.debug_query "a question"                 # scores + raw LLM output
python -m tests.eval                                     # evaluation harness
```

Results on a small hand-made set of 9 questions (a one-page resume and an 80-chunk ML project report),
run on a MacBook Air M2 with 8 GB RAM:

| Metric | Result |
|---|---|
| Retrieval hit rate (answerable questions) | 100% (6/6) |
| Answer contains expected fact | 83% (5/6) |
| Correct refusal (unanswerable questions) | 100% (3/3) |
| Latency | mean 7.8 s, max 17.6 s |

These are keyword-match proxy metrics on a small set, not a full faithfulness evaluation.

## Known limitations
- The 3B model sometimes fails at exact extraction (e.g. a document title) even when retrieval finds the right chunk
- Map-reduce summaries can repeat points and distort specific figures; verify numbers against the source
- Retrieval depends on wording: a question using different vocabulary than the document can retrieve poorly
- The similarity threshold needs tuning per corpus; scores of relevant and irrelevant chunks can overlap
- Scanned PDFs without a text layer are not supported (no OCR)
- Exact search is fine at this scale but would need an approximate index (IVF/HNSW) beyond ~100k chunks
- Single-user, local index

## Future work
Hybrid search (BM25 + vectors), reranking, query rewriting, streaming responses, document deletion,
OCR for scanned PDFs, DOCX support, and a larger model where hardware allows.