# RAG Document Q&A: hybrid retrieval + reranking, benchmarked

Ask questions about your own PDFs or text files and get short answers that cite the exact passages
they came from. If the documents don't contain the answer, the model says so instead of guessing.

The retrieval pipeline was measured on **500 labelled questions over 1,204 Wikipedia passages**
(SQuAD 2.0 dev set). Hybrid search with a cross-encoder reranker puts the right passage **first 88% of
the time** and in the **top 5 98.2% of the time**.

![Retrieval accuracy by retriever](reports/retrieval_recall.png)

## Results

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25 (keyword) | 0.796 | 0.902 | 0.928 | 0.962 | 0.855 |
| Dense (MiniLM vectors) | 0.650 | 0.832 | 0.888 | 0.930 | 0.750 |
| Hybrid (BM25 + vectors, RRF) | 0.778 | 0.918 | 0.950 | 0.984 | 0.853 |
| **Hybrid + cross-encoder rerank** | **0.880** | **0.968** | **0.982** | **0.998** | **0.924** |

What the numbers show:
- **Keyword search beats vectors here.** SQuAD questions reuse words from their passage, and
  many passages come from the same article, so exact terms separate close neighbours better than a
  small embedding model does.
- **Hybrid fusion improves coverage, not ranking.** RRF finds the right passage in the top 10 for 98.4% of
  questions (vs 96.2% for BM25) but doesn't improve the top-1 result on its own.
- **The reranker turns that coverage into precision.** Re-scoring the 30 fused candidates with a
  cross-encoder adds **+8.4 points Recall@1** over the best single retriever.
- **Trade-off:** reranking is the slow step. Median latency is ~3.4 s per query on a laptop CPU versus
  ~20 ms without it, so the app lets you switch modes.

## How it works

```
documents ──► chunk (900 chars, 150 overlap, sentence-aware, PDF page labels kept)
                 │
     ┌───────────┴───────────┐
   BM25 (rank_bm25)     MiniLM-L6 embeddings + FAISS (cosine)
     └───────────┬───────────┘
        Reciprocal Rank Fusion (top 30)
                 │
     cross-encoder rerank (ms-marco-MiniLM-L-6-v2) ──► top k passages
                 │
     LLM (gpt-oss-120b via Groq, set by GROQ_MODEL) with numbered passages
     → answer with [n] citations, or "I could not find the answer…"
```

| File | Purpose |
|---|---|
| `src/rag/ingest.py` | Read PDF/TXT/MD, split into overlapping chunks |
| `src/rag/retriever.py` | BM25, dense search, RRF fusion, reranking |
| `src/rag/generate.py` | Grounded prompt, citation parsing, Groq call |
| `src/rag/dataset.py` | Builds the labelled benchmark from SQuAD 2.0 |
| `src/rag/evaluate.py` | Recall@k, MRR@10 and latency for each retriever |
| `src/rag/evaluate_generation.py` | Answer F1, citation accuracy, abstention on unanswerable questions |
| `streamlit_app.py` | Demo: built-in library or upload your own files |

## Run it

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Answers need a free Groq API key from [console.groq.com](https://console.groq.com). Set `GROQ_API_KEY` in the
environment or in `.streamlit/secrets.toml`, or paste it in the sidebar. Without a key, the app still shows the
retrieved passages.

Reproduce the benchmark (no API key needed):

```bash
# SQuAD 2.0 dev set -> data/raw/squad_dev_v2.json
curl -L -o data/raw/squad_dev_v2.json https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
python -m src.rag.dataset             # builds data/benchmark/*.jsonl
python -m src.rag.evaluate            # writes reports/retrieval_eval.*
GROQ_API_KEY=... python -m src.rag.evaluate_generation --n 100   # optional LLM answer quality
pytest -q
```

Docker:

```bash
docker build -t rag-qa .
docker run -p 8501:8501 -e GROQ_API_KEY=... rag-qa
```

## Tech

Python · sentence-transformers · FAISS · rank-bm25 · Groq (gpt-oss-120b) · Streamlit · pypdf · pandas ·
matplotlib · pytest · Docker · GitHub Actions
