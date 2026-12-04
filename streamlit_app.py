"""RAG document Q&A: hybrid retrieval + reranking + cited LLM answers."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.rag.dataset import OUT as BENCH, load_jsonl
from src.rag.generate import DEFAULT_MODEL, answer, cited_passages
from src.rag.ingest import chunk_documents
from src.rag.retriever import Chunk, HybridRetriever

ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="RAG document Q&A", page_icon=":material/manage_search:", layout="wide")


@st.cache_resource(show_spinner="Indexing the demo library...")
def demo_retriever() -> HybridRetriever:
    chunks = [Chunk(id=p["id"], text=p["text"], source=p["title"])
              for p in load_jsonl(BENCH / "passages.jsonl")]
    emb_path = BENCH / "passage_embeddings.npy"
    emb = np.load(emb_path) if emb_path.exists() else None
    return HybridRetriever(chunks, embeddings=emb)


@st.cache_resource(show_spinner="Indexing your documents...", max_entries=3)
def upload_retriever(files: tuple[tuple[str, bytes], ...], size: int, overlap: int) -> HybridRetriever:
    return HybridRetriever(chunk_documents(list(files), size=size, overlap=overlap))


@st.cache_data
def eval_results() -> pd.DataFrame | None:
    p = REPORTS / "retrieval_eval.csv"
    return pd.read_csv(p) if p.exists() else None


def server_key() -> str | None:
    """Key configured by the app owner (Streamlit Cloud secrets or environment)."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except FileNotFoundError:
        pass
    return os.getenv("GROQ_API_KEY")


def groq_model() -> str:
    try:
        if "GROQ_MODEL" in st.secrets:
            return st.secrets["GROQ_MODEL"]
    except FileNotFoundError:
        pass
    return DEFAULT_MODEL


def groq_key() -> str | None:
    return server_key() or st.session_state.get("user_key") or None


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    source = st.segmented_control("Documents", ["Demo library", "My files"], default="Demo library",
                                  key="source")
    mode = st.selectbox(
        "Retriever",
        ["hybrid_rerank", "hybrid", "dense", "bm25"],
        format_func={"hybrid_rerank": "Hybrid + rerank (best)", "hybrid": "Hybrid (BM25 + vectors)",
                     "dense": "Vectors only", "bm25": "Keywords only (BM25)"}.get,
        key="mode",
    )
    top_k = st.slider("Passages sent to the LLM", 2, 8, 4, key="top_k")
    if not server_key():
        st.text_input("Groq API key (optional)", type="password", key="user_key",
                      help="Free at console.groq.com. Without a key the app shows retrieved passages only.")
    st.caption(f"LLM: {groq_model()} via Groq · Embeddings: all-MiniLM-L6-v2 · Reranker: ms-marco-MiniLM-L-6-v2")

st.title("RAG document Q&A")
st.caption("Ask questions about documents. Answers come only from retrieved passages, with numbered citations. "
           "The retriever was benchmarked on 500 labelled questions.")

tab_ask, tab_eval = st.tabs(["Ask", "Benchmark results"])

with tab_ask:
    retriever = None
    if source == "My files":
        uploads = st.file_uploader("Upload PDF, TXT or Markdown files", type=["pdf", "txt", "md"],
                                   accept_multiple_files=True)
        with st.expander("Chunking"):
            size = st.slider("Chunk size (characters)", 300, 2000, 900, 100)
            overlap = st.slider("Overlap (characters)", 0, 400, 150, 50)
        if uploads:
            files = tuple((u.name, u.getvalue()) for u in uploads)
            try:
                retriever = upload_retriever(files, size, overlap)
                st.success(f"Indexed {len(retriever.chunks)} chunks from {len(files)} file(s).",
                           icon=":material/check_circle:")
            except ValueError:
                st.error("No readable text was found in these files (scanned PDFs need OCR first).",
                         title="Nothing to index")
        else:
            st.info("Upload one or more documents to start.", icon=":material/upload_file:")
    else:
        retriever = demo_retriever()
        examples = ["What did the Normans' language derive from?",
                    "How many volumes does the University of Chicago library hold?",
                    "Who paid for the Premier League rights in 1992?"]
        st.caption("Demo library: 1,204 Wikipedia passages (SQuAD 2.0) from 35 articles, e.g. the Normans, "
                   "Amazon rainforest, Black Death, immune system, prime numbers, Warsaw and Yuan dynasty.")
        cols = st.columns(len(examples))
        for c, ex in zip(cols, examples):
            if c.button(ex, key=f"ex_{ex}", width="stretch"):
                st.session_state["question"] = ex

    question = st.text_input("Your question", key="question",
                             placeholder="e.g. Who was the Duke of Normandy in 1066?")

    if retriever and question:
        hits, ms = retriever.timed_search(question, k=top_k, mode=mode)
        key = groq_key()
        if key:
            with st.spinner("Generating a grounded answer..."):
                try:
                    reply = answer(question, hits, api_key=key, model=groq_model())
                except Exception as e:  # network / auth / rate limit
                    reply = None
                    st.error(f"The LLM call failed: {e}", title="Could not generate an answer")
            if reply:
                with st.container(border=True):
                    st.markdown(reply)
                    used = cited_passages(reply)
                    st.caption(f"Cited passages: {', '.join(map(str, used)) or 'none'} · retrieval {ms:.0f} ms")
        else:
            st.warning("Add a Groq API key in the sidebar to get a written answer. "
                       "Showing the retrieved passages below.", title="Retrieval-only mode")

        st.subheader("Retrieved passages")
        for i, h in enumerate(hits, start=1):
            with st.expander(f"[{i}] {h.chunk.source} · score {h.score:.3f}", expanded=i == 1):
                st.write(h.chunk.text)

with tab_eval:
    df = eval_results()
    if df is None:
        st.info("Run `python -m src.rag.evaluate` to produce benchmark results.")
    else:
        best = df.iloc[-1]
        base = df.iloc[0]  # BM25: the strongest single retriever on this benchmark
        with st.container(horizontal=True):
            st.metric("Recall@5 (hybrid + rerank)", f"{best['recall@5']:.1%}", border=True)
            st.metric("Recall@1 (hybrid + rerank)", f"{best['recall@1']:.1%}", border=True)
            st.metric("MRR@10", f"{best['mrr@10']:.3f}", border=True)
            st.metric("Recall@1 gain vs BM25", f"{(best['recall@1'] - base['recall@1']) * 100:+.1f} pts",
                      border=True)
        st.dataframe(
            df, hide_index=True,
            column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in df.columns
                           if c.startswith(("recall", "mrr"))},
            alt="Hybrid retrieval with reranking finds the right passage most often",
        )
        st.image(str(REPORTS / "retrieval_recall.png"),
                 alt="Recall at 1, 3, 5 and 10 for each retriever; reranking gives the biggest gain at rank 1")
        gen = REPORTS / "generation_eval.json"
        if gen.exists():
            st.subheader("Answer quality (LLM)")
            st.json(json.loads(gen.read_text()))
        st.markdown(
            "**Benchmark:** every paragraph of the SQuAD 2.0 dev set (1,204 passages from 35 Wikipedia "
            "articles) is the search corpus; 500 random answerable questions are the queries, each labelled "
            "with the single passage that contains its answer. Recall@k = share of questions whose labelled "
            "passage appears in the top k results."
        )
