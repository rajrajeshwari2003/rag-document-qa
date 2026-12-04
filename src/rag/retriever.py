"""Hybrid retriever: BM25 keyword search + dense vector search (FAISS), fused with
Reciprocal Rank Fusion, then optionally re-ranked with a cross-encoder."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

try:  # FAISS is used when available; exact NumPy search gives identical results otherwise
    import faiss
except ImportError:  # e.g. Windows machines where the FAISS DLL is blocked
    faiss = None

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_STOP = set("""a an the of in on at to for from by with and or is are was were be been being
it its this that these those as which who whom what when where why how do does did""".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Chunk:
    id: str
    text: str
    source: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


_MODELS: dict = {}


def get_embedder():
    if "embed" not in _MODELS:
        from sentence_transformers import SentenceTransformer
        _MODELS["embed"] = SentenceTransformer(EMBED_MODEL)
    return _MODELS["embed"]


def get_reranker():
    if "rerank" not in _MODELS:
        from sentence_transformers import CrossEncoder
        _MODELS["rerank"] = CrossEncoder(RERANK_MODEL)
    return _MODELS["rerank"]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], batch_size: int = 64, embeddings: np.ndarray | None = None):
        if not chunks:
            raise ValueError("No chunks to index")
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        if embeddings is None:
            embeddings = get_embedder().encode([c.text for c in chunks], batch_size=batch_size,
                                               normalize_embeddings=True, show_progress_bar=False)
        if len(embeddings) != len(chunks):
            raise ValueError("embeddings and chunks differ in length")
        self.embeddings = np.asarray(embeddings, dtype="float32")
        self.index = None
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])  # cosine sim on normalised vectors
            self.index.add(self.embeddings)

    # --- individual retrievers -------------------------------------------------
    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = np.asarray(get_embedder().encode([query], normalize_embeddings=True), dtype="float32")
        if self.index is not None:
            scores, ids = self.index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        sims = self.embeddings @ q[0]
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]

    @staticmethod
    def rrf(rankings: list[list[tuple[int, float]]], k: int, c: int = 60) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion: score = sum 1 / (c + rank). Robust to different score scales."""
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (idx, _) in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (c + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    # --- main entry point ------------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank",
               candidates: int = 30) -> list[Hit]:
        """mode: bm25 | dense | hybrid | hybrid_rerank"""
        if mode == "bm25":
            ranked = self.bm25_search(query, k)
        elif mode == "dense":
            ranked = self.dense_search(query, k)
        else:
            fused = self.rrf([self.bm25_search(query, candidates),
                              self.dense_search(query, candidates)], k=candidates)
            if mode == "hybrid":
                ranked = fused[:k]
            elif mode == "hybrid_rerank":
                ids = [i for i, _ in fused]
                scores = get_reranker().predict([(query, self.chunks[i].text) for i in ids])
                order = np.argsort(-np.asarray(scores))[:k]
                ranked = [(ids[j], float(scores[j])) for j in order]
            else:
                raise ValueError(f"Unknown mode {mode}")
        return [Hit(self.chunks[i], s, r + 1) for r, (i, s) in enumerate(ranked)]

    def timed_search(self, query: str, **kw) -> tuple[list[Hit], float]:
        t = time.perf_counter()
        hits = self.search(query, **kw)
        return hits, (time.perf_counter() - t) * 1000
