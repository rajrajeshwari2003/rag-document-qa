"""Evaluate retrieval quality on the SQuAD-based benchmark (no API key needed).

Metrics per retriever: Recall@1/3/5/10 (gold passage in top-k), MRR@10, mean latency.
Run:  python -m src.rag.evaluate
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import OUT as BENCH, load_jsonl
from .retriever import Chunk, HybridRetriever

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
MODES = {
    "BM25 (keyword)": "bm25",
    "Dense (MiniLM vectors)": "dense",
    "Hybrid (RRF)": "hybrid",
    "Hybrid + cross-encoder rerank": "hybrid_rerank",
}
KS = (1, 3, 5, 10)


def load_corpus() -> list[Chunk]:
    return [Chunk(id=p["id"], text=p["text"], source=p["title"]) for p in load_jsonl(BENCH / "passages.jsonl")]


def evaluate(retriever: HybridRetriever, questions: list[dict]) -> pd.DataFrame:
    rows = []
    for label, mode in MODES.items():
        ranks, latencies = [], []
        for q in questions:
            hits, ms = retriever.timed_search(q["question"], k=10, mode=mode)
            ids = [h.chunk.id for h in hits]
            ranks.append(ids.index(q["passage_id"]) + 1 if q["passage_id"] in ids else None)
            latencies.append(ms)
        r = np.array([x if x else 0 for x in ranks])
        row = {"retriever": label}
        for k in KS:
            row[f"recall@{k}"] = round(float(np.mean((r > 0) & (r <= k))), 4)
        row["mrr@10"] = round(float(np.mean([1 / x if x else 0 for x in ranks])), 4)
        row["latency_ms"] = round(float(np.median(latencies)), 1)
        rows.append(row)
        print(row)
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(KS))
    w = 0.2
    colors = ["#94a3b8", "#60a5fa", "#818cf8", "#4f46e5"]
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[f"recall@{k}"] for k in KS]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=row["retriever"], color=colors[i])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=6, padding=1)
    ax.set_xticks(x, [f"Recall@{k}" for k in KS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share of questions where the right passage was retrieved")
    ax.set_title("Retrieval accuracy: 500 questions, 1,204 passages")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS / "retrieval_recall.png", dpi=150)
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    questions = load_jsonl(BENCH / "questions.jsonl")
    retriever = HybridRetriever(load_corpus())
    np.save(BENCH / "passage_embeddings.npy", retriever.embeddings)  # lets the demo app start fast
    df = evaluate(retriever, questions)
    df.to_csv(REPORTS / "retrieval_eval.csv", index=False)
    (REPORTS / "retrieval_eval.json").write_text(json.dumps(
        {"n_questions": len(questions), "n_passages": len(retriever.chunks),
         "results": df.to_dict(orient="records")}, indent=2))
    plot(df)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
