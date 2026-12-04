"""Build a labelled retrieval benchmark from the SQuAD v2.0 dev set.

Corpus  = every paragraph in the dev set (1,204 passages from 35 Wikipedia articles).
Queries = answerable questions, each labelled with the one passage that contains its answer.
Many passages come from the same article, so the retriever must separate close neighbours.
Unanswerable questions are kept separately to test whether the generator says "I don't know".

Run:  python -m src.rag.dataset
"""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "squad_dev_v2.json"
OUT = ROOT / "data" / "benchmark"
SEED = 42


def build(n_answerable: int = 500, n_unanswerable: int = 100) -> dict:
    squad = json.loads(RAW.read_text(encoding="utf-8"))["data"]
    passages, answerable, unanswerable = [], [], []
    for article in squad:
        title = article["title"].replace("_", " ")
        for i, para in enumerate(article["paragraphs"]):
            pid = f"{title}#{i}"
            passages.append({"id": pid, "title": title, "text": para["context"]})
            for qa in para["qas"]:
                if qa["is_impossible"]:
                    unanswerable.append({"question": qa["question"], "passage_id": pid})
                else:
                    answers = sorted({a["text"] for a in qa["answers"]})
                    answerable.append({"question": qa["question"], "passage_id": pid, "answers": answers})

    rng = random.Random(SEED)
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "passages.jsonl": passages,
        "questions.jsonl": answerable[:n_answerable],
        "unanswerable.jsonl": unanswerable[:n_unanswerable],
    }
    for name, rows in files.items():
        with open(OUT / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {"passages": len(passages), "articles": len(squad),
             "questions": len(files["questions.jsonl"]), "unanswerable": len(files["unanswerable.jsonl"])}
    print(stats)
    return stats


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    build()
