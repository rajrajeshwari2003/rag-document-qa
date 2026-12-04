"""Evaluate end-to-end answers with an LLM (needs GROQ_API_KEY in the environment).

Answerable questions:   SQuAD token-F1 and exact match vs. gold answers, and how often
                        the answer cites the passage that really contains the answer.
Unanswerable questions: abstention rate, i.e. how often the model correctly says it can't
                        find the answer instead of making something up.
Run:  python -m src.rag.evaluate_generation --n 100
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import string
import time

from .dataset import OUT as BENCH, load_jsonl
from .evaluate import REPORTS, load_corpus
from .generate import NOT_FOUND, answer, cited_passages
from .retriever import HybridRetriever


def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def strip_citations(text: str) -> str:
    return re.sub(r"\[\d+\]", "", text)


def main(n: int, n_unanswerable: int, pause: float) -> None:
    retriever = HybridRetriever(load_corpus())
    qs = load_jsonl(BENCH / "questions.jsonl")[:n]
    uq = load_jsonl(BENCH / "unanswerable.jsonl")[:n_unanswerable]

    f1s, ems, cite_ok, false_abstain = [], [], [], 0
    for q in qs:
        hits = retriever.search(q["question"], k=5)
        a = answer(q["question"], hits)
        clean = strip_citations(a)
        if NOT_FOUND.lower()[:20] in a.lower():
            false_abstain += 1
        # Answers are full sentences, so score F1 against the best gold span (EM = gold span contained)
        f1s.append(max(token_f1(clean, g) for g in q["answers"]))
        ems.append(any(_norm(g) in _norm(clean) for g in q["answers"]))
        gold_pos = [i + 1 for i, h in enumerate(hits) if h.chunk.id == q["passage_id"]]
        cite_ok.append(bool(gold_pos) and gold_pos[0] in cited_passages(a))
        time.sleep(pause)

    abstained = 0
    for q in uq:
        a = answer(q["question"], retriever.search(q["question"], k=5))
        abstained += NOT_FOUND.lower()[:20] in a.lower()
        time.sleep(pause)

    result = {
        "n_answerable": len(qs),
        "answer_contains_gold": round(sum(ems) / len(ems), 4),
        "token_f1": round(sum(f1s) / len(f1s), 4),
        "cites_gold_passage": round(sum(cite_ok) / len(cite_ok), 4),
        "false_abstention_rate": round(false_abstain / len(qs), 4),
        "n_unanswerable": len(uq),
        "correct_abstention_rate": round(abstained / max(len(uq), 1), 4),
    }
    (REPORTS / "generation_eval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--n-unanswerable", type=int, default=50)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between calls (free-tier rate limits)")
    a = ap.parse_args()
    main(a.n, a.n_unanswerable, a.pause)
