"""Grounded answer generation with citations, using an LLM served by Groq."""
from __future__ import annotations

import os
import re

from .retriever import Hit

# Groq retired Llama 3.3 70B on free/developer tiers (Aug 2026); gpt-oss-120b is its recommended replacement.
# Override with the GROQ_MODEL env var / Streamlit secret when Groq's model list changes.
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
NOT_FOUND = "I could not find the answer in the provided documents."

SYSTEM = f"""You answer questions using ONLY the numbered context passages.
Rules:
- Cite every claim with the passage number in square brackets, e.g. [2].
- If the passages do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: at most 3 sentences. Do not use outside knowledge."""


def build_prompt(question: str, hits: list[Hit]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] (source: {h.chunk.source})\n{h.chunk.text}" for i, h in enumerate(hits))
    return f"Context passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"


_CITE_ALT = re.compile(r"[【［]\s*(\d+)\s*[】］]")  # some models (gpt-oss) cite as 【4】


def normalize_citations(answer: str) -> str:
    """Rewrite full-width citation brackets as plain [n] so they display and parse consistently."""
    return _CITE_ALT.sub(r"[\1]", answer)


def cited_passages(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", normalize_citations(answer))})


def answer(question: str, hits: list[Hit], api_key: str | None = None,
           model: str = DEFAULT_MODEL, temperature: float = 0.0) -> str:
    from groq import Groq

    client = Groq(api_key=api_key or os.environ["GROQ_API_KEY"])
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        # gpt-oss is a reasoning model: its hidden reasoning counts toward max_tokens, so leave headroom
        max_tokens=1024,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": build_prompt(question, hits)}],
        extra_body={"reasoning_effort": "low"} if "gpt-oss" in model else None,
    )
    return normalize_citations((resp.choices[0].message.content or "").strip()) or NOT_FOUND
