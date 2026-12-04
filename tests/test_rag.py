"""Fast unit tests. A hashing 'embedder' stands in for MiniLM so no model download is needed."""
import numpy as np
import pytest

from src.rag import retriever as R
from src.rag.evaluate_generation import strip_citations, token_f1
from src.rag.generate import NOT_FOUND, SYSTEM, build_prompt, cited_passages
from src.rag.ingest import chunk_documents, split_text
from src.rag.retriever import Chunk, HybridRetriever


class FakeEmbedder:
    """Bag-of-words hashed into 64 dims, L2-normalised: similar text -> similar vectors."""

    def encode(self, texts, normalize_embeddings=True, **_):
        out = np.zeros((len(texts), 64), dtype="float32")
        for i, t in enumerate(texts):
            for tok in R.tokenize(t):
                out[i, hash(tok) % 64] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def retriever(monkeypatch):
    monkeypatch.setitem(R._MODELS, "embed", FakeEmbedder())
    chunks = [
        Chunk("a", "The Normans were descended from Norse raiders who settled in Normandy."),
        Chunk("b", "Photosynthesis lets plants turn sunlight, water and carbon dioxide into oxygen."),
        Chunk("c", "Super Bowl 50 was broadcast in the United States by CBS."),
        Chunk("d", "The Amazon rainforest covers much of the Amazon basin in South America."),
    ]
    return HybridRetriever(chunks)


def test_tokenize_drops_stopwords_and_punctuation():
    assert R.tokenize("What is the Amazon, really?") == ["amazon", "really"]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_each_mode_finds_the_right_passage(retriever, mode):
    hits = retriever.search("Who broadcast Super Bowl 50?", k=2, mode=mode)
    assert hits[0].chunk.id == "c"
    assert [h.rank for h in hits] == [1, 2]


def test_numpy_fallback_matches_faiss(retriever):
    q = "plants oxygen sunlight"
    with_index = retriever.dense_search(q, 3)
    retriever.index = None
    assert retriever.dense_search(q, 3)[0][0] == with_index[0][0]


def test_rrf_rewards_agreement():
    fused = HybridRetriever.rrf([[(1, 9.0), (2, 5.0)], [(2, 0.9), (3, 0.5)]], k=3)
    assert fused[0][0] == 2  # ranked by both retrievers, so it wins


def test_rejects_empty_corpus_and_mismatched_embeddings():
    with pytest.raises(ValueError):
        HybridRetriever([])
    with pytest.raises(ValueError):
        HybridRetriever([Chunk("x", "text")], embeddings=np.zeros((2, 4)))


def test_split_text_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c) <= 450 for c in chunks)
    assert chunks[0][-20:] in chunks[1]  # overlap carries context across the boundary


def test_split_text_handles_empty_and_unpunctuated_text():
    assert split_text("   ") == []
    assert all(len(c) <= 1350 for c in split_text("x" * 5000, size=900, overlap=100))


def test_chunk_documents_labels_sources():
    chunks = chunk_documents([("notes.txt", b"First paragraph.\n\nSecond paragraph.")], size=20, overlap=0)
    assert [c.source for c in chunks] == ["notes.txt", "notes.txt"]
    assert chunks[1].id == "notes.txt#1"


def test_prompt_numbers_passages_and_parses_citations(retriever):
    hits = retriever.search("Normans", k=2, mode="bm25")
    prompt = build_prompt("Who were the Normans?", hits)
    assert "[1]" in prompt and "[2]" in prompt and "Question: Who were the Normans?" in prompt
    assert NOT_FOUND in SYSTEM
    assert cited_passages("Norse raiders [1], later Normandy [3][1].") == [1, 3]
    assert cited_passages("Norman French 【4】 and 【 2 】.") == [2, 4]  # gpt-oss citation style


def test_squad_style_scoring():
    # 'the' is dropped -> 4 tokens, 1 shared: P=1/4, R=1 -> F1=0.4
    assert token_f1(strip_citations("The Normans came from Norway [1]"), "Norway") == pytest.approx(0.4)
    assert token_f1("CBS", "CBS") == 1.0
    assert token_f1("no overlap", "CBS") == 0.0
    assert strip_citations("Answer [2] here [10].") == "Answer  here ."
