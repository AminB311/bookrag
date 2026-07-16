"""Shared fixtures.

The whole suite runs offline: no model downloads, no network, no API key. `FakeEncoder`
stands in for the real SentenceTransformer with a deterministic hashed bag-of-words
embedding — crude, but it puts documents that share words near each other, which is all
the retrieval tests need. The Chroma collection and BM25 pickles it builds are the *real*
ones, so filtering and fusion are exercised against the actual stores.
"""
from __future__ import annotations

import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

DIM = 64

# A miniature finance corpus with the same metadata shape ingest.py produces.
DOCS = [
    {
        "text": "Apple Inc reported total net sales of 383 billion dollars for fiscal 2023. "
                "iPhone revenue remains the largest segment of the company.",
        "meta": {"source": "sec_edgar", "title": "Apple Inc (AAPL) 10-K 2023", "ticker": "AAPL",
                 "form": "10-K", "page": 12, "element_type": "text", "doc_type": "sec_edgar"},
    },
    {
        "text": "| Segment | Revenue |\n| --- | --- |\n| iPhone | 200583 |\n| Services | 85200 |",
        "meta": {"source": "sec_edgar", "title": "Apple Inc (AAPL) 10-K 2023", "ticker": "AAPL",
                 "form": "10-K", "page": 30, "element_type": "table", "doc_type": "sec_edgar"},
    },
    {
        "text": "Microsoft Corporation revenue grew driven by Azure cloud services. "
                "Intelligent Cloud is the fastest growing segment of the company.",
        "meta": {"source": "sec_edgar", "title": "Microsoft Corp (MSFT) 10-K 2023", "ticker": "MSFT",
                 "form": "10-K", "page": 8, "element_type": "text", "doc_type": "sec_edgar"},
    },
    {
        "text": "Global economic growth is projected to slow amid tight monetary policy and "
                "elevated inflation across developing economies.",
        "meta": {"source": "worldbank", "title": "Global Economic Prospects", "ticker": "",
                 "form": "", "page": 3, "element_type": "text", "doc_type": "worldbank"},
    },
    {
        "text": "We model asset price volatility with a stochastic volatility process and "
                "estimate portfolio risk under heavy-tailed returns.",
        "meta": {"source": "arxiv_qfin", "title": "Stochastic Volatility Models", "ticker": "",
                 "form": "", "page": 1, "element_type": "text", "doc_type": "arxiv_qfin"},
    },
    {
        "text": "Compound interest is the engine of long-term wealth. Reinvested returns "
                "accumulate faster than simple savings over decades.",
        "meta": {"source": "books", "title": "The Science Of Getting Rich", "ticker": "",
                 "form": "", "page": 44, "element_type": "text", "doc_type": "book"},
    },
]


def _hashed_embedding(text: str) -> list[float]:
    """Deterministic bag-of-words hash embedding, L2-normalised."""
    vec = np.zeros(DIM, dtype=np.float32)
    for word in text.lower().split():
        h = int(hashlib.sha1(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    norm = np.linalg.norm(vec)
    return (vec / norm if norm else vec).tolist()


class FakeEncoder:
    """Stands in for SentenceTransformer. Records every call so asymmetry can be asserted."""

    def __init__(self) -> None:
        self.calls: list = []

    def encode(self, texts, normalize_embeddings=True, **kwargs):
        self.calls.append(texts)
        if isinstance(texts, str):
            return np.array(_hashed_embedding(texts), dtype=np.float32)
        return np.array([_hashed_embedding(t) for t in texts], dtype=np.float32)


@pytest.fixture
def fake_encoder(monkeypatch):
    """Install the fake encoder as the embeddings singleton (no model download)."""
    import utils.embeddings as emb

    enc = FakeEncoder()
    monkeypatch.setattr(emb, "_model", enc)
    return enc


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Every test gets a private .cache dir; caches never leak between tests."""
    from utils import cache

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "CACHE", True)
    monkeypatch.setattr(config, "CACHE_TTL_SECONDS", 86400)
    cache.reset_caches()
    yield
    cache.reset_caches()


@pytest.fixture
def corpus_dir(tmp_path, fake_encoder, monkeypatch):
    """Build a real Chroma collection + BM25 index over DOCS, pointed at by config."""
    import chromadb
    from rank_bm25 import BM25Okapi

    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    monkeypatch.setattr(config, "CHROMA_DIR", chroma_dir)
    monkeypatch.setattr(config, "INGEST_STATE", chroma_dir / "ingest_state.json")

    texts = [d["text"] for d in DOCS]
    metas = [d["meta"] for d in DOCS]

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[f"c{i}" for i in range(len(texts))],
        embeddings=[_hashed_embedding(t) for t in texts],
        documents=texts,
        metadatas=metas,
    )

    bm25 = BM25Okapi([t.lower().split() for t in texts])
    (chroma_dir / "bm25.pkl").write_bytes(pickle.dumps(bm25))
    (chroma_dir / "bm25_corpus.pkl").write_bytes(pickle.dumps(texts))
    (chroma_dir / "corpus_metadata.pkl").write_bytes(pickle.dumps(metas))
    (chroma_dir / "ingest_state.json").write_text('{"documents": 4, "chunks": 6}')

    return chroma_dir


@pytest.fixture
def retriever(corpus_dir, monkeypatch):
    """A RetrieverClient over the fixture corpus, reranking off by default."""
    from utils import rerank, retrieval

    monkeypatch.setattr(config, "RERANK", False)
    rerank.reset()
    retrieval.reset_retriever()
    client = retrieval.RetrieverClient()
    yield client
    retrieval.reset_retriever()


@pytest.fixture
def mock_llm(monkeypatch):
    """Force the mock model everywhere, with the artificial latency removed."""
    import pipeline
    from utils.llm import MockChat

    monkeypatch.setattr(config, "MOCK_LLM", True)
    monkeypatch.setattr(
        pipeline, "make_llm",
        lambda model, temperature=0.2: MockChat(model=model, latency=0.0, token_delay=0.0),
    )
