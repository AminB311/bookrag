"""BGE is asymmetric: the query gets an instruction prefix, passages must not.

Getting this backwards silently degrades every retrieval in the system, so it is
asserted directly rather than inferred from downstream scores.
"""
from __future__ import annotations

import config
from utils import cache
from utils.embeddings import QUERY_PREFIX, BGEEmbeddings


def test_query_gets_the_bge_prefix(fake_encoder):
    BGEEmbeddings().embed_query("what is compound interest")

    assert fake_encoder.calls == [QUERY_PREFIX + "what is compound interest"]


def test_passages_are_embedded_raw(fake_encoder):
    passages = ["compound interest grows wealth", "diversification lowers risk"]
    BGEEmbeddings().embed_passages(passages)

    assert fake_encoder.calls == [passages]
    for call in fake_encoder.calls:
        assert all(not p.startswith(QUERY_PREFIX) for p in call), "passages must NOT be prefixed"


def test_query_and_passage_paths_produce_different_vectors(fake_encoder):
    e = BGEEmbeddings()
    text = "compound interest"

    q = e.embed_query(text)
    p = e.embed_passages([text])[0]

    assert q != p, "the prefix must actually change the query vector"
    assert len(q) == len(p)


def test_chroma_embedding_function_interface_uses_the_passage_path(fake_encoder):
    e = BGEEmbeddings()
    e(["a passage about markets"])

    assert fake_encoder.calls == [["a passage about markets"]]
    assert BGEEmbeddings.name() == "bge-small-en-v1.5"


def test_query_embeddings_are_cached(fake_encoder):
    e = BGEEmbeddings()

    first = e.embed_query("global economic growth")
    assert len(fake_encoder.calls) == 1

    second = e.embed_query("global economic growth")
    assert second == first
    assert len(fake_encoder.calls) == 1, "a repeated query must not re-run the encoder"

    e.embed_query("a different question")
    assert len(fake_encoder.calls) == 2


def test_cache_disabled_always_recomputes(fake_encoder, monkeypatch):
    monkeypatch.setattr(config, "CACHE", False)
    cache.reset_caches()
    e = BGEEmbeddings()

    e.embed_query("same question")
    e.embed_query("same question")

    assert len(fake_encoder.calls) == 2


def test_embedding_cache_key_is_model_scoped(monkeypatch):
    k1 = cache.embedding_key("q", model="BAAI/bge-small-en-v1.5")
    k2 = cache.embedding_key("q", model="BAAI/bge-large-en-v1.5")

    assert k1 != k2, "switching embed models must not serve the old vectors"
