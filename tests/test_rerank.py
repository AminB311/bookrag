"""The cross-encoder must improve ordering when it loads — and be invisible when it doesn't.

The fallback path is the important one: users run this offline, on machines without torch,
behind proxies. A reranker that cannot load must degrade to RRF order, not raise.
"""
from __future__ import annotations

import config
from utils import rerank


class StubCrossEncoder:
    """Scores a pair by word overlap between query and passage."""

    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.calls = 0

    def predict(self, pairs, **kwargs):
        self.calls += 1
        scores = []
        for query, text in pairs:
            q, t = set(query.lower().split()), set(text.lower().split())
            scores.append(len(q & t) / (len(q) or 1))
        return scores


def _docs():
    return [
        {"text": "unrelated boilerplate about shipping logistics", "rrf_score": 0.9},
        {"text": "compound interest grows wealth over decades", "rrf_score": 0.8},
        {"text": "another irrelevant paragraph", "rrf_score": 0.7},
    ]


def _install_stub(monkeypatch):
    import sentence_transformers

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", StubCrossEncoder)
    rerank.reset()


def test_reranker_promotes_the_relevant_doc_above_the_rrf_winner(monkeypatch):
    monkeypatch.setattr(config, "RERANK", True)
    _install_stub(monkeypatch)

    out = rerank.rerank("compound interest wealth", _docs(), top_k=2)

    assert out[0]["text"].startswith("compound interest"), "RRF had this 2nd; the CE must lift it"
    assert len(out) == 2
    assert out[0]["rerank_score"] > out[1]["rerank_score"]


def test_rerank_scores_are_attached_and_input_is_not_mutated(monkeypatch):
    monkeypatch.setattr(config, "RERANK", True)
    _install_stub(monkeypatch)
    docs = _docs()

    out = rerank.rerank("compound interest", docs)

    assert all("rerank_score" in d for d in out)
    assert all("rerank_score" not in d for d in docs), "must not mutate the caller's list"
    assert all("rrf_score" in d for d in out), "RRF provenance survives reranking"


def test_disabled_reranker_is_a_passthrough_that_never_loads_a_model(monkeypatch):
    monkeypatch.setattr(config, "RERANK", False)
    loaded = []
    monkeypatch.setattr(rerank, "_get_model", lambda: loaded.append(1))
    docs = _docs()

    out = rerank.rerank("compound interest", docs, top_k=2)

    assert [d["text"] for d in out] == [d["text"] for d in docs[:2]], "RRF order preserved"
    assert not loaded, "a disabled reranker must not touch the model"
    assert not rerank.available()


def test_unloadable_model_falls_back_to_rrf_order_without_raising(monkeypatch, capsys):
    monkeypatch.setattr(config, "RERANK", True)
    monkeypatch.setattr(config, "RERANK_MODEL", "definitely/not-a-real-model-xyz")

    def boom(*a, **kw):
        raise OSError("offline: cannot reach the model hub")

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", boom)
    rerank.reset()
    docs = _docs()

    out = rerank.rerank("compound interest", docs, top_k=2)

    assert [d["text"] for d in out] == [d["text"] for d in docs[:2]], "falls back to RRF order"
    assert not rerank.available()
    assert "falling back to RRF" in capsys.readouterr().out


def test_load_failure_warns_only_once(monkeypatch, capsys):
    monkeypatch.setattr(config, "RERANK", True)

    def boom(*a, **kw):
        raise OSError("offline")

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", boom)
    rerank.reset()

    for _ in range(5):
        rerank.rerank("q", _docs())

    assert capsys.readouterr().out.count("falling back to RRF") == 1, "warn once, not per query"


def test_scoring_failure_also_degrades_gracefully(monkeypatch):
    monkeypatch.setattr(config, "RERANK", True)

    class Exploding(StubCrossEncoder):
        def predict(self, pairs, **kwargs):
            raise RuntimeError("CUDA out of memory")

    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", Exploding)
    rerank.reset()
    docs = _docs()

    out = rerank.rerank("compound interest", docs, top_k=2)

    assert [d["text"] for d in out] == [d["text"] for d in docs[:2]]


def test_model_is_loaded_once_and_reused(monkeypatch):
    monkeypatch.setattr(config, "RERANK", True)
    _install_stub(monkeypatch)

    rerank.rerank("q one", _docs())
    model = rerank._get_model()
    rerank.rerank("q two", _docs())

    assert rerank._get_model() is model, "lazy singleton, not reloaded per query"
    assert model.calls == 2, "one predict() per rerank() call, on the same instance"


def test_empty_candidate_list_is_safe(monkeypatch):
    monkeypatch.setattr(config, "RERANK", True)
    _install_stub(monkeypatch)

    assert rerank.rerank("q", [], top_k=5) == []


def test_retrieval_pipeline_reranks_after_rrf(retriever, monkeypatch):
    """The integration point: RRF hands over candidates, the CE picks the final N."""
    monkeypatch.setattr(config, "RERANK", True)
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 20)
    monkeypatch.setattr(config, "N_FINAL", 2)
    _install_stub(monkeypatch)

    docs = retriever.retrieve("compound interest wealth")

    assert len(docs) == 2, "N_FINAL survivors, not RERANK_CANDIDATES"
    assert all("rerank_score" in d for d in docs)
    assert "compound interest" in docs[0]["text"].lower()
