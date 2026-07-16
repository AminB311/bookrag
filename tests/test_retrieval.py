"""RRF fusion maths, metadata filtering (dense + sparse), and end-to-end hybrid retrieval."""
from __future__ import annotations

import pytest

import config
from utils.retrieval import (
    IndexMissingError,
    RetrieverClient,
    build_where,
    matches_filters,
    rrf_fuse,
)


def _doc(text, **meta):
    meta.setdefault("title", text[:10])
    return {"text": text, "meta": meta}


# ------------------------------------------------------------------ RRF maths
def test_rrf_score_is_the_sum_of_reciprocal_ranks():
    dense = [_doc("A"), _doc("B")]
    sparse = [_doc("B"), _doc("C")]

    fused = rrf_fuse([dense, sparse], n_final=3, k=60)
    scores = {f["text"]: f["rrf_score"] for f in fused}

    # B is rank 2 in dense and rank 1 in sparse; A only rank 1 in dense.
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-5)
    assert scores["A"] == pytest.approx(1 / 61, abs=1e-5)
    assert scores["C"] == pytest.approx(1 / 62, abs=1e-5)


def test_rrf_rewards_agreement_over_any_single_ranking():
    """A doc both retrievers like beats a doc only one retriever ranks first."""
    dense = [_doc("only-dense-top"), _doc("agreed")]
    sparse = [_doc("only-sparse-top"), _doc("agreed")]

    fused = rrf_fuse([dense, sparse], n_final=3)

    assert fused[0]["text"] == "agreed"


def test_rrf_deduplicates_identical_text_across_lists():
    fused = rrf_fuse([[_doc("same")], [_doc("same")]], n_final=5)

    assert len(fused) == 1
    assert fused[0]["rrf_score"] == pytest.approx(2 / 61, abs=1e-5)


def test_rrf_respects_n_final_and_sorts_descending():
    lists = [[_doc(c) for c in "ABCDEFG"]]

    fused = rrf_fuse(lists, n_final=3)

    assert len(fused) == 3
    scores = [f["rrf_score"] for f in fused]
    assert scores == sorted(scores, reverse=True)
    assert [f["text"] for f in fused] == ["A", "B", "C"]


def test_rrf_carries_provenance_through():
    fused = rrf_fuse([[_doc("t", title="Apple 10-K", source="sec_edgar",
                            page=12, element_type="table", ticker="AAPL", form="10-K")]],
                     n_final=1)

    assert fused[0]["title"] == "Apple 10-K"
    assert fused[0]["source"] == "sec_edgar"
    assert fused[0]["page"] == 12
    assert fused[0]["element_type"] == "table"
    assert fused[0]["ticker"] == "AAPL"


def test_rrf_k_dampens_top_rank_dominance():
    lists = [[_doc("A"), _doc("B")]]

    small_k = rrf_fuse(lists, n_final=2, k=1)
    large_k = rrf_fuse(lists, n_final=2, k=1000)

    gap_small = small_k[0]["rrf_score"] - small_k[1]["rrf_score"]
    gap_large = large_k[0]["rrf_score"] - large_k[1]["rrf_score"]
    assert gap_small > gap_large


# ------------------------------------------------------------------ filter translation
def test_build_where_single_field_is_a_bare_clause():
    assert build_where({"ticker": "AAPL"}) == {"ticker": {"$eq": "AAPL"}}


def test_build_where_multiple_fields_are_wrapped_in_and():
    where = build_where({"source": "sec_edgar", "ticker": "AAPL"})

    assert "$and" in where, "Chroma rejects a bare multi-key dict"
    assert {"source": {"$eq": "sec_edgar"}} in where["$and"]
    assert {"ticker": {"$eq": "AAPL"}} in where["$and"]


def test_build_where_list_becomes_in():
    assert build_where({"ticker": ["AAPL", "MSFT"]}) == {"ticker": {"$in": ["AAPL", "MSFT"]}}


def test_build_where_ignores_empty_values():
    assert build_where({}) is None
    assert build_where(None) is None
    assert build_where({"ticker": "", "form": None, "source": []}) is None


def test_matches_filters_mirrors_build_where():
    meta = {"source": "sec_edgar", "ticker": "AAPL", "form": "10-K"}

    assert matches_filters(meta, None)
    assert matches_filters(meta, {"ticker": "AAPL"})
    assert matches_filters(meta, {"source": "sec_edgar", "ticker": "AAPL"})
    assert matches_filters(meta, {"ticker": ["AAPL", "MSFT"]})
    assert not matches_filters(meta, {"ticker": "MSFT"})
    assert not matches_filters(meta, {"source": "sec_edgar", "ticker": "MSFT"})
    assert not matches_filters(meta, {"ticker": ["MSFT", "NVDA"]})


# ------------------------------------------------------------------ end-to-end
def test_hybrid_retrieval_finds_the_relevant_chunk(retriever):
    docs = retriever.retrieve("compound interest long-term wealth")

    assert docs
    assert any("compound interest" in d["text"].lower() for d in docs)


def test_filter_by_ticker_excludes_every_other_issuer(retriever):
    docs = retriever.retrieve("revenue segment", filters={"ticker": "AAPL"})

    assert docs, "filtering must not empty a satisfiable query"
    assert all(d["ticker"] == "AAPL" for d in docs)
    assert not any("Microsoft" in d["text"] for d in docs)


def test_filter_by_source_restricts_both_arms(retriever):
    """Both the dense (Chroma `where`) and sparse (post-filter) arms must obey the filter."""
    query = "economic growth revenue volatility"

    dense = retriever._dense(query, n=10, filters={"source": "worldbank"})
    sparse = retriever._sparse(query, n=10, filters={"source": "worldbank"})

    assert dense and sparse, "the fixture corpus has a matching worldbank chunk"
    assert all(d["meta"]["source"] == "worldbank" for d in dense)
    assert all(d["meta"]["source"] == "worldbank" for d in sparse)


def test_unfiltered_sparse_would_have_returned_other_sources(retriever):
    """Guards the test above from passing vacuously."""
    unfiltered = retriever._sparse("economic growth revenue volatility", n=10)

    assert {d["meta"]["source"] for d in unfiltered} - {"worldbank"}


def test_filter_on_element_type_returns_only_tables(retriever):
    docs = retriever.retrieve("iPhone segment revenue", filters={"element_type": "table"})

    assert docs
    assert all(d["element_type"] == "table" for d in docs)


def test_filter_with_no_matches_returns_empty_not_wrong_docs(retriever):
    docs = retriever.retrieve("revenue", filters={"ticker": "NOSUCHTICKER"})

    assert docs == []


def test_multi_field_filter_intersects(retriever):
    docs = retriever.retrieve("revenue", filters={"source": "sec_edgar", "ticker": "MSFT"})

    assert docs
    assert all(d["source"] == "sec_edgar" and d["ticker"] == "MSFT" for d in docs)


def test_retry_folds_the_first_attempt_docs_back_in(retriever):
    first = retriever.retrieve("compound interest")
    again = retriever.retrieve("unrelated gibberish xyzzy", extra_docs=first)

    assert any(d["text"] == first[0]["text"] for d in again), "cumulative context, never less"


def test_facets_expose_distinct_filterable_values(retriever):
    facets = retriever.facets()

    assert set(facets["source"]) == {"sec_edgar", "worldbank", "arxiv_qfin", "books"}
    assert set(facets["ticker"]) == {"AAPL", "MSFT"}
    assert "10-K" in facets["form"]
    assert set(facets["element_type"]) == {"text", "table"}
    assert all(f in config.FILTERABLE_FIELDS for f in facets)


def test_missing_index_raises_an_actionable_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "nope")

    with pytest.raises(IndexMissingError, match="ingest.py"):
        RetrieverClient()
