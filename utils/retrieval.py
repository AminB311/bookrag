"""Hybrid retrieval: Chroma dense + BM25 sparse -> RRF fusion -> cross-encoder rerank.

    query ─┬─> dense  (BGE / Chroma, metadata-filtered server-side via `where`)
           └─> sparse (BM25, metadata post-filtered — BM25 has no native filtering)
                            │
                            └─> RRF fusion (top RERANK_CANDIDATES)
                                     └─> cross-encoder rerank -> top N_FINAL

retrieve() returns the fused/reranked chunks with full provenance (title, source, page,
element_type) for citations. On a retry it merges the first attempt's docs into the
candidate pool before re-fusing -- cumulative context, never less.

`filters` (e.g. {"source": "sec_edgar", "ticker": "AAPL"}) narrows BOTH arms to the same
subset; a list value means "any of" (`$in`).
"""
from __future__ import annotations

import hashlib
import pickle

import chromadb

import config
from utils import rerank as reranker
from utils.embeddings import BGEEmbeddings

_INDEX_FILES = ("bm25.pkl", "bm25_corpus.pkl", "corpus_metadata.pkl")


class IndexMissingError(RuntimeError):
    """The vector store / BM25 index has not been built yet."""


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


# ------------------------------------------------------------------ metadata filters
def build_where(filters: dict | None) -> dict | None:
    """Translate a flat {field: value | [values]} dict into a Chroma `where` clause."""
    if not filters:
        return None
    clauses = []
    for field, value in filters.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple, set)):
            clauses.append({field: {"$in": sorted(str(v) for v in value)}})
        else:
            clauses.append({field: {"$eq": value}})
    if not clauses:
        return None
    # Chroma rejects a bare multi-key dict; >1 condition must be wrapped in $and.
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def matches_filters(meta: dict, filters: dict | None) -> bool:
    """Python-side equivalent of build_where(), used to post-filter BM25 candidates."""
    if not filters:
        return True
    for field, value in filters.items():
        if value is None or value == "" or value == []:
            continue
        actual = meta.get(field)
        if isinstance(value, (list, tuple, set)):
            if str(actual) not in {str(v) for v in value}:
                return False
        elif actual != value:
            return False
    return True


# ------------------------------------------------------------------ RRF
def rrf_fuse(ranked_lists: list[list[dict]], n_final: int, k: int | None = None) -> list[dict]:
    """Reciprocal Rank Fusion: score = Σ 1/(k + rank) over every list a doc appears in.

    Rank-based, so the dense (cosine) and sparse (BM25) score scales never have to be
    reconciled. Docs are deduplicated on their text hash.
    """
    k = config.RRF_K if k is None else k
    agg: dict[str, dict] = {}
    for lst in ranked_lists:
        for rank, item in enumerate(lst, start=1):
            key = _key(item["text"])
            entry = agg.setdefault(key, {"item": item, "rrf": 0.0})
            entry["rrf"] += 1.0 / (k + rank)
    fused = sorted(agg.values(), key=lambda e: e["rrf"], reverse=True)[:n_final]

    results = []
    for e in fused:
        it, m = e["item"], e["item"]["meta"]
        results.append({
            "text": it["text"],
            "title": m.get("title", ""),
            "source": m.get("source", ""),
            "page": m.get("page", ""),
            "element_type": m.get("element_type", "text"),
            "ticker": m.get("ticker", ""),
            "form": m.get("form", ""),
            "rrf_score": round(e["rrf"], 5),
        })
    return results


class RetrieverClient:
    def __init__(self) -> None:
        missing = [f for f in _INDEX_FILES if not (config.CHROMA_DIR / f).exists()]
        if missing or not config.CHROMA_DIR.exists():
            raise IndexMissingError(
                f"No index at {config.CHROMA_DIR} (missing: {', '.join(missing) or 'chroma_db/'}). "
                "Run `python acquire.py` then `python ingest.py` to build it."
            )
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.collection = client.get_collection(config.COLLECTION_NAME)
        self.embedder = BGEEmbeddings()
        self.bm25 = pickle.loads((config.CHROMA_DIR / "bm25.pkl").read_bytes())
        self.corpus = pickle.loads((config.CHROMA_DIR / "bm25_corpus.pkl").read_bytes())
        self.corpus_meta = pickle.loads((config.CHROMA_DIR / "corpus_metadata.pkl").read_bytes())

    # -------------------------------------------------- individual retrievers
    def _dense(self, query: str, n: int, filters: dict | None = None) -> list[dict]:
        emb = self.embedder.embed_query(query)
        kwargs = {
            "query_embeddings": [emb],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }
        where = build_where(filters)
        if where:
            kwargs["where"] = where
        res = self.collection.query(**kwargs)
        if not res.get("documents") or not res["documents"][0]:
            return []
        out = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
        ):
            out.append({"text": doc, "meta": meta, "score": 1.0 - dist})
        return out

    def _sparse(self, query: str, n: int, filters: dict | None = None) -> list[dict]:
        scores = self.bm25.get_scores(query.lower().split())
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break                       # ordered desc: nothing positive left
            if not matches_filters(self.corpus_meta[i], filters):
                continue                    # BM25 can't filter natively -> drop post-hoc
            out.append({"text": self.corpus[i], "meta": self.corpus_meta[i],
                        "score": float(scores[i])})
            if len(out) >= n:
                break
        return out

    def _fuse(self, ranked_lists: list[list[dict]], n_final: int) -> list[dict]:
        return rrf_fuse(ranked_lists, n_final)

    # -------------------------------------------------- facets
    def facets(self) -> dict[str, list[str]]:
        """Distinct values per filterable field, for UI dropdowns."""
        out: dict[str, set] = {f: set() for f in config.FILTERABLE_FIELDS}
        for meta in self.corpus_meta:
            for field in config.FILTERABLE_FIELDS:
                value = meta.get(field)
                if isinstance(value, str) and value.strip():
                    out[field].add(value)
        return {f: sorted(v) for f, v in out.items() if v}

    # -------------------------------------------------- main entry point
    def retrieve(
        self,
        query: str,
        extra_docs: list[dict] | None = None,
        n_dense: int | None = None,
        n_sparse: int | None = None,
        n_final: int | None = None,
        filters: dict | None = None,
    ) -> list[dict]:
        n_dense = n_dense or config.N_DENSE
        n_sparse = n_sparse or config.N_SPARSE
        n_final = n_final or config.N_FINAL

        lists = [
            self._dense(query, n_dense, filters),
            self._sparse(query, n_sparse, filters),
        ]
        if extra_docs:  # retry: fold prior docs in as another ranked list (dedup by fusion)
            lists.append([{"text": d["text"], "meta": d} for d in extra_docs])

        # Fuse wide, then let the cross-encoder pick the survivors. With reranking off the
        # candidate pool collapses to n_final, i.e. exactly the old plain-RRF behaviour.
        n_candidates = max(config.RERANK_CANDIDATES, n_final) if config.RERANK else n_final
        fused = self._fuse(lists, n_candidates)
        return reranker.rerank(query, fused, top_k=n_final)


# Backwards-compatible module-level helper matching the spec signature.
_client: RetrieverClient | None = None


def get_retriever() -> RetrieverClient:
    global _client
    if _client is None:
        _client = RetrieverClient()
    return _client


def reset_retriever() -> None:
    global _client
    _client = None


def retrieve_and_fuse(query: str, n_dense: int = config.N_DENSE,
                      n_sparse: int = config.N_SPARSE, n_final: int = config.N_FINAL,
                      filters: dict | None = None) -> list[dict]:
    return get_retriever().retrieve(query, n_dense=n_dense, n_sparse=n_sparse,
                                    n_final=n_final, filters=filters)
