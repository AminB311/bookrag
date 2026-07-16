"""Cross-encoder reranking — the precision stage after RRF fusion.

RRF fuses two *rankings*; it never looks at the query and a chunk together. A cross-encoder
does exactly that: it reads (query, chunk) as one sequence and scores true relevance. So the
pipeline is  dense + BM25 -> RRF (recall, cheap, top ~20) -> cross-encoder (precision, top 5).

The model is lazily loaded once and is entirely optional: if it cannot be loaded (offline,
no torch, model not cached) we warn ONCE and hand back the RRF order untouched. A reranker
failure must never fail a query.
"""
from __future__ import annotations

import threading

import config

_model = None
_load_failed = False
_warned = False
_lock = threading.Lock()


def _warn_once(msg: str) -> None:
    global _warned
    if not _warned:
        _warned = True
        print(f"[rerank] {msg} — falling back to RRF order.")


def _get_model():
    """Lazy singleton CrossEncoder, or None if it can't be loaded."""
    global _model, _load_failed
    if _load_failed:
        return None
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        if _load_failed:
            return None
        try:
            from sentence_transformers import CrossEncoder

            _model = CrossEncoder(config.RERANK_MODEL, max_length=512)
        except Exception as e:  # noqa: BLE001 - offline / no torch / bad model name
            _load_failed = True
            _warn_once(f"could not load '{config.RERANK_MODEL}' ({type(e).__name__}: {e})")
            return None
    return _model


def available() -> bool:
    """True if reranking is enabled AND the model actually loads."""
    return bool(config.RERANK) and _get_model() is not None


def reset() -> None:
    """Forget the loaded model + warning latch (tests, or after changing the model)."""
    global _model, _load_failed, _warned
    with _lock:
        _model = None
        _load_failed = False
        _warned = False


def rerank(query: str, docs: list[dict], top_k: int | None = None) -> list[dict]:
    """Re-order `docs` by cross-encoder relevance to `query` and return the top_k.

    Each doc must have a "text" key. Survivors gain a "rerank_score". If reranking is
    disabled or unavailable, the input order (i.e. RRF order) is preserved.
    """
    top_k = len(docs) if top_k is None else top_k
    if not docs or not config.RERANK:
        return docs[:top_k]

    model = _get_model()
    if model is None:
        return docs[:top_k]

    try:
        scores = model.predict(
            [(query, d.get("text", "")) for d in docs],
            show_progress_bar=False,
        )
    except Exception as e:  # noqa: BLE001 - scoring blew up; the answer still matters more
        _warn_once(f"scoring failed ({type(e).__name__}: {e})")
        return docs[:top_k]

    scored = []
    for doc, score in zip(docs, scores, strict=True):
        d = dict(doc)
        d["rerank_score"] = round(float(score), 5)
        scored.append(d)
    scored.sort(key=lambda d: d["rerank_score"], reverse=True)
    return scored[:top_k]
