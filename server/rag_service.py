"""Runs the LangGraph pipeline and turns it into a live event stream for the UI.

Emits, in real time:
  cache_hit, node_start / node_end (per-node duration + a human summary), answer_reset,
  token (the model's *actual* tokens, forwarded as they are produced), sources, trace,
  done | error.

Token streaming is genuine: the graph is driven with stream_mode=["updates", "messages"],
so LangGraph hands back every AIMessageChunk the generate / general_answer nodes produce,
tagged with the node that produced it. Nothing is re-chunked after the fact.

The active-node inference mirrors the pipeline's edges so the flowchart lights up correctly
through conditional routes and the retry loop.
"""
from __future__ import annotations

import time

import config
from utils import cache

_ANSWER_NODES = ("generate", "general_answer")

_graph = None


def get_graph():
    global _graph
    if _graph is None:
        from pipeline import build_graph
        _graph = build_graph()
    return _graph


def warmup() -> None:
    get_graph()


def reset_graph() -> None:
    global _graph
    _graph = None


def _next_node(node: str, s: dict) -> str | None:
    if node == "rewrite_and_route":
        return "general_answer" if s.get("route") == "general" else "retrieve"
    if node == "retrieve":
        return "generate"
    if node == "generate":
        return "evaluate_grounding"
    if node == "evaluate_grounding":
        return "build_final_answer" if (s.get("is_grounded") or s.get("retry_count", 0) >= 1) else "expand_query"
    if node == "expand_query":
        return "retrieve"
    if node == "general_answer":
        return "build_final_answer"
    return None


def _summary(node: str, s: dict) -> str:
    if node == "rewrite_and_route":
        return f"route → {s.get('route', '?')} · rewrote query"
    if node == "retrieve":
        n = len(s.get("retrieved_docs", []))
        stage = "dense + BM25 → RRF → cross-encoder" if config.RERANK else "dense + BM25 → RRF"
        return f"{n} excerpts ({stage})"
    if node == "generate":
        return f"drafted {len(s.get('generated_answer', ''))} chars from excerpts"
    if node == "evaluate_grounding":
        g = s.get("is_grounded")
        return f"{'✓ grounded' if g else '✗ unverified'} · {s.get('grounding_reason', '')[:60]}"
    if node == "expand_query":
        return "expanded query, retrying retrieval"
    if node == "general_answer":
        return "conversational reply drafted"
    if node == "build_final_answer":
        return f"{len(s.get('sources', []))} sources attached"
    return ""


def _trace_of(state: dict) -> dict:
    return {
        "route": state.get("route", "rag"),
        "rewritten_query": state.get("rewritten_query", ""),
        "retry_count": state.get("retry_count", 0),
        "is_grounded": state.get("is_grounded"),
        "grounding_reason": state.get("grounding_reason", ""),
    }


async def run_stream(query: str, context: list[dict], filters: dict | None = None):
    """Yield SSE-shaped dicts for one question. Never raises: failures become `error` events."""
    try:
        graph = get_graph()
    except Exception as e:  # noqa: BLE001 - most often: the index hasn't been built yet
        yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        return

    # Only cache context-free questions: an answer that used conversation history cannot be
    # keyed by (query, filters) alone without risking a wrong hit in a different chat.
    answers = cache.answer_cache()
    key = cache.answer_key(query, filters) if not context else None
    if key:
        hit = answers.get(key)
        if hit:
            yield {"type": "cache_hit", "key": key[:12],
                   "age_hint": "answer served from cache"}
            yield {"type": "sources", "sources": hit.get("sources", [])}
            yield {"type": "trace", "trace": hit.get("trace", {})}
            yield {"type": "token", "text": hit.get("answer", "")}
            yield {"type": "done", "answer": hit.get("answer", ""),
                   "sources": hit.get("sources", []), "trace": hit.get("trace", {}),
                   "cached": True}
            return

    state: dict = {}
    t_prev = time.perf_counter()
    pending_reset = False        # a fresh draft has begun; clear the UI buffer on its 1st token

    yield {"type": "node_start", "node": "rewrite_and_route"}
    try:
        inputs = {"raw_query": query, "chat_context": context, "filters": filters or {}}
        async for mode, payload in graph.astream(inputs, stream_mode=["updates", "messages"]):
            if mode == "messages":
                chunk, meta = payload
                if meta.get("langgraph_node") not in _ANSWER_NODES:
                    continue                       # ignore router / fact-checker tokens
                text = getattr(chunk, "content", "")
                if not isinstance(text, str) or not text:
                    continue
                if pending_reset:                  # the retry loop drafts an answer twice
                    pending_reset = False
                    yield {"type": "answer_reset"}
                yield {"type": "token", "text": text}
                continue

            for node, delta in payload.items():
                if not isinstance(delta, dict):
                    continue
                now = time.perf_counter()
                dur_ms = int((now - t_prev) * 1000)
                t_prev = now
                state.update(delta)
                yield {"type": "node_end", "node": node,
                       "dur_ms": dur_ms, "summary": _summary(node, state)}
                nxt = _next_node(node, state)
                if nxt:
                    if nxt in _ANSWER_NODES:
                        pending_reset = True
                    yield {"type": "node_start", "node": nxt}
    except Exception as e:  # noqa: BLE001
        yield {"type": "error", "message": f"{type(e).__name__}: {e}"}
        return

    answer = state.get("final_answer") or state.get("generated_answer") or "_No answer produced._"
    sources = state.get("sources", [])
    trace = _trace_of(state)

    yield {"type": "sources", "sources": sources}
    yield {"type": "trace", "trace": trace}

    if key and state.get("final_answer"):
        answers.set(key, {"answer": answer, "sources": sources, "trace": trace})

    yield {"type": "done", "answer": answer, "sources": sources, "trace": trace,
           "cached": False}
