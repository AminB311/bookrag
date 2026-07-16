"""Full LangGraph smoke tests under the mock LLM — no API key, no network."""
from __future__ import annotations

import pytest

import config
from utils.llm import MockChat, parse_json


@pytest.fixture
def graph(corpus_dir, mock_llm, monkeypatch):
    from utils import rerank, retrieval

    monkeypatch.setattr(config, "RERANK", False)
    rerank.reset()
    retrieval.reset_retriever()
    from pipeline import build_graph
    return build_graph()


# ------------------------------------------------------------------ routing
def test_rag_route_produces_a_grounded_answer_with_sources(graph):
    state = graph.invoke({"raw_query": "What does Apple report about iPhone revenue?",
                          "chat_context": []})

    assert state["route"] == "rag"
    assert state["retrieved_docs"], "the RAG route must retrieve"
    assert state["final_answer"]
    assert state["sources"], "citations must be attached"
    assert all("title" in s and "source" in s for s in state["sources"])
    assert state["is_grounded"] is True
    assert state["disclaimer"] == "", "a grounded answer carries no disclaimer"


def test_general_route_skips_retrieval_entirely(graph):
    state = graph.invoke({"raw_query": "hi there", "chat_context": []})

    assert state["route"] == "general"
    assert state.get("retrieved_docs") is None or state.get("retrieved_docs") == []
    assert state["final_answer"]
    assert state["sources"] == []


def test_filters_are_threaded_from_state_into_retrieval(graph):
    state = graph.invoke({"raw_query": "What is the revenue?", "chat_context": [],
                          "filters": {"ticker": "MSFT"}})

    assert state["retrieved_docs"]
    assert all(d["ticker"] == "MSFT" for d in state["retrieved_docs"])
    assert all(s["ticker"] == "MSFT" for s in state["sources"])


def test_ungrounded_answer_triggers_expand_and_retry_then_disclaims(graph, monkeypatch):
    """Force the fact-checker to fail: the graph must expand, retry once, and disclaim."""
    import pipeline

    original_reply = MockChat._reply

    def never_grounded(self, messages):
        text = "\n".join(getattr(m, "content", "") or "" for m in messages).lower()
        if "strict fact-checker" in text:
            return '{"is_grounded": false, "reason": "claim not traceable"}'
        return original_reply(self, messages)

    monkeypatch.setattr(MockChat, "_reply", never_grounded)
    from utils import retrieval
    retrieval.reset_retriever()
    graph = pipeline.build_graph()

    state = graph.invoke({"raw_query": "What is Apple's revenue?", "chat_context": []})

    assert state["retry_count"] == 1, "exactly one retry, no infinite loop"
    assert state["expanded_query"], "the retry must go through expand_query"
    assert state["is_grounded"] is False
    assert state["disclaimer"], "an unverified answer MUST be disclaimed"
    assert state["final_answer"]


# ------------------------------------------------------------------ streaming
@pytest.mark.asyncio
async def test_astream_emits_real_llm_tokens_from_the_answer_nodes(graph):
    tokens, nodes = [], []

    async for mode, payload in graph.astream(
        {"raw_query": "What does Apple report about iPhone revenue?", "chat_context": []},
        stream_mode=["updates", "messages"],
    ):
        if mode == "messages":
            chunk, meta = payload
            if meta.get("langgraph_node") == "generate" and chunk.content:
                tokens.append(chunk.content)
        else:
            nodes.extend(payload.keys())

    assert len(tokens) > 3, "the answer must arrive as many chunks, not one blob"
    assert "".join(tokens).strip(), "tokens must reconstruct the answer"
    assert "generate" in nodes and "build_final_answer" in nodes


@pytest.mark.asyncio
async def test_streamed_tokens_reconstruct_the_final_answer(graph):
    tokens, final = [], ""

    async for mode, payload in graph.astream(
        {"raw_query": "What does Apple report about iPhone revenue?", "chat_context": []},
        stream_mode=["updates", "messages"],
    ):
        if mode == "messages":
            chunk, meta = payload
            if meta.get("langgraph_node") == "generate":
                tokens.append(chunk.content)
        elif "generate" in payload:
            final = payload["generate"]["generated_answer"]

    assert "".join(tokens).strip() == final, "streamed tokens ARE the answer, not a re-chunking"


# ------------------------------------------------------------------ mock model contract
def test_mock_router_emits_parseable_json():
    reply = MockChat(latency=0.0)._reply([
        {"role": "system", "content": "Respond ONLY with valid JSON"},
        {"role": "user", "content": 'Respond ONLY with: {"rewritten_query": "...", "route": "..."}\n'
                                    "User query: what is a 10-K"},
    ])
    data = parse_json(reply)

    assert data["route"] == "rag"
    assert data["rewritten_query"] == "what is a 10-K"


def test_mock_is_a_real_chat_model_that_streams():
    llm = MockChat(latency=0.0, token_delay=0.0)

    chunks = list(llm.stream([{"role": "user", "content": "hello"}]))

    assert len(chunks) > 1, "the mock must stream progressively, not in one shot"
    assert "".join(c.content for c in chunks).strip() == llm.invoke(
        [{"role": "user", "content": "hello"}]).content.strip()
