"""API surface + the SSE event contract the UI depends on."""
from __future__ import annotations

import pytest

import config
from server import rag_service
from server.app import _clean_filters


# ------------------------------------------------------------------ filter validation
def test_clean_filters_keeps_only_known_fields():
    out = _clean_filters({"ticker": "AAPL", "source": "sec_edgar", "evil": "DROP TABLE"})

    assert out == {"ticker": "AAPL", "source": "sec_edgar"}
    assert "evil" not in out, "unknown keys must never reach Chroma's where clause"


def test_clean_filters_normalises_lists_and_drops_blanks():
    assert _clean_filters({"ticker": ["AAPL", "", "MSFT"]}) == {"ticker": ["AAPL", "MSFT"]}
    assert _clean_filters({"ticker": "  AAPL  "}) == {"ticker": "AAPL"}
    assert _clean_filters({"ticker": "", "form": []}) == {}
    assert _clean_filters(None) == {}
    assert _clean_filters("not a dict") == {}


# ------------------------------------------------------------------ streaming contract
async def _collect(query, context=None, filters=None):
    return [ev async for ev in rag_service.run_stream(query, context or [], filters)]


@pytest.fixture
def service(corpus_dir, mock_llm, monkeypatch):
    from utils import rerank, retrieval

    monkeypatch.setattr(config, "RERANK", False)
    rerank.reset()
    retrieval.reset_retriever()
    rag_service.reset_graph()
    yield
    rag_service.reset_graph()


@pytest.mark.asyncio
async def test_stream_emits_the_full_event_sequence(service):
    events = await _collect("What does Apple report about iPhone revenue?")
    types = [e["type"] for e in events]

    assert types[0] == "node_start"
    assert types[-1] == "done"
    for required in ("node_start", "node_end", "token", "sources", "trace", "done"):
        assert required in types, f"the UI depends on the {required!r} event"
    assert "error" not in types


@pytest.mark.asyncio
async def test_tokens_are_streamed_progressively_and_match_the_answer(service):
    events = await _collect("What does Apple report about iPhone revenue?")

    tokens = [e["text"] for e in events if e["type"] == "token"]
    done = next(e for e in events if e["type"] == "done")

    assert len(tokens) > 3, "answers must arrive token by token, not as one blob"
    assert "".join(tokens).strip() == done["answer"].strip()


@pytest.mark.asyncio
async def test_node_events_light_up_the_whole_rag_path(service):
    events = await _collect("What does Apple report about iPhone revenue?")

    started = [e["node"] for e in events if e["type"] == "node_start"]
    ended = [e["node"] for e in events if e["type"] == "node_end"]

    for node in ("rewrite_and_route", "retrieve", "generate", "evaluate_grounding",
                 "build_final_answer"):
        assert node in started and node in ended
    assert all(e["dur_ms"] >= 0 for e in events if e["type"] == "node_end")


@pytest.mark.asyncio
async def test_identical_question_is_served_from_the_answer_cache(service):
    first = await _collect("What does Apple report about iPhone revenue?")
    assert "cache_hit" not in [e["type"] for e in first]
    assert next(e for e in first if e["type"] == "done")["cached"] is False

    second = await _collect("What does Apple report about iPhone revenue?")
    types = [e["type"] for e in second]

    assert "cache_hit" in types, "the UI needs to know it short-circuited"
    assert "node_start" not in types, "a cache hit must not re-run the graph"
    done = next(e for e in second if e["type"] == "done")
    assert done["cached"] is True
    assert done["answer"] == next(e for e in first if e["type"] == "done")["answer"]
    assert done["sources"] == next(e for e in first if e["type"] == "done")["sources"]


@pytest.mark.asyncio
async def test_different_filters_do_not_share_a_cache_entry(service):
    await _collect("What is the revenue?")
    events = await _collect("What is the revenue?", filters={"ticker": "MSFT"})

    assert "cache_hit" not in [e["type"] for e in events], "filters are part of the cache key"


@pytest.mark.asyncio
async def test_conversation_turns_are_never_answered_from_cache(service):
    """An answer that used chat history can't be keyed by the question alone."""
    await _collect("What does Apple report about iPhone revenue?")

    with_context = await _collect(
        "What does Apple report about iPhone revenue?",
        context=[{"role": "user", "content": "we were talking about Microsoft"}],
    )

    assert "cache_hit" not in [e["type"] for e in with_context]


@pytest.mark.asyncio
async def test_cache_disabled_always_reruns_the_graph(service, monkeypatch):
    from utils import cache

    monkeypatch.setattr(config, "CACHE", False)
    cache.reset_caches()

    await _collect("What does Apple report about iPhone revenue?")
    second = await _collect("What does Apple report about iPhone revenue?")

    assert "cache_hit" not in [e["type"] for e in second]


@pytest.mark.asyncio
async def test_missing_index_becomes_an_error_event_not_a_crash(tmp_path, monkeypatch, mock_llm):
    from utils import retrieval

    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "absent")
    retrieval.reset_retriever()
    rag_service.reset_graph()

    events = await _collect("anything")

    assert events[-1]["type"] == "error"
    assert "ingest.py" in events[-1]["message"]
    rag_service.reset_graph()


# ------------------------------------------------------------------ HTTP endpoints
@pytest.fixture
def client(corpus_dir, mock_llm, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app
    from server import store
    from utils import retrieval

    monkeypatch.setattr(store, "DB_PATH", tmp_path / "test.db")
    retrieval.reset_retriever()
    with TestClient(server_app.app) as c:
        yield c
    retrieval.reset_retriever()


def test_health_reports_rerank_and_cache_config(client):
    body = client.get("/api/health").json()

    assert body["ok"] is True
    assert body["mock"] is True
    assert "rerank" in body and "cache" in body
    assert body["models"]["router"]


def test_facets_endpoint_lists_distinct_filterable_values(client):
    body = client.get("/api/corpus/facets").json()

    assert set(body["facets"]["ticker"]) == {"AAPL", "MSFT"}
    assert "sec_edgar" in body["facets"]["source"]
    assert body["fields"] == list(config.FILTERABLE_FIELDS)


def test_facets_endpoint_degrades_when_there_is_no_index(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app
    from server import store
    from utils import retrieval

    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "absent")
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "t.db")
    retrieval.reset_retriever()

    with TestClient(server_app.app) as c:
        body = c.get("/api/corpus/facets").json()

    assert body["facets"] == {}
    assert "error" in body
    retrieval.reset_retriever()


def test_chat_crud_round_trip(client):
    chat = client.post("/api/chats").json()

    assert client.get(f"/api/chats/{chat['id']}").json()["chat"]["id"] == chat["id"]
    assert any(c["id"] == chat["id"] for c in client.get("/api/chats").json())

    client.delete(f"/api/chats/{chat['id']}")

    assert client.get(f"/api/chats/{chat['id']}").status_code == 404


def test_stream_rejects_an_empty_message(client):
    chat = client.post("/api/chats").json()

    assert client.post(f"/api/chats/{chat['id']}/stream", json={"message": "   "}).status_code == 400


def test_stream_endpoint_returns_sse_events(client):
    chat = client.post("/api/chats").json()

    resp = client.post(f"/api/chats/{chat['id']}/stream",
                       json={"message": "What does Apple report about iPhone revenue?",
                             "filters": {"ticker": "AAPL"}})

    assert resp.status_code == 200
    body = resp.text
    assert "node_start" in body and '"type": "done"' in body

    messages = client.get(f"/api/chats/{chat['id']}").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["sources"], "the assistant turn must persist its citations"
