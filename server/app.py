"""BookRAG FastAPI backend.

Endpoints:
  GET  /api/health                 liveness + provider/model info
  GET  /api/nodes                  pipeline node metadata (for the flowchart)
  GET  /api/corpus                 ingest stats (for the dashboard)
  GET  /api/corpus/facets          distinct values per filterable metadata field
  GET  /api/chats                  list chats
  POST /api/chats                  create chat
  GET  /api/chats/{id}             chat + messages
  DELETE /api/chats/{id}           delete chat
  POST /api/chats/{id}/stream      SSE: live pipeline execution + streamed answer
                                   body: {"message": str, "filters": {...} | null}

In production the built Next.js export (`webnext/out`, produced by `npm run export`) is
served from "/" so the whole app is one process. If it isn't there, the API still runs --
the frontend is simply expected to be served separately (e.g. `npm run dev` on :5200).
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

import config
from server import memory, rag_service, store
from server.nodes_meta import NODES

WEB_DIST = Path(__file__).resolve().parent.parent / "webnext" / "out"


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.init_db()
    try:
        rag_service.warmup()  # load Chroma + BGE + compile graph once
    except Exception as e:  # noqa: BLE001 - no index yet: serve the API, fail per-query
        print(f"[warmup] deferred: {e}")
    yield


app = FastAPI(title="BookRAG API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ------------------------------------------------------------------ meta
@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "provider": config.PROVIDER,
        "mock": config.MOCK_LLM,
        "models": {"router": config.MODEL_ROUTER, "general": config.MODEL_GENERAL,
                   "heavy": config.MODEL_HEAVY},
        "endpoint": config.LLM_BASE_URL,
        "rerank": {"enabled": config.RERANK, "model": config.RERANK_MODEL},
        "cache": {"enabled": config.CACHE, "ttl": config.CACHE_TTL_SECONDS},
    }


@app.get("/api/nodes")
def nodes() -> list:
    return NODES


@app.get("/api/corpus")
def corpus() -> dict:
    if config.INGEST_STATE.exists():
        return json.loads(config.INGEST_STATE.read_text())
    return {}


@app.get("/api/corpus/facets")
def corpus_facets() -> dict:
    """Distinct values per filterable field, so a UI can populate filter dropdowns."""
    from utils.retrieval import get_retriever

    try:
        return {"fields": list(config.FILTERABLE_FIELDS), "facets": get_retriever().facets()}
    except Exception as e:  # noqa: BLE001 - index not built yet
        return {"fields": list(config.FILTERABLE_FIELDS), "facets": {}, "error": str(e)}


# ------------------------------------------------------------------ chats
@app.get("/api/chats")
def list_chats() -> list:
    return store.list_chats()


@app.post("/api/chats")
def create_chat() -> dict:
    return store.create_chat()


@app.get("/api/chats/{chat_id}")
def get_chat(chat_id: str) -> dict:
    chat = store.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    return {"chat": chat, "messages": store.get_messages(chat_id)}


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str) -> dict:
    store.delete_chat(chat_id)
    return {"ok": True}


# ------------------------------------------------------------------ streaming chat
def _clean_filters(raw: object) -> dict:
    """Keep only known, non-empty filter fields — never pass user keys to Chroma unchecked."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for field in config.FILTERABLE_FIELDS:
        value = raw.get(field)
        if isinstance(value, (list, tuple)):
            values = [str(v) for v in value if str(v).strip()]
            if values:
                out[field] = values
        elif isinstance(value, str) and value.strip():
            out[field] = value.strip()
    return out


@app.post("/api/chats/{chat_id}/stream")
async def stream_chat(chat_id: str, request: Request):
    chat = store.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    body = await request.json()
    message = (body.get("message") or "").strip()
    if not message:
        raise HTTPException(400, "empty message")
    filters = _clean_filters(body.get("filters"))

    # Title the chat from its first user message.
    if chat["title"] == "New chat" and not store.get_messages(chat_id):
        store.rename_chat(chat_id, memory.title_from(message))

    store.add_message(chat_id, "user", message)
    context = memory.build_context(chat_id)

    async def event_gen():
        async for ev in rag_service.run_stream(message, context, filters=filters):
            if ev["type"] == "done":
                store.add_message(chat_id, "assistant", ev["answer"],
                                  ev.get("sources"), ev.get("trace"))
            yield {"data": json.dumps(ev)}
        # Post-response snapshotting (best-effort; adds no perceived latency).
        try:
            memory.maybe_summarize(chat_id)
            memory.maybe_update_profile(chat_id)
        except Exception:  # noqa: BLE001
            pass

    return EventSourceResponse(event_gen())


# ------------------------------------------------------------------ static (production build)
# Mounted LAST so it cannot shadow /api/*. Built with `cd webnext && npm run export`.
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="static")
else:
    print(f"[static] {WEB_DIST} not found — API only. "
          "Build the UI with `cd webnext && npm run export`, or run it separately on :5200.")
