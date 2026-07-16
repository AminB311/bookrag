"""Disk-backed content-addressed caches (SQLite, stdlib only).

Two independent stores live under `.cache/`:
  * `embeddings`  — query vectors, keyed by (embed model, query text).
  * `answers`     — whole pipeline results, keyed by (normalised query, filters, models,
                    corpus fingerprint). The fingerprint is a hash of ingest_state.json,
                    so re-ingesting the corpus invalidates every stale answer for free.

Everything degrades to a no-op: a corrupt or unwritable cache file must never take the
query path down with it, so every operation is wrapped defensively and simply misses.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any

import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entries_created ON entries(created_at);
"""


def sha256(*parts: Any) -> str:
    """Stable content hash over any number of parts (dicts are key-sorted)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (dict, list, tuple)):
            p = json.dumps(p, sort_keys=True, default=str)
        h.update(str(p).encode("utf-8", "ignore"))
        h.update(b"\x1f")  # unit separator: keeps ("ab","c") != ("a","bc")
    return h.hexdigest()


class DiskCache:
    """A tiny TTL'd key/value store. JSON-serialisable values only."""

    def __init__(self, name: str, ttl_seconds: int | None = None) -> None:
        self.name = name
        self._ttl_override = ttl_seconds
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self.hits = 0
        self.misses = 0

    # ---------------------------------------------------------------- internals
    @property
    def ttl(self) -> int:
        return config.CACHE_TTL_SECONDS if self._ttl_override is None else self._ttl_override

    @property
    def enabled(self) -> bool:
        # Read through to config on every call so tests / runtime toggles take effect.
        return bool(config.CACHE)

    def _db(self) -> sqlite3.Connection | None:
        if self._conn is not None:
            return self._conn
        try:
            config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(config.CACHE_DIR / f"{self.name}.sqlite"), check_same_thread=False
            )
            conn.executescript(_SCHEMA)
            conn.commit()
            self._conn = conn
        except Exception as e:  # noqa: BLE001 - a broken cache must never break a query
            print(f"[cache] disabled ({self.name}): {e}")
            return None
        return self._conn

    # ---------------------------------------------------------------- api
    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        db = self._db()
        if db is None:
            return None
        try:
            with self._lock:
                row = db.execute(
                    "SELECT value, created_at FROM entries WHERE key = ?", (key,)
                ).fetchone()
            if row is None:
                self.misses += 1
                return None
            value, created_at = row
            if self.ttl > 0 and (time.time() - created_at) > self.ttl:
                self.delete(key)
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(value)
        except Exception:  # noqa: BLE001
            self.misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        db = self._db()
        if db is None:
            return
        try:
            payload = json.dumps(value)
            with self._lock:
                db.execute(
                    "INSERT OR REPLACE INTO entries (key, value, created_at) VALUES (?,?,?)",
                    (key, payload, time.time()),
                )
                db.commit()
        except Exception:  # noqa: BLE001
            pass

    def delete(self, key: str) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with self._lock:
                db.execute("DELETE FROM entries WHERE key = ?", (key,))
                db.commit()
        except Exception:  # noqa: BLE001
            pass

    def clear(self) -> None:
        db = self._db()
        if db is None:
            return
        try:
            with self._lock:
                db.execute("DELETE FROM entries")
                db.commit()
        except Exception:  # noqa: BLE001
            pass

    def stats(self) -> dict:
        return {"name": self.name, "hits": self.hits, "misses": self.misses,
                "enabled": self.enabled, "ttl": self.ttl}

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None


# ------------------------------------------------------------------ singletons
_caches: dict[str, DiskCache] = {}
_caches_lock = threading.Lock()


def get_cache(name: str) -> DiskCache:
    with _caches_lock:
        if name not in _caches:
            _caches[name] = DiskCache(name)
        return _caches[name]


def embedding_cache() -> DiskCache:
    return get_cache("embeddings")


def answer_cache() -> DiskCache:
    return get_cache("answers")


def reset_caches() -> None:
    """Drop the singletons (used by tests after re-pointing config.CACHE_DIR)."""
    with _caches_lock:
        for c in _caches.values():
            c.close()
        _caches.clear()


# ------------------------------------------------------------------ keys
def corpus_fingerprint() -> str:
    """Hash of ingest_state.json — changes on every re-ingest, so stale answers die."""
    try:
        return sha256(config.INGEST_STATE.read_bytes())
    except Exception:  # noqa: BLE001 - no index yet
        return "no-corpus"


def embedding_key(text: str, model: str | None = None) -> str:
    return sha256("emb-v1", model or config.EMBED_MODEL, text)


def answer_key(query: str, filters: dict | None = None) -> str:
    """Key an answer by everything that can change it: question, filters, models, corpus."""
    return sha256(
        "answer-v1",
        " ".join(query.lower().split()),          # normalise whitespace + case
        filters or {},
        [config.MODEL_ROUTER, config.MODEL_GENERAL, config.MODEL_HEAVY, config.PROVIDER],
        [config.RERANK, config.RERANK_MODEL, config.N_FINAL],
        corpus_fingerprint(),
    )
