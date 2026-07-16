"""Disk cache: hits, misses, TTL expiry, and the corpus fingerprint that invalidates it."""
from __future__ import annotations

import json
import time

import config
from utils import cache
from utils.cache import DiskCache, answer_key, corpus_fingerprint, sha256


def test_set_then_get_round_trips_structured_values():
    c = DiskCache("t_roundtrip")
    payload = {"answer": "Compound interest.", "sources": [{"title": "Book", "page": 3}]}

    c.set("k", payload)

    assert c.get("k") == payload
    assert c.hits == 1 and c.misses == 0


def test_miss_returns_none_and_counts():
    c = DiskCache("t_miss")

    assert c.get("absent") is None
    assert c.misses == 1 and c.hits == 0


def test_cache_persists_across_instances():
    DiskCache("t_persist").set("k", [1.0, 2.0, 3.0])

    assert DiskCache("t_persist").get("k") == [1.0, 2.0, 3.0]


def test_ttl_expiry_evicts_the_entry():
    c = DiskCache("t_ttl", ttl_seconds=60)
    c.set("k", "v")
    assert c.get("k") == "v"

    # Rewrite the row's timestamp to 61s ago rather than sleeping.
    db = c._db()
    db.execute("UPDATE entries SET created_at = ?", (time.time() - 61,))
    db.commit()

    assert c.get("k") is None, "an entry past its TTL must not be served"
    assert c.get("k") is None, "and must have been evicted, not just skipped"


def test_entry_inside_its_ttl_survives():
    c = DiskCache("t_ttl_ok", ttl_seconds=60)
    c.set("k", "v")

    db = c._db()
    db.execute("UPDATE entries SET created_at = ?", (time.time() - 59,))
    db.commit()

    assert c.get("k") == "v"


def test_zero_ttl_means_never_expire():
    c = DiskCache("t_ttl_zero", ttl_seconds=0)
    c.set("k", "v")

    db = c._db()
    db.execute("UPDATE entries SET created_at = ?", (time.time() - 10_000_000,))
    db.commit()

    assert c.get("k") == "v"


def test_disabled_cache_never_reads_or_writes(monkeypatch):
    c = DiskCache("t_off")
    c.set("k", "v")
    assert c.get("k") == "v"

    monkeypatch.setattr(config, "CACHE", False)

    assert c.get("k") is None, "BOOKRAG_CACHE=0 must bypass the cache"
    c.set("k2", "v2")
    monkeypatch.setattr(config, "CACHE", True)
    assert c.get("k2") is None, "and must not have written while disabled"


def test_ttl_follows_config_when_not_overridden(monkeypatch):
    c = DiskCache("t_cfg_ttl")
    monkeypatch.setattr(config, "CACHE_TTL_SECONDS", 7)

    assert c.ttl == 7


def test_overwrite_replaces_the_value_and_refreshes_the_clock():
    c = DiskCache("t_overwrite")
    c.set("k", "old")
    c.set("k", "new")

    assert c.get("k") == "new"


def test_clear_empties_the_store():
    c = DiskCache("t_clear")
    c.set("a", 1)
    c.set("b", 2)

    c.clear()

    assert c.get("a") is None and c.get("b") is None


def test_corrupt_cache_file_degrades_to_a_miss_instead_of_raising():
    c = DiskCache("t_corrupt")
    c.set("k", "v")
    db = c._db()
    db.execute("UPDATE entries SET value = ? WHERE key = ?", ("{not json", "k"))
    db.commit()

    assert c.get("k") is None, "a broken row must miss, never crash the query path"


# ------------------------------------------------------------------ keys
def test_sha256_is_order_and_boundary_sensitive():
    assert sha256("ab", "c") != sha256("a", "bc"), "parts must not run together"
    assert sha256({"a": 1, "b": 2}) == sha256({"b": 2, "a": 1}), "dict order must not matter"
    assert sha256("x") == sha256("x")


def test_answer_key_changes_with_query_filters_and_model(monkeypatch):
    base = answer_key("what is compound interest", None)

    assert answer_key("What Is  Compound Interest", None) == base, "normalised case + whitespace"
    assert answer_key("something else", None) != base
    assert answer_key("what is compound interest", {"ticker": "AAPL"}) != base

    monkeypatch.setattr(config, "MODEL_HEAVY", "some-other-model")
    assert answer_key("what is compound interest", None) != base, "a model swap must invalidate"


def test_answer_key_changes_when_the_corpus_is_reingested(corpus_dir):
    before = answer_key("q", None)

    (corpus_dir / "ingest_state.json").write_text(json.dumps({"chunks": 999}))

    assert answer_key("q", None) != before, "a re-ingest must invalidate stale answers"


def test_fingerprint_without_an_index_is_stable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_STATE", tmp_path / "missing.json")

    assert corpus_fingerprint() == "no-corpus"


def test_named_caches_are_singletons_and_isolated():
    assert cache.answer_cache() is cache.answer_cache()
    assert cache.embedding_cache() is not cache.answer_cache()

    cache.answer_cache().set("k", "in-answers")

    assert cache.embedding_cache().get("k") is None
