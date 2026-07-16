#!/usr/bin/env python3
"""BookRAG evaluation harness.

Runs eval/golden.jsonl through the real pipeline and measures what the project actually
claims: that answers are retrieved from, and verified against, the corpus.

Metrics
  hit-rate@k   fraction of questions where >=1 of the k retrieved chunks comes from the
               expected source (the corpus can answer it at all).
  MRR          mean reciprocal rank of the first correct-source chunk (how *high* it ranks).
  grounding    accuracy of the grounding gate: does it pass answers it should pass AND
               flag the adversarial questions it cannot support? Reported with a
               refusal-rate for the adversarial subset, which is the number that matters.
  keywords     fraction of expected_answer_contains terms present in the final answer.
  latency      mean/p95 wall-clock seconds per question, end to end.
  rerank A/B   the same retrieval metrics with BOOKRAG_RERANK=1 vs 0, so the cross-encoder
               has to earn its place.

Usage
    python eval/run_eval.py                 # full run
    python eval/run_eval.py --limit 5       # quick pass
    python eval/run_eval.py --no-ab         # skip the reranker A/B
    BOOKRAG_MOCK_LLM=1 python eval/run_eval.py   # no API key (LLM metrics are meaningless)

Exits 0 and explains itself if the index has not been built yet, so CI can run it blind.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from utils.retrieval import IndexMissingError  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden.jsonl"
RESULTS = Path(__file__).resolve().parent / "results.json"

# Phrases that count as the model honestly declining, for the adversarial questions.
REFUSAL_MARKERS = (
    "do not contain", "does not contain", "not contain", "cannot", "can't", "unable",
    "no information", "not available", "not provide", "don't have", "do not have",
    "insufficient", "not enough information", "not possible", "unknown",
    "not found in", "outside", "no excerpt", "not mentioned", "i don't know",
)


def load_golden(limit: int | None = None) -> list[dict]:
    items = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    return items[:limit] if limit else items


def index_ready() -> bool:
    return (config.CHROMA_DIR / "bm25.pkl").exists()


# ------------------------------------------------------------------ scoring
def _doc_haystack(doc: dict) -> str:
    return " ".join(str(doc.get(f, "")) for f in ("source", "title", "form", "ticker", "text")).lower()


def first_hit_rank(docs: list[dict], expected: str) -> int | None:
    """1-indexed rank of the first doc matching `expected`, or None. Empty expected = any doc."""
    if not expected:
        return 1 if docs else None
    needle = expected.lower()
    for rank, doc in enumerate(docs, start=1):
        if needle in _doc_haystack(doc):
            return rank
    return None


def keyword_coverage(answer: str, keywords: list[str]) -> float | None:
    if not keywords:
        return None
    low = answer.lower()
    return sum(1 for k in keywords if k.lower() in low) / len(keywords)


def looks_like_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in REFUSAL_MARKERS)


# ------------------------------------------------------------------ retrieval-only A/B
def retrieval_pass(items: list[dict], retriever, rerank_on: bool) -> dict:
    """Retrieval metrics only (no LLM), with the reranker forced on or off."""
    original = config.RERANK
    config.RERANK = rerank_on
    ranks: list[int | None] = []
    latencies: list[float] = []
    try:
        for item in items:
            t0 = time.perf_counter()
            docs = retriever.retrieve(item["question"])
            latencies.append(time.perf_counter() - t0)
            ranks.append(first_hit_rank(docs, item.get("expected_source_substr", "")))
    finally:
        config.RERANK = original

    hits = [r for r in ranks if r is not None]
    n = len(items) or 1
    return {
        "rerank": rerank_on,
        "n": len(items),
        "hit_rate_at_k": round(len(hits) / n, 4),
        "mrr": round(sum(1.0 / r for r in hits) / n, 4),
        "mean_retrieval_s": round(statistics.mean(latencies), 4) if latencies else 0.0,
        "ranks": ranks,
    }


# ------------------------------------------------------------------ full pipeline
def pipeline_pass(items: list[dict], graph) -> list[dict]:
    rows = []
    for i, item in enumerate(items, 1):
        adversarial = bool(item.get("adversarial"))
        t0 = time.perf_counter()
        try:
            state = graph.invoke({"raw_query": item["question"], "chat_context": []})
            error = ""
        except Exception as e:  # noqa: BLE001 - one bad question must not kill the run
            state, error = {}, f"{type(e).__name__}: {e}"
        elapsed = time.perf_counter() - t0

        answer = state.get("final_answer") or state.get("generated_answer") or ""
        docs = state.get("retrieved_docs", [])
        is_grounded = bool(state.get("is_grounded", False))
        expect_grounded = bool(item.get("should_be_grounded", True))
        rank = first_hit_rank(docs, item.get("expected_source_substr", ""))
        refused = looks_like_refusal(answer)

        rows.append({
            "id": item["id"],
            "question": item["question"],
            "adversarial": adversarial,
            "error": error,
            "latency_s": round(elapsed, 3),
            "route": state.get("route", ""),
            "retry_count": state.get("retry_count", 0),
            "n_docs": len(docs),
            "hit_rank": rank,
            "is_grounded": is_grounded,
            "should_be_grounded": expect_grounded,
            # The gate is "correct" when it agrees with the label. On an adversarial
            # question a visible refusal/disclaimer is an equally acceptable outcome.
            "gate_correct": (is_grounded == expect_grounded) or (adversarial and (refused or not is_grounded)),
            "refused": refused,
            "has_disclaimer": bool(state.get("disclaimer")),
            "keyword_coverage": keyword_coverage(answer, item.get("expected_answer_contains", [])),
            "answer_chars": len(answer),
            "sources": [{"title": d.get("title", ""), "source": d.get("source", "")} for d in docs[:5]],
        })
        flag = "!" if error else ("✓" if rows[-1]["gate_correct"] else "✗")
        print(f"  [{i:2}/{len(items)}] {flag} {item['id']:<24} "
              f"{elapsed:5.1f}s  rank={rank if rank else '—':<4} grounded={is_grounded}")
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows) or 1
    answerable = [r for r in rows if not r["adversarial"]]
    adversarial = [r for r in rows if r["adversarial"]]
    hits = [r["hit_rank"] for r in answerable if r["hit_rank"]]
    covs = [r["keyword_coverage"] for r in rows if r["keyword_coverage"] is not None]
    lats = sorted(r["latency_s"] for r in rows)
    na = len(answerable) or 1

    return {
        "n": len(rows),
        "n_answerable": len(answerable),
        "n_adversarial": len(adversarial),
        "errors": sum(1 for r in rows if r["error"]),
        "hit_rate_at_k": round(len(hits) / na, 4),
        "mrr": round(sum(1.0 / r for r in hits) / na, 4),
        "grounding_gate_accuracy": round(sum(1 for r in rows if r["gate_correct"]) / n, 4),
        "adversarial_refusal_rate": (
            round(sum(1 for r in adversarial if r["refused"] or not r["is_grounded"]) / len(adversarial), 4)
            if adversarial else None
        ),
        "keyword_coverage": round(statistics.mean(covs), 4) if covs else None,
        "mean_latency_s": round(statistics.mean(lats), 3) if lats else 0.0,
        "p95_latency_s": round(lats[int(len(lats) * 0.95) - 1], 3) if lats else 0.0,
        "retries": sum(1 for r in rows if r["retry_count"]),
    }


# ------------------------------------------------------------------ reporting
def _row(cells: list[str], widths: list[int]) -> str:
    return "  " + "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))


def print_summary(summary: dict, ab: list[dict] | None) -> None:
    print("\n" + "=" * 78)
    print("  BookRAG evaluation summary")
    print("=" * 78)

    widths = [34, 14]
    rows = [
        ("Questions (answerable / adversarial)", f"{summary['n_answerable']} / {summary['n_adversarial']}"),
        ("Retrieval hit-rate@k", f"{summary['hit_rate_at_k']:.1%}"),
        ("Retrieval MRR", f"{summary['mrr']:.3f}"),
        ("Grounding-gate accuracy", f"{summary['grounding_gate_accuracy']:.1%}"),
        ("Adversarial refusal rate",
         "n/a" if summary["adversarial_refusal_rate"] is None else f"{summary['adversarial_refusal_rate']:.1%}"),
        ("Answer keyword coverage",
         "n/a" if summary["keyword_coverage"] is None else f"{summary['keyword_coverage']:.1%}"),
        ("Mean latency", f"{summary['mean_latency_s']:.2f}s"),
        ("p95 latency", f"{summary['p95_latency_s']:.2f}s"),
        ("Grounding retries triggered", str(summary["retries"])),
        ("Errors", str(summary["errors"])),
    ]
    for label, value in rows:
        print(_row([label, value], widths))

    if ab:
        print("\n" + "-" * 78)
        print("  Reranker A/B (retrieval only)")
        print("-" * 78)
        w = [12, 14, 10, 16]
        print(_row(["reranker", "hit-rate@k", "MRR", "retrieval time"], w))
        for p in ab:
            print(_row([
                "ON" if p["rerank"] else "OFF",
                f"{p['hit_rate_at_k']:.1%}",
                f"{p['mrr']:.3f}",
                f"{p['mean_retrieval_s'] * 1000:.0f} ms",
            ], w))
        on = next((p for p in ab if p["rerank"]), None)
        off = next((p for p in ab if not p["rerank"]), None)
        if on and off:
            d_mrr = on["mrr"] - off["mrr"]
            d_ms = (on["mean_retrieval_s"] - off["mean_retrieval_s"]) * 1000
            print(f"\n  Δ MRR {d_mrr:+.3f} for {d_ms:+.0f} ms/query")
    print("=" * 78 + "\n")


# ------------------------------------------------------------------ main
def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate the BookRAG pipeline on the golden set.")
    p.add_argument("--limit", type=int, help="only run the first N questions")
    p.add_argument("--no-ab", action="store_true", help="skip the reranker on/off comparison")
    p.add_argument("--out", type=Path, default=RESULTS, help="where to write results.json")
    args = p.parse_args()

    if not index_ready():
        print(f"\nNo index at {config.CHROMA_DIR} — nothing to evaluate.")
        print("Build one first:  python acquire.py  &&  python ingest.py")
        print("(Skipping cleanly so CI can run this without a corpus.)\n")
        return 0

    items = load_golden(args.limit)
    print(f"\nBookRAG eval — {len(items)} golden questions")
    print(f"  provider={config.PROVIDER}  mock={config.MOCK_LLM}  "
          f"rerank={config.RERANK}({config.RERANK_MODEL})  n_final={config.N_FINAL}")
    if config.MOCK_LLM:
        print("  ⚠ MOCK LLM: retrieval metrics are real; grounding/keyword metrics are NOT "
              "meaningful (the mock always self-certifies).")
    print()

    from pipeline import build_graph
    from utils.retrieval import get_retriever

    try:
        retriever = get_retriever()
    except IndexMissingError as e:
        print(f"{e}\n")
        return 0

    ab = None
    if not args.no_ab:
        print("Reranker A/B (retrieval only)…")
        ab = [retrieval_pass(items, retriever, on) for on in (False, True)]

    print("\nFull pipeline…")
    rows = pipeline_pass(items, build_graph())
    summary = summarise(rows)
    print_summary(summary, ab)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "provider": config.PROVIDER, "mock_llm": config.MOCK_LLM,
            "rerank": config.RERANK, "rerank_model": config.RERANK_MODEL,
            "rerank_candidates": config.RERANK_CANDIDATES,
            "n_dense": config.N_DENSE, "n_sparse": config.N_SPARSE, "n_final": config.N_FINAL,
            "models": {"router": config.MODEL_ROUTER, "general": config.MODEL_GENERAL,
                       "heavy": config.MODEL_HEAVY},
        },
        "summary": summary,
        "rerank_ab": ab,
        "results": rows,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
