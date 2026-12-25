"""Retrieval benchmark for the hybrid ranker on BEIR SciFact (no LLM, no servers).

Runs the engine's own BM25 index, vector search (on an in-memory Qdrant), local embedder
and reciprocal rank fusion. The fusion weight `alpha` is chosen on the train queries and
reported on the 300 test queries. Abstracts are indexed whole, so chunking is not tested.

    pip install -e ".[eval]"
    python -m benchmarks.scifact --write   # update benchmarks/results/scifact.json
    python -m benchmarks.scifact --check   # fail if a test metric moved
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import settings
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.ingestion.embedder import embed_texts
from src.retrieval.hybrid_ranker import reciprocal_rank_fusion
from src.retrieval.sparse_search import BM25Index
from src.retrieval.vector_search import vector_search

RESULTS = Path(__file__).parent / "results" / "scifact.json"
COLLECTION = "scifact"
ALPHAS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
TOP_K = 10
TOLERANCE = 0.005


def drop_test_duplicates(
    train: dict[str, set[str]], test: dict[str, set[str]], text: dict[str, str]
) -> dict[str, set[str]]:
    """Remove training queries whose text also appears in the test split."""

    def norm(q: str) -> str:
        return " ".join(text[q].lower().split())

    test_texts = {norm(q) for q in test}
    return {q: docs for q, docs in train.items() if norm(q) not in test_texts}


def load_scifact():
    from datasets import load_dataset  # optional dependency: pip install -e ".[eval]"

    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    docs = {str(r["_id"]): f"{r['title']} {r['text']}" for r in corpus}
    query_text = {str(r["_id"]): str(r["text"]) for r in queries}
    qrels: dict[str, dict[str, set[str]]] = {}
    for split in ("train", "test"):
        qrels[split] = {}
        for r in load_dataset("BeIR/scifact-qrels", split=split):
            if r["score"] > 0:
                qrels[split].setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    return docs, query_text, qrels


def index(docs: dict[str, str]) -> tuple[QdrantClient, BM25Index]:
    ids, texts = list(docs), list(docs.values())
    metadata: list[dict[str, str | int | float]] = [{"doc_id": d, "chunk_index": 0} for d in ids]
    client = QdrantClient(":memory:")
    client.create_collection(COLLECTION, VectorParams(size=384, distance=Distance.COSINE))
    vectors = embed_texts(texts)
    for start in range(0, len(ids), 500):
        client.upsert(
            COLLECTION,
            [
                PointStruct(id=i, vector=vectors[i], payload={"text": texts[i], **metadata[i]})
                for i in range(start, min(start + 500, len(ids)))
            ],
        )
    bm25 = BM25Index(collection_name=COLLECTION, documents=texts, metadata_list=metadata)
    bm25.build()
    return client, bm25


def mean_metrics(ranked: dict[str, list[str]], relevant: dict[str, set[str]]) -> dict[str, float]:
    def mean(metric):
        return round(sum(metric(ranked[q], relevant[q], TOP_K) for q in ranked) / len(ranked), 4)

    return {
        "NDCG@10": mean(ndcg_at_k),
        "Recall@10": mean(recall_at_k),
        "MRR@10": mean(reciprocal_rank),
    }


def bootstrap_interval(
    a: dict[str, list[str]], b: dict[str, list[str]], relevant: dict[str, set[str]], n: int = 5000
) -> dict[str, object]:
    """95% paired bootstrap interval for the NDCG@10 gain of ranking `b` over ranking `a`."""
    diffs = [
        ndcg_at_k(b[q], relevant[q], TOP_K) - ndcg_at_k(a[q], relevant[q], TOP_K) for q in a
    ]
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return {
        "mean_diff": round(sum(diffs) / len(diffs), 4),
        "ci95": [round(means[int(n * 0.025)], 4), round(means[int(n * 0.975)], 4)],
    }


def run() -> dict:
    docs, query_text, qrels = load_scifact()
    client, bm25 = index(docs)
    train = drop_test_duplicates(qrels["train"], qrels["test"], query_text)

    def retrieve(qrel_ids) -> dict:
        # The same candidate depth hybrid_search uses: top_k * 3 from each side.
        return {
            q: (
                vector_search(query_text[q], COLLECTION, TOP_K * 3),
                bm25.search(query_text[q], TOP_K * 3),
            )
            for q in qrel_ids
        }

    def fuse(candidates: dict, alpha: float) -> dict[str, list[str]]:
        return {
            q: [
                str(r.metadata["doc_id"])
                for r in reciprocal_rank_fusion(dense, sparse, alpha=alpha, top_k=TOP_K)
            ]
            for q, (dense, sparse) in candidates.items()
        }

    def ids(results: dict) -> dict[str, list[str]]:
        return {q: [str(r.metadata["doc_id"]) for r in rs[:TOP_K]] for q, rs in results.items()}

    with patch("src.retrieval.vector_search.get_qdrant_client", return_value=client):
        train_candidates, test_candidates = retrieve(train), retrieve(qrels["test"])

    sweep = {
        str(a): mean_metrics(fuse(train_candidates, a), train)["NDCG@10"] for a in ALPHAS
    }
    best = max(ALPHAS, key=lambda a: sweep[str(a)])
    test = qrels["test"]
    rankings = {
        "bm25": ids({q: c[1] for q, c in test_candidates.items()}),
        "vector": ids({q: c[0] for q, c in test_candidates.items()}),
        "hybrid_default_alpha": fuse(test_candidates, settings.hybrid_alpha),
        "hybrid_selected_alpha": fuse(test_candidates, best),
    }
    chosen = rankings["hybrid_selected_alpha"]
    return {
        "dataset": "BeIR/scifact",
        "embedding_model": settings.embedding_model,
        "corpus_docs": len(docs),
        "train_queries": len(train),
        "test_queries": len(test),
        "train_ndcg10_by_alpha": sweep,
        "default_alpha": settings.hybrid_alpha,
        "selected_alpha": best,
        "test": {name: mean_metrics(ranked, test) for name, ranked in rankings.items()},
        "test_ndcg10_gain_of_selected_alpha_over": {
            name: bootstrap_interval(ranked, chosen, test)
            for name, ranked in rankings.items()
            if ranked is not chosen
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SciFact retrieval benchmark")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    results = run()
    print(json.dumps(results, indent=2))
    if args.write:
        RESULTS.parent.mkdir(exist_ok=True)
        RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    if args.check:
        committed = json.loads(RESULTS.read_text())["test"]
        moved = [
            f"{system} {name}: {committed[system][name]} -> {value}"
            for system, metrics in results["test"].items()
            for name, value in metrics.items()
            if abs(value - committed[system][name]) > TOLERANCE
        ]
        if moved:
            sys.exit("Retrieval metrics moved:\n" + "\n".join(moved))


if __name__ == "__main__":
    main()
