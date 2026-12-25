"""Scores that were not measured stay empty, and batch runs never score a cached answer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

import src.caching.query_cache as query_cache
import src.db.models as db_models
import src.evaluation.eval_pipeline as eval_pipeline
import src.evaluation.metrics as eval_metrics
from src.evaluation.test_sets import create_test_set
from src.generation.llm_client import LLMResponse
from src.main import app
from src.retrieval.hybrid_ranker import RankedResult

QUESTION = "What is the capital of France?"
# Longer than the 200-character preview kept in "sources", with the answer at the end.
CHUNK = "Background on French geography. " * 10 + "Paris is the capital."
HIT = RankedResult(text=CHUNK, score=1.0, vector_score=1.0, sparse_score=1.0, chunk_index=0)


@pytest.fixture
async def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A real SQLite file, a fake model and judge, and a dict in place of the Qdrant cache."""
    entries: dict[str, Any] = {}
    monkeypatch.setattr(db_models, "DB_PATH", tmp_path / "test.db")
    await db_models.init_db()

    def search(*args: Any, **kwargs: Any) -> list[RankedResult]:
        return [HIT]

    async def answer(messages: Any, model: str | None = None) -> LLMResponse:
        return LLMResponse(content="Paris", model=model or "m", tokens_used=1, latency_ms=1)

    async def judge(messages: Any, model: str | None = None) -> LLMResponse:
        prompt = messages[0]["content"]
        score = "0.25" if "hallucination rate" in prompt else "0.75"
        if "Ground Truth Answer" in prompt:
            score = "1.0" if CHUNK in prompt else "0.0"
        return LLMResponse(content=score, model="judge", tokens_used=1, latency_ms=1)

    async def lookup(query: str, collection: str) -> Any:
        return entries.get(query)

    async def store(query: str, collection: str, result: Any) -> None:
        entries[query] = result

    monkeypatch.setattr(eval_pipeline, "hybrid_search", search)
    monkeypatch.setattr(eval_pipeline, "generate", answer)
    monkeypatch.setattr(eval_metrics, "generate", judge)
    monkeypatch.setattr(query_cache, "cache_lookup", lookup)
    monkeypatch.setattr(query_cache, "cache_store", store)
    return entries


async def _get(path: str) -> dict[str, Any]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        result: dict[str, Any] = (await client.get(path)).json()
        return result


async def test_lightweight_scores_leave_unmeasured_metrics_empty(cache: dict[str, Any]) -> None:
    result = await eval_pipeline.run_query_pipeline(QUESTION, "docs")

    metrics = await _get("/api/metrics")
    assert metrics["avg_faithfulness"] == pytest.approx(0.75)
    assert metrics["avg_hallucination_rate"] is None

    row = await _get(f"/api/metrics/{result.query_id}")
    assert row["hallucination_rate"] is None
    assert row["context_precision"] is None


async def test_batch_scores_questions_that_are_already_cached(cache: dict[str, Any]) -> None:
    await eval_pipeline.run_query_pipeline(QUESTION, "docs")
    assert QUESTION in cache
    test_set = await create_test_set(
        "capitals", "docs", [{"question": QUESTION, "ground_truth": "Paris"}]
    )

    first = await eval_pipeline.run_batch_eval(test_set["id"])
    second = await eval_pipeline.run_batch_eval(test_set["id"])

    for run in (first, second):
        assert run["evaluated"] == run["total_questions"] == 1
        assert run["avg_hallucination_rate"] == pytest.approx(0.25)


async def test_batch_judges_recall_on_whole_chunks_and_leaves_the_cache_alone(
    cache: dict[str, Any],
) -> None:
    test_set = await create_test_set(
        "capitals", "docs", [{"question": QUESTION, "ground_truth": "Paris"}]
    )
    run = await eval_pipeline.run_batch_eval(test_set["id"])

    assert run["results"][0]["context_recall"] == pytest.approx(1.0)
    logged = await db_models.get_metrics("docs")
    assert [row["context_recall"] for row in logged] == [pytest.approx(1.0)]
    assert cache == {}
