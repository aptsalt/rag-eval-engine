from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client import QdrantClient

import src.caching.query_cache as query_cache
import src.db.models as db_models
import src.evaluation.eval_pipeline as eval_pipeline
import src.evaluation.metrics as eval_metrics
import src.routes.query as query_routes
from src.config import settings
from src.generation.cost_tracker import calculate_cost
from src.generation.llm_client import LLMResponse
from src.main import app


@pytest.fixture
async def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[AsyncClient]:
    monkeypatch.setattr(db_models, "DB_PATH", tmp_path / "test.db")
    await db_models.init_db()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


class TestApiKey:
    async def test_open_when_unset(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "api_key", None)
        assert (await client.get("/api/settings")).status_code == 200

    async def test_every_non_health_route_needs_the_key(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "api_key", "secret-key")
        checked = 0
        for path, operations in app.openapi()["paths"].items():
            if path == "/health":
                continue
            url = path.replace("{", "").replace("}", "")
            for method in operations:
                response = await client.request(method.upper(), url)
                assert response.status_code == 401, f"{method} {path}"
                checked += 1
        assert checked > 15
        for path in ("/docs", "/openapi.json"):
            assert (await client.get(path)).status_code == 401
        assert (await client.get("/health")).status_code == 200

    @pytest.mark.parametrize(
        ("headers", "status"),
        [
            ({"Authorization": "Bearer secret-key"}, 200),
            ({"X-API-Key": "secret-key"}, 200),
            ({"Authorization": "Bearer wrong"}, 401),
        ],
    )
    async def test_accepted_headers(
        self,
        client: AsyncClient,
        monkeypatch: pytest.MonkeyPatch,
        headers: dict[str, str],
        status: int,
    ) -> None:
        monkeypatch.setattr(settings, "api_key", "secret-key")
        assert (await client.get("/api/settings", headers=headers)).status_code == status

    async def test_preflight_is_not_blocked(
        self, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "api_key", "secret-key")
        response = await client.options(
            "/api/settings",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert response.status_code == 200


class TestCost:
    @pytest.mark.parametrize(
        ("model", "per_million_in_and_out"),
        [
            ("gpt-4o-mini", 0.75),
            ("gpt-4o-mini-2024-07-18", 0.75),
            ("gpt-4o", 12.50),
            ("o1-mini", 15.00),
            ("o1", 75.00),
            ("gpt-4-turbo", 40.00),
            ("claude-sonnet-5-6", 12.00),
            ("qwen2.5-coder:14b", 0.0),
        ],
    )
    def test_most_specific_price_wins(self, model: str, per_million_in_and_out: float) -> None:
        cost = calculate_cost(model, 1_000_000, 1_000_000)
        assert cost == pytest.approx(per_million_in_and_out)


class TestStreamedQueries:
    @pytest.fixture
    def fake_llm(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        state: dict[str, Any] = {"stored": [], "cached": None, "fail": False}

        class Hit:
            text = "Paris is the capital of France."

        def search(*args: Any, **kwargs: Any) -> list[Any]:
            return [Hit()]

        def prompt(query: str, results: list[Any]) -> tuple[str, str, list[dict[str, Any]]]:
            return "system", query, [{"index": 1, "text": Hit.text, "source": "a.txt"}]

        async def stream(messages: Any, model: str) -> AsyncIterator[str]:
            yield "Pa"
            if state["fail"]:
                raise RuntimeError("model went away")
            yield "ris"

        async def judge(messages: Any, model: str | None = None) -> LLMResponse:
            return LLMResponse(content="0.9", model="judge", tokens_used=1, latency_ms=1)

        async def lookup(query: str, collection: str) -> Any:
            return state["cached"]

        async def store(query: str, collection: str, result: Any) -> None:
            state["stored"].append(result)

        monkeypatch.setattr(eval_pipeline, "hybrid_search", search)
        monkeypatch.setattr(eval_pipeline, "build_prompt", prompt)
        monkeypatch.setattr(query_routes, "generate_stream", stream)
        monkeypatch.setattr(query_routes, "cache_lookup", lookup)
        monkeypatch.setattr(query_cache, "cache_store", store)
        monkeypatch.setattr(eval_metrics, "generate", judge)
        return state

    async def _metrics(self, client: AsyncClient) -> dict[str, Any]:
        result: dict[str, Any] = (await client.get("/api/metrics")).json()
        return result

    async def test_logged_evaluated_and_cached(
        self, client: AsyncClient, fake_llm: dict[str, Any]
    ) -> None:
        response = await client.post("/api/query", json={"query": "capital?", "stream": True})
        assert '"type": "done"' in response.text
        metrics = await self._metrics(client)
        assert metrics["total_queries"] == 1
        assert metrics["avg_faithfulness"] == pytest.approx(0.9)
        assert metrics["avg_relevance"] == pytest.approx(0.9)
        assert [r.answer for r in fake_llm["stored"]] == ["Paris"]

    async def test_evaluation_can_be_turned_off(
        self, client: AsyncClient, fake_llm: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(settings, "eval_on_query", False)
        await client.post("/api/query", json={"query": "capital?", "stream": True})
        metrics = await self._metrics(client)
        assert metrics["total_queries"] == 1
        assert metrics["avg_faithfulness"] is None

    async def test_cache_hit_is_replayed_without_generating(
        self, client: AsyncClient, fake_llm: dict[str, Any]
    ) -> None:
        fake_llm["cached"] = query_cache.CachedResult("cached answer", [], None, "m", 0, 1, 1)
        response = await client.post("/api/query", json={"query": "capital?", "stream": True})
        assert "cached answer" in response.text
        assert (await self._metrics(client))["total_queries"] == 0

    async def test_unfinished_stream_is_not_recorded(
        self, client: AsyncClient, fake_llm: dict[str, Any]
    ) -> None:
        fake_llm["fail"] = True
        with pytest.raises(RuntimeError):
            await client.post("/api/query", json={"query": "capital?", "stream": True})
        assert (await self._metrics(client))["total_queries"] == 0
        assert fake_llm["stored"] == []


async def test_second_streamed_query_is_served_from_the_real_cache(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    qdrant = QdrantClient(":memory:")
    generated: list[str] = []

    async def stream(messages: Any, model: str) -> AsyncIterator[str]:
        generated.append(model)
        yield "Paris"

    monkeypatch.setattr(query_cache, "get_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(query_cache, "embed_texts", lambda texts: [[1.0] * 384 for _ in texts])
    monkeypatch.setattr(eval_pipeline, "hybrid_search", lambda *args: [])
    monkeypatch.setattr(query_routes, "generate_stream", stream)
    monkeypatch.setattr(settings, "eval_on_query", False)
    await query_cache.ensure_cache_collection()

    body = {"query": "capital?", "stream": True}
    await client.post("/api/query", json=body)
    second = await client.post("/api/query", json=body)

    assert len(generated) == 1
    assert '"cache_hit": true' in second.text


def test_cache_point_id_is_stable_across_processes() -> None:
    assert query_cache._point_id("What is RAG?", "documents") == int(
        query_cache._query_hash("What is RAG?", "documents")[:15], 16
    )
