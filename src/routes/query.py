from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from src.caching.query_cache import cache_lookup
from src.config import settings
from src.evaluation.eval_pipeline import record_query, retrieve_context, run_query_pipeline
from src.generation.llm_client import generate_stream, usage_for_stream

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["query"])


class QueryRequest(BaseModel):
    query: str
    collection: str = "documents"
    top_k: int = 5
    model: str | None = None
    stream: bool = False
    evaluate: bool = True
    auto_tune: bool = False


class SourceInfo(BaseModel):
    index: int
    text: str
    source: str
    score: float
    chunk_index: int


class EvalScoresResponse(BaseModel):
    faithfulness: float
    relevance: float
    hallucination_rate: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    latency_retrieval_ms: float
    latency_generation_ms: float


class QueryResponse(BaseModel):
    query_id: str
    answer: str
    sources: list[dict[str, Any]]
    eval_scores: EvalScoresResponse | None = None
    tokens_used: int
    latency_ms: float
    model: str
    cache_hit: bool = False
    cost_usd: float = 0.0


@router.post("/query", response_model=None)
async def query_rag(request: QueryRequest) -> QueryResponse | StreamingResponse:
    if request.stream:
        return await _stream_query(request)

    result = await run_query_pipeline(
        query=request.query,
        collection=request.collection,
        top_k=request.top_k,
        model=request.model,
        evaluate=request.evaluate and settings.eval_on_query,
        lightweight_eval=settings.eval_lightweight,
        auto_tune=request.auto_tune,
    )

    eval_response = None
    if result.eval_scores:
        eval_response = EvalScoresResponse(
            faithfulness=result.eval_scores.faithfulness,
            relevance=result.eval_scores.relevance,
            hallucination_rate=result.eval_scores.hallucination_rate,
            context_precision=result.eval_scores.context_precision,
            context_recall=result.eval_scores.context_recall,
            latency_retrieval_ms=result.eval_scores.latency_retrieval_ms,
            latency_generation_ms=result.eval_scores.latency_generation_ms,
        )

    return QueryResponse(
        query_id=result.query_id,
        answer=result.answer,
        sources=result.sources,
        eval_scores=eval_response,
        tokens_used=result.tokens_used,
        latency_ms=result.latency_ms,
        model=result.model,
        cache_hit=result.cache_hit,
        cost_usd=result.cost_usd,
    )


def _sse(kind: str, data: Any) -> str:
    return f"data: {json.dumps({'type': kind, 'data': data})}\n\n"


async def _stream_query(request: QueryRequest) -> StreamingResponse:
    query_id = str(uuid.uuid4())
    model = request.model or settings.default_model
    completed: list[dict[str, Any]] = []

    async def event_generator() -> AsyncIterator[str]:
        start = time.perf_counter()

        cached = await cache_lookup(request.query, request.collection)
        if cached is not None:
            yield _sse("sources", cached.sources)
            yield _sse("token", cached.answer)
            yield _sse("done", {"answer": cached.answer, "cache_hit": True})
            return

        context = await retrieve_context(
            request.query, request.collection, request.top_k, auto_tune=request.auto_tune
        )
        yield _sse("sources", context.sources)

        generation_start = time.perf_counter()
        full_answer = ""
        async for chunk in generate_stream(context.messages, model):
            full_answer += chunk
            yield _sse("token", chunk)

        now = time.perf_counter()
        completed.append({
            "context": context,
            "response": usage_for_stream(context.messages, full_answer, model),
            "latency_generation_ms": (now - generation_start) * 1000,
            "latency_ms": (now - start) * 1000,
        })
        yield _sse("done", {"answer": full_answer})

    async def record_after_stream() -> None:
        # Empty when the answer came from the cache or the stream did not finish.
        for answered in completed:
            try:
                await record_query(
                    query_id=query_id,
                    query=request.query,
                    collection=request.collection,
                    model=model,
                    evaluate=request.evaluate and settings.eval_on_query,
                    lightweight_eval=settings.eval_lightweight,
                    **answered,
                )
            except Exception:
                logger.exception("Failed to record streamed query %s", query_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
        background=BackgroundTask(record_after_stream),
    )
