import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse

from cache import SemanticCache, load_sentence_transformer
from router import ComplexityRouter, RoutingDecision

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("gateway")

CONFIG_PATH = Path(os.getenv("UPSTREAMS_CONFIG", "upstreams.json"))

# Status codes that indicate a problem on the upstream side; anything else
# (e.g. 400, 401, 404) is treated as a client error and returned as-is.
# 402 (out of credits) is included because another upstream, such as a free
# or local model, can still answer.
RETRYABLE_STATUS = {402, 408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class Upstream:
    name: str
    base_url: str
    api_key: Optional[str] = None
    model: Optional[str] = None
    tier: Optional[str] = None
    timeout: float = 60.0
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    consecutive_failures: int = field(default=0, init=False)
    open_until: float = field(default=0.0, init=False)

    @property
    def url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def is_available(self) -> bool:
        return time.monotonic() >= self.open_until

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.open_until = 0.0

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.open_until = time.monotonic() + self.cooldown_seconds
            logger.warning(
                "upstream %s marked unavailable for %.0fs after %d consecutive failures",
                self.name, self.cooldown_seconds, self.consecutive_failures,
            )

    def status(self) -> dict:
        remaining = max(0.0, self.open_until - time.monotonic())
        return {
            "name": self.name,
            "available": self.is_available(),
            "consecutive_failures": self.consecutive_failures,
            "cooldown_remaining_seconds": round(remaining, 1),
        }


def load_upstreams() -> list[Upstream]:
    """Load upstreams from the JSON config file, falling back to the single
    upstream defined by UPSTREAM_BASE_URL / UPSTREAM_API_KEY in .env."""
    if CONFIG_PATH.exists():
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        defaults = raw.get("defaults", {})
        upstreams = []
        for item in raw["upstreams"]:
            if item.get("enabled", True) is False:
                continue
            # Both the URL and the key may be given directly or read from an
            # env var. Upstreams without "api_key_env" (e.g. a local Ollama)
            # are called without an Authorization header.
            base_url = item.get("base_url") or os.getenv(item.get("base_url_env", ""), "")
            if not base_url:
                logger.warning("skipping upstream %s: no base_url configured", item["name"])
                continue
            key_env = item.get("api_key_env")
            api_key = os.getenv(key_env) if key_env else None
            if key_env and not api_key:
                logger.warning("skipping upstream %s: env var %s is not set", item["name"], key_env)
                continue
            upstreams.append(Upstream(
                name=item["name"],
                base_url=base_url,
                api_key=api_key,
                model=item.get("model"),
                tier=item.get("tier"),
                timeout=item.get("timeout", defaults.get("timeout", 60.0)),
                failure_threshold=item.get("failure_threshold", defaults.get("failure_threshold", 3)),
                cooldown_seconds=item.get("cooldown_seconds", defaults.get("cooldown_seconds", 30.0)),
            ))
        if not upstreams:
            raise RuntimeError(f"no usable upstreams in {CONFIG_PATH}")
        return upstreams

    base_url = os.getenv("UPSTREAM_BASE_URL")
    api_key = os.getenv("UPSTREAM_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError("no upstreams.json found and UPSTREAM_BASE_URL / UPSTREAM_API_KEY are not set")
    return [Upstream(name="default", base_url=base_url, api_key=api_key)]


def load_cache_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("cache", {})
    return {}


def load_router() -> Optional[ComplexityRouter]:
    if not CONFIG_PATH.exists():
        return None
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("routing", {})
    if not cfg.get("enabled", False):
        return None
    return ComplexityRouter(
        threshold=cfg.get("threshold", 0.4),
        low_tier=cfg.get("low_tier", "cheap"),
        high_tier=cfg.get("high_tier", "strong"),
        weights=cfg.get("weights"),
    )


UPSTREAMS = load_upstreams()
CACHE_CONFIG = load_cache_config()
ROUTER = load_router()
if ROUTER:
    logger.info("complexity routing enabled (threshold %.2f)", ROUTER.threshold)
logger.info("loaded upstreams in priority order: %s", ", ".join(u.name for u in UPSTREAMS))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.client = httpx.AsyncClient()
    app.state.cache = None
    embed = None
    if CACHE_CONFIG.get("enabled", False):
        try:
            embed = await run_in_threadpool(
                load_sentence_transformer, CACHE_CONFIG.get("embedding_model", "BAAI/bge-small-en-v1.5")
            )
        except ImportError:
            logger.error("sentence-transformers is not installed; running without semantic cache")
            embed = None
    if CACHE_CONFIG.get("enabled", False) and embed is not None:
        app.state.cache = SemanticCache(
            embed=embed,
            similarity_threshold=CACHE_CONFIG.get("similarity_threshold", 0.9),
            ttl_seconds=CACHE_CONFIG.get("ttl_seconds", 3600),
            max_entries=CACHE_CONFIG.get("max_entries", 1000),
            max_context_messages=CACHE_CONFIG.get("max_context_messages", 6),
        )
        logger.info("semantic cache enabled")
    yield
    await app.state.client.aclose()


app = FastAPI(title="Mini LLM Gateway", lifespan=lifespan)


def candidate_order(tier: Optional[str] = None) -> list[Upstream]:
    """Order in which upstreams are tried.

    Upstreams in the chosen tier come first, then all others as a last
    resort (so a request still gets answered if a whole tier is down).
    Within each group, healthy upstreams keep their configured priority
    and upstreams in cooldown go last, so a request is never rejected
    outright just because every upstream recently failed."""
    def by_health(group: list[Upstream]) -> list[Upstream]:
        return [u for u in group if u.is_available()] + [u for u in group if not u.is_available()]

    if tier is None:
        return by_health(UPSTREAMS)
    primary = [u for u in UPSTREAMS if u.tier == tier]
    others = [u for u in UPSTREAMS if u.tier != tier]
    return by_health(primary) + by_health(others)


def build_payload(body: dict, upstream: Upstream) -> dict:
    payload = dict(body)
    if upstream.model:
        payload["model"] = upstream.model
    return payload


def build_headers(upstream: Upstream) -> dict:
    headers = {"Content-Type": "application/json"}
    if upstream.api_key:
        headers["Authorization"] = f"Bearer {upstream.api_key}"
    return headers


def error_response(status_code: int, message: str, attempts: list[dict]) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": "gateway_error", "attempts": attempts}},
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    client: httpx.AsyncClient = request.app.state.client
    is_stream = bool(body.get("stream", False))
    attempts: list[dict] = []

    # Complexity routing. Clients can force a tier with the header
    # "X-Gateway-Tier: cheap" or "X-Gateway-Tier: strong".
    decision: Optional[RoutingDecision] = None
    if ROUTER:
        decision = ROUTER.route(body, request.headers.get("x-gateway-tier"))
        logger.info("routed to tier %s (score %.3f, signals %s)", decision.tier, decision.score, decision.signals)
    tier = decision.tier if decision else None
    routing_headers = (
        {"X-Gateway-Tier": decision.tier, "X-Gateway-Complexity": f"{decision.score:.3f}"} if decision else {}
    )

    # Semantic cache lookup. Clients can skip it by sending the header
    # "Cache-Control: no-cache".
    cache: Optional[SemanticCache] = request.app.state.cache
    use_cache = (
        cache is not None
        and "no-cache" not in request.headers.get("cache-control", "")
        and cache.is_cacheable(body)
    )
    partition = vector = None
    if use_cache:
        # Answers from different tiers are kept apart.
        partition = f"{tier}|{cache.partition_key(body)}"
        vector = await run_in_threadpool(cache.embed, cache.request_text(body))
        hit = cache.lookup(partition, vector)
        if hit:
            headers = {
                **routing_headers,
                "X-Gateway-Cache": "HIT",
                "X-Gateway-Cache-Similarity": f"{hit.similarity:.3f}",
            }
            if is_stream:
                return StreamingResponse(
                    cached_stream(hit.content, hit.model, hit.finish_reason),
                    media_type="text/event-stream",
                    headers=headers,
                )
            return JSONResponse(content=cached_completion(hit.content, hit.model, hit.finish_reason), headers=headers)

    def save_to_cache(content: str, model: str, finish_reason: str) -> None:
        if use_cache:
            cache.store(partition, vector, content, model, finish_reason)

    for upstream in candidate_order(tier):
        req = client.build_request(
            "POST",
            upstream.url,
            json=build_payload(body, upstream),
            headers=build_headers(upstream),
            timeout=upstream.timeout,
        )
        try:
            resp = await client.send(req, stream=is_stream)
        except httpx.HTTPError as exc:
            upstream.record_failure()
            attempts.append({"upstream": upstream.name, "error": type(exc).__name__})
            logger.warning("upstream %s failed: %r, trying next", upstream.name, exc)
            continue

        if resp.status_code != 200:
            detail = (await resp.aread()).decode(errors="replace")
            await resp.aclose()
            if resp.status_code in RETRYABLE_STATUS:
                upstream.record_failure()
                attempts.append({"upstream": upstream.name, "status": resp.status_code})
                logger.warning("upstream %s returned %d, trying next", upstream.name, resp.status_code)
                continue
            # Client-side error: another upstream would reject it too.
            return JSONResponse(
                status_code=resp.status_code,
                content=_safe_json(detail),
                headers={"X-Gateway-Upstream": upstream.name},
            )

        upstream.record_success()
        headers = {**routing_headers, "X-Gateway-Upstream": upstream.name}
        if tier and upstream.tier != tier:
            ROUTER.stats["cross_tier_fallbacks"] += 1
            logger.warning("tier %s unavailable, served by %s (tier %s)", tier, upstream.name, upstream.tier)
        if use_cache:
            headers["X-Gateway-Cache"] = "MISS"
        if attempts:
            logger.info("request served by %s after %d failed attempt(s)", upstream.name, len(attempts))

        if not is_stream:
            data = resp.json()
            try:
                choice = data["choices"][0]
                if not choice["message"].get("tool_calls"):
                    save_to_cache(
                        choice["message"].get("content") or "",
                        data.get("model", body.get("model", "")),
                        choice.get("finish_reason") or "stop",
                    )
            except (KeyError, IndexError, TypeError):
                pass
            return JSONResponse(content=data, headers=headers)

        # Failover is only possible before the first byte reaches the client.
        # If the stream breaks midway, emit an SSE error event and stop.
        async def relay(resp: httpx.Response = resp, upstream: Upstream = upstream):
            # While relaying, also collect the text so a complete answer
            # can be stored in the cache once the stream finishes.
            collector = StreamCollector()
            try:
                async for chunk in resp.aiter_bytes():
                    collector.feed(chunk)
                    yield chunk
                if collector.completed:
                    save_to_cache(collector.text, collector.model or body.get("model", ""), collector.finish_reason)
            except httpx.HTTPError as exc:
                upstream.record_failure()
                logger.warning("stream from %s broke midway: %r", upstream.name, exc)
                err = {"error": {"message": "upstream stream interrupted", "type": "gateway_error"}}
                yield f"data: {json.dumps(err)}\n\n".encode()
            finally:
                await resp.aclose()

        return StreamingResponse(relay(), media_type="text/event-stream", headers=headers)

    return error_response(502, "all upstreams failed", attempts)


class StreamCollector:
    """Parses SSE chunks from the upstream and accumulates the answer text."""

    def __init__(self):
        self._buffer = b""
        self._parts: list[str] = []
        self.model = ""
        self.finish_reason = ""
        self.completed = False

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                self.completed = True
                continue
            try:
                event = json.loads(payload)
                self.model = event.get("model") or self.model
                choice = event["choices"][0]
            except (ValueError, KeyError, IndexError, TypeError):
                continue
            delta = choice.get("delta") or {}
            if delta.get("tool_calls"):
                # Tool call answers are not cached.
                self.completed = False
                self._parts = []
                self._buffer = b""
                return
            if delta.get("content"):
                self._parts.append(delta["content"])
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]


def cached_completion(content: str, model: str, finish_reason: str) -> dict:
    """Build a normal (non-streaming) OpenAI response from a cached answer."""
    return {
        "id": f"chatcmpl-cache-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def cached_stream(content: str, model: str, finish_reason: str):
    """Replay a cached answer in the streaming (SSE) format, so streaming
    clients work the same way whether or not the answer came from cache."""
    base = {
        "id": f"chatcmpl-cache-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
    }
    first = {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}]}
    last = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
    yield f"data: {json.dumps(first)}\n\n".encode()
    yield f"data: {json.dumps(last)}\n\n".encode()
    yield b"data: [DONE]\n\n"


def _safe_json(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return {"error": {"message": text, "type": "upstream_error"}}


@app.get("/health")
async def health(request: Request):
    cache = request.app.state.cache
    return {
        "upstreams": [u.status() for u in UPSTREAMS],
        "cache": cache.status() if cache else {"enabled": False},
        "routing": ROUTER.status() if ROUTER else {"enabled": False},
    }


@app.post("/cache/clear")
async def clear_cache(request: Request):
    cache = request.app.state.cache
    if cache:
        cache.clear()
    return {"cleared": cache is not None}
