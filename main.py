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

from budget import BudgetTracker, Watermark, extract_cost
from cache import SemanticCache, load_sentence_transformer
from feedback import FeedbackLoop, ResponseRecord, text_hash
from freshness import FreshnessPolicy
from tuner import ThresholdTuner, TuningConfig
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
    # Used to estimate cost when the provider does not report it,
    # e.g. {"input": 2.0, "output": 10.0} in USD per million tokens.
    price_per_million: Optional[dict] = None
    # Extra fields merged into every request sent to this upstream.
    extra_body: Optional[dict] = None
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
                price_per_million=item.get("price_per_million"),
                extra_body=item.get("extra_body"),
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


def load_budget() -> Optional[BudgetTracker]:
    if not CONFIG_PATH.exists():
        return None
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("budget", {})
    if not cfg.get("enabled", False):
        return None
    watermarks = None
    if cfg.get("watermarks"):
        watermarks = [
            Watermark(w["name"], w["at"], w.get("threshold"), w.get("block_tiers", []))
            for w in cfg["watermarks"]
        ]
    return BudgetTracker(
        daily_limit_usd=cfg.get("daily_limit_usd"),
        total_limit_usd=cfg.get("total_limit_usd"),
        watermarks=watermarks,
        state_path=Path(cfg.get("state_file", "budget_state.json")),
    )


def load_feedback() -> Optional[FeedbackLoop]:
    if not CONFIG_PATH.exists():
        return None
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("feedback", {})
    if not cfg.get("enabled", False):
        return None
    return FeedbackLoop(
        negative_similarity=cfg.get("negative_similarity", 0.88),
        signature_ttl_seconds=cfg.get("signature_ttl_hours", 168) * 3600,
        resubmit_window_seconds=cfg.get("resubmit_window_seconds", 60),
        followup_window_seconds=cfg.get("followup_window_seconds", 600),
    )


UPSTREAMS = load_upstreams()
CACHE_CONFIG = load_cache_config()
ROUTER = load_router()
BUDGET = load_budget()
FEEDBACK = load_feedback()
def load_tuner() -> Optional[ThresholdTuner]:
    if not CONFIG_PATH.exists():
        return None
    cfg = dict(json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("tuning", {}))
    if not cfg.pop("enabled", False):
        return None
    state_file = cfg.pop("state_file", "tuner_state.json")
    known = TuningConfig.__dataclass_fields__.keys()
    return ThresholdTuner(
        TuningConfig(**{k: v for k, v in cfg.items() if k in known}),
        state_path=Path(state_file),
        low_tier=ROUTER.low_tier if ROUTER else "cheap",
    )


TUNER = load_tuner()
if TUNER and FEEDBACK:
    FEEDBACK.on_negative = TUNER.on_negative

FRESHNESS = FreshnessPolicy(
    ttls=CACHE_CONFIG.get("ttl_by_freshness"),
    refusal_max_chars=CACHE_CONFIG.get("refusal_max_chars", 400),
)
if BUDGET:
    logger.info(
        "budget watermarks enabled (daily limit %s, total limit %s)", BUDGET.daily_limit, BUDGET.total_limit
    )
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
    if TUNER:
        TUNER.apply_saved(ROUTER, app.state.cache)
    yield
    await app.state.client.aclose()


app = FastAPI(title="Mini LLM Gateway", lifespan=lifespan)


def candidate_order(tier: Optional[str] = None, blocked_tiers: Optional[set[str]] = None) -> list[Upstream]:
    """Order in which upstreams are tried.

    Upstreams in the chosen tier come first, then all others as a last
    resort (so a request still gets answered if a whole tier is down).
    Within each group, healthy upstreams keep their configured priority
    and upstreams in cooldown go last, so a request is never rejected
    outright just because every upstream recently failed.

    Tiers blocked by the budget policy are left out completely."""
    blocked = blocked_tiers or set()
    pool = [u for u in UPSTREAMS if u.tier not in blocked]

    def by_health(group: list[Upstream]) -> list[Upstream]:
        return [u for u in group if u.is_available()] + [u for u in group if not u.is_available()]

    if tier is None:
        return by_health(pool)
    primary = [u for u in pool if u.tier == tier]
    others = [u for u in pool if u.tier != tier]
    return by_health(primary) + by_health(others)


def build_payload(body: dict, upstream: Upstream) -> dict:
    payload = dict(body)
    if upstream.model:
        payload["model"] = upstream.model
    if upstream.extra_body:
        payload.update(upstream.extra_body)
    if payload.get("stream") and "stream_options" not in payload:
        # Ask for token usage in the final stream chunk so cost can be tracked.
        payload["stream_options"] = {"include_usage": True}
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
    request_id = uuid.uuid4().hex
    cache: Optional[SemanticCache] = request.app.state.cache

    # Embed the conversation once; the vector is shared by the cache and
    # the feedback loop.
    if cache is not None:
        context_text = cache.request_text(body)
    else:
        context_text = json.dumps(body.get("messages", []), sort_keys=True, ensure_ascii=False)
    vector = None
    if cache is not None and body.get("messages"):
        vector = await run_in_threadpool(cache.embed, context_text)

    # Feedback loop: a rejected previous answer, or a question similar to
    # one that was rejected before, is escalated to the strong tier and
    # skips the cache.
    escalation: Optional[str] = None
    if FEEDBACK:
        signal = FEEDBACK.detect_implicit(body, context_text)
        if signal:
            FEEDBACK.apply_negative(signal.record, signal.reason, cache)
            FEEDBACK.stats["escalated_by_feedback"] += 1
            escalation = signal.reason
        elif vector is not None and FEEDBACK.matches_negative(vector) is not None:
            FEEDBACK.stats["escalated_by_signature"] += 1
            escalation = "known_hard"
        if escalation:
            logger.info("request escalated to strong tier (%s)", escalation)

    # Complexity routing. Clients can force a tier with the header
    # "X-Gateway-Tier: cheap" or "X-Gateway-Tier: strong".
    # The budget policy can raise the routing threshold or block tiers;
    # it still applies to escalated requests.
    policy = BUDGET.policy() if BUDGET else None
    blocked_tiers = policy.blocked_tiers if policy else set()

    decision: Optional[RoutingDecision] = None
    if ROUTER:
        forced_tier = ROUTER.high_tier if escalation else request.headers.get("x-gateway-tier")
        decision = ROUTER.route(
            body,
            forced_tier,
            threshold=policy.threshold if policy else None,
            blocked_tiers=blocked_tiers,
        )
        logger.info(
            "routed to tier %s (score %.3f, signals %s%s)", decision.tier, decision.score, decision.signals,
            ", downgraded by budget" if decision.budget_downgraded else "",
        )
    tier = decision.tier if decision else None
    routing_headers = {"X-Gateway-Request-Id": request_id}
    if decision:
        routing_headers["X-Gateway-Tier"] = decision.tier
        routing_headers["X-Gateway-Complexity"] = f"{decision.score:.3f}"
    if policy:
        routing_headers["X-Gateway-Budget-Level"] = policy.level
    if escalation:
        routing_headers["X-Gateway-Escalated"] = escalation

    def remember(answer: str, served_tier: Optional[str], from_cache: bool = False,
                 cache_partition: Optional[str] = None, cache_entry_id: Optional[str] = None) -> None:
        if FEEDBACK and answer:
            FEEDBACK.remember(ResponseRecord(
                request_id=request_id,
                context_hash=text_hash(context_text),
                answer_hash=text_hash(answer),
                vector=vector,
                tier=served_tier,
                from_cache=from_cache,
                cache_partition=cache_partition,
                cache_entry_id=cache_entry_id,
                created_at=time.time(),
            ))

    # Semantic cache. Clients can skip it by sending the header
    # "Cache-Control: no-cache". A request escalated because its previous
    # answer was just rejected never reads from the cache. A request that
    # merely resembles an earlier rejected question ("known_hard") may only
    # reuse strong-tier answers. Escalated answers are still stored.
    store_ok = (
        cache is not None
        and vector is not None
        and "no-cache" not in request.headers.get("cache-control", "")
        and cache.is_cacheable(body)
    )
    # Freshness: real-time questions are neither served from nor written to
    # the cache; other answers get a TTL matching how fast they go stale.
    freshness = FRESHNESS.classify(body) if store_ok else None
    if freshness:
        routing_headers["X-Gateway-Freshness"] = freshness.level
        if freshness.ttl_seconds <= 0:
            store_ok = False
    lookup_ok = store_ok and escalation in (None, "known_hard")
    partition = None
    if store_ok:
        # Answers from different tiers are kept apart.
        base_key = cache.partition_key(body)
        partition = f"{tier}|{base_key}"
    if lookup_ok:
        partitions = [partition]
        if escalation == "known_hard" and ROUTER and tier != ROUTER.high_tier:
            # Budget blocked the strong tier; a stored strong answer is still free to reuse.
            partitions = [f"{ROUTER.high_tier}|{base_key}"]
        elif ROUTER and tier == ROUTER.low_tier:
            # A cheap-tier request may reuse a strong-tier answer: it costs
            # nothing and is likely better than a fresh cheap answer.
            partitions = [f"{ROUTER.high_tier}|{base_key}", partition]
        hit = cache.lookup(partitions, vector)
        if hit:
            hit_tier = hit.partition.split("|", 1)[0]
            remember(hit.content, hit_tier, True, hit.partition, hit.entry_id)
            if TUNER:
                TUNER.on_cache_hit()
                TUNER.maybe_adjust(ROUTER, cache, policy.level if policy else None)
            headers = {
                **routing_headers,
                "X-Gateway-Cache": "HIT",
                "X-Gateway-Cache-Tier": hit_tier,
                "X-Gateway-Cache-Similarity": f"{hit.similarity:.3f}",
            }
            if is_stream:
                return StreamingResponse(
                    cached_stream(hit.content, hit.model, hit.finish_reason),
                    media_type="text/event-stream",
                    headers=headers,
                )
            return JSONResponse(content=cached_completion(hit.content, hit.model, hit.finish_reason), headers=headers)

    def save_to_cache(content: str, model: str, finish_reason: str) -> Optional[str]:
        if not store_ok:
            return None
        # Pre-write quality gate: empty answers, false refusals and error
        # text are never cached.
        issue = FRESHNESS.quality_issue(content)
        if issue:
            logger.info("answer not cached: failed quality gate (%s)", issue)
            return None
        return cache.store(partition, vector, content, model, finish_reason, freshness.ttl_seconds)

    def record_cost(usage: Optional[dict], upstream: Upstream) -> None:
        if BUDGET:
            BUDGET.record(extract_cost(usage, upstream.price_per_million))

    for upstream in candidate_order(tier, blocked_tiers):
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
        if TUNER:
            TUNER.on_answer(upstream.tier)
            TUNER.maybe_adjust(ROUTER, cache, policy.level if policy else None)
        if tier and upstream.tier != tier:
            ROUTER.stats["cross_tier_fallbacks"] += 1
            logger.warning("tier %s unavailable, served by %s (tier %s)", tier, upstream.name, upstream.tier)
        if store_ok:
            headers["X-Gateway-Cache"] = "MISS" if lookup_ok else "BYPASS"
        if attempts:
            logger.info("request served by %s after %d failed attempt(s)", upstream.name, len(attempts))

        if not is_stream:
            data = resp.json()
            record_cost(data.get("usage"), upstream)
            try:
                choice = data["choices"][0]
                content = choice["message"].get("content") or ""
                entry_id = None
                if not choice["message"].get("tool_calls"):
                    entry_id = save_to_cache(
                        content,
                        data.get("model", body.get("model", "")),
                        choice.get("finish_reason") or "stop",
                    )
                remember(content, upstream.tier, False, partition if entry_id else None, entry_id)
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
                record_cost(collector.usage, upstream)
                if collector.completed and not collector.has_tool_calls:
                    entry_id = save_to_cache(
                        collector.text, collector.model or body.get("model", ""), collector.finish_reason
                    )
                    remember(collector.text, upstream.tier, False, partition if entry_id else None, entry_id)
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
        self.has_tool_calls = False
        self.usage: Optional[dict] = None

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
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            self.model = event.get("model") or self.model
            # Token usage (and cost) usually arrives in the last chunk,
            # which may have an empty "choices" list.
            if event.get("usage"):
                self.usage = event["usage"]
            try:
                choice = event["choices"][0]
            except (KeyError, IndexError, TypeError):
                continue
            delta = choice.get("delta") or {}
            if delta.get("tool_calls"):
                # Tool call answers are not cached.
                self.has_tool_calls = True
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
        "budget": BUDGET.status() if BUDGET else {"enabled": False},
        "feedback": FEEDBACK.status() if FEEDBACK else {"enabled": False},
        "freshness": FRESHNESS.status(),
        "tuning": TUNER.status(ROUTER, cache) if TUNER else {"enabled": False},
    }


@app.post("/v1/feedback")
async def feedback(request: Request):
    """Explicit feedback on an answer. Body: {"request_id": "...", "helpful": false}.
    The request id is returned in the X-Gateway-Request-Id response header."""
    if not FEEDBACK:
        return JSONResponse(status_code=404, content={"error": "feedback loop is disabled"})
    data = await request.json()
    accepted = FEEDBACK.explicit(str(data.get("request_id", "")), bool(data.get("helpful", False)), request.app.state.cache)
    if not accepted:
        return JSONResponse(status_code=404, content={"error": "unknown or expired request_id"})
    return {"accepted": True}


@app.post("/cache/clear")
async def clear_cache(request: Request):
    cache = request.app.state.cache
    if cache:
        cache.clear()
    return {"cleared": cache is not None}
