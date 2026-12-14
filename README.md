# LLM Gateway

An OpenAI-compatible gateway for large language models, built on FastAPI. Clients only change their `base_url`; the gateway decides which model answers, reuses earlier answers when the meaning matches, and keeps spending under control.

## Features

| Feature | What it does | Module |
|---|---|---|
| OpenAI-compatible proxy | `POST /v1/chat/completions`, streaming and non-streaming. Provider keys stay in `.env` on the server. | `main.py` |
| Multi-upstream failover | Upstreams are tried in priority order. Connection errors, timeouts, 402, 429 and 5xx move on to the next one; an upstream that keeps failing is paused for a while (circuit breaker). | `main.py` |
| Context-aware semantic cache | Requests are embedded locally (`BAAI/bge-small-en-v1.5`) together with the system prompt and recent turns. A similar enough earlier request returns the stored answer at no cost. | `cache.py` |
| Complexity routing | Each request gets a 0-1 complexity score (length, turns, code, math, reasoning cues). Below the threshold it goes to the `cheap` tier, above it to the `strong` tier. | `router.py` |
| Budget watermarks | Spend is tracked per response. As daily or total spend rises, routing to the strong tier is tightened in stages, then switched off, so service never stops. | `budget.py` |
| Cache-routing feedback loop | Negative feedback (a corrective follow-up, an immediate resubmission, or an explicit rating) invalidates the cache entry and sends similar questions straight to the strong tier. | `feedback.py` |
| Freshness-aware TTL and quality gate | Time-sensitive questions get short TTLs or are not cached. Empty answers, false refusals and error text are never cached. | `freshness.py` |
| Automatic threshold tuning | The cache similarity threshold and the routing threshold are adjusted from production statistics, in small steps and within safe bounds. | `tuner.py` |

## Request flow

```
client
  -> feedback check     (was the previous answer rejected? is this a known hard question?)
  -> budget policy      (current watermark level: threshold override / blocked tiers)
  -> complexity routing (cheap or strong tier)
  -> freshness check    (realtime questions skip the cache)
  -> semantic cache     (strong-tier answers first, then the routed tier)
  -> upstreams          (routed tier first, failover inside the tier, other tiers as last resort)
  -> record cost, quality gate, store in cache, feed the tuner
  -> client
```

## Project layout

```
main.py                  FastAPI app, request pipeline, failover, endpoints
cache.py                 semantic cache (embeddings, partitions, per-entry TTL)
router.py                complexity scoring and tier selection
budget.py                spend tracking and watermark policy
feedback.py              implicit/explicit feedback and negative signatures
freshness.py             freshness classification and pre-write quality gate
tuner.py                 automatic threshold tuning
upstreams.json           runtime configuration (upstreams and all features)
upstreams.example.json   configuration template
.env.example             environment variables template
test_client.py           minimal streaming client using the OpenAI SDK
```

Runtime state files, created automatically and ignored by git: `budget_state.json`, `tuner_state.json`.

## Getting started

Requirements: Python 3.11 or newer. Optional: [Ollama](https://ollama.com) for the local fallback model.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # sentence-transformers pulls in PyTorch, which takes a few minutes

cp .env.example .env                # then fill in UPSTREAM_API_KEY
# upstreams.json is already set up; see upstreams.example.json for more providers

# optional local fallback
ollama pull qwen2.5:3b

uvicorn main:app --reload
```

On first start the embedding model (about 130 MB) is downloaded from Hugging Face and cached locally. If `sentence-transformers` is missing, the gateway still runs without the semantic cache.

Then run the sample client:

```bash
python test_client.py
```

## Configuration

Everything lives in `upstreams.json`. Each feature section has an `enabled` switch.

| Section | Key settings |
|---|---|
| `defaults` | `timeout`, `failure_threshold` (failures before an upstream is paused), `cooldown_seconds` |
| `upstreams` | Ordered list. `name`, `tier`, `base_url` or `base_url_env`, `api_key_env` (omit for keyless upstreams such as Ollama), `model` (overrides the client's model), `timeout`, `price_per_million` (used when the provider does not report cost), `extra_body`, `enabled` |
| `cache` | `embedding_model`, `similarity_threshold`, `max_entries`, `max_context_messages`, `ttl_by_freshness`, `refusal_max_chars` |
| `routing` | `threshold`, `low_tier`, `high_tier`, optional `weights` |
| `budget` | `daily_limit_usd`, `total_limit_usd`, `watermarks` (`at` as a fraction of the limit, `threshold`, `block_tiers`) |
| `feedback` | `negative_similarity`, `resubmit_window_seconds`, `followup_window_seconds`, `signature_ttl_hours` |
| `tuning` | sample sizes, step sizes, bounds and `cooldown_seconds` for both thresholds |

Current tiers: `cheap` = `openrouter/free` with local Ollama `qwen2.5:3b` as backup; `strong` = `openai/gpt-6.2-sol` via OpenRouter.

If `upstreams.json` is missing, the gateway falls back to a single upstream from `UPSTREAM_BASE_URL` / `UPSTREAM_API_KEY` with all extra features off.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI-compatible chat completions |
| POST | `/v1/feedback` | Explicit feedback: `{"request_id": "...", "helpful": false}` |
| GET | `/health` | Upstreams, cache, routing, budget, feedback, freshness and tuning status |
| POST | `/cache/clear` | Empty the semantic cache |

### Request headers

| Header | Effect |
|---|---|
| `X-Gateway-Tier: cheap` or `strong` | Force a tier (budget limits still apply) |
| `Cache-Control: no-cache` | Skip the semantic cache for this request |

### Response headers

| Header | Meaning |
|---|---|
| `X-Gateway-Request-Id` | ID to use with `/v1/feedback` |
| `X-Gateway-Upstream` | Upstream that produced the answer |
| `X-Gateway-Tier`, `X-Gateway-Complexity` | Routed tier and complexity score |
| `X-Gateway-Cache` | `HIT`, `MISS`, or `BYPASS` (cache skipped on purpose) |
| `X-Gateway-Cache-Tier`, `X-Gateway-Cache-Similarity` | On a hit: which tier the cached answer came from, and how similar it was |
| `X-Gateway-Freshness` | `realtime`, `daily`, `periodic` or `stable` |
| `X-Gateway-Budget-Level` | `normal`, `caution`, `conserve` or `free_only` |
| `X-Gateway-Escalated` | Why the request was sent to the strong tier: `correction`, `resubmission` or `known_hard` |

## Testing each feature

Start the gateway, then use the commands below. `curl -i` shows the response headers.

```bash
ask() {
  curl -s -i http://localhost:8000/v1/chat/completions \
    -H 'Content-Type: application/json' "${@:2}" \
    -d "{\"model\": \"openrouter/free\", \"messages\": [{\"role\": \"user\", \"content\": \"$1\"}]}" \
    | grep -i '^x-gateway'
}
```

**Routing**: a simple question goes to the cheap tier, a complex one to the strong tier.
```bash
ask "What is the capital of France"                                    # X-Gateway-Tier: cheap
ask "Compare Redis and Memcached and design the architecture step by step"   # X-Gateway-Tier: strong
```

**Semantic cache**: ask the same thing in different words.
```bash
ask "What is semantic caching"
ask "what does semantic caching mean?"     # X-Gateway-Cache: HIT
```
Repeating exactly the same message within 60 seconds counts as a resubmission (negative feedback), so reword it or wait a minute.

**Freshness**:
```bash
ask "What is the bitcoin price right now"  # X-Gateway-Freshness: realtime, never cached
ask "Any news about OpenAI today"          # daily, cached for 1 hour
```

**Feedback loop**: follow an answer with a correction.
```bash
curl -s -i http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "openrouter/free",
  "messages": [
    {"role": "user", "content": "How do I request a refund"},
    {"role": "assistant", "content": "<paste the answer you just got>"},
    {"role": "user", "content": "No, I meant an overseas order"}
  ]}' | grep -i '^x-gateway'                                  # X-Gateway-Escalated: correction
ask "How can I get a refund for my order"                   # X-Gateway-Escalated: known_hard
```
Or send explicit feedback with the request ID from any response:
```bash
curl -s http://localhost:8000/v1/feedback -H 'Content-Type: application/json' \
  -d '{"request_id": "<X-Gateway-Request-Id>", "helpful": false}'
```

**Failover**: stop Ollama or set a wrong key on one upstream, send a request, and check `X-Gateway-Upstream` and the `upstreams` section of `/health`.

**Budget watermarks**: set `daily_limit_usd` to something tiny such as `0.02`, restart, and send a few strong-tier questions. `X-Gateway-Budget-Level` moves from `normal` through `caution` to `free_only`, after which every request is answered by the cheap tier. Delete `budget_state.json` to reset the counters.

**Automatic tuning**: needs real traffic (30 cache hits or 50 answers per adjustment by default). For a quick check, lower `routing_min_samples` and `cooldown_seconds` in the `tuning` section, send a batch of requests, and look at `tuning.recent_changes` in `/health`.

**Overall status**:
```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

## Notes

- The semantic cache, feedback memory and negative signatures are kept in memory and reset on restart. Budget spend and tuned thresholds are saved to disk.
- Budget tracking only counts spend that goes through the gateway; it does not read the provider's account balance.
- Freshness classification and complexity scoring are keyword-based and tuned for English prompts.
