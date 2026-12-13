"""Semantic cache: returns a stored answer when a new request means the
same thing as an earlier one, even if the wording is different."""

import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger("gateway.cache")

# Request fields that change what the model would answer. Two requests are
# only compared if these match exactly.
PARTITION_FIELDS = ("model", "temperature", "top_p", "max_tokens", "response_format")


@dataclass
class CacheEntry:
    vector: np.ndarray
    content: str
    model: str
    finish_reason: str
    created_at: float
    hits: int = 0


@dataclass
class CacheHit:
    content: str
    model: str
    finish_reason: str
    similarity: float


def load_sentence_transformer(model_name: str) -> Callable[[str], np.ndarray]:
    """Load a local embedding model. The first run downloads it from
    Hugging Face; after that it is read from the local disk."""
    from sentence_transformers import SentenceTransformer

    logger.info("loading embedding model %s", model_name)
    model = SentenceTransformer(model_name)

    def embed(text: str) -> np.ndarray:
        return model.encode(text, normalize_embeddings=True)

    return embed


class SemanticCache:
    def __init__(
        self,
        embed: Callable[[str], np.ndarray],
        similarity_threshold: float = 0.9,
        ttl_seconds: float = 3600,
        max_entries: int = 1000,
        max_context_messages: int = 6,
    ):
        self.embed = embed
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.max_context_messages = max_context_messages
        # partition key -> OrderedDict[entry_id, CacheEntry], oldest first
        self._store: dict[str, OrderedDict[str, CacheEntry]] = {}
        self.stats = {"hits": 0, "misses": 0, "stores": 0}

    # ---- deciding what to cache -------------------------------------------

    @staticmethod
    def is_cacheable(body: dict) -> bool:
        """Skip requests whose answers should not be reused: tool calls,
        multiple choices, or high randomness."""
        if body.get("tools") or body.get("functions"):
            return False
        if body.get("n", 1) != 1:
            return False
        if body.get("temperature", 0) > 1.0:
            return False
        return bool(body.get("messages"))

    def partition_key(self, body: dict) -> str:
        return repr(tuple((f, repr(body.get(f))) for f in PARTITION_FIELDS))

    def request_text(self, body: dict) -> str:
        """Turn the conversation into one string to embed. The system prompt
        and the last few turns are included, so the same question asked in
        a different conversation context does not match."""
        messages = body.get("messages", [])
        system = [m for m in messages if m.get("role") == "system"]
        others = [m for m in messages if m.get("role") != "system"]
        recent = others[-self.max_context_messages:]
        lines = []
        for m in system + recent:
            content = m.get("content")
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            lines.append(f"{m.get('role')}: {content or ''}")
        return "\n".join(lines)

    # ---- lookup and store -------------------------------------------------

    def lookup(self, partition: str, vector: np.ndarray) -> Optional[CacheHit]:
        bucket = self._store.get(partition)
        if not bucket:
            self.stats["misses"] += 1
            return None

        self._evict_expired(bucket)
        if not bucket:
            self.stats["misses"] += 1
            return None

        ids = list(bucket.keys())
        matrix = np.stack([bucket[i].vector for i in ids])
        # Vectors are normalized, so the dot product is the cosine similarity.
        scores = matrix @ vector
        best = int(np.argmax(scores))
        best_score = float(scores[best])

        if best_score < self.similarity_threshold:
            self.stats["misses"] += 1
            logger.info("cache miss (best similarity %.3f)", best_score)
            return None

        entry = bucket[ids[best]]
        entry.hits += 1
        self.stats["hits"] += 1
        logger.info("cache hit (similarity %.3f)", best_score)
        return CacheHit(entry.content, entry.model, entry.finish_reason, best_score)

    def store(self, partition: str, vector: np.ndarray, content: str, model: str, finish_reason: str) -> None:
        # Empty or truncated answers are not worth reusing.
        if not content or not content.strip() or finish_reason == "length":
            return
        bucket = self._store.setdefault(partition, OrderedDict())
        bucket[uuid.uuid4().hex] = CacheEntry(vector, content, model, finish_reason, time.time())
        self.stats["stores"] += 1
        while self.size() > self.max_entries:
            self._evict_oldest()

    # ---- housekeeping -----------------------------------------------------

    def size(self) -> int:
        return sum(len(b) for b in self._store.values())

    def _evict_expired(self, bucket: OrderedDict) -> None:
        cutoff = time.time() - self.ttl_seconds
        for key in [k for k, e in bucket.items() if e.created_at < cutoff]:
            del bucket[key]

    def _evict_oldest(self) -> None:
        oldest_key, oldest_time = None, float("inf")
        for pkey, bucket in self._store.items():
            if bucket:
                first = next(iter(bucket.values()))
                if first.created_at < oldest_time:
                    oldest_key, oldest_time = pkey, first.created_at
        if oldest_key is not None:
            self._store[oldest_key].popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def status(self) -> dict:
        total = self.stats["hits"] + self.stats["misses"]
        return {
            **self.stats,
            "entries": self.size(),
            "hit_rate": round(self.stats["hits"] / total, 3) if total else 0.0,
            "similarity_threshold": self.similarity_threshold,
            "ttl_seconds": self.ttl_seconds,
        }
