"""Feedback loop linking the cache and the router.

A single piece of negative feedback updates both components:
  * the cache entry that produced the rejected answer is invalidated, and
  * the meaning (embedding) of the question is remembered as a "negative
    signature", so similar questions later skip the cache and the cheap
    model and go straight to the strong tier.

Negative feedback is either explicit (POST /v1/feedback) or implicit:
  * resubmission: the same conversation is sent again shortly after an
    answer was delivered, which usually means the answer was not useful;
  * corrective follow-up: the next user message starts with a correction
    such as "No, I meant ..." right after one of our answers.
"""

import hashlib
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger("gateway.feedback")

CORRECTION = re.compile(
    r"^\s*(no\b|nope\b|wrong\b|incorrect\b|that'?s not|that is not|this is not|not what i|"
    r"i meant\b|i mean\b|actually[, ]|you misunderstood|that'?s wrong|this is wrong|try again\b|"
    r"that doesn'?t answer|that didn'?t)",
    re.IGNORECASE,
)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


@dataclass
class ResponseRecord:
    """What the gateway remembers about one answer it delivered."""
    request_id: str
    context_hash: str
    answer_hash: str
    vector: Optional[np.ndarray]
    tier: Optional[str]
    from_cache: bool
    cache_partition: Optional[str]
    cache_entry_id: Optional[str]
    created_at: float
    rejected: bool = False


@dataclass
class ImplicitSignal:
    record: ResponseRecord
    reason: str


class FeedbackLoop:
    def __init__(
        self,
        negative_similarity: float = 0.88,
        signature_ttl_seconds: float = 7 * 24 * 3600,
        resubmit_window_seconds: float = 120,
        followup_window_seconds: float = 600,
        max_records: int = 2000,
        max_signatures: int = 1000,
    ):
        self.negative_similarity = negative_similarity
        self.signature_ttl = signature_ttl_seconds
        self.resubmit_window = resubmit_window_seconds
        self.followup_window = followup_window_seconds
        self.max_records = max_records
        self.max_signatures = max_signatures
        self._records: OrderedDict[str, ResponseRecord] = OrderedDict()
        self._by_answer: dict[str, str] = {}
        self._by_context: dict[str, str] = {}
        self._signatures: list[tuple[np.ndarray, float, str]] = []
        # Optional callback(record) run on every rejection, e.g. the tuner.
        self.on_negative = None
        self.stats = {
            "explicit_negative": 0,
            "explicit_positive": 0,
            "resubmissions": 0,
            "corrections": 0,
            "cache_entries_invalidated": 0,
            "escalated_by_feedback": 0,
            "escalated_by_signature": 0,
        }

    # ---- remembering delivered answers ------------------------------------

    def remember(self, record: ResponseRecord) -> None:
        self._records[record.request_id] = record
        self._by_answer[record.answer_hash] = record.request_id
        self._by_context[record.context_hash] = record.request_id
        while len(self._records) > self.max_records:
            _, old = self._records.popitem(last=False)
            if self._by_answer.get(old.answer_hash) == old.request_id:
                del self._by_answer[old.answer_hash]
            if self._by_context.get(old.context_hash) == old.request_id:
                del self._by_context[old.context_hash]

    def get(self, request_id: str) -> Optional[ResponseRecord]:
        return self._records.get(request_id)

    # ---- detecting implicit negative feedback -----------------------------

    def detect_implicit(self, body: dict, context_text: str) -> Optional[ImplicitSignal]:
        now = time.time()
        messages = body.get("messages", [])

        # 1. Corrective follow-up: [..., assistant <our answer>, user "No, I meant ..."]
        if len(messages) >= 2 and messages[-1].get("role") == "user" and messages[-2].get("role") == "assistant":
            last_user = _content(messages[-1])
            if CORRECTION.search(last_user):
                rid = self._by_answer.get(text_hash(_content(messages[-2])))
                record = self._records.get(rid) if rid else None
                if record and not record.rejected and now - record.created_at <= self.followup_window:
                    self.stats["corrections"] += 1
                    return ImplicitSignal(record, "correction")

        # 2. Resubmission: exactly the same conversation sent again soon after.
        rid = self._by_context.get(text_hash(context_text))
        record = self._records.get(rid) if rid else None
        if record and not record.rejected and now - record.created_at <= self.resubmit_window:
            self.stats["resubmissions"] += 1
            return ImplicitSignal(record, "resubmission")
        return None

    # ---- applying negative feedback to cache and router -------------------

    def apply_negative(self, record: ResponseRecord, reason: str, cache) -> None:
        if record.rejected:
            return
        record.rejected = True
        if self.on_negative is not None:
            self.on_negative(record)
        if cache is not None and record.cache_partition and record.cache_entry_id:
            if cache.invalidate(record.cache_partition, record.cache_entry_id):
                self.stats["cache_entries_invalidated"] += 1
        if record.vector is not None:
            self._signatures.append((record.vector, time.time(), reason))
            if len(self._signatures) > self.max_signatures:
                self._signatures = self._signatures[-self.max_signatures:]
        logger.warning(
            "negative feedback (%s) on request %s: cache entry %s, signature recorded",
            reason, record.request_id[:8], "invalidated" if record.cache_entry_id else "none",
        )

    def explicit(self, request_id: str, helpful: bool, cache) -> bool:
        record = self._records.get(request_id)
        if record is None:
            return False
        if helpful:
            self.stats["explicit_positive"] += 1
        else:
            self.stats["explicit_negative"] += 1
            self.apply_negative(record, "explicit", cache)
        return True

    def matches_negative(self, vector: np.ndarray) -> Optional[float]:
        """Similarity to the closest remembered hard question, if above the
        threshold. Expired signatures are dropped here."""
        cutoff = time.time() - self.signature_ttl
        self._signatures = [s for s in self._signatures if s[1] >= cutoff]
        if not self._signatures:
            return None
        matrix = np.stack([s[0] for s in self._signatures])
        best = float(np.max(matrix @ vector))
        return best if best >= self.negative_similarity else None

    def status(self) -> dict:
        return {
            **self.stats,
            "remembered_answers": len(self._records),
            "negative_signatures": len(self._signatures),
            "negative_similarity": self.negative_similarity,
        }


def _content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""
