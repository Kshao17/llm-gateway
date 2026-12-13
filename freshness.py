"""Freshness-aware TTLs and a pre-write quality gate for the cache.

1. Freshness: each question is classified by how quickly its answer goes
   out of date, and the cache entry gets a matching time-to-live (TTL).
   Real-time questions (prices, weather, scores) are not cached at all.
2. Quality gate: answers that returned HTTP 200 but carry no useful
   content (empty, near-empty, false refusals, error text) are never
   written to the cache, so one bad answer cannot be served again and again.
"""

import re
from dataclasses import dataclass
from typing import Optional

# Checked from most to least time-sensitive; the first match wins.
FRESHNESS_RULES = [
    ("realtime", re.compile(
        r"\b(right now|at the moment|live (score|scores|stream|updates|results|coverage)|real[- ]?time|this (minute|hour)|"
        r"stock price|share price|price of|prices? (today|now)|exchange rate|crypto|bitcoin|btc|eth(ereum)?|"
        r"weather|forecast|temperature (in|today|outside)|traffic|score (of|in)|who is winning|"
        r"what time is it|current time|(what|current) time (is it )?in)\b",
        re.IGNORECASE,
    )),
    ("daily", re.compile(
        r"\b(today|tonight|this (morning|afternoon|evening|week)|yesterday|tomorrow|"
        r"news|headlines?|breaking|latest|recent(ly)?|currently|current|trending|"
        r"just (released|announced|happened)|upcoming|schedule)\b",
        re.IGNORECASE,
    )),
    ("periodic", re.compile(
        r"\b(this (month|year|season)|20\d\d|newest|new version|latest version|release[sd]?|"
        r"who is the (ceo|president|prime minister|leader|head|owner)|ranking|leaderboard|"
        r"population of|how many people|statistics|stats|market share)\b",
        re.IGNORECASE,
    )),
]

DEFAULT_TTLS = {
    "realtime": 0,          # not cached
    "daily": 3600,          # 1 hour
    "periodic": 86400,      # 1 day
    "stable": 604800,       # 7 days: definitions, math, code, how-to
}

REFUSAL = re.compile(
    r"(i'?m sorry,? but i (can(no|')t|am unable|won'?t)|i (can(no|')t|am unable to|won'?t) "
    r"(help|assist|provide|answer|comply|do that)|as an ai( language model)?,? i (can(no|')t|don'?t|am not able)|"
    r"i don'?t have (access to )?(real[- ]time|current|up[- ]to[- ]date) (information|data)|"
    r"my (knowledge|training data) (cutoff|only goes))",
    re.IGNORECASE,
)
ERROR_TEXT = re.compile(
    r"^\s*(\{?\s*\"?error\"?|internal server error|bad gateway|service unavailable|"
    r"rate limit(ed)? exceeded|too many requests|upstream (error|timeout))",
    re.IGNORECASE,
)


@dataclass
class Freshness:
    level: str
    ttl_seconds: int
    matched: Optional[str] = None


class FreshnessPolicy:
    def __init__(self, ttls: Optional[dict] = None, min_answer_chars: int = 2, refusal_max_chars: int = 400):
        self.ttls = {**DEFAULT_TTLS, **(ttls or {})}
        self.min_answer_chars = min_answer_chars
        self.refusal_max_chars = refusal_max_chars
        self.stats = {level: 0 for level in self.ttls}
        self.stats.update({"rejected_empty": 0, "rejected_refusal": 0, "rejected_error_text": 0})

    def classify(self, body: dict) -> Freshness:
        """Classify by the latest user message, where the time cue usually is."""
        text = ""
        for m in reversed(body.get("messages", [])):
            if m.get("role") == "user":
                content = m.get("content")
                if isinstance(content, list):
                    content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                text = content or ""
                break
        for level, pattern in FRESHNESS_RULES:
            match = pattern.search(text)
            if match:
                self.stats[level] += 1
                return Freshness(level, int(self.ttls[level]), match.group(0))
        self.stats["stable"] += 1
        return Freshness("stable", int(self.ttls["stable"]))

    def quality_issue(self, content: str) -> Optional[str]:
        """Return why an answer must not be cached, or None if it is fine."""
        stripped = (content or "").strip()
        if len(stripped) < self.min_answer_chars:
            self.stats["rejected_empty"] += 1
            return "empty"
        if ERROR_TEXT.search(stripped[:200]):
            self.stats["rejected_error_text"] += 1
            return "error_text"
        # A refusal is only suspicious when it is most of the answer; long
        # answers that mention a limitation in passing are kept.
        if len(stripped) <= self.refusal_max_chars and REFUSAL.search(stripped):
            self.stats["rejected_refusal"] += 1
            return "refusal"
        return None

    def status(self) -> dict:
        return {"ttls": self.ttls, "counts": dict(self.stats)}
