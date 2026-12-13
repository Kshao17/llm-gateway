"""Complexity routing: scores each request from 0 (trivial) to 1 (hard)
and picks a model tier, so simple questions go to a cheap model and hard
ones go to a strong model."""

import re
from dataclasses import dataclass, field

# How much each signal contributes to the final score (weights sum to 1).
DEFAULT_WEIGHTS = {
    "length": 0.25,
    "turns": 0.10,
    "code": 0.25,
    "math": 0.20,
    "reasoning": 0.20,
}

CODE_BLOCK = re.compile(r"```")
CODE_HINTS = re.compile(
    r"\b(def|class|function|return|import|const|let|var|async|await|SELECT|INSERT|"
    r"traceback|exception|stack trace|compile|regex|sql|python|javascript|typescript|java|c\+\+|rust|golang)\b"
    r"|[{};]\s*$|=>|::",
    re.IGNORECASE | re.MULTILINE,
)
MATH_HINTS = re.compile(
    r"\b(prove|proof|theorem|lemma|integral|derivative|equation|matrix|probability|"
    r"calculate|solve|optimi[sz]e|complexity|O\(n)\b"
    r"|\\frac|\\sum|\\int|\$[^$]+\$|\w\s*\^\s*\d|\d+\s*[*/]\s*\d+",
    re.IGNORECASE,
)
REASONING_HINTS = re.compile(
    r"\b(why|explain|analy[sz]e|compare|trade-?offs?|step by step|design|architect(ure)?|"
    r"evaluate|pros and cons|debug|refactor|plan|strategy|reason|implications?|critique)\b",
    re.IGNORECASE,
)


@dataclass
class RoutingDecision:
    tier: str
    score: float
    signals: dict = field(default_factory=dict)
    forced: bool = False


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def score_request(body: dict, weights: dict = DEFAULT_WEIGHTS) -> tuple[float, dict]:
    """Return (score, signals). Each signal is between 0 and 1."""
    messages = body.get("messages", [])
    user_messages = [m for m in messages if m.get("role") == "user"]
    last_user = _text_of(user_messages[-1]) if user_messages else ""
    all_text = " ".join(_text_of(m) for m in messages)

    # Roughly 4 characters per token; 2000 tokens or more counts as "long".
    approx_tokens = len(all_text) / 4
    length = min(1.0, approx_tokens / 2000)

    # A long back-and-forth usually means a harder, evolving task.
    turns = min(1.0, max(0, len(user_messages) - 1) / 8)

    if CODE_BLOCK.search(last_user):
        code = 1.0
    else:
        code = min(1.0, 0.5 * len(CODE_HINTS.findall(last_user)))

    # Each keyword found adds 0.5, so two or more hits max out the signal.
    math = min(1.0, 0.5 * len(MATH_HINTS.findall(last_user)))
    reasoning = min(1.0, 0.5 * len(REASONING_HINTS.findall(last_user)))

    signals = {
        "length": round(length, 3),
        "turns": round(turns, 3),
        "code": round(code, 3),
        "math": round(math, 3),
        "reasoning": round(reasoning, 3),
    }
    # One very strong signal (e.g. a code block) should be enough to make a
    # request "hard", so the score mixes the strongest single signal with
    # the weighted average of all signals.
    weighted = sum(weights.get(k, 0) * v for k, v in signals.items())
    score = 0.6 * max(signals.values()) + 0.4 * weighted
    return round(min(1.0, score), 3), signals


class ComplexityRouter:
    def __init__(self, threshold: float = 0.4, low_tier: str = "cheap", high_tier: str = "strong",
                 weights: dict | None = None):
        self.threshold = threshold
        self.low_tier = low_tier
        self.high_tier = high_tier
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.stats = {low_tier: 0, high_tier: 0, "forced": 0, "cross_tier_fallbacks": 0}

    def route(self, body: dict, forced_tier: str | None = None) -> RoutingDecision:
        score, signals = score_request(body, self.weights)
        if forced_tier in (self.low_tier, self.high_tier):
            self.stats["forced"] += 1
            self.stats[forced_tier] += 1
            return RoutingDecision(forced_tier, score, signals, forced=True)
        tier = self.high_tier if score >= self.threshold else self.low_tier
        self.stats[tier] += 1
        return RoutingDecision(tier, score, signals)

    def status(self) -> dict:
        return {"threshold": self.threshold, "requests_by_tier": dict(self.stats)}
