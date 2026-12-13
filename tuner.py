"""Automatic threshold tuning (long-term optimization).

Two global parameters are adjusted from aggregate production statistics,
within safe bounds and in small steps:

  * Cache similarity threshold. If too many cached answers are rejected by
    users, matching is too loose: raise the threshold. If almost none are
    rejected, matching can be a little looser to save more cost: lower it.

  * Routing complexity threshold. If cheap-tier answers are rarely rejected,
    some requests sent to the strong tier could have been handled by the
    cheap tier: raise the threshold to cut cost. If cheap-tier answers are
    often rejected, lower it so more requests get the strong model.

Nothing changes until enough samples have been collected, and changes are
spaced out by a cooldown. State is saved to disk so it survives restarts.
"""

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("gateway.tuner")


@dataclass
class TuningConfig:
    # Cache similarity threshold
    similarity_min: float = 0.85
    similarity_max: float = 0.97
    similarity_step: float = 0.01
    cache_min_samples: int = 30
    cache_reject_high: float = 0.10   # above this share of rejected hits, raise
    cache_reject_low: float = 0.02    # below this share, lower
    # Routing threshold
    routing_min: float = 0.25
    routing_max: float = 0.75
    routing_step: float = 0.02
    routing_min_samples: int = 50
    cheap_reject_high: float = 0.15   # cheap answers rejected this often: lower threshold
    cheap_reject_low: float = 0.05    # rarely rejected: raise threshold
    strong_share_min: float = 0.20    # only raise if strong tier gets at least this share
    # General
    cooldown_seconds: float = 600


@dataclass
class Window:
    """Counters collected since the last adjustment of a parameter."""
    cache_hits: int = 0
    cache_hits_rejected: int = 0
    cheap_answers: int = 0
    cheap_rejected: int = 0
    strong_answers: int = 0


@dataclass
class TunerState:
    similarity_threshold: Optional[float] = None
    routing_threshold: Optional[float] = None
    last_cache_change: float = 0.0
    last_routing_change: float = 0.0
    history: list = field(default_factory=list)


class ThresholdTuner:
    def __init__(self, config: TuningConfig, state_path: Path = Path("tuner_state.json"), low_tier: str = "cheap"):
        self.cfg = config
        self.state_path = state_path
        self.low_tier = low_tier
        self.cache_window = Window()
        self.routing_window = Window()
        self._lock = threading.Lock()
        self.state = self._load()

    # ---- persistence ------------------------------------------------------

    def _load(self) -> TunerState:
        if self.state_path.exists():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                return TunerState(**raw)
            except (ValueError, TypeError, OSError) as exc:
                logger.warning("could not read %s: %r, starting fresh", self.state_path, exc)
        return TunerState()

    def _save(self) -> None:
        try:
            self.state_path.write_text(json.dumps(self.state.__dict__, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("could not write %s: %r", self.state_path, exc)

    def apply_saved(self, router, cache) -> None:
        """On startup, restore thresholds tuned in earlier runs."""
        if router is not None and self.state.routing_threshold is not None:
            router.threshold = self.state.routing_threshold
            logger.info("restored tuned routing threshold %.2f", router.threshold)
        if cache is not None and self.state.similarity_threshold is not None:
            cache.similarity_threshold = self.state.similarity_threshold
            logger.info("restored tuned similarity threshold %.2f", cache.similarity_threshold)

    # ---- collecting signals -----------------------------------------------

    def on_cache_hit(self) -> None:
        with self._lock:
            self.cache_window.cache_hits += 1

    def on_answer(self, tier: Optional[str]) -> None:
        """A fresh (non-cached) answer was delivered by an upstream of `tier`."""
        if tier is None:
            return
        with self._lock:
            if tier == self.low_tier:
                self.routing_window.cheap_answers += 1
            else:
                self.routing_window.strong_answers += 1

    def on_negative(self, record) -> None:
        """Called by the feedback loop whenever an answer is rejected."""
        with self._lock:
            if record.from_cache:
                self.cache_window.cache_hits_rejected += 1
            elif record.tier == self.low_tier:
                self.routing_window.cheap_rejected += 1

    # ---- adjusting --------------------------------------------------------

    def maybe_adjust(self, router, cache, budget_level: Optional[str] = None) -> None:
        with self._lock:
            now = time.time()
            if cache is not None:
                self._tune_cache(cache, now)
            if router is not None:
                self._tune_routing(router, now, budget_level)

    def _tune_cache(self, cache, now: float) -> None:
        w, c = self.cache_window, self.cfg
        if w.cache_hits < c.cache_min_samples or now - self.state.last_cache_change < c.cooldown_seconds:
            return
        reject_rate = w.cache_hits_rejected / w.cache_hits
        old = cache.similarity_threshold
        if reject_rate > c.cache_reject_high:
            new, reason = min(c.similarity_max, old + c.similarity_step), "too many cached answers rejected"
        elif reject_rate < c.cache_reject_low:
            new, reason = max(c.similarity_min, old - c.similarity_step), "cached answers almost never rejected"
        else:
            new, reason = old, ""
        stats = {"cache_hits": w.cache_hits, "rejected": w.cache_hits_rejected, "reject_rate": round(reject_rate, 3)}
        self.cache_window = Window()
        if round(new, 4) != round(old, 4):
            cache.similarity_threshold = round(new, 4)
            self.state.similarity_threshold = cache.similarity_threshold
            self.state.last_cache_change = now
            self._record("similarity_threshold", old, cache.similarity_threshold, reason, stats, now)

    def _tune_routing(self, router, now: float, budget_level: Optional[str]) -> None:
        w, c = self.routing_window, self.cfg
        total = w.cheap_answers + w.strong_answers
        if total < c.routing_min_samples or w.cheap_answers == 0:
            return
        if now - self.state.last_routing_change < c.cooldown_seconds:
            return
        cheap_reject = w.cheap_rejected / w.cheap_answers
        strong_share = w.strong_answers / total
        old = router.threshold
        new, reason = old, ""
        if cheap_reject > c.cheap_reject_high:
            # Lowering spends more money, so do not do it while the budget
            # watermarks are already restricting the strong tier.
            if budget_level in (None, "normal"):
                new, reason = max(c.routing_min, old - c.routing_step), "cheap answers often rejected"
        elif cheap_reject < c.cheap_reject_low and strong_share >= c.strong_share_min:
            new, reason = min(c.routing_max, old + c.routing_step), "cheap tier could handle more requests"
        stats = {
            "cheap_answers": w.cheap_answers, "cheap_rejected": w.cheap_rejected,
            "strong_answers": w.strong_answers, "cheap_reject_rate": round(cheap_reject, 3),
            "strong_share": round(strong_share, 3), "budget_level": budget_level,
        }
        self.routing_window = Window()
        if round(new, 4) != round(old, 4):
            router.threshold = round(new, 4)
            self.state.routing_threshold = router.threshold
            self.state.last_routing_change = now
            self._record("routing_threshold", old, router.threshold, reason, stats, now)

    def _record(self, param: str, old: float, new: float, reason: str, stats: dict, now: float) -> None:
        entry = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "parameter": param, "old": old, "new": new, "reason": reason, "window": stats,
        }
        self.state.history = (self.state.history + [entry])[-20:]
        self._save()
        logger.warning("auto-tuned %s: %.2f -> %.2f (%s)", param, old, new, reason)

    def status(self, router, cache) -> dict:
        c = self.cfg
        return {
            "similarity_threshold": cache.similarity_threshold if cache else None,
            "routing_threshold": router.threshold if router else None,
            "bounds": {
                "similarity": [c.similarity_min, c.similarity_max],
                "routing": [c.routing_min, c.routing_max],
            },
            "samples_needed": {"cache_hits": c.cache_min_samples, "routed_answers": c.routing_min_samples},
            "current_window": {
                "cache_hits": self.cache_window.cache_hits,
                "cache_hits_rejected": self.cache_window.cache_hits_rejected,
                "cheap_answers": self.routing_window.cheap_answers,
                "cheap_rejected": self.routing_window.cheap_rejected,
                "strong_answers": self.routing_window.strong_answers,
            },
            "recent_changes": self.state.history[-5:],
        }
