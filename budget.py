"""Budget watermarks: track how much the gateway has spent and, as spending
approaches the limit, tighten access to paid models step by step instead of
cutting them off all at once."""

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

logger = logging.getLogger("gateway.budget")


@dataclass
class Watermark:
    """One level. Once spend reaches `at` (a fraction of the limit), the
    routing threshold is raised to `threshold` and/or the tiers in
    `block_tiers` stop receiving requests."""
    name: str
    at: float
    threshold: Optional[float] = None
    block_tiers: list[str] = field(default_factory=list)


@dataclass
class BudgetPolicy:
    level: str
    usage_ratio: float
    threshold: Optional[float]
    blocked_tiers: set[str]


DEFAULT_WATERMARKS = [
    Watermark("caution", 0.5, threshold=0.6),
    Watermark("conserve", 0.8, threshold=0.85),
    Watermark("free_only", 0.95, block_tiers=["strong"]),
]


class BudgetTracker:
    def __init__(
        self,
        daily_limit_usd: Optional[float] = None,
        total_limit_usd: Optional[float] = None,
        watermarks: Optional[list[Watermark]] = None,
        state_path: Path = Path("budget_state.json"),
    ):
        self.daily_limit = daily_limit_usd
        self.total_limit = total_limit_usd
        self.watermarks = sorted(watermarks or DEFAULT_WATERMARKS, key=lambda w: w.at)
        self.state_path = state_path
        self._lock = threading.Lock()
        self._last_level = "normal"
        self._load()

    # ---- persistence ------------------------------------------------------
    # Spend is saved to a small JSON file so a restart does not reset it.

    def _load(self) -> None:
        self.today = date.today().isoformat()
        self.spent_today = 0.0
        self.spent_total = 0.0
        self.requests_today = 0
        if self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.spent_total = float(state.get("spent_total", 0.0))
                if state.get("day") == self.today:
                    self.spent_today = float(state.get("spent_today", 0.0))
                    self.requests_today = int(state.get("requests_today", 0))
            except (ValueError, OSError) as exc:
                logger.warning("could not read %s: %r, starting from zero", self.state_path, exc)

    def _save(self) -> None:
        state = {
            "day": self.today,
            "spent_today": round(self.spent_today, 6),
            "requests_today": self.requests_today,
            "spent_total": round(self.spent_total, 6),
        }
        try:
            self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("could not write %s: %r", self.state_path, exc)

    def _roll_day(self) -> None:
        today = date.today().isoformat()
        if today != self.today:
            self.today = today
            self.spent_today = 0.0
            self.requests_today = 0

    # ---- recording spend --------------------------------------------------

    def record(self, cost_usd: float) -> None:
        if cost_usd <= 0:
            return
        with self._lock:
            self._roll_day()
            self.spent_today += cost_usd
            self.spent_total += cost_usd
            self.requests_today += 1
            self._save()
        logger.info("spent $%.5f (today $%.4f, total $%.4f)", cost_usd, self.spent_today, self.spent_total)

    # ---- deciding the current level ---------------------------------------

    def usage_ratio(self) -> float:
        """The higher of daily and total usage, as a fraction of its limit."""
        self._roll_day()
        ratios = []
        if self.daily_limit:
            ratios.append(self.spent_today / self.daily_limit)
        if self.total_limit:
            ratios.append(self.spent_total / self.total_limit)
        return max(ratios) if ratios else 0.0

    def policy(self) -> BudgetPolicy:
        ratio = self.usage_ratio()
        level, threshold, blocked = "normal", None, set()
        # Watermarks are cumulative: passing a higher one keeps the effects
        # of the lower ones unless it overrides them.
        for wm in self.watermarks:
            if ratio >= wm.at:
                level = wm.name
                if wm.threshold is not None:
                    threshold = wm.threshold
                blocked.update(wm.block_tiers)
        if level != self._last_level:
            logger.warning("budget level changed: %s -> %s (%.0f%% used)", self._last_level, level, ratio * 100)
            self._last_level = level
        return BudgetPolicy(level, round(ratio, 4), threshold, blocked)

    def status(self) -> dict:
        p = self.policy()
        return {
            "level": p.level,
            "usage_ratio": p.usage_ratio,
            "spent_today_usd": round(self.spent_today, 5),
            "daily_limit_usd": self.daily_limit,
            "spent_total_usd": round(self.spent_total, 5),
            "total_limit_usd": self.total_limit,
            "requests_with_cost_today": self.requests_today,
            "threshold_override": p.threshold,
            "blocked_tiers": sorted(p.blocked_tiers),
            "watermarks": [
                {"name": w.name, "at": w.at, "threshold": w.threshold, "block_tiers": w.block_tiers}
                for w in self.watermarks
            ],
        }


def extract_cost(usage: Optional[dict], price_per_million: Optional[dict]) -> float:
    """Cost of one response in USD. OpenRouter reports it directly as
    usage.cost; for other providers it is estimated from token counts and
    the configured price per million tokens."""
    if not usage:
        return 0.0
    if usage.get("cost") is not None:
        try:
            return float(usage["cost"])
        except (TypeError, ValueError):
            pass
    if price_per_million:
        prompt = usage.get("prompt_tokens", 0) or 0
        completion = usage.get("completion_tokens", 0) or 0
        return (prompt * price_per_million.get("input", 0) + completion * price_per_million.get("output", 0)) / 1e6
    return 0.0
