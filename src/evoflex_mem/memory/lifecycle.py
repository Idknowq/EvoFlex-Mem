"""Time is expressed in Unix seconds, with 86,400 seconds per simulated day."""
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite, log1p

from evoflex_mem.config import MemoryConfig

DAY = 86400


@dataclass
class SimulatedClock:
    now: float

    def __call__(self):
        return self.now

    def advance(self, days):
        if not isfinite(days) or days < 0:
            raise ValueError("Expected a nonnegative number of days")
        self.now += days * DAY
        return self.now


def session_time(stamp):
    """Use UTC for timezone-free LoCoMo dates so evaluation is host independent."""
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y"):
        try:
            return datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    raise ValueError(f"Unsupported LoCoMo date: {stamp!r}")


def effective_half_life(importance: int, config: MemoryConfig) -> float:
    """Scale around importance 3, preserving the base half-life at the midpoint."""
    if not config.adaptive_decay:
        return config.half_life_days
    return config.half_life_days * 2.0 ** (config.importance_sensitivity * (importance - 3))


def activity(note, now, config: MemoryConfig):
    reference = note["last_access_time"]
    if reference is None:
        reference = note["created_at"]
    days = max(0, now - reference) / DAY
    half_life_days = effective_half_life(note["importance"], config)
    initial = note["importance"] / 5 if config.initial_importance_weighting else 3 / 5
    return initial * (1 + log1p(note["access_count"])) * 2 ** (-days / half_life_days)
