"""Time is expressed in Unix seconds, with 86,400 seconds per simulated day."""
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite, log1p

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


def activity(note, now, half_life_days):
    reference = note["last_access_time"]
    if reference is None:
        reference = note["created_at"]
    days = max(0, now - reference) / DAY
    return note["importance"] / 5 * (1 + log1p(note["access_count"])) * 2 ** (-days / half_life_days)
