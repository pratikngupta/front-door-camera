"""Lock state confirmation: a change only commits after a burst agrees."""


class LockStateMachine:
    """Holds the confirmed state. A valid reading that differs from it is a
    *candidate*; the caller (run_check) runs a confirmation burst inside a
    short window and calls commit() only when the burst quorum agrees.
    'unknown' is never a candidate and never commits."""

    VALID = ("locked", "unlocked")

    def __init__(self):
        self.confirmed = None
        self.unknown_streak = 0

    def observe(self, reading: str) -> str | None:
        """The new reading if this is a candidate change, else None."""
        if reading in self.VALID:
            self.unknown_streak = 0
            if reading != self.confirmed:
                return reading
        return None

    def record_unknown(self, offline_after: int = 2) -> bool:
        """Record an unknown/failed reading; return True when the entity
        should go offline (no confirmed state yet, or consecutive unknowns
        reached offline_after)."""
        self.unknown_streak += 1
        return self.confirmed is None or self.unknown_streak >= offline_after

    def restore(self, reading: str | None) -> str | None:
        """Seed the confirmed state from persisted storage at startup, so
        a restart holds the last known state through the unknown debounce
        instead of going offline on the first bad frame."""
        if reading in self.VALID:
            self.confirmed = reading
            self.unknown_streak = 0
            return reading
        return None

    def commit(self, reading: str) -> str | None:
        """Make the state confirmed; returns the reading, or None if invalid."""
        if reading not in self.VALID:
            return None
        self.confirmed = reading
        self.unknown_streak = 0
        return reading
