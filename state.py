"""Lock state confirmation: a change only commits after a burst agrees."""


class LockStateMachine:
    """Holds the confirmed state. A valid reading that differs from it is a
    *candidate*; the caller (run_check) runs a confirmation burst inside a
    short window and calls commit() only when the burst quorum agrees.
    'unknown' is never a candidate and never commits."""

    VALID = ("locked", "unlocked")

    def __init__(self):
        self.confirmed = None

    def observe(self, reading: str) -> str | None:
        """The new reading if this is a candidate change, else None."""
        if reading in self.VALID and reading != self.confirmed:
            return reading
        return None

    def commit(self, reading: str) -> str | None:
        """Make the state confirmed; returns the reading, or None if invalid."""
        if reading not in self.VALID:
            return None
        self.confirmed = reading
        return reading
