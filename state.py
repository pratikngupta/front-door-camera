"""Debounce for lock readings: flip state only after agreeing readings."""


class LockStateMachine:
    """Publishes on the first valid reading, then only after `confirmations`
    consecutive agreeing readings. 'unknown' never publishes and resets the
    pending streak."""

    VALID = ("locked", "unlocked")

    def __init__(self, confirmations: int = 2):
        self.confirmations = confirmations
        self.confirmed = None
        self.pending = None
        self.streak = 0

    def feed(self, reading: str) -> str | None:
        if reading not in self.VALID:
            self.pending = None
            self.streak = 0
            return None
        if self.confirmed is None:
            self.confirmed = reading
            return reading
        if reading == self.confirmed:
            self.pending = None
            self.streak = 0
            return None
        if reading == self.pending:
            self.streak += 1
        else:
            self.pending = reading
            self.streak = 1
        if self.streak >= self.confirmations:
            self.confirmed = reading
            self.pending = None
            self.streak = 0
            return reading
        return None
