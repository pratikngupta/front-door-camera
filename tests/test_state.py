from state import LockStateMachine


def test_first_valid_reading_publishes_immediately():
    sm = LockStateMachine()
    assert sm.feed("locked") == "locked"


def test_two_agreeing_readings_flip():
    sm = LockStateMachine()
    sm.feed("locked")
    assert sm.feed("unlocked") is None
    assert sm.feed("unlocked") == "unlocked"


def test_single_divergent_reading_does_not_flip():
    sm = LockStateMachine()
    sm.feed("locked")
    assert sm.feed("unlocked") is None
    assert sm.feed("locked") is None


def test_unknown_resets_streak():
    sm = LockStateMachine()
    sm.feed("locked")
    sm.feed("unlocked")
    assert sm.feed("unknown") is None
    assert sm.feed("unlocked") is None
    assert sm.feed("unlocked") == "unlocked"


def test_unknown_never_publishes():
    sm = LockStateMachine()
    assert sm.feed("unknown") is None
