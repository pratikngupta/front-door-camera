from state import LockStateMachine


def test_first_valid_reading_is_a_candidate():
    sm = LockStateMachine()
    assert sm.observe("locked") == "locked"
    assert sm.confirmed is None  # nothing is confirmed until commit


def test_observing_same_as_confirmed_is_not_a_candidate():
    sm = LockStateMachine()
    sm.commit("locked")
    assert sm.observe("locked") is None


def test_unknown_is_never_a_candidate():
    sm = LockStateMachine()
    sm.commit("locked")
    assert sm.observe("unknown") is None
    fresh = LockStateMachine()
    assert fresh.observe("unknown") is None


def test_commit_makes_the_state_confirmed():
    sm = LockStateMachine()
    assert sm.commit("unlocked") == "unlocked"
    assert sm.confirmed == "unlocked"
    assert sm.observe("locked") == "locked"  # now a candidate change


def test_commit_rejects_invalid_readings():
    sm = LockStateMachine()
    assert sm.commit("unknown") is None
    assert sm.confirmed is None


def test_restore_seeds_confirmed_state_after_restart():
    sm = LockStateMachine()
    assert sm.restore("locked") == "locked"
    assert sm.confirmed == "locked"
    # restored state debounces unknowns like a normal confirmed state
    assert sm.record_unknown(offline_after=2) is False
    assert sm.restore("jammed") is None
    assert sm.confirmed == "locked"


def test_unknown_streak_debounces_offline_after_confirmed():
    sm = LockStateMachine()
    # Before any confirmed state, unknown goes offline immediately
    assert sm.record_unknown(offline_after=2) is True

    sm.commit("locked")
    assert sm.unknown_streak == 0
    # First unknown holds last confirmed state; second triggers offline
    assert sm.record_unknown(offline_after=2) is False
    assert sm.record_unknown(offline_after=2) is True
    # Valid observation resets the streak
    sm.observe("locked")
    assert sm.unknown_streak == 0
    assert sm.record_unknown(offline_after=2) is False