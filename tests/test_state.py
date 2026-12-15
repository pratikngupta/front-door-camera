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