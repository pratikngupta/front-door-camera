import logging

import requests

from door_sensor import DoorFusion, get_door_state


def _patch_get(monkeypatch, *, status=200, body=None, raises=None):
    def fake_get(url, headers=None, timeout=None):
        if raises:
            raise raises

        class R:
            status_code = status

            def json(self):
                if body is None:
                    raise ValueError("no json")
                return body

        return R()

    monkeypatch.setattr(requests, "get", fake_get)


def test_door_on_is_open(monkeypatch):
    _patch_get(monkeypatch, body={"state": "on"})
    assert get_door_state("http://ha", "tok", "binary_sensor.x") == "open"


def test_door_off_is_closed(monkeypatch):
    _patch_get(monkeypatch, body={"state": "off"})
    assert get_door_state("http://ha", "tok", "binary_sensor.x") == "closed"


def test_non_door_state_is_none(monkeypatch):
    _patch_get(monkeypatch, body={"state": "unavailable"})
    assert get_door_state("http://ha", "tok", "binary_sensor.x") is None


def test_http_error_is_none(monkeypatch):
    _patch_get(monkeypatch, status=404)
    assert get_door_state("http://ha", "tok", "binary_sensor.x") is None


def test_non_object_json_body_is_none(monkeypatch):
    _patch_get(monkeypatch, body=[1, 2])
    assert get_door_state("http://ha", "tok", "binary_sensor.x") is None


def test_network_error_is_none(monkeypatch):
    _patch_get(monkeypatch, raises=requests.ConnectionError("down"))
    assert get_door_state("http://ha", "tok", "binary_sensor.x") is None


def test_missing_config_is_none():
    assert get_door_state("", "tok", "binary_sensor.x") is None
    assert get_door_state("http://ha", "", "binary_sensor.x") is None


def test_token_never_logged(monkeypatch, caplog):
    _patch_get(monkeypatch, raises=requests.ConnectionError("boom"))
    with caplog.at_level(logging.WARNING, logger="front_door_lock"):
        get_door_state("http://ha", "SEKRET", "binary_sensor.x")
    assert "SEKRET" not in caplog.text


def _fusion(t, **kw):
    return DoorFusion(
        burst_interval_s=20, burst_duration_s=60, poll_s=60, now=lambda: t["now"], **kw
    )


def test_open_forces_unlock_and_skips_camera():
    t = {"now": 0.0}
    f = _fusion(t)
    assert f.process("open") == (True, False)


def test_first_closed_check_runs_immediately():
    t = {"now": 0.0}
    f = _fusion(t)
    assert f.process("closed") == (False, True)


def test_open_to_close_opens_burst_then_settles():
    t = {"now": 0.0}
    f = _fusion(t)
    f.process("open")  # t=0 door open
    t["now"] = 5
    assert f.process("closed") == (False, True)  # just closed -> check now
    t["now"] = 10
    assert f.process("closed") == (False, False)  # within 20s burst interval
    t["now"] = 25
    assert f.process("closed") == (False, True)  # 20s after close -> due
    t["now"] = 70
    assert f.process("closed") == (False, False)  # past 60s window -> poll cadence (70-25=45 < 60)
    t["now"] = 90
    assert f.process("closed") == (False, True)  # 90-25=65 >= 60 -> due


def test_transition_survives_ha_outage():
    t = {"now": 0.0}
    f = _fusion(t)
    f.process("open")  # door open
    t["now"] = 5
    f.process(None)  # HA down; last known stays "open"
    t["now"] = 10
    assert f.process("closed") == (False, True)  # open->closed still detected


def test_ha_down_uses_poll_cadence():
    t = {"now": 0.0}
    f = _fusion(t)
    assert f.process("closed") == (False, True)  # first check
    t["now"] = 30
    assert f.process(None) == (False, False)  # 30-0 < 60 poll
    t["now"] = 61
    assert f.process(None) == (False, True)  # 61-0 >= 60
