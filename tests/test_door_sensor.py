import logging

import requests

from door_sensor import get_door_state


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
