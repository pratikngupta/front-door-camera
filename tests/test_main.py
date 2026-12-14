import numpy as np

from detector import DEFAULT_ROI
from main import (
    AVAIL_TOPIC,
    CHECK_TOPIC,
    STATE_TOPIC,
    button_payload,
    discovery_payload,
    parse_roi,
    run_check,
)
from state import LockStateMachine


class FakeClient:
    def __init__(self):
        self.published = []

    def publish(self, topic, payload, qos=1, retain=True):
        self.published.append((topic, payload))


def test_parse_roi_valid():
    assert parse_roi("1,2,3,4") == (1, 2, 3, 4)


def test_parse_roi_invalid_falls_back_to_default():
    assert parse_roi("nope") == DEFAULT_ROI
    assert parse_roi(None) == DEFAULT_ROI


def test_discovery_payload_has_ha_required_keys():
    p = discovery_payload()
    assert p["name"] == "Front Door Locked"
    assert p["unique_id"] == "front_door_lock"
    assert p["state_topic"] == "front_door/lock/state"
    assert p["payload_on"] == "locked"
    assert p["payload_off"] == "unlocked"
    assert p["availability"][0]["topic"] == "front_door/lock/availability"
    assert p["availability"][0]["payload_available"] == "online"
    assert p["availability"][0]["payload_not_available"] == "offline"


def test_discovery_payload_groups_entity_under_a_device():
    p = discovery_payload()
    assert p["device"]["identifiers"] == ["front_door_lock_sensor"]
    assert p["device"]["name"] == "Front Door Lock"
    assert p["device"]["suggested_area"] == "Hallway"


def test_button_payload_triggers_on_demand_check():
    p = button_payload()
    assert p["command_topic"] == CHECK_TOPIC == "front_door/lock/check"
    assert p["payload_press"] == "CHECK"
    assert p["availability"][0]["topic"] == AVAIL_TOPIC
    assert p["device"]["identifiers"] == ["front_door_lock_sensor"]


def test_run_check_unknown_publishes_offline_only():
    c = FakeClient()
    run_check(c, LockStateMachine(), "unused", (0, 0, 1, 1), fetcher=lambda url: None)
    assert (AVAIL_TOPIC, "offline") in c.published
    assert not any(t == STATE_TOPIC for t, _ in c.published)


def test_run_check_publishes_state_when_classifier_reports():
    c = FakeClient()
    run_check(
        c,
        LockStateMachine(),
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        classifier=lambda img, roi: "locked",
    )
    assert (STATE_TOPIC, "locked") in c.published
    assert (AVAIL_TOPIC, "online") in c.published
