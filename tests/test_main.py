from detector import DEFAULT_ROI
from main import discovery_payload, parse_roi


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
