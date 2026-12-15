import numpy as np
import pytest

from detector import DEFAULT_ROI
from main import (
    AVAIL_TOPIC,
    CHECK_TOPIC,
    COMMAND_TOPIC,
    CONFIRM_TOPIC,
    IMAGE_TOPIC,
    INFERENCE_MS_TOPIC,
    MARGIN_TOPIC,
    ORIENTATION_TOPIC,
    SCORE_TOPIC,
    STATE_TOPIC,
    button_payload,
    discovery_configs,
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
    assert p["name"] == "Front Door Lock"
    assert p["unique_id"] == "front_door_lock"
    assert p["state_topic"] == STATE_TOPIC == "front_door/lock/state"
    # command_topic is required by HA's MQTT lock platform
    assert p["command_topic"] == COMMAND_TOPIC == "front_door/lock/set"
    # our state topic publishes lowercase payloads
    assert p["state_locked"] == "locked"
    assert p["state_unlocked"] == "unlocked"
    assert (
        p["availability"][0]["topic"] == AVAIL_TOPIC == "front_door/lock/availability"
    )
    assert p["availability"][0]["payload_available"] == "online"
    assert p["availability"][0]["payload_not_available"] == "offline"


def test_discovery_payload_groups_entity_under_a_device():
    p = discovery_payload()
    assert p["device"]["identifiers"] == ["front_door_lock_sensor"]
    assert p["device"]["name"] == "Front Door Lock"
    assert p["device"]["suggested_area"] == "Hallway"


def test_discovery_configs_tombstone_old_binary_sensor():
    cfgs = dict(discovery_configs("homeassistant"))
    assert "homeassistant/lock/front_door_lock/config" in cfgs
    assert "homeassistant/button/front_door_lock_check/config" in cfgs
    # empty payload removes the stale binary-sensor entity from HA
    assert cfgs["homeassistant/binary_sensor/front_door_lock/config"] == ""


def test_discovery_configs_include_diagnostic_sensors_and_preview_camera():
    import json

    cfgs = dict(discovery_configs("homeassistant"))
    for uid in (
        "front_door_lock_orientation",
        "front_door_lock_match_score",
        "front_door_lock_match_margin",
        "front_door_lock_confirm",
        "front_door_lock_inference_ms",
    ):
        p = json.loads(cfgs[f"homeassistant/sensor/{uid}/config"])
        assert p["state_topic"].startswith("front_door/lock/diag/")
        assert p["device"]["identifiers"] == ["front_door_lock_sensor"]
    cam = json.loads(cfgs["homeassistant/camera/front_door_lock_preview/config"])
    assert cam["topic"] == "front_door/lock/image"
    assert cam["content_type"] == "image/jpeg"
    score = json.loads(cfgs["homeassistant/sensor/front_door_lock_match_score/config"])
    assert score["state_topic"] == "front_door/lock/diag/score"


def test_discovery_configs_tombstone_removed_pixel_sensors():
    cfgs = dict(discovery_configs("homeassistant"))
    # empty payloads remove the stale pixel-count entities from HA
    assert cfgs["homeassistant/sensor/front_door_lock_sticker_px/config"] == ""
    assert cfgs["homeassistant/sensor/front_door_lock_housing_px/config"] == ""


def test_ensure_templates_exits_loudly(monkeypatch, tmp_path):
    import detector
    import main as main_module

    monkeypatch.setattr(detector, "_TEMPLATE_DIR", tmp_path)
    with pytest.raises(SystemExit):
        main_module.ensure_templates()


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


def test_transient_unknown_does_not_flap_confirmed_state_offline():
    c = FakeClient()
    sm = LockStateMachine()
    burst_run(c, sm, ["locked"])
    c.published.clear()
    # First transient unknown (e.g. walk-by occlusion) does not mark offline
    burst_run(c, sm, ["unknown"])
    assert (AVAIL_TOPIC, "offline") not in c.published
    # Second consecutive unknown marks offline
    burst_run(c, sm, ["unknown"])
    assert (AVAIL_TOPIC, "offline") in c.published
    # A valid reading brings it back online and resets the streak
    c.published.clear()
    burst_run(c, sm, ["locked"])
    assert (AVAIL_TOPIC, "online") in c.published
    c.published.clear()
    burst_run(c, sm, ["unknown"])
    assert (AVAIL_TOPIC, "offline") not in c.published


def test_run_check_republishes_state_even_without_change():
    c = FakeClient()
    sm = LockStateMachine()
    for _ in range(2):
        run_check(
            c,
            sm,
            "unused",
            (0, 0, 1, 1),
            fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
            analyzer=fake_analyzer(),
        )
    assert sum(1 for t, _ in c.published if t == STATE_TOPIC) == 2


def scripted_analyzer(readings):
    """Analyzer that returns one scripted reading per call."""
    it = iter(readings)

    def _analyze(img, roi):
        r = next(it)
        return {
            "reading": r,
            "orientation": "vertical" if r == "locked" else "horizontal",
            "score": 0.8,
            "score_h": 0.8,
            "score_v": 0.3,
            "margin": 0.3,
            "inference_ms": 1.0,
            "annotated": np.zeros((8, 8, 3), np.uint8),
        }

    return _analyze


def no_sleep(_seconds):
    pass


def burst_run(c, sm, readings):
    """One run_check cycle with a fixed fetcher and no real sleeping."""
    run_check(
        c,
        sm,
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        analyzer=scripted_analyzer(readings),
        sleeper=no_sleep,
    )


def test_burst_confirms_change():
    c = FakeClient()
    sm = LockStateMachine()
    burst_run(c, sm, ["locked"])  # first reading commits immediately
    c.published.clear()
    burst_run(c, sm, ["unlocked", "unlocked", "unlocked"])
    assert (STATE_TOPIC, "unlocked") in c.published
    assert (CONFIRM_TOPIC, "confirmed") in c.published


def test_lone_candidate_is_rejected():
    c = FakeClient()
    sm = LockStateMachine()
    burst_run(c, sm, ["locked"])
    c.published.clear()
    burst_run(c, sm, ["unlocked", "locked", "locked"])
    assert (CONFIRM_TOPIC, "rejected") in c.published
    # self-heal republish carries the confirmed state, never the candidate
    assert (STATE_TOPIC, "locked") in c.published
    assert (STATE_TOPIC, "unlocked") not in c.published


def test_majority_of_three_confirms():
    c = FakeClient()
    sm = LockStateMachine()
    burst_run(c, sm, ["locked"])
    c.published.clear()
    burst_run(c, sm, ["unlocked", "unlocked", "locked"])
    assert (STATE_TOPIC, "unlocked") in c.published
    assert (CONFIRM_TOPIC, "confirmed") in c.published


def test_unknown_burst_frames_do_not_reach_quorum():
    c = FakeClient()
    sm = LockStateMachine()
    burst_run(c, sm, ["locked"])
    c.published.clear()
    burst_run(c, sm, ["unlocked", "unknown", "unknown"])
    assert (CONFIRM_TOPIC, "rejected") in c.published
    assert sm.confirmed == "locked"


def fake_analyzer(reading="locked", orientation="horizontal"):
    def _analyze(img, roi):
        return {
            "reading": reading,
            "orientation": orientation,
            "score": 0.8,
            "score_h": 0.8,
            "score_v": 0.3,
            "margin": 0.14,
            "match_box": (0, 0, 10, 10),
            "inference_ms": 1.23,
            "annotated": np.zeros((8, 8, 3), np.uint8),
        }

    return _analyze


def test_run_check_publishes_state_when_analyzer_reports():
    c = FakeClient()
    run_check(
        c,
        LockStateMachine(),
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        analyzer=fake_analyzer(),
    )
    assert (STATE_TOPIC, "locked") in c.published
    assert (AVAIL_TOPIC, "online") in c.published


def test_run_check_normalizes_snapshot_before_analyze():
    # A 2K snapshot (camera quality changed) must reach the analyzer at the
    # calibration resolution so ROI/template pixels stay valid.
    seen = {}

    def spy(img, roi):
        seen["shape"] = img.shape
        return fake_analyzer()(img, roi)

    run_check(
        FakeClient(),
        LockStateMachine(),
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((1296, 2304, 3), np.uint8),
        analyzer=spy,
    )
    assert seen["shape"][:2] == (1080, 1920)


def _archives(tmp_path):
    import json

    return [json.loads(p.read_text()) for p in sorted(tmp_path.glob("*.json"))]


def _archived_run(c, sm, tmp_path, readings):
    run_check(
        c,
        sm,
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        analyzer=scripted_analyzer(readings),
        sleeper=no_sleep,
        archive_dir=str(tmp_path),
    )


def _clear(tmp_path):
    for p in list(tmp_path.glob("*.json")) + list(tmp_path.glob("*.jpg")):
        p.unlink()


def test_archive_records_confirmed_change_with_all_frames(tmp_path):
    c = FakeClient()
    sm = LockStateMachine()
    _archived_run(c, sm, tmp_path, ["locked"])  # initial commit
    (initial,) = _archives(tmp_path)
    assert initial["event"] == "commit"
    assert initial["confirmed_before"] is None
    assert len(initial["frames"]) == 1
    _clear(tmp_path)

    _archived_run(c, sm, tmp_path, ["unlocked", "unlocked", "unlocked"])
    (a,) = _archives(tmp_path)
    assert a["event"] == "commit"
    assert a["confirmed_before"] == "locked"
    assert a["candidate"] == "unlocked"
    assert a["confirmed_after"] == "unlocked"
    assert a["votes"] == 3
    assert [f["tag"] for f in a["frames"]] == ["trigger", "burst1", "burst2"]
    assert [f["reading"] for f in a["frames"]] == ["unlocked"] * 3
    jpgs = sorted(tmp_path.glob("*.jpg"))
    assert len(jpgs) == 3
    for f in a["frames"]:
        assert (tmp_path / f["file"]).exists()
        for key in (
            "score",
            "score_h",
            "score_v",
            "margin",
            "orientation",
            "inference_ms",
            "shape",
        ):
            assert key in f


def test_archive_records_rejected_change(tmp_path):
    c = FakeClient()
    sm = LockStateMachine()
    _archived_run(c, sm, tmp_path, ["locked"])
    _clear(tmp_path)
    _archived_run(c, sm, tmp_path, ["unlocked", "locked", "locked"])
    (a,) = _archives(tmp_path)
    assert a["event"] == "reject"
    assert a["votes"] == 1
    assert a["confirmed_after"] == "locked"
    assert [f["reading"] for f in a["frames"]] == [
        "unlocked",
        "locked",
        "locked",
    ]


def test_archive_keeps_unknown_burst_frames(tmp_path):
    c = FakeClient()
    sm = LockStateMachine()
    _archived_run(c, sm, tmp_path, ["locked"])
    _clear(tmp_path)
    _archived_run(c, sm, tmp_path, ["unlocked", "unknown", "unknown"])
    (a,) = _archives(tmp_path)
    assert a["event"] == "reject"
    assert [f["reading"] for f in a["frames"]] == [
        "unlocked",
        "unknown",
        "unknown",
    ]


def test_archive_records_unavailable_reading(tmp_path):
    c = FakeClient()
    sm = LockStateMachine()
    _archived_run(c, sm, tmp_path, ["locked"])
    _clear(tmp_path)
    _archived_run(c, sm, tmp_path, ["unknown"])
    (a,) = _archives(tmp_path)
    assert a["event"] == "unavailable"
    assert a["confirmed_before"] == "locked"
    assert a["candidate"] is None
    assert [f["tag"] for f in a["frames"]] == ["trigger"]
    assert a["frames"][0]["reading"] == "unknown"
    assert (tmp_path / a["frames"][0]["file"]).exists()


def test_archive_records_fetch_failure_without_frames(tmp_path):
    c = FakeClient()
    sm = LockStateMachine()
    run_check(
        c,
        sm,
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: None,
        sleeper=no_sleep,
        archive_dir=str(tmp_path),
    )
    (a,) = _archives(tmp_path)
    assert a["event"] == "unavailable"
    assert a["frames"] == []
    assert not list(tmp_path.glob("*.jpg"))


def test_archive_writes_nothing_when_state_is_unchanged(tmp_path):
    c = FakeClient()
    sm = LockStateMachine()
    _archived_run(c, sm, tmp_path, ["locked"])
    _clear(tmp_path)
    _archived_run(c, sm, tmp_path, ["locked"])
    assert _archives(tmp_path) == []
    assert not list(tmp_path.glob("*.jpg"))


def test_run_check_publishes_diagnostics_and_preview_image():
    c = FakeClient()
    run_check(
        c,
        LockStateMachine(),
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        analyzer=fake_analyzer(orientation="vertical"),
    )
    assert (ORIENTATION_TOPIC, "vertical") in c.published
    assert (SCORE_TOPIC, "0.80") in c.published
    assert (INFERENCE_MS_TOPIC, "1.2") in c.published
    assert (MARGIN_TOPIC, "0.14") in c.published
    images = [p for t, p in c.published if t == IMAGE_TOPIC]
    assert images and isinstance(images[0], (bytes, bytearray)) and len(images[0]) > 0
