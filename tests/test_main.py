import logging

import numpy as np
import pytest

from detector import DEFAULT_ROI
from main import (
    AVAIL_TOPIC,
    CALIBRATION_TOPIC,
    CALIBRATE_TOPIC,
    CHECK_TOPIC,
    COMMAND_TOPIC,
    CONFIRM_TOPIC,
    IMAGE_TOPIC,
    INFERENCE_MS_TOPIC,
    MARGIN_TOPIC,
    ORIENTATION_TOPIC,
    SCORE_TOPIC,
    STATE_TOPIC,
    Calibration,
    button_payload,
    calibrate_button_payload,
    calibration_file,
    connect_with_retry,
    discovery_configs,
    discovery_payload,
    load_calibration,
    mask_url,
    parse_poll_seconds,
    parse_roi,
    parse_seconds,
    resolve_log_level,
    run_calibration,
    save_calibration,
    run_check,
    safe_check,
    AutoCalibrator,
    dismiss_notification,
    load_state,
    notify_unavailable,
    parse_int,
    save_state,
    state_file,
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


def test_calibrate_button_payload_and_discovery():
    p = calibrate_button_payload()
    assert p["command_topic"] == CALIBRATE_TOPIC == "front_door/lock/calibrate"
    assert p["payload_press"] == "CALIBRATE"
    assert p["availability"][0]["topic"] == AVAIL_TOPIC
    cfgs = dict(discovery_configs("homeassistant"))
    assert "homeassistant/button/front_door_lock_calibrate/config" in cfgs
    assert "homeassistant/sensor/front_door_lock_calibration/config" in cfgs


def _frame():
    return np.zeros((1080, 1920, 3), np.uint8)


def test_parse_int_falls_back_on_bad_input():
    assert parse_int("5", 3) == 5
    assert parse_int("nope", 3) == 3
    assert parse_int(None, 3) == 3
    assert parse_int("0", 3) == 3  # non-positive falls back


def test_auto_calibrator_fires_at_streak_and_respects_cooldown():
    cal = AutoCalibrator(after_unknowns=3, cooldown_s=600)
    assert cal.should_attempt(0, 2) is False
    assert cal.should_attempt(0, 3) is True
    cal.record_attempt(0)
    assert cal.should_attempt(100, 5) is False  # still in cooldown
    assert cal.should_attempt(600, 5) is True  # cooldown elapsed


def test_state_save_load_roundtrip_and_invalid(tmp_path):
    path = state_file(str(tmp_path))
    assert path is not None and path.name == "state.json"
    assert load_state(path) is None  # missing
    assert load_state(None) is None
    assert save_state(path, "locked") is True
    assert load_state(path) == "locked"
    path.write_text('{"state": "jammed"}')
    assert load_state(path) is None  # invalid value
    path.write_text("not json")
    assert load_state(path) is None  # corrupt
    assert save_state(path, "jammed") is False
    assert save_state(None, "locked") is False


def test_notify_unavailable_posts_and_dismisses():
    calls = []

    class Resp:
        status_code = 200

    def poster(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json))
        return Resp()

    assert notify_unavailable("http://ha:8123/", "tok", poster=poster) is True
    assert calls[0][0] == "http://ha:8123/api/services/persistent_notification/create"
    assert calls[0][1]["Authorization"] == "Bearer tok"
    assert calls[0][2]["message_id"] == "front_door_lock_unavailable"
    assert dismiss_notification("http://ha:8123", "tok", poster=poster) is True
    assert calls[1][0].endswith("/persistent_notification/dismiss")
    assert notify_unavailable("", "tok", poster=poster) is False
    assert notify_unavailable("http://ha", "", poster=poster) is False


def test_notify_failure_is_best_effort():
    def boom(*a, **k):
        raise RuntimeError("ha down")

    assert notify_unavailable("http://ha", "tok", poster=boom) is False
    assert dismiss_notification("http://ha", "tok", poster=boom) is False


def test_run_calibration_success_updates_and_persists(tmp_path):
    c = FakeClient()
    cal = Calibration()
    path = calibration_file(str(tmp_path))
    ok = run_calibration(
        c, "unused", DEFAULT_ROI, cal,
        fetcher=lambda url: _frame(),
        calibrator=lambda img, roi: {
            "housing_origin": (233, 149),
            "sticker_anchor": (253, 176),
            "housing_score": 0.88,
            "reading": "unlocked",
        },
        calibration_path=path,
    )
    assert ok is True
    assert cal.housing_origin == (233, 149)
    assert cal.sticker_anchor == (253, 176)
    assert (CALIBRATION_TOPIC, "success") in c.published
    assert load_calibration(path, DEFAULT_ROI).housing_origin == (233, 149)


def test_run_calibration_failure_keeps_previous_anchor():
    c = FakeClient()
    cal = Calibration()
    assert run_calibration(
        c, "unused", DEFAULT_ROI, cal,
        fetcher=lambda url: _frame(),
        calibrator=lambda img, roi: None,
    ) is False
    assert cal.housing_origin == (232, 82)
    assert (CALIBRATION_TOPIC, "failed") in c.published


def test_run_calibration_fetch_failure_keeps_anchor():
    c = FakeClient()
    cal = Calibration()
    assert run_calibration(c, "unused", DEFAULT_ROI, cal, fetcher=lambda url: None) is False
    assert cal.housing_origin == (232, 82)
    assert (CALIBRATION_TOPIC, "failed") in c.published


def test_load_calibration_rejects_corrupt_or_invalid(tmp_path):
    path = tmp_path / "calibration.json"
    assert load_calibration(None, DEFAULT_ROI).housing_origin == (232, 82)
    assert load_calibration(path, DEFAULT_ROI).housing_origin == (232, 82)  # missing
    path.write_text("not json")
    assert load_calibration(path, DEFAULT_ROI).housing_origin == (232, 82)
    path.write_text('{"housing_origin": [9999, 82]}')  # outside ROI
    assert load_calibration(path, DEFAULT_ROI).housing_origin == (232, 82)
    assert save_calibration(path, (233, 149)) is True
    loaded = load_calibration(path, DEFAULT_ROI)
    assert loaded.housing_origin == (233, 149)
    assert loaded.sticker_anchor == (253, 176)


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


# --- crash guards: one bad frame must not kill the poll loop or the MQTT thread


def boom_analyzer(img, roi):
    raise RuntimeError("analyzer bug")


def test_safe_check_swallows_analyzer_crash():
    # With no confirmed state yet, a crashed check counts as unknown and the
    # entity goes offline (mirrors the fetch-failure path).
    c = FakeClient()
    result = safe_check(
        c,
        LockStateMachine(),
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        analyzer=boom_analyzer,
        sleeper=no_sleep,
    )
    assert result == "unknown"
    assert (AVAIL_TOPIC, "offline") in c.published


def test_safe_check_crash_holds_confirmed_state_then_debounces_offline():
    c = FakeClient()
    sm = LockStateMachine()
    sm.commit("locked")
    c.published.clear()
    for expect_offline in (False, True):
        safe_check(
            c,
            sm,
            "unused",
            (0, 0, 1, 1),
            fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
            analyzer=boom_analyzer,
            sleeper=no_sleep,
        )
        assert sm.confirmed == "locked"  # a crash never changes the state
        assert ((AVAIL_TOPIC, "offline") in c.published) is expect_offline
        c.published.clear()


def test_safe_check_crash_mid_burst_keeps_confirmed_state():
    # Crash on a burst frame after a candidate reading: the candidate must
    # not advance, and the confirmed state survives.
    c = FakeClient()
    sm = LockStateMachine()
    burst_run(c, sm, ["locked"])  # initial commit
    c.published.clear()
    calls = {"n": 0}

    def crash_on_burst(img, roi):
        calls["n"] += 1
        if calls["n"] == 1:
            return scripted_analyzer(["unlocked"])(img, roi)  # trigger
        raise RuntimeError("burst frame crash")

    result = safe_check(
        c,
        sm,
        "unused",
        (0, 0, 1, 1),
        fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
        analyzer=crash_on_burst,
        sleeper=no_sleep,
    )
    assert result == "unknown"
    assert sm.confirmed == "locked"
    assert (CONFIRM_TOPIC, "confirmed") not in c.published
    assert (STATE_TOPIC, "unlocked") not in c.published


def test_safe_check_logs_the_crash_with_traceback(caplog):
    # The traceback is the docker-log diagnostic for a recurring crash.
    c = FakeClient()
    with caplog.at_level(logging.ERROR, logger="front_door_lock"):
        safe_check(
            c,
            LockStateMachine(),
            "unused",
            (0, 0, 1, 1),
            fetcher=lambda url: np.zeros((4, 4, 3), np.uint8),
            analyzer=boom_analyzer,
            sleeper=no_sleep,
        )
    assert "check crashed" in caplog.text
    assert "analyzer bug" in caplog.text


# --- startup hardening helpers


def test_connect_with_retry_retries_until_connected():
    # A broker that is briefly down at container start must not kill the
    # service: retry instead of raising out of main().
    attempts = {"n": 0}
    sleeps = []

    class FlakyBroker:
        def connect(self, host, port, keepalive):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise ConnectionRefusedError("refused")

    connect_with_retry(
        FlakyBroker(), "broker", 1883, retry_s=5, sleeper=sleeps.append
    )
    assert attempts["n"] == 3
    assert sleeps == [5, 5]


def test_parse_poll_seconds_valid_and_default():
    assert parse_poll_seconds("30") == 30
    assert parse_poll_seconds(None) == 60


def test_parse_poll_seconds_bad_or_zero_falls_back():
    assert parse_poll_seconds("abc") == 60
    # A 0 or negative interval would busy-loop the camera snapshot endpoint
    assert parse_poll_seconds("0") == 1
    assert parse_poll_seconds("-5") == 1


def test_resolve_log_level_names_and_fallback():
    assert resolve_log_level("DEBUG") == logging.DEBUG
    assert resolve_log_level("info") == logging.INFO
    assert resolve_log_level(None) == logging.INFO
    assert resolve_log_level("") == logging.INFO
    assert resolve_log_level("bogus") == logging.INFO


def test_mask_url_hides_webhook_token():
    # The Scrypted webhook URL carries a secret path token; docker logs must
    # not leak it, but the host stays visible for debugging.
    assert (
        mask_url("http://scrypted.local:10200/api/v1/webhooks/SEKRET/snap")
        == "http://scrypted.local:10200/***"
    )
    assert mask_url("https://example.org/x") == "https://example.org/***"
    assert mask_url("garbage") == "***"


def test_log_banner_emits_framed_aligned_config_table(caplog):
    # Startup logs should read like a framed banner: a title between rules and
    # an aligned "Label : value" table, so a misconfig is spotable at a glance.
    from main import _log_banner

    with caplog.at_level(logging.INFO, logger="front_door_lock"):
        _log_banner(
            "FRONT DOOR LOCK SENSOR",
            [("MQTT Broker", "host:1883"), ("A Longer Label", "v")],
        )

    lines = caplog.text.splitlines()
    assert any("FRONT DOOR LOCK SENSOR" in ln for ln in lines)
    assert any("=" * 10 in ln for ln in lines)  # the framing rules
    rows = [ln for ln in lines if ": " in ln]
    assert any("MQTT Broker" in ln and "host:1883" in ln for ln in rows)
    assert any("A Longer Label" in ln and "v" in ln for ln in rows)
    # the two rows align their colons in the same column
    assert len({ln.index(":") for ln in rows}) == 1


def test_parse_seconds_valid_and_default():
    assert parse_seconds("30", 60) == 30
    assert parse_seconds(None, 5) == 5


def test_parse_seconds_bad_or_zero_falls_back():
    assert parse_seconds("abc", 20) == 20
    assert parse_seconds("0", 20) == 1      # 1s floor
    assert parse_seconds("-5", 20) == 1
