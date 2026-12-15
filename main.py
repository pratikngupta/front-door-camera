"""Front door lock sensor service: snapshot -> detect -> MQTT (HA discovery)."""

import json
import logging
import threading
import time

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import requests

from archive import save_event
from config import get_env
from detector import DEFAULT_ROI, _load_templates, analyze, normalize_size
from state import LockStateMachine

STATE_TOPIC = "front_door/lock/state"
AVAIL_TOPIC = "front_door/lock/availability"
CHECK_TOPIC = "front_door/lock/check"
COMMAND_TOPIC = "front_door/lock/set"

DIAG_PREFIX = "front_door/lock/diag"
ORIENTATION_TOPIC = f"{DIAG_PREFIX}/orientation"
SCORE_TOPIC = f"{DIAG_PREFIX}/score"
MARGIN_TOPIC = f"{DIAG_PREFIX}/margin"
INFERENCE_MS_TOPIC = f"{DIAG_PREFIX}/inference_ms"
IMAGE_TOPIC = "front_door/lock/image"
CONFIRM_TOPIC = f"{DIAG_PREFIX}/confirm"

# Change confirmation: a candidate reading triggers a burst of extra
# snapshots inside this window; the state change commits only when a
# quorum of all frames (trigger + burst) agrees on it.
CONFIRM_READINGS = 3
CONFIRM_WINDOW_S = 10
CONFIRM_QUORUM = 2
# Consecutive unknown/failed polls before marking a previously confirmed
# entity offline (prevents brief walk-by occlusion from flapping HA).
UNKNOWN_OFFLINE_AFTER = 2

AVAILABILITY = [
    {
        "topic": AVAIL_TOPIC,
        "payload_available": "online",
        "payload_not_available": "offline",
    }
]

log = logging.getLogger("front_door_lock")


def parse_roi(raw: str | None) -> tuple[int, int, int, int]:
    if not raw:
        return DEFAULT_ROI
    try:
        x, y, w, h = (int(v) for v in raw.split(","))
        return (x, y, w, h)
    except (ValueError, TypeError):
        log.warning("bad LOCK_ROI %r, using default", raw)
        return DEFAULT_ROI


def discovery_payload() -> dict:
    """HA MQTT *lock* platform config; command_topic is required by HA."""
    return {
        "name": "Front Door Lock",
        "unique_id": "front_door_lock",
        "state_topic": STATE_TOPIC,
        "command_topic": COMMAND_TOPIC,
        # our state topic publishes lowercase payloads
        "state_locked": "locked",
        "state_unlocked": "unlocked",
        "payload_lock": "LOCK",
        "payload_unlock": "UNLOCK",
        "availability": AVAILABILITY,
        "icon": "mdi:lock",
        "device": device_block(),
    }


def camera_payload() -> dict:
    return {
        "name": "Lock View",
        "unique_id": "front_door_lock_preview",
        "topic": IMAGE_TOPIC,
        "content_type": "image/jpeg",
        "availability": AVAILABILITY,
        "device": device_block(),
    }


def device_block() -> dict:
    return {
        "identifiers": ["front_door_lock_sensor"],
        "name": "Front Door Lock",
        "suggested_area": "Hallway",
    }


def button_payload() -> dict:
    return {
        "name": "Check Lock Now",
        "unique_id": "front_door_lock_check",
        "command_topic": CHECK_TOPIC,
        "payload_press": "CHECK",
        "availability": AVAILABILITY,
        "icon": "mdi:lock-check-outline",
        "device": device_block(),
    }


def discovery_configs(prefix: str) -> list[tuple[str, str]]:
    """Discovery topics to (re)publish on connect. The empty binary-sensor
    config is a tombstone that removes the stale entity from HA after the
    binary-sensor -> lock platform switch."""
    cfgs = [
        (f"{prefix}/lock/front_door_lock/config", json.dumps(discovery_payload())),
        (f"{prefix}/button/front_door_lock_check/config", json.dumps(button_payload())),
        (
            f"{prefix}/camera/front_door_lock_preview/config",
            json.dumps(camera_payload()),
        ),
        # empty payload removes the stale binary-sensor entity from HA
        (f"{prefix}/binary_sensor/front_door_lock/config", ""),
        # empty payloads remove the stale pixel-count entities after the
        # template-matching switch
        (f"{prefix}/sensor/front_door_lock_sticker_px/config", ""),
        (f"{prefix}/sensor/front_door_lock_housing_px/config", ""),
    ]
    for uid, extra in (
        (
            "front_door_lock_orientation",
            {
                "name": "Orientation",
                "state_topic": ORIENTATION_TOPIC,
                "icon": "mdi:axis-arrow",
            },
        ),
        (
            "front_door_lock_match_score",
            {
                "name": "Match Score",
                "state_topic": SCORE_TOPIC,
                "state_class": "measurement",
                "icon": "mdi:chart-line",
            },
        ),
        (
            "front_door_lock_match_margin",
            {
                "name": "Match Margin",
                "state_topic": MARGIN_TOPIC,
                "state_class": "measurement",
                "icon": "mdi:chart-line",
            },
        ),
        (
            "front_door_lock_confirm",
            {
                "name": "Change Confirm",
                "state_topic": CONFIRM_TOPIC,
                "icon": "mdi:check-decagram",
            },
        ),
        (
            "front_door_lock_inference_ms",
            {
                "name": "Inference Time",
                "state_topic": INFERENCE_MS_TOPIC,
                "unit_of_measurement": "ms",
                "device_class": "duration",
                "state_class": "measurement",
                "icon": "mdi:timer-outline",
            },
        ),
    ):
        cfgs.append(
            (
                f"{prefix}/sensor/{uid}/config",
                json.dumps(
                    {
                        **extra,
                        "unique_id": uid,
                        "availability": AVAILABILITY,
                        "device": device_block(),
                    }
                ),
            )
        )
    return cfgs


def fetch_snapshot(url: str) -> np.ndarray | None:
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:  # noqa: BLE001 — any fetch failure is unknown, not fatal
        log.warning("snapshot fetch failed: %s", e)
        return None


def _archive(archive_dir, event, before, candidate, after, votes, frames):
    """Best-effort: an archive write must never kill the poll loop."""
    if not archive_dir:
        return
    try:
        save_event(
            archive_dir,
            event=event,
            confirmed_before=before,
            candidate=candidate,
            confirmed_after=after,
            votes=votes,
            frames=frames,
        )
    except Exception as e:  # noqa: BLE001 — archiving is diagnostic only
        log.warning("archive write failed: %s", e)


def run_check(
    client,
    sm: LockStateMachine,
    snapshot_url: str,
    roi,
    *,
    fetcher=fetch_snapshot,
    analyzer=analyze,
    sleeper=time.sleep,
    archive_dir: str | None = None,
) -> str:
    """One snapshot -> analyze -> publish; shared by the poll loop and the
    on-demand check button. Also publishes the diagnostic sensors and the
    annotated preview image so misreads can be eyeballed in HA."""
    img = fetcher(snapshot_url)
    if img is None:
        if sm.record_unknown(UNKNOWN_OFFLINE_AFTER):
            client.publish(AVAIL_TOPIC, "offline", qos=1, retain=True)
            log.info("reading unknown -> unavailable")
        else:
            log.info(
                "reading unknown (%d/%d before unavailable; holding %s)",
                sm.unknown_streak,
                UNKNOWN_OFFLINE_AFTER,
                sm.confirmed,
            )
        _archive(archive_dir, "unavailable", sm.confirmed, None, sm.confirmed,
                 0, [])
        return "unknown"
    img = normalize_size(img)  # camera quality changes must not break calibration
    diag = analyzer(img, roi)
    reading = diag["reading"]
    client.publish(ORIENTATION_TOPIC, diag["orientation"], qos=1, retain=True)
    client.publish(SCORE_TOPIC, f"{diag['score']:.2f}", qos=1, retain=True)
    client.publish(MARGIN_TOPIC, f"{diag['margin']:.2f}", qos=1, retain=True)
    client.publish(
        INFERENCE_MS_TOPIC, f"{diag['inference_ms']:.1f}", qos=1, retain=True
    )
    ok, buf = cv2.imencode(".jpg", diag["annotated"])
    if ok:
        client.publish(IMAGE_TOPIC, buf.tobytes(), qos=1, retain=True)
    if reading == "unknown":
        if sm.record_unknown(UNKNOWN_OFFLINE_AFTER):
            client.publish(AVAIL_TOPIC, "offline", qos=1, retain=True)
            log.info("reading unknown -> unavailable")
        else:
            log.info(
                "reading unknown (%d/%d before unavailable; holding %s)",
                sm.unknown_streak,
                UNKNOWN_OFFLINE_AFTER,
                sm.confirmed,
            )
        _archive(archive_dir, "unavailable", sm.confirmed, None, sm.confirmed,
                 0, [("trigger", img, diag)])
        return reading

    candidate = sm.observe(reading)
    if candidate is None:
        # same as the confirmed state: republish it so a freshly created HA
        # entity (or one that missed a retained delivery) self-heals
        client.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
        client.publish(STATE_TOPIC, sm.confirmed, qos=1, retain=True)
        log.info("reading %s (no change)", reading)
        return reading
    if sm.confirmed is None:
        sm.commit(reading)
        client.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
        client.publish(STATE_TOPIC, reading, qos=1, retain=True)
        log.info("state -> %s", reading)
        _archive(archive_dir, "commit", None, reading, reading, 1,
                 [("trigger", img, diag)])
        return reading

    # candidate change: confirm with a burst inside the window
    before = sm.confirmed
    votes = 1
    frames = [("trigger", img, diag)]
    for k in range(CONFIRM_READINGS - 1):
        sleeper(CONFIRM_WINDOW_S / (CONFIRM_READINGS - 1))
        img2 = fetcher(snapshot_url)
        burst_reading = "unknown"
        if img2 is not None:
            img2 = normalize_size(img2)
            diag2 = analyzer(img2, roi)
            burst_reading = diag2["reading"]
            frames.append((f"burst{k + 1}", img2, diag2))
        if burst_reading == candidate:
            votes += 1
    client.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
    if votes >= CONFIRM_QUORUM:
        sm.commit(candidate)
        client.publish(STATE_TOPIC, candidate, qos=1, retain=True)
        client.publish(CONFIRM_TOPIC, "confirmed", qos=1, retain=True)
        log.info("state -> %s (burst %d/%d)", candidate, votes,
                 CONFIRM_READINGS)
        event = "commit"
    else:
        # false positive: keep the confirmed state, republish it for HA
        client.publish(STATE_TOPIC, sm.confirmed, qos=1, retain=True)
        client.publish(CONFIRM_TOPIC, "rejected", qos=1, retain=True)
        log.info("change to %s not confirmed (burst %d/%d)", candidate,
                 votes, CONFIRM_READINGS)
        event = "reject"
    _archive(archive_dir, event, before, candidate, sm.confirmed, votes,
             frames)
    return reading


def ensure_templates() -> None:
    """Fail at startup, not mid-poll, when the sticker templates are gone."""
    try:
        _load_templates()
    except FileNotFoundError as e:
        log.error("%s", e)
        raise SystemExit(1) from e


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    broker = get_env("MQTT_BROKER")
    snapshot_url = get_env("SCRYPTED_WEBHOOK_URL")
    if not broker or not snapshot_url:
        raise SystemExit("MQTT_BROKER and SCRYPTED_WEBHOOK_URL are required")
    ensure_templates()
    prefix = get_env("MQTT_DISCOVERY_PREFIX", "homeassistant") or "homeassistant"
    poll = int(get_env("POLL_SECONDS", "60") or 60)
    roi = parse_roi(get_env("LOCK_ROI"))
    archive_dir = get_env("ARCHIVE_DIR")
    user = get_env("MQTT_USER")
    password = get_env("MQTT_PASSWORD")

    # paho 2.x requires CallbackAPIVersion; its bundled stubs don't re-export it
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,  # pyright: ignore[reportPrivateImportUsage]
        client_id=get_env("MQTT_CLIENT_ID", "front-door-lock"),
    )
    client.will_set(AVAIL_TOPIC, payload="offline", qos=1, retain=True)
    if user:
        client.username_pw_set(user, password or "")
    sm = LockStateMachine()
    check_lock = threading.Lock()

    def on_connect(_c, _u, _f, reason, _p):
        if reason != 0:
            log.error(
                "MQTT connection refused (reason %s); check broker/credentials", reason
            )
            return
        for topic, payload in discovery_configs(prefix):
            _c.publish(topic, payload, qos=1, retain=True)
        _c.subscribe(CHECK_TOPIC, qos=1)
        _c.subscribe(COMMAND_TOPIC, qos=1)
        _c.publish(AVAIL_TOPIC, "online", qos=1, retain=True)

    def on_message(_c, _u, msg):
        payload = msg.payload.strip()
        if msg.topic == CHECK_TOPIC and payload == b"CHECK":
            log.info("on-demand check requested")
            with check_lock:
                run_check(client, sm, snapshot_url, roi, archive_dir=archive_dir)
        elif msg.topic == COMMAND_TOPIC:
            # observation-only: we cannot actuate the lock, but confirm the
            # command with a fresh reading so HA never waits for a stale state
            log.info(
                "lock command %r received; actuation unsupported, refreshing",
                payload,
            )
            with check_lock:
                run_check(client, sm, snapshot_url, roi, archive_dir=archive_dir)

    def on_log(_c, _u, level, buf):
        if level >= logging.WARNING:  # paho passes logging-level ints
            log.warning("mqtt: %s", buf)

    client.on_connect = on_connect
    client.on_message = on_message
    client.on_log = on_log
    log.info(
        "config: broker=%s port=%s url=%s poll=%ss roi=%s archive=%s",
        broker,
        get_env("MQTT_PORT", "1883"),
        snapshot_url,
        poll,
        roi,
        archive_dir or "off",
    )
    client.connect(broker, int(get_env("MQTT_PORT", "1883") or 1883), 60)
    client.loop_start()

    log.info("polling every %ss, roi=%s", poll, roi)
    while True:
        with check_lock:
            run_check(client, sm, snapshot_url, roi, archive_dir=archive_dir)
        time.sleep(poll)


if __name__ == "__main__":
    main()
