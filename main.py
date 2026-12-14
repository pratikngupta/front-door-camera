"""Front door lock sensor service: snapshot -> detect -> MQTT (HA discovery)."""

import json
import logging
import time

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import requests

from config import get_env
from detector import DEFAULT_ROI, classify_lock
from state import LockStateMachine

STATE_TOPIC = "front_door/lock/state"
AVAIL_TOPIC = "front_door/lock/availability"
CHECK_TOPIC = "front_door/lock/check"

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
    return {
        "name": "Front Door Locked",
        "unique_id": "front_door_lock",
        "state_topic": STATE_TOPIC,
        "payload_on": "locked",
        "payload_off": "unlocked",
        "availability": [
            {
                "topic": AVAIL_TOPIC,
                "payload_available": "online",
                "payload_not_available": "offline",
            }
        ],
        "icon": "mdi:lock",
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
        "availability": [
            {
                "topic": AVAIL_TOPIC,
                "payload_available": "online",
                "payload_not_available": "offline",
            }
        ],
        "icon": "mdi:lock-check-outline",
        "device": device_block(),
    }


def fetch_snapshot(url: str) -> np.ndarray | None:
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:  # network/HTTP/decode errors are unknown, not fatal
        log.warning("snapshot fetch failed: %s", e)
        return None


def run_check(
    client,
    sm: LockStateMachine,
    snapshot_url: str,
    roi,
    *,
    fetcher=fetch_snapshot,
    classifier=classify_lock,
) -> str:
    """One snapshot -> classify -> publish; shared by the poll loop and the
    on-demand check button."""
    img = fetcher(snapshot_url)
    reading = classifier(img, roi) if img is not None else "unknown"
    new_state = sm.feed(reading)  # unknown resets the debounce streak
    if reading == "unknown":
        client.publish(AVAIL_TOPIC, "offline", qos=1, retain=True)
        log.info("reading unknown -> unavailable")
    else:
        client.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
        if new_state:
            client.publish(STATE_TOPIC, new_state, qos=1, retain=True)
            log.info("state -> %s", new_state)
        else:
            log.info("reading %s (no change)", reading)
    return reading


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    broker = get_env("MQTT_BROKER")
    snapshot_url = get_env("SCRYPTED_WEBHOOK_URL")
    if not broker or not snapshot_url:
        raise SystemExit("MQTT_BROKER and SCRYPTED_WEBHOOK_URL are required")
    prefix = get_env("MQTT_DISCOVERY_PREFIX", "homeassistant")
    poll = int(get_env("POLL_SECONDS", "60") or 60)
    roi = parse_roi(get_env("LOCK_ROI"))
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

    def on_connect(_c, _u, _f, reason, _p):
        if reason != 0:
            log.error(
                "MQTT connection refused (reason %s); check broker/credentials", reason
            )
            return
        _c.publish(
            f"{prefix}/binary_sensor/front_door_lock/config",
            json.dumps(discovery_payload()),
            qos=1,
            retain=True,
        )
        _c.publish(
            f"{prefix}/button/front_door_lock_check/config",
            json.dumps(button_payload()),
            qos=1,
            retain=True,
        )
        _c.subscribe(CHECK_TOPIC, qos=1)
        _c.publish(AVAIL_TOPIC, "online", qos=1, retain=True)

    def on_message(_c, _u, msg):
        if msg.topic == CHECK_TOPIC and msg.payload.strip() == b"CHECK":
            log.info("on-demand check requested")
            run_check(client, sm, snapshot_url, roi)

    def on_log(_c, _u, level, buf):
        if level >= logging.WARNING:  # paho passes logging-level ints
            log.warning("mqtt: %s", buf)

    client.on_connect = on_connect
    client.on_message = on_message
    client.on_log = on_log
    log.info(
        "config: broker=%s port=%s url=%s poll=%ss roi=%s",
        broker,
        get_env("MQTT_PORT", "1883"),
        snapshot_url,
        poll,
        roi,
    )
    client.connect(broker, int(get_env("MQTT_PORT", "1883") or 1883), 60)
    client.loop_start()

    log.info("polling every %ss, roi=%s", poll, roi)
    while True:
        run_check(client, sm, snapshot_url, roi)
        time.sleep(poll)


if __name__ == "__main__":
    main()
