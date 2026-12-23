"""Front door lock sensor service: snapshot -> detect -> MQTT (HA discovery)."""

import json
import logging
import os
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import requests

from archive import save_event
from config import get_env
from detector import (
    _TEMPLATE_DIR,
    DEFAULT_ROI,
    HOUSING_ANCHOR_OFFSET,
    HOUSING_ORIGIN,
    STICKER_ANCHOR,
    _load_housing_template,
    _load_templates,
    analyze,
    calibrate,
    normalize_size,
)
from door_sensor import DoorFusion, get_door_state
from state import LockStateMachine

STATE_TOPIC = "front_door/lock/state"
AVAIL_TOPIC = "front_door/lock/availability"
CHECK_TOPIC = "front_door/lock/check"
CALIBRATE_TOPIC = "front_door/lock/calibrate"
COMMAND_TOPIC = "front_door/lock/set"

DIAG_PREFIX = "front_door/lock/diag"
ORIENTATION_TOPIC = f"{DIAG_PREFIX}/orientation"
SCORE_TOPIC = f"{DIAG_PREFIX}/score"
MARGIN_TOPIC = f"{DIAG_PREFIX}/margin"
INFERENCE_MS_TOPIC = f"{DIAG_PREFIX}/inference_ms"
IMAGE_TOPIC = "front_door/lock/image"
CONFIRM_TOPIC = f"{DIAG_PREFIX}/confirm"
CALIBRATION_TOPIC = f"{DIAG_PREFIX}/calibration"

# Change confirmation: a candidate reading triggers a burst of extra
# snapshots inside this window; the state change commits only when a
# quorum of all frames (trigger + burst) agrees on it.
CONFIRM_READINGS = 3
CONFIRM_WINDOW_S = 10
CONFIRM_QUORUM = 2
# Consecutive unknown/failed polls before marking a previously confirmed
# entity offline (prevents brief walk-by occlusion from flapping HA).
UNKNOWN_OFFLINE_AFTER = 2
# Seconds between initial broker-connect retries at startup; once connected,
# paho's loop thread reconnects on its own.
BROKER_RETRY_S = 10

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


def parse_seconds(raw: str | None, default: int, *, name: str = "value") -> int:
    """Seconds-valued config with fallback to `default`; the 1s floor keeps a
    0 or negative value from busy-looping the caller."""
    if not raw:
        return default
    try:
        value = int(raw)
    except (ValueError, TypeError):
        log.warning("bad %s %r, using %ds", name, raw, default)
        return default
    if value < 1:
        log.warning("%s %d below 1s floor, using 1", name, value)
        return 1
    return value


def parse_int(raw: str | None, default: int, *, name: str = "value") -> int:
    """Positive-int config with fallback; non-positive falls back too, so a
    0/negative threshold can never mean 'always fire'."""
    if not raw:
        return default
    try:
        value = int(raw)
    except (ValueError, TypeError):
        log.warning("bad %s %r, using %d", name, raw, default)
        return default
    if value < 1:
        log.warning("%s %d below 1 floor, using %d", name, value, default)
        return default
    return value


def parse_poll_seconds(raw: str | None) -> int:
    """POLL_SECONDS with fallback; the 1s floor keeps a 0 or negative value
    from busy-looping the camera snapshot endpoint."""
    return parse_seconds(raw, 60, name="POLL_SECONDS")


def mask_url(url: str) -> str:
    """scheme://host[:port] with the path masked: the Scrypted webhook URL
    carries a secret token that must not leak into docker logs."""
    try:
        parts = urlparse(url)
        if parts.scheme and parts.netloc:
            return f"{parts.scheme}://{parts.netloc}/***"
    except ValueError:
        pass
    return "***"


def resolve_log_level(raw: str | None) -> int:
    """LOG_LEVEL name -> logging level int; missing or unknown falls back to
    INFO so a typo can neither silence nor flood the logs."""
    name = (raw or "").strip().upper()
    if not name:
        return logging.INFO
    level = logging.getLevelNamesMapping().get(name)
    if level is None:
        log.warning("unknown LOG_LEVEL %r, using INFO", raw)
        return logging.INFO
    return level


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


def calibrate_button_payload() -> dict:
    return {
        "name": "Calibrate Lock Position",
        "unique_id": "front_door_lock_calibrate",
        "command_topic": CALIBRATE_TOPIC,
        "payload_press": "CALIBRATE",
        "availability": AVAILABILITY,
        "icon": "mdi:crosshairs-gps",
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
            f"{prefix}/button/front_door_lock_calibrate/config",
            json.dumps(calibrate_button_payload()),
        ),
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
            "front_door_lock_calibration",
            {
                "name": "Last Calibration",
                "state_topic": CALIBRATION_TOPIC,
                "icon": "mdi:crosshairs-gps",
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


class Calibration:
    """Runtime housing/sticker anchors (ROI coords).

    Defaults to the committed calibration in detector.py; the Calibrate
    button replaces them when the camera moves, and they are persisted
    (see save_calibration) so a container restart keeps the new position
    instead of reverting to a stale one."""

    def __init__(self, housing_origin: tuple[int, int] = HOUSING_ORIGIN):
        self.housing_origin = housing_origin
        self.sticker_anchor = (
            housing_origin[0] + HOUSING_ANCHOR_OFFSET[0],
            housing_origin[1] + HOUSING_ANCHOR_OFFSET[1],
        )

    def detect(self, img, roi):
        """analyzer-compatible (img, roi) -> diag, bound to this anchor."""
        return analyze(
            img,
            roi,
            housing_origin=self.housing_origin,
            sticker_anchor=self.sticker_anchor,
        )

    def update(self, housing_origin: tuple[int, int]) -> None:
        self.housing_origin = housing_origin
        self.sticker_anchor = (
            housing_origin[0] + HOUSING_ANCHOR_OFFSET[0],
            housing_origin[1] + HOUSING_ANCHOR_OFFSET[1],
        )


def calibration_file(archive_dir: str | None) -> Path | None:
    """Persisted calibration lives in the archive bind mount — the only
    writable, restart-surviving path in the container. None when the
    archive is off, in which case calibration is in-memory only."""
    return Path(archive_dir) / "calibration.json" if archive_dir else None


def _valid_housing_origin(value, roi) -> tuple[int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return None
    origin = (value[0], value[1])
    h_tmpl, _ = _load_housing_template(_TEMPLATE_DIR)
    if h_tmpl is not None:
        _, _, w, h = roi
        if not (0 <= origin[0] and 0 <= origin[1]
                and origin[0] + h_tmpl.shape[1] <= w
                and origin[1] + h_tmpl.shape[0] <= h):
            return None
    return origin


def load_calibration(path: Path | None, roi) -> Calibration:
    """Committed defaults unless a valid persisted calibration exists."""
    if path is None:
        return Calibration()
    if not path.exists():
        return Calibration()  # first run: no calibration saved yet
    try:
        origin = _valid_housing_origin(json.loads(path.read_text()).get("housing_origin"), roi)
    except Exception as e:  # noqa: BLE001 — a corrupt file must not block startup
        log.warning("ignoring unreadable calibration %s: %s", path, e)
        return Calibration()
    if origin is None:
        log.warning("ignoring invalid calibration %s", path)
        return Calibration()
    log.info("loaded calibration housing_origin=%s from %s", origin, path)
    return Calibration(origin)


def save_calibration(path: Path | None, housing_origin, *, housing_score=None, reading=None) -> bool:
    """Atomically persist the calibration; best-effort, never raises."""
    if path is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({
            "housing_origin": list(housing_origin),
            "sticker_anchor": [
                housing_origin[0] + HOUSING_ANCHOR_OFFSET[0],
                housing_origin[1] + HOUSING_ANCHOR_OFFSET[1],
            ],
            "housing_score": housing_score,
            "reading": reading,
        }, indent=1))
        os.replace(tmp, path)
        return True
    except Exception as e:  # noqa: BLE001 — in-memory calibration still applies
        log.warning("calibration persist failed (%s); in-memory only", e)
        return False


def run_calibration(
    client,
    snapshot_url: str,
    roi,
    calibration: Calibration,
    *,
    fetcher=None,
    calibrator=calibrate,
    calibration_path: Path | None = None,
) -> bool:
    """One snapshot -> full-frame housing search -> new anchor, on success.
    Returns True only when the new anchor was verified by a sticker read;
    a failed calibration leaves the previous anchor untouched."""
    img = (fetcher or fetch_snapshot)(snapshot_url)
    if img is None:
        client.publish(CALIBRATION_TOPIC, "failed", qos=1, retain=True)
        log.warning("calibration failed: snapshot fetch failed")
        return False
    result = calibrator(normalize_size(img), roi)
    if result is None:
        client.publish(CALIBRATION_TOPIC, "failed", qos=1, retain=True)
        log.warning("calibration failed: housing not found/confident in frame")
        return False
    old = calibration.housing_origin
    calibration.update(result["housing_origin"])
    save_calibration(
        calibration_path,
        calibration.housing_origin,
        housing_score=result.get("housing_score"),
        reading=result.get("reading"),
    )
    client.publish(CALIBRATION_TOPIC, "success", qos=1, retain=True)
    log.info(
        "calibrated housing_origin %s -> %s (housing %.2f, reading %s)",
        old, calibration.housing_origin,
        result.get("housing_score", 0.0), result.get("reading"),
    )
    return True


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


def _record_unknown(client, sm: LockStateMachine) -> None:
    """Debounce an unknown reading: offline at the streak threshold, else hold."""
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


def state_file(archive_dir: str | None) -> Path | None:
    """Persisted confirmed state, beside calibration.json in the archive
    bind mount — the only writable, restart-surviving path. None when
    the archive is off, in which case state is in-memory only."""
    return Path(archive_dir) / "state.json" if archive_dir else None


def load_state(path: Path | None) -> str | None:
    """Last confirmed state, or None when missing/corrupt/invalid."""
    if path is None or not path.exists():
        return None
    try:
        state = json.loads(path.read_text()).get("state")
    except Exception as e:  # noqa: BLE001 — a corrupt file must not block startup
        log.warning("ignoring unreadable state %s: %s", path, e)
        return None
    if state not in LockStateMachine.VALID:
        log.warning("ignoring invalid state %r in %s", state, path)
        return None
    return state


def save_state(path: Path | None, state: str) -> bool:
    """Atomically persist the confirmed state; best-effort, never raises."""
    if path is None or state not in LockStateMachine.VALID:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"state": state, "ts": time.time()}, indent=1))
        os.replace(tmp, path)
        return True
    except Exception as e:  # noqa: BLE001 — persistence must not break publishing
        log.warning("state persist failed (%s); in-memory only", e)
        return False


def _publish_state(client, state: str, state_path: Path | None = None) -> None:
    """Mark the entity online and publish its state, retained so a fresh
    Home Assistant entity self-heals. Persists the confirmed state when
    a state file is configured, so a restart restores it."""
    client.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
    client.publish(STATE_TOPIC, state, qos=1, retain=True)
    if state_path is not None:
        save_state(state_path, state)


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
    state_path: Path | None = None,
) -> str:
    """One snapshot -> analyze -> publish; shared by the poll loop and the
    on-demand check button. Also publishes the diagnostic sensors and the
    annotated preview image so misreads can be eyeballed in HA."""
    img = fetcher(snapshot_url)
    if img is None:
        _record_unknown(client, sm)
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
        _record_unknown(client, sm)
        _archive(archive_dir, "unavailable", sm.confirmed, None, sm.confirmed,
                 0, [("trigger", img, diag)])
        return reading

    candidate = sm.observe(reading)
    if candidate is None:
        # same as the confirmed state: republish it so a freshly created HA
        # entity (or one that missed a retained delivery) self-heals
        _publish_state(client, reading, state_path=state_path)
        log.info("reading %s (no change)", reading)
        return reading
    if sm.confirmed is None:
        sm.commit(reading)
        _publish_state(client, reading, state_path=state_path)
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
    if votes >= CONFIRM_QUORUM:
        sm.commit(candidate)
        _publish_state(client, candidate, state_path=state_path)
        client.publish(CONFIRM_TOPIC, "confirmed", qos=1, retain=True)
        log.info("state -> %s (burst %d/%d)", candidate, votes,
                 CONFIRM_READINGS)
        event = "commit"
    else:
        # false positive: keep the confirmed state, republish it for HA
        _publish_state(client, sm.confirmed, state_path=state_path)
        client.publish(CONFIRM_TOPIC, "rejected", qos=1, retain=True)
        log.info("change to %s not confirmed (burst %d/%d)", candidate,
                 votes, CONFIRM_READINGS)
        event = "reject"
    _archive(archive_dir, event, before, candidate, sm.confirmed, votes,
             frames)
    return reading


def safe_check(
    client,
    sm: LockStateMachine,
    snapshot_url: str,
    roi,
    *,
    fetcher=fetch_snapshot,
    analyzer=analyze,
    sleeper=time.sleep,
    archive_dir: str | None = None,
    state_path: Path | None = None,
) -> str:
    """run_check that never raises: the poll loop and paho's network thread
    must survive a crash in fetch, analyze or publish. A crashed check counts
    as unknown (the same debounce as a fetch failure) and the traceback lands
    in the logs — the docker-log diagnostic for a recurring crash."""
    try:
        return run_check(
            client,
            sm,
            snapshot_url,
            roi,
            fetcher=fetcher,
            analyzer=analyzer,
            sleeper=sleeper,
            archive_dir=archive_dir,
            state_path=state_path,
        )
    except Exception:
        log.exception("check crashed; confirmed state stays %s", sm.confirmed)
        if sm.record_unknown(UNKNOWN_OFFLINE_AFTER):
            client.publish(AVAIL_TOPIC, "offline", qos=1, retain=True)
        return "unknown"


class AutoCalibrator:
    """Gate for self-healing: fire when consecutive unknown camera checks
    reach the threshold and the cooldown since the last attempt elapsed.
    The cooldown stops a persistently occluded / dark frame from
    recalibrating every poll."""

    def __init__(self, after_unknowns: int = 3, cooldown_s: int = 600):
        self.after_unknowns = after_unknowns
        self.cooldown_s = cooldown_s
        self._last_attempt: float | None = None

    def should_attempt(self, now: float, consecutive_unknowns: int) -> bool:
        if consecutive_unknowns < self.after_unknowns:
            return False
        return self._last_attempt is None or now - self._last_attempt >= self.cooldown_s

    def record_attempt(self, now: float) -> None:
        self._last_attempt = now


NOTIFY_MESSAGE_ID = "front_door_lock_unavailable"


def _ha_post(ha_url: str, token: str, service: str, data: dict, *, poster) -> bool:
    try:
        resp = poster(
            f"{ha_url.rstrip('/')}/api/services/{service}",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=data,
            timeout=10,
        )
        return getattr(resp, "status_code", 200) < 300
    except Exception as e:  # noqa: BLE001 — notification must never break the poll loop
        log.warning("HA notification %s failed: %s", service, e)
        return False


def notify_unavailable(ha_url: str, token: str, *, poster=requests.post) -> bool:
    """Persistent HA notification that the lock has been unavailable."""
    if not ha_url or not token:
        return False
    return _ha_post(
        ha_url, token, "persistent_notification/create",
        {
            "message_id": NOTIFY_MESSAGE_ID,
            "title": "Front Door Lock unavailable",
            "message": (
                "The front door lock camera has not produced a valid "
                "reading for a while. Check the camera / press "
                "Calibrate Lock Position."
            ),
        },
        poster=poster,
    )


def dismiss_notification(ha_url: str, token: str, *, poster=requests.post) -> bool:
    """Clear the unavailable notification once readings are valid again."""
    if not ha_url or not token:
        return False
    return _ha_post(
        ha_url, token, "persistent_notification/dismiss",
        {"message_id": NOTIFY_MESSAGE_ID},
        poster=poster,
    )


def ensure_templates() -> None:
    """Fail at startup, not mid-poll, when the sticker templates are gone."""
    try:
        _load_templates()
    except FileNotFoundError as e:
        log.error("%s", e)
        raise SystemExit(1) from e
    log.info("sticker templates loaded from %s", _TEMPLATE_DIR)


def connect_with_retry(
    client,
    broker: str,
    port: int,
    *,
    retry_s: int = BROKER_RETRY_S,
    sleeper=time.sleep,
) -> None:
    """Initial broker connect with retries: a broker that is briefly down when
    the container starts must not kill the service into a docker restart
    loop. Once connected, paho's loop thread reconnects on its own."""
    while True:
        try:
            client.connect(broker, port, 60)
            return
        except Exception as e:  # noqa: BLE001 — any connect failure is retryable, not fatal
            log.warning(
                "broker %s:%s unreachable (%s); retrying in %ss",
                broker,
                port,
                e,
                retry_s,
            )
            sleeper(retry_s)


def _log_banner(title: str, rows: list[tuple[str, str]]) -> None:
    """Framed startup banner with an aligned label : value config table."""
    rule = "=" * 50
    width = max(len(label) for label, _ in rows)
    log.info(rule)
    log.info("   %s", title)
    log.info(rule)
    for label, value in rows:
        log.info("   %s: %s", f"{label:<{width}}", value)
    log.info(rule)


def main() -> None:
    level = resolve_log_level(get_env("LOG_LEVEL"))
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)s %(message)s"
    )
    broker = get_env("MQTT_BROKER")
    snapshot_url = get_env("SCRYPTED_WEBHOOK_URL")
    if not broker or not snapshot_url:
        raise SystemExit("MQTT_BROKER and SCRYPTED_WEBHOOK_URL are required")
    ensure_templates()
    prefix = get_env("MQTT_DISCOVERY_PREFIX", "homeassistant") or "homeassistant"
    poll = parse_poll_seconds(get_env("POLL_SECONDS"))
    port = int(get_env("MQTT_PORT", "1883") or 1883)
    roi = parse_roi(get_env("LOCK_ROI"))
    archive_dir = get_env("ARCHIVE_DIR")
    user = get_env("MQTT_USER")
    password = get_env("MQTT_PASSWORD")
    client_id = get_env("MQTT_CLIENT_ID") or "front-door-lock"

    ha_url = get_env("HA_URL")
    ha_token = get_env("HA_TOKEN")
    door_entity = get_env("DOOR_SENSOR_ENTITY") or "binary_sensor.hallway_front_door_door"
    door_poll = parse_seconds(get_env("DOOR_POLL_SECONDS"), 5, name="DOOR_POLL_SECONDS")
    burst_interval = parse_seconds(get_env("DOOR_BURST_INTERVAL_S"), 20, name="DOOR_BURST_INTERVAL_S")
    burst_duration = parse_seconds(get_env("DOOR_BURST_DURATION_S"), 60, name="DOOR_BURST_DURATION_S")
    if not ha_url or not ha_token:
        log.warning("HA_URL/HA_TOKEN not set; door contact sensor disabled, camera-only mode")
    auto_cal_after = parse_int(get_env("AUTO_CALIBRATE_AFTER"), 3, name="AUTO_CALIBRATE_AFTER")
    auto_cal_cooldown = parse_seconds(get_env("AUTO_CALIBRATE_COOLDOWN_S"), 600, name="AUTO_CALIBRATE_COOLDOWN_S")
    notify_after_s = parse_seconds(get_env("NOTIFY_AFTER_S"), 600, name="NOTIFY_AFTER_S")
    if not ha_url or not ha_token:
        log.warning("HA_URL/HA_TOKEN not set; unavailable notification disabled")
    fusion = DoorFusion(burst_interval_s=burst_interval, burst_duration_s=burst_duration, poll_s=poll)

    # paho 2.x requires CallbackAPIVersion; its bundled stubs don't re-export it
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,  # pyright: ignore[reportPrivateImportUsage]
        client_id=client_id,
    )
    client.will_set(AVAIL_TOPIC, payload="offline", qos=1, retain=True)
    if user:
        client.username_pw_set(user, password or "")
    sm = LockStateMachine()
    restored = load_state(state_file(archive_dir))
    if restored:
        sm.restore(restored)
        log.info("restored confirmed state %s from %s", restored, state_file(archive_dir))
    calibration = load_calibration(calibration_file(archive_dir), roi)
    auto_calibrator = AutoCalibrator(after_unknowns=auto_cal_after, cooldown_s=auto_cal_cooldown)
    check_lock = threading.Lock()

    def on_connect(_c, _u, _f, reason, _p):
        if reason != 0:
            log.error(
                "MQTT connection refused (reason %s); check broker/credentials", reason
            )
            return
        log.info("Connected to MQTT broker (rc: Success)")
        for topic, payload in discovery_configs(prefix):
            _c.publish(topic, payload, qos=1, retain=True)
        _c.subscribe(CHECK_TOPIC, qos=1)
        _c.subscribe(CALIBRATE_TOPIC, qos=1)
        _c.subscribe(COMMAND_TOPIC, qos=1)
        _c.publish(AVAIL_TOPIC, "online", qos=1, retain=True)
        log.info("[+] Published HA discovery: lock, camera, buttons, diagnostics")
        log.info("[+] Subscribed to on-demand check + calibrate + lock command topics")
        log.info("Home Assistant MQTT discovery published.")

    def on_disconnect(_c, _u, _flags, reason, _p):
        # paho reconnects on its own (loop_forever); log the blip so docker
        # logs show connectivity gaps instead of silence.
        log.warning("mqtt disconnected (%s); reconnecting", reason)

    def on_message(_c, _u, msg):
        payload = msg.payload.strip()
        if msg.topic == CALIBRATE_TOPIC and payload == b"CALIBRATE":
            log.info("calibration requested")
            with check_lock:
                if run_calibration(
                    client,
                    snapshot_url,
                    roi,
                    calibration,
                    calibration_path=calibration_file(archive_dir),
                ):
                    # refresh with the new anchor so HA recovers at once
                    safe_check(
                        client, sm, snapshot_url, roi,
                        analyzer=calibration.detect, archive_dir=archive_dir,
                        state_path=state_file(archive_dir),
                    )
            return
        if msg.topic == CHECK_TOPIC and payload == b"CHECK":
            log.info("on-demand check requested")
        elif msg.topic == COMMAND_TOPIC:
            # observation-only: we cannot actuate the lock, but confirm the
            # command with a fresh reading so HA never waits for a stale state
            log.info(
                "lock command %r received; actuation unsupported, refreshing",
                payload,
            )
        else:
            return
        with check_lock:
            safe_check(
                client, sm, snapshot_url, roi,
                analyzer=calibration.detect, archive_dir=archive_dir,
                state_path=state_file(archive_dir),
            )

    def on_log(_c, _u, level, buf):
        if level >= logging.WARNING:  # paho passes logging-level ints
            log.warning("mqtt: %s", buf)

    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect
    client.on_log = on_log

    _log_banner(
        "FRONT DOOR LOCK SENSOR - HOME ASSISTANT BRIDGE",
        [
            ("MQTT Broker", f"{broker}:{port}"),
            ("MQTT Client ID", client_id),
            ("Camera Webhook", mask_url(snapshot_url)),
            ("Discovery Prefix", prefix),
            ("Lock ROI", ",".join(str(v) for v in roi)),
            ("Housing Origin", f"{calibration.housing_origin[0]},{calibration.housing_origin[1]}"),
            ("Restored State", restored or "none"),
            ("Auto-Calibrate", f"after {auto_cal_after} unknowns, {auto_cal_cooldown}s cooldown"),
            ("Notify After", f"{notify_after_s}s" if ha_url and ha_token else "disabled"),
            ("Poll Interval", f"{poll}s"),
            ("Door Sensor", door_entity if ha_url and ha_token else "disabled (no HA_URL/HA_TOKEN)"),
            ("Archive", archive_dir or "off"),
            ("Log Level", logging.getLevelName(level)),
        ],
    )
    user_hint = f" (user: {user})" if user else ""
    log.info(
        "Connecting to MQTT broker at %s:%s as '%s'%s...",
        broker,
        port,
        client_id,
        user_hint,
    )
    connect_with_retry(client, broker, port)
    client.loop_start()

    log.info("Starting lock state polling loop...")
    log.info("   Door Sensor: %s", door_entity if ha_url and ha_token else "disabled (camera-only)")
    log.info("   Poll Interval: %ss", poll)
    log.info("   Press Ctrl+C to stop.")
    consecutive_unknowns = 0
    last_valid_ts = time.monotonic()
    notified = False
    while True:
        door_state = get_door_state(ha_url, ha_token, door_entity) if ha_url and ha_token else None
        force_unlock, camera_due = fusion.process(door_state)
        if force_unlock:
            with check_lock:
                if sm.confirmed != "unlocked":
                    sm.commit("unlocked")
                    _publish_state(client, "unlocked", state_path=state_file(archive_dir))
                    log.info("door open -> unlocked (contact sensor outranks camera)")
        if camera_due:
            with check_lock:
                result = safe_check(
                    client, sm, snapshot_url, roi,
                    analyzer=calibration.detect, archive_dir=archive_dir,
                    state_path=state_file(archive_dir),
                )
                if result == "unknown" and auto_calibrator.should_attempt(
                    time.monotonic(), consecutive_unknowns + 1
                ):
                    auto_calibrator.record_attempt(time.monotonic())
                    log.info("auto-calibrating after %d unknowns", consecutive_unknowns + 1)
                    if run_calibration(
                        client, snapshot_url, roi, calibration,
                        calibration_path=calibration_file(archive_dir),
                    ):
                        result = safe_check(
                            client, sm, snapshot_url, roi,
                            analyzer=calibration.detect, archive_dir=archive_dir,
                            state_path=state_file(archive_dir),
                        )
                if result == "unknown":
                    consecutive_unknowns += 1
                    if (
                        not notified
                        and ha_url and ha_token
                        and time.monotonic() - last_valid_ts >= notify_after_s
                        and notify_unavailable(ha_url, ha_token)
                    ):
                        notified = True
                else:
                    consecutive_unknowns = 0
                    last_valid_ts = time.monotonic()
                    if notified and ha_url and ha_token:
                        notified = False
                        dismiss_notification(ha_url, ha_token)
        time.sleep(door_poll)


if __name__ == "__main__":
    main()
