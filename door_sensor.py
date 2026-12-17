"""Home Assistant door contact sensor integration.

Reads a single door contact sensor over HA's REST API and fuses its state into
the camera's lock detection. The HA token is never logged.
"""

import logging
import time

import requests

log = logging.getLogger("front_door_lock")


def get_door_state(ha_url, token, entity_id, *, timeout=10):
    """Read one HA door contact sensor.

    Returns ``"open"``, ``"closed"``, or ``None`` when HA is unreachable, the
    entity is missing/unconfigured, or the state is not a door reading. The
    token is passed only as a bearer header and never logged.
    """
    if not ha_url or not token or not entity_id:
        return None
    url = ha_url.rstrip("/") + "/api/states/" + entity_id
    try:
        resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout)
    except requests.RequestException as exc:
        log.warning("door sensor read failed for %s: %s", entity_id, exc)
        return None
    if resp.status_code != 200:
        log.warning("door sensor read for %s returned HTTP %s", entity_id, resp.status_code)
        return None
    try:
        state = resp.json().get("state")
    except (ValueError, AttributeError):
        log.warning("door sensor read for %s returned a non-JSON body", entity_id)
        return None
    if state == "on":
        return "open"
    if state == "off":
        return "closed"
    return None


class DoorFusion:
    """Fuse the door contact sensor into the camera's lock-check cadence.

    ``process(door_state)`` is called once per door-sensor poll and returns
    ``(force_unlock, camera_due)``:

    - ``force_unlock`` is True while the door is open; the contact sensor
      outranks the camera, so lock state commits as ``unlocked``.
    - ``camera_due`` says whether a camera check runs this tick. It is
      suppressed while the door is open, forced immediately after the door
      closes, then paced by ``burst_interval_s`` during the post-close window
      and by ``poll_s`` afterwards. An HA outage (``door_state is None``)
      neither forces nor suppresses a check; it falls back to poll cadence.
    """

    def __init__(
        self, *, burst_interval_s, burst_duration_s, poll_s, now=time.monotonic
    ):
        self._burst_interval_s = burst_interval_s
        self._burst_duration_s = burst_duration_s
        self._poll_s = poll_s
        self._now = now
        self._last_door = None
        self._burst_until = None
        self._last_camera = None

    def process(self, door_state):
        now = self._now()
        force_unlock = door_state == "open"

        # Track transitions on real readings only; keep the last known state
        # across an HA outage (None) so open->closed is still caught.
        just_closed = False
        if door_state in ("open", "closed"):
            if self._last_door == "open" and door_state == "closed":
                self._burst_until = now + self._burst_duration_s
                just_closed = True
            self._last_door = door_state

        if door_state == "open":
            return (force_unlock, False)

        if just_closed:
            self._last_camera = None  # recheck immediately after a close
        if self._last_camera is None:
            camera_due = True
        else:
            in_burst = self._burst_until is not None and now < self._burst_until
            interval = self._burst_interval_s if in_burst else self._poll_s
            camera_due = (now - self._last_camera) >= interval
        if camera_due:
            self._last_camera = now

        return (force_unlock, camera_due)
