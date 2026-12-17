"""Home Assistant door contact sensor integration.

Reads a single door contact sensor over HA's REST API and fuses its state into
the camera's lock detection. The HA token is never logged.
"""

import logging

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
    except ValueError:
        log.warning("door sensor read for %s returned a non-JSON body", entity_id)
        return None
    if state == "on":
        return "open"
    if state == "off":
        return "closed"
    return None
