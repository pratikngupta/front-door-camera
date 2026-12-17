# Door Contact Sensor Fusion — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use the Home Assistant front-door contact sensor to constrain and trigger the camera's lock detection: door open ⇒ unlocked, door just closed ⇒ burst camera checks.

**Architecture:** A new focused module `door_sensor.py` holds two testable units — `get_door_state()` (HA REST read of one entity) and `DoorFusion` (pure door-state→action logic with injected time). `main.py`'s existing poll loop is restructured to read the door on a fast cadence and act on `DoorFusion`'s decisions; the camera/state-machine path is unchanged.

**Tech Stack:** Python 3.13, `requests` (HA REST), `paho-mqtt` (existing), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-17-door-contact-sensor-fusion-design.md`

## Global Constraints

- Read **only** the one door entity; never scrape all of `/api/states`.
- `HA_URL`/`HA_TOKEN` come from `.env` (already present); **never log `HA_TOKEN`**.
- `LockStateMachine` + `run_check`'s confirmation burst remain the source of truth for committing camera state; fusion feeds them.
- Door contact-sensor mapping: HA state `on` ⇒ `"open"`, `off` ⇒ `"closed"`, anything else ⇒ `None`.
- HA unreachable / entity missing / unconfigured ⇒ `None` ⇒ camera-only fallback (today's behavior).
- Defaults (env-overridable): `DOOR_SENSOR_ENTITY=binary_sensor.hallway_front_door_door`, `DOOR_POLL_SECONDS=5`, `DOOR_BURST_INTERVAL_S=20`, `DOOR_BURST_DURATION_S=60`.
- Keep all existing tests green (currently 63) as the guardrail; `ruff check .` clean.

## Review Focus

These input classes the spec implies but no single task's unit test fully exercises; each is pinned to the owning task below:

- **HA returns a non-door state** (`unavailable`/`unknown`/missing JSON `state`) — must read as `None` (no door info), not crash or guess. → Task 1 test.
- **HA token must not leak** into logs on any failure path (HTTP error, exception). → Task 1 test (caplog).
- **HA flaps during an open door** (open → `None` → closed): the open→closed transition must still open the burst window across the outage. → Task 2 test.
- **Burst window expiry**: after `DOOR_BURST_DURATION_S`, camera cadence must revert from `DOOR_BURST_INTERVAL_S` to `POLL_SECONDS`. → Task 2 test.
- **Door open must skip the camera** (sensor is authoritative) and must not republish `unlocked` every tick while it stays open. → Task 2 test (skip) + Task 4 wiring (no republish).

## File Structure

- **Create `door_sensor.py`** — `get_door_state()` (HA REST read) + `DoorFusion` (door→action logic). One responsibility: integrate the HA door contact sensor into lock detection.
- **Modify `main.py`** — `parse_seconds()` helper (+ `parse_poll_seconds` delegates to it); read door config; restructure the poll loop; banner + HA-disabled warning.
- **Create `tests/test_door_sensor.py`** — unit tests for `get_door_state` and `DoorFusion`.
- **Modify `tests/test_main.py`** — tests for `parse_seconds`.
- **Modify `.env.example`, `README.md`** — document the new env vars and behavior.
- `docker-compose.yml` needs no change (`env_file: .env` already passes everything).

---

### Task 1: HA door-sensor reader

**Files:**
- Create: `door_sensor.py`
- Test: `tests/test_door_sensor.py`

**Interfaces:**
- Produces: `get_door_state(ha_url: str, token: str, entity_id: str, *, timeout: int = 10) -> str | None` — returns `"open"`, `"closed"`, or `None`. Uses `requests.get(f"{ha_url}/api/states/{entity_id}", headers={"Authorization": f"Bearer {token}"}, timeout=timeout)`.

- [ ] **Step 1: Write the failing tests** in `tests/test_door_sensor.py` (monkeypatch `requests.get`; a fake response exposes `.status_code` and `.json()`):

```python
import logging
import requests
import pytest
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
```

- [ ] **Step 2: Run to verify RED.** `pytest tests/test_door_sensor.py -q` → FAIL (`ModuleNotFoundError: door_sensor`).

- [ ] **Step 3: Implement `get_door_state` in `door_sensor.py`.** Module logger `log = logging.getLogger("front_door_lock")` (same name as `main.py`). Build the URL as `ha_url.rstrip("/") + "/api/states/" + entity_id` so a trailing slash in `HA_URL` can't double it. Guard missing `ha_url`/`token`/`entity_id` → `None`. On non-200 or any exception, `log.warning` with the status/exception only (never the token) and return `None`. Map `on`→`"open"`, `off`→`"closed"`, else `None`.

- [ ] **Step 4: Run to verify GREEN.** `pytest tests/test_door_sensor.py -q` → PASS.

- [ ] **Step 5: Commit.** `git add door_sensor.py tests/test_door_sensor.py && git commit -m "feat: HA door contact sensor reader (open/closed/None)"`

---

### Task 2: Door fusion logic

**Files:**
- Modify: `door_sensor.py`
- Test: `tests/test_door_sensor.py`

**Interfaces:**
- Consumes: nothing from Task 1 (pure logic).
- Produces: `DoorFusion(*, burst_interval_s: float, burst_duration_s: float, poll_s: float, now=time.monotonic)` with method `process(door_state: str | None) -> tuple[bool, bool]` returning `(force_unlock, camera_due)`.

**Behavior `process` must implement:**
- `force_unlock = (door_state == "open")`.
- On a real `open`/`closed` reading only: if previous door was `"open"` and current is `"closed"`, set `_burst_until = now + burst_duration_s`; then update `_last_door`. **Do not update `_last_door` on `None`** (preserve the last known state across an HA outage so the transition is still caught).
- `camera_due`: `False` when `door_state == "open"` (sensor authoritative). Otherwise due if `_last_camera is None`, else `now - _last_camera >= interval` where `interval = burst_interval_s` while `now < _burst_until`, else `poll_s`. When due, set `_last_camera = now`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_door_sensor.py`; use a mutable clock):

```python
from door_sensor import DoorFusion

def _fusion(t, **kw):
    return DoorFusion(burst_interval_s=20, burst_duration_s=60, poll_s=60,
                      now=lambda: t["now"], **kw)

def test_open_forces_unlock_and_skips_camera():
    t = {"now": 0.0}; f = _fusion(t)
    assert f.process("open") == (True, False)

def test_first_closed_check_runs_immediately():
    t = {"now": 0.0}; f = _fusion(t)
    assert f.process("closed") == (False, True)

def test_open_to_close_opens_burst_then_settles():
    t = {"now": 0.0}; f = _fusion(t)
    f.process("open")                      # t=0 door open
    t["now"] = 5;  assert f.process("closed") == (False, True)   # just closed -> check now
    t["now"] = 10; assert f.process("closed") == (False, False)  # within 20s burst interval
    t["now"] = 25; assert f.process("closed") == (False, True)   # 20s after close -> due
    t["now"] = 70; assert f.process("closed") == (False, False)  # past 60s window -> poll cadence (70-25=45 < 60)
    t["now"] = 90; assert f.process("closed") == (False, True)   # 90-25=65 >= 60 -> due

def test_transition_survives_ha_outage():
    t = {"now": 0.0}; f = _fusion(t)
    f.process("open")            # door open
    t["now"] = 5;  f.process(None)   # HA down; last known stays "open"
    t["now"] = 10; assert f.process("closed") == (False, True)   # open->closed still detected

def test_ha_down_uses_poll_cadence():
    t = {"now": 0.0}; f = _fusion(t)
    assert f.process("closed") == (False, True)   # first check
    t["now"] = 30; assert f.process(None) == (False, False)   # 30-0 < 60 poll
    t["now"] = 61; assert f.process(None) == (False, True)    # 61-0 >= 60
```

- [ ] **Step 2: Run to verify RED.** `pytest tests/test_door_sensor.py -q` → FAIL (`ImportError: DoorFusion`).

- [ ] **Step 3: Implement `DoorFusion`** in `door_sensor.py` per the behavior above. Store `_last_door=None`, `_burst_until=None`, `_last_camera=None`; call `self._now()` once per `process`.

- [ ] **Step 4: Run to verify GREEN.** `pytest tests/test_door_sensor.py -q` → PASS.

- [ ] **Step 5: Commit.** `git add door_sensor.py tests/test_door_sensor.py && git commit -m "feat: DoorFusion door->lock action logic (force-unlock, post-close burst)"`

---

### Task 3: Seconds config helper

**Files:**
- Modify: `main.py`
- Test: `tests/test_main.py`

**Interfaces:**
- Produces: `parse_seconds(raw: str | None, default: int, *, name: str = "value") -> int` — positive int with a 1s floor and fallback to `default`.
- `parse_poll_seconds(raw)` becomes `return parse_seconds(raw, 60, name="POLL_SECONDS")` (behavior identical; existing tests guard it).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_main.py`; add `parse_seconds` to the `from main import (...)` list):

```python
def test_parse_seconds_valid_and_default():
    assert parse_seconds("30", 60) == 30
    assert parse_seconds(None, 5) == 5

def test_parse_seconds_bad_or_zero_falls_back():
    assert parse_seconds("abc", 20) == 20
    assert parse_seconds("0", 20) == 1      # 1s floor
    assert parse_seconds("-5", 20) == 1
```

- [ ] **Step 2: Run to verify RED.** `pytest tests/test_main.py::test_parse_seconds_valid_and_default -q` → FAIL (ImportError).

- [ ] **Step 3: Implement `parse_seconds`** in `main.py` (mirroring `parse_poll_seconds`'s warn-and-fallback + 1s floor, but with the `default`/`name` parameters), and refactor `parse_poll_seconds` to delegate to it.

- [ ] **Step 4: Run to verify GREEN.** `pytest tests/test_main.py -q` → PASS (new + existing `parse_poll_seconds` tests).

- [ ] **Step 5: Commit.** `git add main.py tests/test_main.py && git commit -m "refactor: parse_seconds helper; parse_poll_seconds delegates"`

---
### Task 4: Wire the poll loop + docs

**Files:**
- Modify: `main.py`
- Modify: `.env.example`, `README.md`

**Interfaces:**
- Consumes: `get_door_state(ha_url, token, entity_id) -> str | None` (Task 1), `DoorFusion(...).process(door_state) -> (force_unlock, camera_due)` (Task 2), `parse_seconds(raw, default, name=...)` (Task 3).
- Produces: nothing for later tasks (this is the integration).

`main()` is not unit-tested (the loop runs forever), so this task's guardrail is: full suite green + ruff clean + a live checks below. The door RULES are already pinned by Tasks 1–2; this task only wires them.

- [ ] **Step 1: Add the import** at the top of `main.py`: `from door_sensor import DoorFusion, get_door_state`.

- [ ] **Step 2: Read the door config** in `main()`, next to the other `get_env` calls (after `client_id`):

```python
    ha_url = get_env("HA_URL")
    ha_token = get_env("HA_TOKEN")
    door_entity = get_env("DOOR_SENSOR_ENTITY") or "binary_sensor.hallway_front_door_door"
    door_poll = parse_seconds(get_env("DOOR_POLL_SECONDS"), 5, name="DOOR_POLL_SECONDS")
    burst_interval = parse_seconds(get_env("DOOR_BURST_INTERVAL_S"), 20, name="DOOR_BURST_INTERVAL_S")
    burst_duration = parse_seconds(get_env("DOOR_BURST_DURATION_S"), 60, name="DOOR_BURST_DURATION_S")
    if not ha_url or not ha_token:
        log.warning("HA_URL/HA_TOKEN not set; door contact sensor disabled, camera-only mode")
    fusion = DoorFusion(burst_interval_s=burst_interval, burst_duration_s=burst_duration, poll_s=poll)
```

- [ ] **Step 3: Add a banner row** to the `_log_banner(...)` list (after `("Poll Interval", ...)`):

```python
            ("Door Sensor", door_entity if ha_url and ha_token else "disabled (no HA_URL/HA_TOKEN)"),
```

- [ ] **Step 4: Replace the poll loop** (the `while True:` block at the end of `main()`) and the loop-start log. The force-unlock commit and the camera check both run under `check_lock` (they share `sm` with the MQTT `on_message` handler); `force_unlock` and `camera_due` are mutually exclusive (door open skips the camera):

```python
    log.info("Starting lock state polling loop...")
    log.info("   Door Sensor: %s", door_entity if ha_url and ha_token else "disabled (camera-only)")
    log.info("   Poll Interval: %ss", poll)
    log.info("   Press Ctrl+C to stop.")
    while True:
        door_state = get_door_state(ha_url, ha_token, door_entity) if ha_url and ha_token else None
        force_unlock, camera_due = fusion.process(door_state)
        if force_unlock:
            with check_lock:
                if sm.confirmed != "unlocked":
                    sm.commit("unlocked")
                    _publish_state(client, "unlocked")
                    log.info("door open -> unlocked (contact sensor outranks camera)")
        if camera_due:
            with check_lock:
                safe_check(client, sm, snapshot_url, roi, archive_dir=archive_dir)
        time.sleep(door_poll)
```

- [ ] **Step 5: Document the env vars** in `.env.example` (append a Home Assistant section):

```text
# Home Assistant REST API — door contact sensor fusion (optional).
# If HA_URL/HA_TOKEN are unset, the door sensor is disabled and the service
# runs camera-only (previous behavior).
HA_URL=
HA_TOKEN=
# Door contact sensor entity to read (device_class: door; on=open, off=closed)
#DOOR_SENSOR_ENTITY=binary_sensor.hallway_front_door_door
# Door sensor read cadence in seconds (faster than the camera poll)
#DOOR_POLL_SECONDS=5
# After the door closes, recheck the lock every this many seconds ...
#DOOR_BURST_INTERVAL_S=20
# ... for this long, to settle locked/unlocked
#DOOR_BURST_DURATION_S=60
```

- [ ] **Step 6: Document the behavior** in `README.md`: a short "Door contact sensor fusion" section — door open ⇒ unlocked (contact sensor outranks the camera), door open→closed ⇒ burst recheck (`DOOR_BURST_INTERVAL_S` for `DOOR_BURST_DURATION_S`), HA unreachable ⇒ camera-only. Note the polling limitation: a door event shorter than `DOOR_POLL_SECONDS` between reads can be missed.

- [ ] **Step 7: Verify the full guardrail.** Run: `.venv/bin/python -m pytest -q` → all pass (63 existing + new). Run: `uvx ruff check .` → clean.

- [ ] **Step 8: Live-check the HA read end-to-end** (proves `get_door_state` works against the real HA, not just mocks). Run a one-off using the `.env` values (token not printed):

```bash
HA_URL=$(grep -E '^HA_URL=' .env | cut -d= -f2- | tr -d '\r')
HA_TOKEN=$(grep -E '^HA_TOKEN=' .env | cut -d= -f2- | tr -d '\r')
HA_URL="$HA_URL" HA_TOKEN="$HA_TOKEN" .venv/bin/python -c "import os; from door_sensor import get_door_state; print('door state:', get_door_state(os.environ['HA_URL'], os.environ['HA_TOKEN'], 'binary_sensor.hallway_front_door_door'))"
```
The `HA_URL=... HA_TOKEN=...` prefix passes the two shell vars into the Python process as env (the token is never printed). Expected: prints `door state: closed` (or `open`), never `None` and never the token.

- [ ] **Step 9: Startup smoke test** (proves the `main()` wiring starts with the door sensor enabled). Run `main.py` briefly with the real HA + the test broker; confirm the banner shows the `Door Sensor` row enabled and the loop-start log shows the door sensor, with no crash:

```bash
MQTT_BROKER=10.0.0.228 SCRYPTED_WEBHOOK_URL="http://example.invalid/x" LOG_LEVEL=INFO \
  HA_URL="$HA_URL" HA_TOKEN="$HA_TOKEN" \
  .venv/bin/python main.py > /tmp/fdl_door.log 2>&1 & PID=$!; sleep 3; kill $PID 2>/dev/null
grep -E "Door Sensor|door contact sensor|Starting lock state" /tmp/fdl_door.log
```
Expected: the `Door Sensor` banner row and the loop-start door line appear; no traceback.

- [ ] **Step 10: Commit.** `git add main.py .env.example README.md && git commit -m "feat: wire door contact sensor fusion into the poll loop"`

---

## Done criteria

- All tests green (63 existing + new `test_door_sensor.py` + `parse_seconds` tests); `ruff check .` clean.
- Door open ⇒ `unlocked` (camera skipped); door open→closed ⇒ burst recheck; HA unreachable/unconfigured ⇒ camera-only.
- `HA_TOKEN` never appears in logs.
- `.env.example` and `README.md` document the new vars and behavior.
