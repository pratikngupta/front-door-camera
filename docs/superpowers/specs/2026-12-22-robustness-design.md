# Front Door Lock robustness — design

Date: 2026-12-22. Status: approved by user (implement after plan, no
further questions).

## Intent

The lock went `unavailable` after a camera unplug shifted the housing
68px down, outside the detector's search pad. The manual Calibrate
button and the widened pad (commit 75be56f) fixed that episode, but
recovery still depends on a human noticing, and a container restart
loses the confirmed state entirely. Make the service self-healing:
recover from camera shifts on its own, survive restarts, and tell the
user when it cannot recover.

## Goals

- Auto-calibrate after consecutive `unknown` camera polls.
- Persist the confirmed lock state across container restarts.
- HA persistent notification when no valid reading for 600s; dismiss
  on recovery.

## Non-goals (explicitly decided)

- No detection changes: no new templates, no CLAHE, no threshold or
  ROI changes. Matching works when the camera is still.
- No auto-calibrate while the door contact sensor says open (camera
  checks are suppressed then anyway).
- No lock actuation (observation-only, as today).
- No external watchdog automation; recovery lives in the service.

## Approaches considered

- A. Self-healing service (chosen): reuse `calibrate()` / `run_calibration()`
  on a streak trigger; persist state beside `calibration.json`; notify
  via HA REST using existing `HA_URL`/`HA_TOKEN`.
- B. Detection hardening first: rejected — bigger false-read risk.
- C. HA automation watchdog: rejected — duplicates logic; only the
  service can re-anchor.
- D. Hardware sensor: out of scope.

## Design

### Auto-calibrate (`main.py`)

- `AutoCalibrator` (pure, testable): configured with `after_unknowns`
  (default 3) and `cooldown_s` (default 600). `should_attempt(now,
  consecutive_unknowns)` is True when the streak reaches the threshold
  and the cooldown since the last attempt has elapsed. `record_attempt(now)`
  stamps the attempt.
- Poll loop: count consecutive `unknown` returns from `safe_check`
  when `camera_due` (reset on any valid reading). When the calibrator
  fires, call `run_calibration()` (existing function, same as the
  button) under `check_lock`; on success, `safe_check` again with
  `calibration.detect` so HA recovers at once.
- On-demand CHECK / COMMAND messages do not trigger auto-calibrate.

### State persistence (`main.py`)

- `<ARCHIVE_DIR>/state.json` (same bind mount as `calibration.json`),
  written best-effort on every `_publish_state()` call: `{"state": ...,
  "ts": ...}`. No archive dir → in-memory only.
- `load_state(path) -> "locked" | "unlocked" | None`: accepts only
  those two values; missing/corrupt → None.
- On startup, seed `LockStateMachine.confirmed` from the file so the
  existing `UNKNOWN_OFFLINE_AFTER` debounce holds a last-known state
  after a restart instead of going `unavailable` on the first unknown.

### Notification (`main.py`)

- Track `last_valid_ts` in the poll loop (initialised at startup).
  When a camera check returns `unknown` and `now - last_valid_ts >=
  NOTIFY_AFTER_S` (default 600) and not already notified, POST
  `persistent_notification/create` (message_id
  `front_door_lock_unavailable`) via `HA_URL`/`HA_TOKEN`, best-effort.
  On the next valid reading, POST `persistent_notification/dismiss`
  once and clear the flag.
- No `HA_URL`/`HA_TOKEN` → notification disabled (log once at startup).

### Files

- `main.py`: `AutoCalibrator`, `state_file`/`load_state`/`save_state`,
  `notify_unavailable`/`dismiss_notification`, loop wiring.
- `tests/test_main.py`: tests for the above.
- `README.md`: document auto-calibrate, state persistence, notification.

## Verification

- Unit tests for calibrator timing/cooldown, state round-trip and
  corrupt-file handling, notify/dismiss poster calls (mocked).
- Full pytest suite passes (86 baseline + new).
- Deploy: push, `git pull` on hp, rebuild only `front_door_lock`,
  confirm startup logs show restored state and no warnings, HA lock
  returns to a valid state.
