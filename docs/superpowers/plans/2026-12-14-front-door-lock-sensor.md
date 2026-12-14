# Front Door Lock Sensor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Poll the front-door camera snapshot, classify locked/unlocked from the white sticker orientation, and publish it to Home Assistant as an MQTT-discovered binary sensor.

**Architecture:** One thin Python service: fetch snapshot → OpenCV detection in a fixed ROI → debounce state machine → MQTT (retained state + availability + discovery config). Pure functions for detection and state; all I/O isolated in `main.py`.

**Tech Stack:** Python 3.12, opencv-python-headless, paho-mqtt, requests, pytest; docker compose on the user's Linux server.

**Spec:** `docs/superpowers/specs/2026-12-14-front-door-lock-sensor-design.md`

## Global Constraints

- Mapping (confirmed against live door): sticker **horizontal = locked**, **vertical = unlocked**.
- Fail safe: unreadable sticker ⇒ `unknown` ⇒ sensor **unavailable**, never a guessed state.
- State flips only after `confirmations=2` consecutive agreeing readings; first valid reading publishes immediately.
- Python; deps only: `opencv-python-headless`, `paho-mqtt`, `requests` (+ `pytest` dev).
- `.env` values may carry inline `# comments` (compose env_file style) — config helper must strip them.
- `.env` must never be committed; `.env.example` without secrets must be.
- Topics: state `front_door/lock/state` (retained, payloads `locked`/`unlocked`), availability `front_door/lock/availability` (`online`/`offline`, MQTT last-will = `offline`), discovery `{MQTT_DISCOVERY_PREFIX}/binary_sensor/front_door_lock/config` (retained).

## Review Focus

- Occluded / blown-out / camera-moved snapshot with no readable sticker → `unknown`, sensor unavailable (detector test with synthetic blank frame).
- `.env` inline comments leaking into MQTT credentials → `get_env` strips them (config test).
- Service or broker dies → last-will + retained availability makes HA show *unavailable* (verified live in Task 7).
- Detection flapping → 2-reading debounce (state tests).
- Camera URL timeout / HTTP error → loop survives, availability offline (Task 7 manual check).

---

### Task 1: Repo scaffolding

**Files:**
- Create: `.gitignore`, `.env.example`, `requirements.txt`
- Create: `docs/` (already exists)

**Interfaces:**
- Produces: uv-managed venv at `.venv/` with `cv2`, `paho.mqtt.client`, `requests`, `pytest` importable; git repo with initial commit of everything except `.env`/`.venv`.

- [ ] **Step 1:** `git init`; write `.gitignore` with `.env`, `.venv/`, `__pycache__/`, `.DS_Store`, `*.pyc`.
- [ ] **Step 2:** Write `.env.example` = current `.env` with all secret values replaced by `changeme` (keep keys and comments).
- [ ] **Step 3:** Write `requirements.txt`:
  ```text
  opencv-python-headless
  paho-mqtt
  requests
  ```
  and `requirements-dev.txt` adding `pytest`.
  (User directive: use `uv`, not `python -m venv`/pip, for the env.)
- [ ] **Step 4:** `uv venv .venv && uv pip install -r requirements.txt -r requirements-dev.txt` (uv auto-detects `.venv` in cwd).
- [ ] **Step 5:** Verify: `uv run python -c "import cv2, paho.mqtt.client, requests; print('ok')"` → prints `ok`.
- [ ] **Step 6:** Commit: `git add .gitignore .env.example requirements.txt requirements-dev.txt docs && git commit -m "scaffold front-door-lock sensor repo"`.

### Task 2: Config helper (env with inline comments)

**Files:**
- Create: `config.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `get_env(name: str, default: str | None = None) -> str | None` — reads `os.environ`, strips anything from the first ` #` onward and surrounding whitespace, returns `default` when unset/empty.

- [ ] **Step 1:** Write failing test `tests/test_config.py`:
  ```python
  def test_strips_inline_comment(monkeypatch):
      monkeypatch.setenv("X", "value  # trailing comment")
      assert get_env("X") == "value"

  def test_default_when_unset(monkeypatch):
      monkeypatch.delenv("X", raising=False)
      assert get_env("X", "d") == "d"
  ```
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_config.py -v` → FAIL (import error).
- [ ] **Step 3:** Implement `get_env` in `config.py` (split on `"#"`, take part 0, strip; empty ⇒ default).
- [ ] **Step 4:** Run tests → PASS.
- [ ] **Step 5:** Commit `config.py` + test.

### Task 3: Detector

**Files:**
- Create: `detector.py`, `tests/test_detector.py`

**Interfaces:**
- Consumes: sample stills in `image/` (locked = `close-annoted.jpeg`; unlocked = `unlocked-annoted.jpeg`, `unlocked.jpeg`).
- Produces: `DEFAULT_ROI = (620, 520, 460, 330)` (x, y, w, h @1920×1080); `classify_lock(img, roi=None) -> str` returning `"locked" | "unlocked" | "unknown"`.

- [ ] **Step 1:** Write failing tests `tests/test_detector.py`:
  ```python
  def test_locked_sample(): assert classify_lock(cv2.imread("image/close-annoted.jpeg")) == "locked"
  def test_unlocked_samples(): assert all(classify_lock(cv2.imread(p)) == "unlocked" for p in ("image/unlocked-annoted.jpeg", "image/unlocked.jpeg"))
  def test_occluded_is_unknown(): assert classify_lock(np.full((330, 460, 3), 255, np.uint8)) == "unknown"
  ```
- [ ] **Step 2:** Run → FAIL (no `detector`).
- [ ] **Step 3:** Implement `classify_lock` in `detector.py`:
  1. Crop `roi` (default `DEFAULT_ROI`), grayscale.
  2. Dark mask `gray < 70`; morphological open; contours; keep candidates with area ≥ 800, bbox aspect w/h in 0.5–3.5, fill ratio (area/bbox area) ≥ 0.7 ⇒ housing blob (rejects the thin door-gap seam by aspect, the knob by fill ratio); pick largest.
  3. Within housing bbox (shrink 3 px), bright mask `gray > 140` ⇒ sticker; area < 30 ⇒ `unknown`.
  4. `cv2.minAreaRect` on sticker points; w,h of rect; `w > 1.4*h` ⇒ horizontal; `h > 1.4*w` ⇒ vertical; else `unknown`.
  5. horizontal ⇒ `"locked"`, vertical ⇒ `"unlocked"` (module constant `LOCKED_WHEN = "horizontal"`).
  If any stage finds nothing ⇒ `unknown`. Expect threshold tuning while running the sample tests; values above are the starting point.
- [ ] **Step 4:** Run tests → PASS (tune constants in `detector.py` until all three pass).
- [ ] **Step 5:** Commit `detector.py` + test.

### Task 4: Debounce state machine

**Files:**
- Create: `state.py`, `tests/test_state.py`

**Interfaces:**
- Produces: `LockStateMachine(confirmations: int = 2)` with `feed(reading: str) -> str | None` — returns the state to publish (`"locked"`/`"unlocked"`) on the first valid reading or on a newly confirmed change; `None` otherwise. `"unknown"` never publishes and resets the pending streak.

- [ ] **Step 1:** Write failing tests: first valid reading publishes; a single divergent reading between agreeing ones does not flip; two agreeing divergent readings flip; `unknown` resets streak; `unknown` never returns a state.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement `state.py` (current confirmed state, pending streak of identical readings).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit.

### Task 5: Service wiring (fetch + MQTT + loop)

**Files:**
- Create: `main.py`

**Interfaces:**
- Consumes: `get_env` (Task 2), `classify_lock` (Task 3), `LockStateMachine` (Task 4); env keys from `.env`: `MQTT_BROKER`, `MQTT_PORT`, `MQTT_USER`, `MQTT_PASSWORD`, `MQTT_DISCOVERY_PREFIX`, `SCRYPTED_WEBHOOK_URL`, optional `POLL_SECONDS` (default 60), optional `LOCK_ROI` (`x,y,w,h` int tuple).
- Produces: runnable `python main.py`; `fetch_snapshot(url: str) -> np.ndarray | None` (requests timeout 10 s, `cv2.imdecode`; `None` on any error); discovery payload with `name: "Front Door Locked"`, `unique_id: "front_door_lock"`, `state_topic`, `payload_on: "locked"`, `payload_off: "unlocked"`, availability list (online/offline), `icon: "mdi:lock"`; client `will_set` on availability topic = `offline` (retained); publishes `online` (retained) on connect.

- [ ] **Step 1:** Implement `main.py`: connect MQTT (username/password if set, clean session), publish retained discovery config, `will_set` offline, loop: fetch → classify → `feed` → on non-None publish retained state; reading `unknown` or fetch failure ⇒ publish availability `offline` (retained), else `online`; log every reading; sleep `POLL_SECONDS`.
- [ ] **Step 2:** Smoke check (no broker required): `.venv/bin/python -c "import main; print(main.fetch_snapshot(open('.env').read() and __import__('config').get_env('SCRYPTED_WEBHOOK_URL')) is not None)"` → `True`. (If awkward, run a 15 s `POLL_SECONDS=15` loop against the real broker and watch logs.)
- [ ] **Step 3:** Commit.

### Task 6: Docker packaging

**Files:**
- Create: `Dockerfile`, `docker-compose.yml`, `README.md`

**Interfaces:**
- Consumes: all previous tasks; `.env` via compose `env_file`.
- Produces: `docker compose up -d --build` on the Linux server runs the sensor; README documents compose run, HA discovery appearance, `POLL_SECONDS`/`LOCK_ROI` overrides.

- [ ] **Step 1:** `Dockerfile`: `FROM python:3.12-slim`; copy `requirements.txt`, `pip install --no-cache-dir`; copy `*.py`; `CMD ["python", "main.py"]`; run as non-root user.
- [ ] **Step 2:** `docker-compose.yml`:
  ```yaml
  services:
    front-door-lock:
      build: .
      env_file: .env
      restart: unless-stopped
  ```
- [ ] **Step 3:** `README.md` (run on server, HA setup note: sensor appears automatically via MQTT discovery; state = on when locked).
- [ ] **Step 4:** Verify `docker compose config` parses (if docker available locally); else verify YAML with `.venv/bin/python -c "import yaml,sys; yaml.safe_load(open('docker-compose.yml'))"` after `pip install pyyaml`.
- [ ] **Step 5:** Commit.

### Task 7: Live end-to-end verification

**Files:** none (verification only)

- [ ] **Step 1:** Run the service locally (`.venv/bin/python main.py`, `POLL_SECONDS=15`) on this machine against the real broker/camera; confirm logs show `unlocked` readings (door currently unlocked) and availability `online`.
- [ ] **Step 2:** Confirm HA sees it: `curl -s -H "Authorization: Bearer $HA_TOKEN" $HA_URL/api/states/binary_sensor.front_door_locked` → state `off` (= unlocked) once discovery registers (may take a minute).
- [ ] **Step 3:** Kill the service; confirm HA shows the entity *unavailable* (last-will/retained availability).
- [ ] **Step 4:** Commit README tweaks if any; report results.