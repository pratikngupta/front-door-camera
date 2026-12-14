# Template-matching detector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the luminance-threshold detector with dual-template normalized-cross-correlation matching so readings are lighting-invariant and the night frame reads correctly.

**Architecture:** Two committed grayscale sticker patches (horizontal, vertical) are scored against every snapshot with `cv2.matchTemplate(TM_CCOEFF_NORMED)`; the winner's orientation is the reading, best score < 0.5 means `unknown`. State machine, MQTT discovery, lock entity, diagnostics and preview stay; pixel-count sensors become a match-score sensor.

**Tech Stack:** Python 3, OpenCV (`opencv-python-headless` via existing requirements), paho-mqtt (untouched), pytest.

**Spec:** `docs/superpowers/specs/2026-12-14-template-matching-design.md`

## Global Constraints

- No new dependencies; OpenCV and numpy only.
- Templates are committed PNGs under `image/templates/`; no runtime extraction.
- Tests stay hermetic: no network, no live camera.
- `analyze()` returns a dict; `main.run_check` is the only caller besides tests.
- Work on branch `template-matching`.

## Review Focus

- Sticker occluded or unseen (blank/night IR edge): must read `unknown`, never a confident flip. Pinned by `test_blank_roi_reads_unknown`.
- Exposure change (headlights, IR switch, brightness drift): reading must not move. Pinned by `test_brightness_invariance`.
- Camera bumped or zoomed: template no longer matches → `unknown` (safe, visible in preview); README must say re-calibrate ROI / re-extract templates. Pinned by `test_blank_roi_reads_unknown` plus README line.
- Removed *Sticker Pixels* / *Housing Pixels* entities must disappear from HA, not linger. Pinned by `test_discovery_configs_tombstone_removed_pixel_sensors`.
- Fresh clone without templates: startup must fail loudly with a clear message, not a crash deep in the poll loop. Pinned by `test_missing_templates_raise_clear_error`.

---

### Task 1: Template assets + extraction script

**Files:**
- Create: `extract_templates.py`
- Create: `image/templates/sticker-horizontal.png`, `image/templates/sticker-vertical.png`

**Interfaces:**
- Produces: PNG paths `image/templates/sticker-horizontal.png` and `image/templates/sticker-vertical.png` (grayscale, ~29×12 and ~13×22 px), consumed by Task 2's detector.

- [ ] **Step 1: Write `extract_templates.py`**

Standalone script, repo root. For each of `("image/unlocked-annoted.jpeg", "sticker-horizontal")` and `("image/close-annoted.jpeg", "sticker-vertical")`: crop ROI `(620, 520, 460, 330)`, grayscale; find the housing with the existing dark-blob filters (gray < 30, MORPH_OPEN 3×3, area ≥ 800, aspect 0.5–3.5, fill ≥ 0.7, largest wins); inside the housing box shrunk 3 px, threshold > 65, largest 8-connected component, pad 2 px, `cv2.imwrite` the patch to `image/templates/<name>.png`. Print each patch shape.

- [ ] **Step 2: Run it and verify shapes**

Run: `uv run python extract_templates.py`
Expected: prints `(12, 29)`-ish for horizontal and `(22, 13)`-ish for vertical; both PNGs exist under `image/templates/`.

- [ ] **Step 3: Commit**

```bash
git add extract_templates.py image/templates
git commit -m "feat: sticker templates + extraction script"
```

### Task 2: NCC detector core (TDD)

**Files:**
- Modify: `detector.py`
- Test: `tests/test_detector.py`

**Interfaces:**
- Consumes: template PNGs from Task 1.
- Produces: `analyze(img: np.ndarray, roi: tuple[int,int,int,int]) -> dict` with keys `reading` (`"locked"|"unlocked"|"unknown"`), `orientation` (`"horizontal"|"vertical"|"none"`), `score`, `score_h`, `score_v` (floats 0–1), `match_box` (`x, y, w, h` in ROI coords or `None`), `inference_ms`, `annotated` (BGR np.ndarray crop). Constant `MATCH_MIN = 0.5`. `classify_lock` and the old blob helpers are removed.

- [ ] **Step 1: Rewrite `tests/test_detector.py` to the new contract (RED)**

Replace the orientation/threshold tests with contract tests using the existing `read_sample` helper:

```python
def test_day_frames():
    assert analyze(read_sample("image/unlocked-annoted.jpeg"))["reading"] == "unlocked"
    locked = analyze(read_sample("image/close-annoted.jpeg"))
    assert locked["reading"] == "locked" and locked["orientation"] == "vertical"

def test_dusk_unlocked_frame():
    assert analyze(read_sample("image/dusk-unlocked.jpg"))["reading"] == "unlocked"

def test_night_frame_reads_unlocked():
    # the blob heuristic misread this as locked; the door was unlocked
    res = analyze(read_sample("image/night-frame.jpg"))
    assert res["reading"] == "unlocked" and res["orientation"] == "horizontal"

def test_brightness_invariance():
    img = read_sample("image/dusk-unlocked.jpg")
    for f in (2.0, 0.5):
        shifted = np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)
        assert analyze(shifted)["reading"] == "unlocked"

def test_blank_roi_reads_unknown():
    res = analyze(np.zeros((330, 460, 3), np.uint8), DEFAULT_ROI)
    assert res["reading"] == "unknown" and res["match_box"] is None

def test_missing_templates_raise_clear_error(monkeypatch, tmp_path):
    import detector
    monkeypatch.setattr(detector, "_TEMPLATE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="templates"):
        analyze(np.zeros((330, 460, 3), np.uint8), DEFAULT_ROI)
```

Keep any still-valid synthetic tests; delete tests that pin removed keys (`housing_px`, `sticker_px`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_detector.py -q`
Expected: FAIL (old `analyze` returns old keys / wrong night reading).

- [ ] **Step 3: Implement NCC `analyze` in `detector.py`**

Module level: `_TEMPLATE_DIR = Path(__file__).resolve().parent / "image" / "templates"`; `_load_templates()` reads both PNGs with `cv2.IMREAD_GRAYSCALE`, raises `FileNotFoundError("sticker templates missing; run extract_templates.py")` when either is `None`. `analyze(img, roi)`: crop ROI, grayscale, `matchTemplate(..., cv2.TM_CCOEFF_NORMED)` per template, `minMaxLoc` each for best score + location; `score = max`; `reading = "unknown"` if `score < MATCH_MIN` else `"locked"` if vertical won else `"unlocked"`; `orientation` = winner's (`"none"` on unknown); `match_box` = winner location in ROI coords; build `annotated` = crop copy with green rect at `match_box` and text `f"{reading} h={score_h:.2f} v={score_v:.2f}"`. Remove `classify_lock`, `_read_sticker`, and the dark/bright threshold constants.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_detector.py -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add detector.py tests/test_detector.py
git commit -m "feat: NCC dual-template detection replaces blob heuristic"
```

### Task 3: Diagnostics + preview follow the new contract

**Files:**
- Modify: `main.py`
- Test: `tests/test_main.py`

**Interfaces:**
- Consumes: Task 2's `analyze` dict.
- Produces: `SCORE_TOPIC = "front_door/lock/diag/score"`; `run_check` publishes orientation, score (`f"{score:.2f}"`), inference_ms, image as today; discovery publishes a *Match Score* sensor and tombstones (`""`) the old `front_door_lock_sticker_px` / `front_door_lock_housing_px` sensor configs.

- [ ] **Step 1: Update `tests/test_main.py` (RED)**

Point `fake_analyzer` at the new contract (`score=0.8`, `score_h`, `score_v`, `match_box=(0,0,10,10)`, no `sticker_px`/`housing_px`); assert `(SCORE_TOPIC, "0.80")` in `c.published` and the old `STICKER_PX_TOPIC`/`HOUSING_PX_TOPIC` no longer imported/published; extend the discovery test: `homeassistant/sensor/front_door_lock_sticker_px/config` and `..._housing_px/config` are `""`, and `homeassistant/sensor/front_door_lock_match_score/config` parses with `state_topic == "front_door/lock/diag/score"`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_main.py -q`
Expected: FAIL (ImportError on `SCORE_TOPIC` / wrong topics).

- [ ] **Step 3: Implement in `main.py`**

Replace `STICKER_PX_TOPIC`/`HOUSING_PX_TOPIC` constants with `SCORE_TOPIC`; publish `diag["score"]` formatted `:.2f`; in `discovery_configs` add the match-score sensor entry (unique_id `front_door_lock_match_score`, name "Match Score", state_class measurement, same availability/device blocks) and tombstone the two old pixel-sensor topics with `""`.

- [ ] **Step 4: Run the full suite**

Run: `uv run pytest -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add main.py tests/test_main.py
git commit -m "feat: match-score diagnostic sensor; tombstone pixel sensors"
```

### Task 4: Docs, live smoke, push

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update README**

Replace the pixel-sensor list with *Match Score* + *Orientation* + *Inference Time*; add: templates live in `image/templates/`, regenerate with `uv run python extract_templates.py` if the tape changes; if the camera moves, re-calibrate `LOCK_ROI` (and re-extract templates if the sticker's apparent size changed).

- [ ] **Step 2: Live smoke**

Run a 20 s instance (`MQTT_CLIENT_ID=front-door-smoke POLL_SECONDS=10`), then query the HA API for `front_door_lock` entities (match score present, old pixel sensors gone) and dump `front_door/lock/image` to a file; open it to confirm the green box lands on the lock.

- [ ] **Step 3: Commit + push branch**

```bash
git add README.md
git commit -m "docs: template-matching detector notes"
git push -u origin template-matching
```