# Detector: dual-template matching (design)

Date: 2026-12-14 · Status: approved (approach picked in conversation) · Branch: `template-matching`

## Intent

The detector reads the white sticker's orientation with luminance-threshold
heuristics (dark housing blob, bright blob inside it). Every lighting change
needed constant re-tuning, and the night frame is misread as `locked` while
the door was unlocked. Replace the detection core with appearance-based
template matching: two committed grayscale patches (sticker horizontal,
sticker vertical), scored per frame with normalized cross-correlation
(`cv2.matchTemplate`, `TM_CCOEFF_NORMED`).

## Evidence (spike, 2026-12-14)

| frame | horiz | vert | NCC reading |
|---|---|---|---|
| day unlocked | **1.00** | 0.70 | unlocked ✓ |
| day locked | 0.59 | **1.00** | locked ✓ |
| dusk unlocked | **0.85** | 0.66 | unlocked ✓ |
| night frame | **0.79** | 0.66 | unlocked (heuristic said locked ✗) |
| dusk ×2.0 / ×0.5 brightness | **0.85** | 0.66 | unchanged — NCC is lighting-invariant |

## Goals

- Correct readings on day, dusk and night reference frames.
- No luminance thresholds to tune; invariance to exposure changes.
- Safe failure: occluded or moved sticker → best score < 0.5 → `unknown`
  (existing availability/unavailable path).
- Keep state machine, MQTT discovery, lock entity, diagnostics and preview.

## Non-goals

- No learned classifier (later, once misread frames accumulate).
- No auto frame archive, CI, or HA alerts in this change (separate batch).

## Approaches considered

- **A. Dual-template NCC (chosen):** lighting-invariant, deletes the
  dark-blob logic and with it the wall/window-pane bug class, a few ms per
  frame. Trade-off: sensitive to geometry (camera bump/zoom → `unknown`,
  visible in preview, needs ROI re-calibration) and templates must be
  re-extracted if the tape is replaced.
- **B. Adaptive thresholds (CLAHE etc.) on the heuristic:** rejected — the
  night misread shows the orientation step is the unreliable part.
- **C. CNN classifier:** premature without a labeled dataset.

## Design

- **Templates:** `image/templates/sticker-horizontal.png` (from
  `unlocked-annoted.jpeg`) and `sticker-vertical.png` (from
  `close-annoted.jpeg`), committed. `extract_templates.py` at the repo root
  regenerates them from annotated references if the tape changes.
- **Detection:** grayscale ROI crop; `matchTemplate` of both templates over
  the whole ROI; `reading` = vertical wins → `locked`, horizontal wins →
  `unlocked` (matches the annotated ground truth: horizontal tape =
  unlocked). `unknown` when max score < `MATCH_MIN` (0.5). No margin rule:
  observed margins ≥ 0.13.
- **`analyze()` contract:** `reading`, `orientation` (winner's), `score`,
  `score_h`, `score_v`, `match_box` (x, y, w, h in ROI coords),
  `inference_ms`, `annotated` (preview: green box at `match_box`, reading +
  both scores as text). `housing_px`/`sticker_px`/`housing_box` removed.
- **Diagnostics (main.py):** tombstone the *Sticker Pixels* and *Housing
  Pixels* sensors (empty config, same pattern as the old binary sensor);
  add a *Match Score* sensor (`front_door/lock/diag/score`, 0–1,
  state_class measurement); keep *Orientation* and *Inference Time*; publish
  the score every cycle.
- **Preview camera:** unchanged topic; overlay updated to the new contract.

## Constraints

- Python + OpenCV only; no new dependencies.
- State machine, debounce, MQTT discovery and lock entity untouched.