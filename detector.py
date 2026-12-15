"""Reads the front-door lock state from a camera snapshot.

The white sticker on the knob is horizontal when the door is unlocked and
vertical when locked. Detection is template matching: two committed
grayscale patches (sticker-horizontal.png, sticker-vertical.png) are scored
against the ROI with normalized cross-correlation, which is invariant to
exposure changes. The better-scoring patch's orientation is the reading;
a best score below MATCH_MIN means the sticker was not seen (unknown).
"""

import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROI = (620, 520, 460, 330)
MATCH_MIN = 0.5
# A confident reading also needs the winner to beat the runner-up by this
# margin: glare or partial occlusion can push both templates' scores up
# together, leaving a narrow (untrustworthy) winner.
MARGIN_MIN = 0.05
# Sticker search window in ROI coords. The camera is static and the sticker
# sits at a calibrated position; searching the whole ROI lets bright window
# mullions out-score the sticker, so the search is windowed to the lock.
STICKER_WINDOW = (190, 55, 180, 120)
# The sticker never moves, only its orientation changes, so the winning
# match must also land at the calibrated sticker centre. A person hiding
# the sticker lets bright look-alikes (plate edge highlights) out-score it
# and a confident wrong reading is worse than unknown; matches farther
# than the tolerance from the anchor are rejected as look-alikes.
STICKER_ANCHOR = (252, 109)  # ROI coords, measured from confirmed readings
STICKER_ANCHOR_TOL = 30
# Resolution the ROI, templates and window are calibrated against. The
# camera's quality setting can change (1080p -> 2K); frames arriving at a
# different size are rescaled back to this before detection so the
# calibration stays valid without re-extracting.
CALIB_SIZE = (1920, 1080)


def normalize_size(image: np.ndarray) -> np.ndarray:
    """Rescale a frame to CALIB_SIZE; already-calibrated frames pass through."""
    h, w = image.shape[:2]
    if (w, h) == CALIB_SIZE:
        return image
    return cv2.resize(image, CALIB_SIZE, interpolation=cv2.INTER_AREA)


def read_from_scores(sh: float, sv: float) -> tuple[str, str] | None:
    """(orientation, reading) when the winner is strong and clear, else None.

    Glare or occlusion pushes both templates' scores together, so a
    confident reading also needs the winner to lead the runner-up by at
    least MARGIN_MIN.
    """
    best, second = max(sh, sv), min(sh, sv)
    if best < MATCH_MIN or best - second < MARGIN_MIN:
        return None
    if sv > sh:
        return "vertical", "locked"
    return "horizontal", "unlocked"


_TEMPLATE_DIR = Path(__file__).resolve().parent / "image" / "templates"


def _load_templates():
    h = cv2.imread(str(_TEMPLATE_DIR / "sticker-horizontal.png"),
                   cv2.IMREAD_GRAYSCALE)
    v = cv2.imread(str(_TEMPLATE_DIR / "sticker-vertical.png"),
                   cv2.IMREAD_GRAYSCALE)
    if h is None or v is None:
        raise FileNotFoundError(
            "sticker templates missing; run extract_templates.py")
    return h, v


def analyze(img: np.ndarray, roi=DEFAULT_ROI) -> dict:
    """One snapshot -> {"reading", "orientation", "score", "score_h",
    "score_v", "margin", "match_box", "inference_ms", "annotated"}."""
    t0 = time.perf_counter()
    x, y, w, h = roi
    crop = img[y:y + h, x:x + w]
    result = {
        "reading": "unknown",
        "orientation": "none",
        "score": 0.0,
        "score_h": 0.0,
        "score_v": 0.0,
        "margin": 0.0,
        "match_box": None,
        "inference_ms": 0.0,
        "annotated": crop.copy(),
    }
    if img.shape[0] < y + h or img.shape[1] < x + w:
        # Frame too small for the calibrated ROI: the camera geometry
        # changed (different stream, bump, zoom). Never read confidently.
        result["inference_ms"] = (time.perf_counter() - t0) * 1000
        return result
    th, tv = _load_templates()
    wx, wy, ww, wh = STICKER_WINDOW
    region = crop[wy:wy + wh, wx:wx + ww]
    if (region.shape[0] < max(th.shape[0], tv.shape[0])
            or region.shape[1] < max(th.shape[1], tv.shape[1])):
        # Search window smaller than the templates: mistyped LOCK_ROI;
        # never guess.
        result["inference_ms"] = (time.perf_counter() - t0) * 1000
        return result
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    _, sh, _, sh_loc = cv2.minMaxLoc(
        cv2.matchTemplate(gray, th, cv2.TM_CCOEFF_NORMED))
    _, sv, _, sv_loc = cv2.minMaxLoc(
        cv2.matchTemplate(gray, tv, cv2.TM_CCOEFF_NORMED))
    result["score_h"], result["score_v"] = float(sh), float(sv)
    result["score"] = best = max(sh, sv)
    result["margin"] = best - min(sh, sv)

    decided = read_from_scores(sh, sv)
    winner = None
    if decided is not None:
        vertical = sv > sh
        template = tv if vertical else th
        loc = sv_loc if vertical else sh_loc
        tw, thh = template.shape[1], template.shape[0]
        bx, by = int(loc[0]) + wx, int(loc[1]) + wy
        cx, cy = bx + tw / 2, by + thh / 2
        if ((cx - STICKER_ANCHOR[0]) ** 2 + (cy - STICKER_ANCHOR[1]) ** 2
                <= STICKER_ANCHOR_TOL ** 2):
            winner = (decided, (bx, by, tw, thh))
        # else: look-alike off the sticker (occlusion) -> unknown
    if winner is not None:
        decided, (bx, by, tw, thh) = winner
        result["orientation"] = decided[0]
        result["reading"] = decided[1]
        result["match_box"] = (bx, by, tw, thh)
        vis = result["annotated"]
        cv2.rectangle(vis, (bx, by), (bx + tw, by + thh), (0, 255, 0), 2)
        cv2.putText(vis, f"{result['reading']} h={sh:.2f} v={sv:.2f}",
                    (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    result["inference_ms"] = (time.perf_counter() - t0) * 1000
    return result
