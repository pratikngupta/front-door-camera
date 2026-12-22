"""Reads the front-door lock state from a camera snapshot.

The white sticker on the knob is horizontal when the door is unlocked and
vertical when locked. Detection is template matching: two committed
grayscale patches (sticker-horizontal.png, sticker-vertical.png) are scored
against the ROI with normalized cross-correlation, which is invariant to
exposure changes. The better-scoring patch's orientation is the reading;
a best score below MATCH_MIN means the sticker was not seen (unknown).
"""

import functools
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ROI = (620, 520, 460, 330)
MATCH_MIN = 0.70
# A confident reading also needs the winner to beat the runner-up by this
# margin: glare or partial occlusion can push both templates' scores up
# together, leaving a narrow (untrustworthy) winner.
MARGIN_MIN = 0.20
# Minimum grayscale standard deviation inside the winning match patch.
# TM_CCOEFF_NORMED is variance-normalized, so a faint 2-3 gray-level wrinkle
# on a dark occluded surface can still correlate; requiring real contrast
# rejects flat/noisy patches while still passing dark dusk frames.
CONTRAST_MIN = 8.0
# The sticker never moves, only its orientation changes, so template search is
# anchored directly around the calibrated sticker centre. Searching a wider
# window lets bright housing bezel edges out-score a slightly tilted sticker
# and reject valid frames as off-anchor.
STICKER_ANCHOR = (252, 109)  # ROI coords, measured from confirmed readings
STICKER_ANCHOR_TOL = 20
# Stage-1 housing registration: locating the black lock housing first both
# verifies the door is closed and unoccluded AND tracks camera bumps up to
# +-60px horizontally / +-50px vertically before Stage-2 sticker matching.
HOUSING_ORIGIN = (232, 82)  # top-left of housing.png in calibrated ROI coords
HOUSING_ANCHOR_OFFSET = (
    STICKER_ANCHOR[0] - HOUSING_ORIGIN[0],
    STICKER_ANCHOR[1] - HOUSING_ORIGIN[1],
)
# Vertical pad 80 (not 50): a camera unplug/tilt moved the housing 68px
# down, just past the old pad, which made Stage 1 fail on every poll even
# though the housing matched at 0.88 full-frame. The pad only widens the
# search window; HOUSING_MATCH_MIN still gates the result.
HOUSING_SEARCH_PAD = (60, 80)
HOUSING_MATCH_MIN = 0.78
# Deadbolt thumbturn play tilts the sticker by up to ~20 deg between lockings;
# matching a small rotated template bank keeps correlation >0.90 across tilt.
ROTATION_ANGLES = (-25, -15, -5, 0, 5, 15, 25)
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


def _rotate_template(tmpl: np.ndarray, angle_deg: float) -> np.ndarray:
    if angle_deg == 0:
        return tmpl
    thh, tww = tmpl.shape[:2]
    pad = 8
    padded = cv2.copyMakeBorder(tmpl, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    ph, pw = padded.shape[:2]
    rot_m = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle_deg, 1.0)
    rot = cv2.warpAffine(
        padded, rot_m, (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    cy, cx = ph // 2, pw // 2
    return rot[
        cy - thh // 2 - 2:cy + (thh - thh // 2) + 2,
        cx - tww // 2 - 2:cx + (tww - tww // 2) + 2,
    ].copy()


@functools.lru_cache(maxsize=4)
def _load_template_banks(template_dir: Path):
    h = cv2.imread(str(template_dir / "sticker-horizontal.png"),
                   cv2.IMREAD_GRAYSCALE)
    v = cv2.imread(str(template_dir / "sticker-vertical.png"),
                   cv2.IMREAD_GRAYSCALE)
    if h is None or v is None:
        raise FileNotFoundError(
            "sticker templates missing; run extract_templates.py")
    h_bank = tuple(_rotate_template(h, a) for a in ROTATION_ANGLES)
    v_bank = tuple(_rotate_template(v, a) for a in ROTATION_ANGLES)
    return h_bank, v_bank


@functools.lru_cache(maxsize=4)
def _load_housing_template(
    template_dir: Path,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    tmpl = cv2.imread(str(template_dir / "housing.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(template_dir / "housing-mask.png"), cv2.IMREAD_GRAYSCALE)
    if tmpl is None:
        return None, None
    return tmpl, mask


def _load_templates():
    h_bank, v_bank = _load_template_banks(_TEMPLATE_DIR)
    zero_idx = ROTATION_ANGLES.index(0)
    return h_bank[zero_idx], v_bank[zero_idx]


def _locate_housing(
    crop_gray: np.ndarray,
    h_tmpl: np.ndarray,
    h_mask: np.ndarray | None,
    housing_origin: tuple[int, int] = HOUSING_ORIGIN,
    sticker_anchor: tuple[int, int] = STICKER_ANCHOR,
) -> tuple[float, tuple[int, int, int, int] | None, tuple[int, int]]:
    """Locate the lock housing within HOUSING_SEARCH_PAD of housing_origin.
    Returns (score, housing_box, registered_sticker_anchor)."""
    hh, hw = h_tmpl.shape[:2]
    hx0, hy0 = housing_origin
    px, py = HOUSING_SEARCH_PAD
    rx0 = max(0, hx0 - px)
    ry0 = max(0, hy0 - py)
    rx1 = min(crop_gray.shape[1], hx0 + hw + px)
    ry1 = min(crop_gray.shape[0], hy0 + hh + py)
    region = crop_gray[ry0:ry1, rx0:rx1]
    if region.shape[0] < hh or region.shape[1] < hw:
        return 0.0, None, sticker_anchor
    res = cv2.matchTemplate(region, h_tmpl, cv2.TM_CCOEFF_NORMED, mask=h_mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, loc = cv2.minMaxLoc(res)
    bx, by = int(loc[0]) + rx0, int(loc[1]) + ry0
    anchor = (bx + HOUSING_ANCHOR_OFFSET[0], by + HOUSING_ANCHOR_OFFSET[1])
    return max(0.0, float(score)), (bx, by, hw, hh), anchor


def _best_anchor_match(
    gray: np.ndarray,
    bank: tuple[np.ndarray, ...],
    sx0: int,
    sy0: int,
    anchor: tuple[int, int] = STICKER_ANCHOR,
) -> tuple[float, tuple[int, int, int, int] | None, float]:
    """Best NCC match across rotated templates whose centre is within
    STICKER_ANCHOR_TOL of anchor."""
    ax, ay = anchor
    tol_sq = STICKER_ANCHOR_TOL ** 2
    best_score = -1.0
    best_box = None
    best_std = 0.0
    for tmpl in bank:
        thh, tww = tmpl.shape[:2]
        if gray.shape[0] < thh or gray.shape[1] < tww:
            continue
        rmap = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
        ys, xs = np.ogrid[:rmap.shape[0], :rmap.shape[1]]
        cx = xs + sx0 + tww / 2.0
        cy = ys + sy0 + thh / 2.0
        mask = ((cx - ax) ** 2 + (cy - ay) ** 2) <= tol_sq
        if not np.any(mask):
            continue
        masked = np.where(mask, rmap, -2.0)
        r, c = np.unravel_index(int(np.argmax(masked)), masked.shape)
        score = float(masked[r, c])
        if score > best_score:
            best_score = score
            best_box = (int(c) + sx0, int(r) + sy0, tww, thh)
            best_std = float(np.std(gray[r:r + thh, c:c + tww]))
    return max(0.0, best_score), best_box, best_std


def analyze(
    img: np.ndarray,
    roi=DEFAULT_ROI,
    *,
    housing_origin: tuple[int, int] | None = None,
    sticker_anchor: tuple[int, int] | None = None,
) -> dict:
    """One snapshot -> {"reading", "orientation", "score", "score_h",
    "score_v", "margin", "housing_score", "match_box", "inference_ms",
    "annotated"}.

    housing_origin / sticker_anchor default to the committed calibration
    and are overridden by a runtime re-calibration (see calibrate())."""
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
        "housing_score": 0.0,
        "match_box": None,
        "inference_ms": 0.0,
        "annotated": crop.copy(),
    }
    if img.shape[0] < y + h or img.shape[1] < x + w:
        # Frame too small for the calibrated ROI: the camera geometry
        # changed (different stream, bump, zoom). Never read confidently.
        result["inference_ms"] = (time.perf_counter() - t0) * 1000
        return result
    h_bank, v_bank = _load_template_banks(_TEMPLATE_DIR)
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Stage 1: verify the lock housing is visible and register its position
    anchor = sticker_anchor if sticker_anchor is not None else STICKER_ANCHOR
    h_tmpl, h_mask = _load_housing_template(_TEMPLATE_DIR)
    if h_tmpl is not None:
        h_score, h_box, reg_anchor = _locate_housing(
            crop_gray,
            h_tmpl,
            h_mask,
            housing_origin=housing_origin or HOUSING_ORIGIN,
            sticker_anchor=anchor,
        )
        result["housing_score"] = h_score
        if h_box is None or h_score < HOUSING_MATCH_MIN:
            # Housing occluded, door open, or camera shifted out of range.
            result["inference_ms"] = (time.perf_counter() - t0) * 1000
            return result
        anchor = reg_anchor
        hx, hy, hw, hh = h_box
        cv2.rectangle(
            result["annotated"], (hx, hy), (hx + hw, hy + hh), (255, 160, 0), 1
        )

    # Stage 2: rotated template matching tightly anchored on the sticker
    max_th = max(t.shape[0] for t in (*h_bank, *v_bank))
    max_tw = max(t.shape[1] for t in (*h_bank, *v_bank))
    ax, ay = anchor
    pad_x = STICKER_ANCHOR_TOL + max_tw // 2 + 2
    pad_y = STICKER_ANCHOR_TOL + max_th // 2 + 2
    sx0 = max(0, ax - pad_x)
    sy0 = max(0, ay - pad_y)
    sx1 = min(crop_gray.shape[1], ax + pad_x)
    sy1 = min(crop_gray.shape[0], ay + pad_y)
    gray = crop_gray[sy0:sy1, sx0:sx1]
    if gray.shape[0] < max_th or gray.shape[1] < max_tw:
        # Search window smaller than the templates: mistyped LOCK_ROI;
        # never guess.
        result["inference_ms"] = (time.perf_counter() - t0) * 1000
        return result

    sh, box_h, std_h = _best_anchor_match(gray, h_bank, sx0, sy0, anchor)
    sv, box_v, std_v = _best_anchor_match(gray, v_bank, sx0, sy0, anchor)
    result["score_h"], result["score_v"] = sh, sv
    result["score"] = best = max(sh, sv)
    result["margin"] = best - min(sh, sv)

    decided = read_from_scores(sh, sv)
    if decided is not None:
        vertical = sv > sh
        match_box = box_v if vertical else box_h
        match_std = std_v if vertical else std_h
        if match_box is not None and match_std >= CONTRAST_MIN:
            bx, by, tw, thh = match_box
            result["orientation"] = decided[0]
            result["reading"] = decided[1]
            result["match_box"] = match_box
            vis = result["annotated"]
            cv2.rectangle(vis, (bx, by), (bx + tw, by + thh), (0, 255, 0), 2)
            cv2.putText(vis, f"{result['reading']} h={sh:.2f} v={sv:.2f}",
                        (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    result["inference_ms"] = (time.perf_counter() - t0) * 1000
    return result


def calibrate(img: np.ndarray, roi=DEFAULT_ROI) -> dict | None:
    """Re-find the housing anywhere in the frame and return a new
    calibration, or None when the frame cannot be trusted.

    Unlike analyze(), Stage 1 searches the whole frame instead of a pad
    around the committed origin, so a camera bump / reboot that moved
    the lock outside HOUSING_SEARCH_PAD still calibrates. The candidate
    is only accepted when the housing clears HOUSING_MATCH_MIN, lies
    fully inside the ROI, and Stage 2 then reads a real sticker at the
    derived anchor — a spurious housing match must not move the anchor.
    Returns {"housing_origin", "sticker_anchor", "housing_score",
    "reading"} in ROI coordinates, or None."""
    img = normalize_size(img)
    x, y, w, h = roi
    if img.shape[0] < y + h or img.shape[1] < x + w:
        return None
    h_tmpl, h_mask = _load_housing_template(_TEMPLATE_DIR)
    if h_tmpl is None:
        return None
    hh, hw = h_tmpl.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(gray, h_tmpl, cv2.TM_CCOEFF_NORMED, mask=h_mask)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < HOUSING_MATCH_MIN:
        return None
    # The ROI crop is what analyze() searches; a housing outside it
    # cannot be registered, so refuse rather than shift the ROI.
    if not (x <= loc[0] and y <= loc[1]
            and loc[0] + hw <= x + w and loc[1] + hh <= y + h):
        return None
    origin = (int(loc[0] - x), int(loc[1] - y))
    anchor = (origin[0] + HOUSING_ANCHOR_OFFSET[0],
              origin[1] + HOUSING_ANCHOR_OFFSET[1])
    diag = analyze(img, roi, housing_origin=origin, sticker_anchor=anchor)
    if diag["reading"] == "unknown":
        return None
    return {
        "housing_origin": origin,
        "sticker_anchor": anchor,
        "housing_score": float(score),
        "reading": diag["reading"],
    }
