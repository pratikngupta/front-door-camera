"""Classify front-door lock state from a camera snapshot.

The lock has a white sticker whose orientation changes with the door state
(verified 2026-12-14 against the live door): horizontal = locked, vertical =
unlocked. Detection is classical CV in a fixed ROI: locate the dark housing,
find the white sticker inside it, classify by the sticker blob's aspect ratio.

`analyze` exposes the full diagnostic pass (intermediates + an annotated crop)
for the HA diagnostic sensors and the preview camera; `classify_lock` is the
thin public wrapper returning just the reading.
"""

import time

import cv2
import numpy as np

# ROI around the lock, calibrated from 2026-12-14 stills (x, y, w, h @1920x1080)
DEFAULT_ROI = (620, 520, 460, 330)

# Housing is near-black in every light (median 5-6); the wall drops to
# ~55 at dusk but never near the housing, so a tight threshold keeps the
# wall from merging into the housing blob.
DARK_MAX = 30
# Sticker is white: ~75-107 at dusk, ~133+ in day, brighter under IR.
# Glare rims at housing edges (65-120) are handled by keeping only the
# largest connected component below.
BRIGHT_MIN = 65
MIN_HOUSING_AREA = 800
MIN_STICKER_AREA = 30
LOCKED_WHEN = "horizontal"


def _empty(roi, img) -> dict:
    x, y, w, h = roi
    crop = img[y : y + h, x : x + w] if img is not None else np.zeros((h, w, 3), np.uint8)
    return {
        "reading": "unknown",
        "orientation": "none",
        "housing_px": 0,
        "housing_box": None,
        "sticker_px": 0,
        "inference_ms": 0.0,
        "annotated": crop.copy(),
    }


def analyze(img: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> dict:
    """Full pass: reading + intermediates + annotated crop for diagnostics."""
    t0 = time.perf_counter()
    result = _empty(roi if roi is not None else DEFAULT_ROI, img)
    x, y, w, h = roi if roi is not None else DEFAULT_ROI
    crop = img[y : y + h, x : x + w]
    if crop.shape[:2] != (h, w):  # frame geometry changed: fail safe, not guess
        return result
    vis = crop.copy()
    result["annotated"] = vis
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    dark = (gray < DARK_MAX).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Candidate housings, largest first. The housing is not merely the
    # largest dark blob (at night a window pane out-sizes it): it is the
    # blob that carries a readable white sticker, so the sticker read
    # picks the winner.
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_HOUSING_AREA:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw == 0 or bh == 0:
            continue
        aspect = bw / bh
        if not 0.5 <= aspect <= 3.5:
            continue
        fill = area / (bw * bh)
        if fill < 0.7:
            continue
        candidates.append((area, bx, by, bw, bh))
    candidates.sort(key=lambda t: t[0], reverse=True)

    chosen = None
    for cand in candidates:
        read = _read_sticker(vis, gray, *cand[1:])
        if read is not None:
            chosen = (*cand, *read)
            break
    if chosen is None:
        result["inference_ms"] = (time.perf_counter() - t0) * 1000
        return result

    area, bx, by, bw, bh, orientation, n = chosen
    result["housing_px"] = int(area)
    result["housing_box"] = (bx, by, bw, bh)
    result["sticker_px"] = n
    result["orientation"] = orientation
    result["reading"] = "locked" if orientation == LOCKED_WHEN else "unlocked"
    cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
    cv2.putText(vis, f"{result['reading']} ({orientation})", (4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    result["inference_ms"] = (time.perf_counter() - t0) * 1000
    return result


def _read_sticker(vis: np.ndarray, gray: np.ndarray, bx: int, by: int,
                  bw: int, bh: int) -> tuple[str, int] | None:
    """Orientation of the white sticker inside a candidate housing box,
    drawn onto `vis`; None when no readable sticker is present."""
    bx, by, bw, bh = bx + 3, by + 3, bw - 6, bh - 6
    if bw <= 0 or bh <= 0:
        return None
    sticker = (gray[by : by + bh, bx : bx + bw] > BRIGHT_MIN).astype(np.uint8) * 255
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(sticker, connectivity=8)
    if n_cc <= 1:
        return None
    # Keep only the largest bright component: the sticker, not the thin
    # glare rims that low thresholds pick up at the housing edges.
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((labels == biggest).astype(np.uint8) * 255)
    if pts is None or len(pts) < MIN_STICKER_AREA:
        return None

    # Orientation in image space: direction of the sticker blob's long edge.
    box = cv2.boxPoints(cv2.minAreaRect(pts))
    edges = (box[1] - box[0], box[2] - box[1])
    long_edge = max(edges, key=lambda v: float(v @ v))
    ex, ey = abs(float(long_edge[0])), abs(float(long_edge[1]))
    if ex > 1.4 * ey:
        orientation = "horizontal"
    elif ey > 1.4 * ex:
        orientation = "vertical"
    else:
        return None
    overlay = vis[by : by + bh, bx : bx + bw]
    overlay[labels[by : by + bh, bx : bx + bw] == biggest] = (0, 0, 255)
    return orientation, len(pts)


def classify_lock(img: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> str:
    """Return 'locked', 'unlocked', or 'unknown' (fail-safe when unreadable)."""
    return analyze(img, roi)["reading"]
