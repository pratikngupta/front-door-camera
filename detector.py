"""Classify front-door lock state from a camera snapshot.

The lock has a white sticker whose orientation changes with the door state
(verified 2026-12-14 against the live door): horizontal = locked, vertical =
unlocked. Detection is classical CV in a fixed ROI: locate the dark housing,
find the white sticker inside it, classify by the sticker blob's aspect ratio.
"""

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


def classify_lock(img: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> str:
    """Return 'locked', 'unlocked', or 'unknown' (fail-safe when unreadable)."""
    x, y, w, h = roi if roi is not None else DEFAULT_ROI
    crop = img[y : y + h, x : x + w]
    if crop.shape[:2] != (h, w):  # frame geometry changed: fail safe, not guess
        return "unknown"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    dark = (gray < DARK_MAX).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    housing = None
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
        if housing is None or area > housing[0]:
            housing = (area, bx, by, bw, bh)
    if housing is None:
        return "unknown"

    _, bx, by, bw, bh = housing
    bx, by, bw, bh = bx + 3, by + 3, bw - 6, bh - 6
    if bw <= 0 or bh <= 0:
        return "unknown"
    sticker = (gray[by : by + bh, bx : bx + bw] > BRIGHT_MIN).astype(np.uint8) * 255
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(sticker, connectivity=8)
    if n_cc <= 1:
        return "unknown"
    # Keep only the largest bright component: the sticker, not the thin
    # glare rims that low thresholds pick up at the housing edges.
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((labels == biggest).astype(np.uint8) * 255)
    if pts is None or len(pts) < MIN_STICKER_AREA:
        return "unknown"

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
        return "unknown"
    return "locked" if orientation == LOCKED_WHEN else "unlocked"
