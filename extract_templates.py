"""Regenerate the sticker templates used by detector.py.

Run from the repo root after replacing the sticker tape or re-annotating a
reference frame:  uv run python extract_templates.py
Writes image/templates/sticker-horizontal.png and sticker-vertical.png.
"""

from pathlib import Path

import cv2
import numpy as np

ROI = (620, 520, 460, 330)
OUT = Path(__file__).resolve().parent / "image" / "templates"

SOURCES = (
    ("image/unlocked-annoted.jpeg", "sticker-horizontal"),
    ("image/close-annoted.jpeg", "sticker-vertical"),
)
HOUSING_SOURCE = "image/live-frame.jpg"
HOUSING_PAD = 8
# Interior sticker zone (ROI coords) masked out of the housing template so
# locked vs unlocked sticker orientation does not bias housing registration.
STICKER_MASK_ROI = (242, 92, 274, 131)


def housing_box(gray: np.ndarray):
    dark = (gray < 30).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        area = cv2.contourArea(c)
        if area < 800:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw == 0 or bh == 0:
            continue
        if not 0.5 <= bw / bh <= 3.5:
            continue
        if area / (bw * bh) < 0.7:
            continue
        if best is None or area > best[0]:
            best = (area, bx, by, bw, bh)
    return best


def sticker_patch(gray: np.ndarray) -> np.ndarray:
    hb = housing_box(gray)
    if hb is None:
        raise SystemExit("no housing found in reference frame")
    _, bx, by, bw, bh = hb
    inner = gray[by + 3:by + bh - 3, bx + 3:bx + bw - 3]
    mask = (inner > 65).astype(np.uint8) * 255
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        raise SystemExit("no bright sticker found inside housing")
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    pad = 2
    x, y = max(0, x - pad), max(0, y - pad)
    w = min(inner.shape[1] - x, w + 2 * pad)
    h = min(inner.shape[0] - y, h + 2 * pad)
    return inner[y:y + h, x:x + w].copy()


def housing_template_and_mask(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hb = housing_box(gray)
    if hb is None:
        raise SystemExit("no housing found in housing reference frame")
    _, bx, by, bw, bh = hb
    hx0 = max(0, bx - HOUSING_PAD)
    hy0 = max(0, by - HOUSING_PAD)
    hx1 = min(gray.shape[1], bx + bw + HOUSING_PAD)
    hy1 = min(gray.shape[0], by + bh + HOUSING_PAD)
    tmpl = gray[hy0:hy1, hx0:hx1].copy()
    mask = np.full_like(tmpl, 255)
    # Keep all 4 housing borders unmasked; zero out only the interior sticker
    # zone so housing matching is invariant to lock orientation.
    mx0 = max(HOUSING_PAD + 2, STICKER_MASK_ROI[0] - hx0)
    my0 = max(HOUSING_PAD + 2, STICKER_MASK_ROI[1] - hy0)
    mx1 = min(tmpl.shape[1] - HOUSING_PAD, STICKER_MASK_ROI[2] - hx0)
    my1 = min(tmpl.shape[0] - HOUSING_PAD - 2, STICKER_MASK_ROI[3] - hy0)
    mask[my0:my1, mx0:mx1] = 0
    return tmpl, mask


def main() -> None:
    root = Path(__file__).resolve().parent
    OUT.mkdir(parents=True, exist_ok=True)
    for src, name in SOURCES:
        img = cv2.imread(str(root / src))
        if img is None:
            raise SystemExit(f"cannot read {src}")
        x, y, w, h = ROI
        gray = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        patch = sticker_patch(gray)
        cv2.imwrite(str(OUT / f"{name}.png"), patch)
        print(name, patch.shape)

    h_img = cv2.imread(str(root / HOUSING_SOURCE))
    if h_img is None:
        raise SystemExit(f"cannot read {HOUSING_SOURCE}")
    x, y, w, h = ROI
    h_gray = cv2.cvtColor(h_img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    h_tmpl, h_mask = housing_template_and_mask(h_gray)
    cv2.imwrite(str(OUT / "housing.png"), h_tmpl)
    cv2.imwrite(str(OUT / "housing-mask.png"), h_mask)
    print("housing", h_tmpl.shape)


if __name__ == "__main__":
    main()
