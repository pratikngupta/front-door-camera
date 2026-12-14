import cv2
import numpy as np

from detector import DEFAULT_ROI, analyze, classify_lock


def read_sample(path: str) -> np.ndarray:
    img = cv2.imread(path)
    assert img is not None, f"missing sample {path}"
    return img


def test_locked_sample():
    assert classify_lock(read_sample("image/close-annoted.jpeg")) == "locked"


def test_unlocked_samples():
    paths = ("image/unlocked-annoted.jpeg", "image/unlocked.jpeg")
    assert all(classify_lock(read_sample(p)) == "unlocked" for p in paths)


def test_analyze_returns_diagnostics_and_annotated_crop():
    res = analyze(read_sample("image/dusk-unlocked.jpg"))
    assert res["reading"] == "unlocked"
    assert res["orientation"] == "vertical"
    assert res["housing_px"] > 0
    assert res["sticker_px"] >= 30
    assert res["inference_ms"] > 0
    _, _, w, h = DEFAULT_ROI
    assert res["annotated"].shape == (h, w, 3)


def test_night_frame_selects_real_housing_not_window_pane():
    # At night a dark window pane out-sizes the housing in the "largest dark
    # blob" pick; the housing must be chosen as the blob that carries the
    # white sticker.
    res = analyze(read_sample("image/night-frame.jpg"))
    assert res["reading"] in ("locked", "unlocked")
    assert res["housing_box"] is not None
    assert res["housing_box"][0] == 240  # the real housing's x, not the pane's


def test_dusk_unlocked_frame_is_not_misread_as_locked():
    # Dusk drops wall brightness to ~55; with the old DARK_MAX=70 the wall
    # merged with the housing and the window glare read as a horizontal
    # sticker, falsely reporting "locked" while the door was unlocked.
    assert classify_lock(read_sample("image/dusk-unlocked.jpg")) == "unlocked"


def test_occluded_is_unknown():
    frame = np.full((1080, 1920, 3), 255, np.uint8)
    assert classify_lock(frame) == "unknown"


def test_wrong_frame_geometry_is_unknown():
    # 1280x720 frame with a fake lock in the region the clipped ROI crop
    # would still see: without a geometry guard this classifies "locked".
    frame = np.full((720, 1280, 3), 255, np.uint8)
    frame[530:575, 862:942] = 0
    frame[545:553, 866:886] = 255
    assert classify_lock(frame) == "unknown"
