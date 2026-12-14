import cv2
import numpy as np

from detector import classify_lock


def read_sample(path: str) -> np.ndarray:
    img = cv2.imread(path)
    assert img is not None, f"missing sample {path}"
    return img


def test_locked_sample():
    assert classify_lock(read_sample("image/close-annoted.jpeg")) == "locked"


def test_unlocked_samples():
    paths = ("image/unlocked-annoted.jpeg", "image/unlocked.jpeg")
    assert all(classify_lock(read_sample(p)) == "unlocked" for p in paths)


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
