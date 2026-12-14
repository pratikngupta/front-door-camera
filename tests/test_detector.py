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
