import cv2
import numpy as np

from detector import classify_lock


def test_locked_sample():
    assert classify_lock(cv2.imread("image/close-annoted.jpeg")) == "locked"


def test_unlocked_samples():
    paths = ("image/unlocked-annoted.jpeg", "image/unlocked.jpeg")
    assert all(classify_lock(cv2.imread(p)) == "unlocked" for p in paths)


def test_occluded_is_unknown():
    frame = np.full((1080, 1920, 3), 255, np.uint8)
    assert classify_lock(frame) == "unknown"
