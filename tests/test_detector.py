import cv2
import numpy as np
import pytest

from detector import DEFAULT_ROI, analyze


def read_sample(path: str) -> np.ndarray:
    img = cv2.imread(path)
    assert img is not None, f"missing sample {path}"
    return img


def test_day_frames():
    unlocked = analyze(read_sample("image/unlocked-annoted.jpeg"))
    assert unlocked["reading"] == "unlocked"
    assert unlocked["orientation"] == "horizontal"
    locked = analyze(read_sample("image/close-annoted.jpeg"))
    assert locked["reading"] == "locked"
    assert locked["orientation"] == "vertical"


def test_extra_unlocked_sample():
    assert analyze(read_sample("image/unlocked.jpeg"))["reading"] == "unlocked"


def test_dusk_unlocked_frame_is_not_misread_as_locked():
    # Dusk drops wall brightness to ~55; luminance thresholds used to merge
    # the wall with the housing and read glare as a horizontal sticker.
    assert analyze(read_sample("image/dusk-unlocked.jpg"))["reading"] == "unlocked"


def test_night_frame_is_unknown_not_a_coincidence():
    # The old wide search 'read' this unlocked via a false match on a bright
    # plate-edge sliver at (303,93) that happened to agree with ground truth.
    # At the true sticker position the night IR appearance matches the
    # vertical template better, so a confident night reading is a lie; the
    # position gate demotes it to unknown (unavailable) instead.
    res = analyze(read_sample("image/night-frame.jpg"))
    assert res["reading"] == "unknown"
    assert res["match_box"] is None


def test_brightness_invariance():
    img = read_sample("image/dusk-unlocked.jpg")
    for f in (2.0, 0.5):
        shifted = np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)
        assert analyze(shifted)["reading"] == "unlocked"


def test_blank_roi_reads_unknown():
    res = analyze(np.zeros((1080, 1920, 3), np.uint8))
    assert res["reading"] == "unknown"
    assert res["match_box"] is None


def test_read_from_scores_requires_clear_winner():
    # A confident reading needs both a strong best score AND a margin over
    # the runner-up; ambiguous frames (glare, occlusion) must go unknown.
    from detector import read_from_scores

    assert read_from_scores(1.0, 0.3) == ("horizontal", "unlocked")
    assert read_from_scores(0.7, 1.0) == ("vertical", "locked")
    assert read_from_scores(0.68, 0.65) is None  # margin too small
    assert read_from_scores(0.4, 0.3) is None  # best below MATCH_MIN
    assert read_from_scores(0.55, 0.55) is None  # tie


def test_real_frames_keep_clear_margins():
    # The margin rule must not demote any captured lighting condition.
    for p, expect in (
        ("image/unlocked-annoted.jpeg", "unlocked"),
        ("image/close-annoted.jpeg", "locked"),
        ("image/dusk-unlocked.jpg", "unlocked"),
        ("image/live-frame.jpg", "locked"),
    ):
        res = analyze(read_sample(p))
        assert res["reading"] == expect, p
        assert res["margin"] >= 0.05, p


def test_normalize_size_brings_2k_frames_back_to_calibration():
    # The camera quality setting can change (1080p -> 2K) without any
    # re-calibration; frames must be rescaled to the calibration size.
    from detector import normalize_size

    orig = cv2.imread("image/live-frame.jpg")
    assert orig is not None
    big = cv2.resize(orig, (2304, 1296))
    assert normalize_size(big).shape[:2] == (1080, 1920)
    assert normalize_size(orig).shape[:2] == (1080, 1920)


def test_2k_snapshot_reads_same_as_1080p():
    from detector import normalize_size

    orig = cv2.imread("image/live-frame.jpg")
    assert orig is not None
    big = cv2.resize(orig, (2304, 1296))
    a = analyze(orig, DEFAULT_ROI)
    b = analyze(normalize_size(big), DEFAULT_ROI)
    assert a["reading"] == b["reading"]
    assert a["orientation"] == b["orientation"]


def test_match_lands_on_housing_not_window_bands():
    # A whole-ROI search let bright window mullions out-score the sticker;
    # the search is windowed to the calibrated sticker region.
    for p in ("image/unlocked-annoted.jpeg", "image/close-annoted.jpeg",
              "image/dusk-unlocked.jpg", "image/live-frame.jpg"):
        res = analyze(read_sample(p))
        assert res["match_box"] is not None, p
        bx, by, _bw, _bh = res["match_box"]
        assert 230 <= bx <= 330 and 80 <= by <= 140, (p, res["match_box"])


def test_occluded_frame_reads_unknown_not_false_unlocked():
    # A person at the door hides the sticker; the wide search used to lock
    # onto a bright plate-edge sliver and confirm 'unlocked' 3/3 while the
    # door stayed locked. The winner is ~57px off the sticker, so the
    # position gate must reject it.
    from detector import normalize_size

    res = analyze(normalize_size(read_sample(
        "image/misreads/occluded-false-unlocked.jpg")))
    assert res["reading"] == "unknown"
    assert res["match_box"] is None


def test_occluded_recovery_frame_still_reads_locked():
    # Once the person steps away the sticker is visible again at the
    # calibrated position and the locked reading must come back.
    from detector import normalize_size

    res = analyze(normalize_size(read_sample(
        "image/misreads/occluded-recover-locked.jpg")))
    assert res["reading"] == "locked"
    assert res["match_box"] is not None


def test_roi_smaller_than_templates_reads_unknown():
    # A mistyped LOCK_ROI (e.g. 620,520,20,20) must not crash matchTemplate.
    res = analyze(np.zeros((1080, 1920, 3), np.uint8), (0, 0, 20, 20))
    assert res["reading"] == "unknown"


def test_wrong_frame_geometry_is_unknown():
    # 1280x720 frame with a fake lock inside the clipped ROI crop: the
    # template must not confidently read it.
    frame = np.full((720, 1280, 3), 255, np.uint8)
    frame[530:575, 862:942] = 0
    frame[545:553, 866:886] = 255
    assert analyze(frame)["reading"] == "unknown"


def test_analyze_contract():
    res = analyze(read_sample("image/dusk-unlocked.jpg"))
    assert res["inference_ms"] > 0
    assert res["score"] == max(res["score_h"], res["score_v"])
    _, _, w, h = DEFAULT_ROI
    assert res["annotated"].shape == (h, w, 3)
    assert res["match_box"] is not None


def test_missing_templates_raise_clear_error(monkeypatch, tmp_path):
    import detector

    monkeypatch.setattr(detector, "_TEMPLATE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="templates"):
        analyze(np.zeros((1080, 1920, 3), np.uint8))
