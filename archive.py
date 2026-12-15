"""Optional per-change frame archive for diagnosing misreads.

When ARCHIVE_DIR is set, every state-change event — a burst-confirmed
commit or a rejected candidate — is written as one JSON sidecar plus one
JPEG per frame involved (trigger + burst frames), and every unavailable
reading (fetch failure or unknown result) is written as an `unavailable`
event (sidecar only when the fetch failed, so there was no frame). The
frames are the normalized images the analyzer actually saw, so a misread
episode can be replayed offline against new detector logic.
"""

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np


def save_event(
    archive_dir: str,
    *,
    event: str,
    confirmed_before: str | None,
    candidate: str,
    confirmed_after: str | None,
    votes: int,
    frames: list[tuple[str, np.ndarray, dict]],
) -> None:
    """Write the event JSON plus one JPEG per (tag, image, diag) frame."""
    d = Path(archive_dir)
    d.mkdir(parents=True, exist_ok=True)
    ts = time.time()
    stem = f"{ts:.3f}-{event}-{candidate or 'na'}"
    records = []
    for tag, img, diag in frames:
        rec = {
            "tag": tag,
            "reading": diag.get("reading"),
            "orientation": diag.get("orientation"),
            "score": diag.get("score"),
            "score_h": diag.get("score_h"),
            "score_v": diag.get("score_v"),
            "margin": diag.get("margin"),
            "housing_score": diag.get("housing_score"),
            "match_box": diag.get("match_box"),
            "inference_ms": diag.get("inference_ms"),
            "shape": list(img.shape),
            "file": None,
        }
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if ok:
            name = f"{stem}-{tag}.jpg"
            (d / name).write_bytes(buf.tobytes())
            rec["file"] = name
        records.append(rec)
    meta = {
        "ts": datetime.fromtimestamp(ts, tz=UTC).isoformat(),
        "epoch": ts,
        "event": event,
        "confirmed_before": confirmed_before,
        "candidate": candidate,
        "confirmed_after": confirmed_after,
        "votes": votes,
        "frames": records,
    }
    (d / f"{stem}.json").write_text(json.dumps(meta, indent=1))
