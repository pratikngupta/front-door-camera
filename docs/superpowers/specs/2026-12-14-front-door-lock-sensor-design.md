# Front door lock sensor — design

Date: 2026-12-14
Status: approved in conversation (mapping confirmed against live door state)

## Intent

A Tapo camera watches the front door. A white sticker on the lock changes
orientation when the door is locked/unlocked. We need a service that reads
camera snapshots, classifies the door state, and shows it in Home Assistant
as a sensor.

## Confirmed ground truth

Verified 2026-12-14 against the live camera + the physical door:

- Sticker **vertical** = **unlocked** (live snapshot, door checked by user;
  matches `image/unlocked-annoted.jpeg`, `image/unlocked.jpeg`)
- Sticker **horizontal** = **locked** (matches `image/close-annoted.jpeg`)

(The original request text had this reversed; the annotated filenames were
correct.)

## Goals

- Publish the door state to Home Assistant automatically (MQTT discovery),
  as a binary sensor "Front Door Locked".
- Run as one Docker container via docker compose on the user's Linux server.
- Python.

## Non-goals

- The web dashboard / "Operate Door" button hinted at in `.env` comments —
  out of scope for now.
- Actuating the lock (observe only; no command topics).
- Detecting door *open/closed* (only the lock state).

## Constraints

- Camera snapshots only via the Scrypted webhook URL in `.env`
  (`SCRYPTED_WEBHOOK_URL`, GET returns a 1920x1080 JPEG; verified live).
- MQTT broker + credentials + discovery prefix already in `.env`.
- Fixed camera; lock region is stable across day/night and over weeks
  (verified across 2026-12-14 snapshots).
- Must fail safe: when the sticker is not visible (occlusion, camera moved,
  glare), report *unavailable*, never a guessed state.

## Approaches considered

1. **Classical CV with OpenCV (chosen).** Crop a fixed ROI around the lock,
   locate the dark housing, threshold the white sticker inside it, classify
   by the sticker blob's aspect ratio (wide = horizontal = locked, tall =
   vertical = unlocked). Free, fast, deterministic, testable offline against
   the sample stills; night IR only makes the sticker brighter.
2. Vision-LLM / cloud API per poll. Robust to scene changes but costs money
   per poll, adds latency, ships door photos to a third party, and is
   non-deterministic. Rejected.
3. Fine-tuned object detector. Overkill for one fixed scene. Rejected.

Publishing: MQTT discovery (chosen — `.env` is already built around it) vs
HA REST push (works but non-idiomatic for sensors; rejected).

## Decided

- User: docker compose on the Linux server; Python.
- My calls (correctable):
  - Binary sensor via MQTT discovery, retained state topic; HA keeps last
    state across restarts.
  - Poll every 60 s (`POLL_SECONDS` env override).
  - Availability topic + MQTT last-will: sensor goes unavailable when the
    service dies or a snapshot can't be classified.
  - Debounce: state flips only after two consecutive agreeing readings.
  - ROI is a fixed default calibrated from the sample stills, env-overridable
    (`LOCK_ROI=x,y,w,h`); the housing is re-located inside the ROI each frame
    so small drift self-corrects.

## What's left to the builder

- Detection thresholds, ROI default, debounce state machine details.
- Dockerfile base image, dependency list.
- Tests against `image/*.jpeg` and live snapshots.