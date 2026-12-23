# Front Door Lock Sensor

Tiny service that decides whether the front door is locked from a camera
snapshot and publishes it to Home Assistant as an MQTT-discovered `lock`
entity.

How it works: a Tapo camera (snapshot endpoint via the Scrypted webhook URL)
watches the door. A white sticker on the lock changes appearance with the
door state. Each poll the service fetches the snapshot and compares it
against two stored sticker patches — horizontal (unlocked) and vertical
(locked) — by normalized cross-correlation. A state change only commits
after a 3-frame burst quorum agrees; the winning match must also land at the
calibrated sticker position (a person standing at the door hides the sticker
and bright plate-edge highlights used to out-score it, which once confirmed
a false `unlocked` while the door stayed locked). If nothing matches
confidently and on-position (occlusion, night IR, camera moved), the entity
shows *unavailable* instead of guessing.


## How It Works (Technical)

The detector is appearance-based template matching, not a luminance heuristic.
A white sticker on the lock changes appearance between the locked and unlocked
states (the sticker tape reads horizontal when unlocked, vertical when locked).

![Front door with the lock region highlighted](image/unlocked-annoted.jpeg)

Each poll the service:

1. Fetches a JPEG snapshot from the camera's Scrypted webhook endpoint.
2. Crops the calibrated lock region of interest (`LOCK_ROI`, x,y,w,h at
   1920x1080).
3. Runs `cv2.matchTemplate` of both committed sticker templates over the ROI
   using normalized cross-correlation (`TM_CCOEFF_NORMED`).
4. Scores both templates; the winner's orientation decides the reading
   (horizontal wins → `unlocked`, vertical wins → `locked`).
5. Commits the new state only after a 3-frame burst quorum agrees, and only
   if the winning match lands at the calibrated sticker position.

Normalized cross-correlation is invariant to exposure changes, so the same
templates read correctly at day, dusk and night — the earlier luminance
threshold heuristic misread night frames because the orientation step was the
unreliable part.

If nothing matches confidently (best score below `MATCH_MIN`, 0.70, or a
margin under 0.20 over the runner-up) or the match is off-position
(occlusion, camera moved), the entity reports *unavailable* rather than
guessing.

### Detection pipeline

```
snapshot (Scrypted webhook)
        |
        v
   grayscale ROI crop  (LOCK_ROI)
        |
        +--> Stage 1: locate lock housing (re-anchors search)
        |
        +--> Stage 2: rotated template banks
        |        sticker-horizontal  --> score_h
        |        sticker-vertical    --> score_v
        |
        v
   winner = max(score_h, score_v)
        |
        +-- winner < 0.70 or margin < 0.20 -> unknown (unavailable)
        +-- horizontal wins ------------> unlocked candidate
        +-- vertical wins --------------> locked candidate
        |
        v
   3-frame burst quorum + on-position check
        |
        v
   commit state -> MQTT lock entity
```

### Misread evidence

When `ARCHIVE_DIR` is set, every state change, rejected candidate and
unavailable event is archived as JPEG frames plus a JSON sidecar, so a misread
can be replayed offline against new detector logic. A real example of an
occluded frame that was correctly rejected, then recovered as locked once the
burst recheck confirmed the sticker:

![Occluded frame recovered as locked after the burst recheck](image/misreads/occluded-recover-locked-annotated.jpg)

### Regenerating templates

If the sticker tape is replaced, regenerate the committed patches from the
annotated reference frames:

```bash
uv run python extract_templates.py
```

If the camera moves or the stream changes, re-calibrate `LOCK_ROI`; a frame
that no longer fits the calibrated ROI reads unknown rather than guessing.

## Run

On the Linux server:

```bash
cp .env.example .env   # fill in real values
docker compose up -d --build
```

## Home Assistant

With the MQTT integration pointed at the same broker, a **Front Door Lock**
lock entity appears automatically via MQTT discovery, under a *Front Door
Lock* device in the Hallway area. States: **locked** / **unlocked** /
unavailable.

The same device also carries diagnostics for spotting bad reads: **Orientation**,
**Match Score** (0–1 correlation of the winning sticker template; below 0.70 the
reading is unknown) and **Inference Time** sensors, plus a **Lock View** camera
showing the annotated ROI — the matched sticker in green, the reading and both
template scores in yellow — refreshed on every check, so a misread can be
eyeballed in HA.

Detection is template matching against two committed patches in
`image/templates/`, which is invariant to exposure changes. If you replace the
sticker tape, regenerate them with `uv run python extract_templates.py`. If the
camera moves or the stream changes, re-calibrate `LOCK_ROI`; a frame that no
longer fits the calibrated ROI reads unknown rather than guessing.

The same discovery creates a **Check Lock Now** button
(`button.front_door_lock_check`) under the *Front Door Lock* device: pressing
it triggers an immediate snapshot check instead of waiting for the next poll.

A **Calibrate Lock Position** button (`button.front_door_lock_calibrate`)
re-aligns the detector after the camera is bumped or power-cycled: it
searches the whole frame for the lock housing (not just the ±80px pad
around the last position), re-anchors the sticker search, and only accepts
the new position if the sticker then reads confidently. The result is
persisted to `<ARCHIVE_DIR>/calibration.json` (when the archive is on) so
restarts keep it, and the **Last Calibration** sensor reports
`success`/`failed`. If calibration fails (housing outside the `LOCK_ROI` or not visible), the previous anchor is kept and the entity stays
`unavailable` — re-aim the camera or widen `LOCK_ROI`.

Self-healing: after `AUTO_CALIBRATE_AFTER` (default 3) consecutive unknown
camera polls, the service auto-calibrates on its own, at most once per
`AUTO_CALIBRATE_COOLDOWN_S` (default 600s). The confirmed state is persisted
to `<ARCHIVE_DIR>/state.json` and restored on restart, so a container restart
holds the last known state instead of going `unavailable` immediately. If no
valid reading appears for `NOTIFY_AFTER_S` (default 600s) and `HA_URL`/`HA_TOKEN`
are set, a persistent HA notification is raised and dismissed on recovery.

## Door contact sensor fusion

An optional Home Assistant door contact sensor (`HA_URL`/`HA_TOKEN` plus
`DOOR_SENSOR_ENTITY`) constrains and triggers the camera's lock detection:

- **Door open ⇒ unlocked.** The contact sensor outranks the camera: while
  the sensor reads open, the lock state commits as `unlocked` and camera
  checks are suppressed.
- **Door just closed ⇒ burst recheck.** After the sensor goes open →
  closed, the lock is rechecked every `DOOR_BURST_INTERVAL_S` (default 20)
  for `DOOR_BURST_DURATION_S` (default 60) seconds to settle
  locked/unlocked; the normal `POLL_SECONDS` cadence resumes afterwards.
- **HA unreachable ⇒ camera-only.** If HA is down, the entity is missing,
  or `HA_URL`/`HA_TOKEN` are unset, the door sensor reads unknown and the
  camera path alone decides (previous behavior).

Polling limitation: the door is read every `DOOR_POLL_SECONDS` (default 5),
so a door event shorter than that interval between reads can be missed.

## Configuration (env)

- `MQTT_BROKER`, `MQTT_PORT`, `MQTT_USER`, `MQTT_PASSWORD`
- `MQTT_DISCOVERY_PREFIX` (default `homeassistant`)
- `SCRYPTED_WEBHOOK_URL` — camera snapshot endpoint (GET returns JPEG)
- `POLL_SECONDS` (default 60)
- `LOG_LEVEL` (default `INFO`) — log verbosity (`DEBUG`, `INFO`, …); an
  unknown value falls back to INFO with a warning
- `LOCK_ROI` (default `620,520,460,330`) — x,y,w,h of the lock region at
  1920x1080; override if the camera moves
- `ARCHIVE_DIR` — optional; when set, every state-change and unavailable
  event is archived for misread diagnosis (see below)
- `HA_URL`, `HA_TOKEN` — Home Assistant REST API credentials for the door
  contact sensor; when unset, the door sensor is disabled and the service
  runs camera-only
- `DOOR_SENSOR_ENTITY` (default `binary_sensor.hallway_front_door_door`) —
  door contact sensor entity to read
- `DOOR_POLL_SECONDS` (default 5) — door sensor read cadence
- `DOOR_BURST_INTERVAL_S` (default 20) — post-close lock recheck cadence
- `DOOR_BURST_DURATION_S` (default 60) — how long that burst window lasts

## Misread archive

Set `ARCHIVE_DIR` to capture the evidence behind every camera-confirmed
state change; contact-sensor-forced `unlocked` commits are not archived
because they have no camera frames. For
each `commit` (burst-confirmed change), `reject` (candidate the burst
refused) and `unavailable` (snapshot fetch failed or the reading was
unknown) the service writes, into that directory:

- one JPEG per frame involved — the trigger snapshot plus every burst frame,
  exactly as the analyzer saw them (normalized to the calibration size);
  an `unavailable` event from a failed fetch has no frames, only the
  sidecar;
- one JSON sidecar (`<timestamp>-<event>-<candidate>.json`) with the event
  type, confirmed state before/after, burst votes and, per frame: reading,
  orientation, both template scores, margin, match box, inference time and
  raw shape.

That dataset can be replayed offline against new detector logic to find why
a change misfired. In Docker, `docker-compose.yml` mounts `./archive` to
`/app/archive`; set `ARCHIVE_DIR=/app/archive` in `.env` and run
`mkdir -p archive && sudo chown 1000:1000 archive` once — the uid must
match the `user:` value in `docker-compose.yml` (currently `1000:1000`).
The directory is gitignored.

Inline `# comments` after values are tolerated (compose `env_file` style).

## Tests

```bash
uv run pytest
```
## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Entity shows `unavailable` | Snapshot endpoint unreachable or camera moved | Check `SCRYPTED_WEBHOOK_URL`; press **Calibrate Lock Position** — if that fails, re-aim the camera or re-calibrate `LOCK_ROI` |
| Reads `unlocked` while door is locked | Sticker occluded by a person, or night IR | The 3-frame quorum and plate-edge scoring guard against this; if it persists, regenerate templates with `extract_templates.py` |
| Low match score | Sticker tape replaced or faded | Regenerate templates: `uv run python extract_templates.py` |
| Door contact sensor ignored | `HA_URL`/`HA_TOKEN` unset or entity missing | Set the HA credentials and verify `DOOR_SENSOR_ENTITY` exists |
| Archive directory empty | `ARCHIVE_DIR` not set or wrong ownership | Set `ARCHIVE_DIR=/app/archive` and `chown 1000:1000 archive` |

## License

This project is provided for personal homelab use. See the repository for license details.
