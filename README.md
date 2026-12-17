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
unavailable. (Upgrading from the old binary-sensor version removes
`binary_sensor.front_door_locked` automatically via a discovery tombstone.)

The same device also carries diagnostics for spotting bad reads: **Orientation**,
**Match Score** (0–1 correlation of the winning sticker template; below 0.5 the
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

## Misread archive

Set `ARCHIVE_DIR` to capture the evidence behind every state change. For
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
`sudo chown 65534 archive` once (the container runs as `nobody`). The
directory is gitignored.

Inline `# comments` after values are tolerated (compose `env_file` style).

## Tests

```bash
uv run pytest
```