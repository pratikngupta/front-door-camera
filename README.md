# Front Door Lock Sensor

Tiny service that decides whether the front door is locked from a camera
snapshot and publishes it to Home Assistant as an MQTT-discovered `lock`
entity.

How it works: a Tapo camera (snapshot endpoint via the Scrypted webhook URL)
watches the door. A white sticker on the lock reads **horizontal = locked**
and **vertical = unlocked** (verified 2026-12-14 against the live door). Each
poll the service fetches the snapshot, locates the dark lock housing in a
fixed region, measures the sticker's orientation, debounces (two agreeing
readings), and publishes a retained `lock.front_door_lock` entity
(locked / unlocked). If the sticker can't be read (occlusion, camera moved,
glare), the entity shows *unavailable* instead of guessing.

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
- `LOCK_ROI` (default `620,520,460,330`) — x,y,w,h of the lock region at
  1920x1080; override if the camera moves

Inline `# comments` after values are tolerated (compose `env_file` style).

## Tests

```bash
uv run pytest
```