# Door contact sensor fusion — design

Date: 2026-12-17
Status: pending approval

## Intent

The camera service reports the lock as locked/unlocked by template matching,
but it polls blindly every 60 s. The front door also has a contact sensor in
Home Assistant (`binary_sensor.hallway_front_door_door`, `device_class: door`)
that knows whether the door is open or closed. Use that signal to make the
lock read smarter:

- While the door is **open**, the lock must be **unlocked** — the contact
  sensor outranks the camera.
- Right after the door **closes** is when the lock state is most likely to
  change (someone just locked/unlocked it). Burst camera checks at that moment
  instead of waiting for the next 60 s poll.

This extends the 2026-12-14 design, which explicitly scoped out door
open/closed detection; here it is added from the existing HA contact sensor,
not from the camera.

## Confirmed

Verified 2026-12-17 against the live HA (`https://home.webninja.me`):

- `binary_sensor.hallway_front_door_door` exists, `device_class: door`,
  friendly name "Front Door"; reads `off` (= closed) at time of writing.
- `HA_URL` + `HA_TOKEN` are in `.env` and the token authenticates against the
  HA REST API.
- User-confirmed: auto-lock does **not** engage while the door is open, so
  "open ⇒ unlocked" cannot misreport.

## Goals

- Read only the front-door contact sensor from HA over REST.
- Door open ⇒ publish `unlocked` (hard rule, outranks the camera).
- Door open→closed ⇒ burst camera checks (default every 20 s for ~60 s) to
  settle locked/unlocked.
- HA unreachable ⇒ fall back to today's camera-only behavior.

## Non-goals

- No actuating the lock or door (observe only, as before).
- No reading other HA entities, no dashboard, no webhook/HTTP server.
- Not replacing camera lock detection — the camera still reads the state; the
  contact sensor constrains and triggers it.

## Constraints

- The service is a polling client with no HTTP server ⇒ poll HA REST, not a
  webhook (which would need an HTTP endpoint + an HA-side automation).
- `LockStateMachine` + `run_check`'s confirmation burst stay the source of
  truth for committing state; fusion feeds them (except the door-open hard
  rule, which commits directly).
- Never log `HA_TOKEN`.

## Approaches considered

1. **Poll HA REST on a fast cadence (chosen).** One loop reads the single
   contact-sensor entity every few seconds (a cheap GET); camera checks stay
   time-gated. Fits the existing polling architecture.
2. HA webhook push. Instant, but the service has no HTTP server and it would
   need an HA-side automation calling back. Rejected — too much machinery for
   one boolean.
3. Separate door-watcher thread feeding events to the camera loop. Cleaner
   separation but more moving parts (threads, locks) for one signal. Rejected;
   a single time-gated loop is simpler.

## Decided

- My calls (correctable):
  - `DOOR_SENSOR_ENTITY` env, default
    `binary_sensor.hallway_front_door_door`.
  - `DOOR_POLL_SECONDS` (default 5) — contact-sensor read cadence.
  - `DOOR_BURST_INTERVAL_S` (default 20) and `DOOR_BURST_DURATION_S`
    (default 60) — the post-close burst, per the user's "~20 s for ~1 min".
  - Door open ⇒ `sm.commit("unlocked")` + publish directly (hard rule, no
    camera, no quorum). Only publish on the transition / when the confirmed
    state isn't already unlocked — don't republish every tick while it stays
    open.
  - Door open→closed ⇒ open a burst window; camera checks run every
    `DOOR_BURST_INTERVAL_S` until it expires; readings feed the existing state
    machine (a change commits only on agreement, so mixed reads don't
    flip-flop).
  - Door closed & stable ⇒ normal `POLL_SECONDS` camera cadence.
  - Contact-sensor read failure ⇒ treat as unknown: skip door logic, keep the
    normal camera poll (fail safe to today's behavior).

## What's left to the builder

- Exact interaction between the door-close burst and `run_check`'s internal
  10 s confirmation burst (drive cadence only vs. reuse the burst).
- Poll-loop restructuring and thread-safety of the shared door state.
- Test coverage for each rule: open⇒unlocked, transition⇒burst, HA-down ⇒
  fallback, no token in logs.