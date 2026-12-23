# Robustness plan

1. Auto-calibrate: `AutoCalibrator` (threshold 3 unknowns, 600s
   cooldown) + poll-loop wiring using existing `run_calibration()`.
2. State persistence: `state.json` in archive dir, saved from
   `_publish_state()`, restored into `LockStateMachine` at startup.
3. Notification: track last-valid time; POST persistent_notification
   create/dismiss via HA REST when `HA_URL`/`HA_TOKEN` set.
4. Tests first for each piece (TDD), full suite green.
5. README update. Commit, push, deploy to hp (rebuild
   `front_door_lock` only), verify logs + HA state.
