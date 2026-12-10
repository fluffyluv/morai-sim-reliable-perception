"""Small telemetry adapters; the verdict engine has no ROS imports."""

import json
import math
import time
from pathlib import Path

from .engine import TelemetrySample


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield TelemetrySample.from_dict(json.loads(line))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError("{} line {}: {}".format(path, line_number, exc)) from exc


class SnapshotTelemetrySource:
    """Poll a shared MRP backend without manufacturing new Ego measurements.

    snapshot_state() must return x, y, speed_mps, collision_ids and two monotonic
    receiver stamps: ego_received_monotonic and collision_received_monotonic.
    This intentionally does not consume the competition-only vehicle topic.
    """

    def __init__(self, backend, freshness_s=2.0, poll_s=0.05, collision_mode="heartbeat",
                 collision_publisher_check_max_age_s=10.0):
        self.backend = backend
        self.freshness_s = float(freshness_s)
        self.poll_s = float(poll_s)
        self.origin = time.monotonic()
        self.last_ego_stamp = None
        if collision_mode not in ("heartbeat", "event"):
            raise ValueError("collision_mode must be heartbeat or event")
        self.collision_mode = collision_mode
        self.collision_presence_age_s = float(collision_publisher_check_max_age_s)

    def next_sample(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            now = time.monotonic()
            state = self.backend.snapshot_state()
            if state:
                ego_stamp = state.get("ego_received_monotonic")
                collision_stamp = state.get("collision_received_monotonic")
                fresh = (isinstance(ego_stamp, (float, int)) and math.isfinite(ego_stamp) and
                         0 <= now - ego_stamp <= self.freshness_s)
                if self.collision_mode == "heartbeat":
                    fresh = fresh and (isinstance(collision_stamp, (float, int)) and
                                       math.isfinite(collision_stamp) and
                                       0 <= now - collision_stamp <= self.freshness_s)
                else:
                    checked = state.get("collision_publisher_checked_monotonic")
                    fresh = fresh and (state.get("collision_observation_active") is True and
                                       isinstance(checked, (float, int)) and math.isfinite(checked) and
                                       0 <= now - checked <= self.collision_presence_age_s)
                if fresh and (self.last_ego_stamp is None or ego_stamp > self.last_ego_stamp):
                    self.last_ego_stamp = ego_stamp
                    return TelemetrySample.from_dict({
                        "time_s": now - self.origin, "x": state["x"], "y": state["y"],
                        "speed_mps": state["speed_mps"],
                        "collision_ids": state.get("collision_ids", []),
                    })
            time.sleep(min(self.poll_s, max(0, deadline - time.monotonic())))
        return None

    def close(self):
        # The runner owns backend cleanup, not this reader.
        pass
