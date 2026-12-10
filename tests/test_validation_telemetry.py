import time
import unittest

from morai_reliable.validation.telemetry import SnapshotTelemetrySource


class Backend:
    def __init__(self, **fields):
        now = time.monotonic()
        self.state = {
            "x": 1, "y": 2, "speed_mps": 3, "collision_ids": [],
            "ego_received_monotonic": now, "collision_received_monotonic": now,
            "collision_observation_active": True,
            "collision_publisher_checked_monotonic": now,
        }
        self.state.update(fields)

    def snapshot_state(self):
        return self.state


class TelemetryTests(unittest.TestCase):
    def test_same_ego_measurement_cannot_be_reused_for_goal_hold(self):
        source = SnapshotTelemetrySource(Backend(), poll_s=0.001)
        self.assertIsNotNone(source.next_sample(0.01))
        self.assertIsNone(source.next_sample(0.01))

    def test_stale_ego_is_not_validated_as_current(self):
        source = SnapshotTelemetrySource(Backend(ego_received_monotonic=time.monotonic() - 10), poll_s=0.001)
        self.assertIsNone(source.next_sample(0.01))

    def test_heartbeat_requires_actual_collision_message(self):
        source = SnapshotTelemetrySource(Backend(collision_received_monotonic=None), poll_s=0.001)
        self.assertIsNone(source.next_sample(0.01))

    def test_event_mode_requires_recent_confirmed_publisher_not_message(self):
        source = SnapshotTelemetrySource(Backend(collision_received_monotonic=None),
                                         collision_mode="event", poll_s=0.001)
        self.assertIsNotNone(source.next_sample(0.01))
        source = SnapshotTelemetrySource(Backend(collision_received_monotonic=None,
                                                 collision_observation_active=False),
                                         collision_mode="event", poll_s=0.001)
        self.assertIsNone(source.next_sample(0.01))

    def test_event_mode_publisher_presence_is_not_permanent(self):
        source = SnapshotTelemetrySource(Backend(collision_received_monotonic=None,
                                                 collision_publisher_checked_monotonic=time.monotonic() - 20),
                                         collision_mode="event", poll_s=0.001)
        self.assertIsNone(source.next_sample(0.01))

    def test_collision_ids_are_not_suppressed(self):
        source = SnapshotTelemetrySource(Backend(collision_ids=[123]), poll_s=0.001)
        self.assertEqual(source.next_sample(0.01).collision_ids, ("123",))


if __name__ == "__main__":
    unittest.main()
