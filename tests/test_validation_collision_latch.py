"""Brief contacts cannot disappear between asynchronous delivery and polling."""

import unittest
from types import SimpleNamespace

from morai_reliable.simulator.mrp import MRPBackend
from morai_reliable.validation.engine import Criteria, Evaluator
from morai_reliable.validation.telemetry import SnapshotTelemetrySource


EGO = {"position": {"x": 1, "y": 2, "z": 0},
       "velocity": {"x": 2, "y": 0, "z": 0}, "heading": 0}


def contact(*ids):
    return {"collision_object": [{"unique_id": ident} for ident in ids], "collision_objecta": []}


class Topic:
    def __init__(self, client, name, message_type):
        self.callback = None
        self.unsubscribed = False

    def subscribe(self, callback):
        self.callback = callback

    def unsubscribe(self):
        self.unsubscribed = True

    def advertise(self):
        pass

    def unadvertise(self):
        pass

    def publish(self, payload):
        pass


class Client:
    def __init__(self, **kwargs):
        self.is_connected = True

    def run(self, **kwargs):
        pass

    def close(self):
        self.is_connected = False


def backend():
    module = SimpleNamespace(Ros=Client, Topic=Topic, Message=dict)
    adapter = MRPBackend({}, _roslibpy=module).connect()
    adapter._receive("ego", EGO)
    # Scene transition transport is mocked; these tests isolate collision epochs.
    adapter._wait_ego = lambda *args, **kwargs: adapter.snapshot_state()
    return adapter


class CollisionLatchTests(unittest.TestCase):
    def test_empty_latest_message_does_not_erase_hit(self):
        with backend() as adapter:
            adapter._receive("collision", contact(17))
            adapter._receive("collision", contact())
            state = adapter.snapshot_state()
            self.assertEqual(state["collision_ids"], [17])
            self.assertEqual(state["latest_collision_ids"], [])
            self.assertEqual(state["collision_events"][0]["report_count"], 1)

    def test_per_load_epoch_clears_known_prior_scene_contacts(self):
        with backend() as adapter:
            adapter._receive("collision", contact(17))
            old_epoch = adapter.snapshot_state()["collision_epoch"]
            adapter.load_scenario("new_scene")
            state = adapter.snapshot_state()
            self.assertGreater(state["collision_epoch"], old_epoch)
            self.assertEqual(state["collision_ids"], [])
            self.assertEqual(state["collision_events"], [])
            self.assertIsNone(state["collision_received_monotonic"])

    def test_delayed_callback_from_old_subscription_is_ignored(self):
        with backend() as adapter:
            old_topic = adapter._topics["collision"]
            old_callback = old_topic.callback
            adapter.load_scenario("new_scene")
            self.assertTrue(old_topic.unsubscribed)
            old_callback(contact(17))
            self.assertEqual(adapter.snapshot_state()["collision_ids"], [])
            adapter._topics["collision"].callback(contact(23))
            adapter._topics["collision"].callback(contact())
            self.assertEqual(adapter.snapshot_state()["collision_ids"], [23])

    def test_genuine_hit_during_scenario_load_wait_is_retained(self):
        with backend() as adapter:
            real_publish = adapter._publish

            def publish(key, payload):
                real_publish(key, payload)
                if key == "scenario":
                    adapter._topics["collision"].callback(contact(88))
                    adapter._topics["collision"].callback(contact())

            adapter._publish = publish
            adapter.load_scenario("new_scene")
            self.assertEqual(adapter.snapshot_state()["collision_ids"], [88])

    def test_repeated_and_multiple_ids_are_unique_but_receipts_preserved(self):
        with backend() as adapter:
            adapter._receive("collision", contact(1, 2))
            adapter._receive("collision", contact(2, 3))
            state = adapter.snapshot_state()
            self.assertEqual(state["collision_ids"], [1, 2, 3])
            self.assertEqual(state["latest_collision_ids"], [2, 3])
            self.assertEqual([entry["report_count"] for entry in state["collision_events"]], [1, 2, 1])

    def test_validator_uses_latch_not_latest_empty_message(self):
        with backend() as adapter:
            adapter._receive("collision", contact(42))
            adapter._receive("collision", contact())
            source = SnapshotTelemetrySource(adapter, poll_s=0.001)
            sample = source.next_sample(0.01)
            self.assertIsNotNone(sample)
            result = Evaluator(Criteria(goal_x=100, goal_y=0)).feed(sample)
            self.assertEqual(result.verdict, "COLLISION")
            self.assertEqual(result.collision_ids, ("42",))

    def test_dataset_pre_post_guard_uses_latch_not_latest_empty_message(self):
        from morai_reliable.dataset.capture import _reject_observed_collision
        with backend() as adapter:
            adapter._receive("collision", contact(42))
            adapter._receive("collision", contact())
            with self.assertRaises(RuntimeError):
                _reject_observed_collision(adapter)
            adapter.load_scenario("new_scene")
            self.assertEqual(_reject_observed_collision(adapter)["collision_ids"], [])

    def test_close_clears_latched_ids_and_rejects_previous_callback(self):
        adapter = backend()
        old_callback = adapter._topics["collision"].callback
        old_callback(contact(55))
        adapter.close()
        old_callback(contact(66))
        self.assertEqual(adapter.snapshot_state()["collision_ids"], [])


if __name__ == "__main__":
    unittest.main()
