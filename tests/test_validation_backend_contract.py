"""Adversarial checks at the validator/shared-transport integration boundary."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from morai_reliable.simulator.mrp import MRPBackend


class DelayedPublishersService:
    callbacks = []

    def __init__(self, client, name, type_name):
        pass

    def call(self, request, callback, errback):
        self.callbacks.append((callback, errback))


class BackendContractTests(unittest.TestCase):
    def test_failed_connect_closes_the_created_transport(self):
        clients = []

        class FailedClient:
            def __init__(self, **kwargs):
                self.closed = False
                clients.append(self)

            def run(self, **kwargs):
                raise RuntimeError("mock connection failure")

            def close(self):
                self.closed = True

        backend = MRPBackend({}, _roslibpy=SimpleNamespace(Ros=FailedClient))
        with self.assertRaises(RuntimeError):
            backend.connect()
        self.assertTrue(clients[0].closed)
        self.assertIsNone(backend._client)

    def test_nonfinite_configuration_cannot_disable_stationary_or_freshness_checks(self):
        for key in ("ego_max_age_s", "stationary_speed_mps", "stationary_hold_s"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        MRPBackend({key: value})

    def test_disconnected_cached_ego_is_not_current_telemetry(self):
        backend = MRPBackend({})
        backend._client = SimpleNamespace(is_connected=False)
        backend._receive("ego", {
            "position": {"x": 0, "y": 0, "z": 0},
            "velocity": {"x": 0, "y": 0, "z": 0}, "heading": 0,
        })
        self.assertIsNone(backend._fresh_ego())

    def test_close_invalidates_previous_transport_evidence(self):
        backend = MRPBackend({})
        backend._client = SimpleNamespace(is_connected=True, close=lambda: None)
        backend._receive("ego", {
            "position": {"x": 0, "y": 0, "z": 0},
            "velocity": {"x": 0, "y": 0, "z": 0}, "heading": 0,
        })
        backend._collision_publishers = ["old_mrp_node"]
        backend.close()
        self.assertIsNone(backend._state["ego"])
        self.assertEqual(backend._collision_publishers, [])

    def test_older_publisher_response_cannot_override_newer_absence(self):
        DelayedPublishersService.callbacks = []
        module = SimpleNamespace(Service=DelayedPublishersService, ServiceRequest=dict)
        backend = MRPBackend({}, _roslibpy=module)
        backend._client = SimpleNamespace(is_connected=True)
        backend._refresh_collision_publishers()
        backend._publisher_check_requested = 0
        backend._refresh_collision_publishers()
        self.assertEqual(len(DelayedPublishersService.callbacks), 2)
        old, new = DelayedPublishersService.callbacks
        new[0]({"publishers": []})
        old[0]({"publishers": ["stale_mrp_node"]})
        self.assertEqual(backend._collision_publishers, [])

    def test_delayed_publisher_response_after_close_cannot_restore_evidence(self):
        DelayedPublishersService.callbacks = []
        module = SimpleNamespace(Service=DelayedPublishersService, ServiceRequest=dict)
        backend = MRPBackend({}, _roslibpy=module)
        backend._client = SimpleNamespace(is_connected=True, close=lambda: None)
        backend._refresh_collision_publishers()
        callback = DelayedPublishersService.callbacks[0][0]
        backend.close()
        callback({"publishers": ["disconnected_old_mrp_node"]})
        self.assertEqual(backend._collision_publishers, [])

    def test_cli_does_not_report_system_error_as_success_exit(self):
        from morai_reliable.cli import main
        with patch("morai_reliable.validation.runner.run_campaign", return_value=[{
            "verdict": "SYSTEM_ERROR", "category": "SYSTEM_ERROR", "cleanup_status": "FAILED",
        }]):
            with contextlib.redirect_stdout(io.StringIO()):
                code = main(["validate", "--config", "unused.json", "--output", "unused"])
        self.assertEqual(code, 2)

    def test_cli_distinguishes_driving_failure_from_success(self):
        from morai_reliable.cli import main
        for verdict, expected in (("SUCCESS", 0), ("COLLISION", 1), ("INCOMPLETE_REPLAY", 1)):
            category = "SUCCESS" if verdict == "SUCCESS" else "DRIVING_FAILURE"
            with self.subTest(verdict=verdict):
                with patch("morai_reliable.validation.runner.run_campaign", return_value=[{
                    "verdict": verdict, "category": category, "cleanup_status": "NOT_APPLICABLE",
                }]):
                    with contextlib.redirect_stdout(io.StringIO()):
                        code = main(["validate", "--config", "unused.json", "--output", "unused"])
                self.assertEqual(code, expected)


if __name__ == "__main__":
    unittest.main()
